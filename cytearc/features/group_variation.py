"""Test whether the counts of a feature vary between groups of cells more than noise explains.

A plain analysis of variance takes the noise of every cell to be alike. In
counts it is not: cells with few counts are noisier for their depth, and so
are features expressed in bursts. The test here takes the noise of each group
from the depth of its cells and the burstiness of the feature.
"""

from dataclasses import replace

import numpy as np
import zarr
from numba import prange
from scipy.stats import chi2

from ..storage.budget import ResourceBudget
from ..storage.feature_stream import (
    FeatureCellBand,
    map_feature_cell_bands,
    persisted_read_group,
)
from ..storage.geometry import array_geometry
from ..storage.io_policy import DEFAULT_STORAGE_IO_POLICY, StorageIoPolicy
from ..utils.numba import njit

__all__ = ["group_variation"]

# A feature whose squared counts all but follow from the cells' depths, by this
# share, varies only by rounding.
_ROUNDING = 1e-9


@njit(cache=True, nogil=True, parallel=True)
def _add_counts(
    raw: np.ndarray,
    selected: np.ndarray,
    group_codes: np.ndarray,
    totals: np.ndarray,
    group_sums: np.ndarray,
    cell_sums: np.ndarray,
) -> None:
    """Add a band of features-by-cells counts to the sums that the test needs.

    For each feature and group, ``group_sums`` holds the sums of its cells'
    counts, of their squares, and of the counts times the cells' totals. For
    each feature, ``cell_sums`` holds the number of cells with counts and the
    sums of ``x**3``, ``x**2 * total`` and ``x * total**2``.
    """
    for feature in prange(raw.shape[0]):  # type: ignore[no-untyped-call, attr-defined]
        for cell in range(len(selected)):
            count = np.float64(raw[feature, selected[cell]])
            if count == 0:
                continue
            total = totals[cell]
            sums = group_sums[feature, group_codes[cell]]
            sums[0] += count
            sums[1] += count * count
            sums[2] += count * total
            cell_sums[feature, 0] += 1
            cell_sums[feature, 1] += count * count * count
            cell_sums[feature, 2] += count * count * total
            cell_sums[feature, 3] += count * total * total


@njit(cache=True, nogil=True, parallel=True)
def _variation_moments(
    group_sums: np.ndarray, cell_sums: np.ndarray, depths: np.ndarray
) -> np.ndarray:
    """Return each feature's statistic, and its variance and third moment without a pattern.

    ``depths`` holds for each group the sums of the first four powers of its
    cells' totals.
    """
    moments = np.zeros((group_sums.shape[0], 3), dtype=np.float64)
    all_depths = depths.sum(axis=0)
    depth = all_depths[0]
    for feature in prange(group_sums.shape[0]):  # type: ignore[no-untyped-call, attr-defined]
        count = 0.0
        squares = 0.0
        products = 0.0
        for group in range(depths.shape[0]):
            count += group_sums[feature, group, 0]
            squares += group_sums[feature, group, 1]
            products += group_sums[feature, group, 2]
        if count == 0:
            continue
        # The feature's share of all counts, and the squared and cubed
        # differences between the cells' counts and that share of their totals.
        rate = count / depth
        noise = squares - 2 * rate * products + rate * rate * all_depths[1]
        if noise <= _ROUNDING * squares:
            continue
        cubes = (
            cell_sums[feature, 1]
            - 3 * rate * cell_sums[feature, 2]
            + 3 * rate * rate * cell_sums[feature, 3]
            - rate * rate * rate * all_depths[2]
        )
        # A cell with the total d has the variance counted * d + bursts * d**2.
        bursts = max(0.0, (noise - count) / all_depths[1])
        counted = min(rate, noise / depth)
        statistic = 0.0
        groups = 0.0
        shared = 0.0
        inverse = 0.0
        for group in range(depths.shape[0]):
            first, second, third, fourth = depths[group]
            if first == 0:
                continue
            variance = counted * first + bursts * second
            excess = group_sums[feature, group, 0] - rate * first
            own = (
                group_sums[feature, group, 1]
                - 2 * rate * group_sums[feature, group, 2]
                + rate * rate * second
            )
            # The rate is estimated from the same cells, which takes this from
            # the mean product of two cells.
            expected = (
                2 * (counted * second + bursts * third) / depth
                - 2 * first * variance / depth
                + (first * first - second) * noise / (depth * depth)
            )
            statistic += (excess * excess - own - expected) / variance
            groups += 1
            shared += first * first / (depth * depth) / variance
            inverse += 1 / variance
        # How far the cells' own squares, which the statistic leaves out, lower
        # its variance.
        left_out = 0.0
        for group in range(depths.shape[0]):
            first, second, third, fourth = depths[group]
            if first == 0:
                continue
            variance = counted * first + bursts * second
            squared = (
                counted * counted * second
                + 2 * counted * bursts * third
                + bursts * bursts * fourth
            )
            share = 1 - 2 * first / depth + shared * variance
            left_out += squared * share * share / (variance * variance)
        spread = 2 * (groups - 2 + (shared * noise) ** 2 - left_out)
        skew = cubes / noise
        moments[feature, 0] = statistic
        moments[feature, 1] = spread
        moments[feature, 2] = 4 * spread + 4 * skew * skew * inverse
    return moments


def group_variation(
    counts_t: zarr.Array,
    cell_idx: np.ndarray,
    group_codes: np.ndarray,
    n_groups: int,
    cell_totals: np.ndarray,
    *,
    resources: ResourceBudget,
    io: StorageIoPolicy | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Test whether each feature's counts vary between groups more than noise explains.

    Without a pattern, each cell holds a feature in proportion to its total
    count. The statistic compares each group's count with that expectation, as
    Pearson's chi-squared test does: it sums the squared differences, each over
    the variance that the noise of the group's cells gives it. Two things suit
    it to single cells. The noise of a cell with the total ``d`` is
    ``a * d + b * d**2``, from counting and from bursts of expression, where
    ``b`` follows from the feature's variance over all cells, so neither shallow
    groups nor bursty features pass for a pattern. And the squares of the cells
    themselves are left out, so that the sum holds products of two cells of a
    group only. Their mean is zero without a pattern, whatever the noise, and a
    single cell with many counts gives none.

    The p-value is the upper tail of the chi-squared distribution, shifted and
    scaled, that has the mean, variance and skewness of the statistic without a
    pattern.

    Args:
        counts_t: Features-by-cells counts.
        cell_idx: The sorted, unique cells to read.
        group_codes: The group of each of these cells, from 0 to
            ``n_groups - 1``.
        n_groups: Number of groups, at least two, of which one or more hold
            two cells.
        cell_totals: The total count of each of these cells.
        resources: Memory and worker budget of the stream.
        io: Storage policy of the stream.

    Returns:
        The number of these cells with counts of each feature, and each
        feature's p-value, 1 where its counts do not vary at all.
    """
    n_features = int(counts_t.shape[0])
    geometry = array_geometry(counts_t)
    assert geometry is not None
    widest = min(
        n_features, max(geometry.axisChunk(0), persisted_read_group(counts_t)[0])
    )
    band_cells = min(int(geometry.axisChunk(1)), len(cell_idx))
    depths = np.stack(
        [
            np.bincount(group_codes, cell_totals**power, minlength=n_groups)
            for power in range(1, 5)
        ],
        axis=1,
    )
    added = 0

    def accumulate(band: FeatureCellBand) -> None:
        nonlocal added
        rows = slice(band.featEnd - band.featStart)
        if added == 0:
            group_sums[rows] = 0
            cell_sums[rows] = 0
        _add_counts(
            band.values,
            band.selectedLocal,
            group_codes[band.selectedDestinations],
            cell_totals[band.selectedDestinations],
            group_sums[rows],
            cell_sums[rows],
        )
        added += len(band.selectedLocal)
        if added == len(cell_idx):
            # The last cells of these features.
            features = slice(band.featStart, band.featEnd)
            detected[features] = cell_sums[rows, 0]
            moments[features] = _variation_moments(
                group_sums[rows], cell_sums[rows], depths
            )
            added = 0

    # The stream reads all cells of one range of features after another, so the
    # sums of one range are held at a time, beside the results. It plans when it
    # is created, before they are allocated.
    bands = map_feature_cell_bands(
        counts_t,
        accumulate,
        cell_idx=cell_idx,
        resources=resources,
        io=replace(io or DEFAULT_STORAGE_IO_POLICY, computeWorkers=1),
        progress="Testing which features vary",
        scratchBytes=8 * widest * (3 * n_groups + 4 + 3)
        + 8 * n_features * 4
        + depths.nbytes
        + cell_idx.nbytes
        + group_codes.nbytes
        + cell_totals.nbytes
        + band_cells * (group_codes.itemsize + cell_totals.itemsize),
        orderedCompute=True,
    )
    group_sums = np.empty((widest, n_groups, 3), dtype=np.float64)
    cell_sums = np.empty((widest, 4), dtype=np.float64)
    detected = np.zeros(n_features, dtype=np.int64)
    moments = np.zeros((n_features, 3), dtype=np.float64)
    for _ in bands:
        pass
    statistic, variance, third_moment = moments.T
    p_values = np.ones(n_features, dtype=np.float64)
    varies = variance > 0
    spread = variance[varies]
    freedom = 8 * spread**3 / third_moment[varies] ** 2
    p_values[varies] = chi2.sf(
        freedom + statistic[varies] * np.sqrt(2 * freedom / spread), freedom
    )
    return detected, p_values
