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

# Less variation than this, relative to what there could be, is only rounding.
_ROUNDING = 1e-9


@njit(cache=True, nogil=True, parallel=True)
def _add_counts(
    raw: np.ndarray,
    selected: np.ndarray,
    group_codes: np.ndarray,
    totals: np.ndarray,
    sums: np.ndarray,
    detected: np.ndarray,
) -> None:
    """Add a band of features-by-cells counts to the sums that the test needs.

    For each feature and group, ``sums`` holds the sums of its cells' counts,
    of their squares, and of the counts times the cells' totals. ``detected``
    holds each feature's number of cells with counts.
    """
    for feature in prange(raw.shape[0]):  # type: ignore[no-untyped-call, attr-defined]
        for cell in range(len(selected)):
            count = np.float64(raw[feature, selected[cell]])
            if count == 0:
                continue
            of_group = sums[feature, group_codes[cell]]
            of_group[0] += count
            of_group[1] += count * count
            of_group[2] += count * totals[cell]
            detected[feature] += 1


@njit(cache=True, nogil=True)
def _burstiness(
    sums: np.ndarray, depths: np.ndarray, rate: float, counted: float
) -> float:
    """Return ``b`` of a feature whose counts have the variance ``counted * d + b * d**2``.

    Here ``d`` is a cell's total, and the squared differences of each group's
    cells from the counts expected at the ``rate`` tell ``b``. How surely they do
    follows from ``b`` itself, so a first estimate gives the groups' weights in
    the next ones. Without weights, a few deep cells would decide it.
    """
    bursts = 0.0
    for weighted in (False, True, True):
        above = 0.0
        scale = 0.0
        for group in range(len(depths)):
            first, second, third, fourth = depths[group, :4]
            if first == 0:
                continue
            noise = sums[group, 1] - 2 * rate * sums[group, 2] + rate * rate * second
            weight = 1.0
            if weighted:
                weight = second / (
                    counted * counted * second
                    + 2 * counted * bursts * third
                    + bursts * bursts * fourth
                )
            above += weight * (noise - rate * first)
            scale += weight * second
        bursts = max(0.0, above / scale)
    return bursts


@njit(cache=True, nogil=True, parallel=True)
def _variation_moments(sums: np.ndarray, depths: np.ndarray) -> np.ndarray:
    """Return each feature's statistic, and its variance and third moment without a pattern.

    ``depths`` holds for each group the sums of the first six powers of its
    cells' totals. The third moment comes twice: for noise that is normal, and
    with what the skewness of the counts adds.
    """
    moments = np.zeros((sums.shape[0], 4), dtype=np.float64)
    depth = depths[:, 0].sum()
    squared_depth = depths[:, 1].sum()
    for feature in prange(sums.shape[0]):  # type: ignore[no-untyped-call, attr-defined]
        count = 0.0
        squares = 0.0
        products = 0.0
        for group in range(len(depths)):
            count += sums[feature, group, 0]
            squares += sums[feature, group, 1]
            products += sums[feature, group, 2]
        if count == 0:
            continue
        # The feature's share of all counts, and the squared differences between
        # the cells' counts and that share of their totals.
        rate = count / depth
        noise = squares - 2 * rate * products + rate * rate * squared_depth
        if noise <= _ROUNDING * squares:
            continue
        # A cell with the total d has the variance counted * d + bursts * d**2
        # and the third moment counted * d + 3 * bursts * d**2 + tail * d**3.
        counted = min(rate, noise / depth)
        bursts = _burstiness(sums[feature], depths, rate, counted)
        tail = 2 * bursts * bursts / counted
        # The rate again, with each group weighed by its noise.
        information = 0.0
        told = 0.0
        for group in range(len(depths)):
            first, second = depths[group, :2]
            if first == 0:
                continue
            variance = counted * first + bursts * second
            information += first * first / variance
            told += first * sums[feature, group, 0] / variance
        rate = told / information
        statistic = 0.0
        spread = 0.0
        normal = 0.0
        skewed = 0.0
        for group in range(len(depths)):
            first, second, third, fourth, fifth, sixth = depths[group]
            if first == 0:
                continue
            variance = counted * first + bursts * second
            excess = sums[feature, group, 0] - rate * first
            own = (
                sums[feature, group, 1]
                - 2 * rate * sums[feature, group, 2]
                + rate * rate * second
            )
            # The rate is estimated from the same cells, which takes this from
            # the mean product of two cells.
            expected = (
                2 * first * (counted * second + bursts * third) / variance
                - first * first
                - second
            ) / information
            statistic += (excess * excess - own - expected) / variance
            # The share of the group's noise that the estimated rate leaves, and
            # the sums of the second and third powers of each cell's share of it,
            # for the squares that the statistic leaves out.
            free = 1 - first * first / (variance * information)
            pairs = (
                counted**2 * second + 2 * counted * bursts * third + bursts**2 * fourth
            ) / variance**2
            triples = (
                counted**3 * third
                + 3 * counted**2 * bursts * fourth
                + 3 * counted * bursts**2 * fifth
                + bursts**3 * sixth
            ) / variance**3
            spread += 2 * free * (1 - free * pairs)
            normal += 8 * free * (1 - 3 * free * pairs + 2 * free**2 * triples)
            # The group's third moment, and the squares of its cells' own.
            cubed = counted * first + 3 * bursts * second + tail * third
            own_cubed = (
                counted**2 * second
                + 6 * counted * bursts * third
                + (9 * bursts**2 + 2 * counted * tail) * fourth
                + 6 * bursts * tail * fifth
                + tail**2 * sixth
            )
            skewed += 4 * max(0.0, cubed**2 - own_cubed) / variance**3
        moments[feature, 0] = statistic
        moments[feature, 1] = spread
        moments[feature, 2] = normal
        moments[feature, 3] = normal + skewed
    return moments


def _upper_tail(
    statistic: np.ndarray, variance: np.ndarray, third_moment: np.ndarray
) -> np.ndarray:
    """Return the tail of the chi-squared distribution that is shifted and scaled to mean 0 and these moments."""
    skewness = np.maximum(third_moment / variance**1.5, 1e-3)
    freedom = 8 / skewness**2
    return np.asarray(
        chi2.sf(freedom + statistic * np.sqrt(2 * freedom / variance), freedom)
    )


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
    ``b`` follows from the feature's variance at each depth, so neither shallow
    groups nor bursty features pass for a pattern. And the squares of the cells
    themselves are left out, so that the sum holds products of two cells of a
    group only. Their mean is zero without a pattern, whatever the noise, and a
    single cell with many counts gives none.

    The p-value is the upper tail of the chi-squared distribution, shifted and
    scaled, that has the mean, variance and skewness of the statistic without a
    pattern. Rare large counts make that tail longer, which describes the
    statistic far from its mean but not near it, so their skewness only raises
    p-values.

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
            for power in range(1, 7)
        ],
        axis=1,
    )
    added = 0

    def accumulate(band: FeatureCellBand) -> None:
        nonlocal added
        rows = slice(band.featEnd - band.featStart)
        features = slice(band.featStart, band.featEnd)
        if added == 0:
            sums[rows] = 0
        _add_counts(
            band.values,
            band.selectedLocal,
            group_codes[band.selectedDestinations],
            cell_totals[band.selectedDestinations],
            sums[rows],
            detected[features],
        )
        added += len(band.selectedLocal)
        if added == len(cell_idx):
            # The last cells of these features.
            moments[features] = _variation_moments(sums[rows], depths)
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
        scratchBytes=8 * widest * (3 * n_groups + 4)
        + 8 * n_features * 5
        + depths.nbytes
        + cell_idx.nbytes
        + group_codes.nbytes
        + cell_totals.nbytes
        + band_cells * (group_codes.itemsize + cell_totals.itemsize),
        orderedCompute=True,
    )
    sums = np.empty((widest, n_groups, 3), dtype=np.float64)
    detected = np.zeros(n_features, dtype=np.int64)
    moments = np.zeros((n_features, 4), dtype=np.float64)
    for _ in bands:
        pass
    p_values = np.ones(n_features, dtype=np.float64)
    # A single group with counts leaves no variance but rounding.
    varies = moments[:, 1] > _ROUNDING
    statistic, variance, normal, skewed = moments[varies].T
    p_values[varies] = np.maximum(
        _upper_tail(statistic, variance, normal),
        _upper_tail(statistic, variance, skewed),
    )
    return detected, p_values
