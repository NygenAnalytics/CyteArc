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

# A cell counts for no more than one of this many times the median depth.
_DEEPEST = 3.0
# Less variation than this, relative to what there could be, is only rounding.
_ROUNDING = 1e-9
# The powers of a cell's depth d and scale whose products are summed: d, d**2, u,
# u * d, d**3, u**2, u * d**2 and d**4, with the noise of counting u = d * scale.
_CELL_SUMS = ((1, 0), (2, 0), (1, 1), (2, 1), (3, 0), (2, 2), (3, 1), (4, 0))


@njit(cache=True, nogil=True, parallel=True)
def _add_counts(
    raw: np.ndarray,
    selected: np.ndarray,
    group_codes: np.ndarray,
    scales: np.ndarray,
    depths: np.ndarray,
    sums: np.ndarray,
    detected: np.ndarray,
) -> None:
    """Add a band of features-by-cells counts to the sums that the test needs.

    Each cell's counts are multiplied by its scale. For each feature and group,
    ``sums`` holds the sums of these counts, of their squares, and of the counts
    times the cells' depths. ``detected`` holds each feature's number of cells
    with counts.
    """
    for feature in prange(raw.shape[0]):  # type: ignore[no-untyped-call, attr-defined]
        for cell in range(len(selected)):
            count = np.float64(raw[feature, selected[cell]])
            if count == 0:
                continue
            count *= scales[cell]
            of_group = sums[feature, group_codes[cell]]
            of_group[0] += count
            of_group[1] += count * count
            of_group[2] += count * depths[cell]
            detected[feature] += 1


@njit(cache=True, nogil=True, parallel=True)
def _variation_moments(sums: np.ndarray, cells: np.ndarray) -> np.ndarray:
    """Return each feature's statistic, and its variance and third moment without a pattern.

    ``cells`` holds the sums of ``_CELL_SUMS`` over each group's cells. The third
    moment comes twice: for noise that is normal, and with what the skewness of
    the counts adds.
    """
    moments = np.zeros((sums.shape[0], 4), dtype=np.float64)
    # Numba would split array sums between the threads, and the last digits would
    # change with their number.
    depth = 0.0
    squared_depth = 0.0
    counting = 0.0
    for group in range(len(cells)):
        depth += cells[group, 0]
        squared_depth += cells[group, 1]
        counting += cells[group, 2]
    for feature in prange(sums.shape[0]):  # type: ignore[no-untyped-call, attr-defined]
        count = 0.0
        squares = 0.0
        products = 0.0
        for group in range(len(cells)):
            count += sums[feature, group, 0]
            squares += sums[feature, group, 1]
            products += sums[feature, group, 2]
        if count == 0:
            continue
        # The feature's share of all counts, and the squared differences between
        # the cells' counts and that share of their depths.
        rate = count / depth
        noise = squares - 2 * rate * products + rate * rate * squared_depth
        if noise <= _ROUNDING * squares:
            continue
        # A cell has the variance counted * u + bursts * d**2. If the rate of a
        # bursty feature follows a gamma distribution, the cell's third moment is
        # counted * u + 3 * bursts * u * d + tail * d**3, and a little less if its
        # counts are scaled down.
        counted = min(rate, noise / counting)
        bursts = max(0.0, (noise - rate * counting) / squared_depth)
        tail = 2 * bursts * bursts / counted
        shared = 0.0
        for group in range(len(cells)):
            first, second, own_noise = cells[group, :3]
            if first > 0:
                variance = counted * own_noise + bursts * second
                shared += first * first / (depth * depth) / variance
        # How many degrees of freedom the error of the rate is worth: one where
        # the groups' variances are in proportion to their depths.
        error = shared * noise
        statistic = 0.0
        spread = 2 * error * (error - 1)
        skewed = 0.0
        for group in range(len(cells)):
            first, second, own_noise, mixed, third = cells[group, :5]
            if first == 0:
                continue
            variance = counted * own_noise + bursts * second
            excess = sums[feature, group, 0] - rate * first
            own = (
                sums[feature, group, 1]
                - 2 * rate * sums[feature, group, 2]
                + rate * rate * second
            )
            # The rate is estimated from the same cells, which takes this from
            # the mean product of two cells.
            expected = (
                2 * (counted * mixed + bursts * third) / depth
                - 2 * first * variance / depth
                + (first * first - second) * noise / (depth * depth)
            )
            statistic += (excess * excess - own - expected) / variance
            # The share of the group's noise that the estimated rate leaves, and
            # how much of it the cells' own squares hold, which the statistic
            # leaves out: all of it in a group of one cell.
            share = 1 - 2 * first / depth + shared * variance
            left_out = (
                counted * counted * cells[group, 5]
                + 2 * counted * bursts * cells[group, 6]
                + bursts * bursts * cells[group, 7]
            ) / (variance * variance)
            spread += 2 * share * (1 - share * left_out)
            cubed = counted * own_noise + 3 * bursts * mixed + tail * third
            skewed += 4 * (1 - left_out) * cubed**2 / variance**3
        # The third moment of a chi-squared distribution is four times its
        # variance. The estimated rate adds the second term.
        normal = 4 * spread + 8 * error * error * (error - 1)
        moments[feature, 0] = statistic
        moments[feature, 1] = spread
        moments[feature, 2] = normal
        moments[feature, 3] = normal + skewed
    return moments


def _upper_tail(
    statistic: np.ndarray, variance: np.ndarray, third_moment: np.ndarray
) -> np.ndarray:
    """Return the tail of the chi-squared distribution that is shifted and scaled to mean 0 and these moments."""
    freedom = 8 * variance**3 / third_moment**2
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
    the variance that the noise of the group's cells gives it. Three things suit
    it to single cells. The noise of a cell with the total ``d`` is
    ``a * d + b * d**2``, from counting and from bursts of expression, where
    ``b`` follows from the feature's variance over all cells, so neither shallow
    groups nor bursty features pass for a pattern. The squares of the cells
    themselves are left out, so that the sum holds products of two cells of a
    group only. Their mean is zero without a pattern, whatever the noise, and a
    single cell with many counts gives none. And the counts of a cell deeper than
    three times the median are scaled down to that depth. Else a few deep cells,
    such as those of plates among droplets, would set the expectation, the noise
    and the result of every group that holds one.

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
    with_counts = cell_totals[cell_totals > 0]
    deepest = _DEEPEST * np.median(with_counts) if len(with_counts) else 0.0
    depths = np.minimum(cell_totals, deepest)
    scales = np.divide(
        depths, cell_totals, out=np.zeros(len(depths)), where=cell_totals > 0
    )
    cells = np.stack(
        [
            np.bincount(
                group_codes,
                depths**of_depth * scales**of_scale,
                minlength=n_groups,
            )
            for of_depth, of_scale in _CELL_SUMS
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
            scales[band.selectedDestinations],
            depths[band.selectedDestinations],
            sums[rows],
            detected[features],
        )
        added += len(band.selectedLocal)
        if added == len(cell_idx):
            # The last cells of these features.
            moments[features] = _variation_moments(sums[rows], cells)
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
        + cells.nbytes
        + cell_idx.nbytes
        + group_codes.nbytes
        + cell_totals.nbytes
        + depths.nbytes
        + scales.nbytes
        + band_cells * (group_codes.itemsize + scales.itemsize + depths.itemsize),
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
