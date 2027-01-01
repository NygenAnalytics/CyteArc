"""Which features change along pseudotime, by how much, and where their profiles peak.

A feature's profile is its smoothed average in bins of cells along
pseudotime. It changes when it varies more than the noise of its cells makes
it vary, whatever its shape.
"""

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np
from numba import prange
from scipy.stats import f as f_distribution

from ..features.statistical import adjust_pvalues
from ..utils.numba import njit, numba_threads

__all__ = [
    "CHANGING_PROFILE_FDR",
    "MIN_PROFILE_BINS",
    "ProfileChanges",
    "ProfileWeights",
    "alike_features",
    "log2_fold_changes",
    "noise_levels",
    "profile_changes",
    "profile_evidence",
    "profile_noise",
    "profile_noise_bytes",
    "profile_weights",
    "require_profile_bins",
    "scatter_evidence",
]

#: The false discovery rate among the features whose profiles change. At 5%,
#: the noise that passes can form small modules of its own. Saved results are
#: read with this rate, so another one needs a new revision of their records.
CHANGING_PROFILE_FDR = 0.01
#: The least bins of a profile: with two, every correlation of two profiles is
#: 1 or -1.
MIN_PROFILE_BINS = 3
# The least features that give noise levels together, where there are as many,
# and the steps in which the levels are fitted, or fewer once none changes by
# more than the tolerance.
_LEVEL_FEATURES = 200
_LEVEL_STEPS = 100
_LEVEL_TOLERANCE = 1e-6


@dataclass(frozen=True, slots=True)
class ProfileWeights:
    """The weights that average ordered cells into the bins of a smoothed profile.

    ``cells`` are the cells' positions in order of pseudotime, and the bin
    ``b`` holds the ordered cells from ``edges[b]`` to ``edges[b + 1]``. After
    smoothing it averages the ordered cells from ``first_cells[b]`` on with
    the weights from ``starts[b]`` to ``starts[b + 1]`` of ``weights``. A bin
    shares cells with fewer than ``width`` bins after it.
    """

    cells: np.ndarray
    edges: np.ndarray
    first_cells: np.ndarray
    starts: np.ndarray
    weights: np.ndarray
    width: int


@dataclass(frozen=True, slots=True)
class ProfileChanges:
    """How the profile of each feature changes along pseudotime, a value for each feature.

    A feature that was not tested has its mean expression, and NaN for the
    others. ``log2_fold_change`` is what :func:`log2_fold_changes` returns, and
    ``peak_pseudotime`` the pseudotime at which the profile is highest.
    """

    mean_expression: np.ndarray
    p_value: np.ndarray
    p_value_adjusted: np.ndarray
    log2_fold_change: np.ndarray
    peak_pseudotime: np.ndarray

    @property
    def changing(self) -> np.ndarray:
        """Which profiles change, at a false discovery rate of 1% over the tested features."""
        return np.asarray(self.p_value_adjusted <= CHANGING_PROFILE_FDR)


def require_profile_bins(n_bins: int, setting: str = "chunk_size") -> None:
    """Refuse fewer bins than profiles need to have shapes.

    ``setting`` names the argument that gives the bins.

    Raises:
        ValueError: If there are fewer than three bins.
    """
    if n_bins < MIN_PROFILE_BINS:
        raise ValueError(
            f"n_clusters='auto' compares profiles of at least {MIN_PROFILE_BINS} bins; "
            f"{setting} gives {n_bins}"
        )


def profile_noise_bytes(
    n_features: int, n_cells: int, window_size: int, n_bins: int, nthreads: int
) -> int:
    """Return the most bytes that testing the profiles of ``n_features`` holds.

    These are what :func:`profile_noise` returns for every feature, 17 more
    values for each that the test keeps or works with, and the weights: the
    bins hold each cell once and, on both sides of each bin, the cells that
    the smoothing window reaches. Building the weights holds them twice beside
    six values for each cell, and the test then holds each thread's ordered
    values.
    """
    cells = int(n_cells)
    weights = cells + int(n_bins) * (int(window_size) + 2)
    building = max(2 * weights + 6 * cells, weights + cells * (1 + int(nthreads)))
    return (int(n_features) * (2 * int(n_bins) + 23) + building) * 8


def profile_weights(
    ordered_cells: np.ndarray, window_size: int, n_bins: int
) -> ProfileWeights:
    """Return the weights of the bins of a smoothed profile.

    ``ordered_cells`` are the cells' positions in order of pseudotime, at
    least one for each bin. The weights give the profiles of
    :func:`~cytearc.trajectory.feature_dynamics.aggregate_feature_profiles`:
    each bin averages its cells after a centered rolling mean over
    ``window_size`` cells, 1 without smoothing.
    """
    require_profile_bins(n_bins)
    cells = np.array(ordered_cells, dtype=np.int64)
    n_cells = len(cells)
    window = min(max(1, int(window_size)), n_cells)
    rows = np.arange(n_cells)
    first = np.maximum(0, rows - (window - 1) // 2)
    stop = np.minimum(n_cells, rows + window // 2 + 1)
    edges = np.zeros(n_bins + 1, dtype=np.int64)
    first_cells = np.empty(n_bins, dtype=np.int64)
    starts = np.zeros(n_bins + 1, dtype=np.int64)
    weights: list[np.ndarray] = []
    for index, part in enumerate(np.array_split(rows, n_bins)):
        low, high = int(first[part[0]]), int(stop[part[-1]])
        share = 1.0 / (stop[part] - first[part]) / len(part)
        steps = np.zeros(high - low + 1, dtype=np.float64)
        np.add.at(steps, first[part] - low, share)
        np.subtract.at(steps, stop[part] - low, share)
        values = np.cumsum(steps)[:-1]
        weights.append(values)
        edges[index + 1] = part[-1] + 1
        first_cells[index] = low
        starts[index + 1] = starts[index] + len(values)
    ends = first_cells + np.diff(starts)
    sharing = np.searchsorted(first_cells, ends, side="left") - np.arange(n_bins)
    return ProfileWeights(
        cells=cells,
        edges=edges,
        first_cells=first_cells,
        starts=starts,
        weights=np.concatenate(weights),
        width=int(sharing.max()),
    )


@njit(cache=True, nogil=True)
def _band_traces(band: np.ndarray) -> tuple[float, float, float]:
    """Return the traces of a covariance after centering, of its square and of its cube.

    ``band[i, j]`` is the covariance of the values ``i`` and ``i + j``, zero
    beyond the band. Centering subtracts the values' own mean, which a profile
    is compared about.
    """
    size, width = band.shape
    totals = np.zeros(size, dtype=np.float64)
    trace = 0.0
    square = 0.0
    cube = 0.0
    chained = 0.0
    for row in range(size):
        trace += band[row, 0]
        for offset in range(min(width, size - row)):
            value = band[row, offset]
            totals[row] += value
            square += value * value * (1.0 if offset == 0 else 2.0)
            if offset:
                totals[row + offset] += value
    for row in range(size):
        for offset in range(min(width, size - row)):
            column = row + offset
            product = 0.0
            for other in range(max(0, column - width + 1), min(size, row + width)):
                product += (
                    band[min(row, other), abs(row - other)]
                    * band[min(column, other), abs(column - other)]
                )
            value = band[row, offset] * (1.0 if offset == 0 else 2.0)
            cube += product * value
            chained += totals[row] * value * totals[column]
    grand = totals.sum() / size
    squares = (totals * totals).sum() / size
    return (
        trace - grand,
        square - 2.0 * squares + grand**2,
        cube - 3.0 * chained / size + 3.0 * grand * squares - grand**3,
    )


@njit(cache=True, nogil=True)
def _noise_band(
    levels: np.ndarray,
    edges: np.ndarray,
    first_cells: np.ndarray,
    starts: np.ndarray,
    weights: np.ndarray,
    width: int,
) -> np.ndarray:
    """Return the covariance of the bins when a cell's variance is its bin's level.

    The value at ``[i, j]`` is that of the bins ``i`` and ``i + j``.
    """
    n_bins = len(first_cells)
    variances = np.empty(edges[-1], dtype=np.float64)
    for index in range(n_bins):
        variances[edges[index] : edges[index + 1]] = levels[index]
    band = np.zeros((n_bins, width), dtype=np.float64)
    for left in range(n_bins):
        stop = first_cells[left] + starts[left + 1] - starts[left]
        for right in range(left, min(n_bins, left + width)):
            for cell in range(first_cells[right], stop):
                band[left, right - left] += (
                    weights[starts[left] - first_cells[left] + cell]
                    * weights[starts[right] - first_cells[right] + cell]
                    * variances[cell]
                )
    return band


@njit(cache=True, nogil=True)
def _feature_noise(
    values: np.ndarray,
    cells: np.ndarray,
    edges: np.ndarray,
    first_cells: np.ndarray,
    starts: np.ndarray,
    weights: np.ndarray,
    noise: np.ndarray,
) -> None:
    """Fill ``noise`` with the values that :func:`profile_noise` returns for one feature."""
    n_cells = len(cells)
    n_bins = len(first_cells)
    lowest = values.min()
    ordered = np.empty(n_cells, dtype=np.float64)
    for index in range(n_cells):
        ordered[index] = values[cells[index]] - lowest
    noise[:] = 0.0
    noise[2] = np.count_nonzero(ordered)
    before = 0.5 * (ordered[1] - ordered[0]) ** 2
    for index in range(n_bins):
        for cell in range(edges[index], edges[index + 1]):
            after = before
            if cell < n_cells - 1:
                after = 0.5 * (ordered[cell + 1] - ordered[cell]) ** 2
                noise[1] += after * after
            noise[3 + index] += 0.5 * (before + after)
            noise[3 + n_bins + index] += ordered[cell]
            before = after
    center = 0.0
    squares = 0.0
    low = np.inf
    high = -np.inf
    for index in range(n_bins):
        average = 0.0
        for offset in range(starts[index + 1] - starts[index]):
            average += (
                weights[starts[index] + offset] * ordered[first_cells[index] + offset]
            )
        # The mean and the sum of squares about it, updated by each bin.
        step = average - center
        center += step / (index + 1)
        squares += step * (average - center)
        low = min(low, average)
        high = max(high, average)
    noise[0] = squares
    noise[3 + 2 * n_bins] = lowest + center
    noise[4 + 2 * n_bins] = lowest + low
    noise[5 + 2 * n_bins] = lowest + high


@njit(cache=True, parallel=True, nogil=True)
def _features_noise(
    values: np.ndarray,
    cells: np.ndarray,
    edges: np.ndarray,
    first_cells: np.ndarray,
    starts: np.ndarray,
    weights: np.ndarray,
) -> np.ndarray:
    """Return :func:`_feature_noise` of each row."""
    noise = np.empty((values.shape[0], 2 * len(edges) + 4), dtype=np.float64)
    for row in prange(values.shape[0]):
        _feature_noise(
            values[row], cells, edges, first_cells, starts, weights, noise[row]
        )
    return noise


@njit(cache=True, nogil=True)
def _noise_levels(
    variances: np.ndarray,
    values: np.ndarray,
    rows: np.ndarray,
    edges: np.ndarray,
    tolerance: float,
    steps: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Return how noisy each bin's cells are, and each feature's mean variance at an even value.

    ``variances`` and ``values`` hold the sums of each feature's variances and
    values over the cells of each bin, of which the features ``rows`` count. A
    feature's variance in a cell is taken as the product of a factor of its
    own, its value there and the level of the cell's bin. Factors and levels
    are fitted in turn, each feature counting the same. One feature's worth of
    even noise is added, which decides the level only where hardly any
    feature has values. The levels average 1 over the cells.
    """
    n_bins = len(edges) - 1
    n_cells = edges[-1]
    levels = np.ones(n_bins, dtype=np.float64)
    even = np.empty(len(rows), dtype=np.float64)
    for _ in range(steps):
        fitted = np.diff(edges).astype(np.float64)
        worth = fitted.copy()
        for place in range(len(rows)):
            row = rows[place]
            variance = 0.0
            total = 0.0
            leveled = 0.0
            for index in range(n_bins):
                variance += variances[row, index]
                total += values[row, index]
                leveled += values[row, index] * levels[index]
            even[place] = variance * total / (leveled * n_cells)
            for index in range(n_bins):
                fitted[index] += variances[row, index] / even[place]
                worth[index] += values[row, index] * n_cells / total
        fitted /= worth
        fitted *= n_cells / (fitted * np.diff(edges)).sum()
        change = np.abs(fitted / levels - 1.0).max()
        levels = fitted
        if change <= tolerance:
            break
    return levels, even


def profile_noise(
    values: np.ndarray, weights: ProfileWeights, nthreads: int = 1
) -> np.ndarray:
    """Return what :func:`profile_changes` needs of each feature.

    ``values`` is features by cells. The variance of a cell's value is half
    the squared difference to a neighbor in pseudotime, averaged over its two
    neighbors, which a gradual change leaves out.

    Returns:
        For each feature the sum of the squared distances of its profile's
        bins to their mean, the sum of the squared halves above, the number of
        cells whose value is above the feature's lowest, and for the cells of
        each bin the sums of their variances and then of their values above
        the lowest. The last three are the mean of the profile's bins, the
        lowest bin and the highest.
    """
    with numba_threads(nthreads):
        return np.asarray(
            _features_noise(
                np.ascontiguousarray(values, dtype=np.float64),
                weights.cells,
                weights.edges,
                weights.first_cells,
                weights.starts,
                weights.weights,
            )
        )


def alike_features(seen: np.ndarray, features: np.ndarray) -> Iterator[np.ndarray]:
    """Yield ``features`` in groups that are seen in about as many cells.

    ``seen`` holds the number of cells of every feature. A group has at least
    200 features, or all of fewer. Features seen in equally many cells stay
    together, and too few that are left over join the last ones.
    """
    ordered = features[np.argsort(seen[features], kind="stable")]
    counts = seen[ordered]
    start = 0
    while start < len(ordered):
        last = min(start + _LEVEL_FEATURES, len(ordered)) - 1
        stop = int(np.searchsorted(counts, counts[last], side="right"))
        if len(ordered) - stop < _LEVEL_FEATURES:
            stop = len(ordered)
        yield ordered[start:stop]
        start = stop


def noise_levels(
    variances: np.ndarray, values: np.ndarray, features: np.ndarray, edges: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Return how noisy each stretch of cells is, and each feature's mean variance at an even value.

    ``variances`` and ``values`` hold, for every feature, the sums of the
    variances and values of its cells over each stretch, the ordered cells
    from ``edges[s]`` to ``edges[s + 1]``. The levels follow from
    ``features`` and average 1 over the cells.
    """
    levels, even = _noise_levels(
        variances, values, features, edges, _LEVEL_TOLERANCE, _LEVEL_STEPS
    )
    return np.asarray(levels), np.asarray(even)


def scatter_evidence(
    scatter: np.ndarray,
    expected: np.ndarray,
    traces: tuple[float, float, float],
    precision: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Test whether profiles scatter more about their means than noise makes them.

    ``scatter`` holds the sum of the squared distances of each profile's bins
    to their mean, and ``expected`` what noise gives on average. ``traces``
    are those of the covariance of the bins about their mean, of its square
    and of its cube, whatever its scale, and ``precision`` the degrees of
    freedom to which each profile's noise is known.

    The ratio of the two sums is held against an F distribution, whose
    degrees of freedom above match the first three moments of a sum of
    squares with that covariance.

    Returns:
        The probability of at least each scatter from noise alone, and the
        share of the scatter that noise does not explain, 0 where it explains
        all of it.
    """
    trace, square, cube = traces
    spread = square / trace**2
    above = spread**3 / (cube / trace**3) ** 2
    excess = scatter / expected - 1.0
    ratio = 1.0 + excess / np.sqrt(above * spread)
    p_values = f_distribution.sf(np.maximum(ratio, 0.0), above, precision)
    excess = np.maximum(excess, 0.0)
    return np.asarray(p_values), excess / (1.0 + excess)


def profile_evidence(
    noise: np.ndarray, weights: ProfileWeights
) -> tuple[np.ndarray, np.ndarray]:
    """Test whether each feature's profile varies more than noise makes it vary.

    ``noise`` is what :func:`profile_noise` returns for the features. A
    profile of cells without a pattern still varies, because each bin averages
    a limited number of noisy cells. The test asks how much it would vary if
    the feature had the same expected value in every cell.

    Some stretches of cells are noisier than others, such as those with few
    counts. A feature without a count in such a stretch does not show that
    noise itself, so features give the noise level of each bin's cells
    together. Few counts matter most to features seen in few cells, whose
    noise is mostly that of counting, so at least 200 features seen in about
    as many cells share the levels, or all of fewer features. A feature's own
    noise then sets the scale: its differences between neighbors, over its
    values and the levels where it has them.

    With the cells' weights in the bins, this noise has a covariance, against
    which :func:`scatter_evidence` holds the scatter of the profile. The
    feature's noise is known to as many degrees of freedom as its squared
    differences show, so values in a few cells leave fewer of them.

    Returns:
        For each feature the probability of at least its profile's variance
        without a pattern, and the share of that variance that noise does not
        explain, 0 where noise explains all of it.
    """
    n_bins = len(weights.first_cells)
    variances = noise[:, 3 : 3 + n_bins]
    values = noise[:, 3 + n_bins : 3 + 2 * n_bins]
    totals = variances.sum(axis=1)
    # Without noise all values are equal, which is no pattern.
    p_values = np.ones(len(noise), dtype=np.float64)
    patterns = np.zeros(len(noise), dtype=np.float64)
    for alike in alike_features(noise[:, 2], np.flatnonzero(totals > 0.0)):
        levels, even = noise_levels(variances, values, alike, weights.edges)
        traces = _band_traces(
            _noise_band(
                levels,
                weights.edges,
                weights.first_cells,
                weights.starts,
                weights.weights,
                weights.width,
            )
        )
        p_values[alike], patterns[alike] = scatter_evidence(
            noise[alike, 0],
            even * traces[0],
            traces,
            2.0 * totals[alike] ** 2 / noise[alike, 1],
        )
    return p_values, patterns


def log2_fold_changes(
    lowest: np.ndarray,
    highest: np.ndarray,
    measured: np.ndarray,
    *,
    log_transform: bool,
) -> np.ndarray:
    """Return the log2 ratio of each profile's highest value to its lowest, without what noise adds to it.

    Noise alone spreads a profile, and the more so the fewer cells have a
    count, so the ratio of the highest bin to the lowest is large for rarely
    seen features that do not change, or infinite. ``lowest`` and ``highest``
    are therefore those of a profile drawn toward its average by what noise
    explains of it, and ``measured`` is its lowest value as measured. A profile
    that noise explains has a ratio of 1, whose logarithm is 0.

    With ``log_transform`` the profiles average ``log1p`` of the values, whose
    difference is the logarithm of a ratio already, that of the values plus 1.

    Returns:
        The logarithms, NaN for profiles that fall below zero, such as those
        of Pearson residuals, which have no ratio.
    """
    if log_transform:
        return np.asarray((highest - lowest) / np.log(2.0))
    changes = np.full(lowest.shape, np.nan, dtype=np.float64)
    # A profile that reaches zero keeps a ratio while noise explains a part of it.
    positive = (measured >= 0.0) & (lowest > 0.0)
    changes[positive] = np.log2(highest[positive] / lowest[positive])
    return changes


def profile_changes(
    noise: np.ndarray,
    weights: ProfileWeights,
    *,
    tested: np.ndarray,
    mean_expression: np.ndarray,
    peak_pseudotime: np.ndarray,
    log_transform: bool,
) -> ProfileChanges:
    """Return how the profiles of the features change along pseudotime.

    ``noise`` is what :func:`profile_noise` returns for the features that
    ``tested`` marks, in their order. ``mean_expression`` and
    ``peak_pseudotime`` hold a value for every feature. The p-values of
    :func:`profile_evidence` are adjusted by Benjamini-Hochberg over the
    tested features.
    """

    def over_all(values: np.ndarray) -> np.ndarray:
        spread = np.full(len(tested), np.nan, dtype=np.float64)
        spread[tested] = values
        return spread

    p_values, patterns = profile_evidence(noise, weights)
    centers, lows, highs = noise[:, -3:].T
    # Every bin averages about as many cells, so noise explains the same share
    # of each bin's distance from the average.
    return ProfileChanges(
        mean_expression=mean_expression,
        p_value=over_all(p_values),
        p_value_adjusted=over_all(adjust_pvalues(p_values)),
        log2_fold_change=over_all(
            log2_fold_changes(
                centers + patterns * (lows - centers),
                centers + patterns * (highs - centers),
                lows,
                log_transform=log_transform,
            )
        ),
        peak_pseudotime=over_all(peak_pseudotime[tested]),
    )
