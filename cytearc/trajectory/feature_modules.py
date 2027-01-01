"""Feature modules whose number follows from the profiles along pseudotime.

Two questions replace a requested number of modules. Which features change
along pseudotime: a feature is kept when its profile varies more than the
noise of its cells makes it vary. How many shapes the kept profiles take:
modules are added one at a time, for as long as one fits that holds enough
features and whose average does not correlate with another's above a limit.
"""

from dataclasses import dataclass
from math import fsum

import numpy as np
from numba import prange
from scipy.stats import f as f_distribution

from ..features.statistical import adjust_pvalues
from ..utils.numba import njit, numba_threads
from ..utils.progress import iter_progress
from ..utils.shutdown import shutdown_checkpoint
from .feature_dynamics import number_modules_by_peak

__all__ = [
    "ProfileChanges",
    "ProfileWeights",
    "distinct_modules",
    "distinct_modules_bytes",
    "log2_fold_changes",
    "profile_changes",
    "profile_evidence",
    "profile_noise",
    "profile_noise_bytes",
    "profile_weights",
    "require_profile_bins",
]

#: The false discovery rate among the features whose profiles change. At 5%,
#: the noise that passes can form small modules of its own. Saved results are
#: read with this rate, so another one needs a new revision of their records.
CHANGING_PROFILE_FDR = 0.01
# With two bins every correlation of two profiles is 1 or -1.
_MIN_BINS = 3
# The least features that give noise levels together, where there are as many,
# and the steps in which the levels are fitted, or fewer once none changes by
# more than the tolerance.
_LEVEL_FEATURES = 200
_LEVEL_STEPS = 100
_LEVEL_TOLERANCE = 1e-6
# The small groups of alike profiles on which the modules are grown, so that
# growing them costs the same for any number of features.
_SEED_GROUPS = 200
_SEED_GROUP_STEPS = 5
# The searches, each of which draws other profiles as the centers of its small
# groups. The modules of the one that agrees best with the others are returned.
_STARTS = 15
# The places tried at a time for an added module.
_CANDIDATES = 12
# The least share of the features that a module holds, and the least number of
# few features. Fewer look alike by chance.
_MODULE_SHARE = 0.02
_MODULE_FEATURES = 5
_SETTLING_STEPS = 50
# A profile nearer to its center than to the others by more than this stays,
# whatever the rounding of its distances, which are of the order of 1 to 10.
_CLEAR_MARGIN = 1e-6
_BLOCK_ROWS = 256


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


def require_profile_bins(n_bins: int) -> None:
    """Refuse fewer bins than profiles need to have shapes.

    Raises:
        ValueError: If there are fewer than three bins.
    """
    if n_bins < _MIN_BINS:
        raise ValueError(
            f"n_clusters='auto' compares profiles of at least {_MIN_BINS} bins; "
            f"chunk_size gives {n_bins}"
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

    With the cells' weights in the bins, this noise has a covariance, and the
    variance of the profile over the variance that the covariance expects is
    held against an F distribution. Its degrees of freedom above match the
    first three moments of a sum of squares with that covariance. Those below
    are the precision of the feature's noise, so values in a few cells leave
    fewer of them.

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
    noisy = np.flatnonzero(totals > 0.0)
    ordered = noisy[np.argsort(noise[noisy, 2], kind="stable")]
    seen = noise[ordered, 2]
    start = 0
    while start < len(ordered):
        # Features seen in equally many cells stay together, and too few that
        # are left over join the last ones.
        last = min(start + _LEVEL_FEATURES, len(ordered)) - 1
        stop = int(np.searchsorted(seen, seen[last], side="right"))
        if len(ordered) - stop < _LEVEL_FEATURES:
            stop = len(ordered)
        alike = ordered[start:stop]
        levels, even = _noise_levels(
            variances, values, alike, weights.edges, _LEVEL_TOLERANCE, _LEVEL_STEPS
        )
        trace, square, cube = _band_traces(
            _noise_band(
                levels,
                weights.edges,
                weights.first_cells,
                weights.starts,
                weights.weights,
                weights.width,
            )
        )
        spread = square / trace**2
        above = spread**3 / (cube / trace**3) ** 2
        excess = noise[alike, 0] / (even * trace) - 1.0
        ratio = 1.0 + excess / np.sqrt(above * spread)
        below = 2.0 * totals[alike] ** 2 / noise[alike, 1]
        p_values[alike] = f_distribution.sf(np.maximum(ratio, 0.0), above, below)
        excess = np.maximum(excess, 0.0)
        patterns[alike] = excess / (1.0 + excess)
        start = stop
    return p_values, patterns


def log2_fold_changes(
    centers: np.ndarray,
    lows: np.ndarray,
    highs: np.ndarray,
    patterns: np.ndarray,
    *,
    log_transform: bool,
) -> np.ndarray:
    """Return the log2 ratio of each profile's highest value to its lowest, without what noise adds to it.

    Noise alone spreads a profile, and the more so the fewer cells have a
    count, so the ratio of the highest bin to the lowest is large for rarely
    seen features that do not change, or infinite. Each profile, whose bins
    average ``centers`` and run from ``lows`` to ``highs``, is therefore drawn
    toward its average until its distances from it are ``patterns`` times what
    they were, the share of its variance that noise does not explain. A
    profile that noise explains has a ratio of 1, whose logarithm is 0.

    With ``log_transform`` the profiles average ``log1p`` of the values, whose
    difference is the logarithm of a ratio already, that of the values plus 1.

    Returns:
        The logarithms, NaN for profiles that fall below zero, such as those
        of Pearson residuals, which have no ratio.
    """
    lowest = centers + patterns * (lows - centers)
    highest = centers + patterns * (highs - centers)
    if log_transform:
        return np.asarray((highest - lowest) / np.log(2.0))
    changes = np.full(len(lows), np.nan, dtype=np.float64)
    # A profile that reaches zero keeps a ratio while noise explains a part of it.
    positive = (lows >= 0.0) & (lowest > 0.0)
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
    return ProfileChanges(
        mean_expression=mean_expression,
        p_value=over_all(p_values),
        p_value_adjusted=over_all(adjust_pvalues(p_values)),
        log2_fold_change=over_all(
            log2_fold_changes(
                centers, lows, highs, patterns, log_transform=log_transform
            )
        ),
        peak_pseudotime=over_all(peak_pseudotime[tested]),
    )


@njit(cache=True, nogil=True)
def _nearest_center(
    profile: np.ndarray, bin_centers: np.ndarray, distances: np.ndarray
) -> int:
    """Return the center nearest to ``profile``, the first of equal ones, and fill ``distances``.

    ``bin_centers`` is bins by centers, so each distance is summed over the
    bins in order while the loop over the centers runs on SIMD lanes.
    """
    distances[:] = 0.0
    for index in range(bin_centers.shape[0]):
        value = profile[index]
        centers = bin_centers[index]
        for center in range(distances.shape[0]):
            offset = value - centers[center]
            distances[center] += offset * offset
    nearest = 0
    for center in range(1, distances.shape[0]):
        if distances[center] < distances[nearest]:
            nearest = center
    return nearest


@njit(cache=True, parallel=True, nogil=True)
def _assign_profiles(
    profiles: np.ndarray,
    centers: np.ndarray,
    shifts: np.ndarray,
    labels: np.ndarray,
    margins: np.ndarray,
) -> int:
    """Assign each profile to its nearest center and return how many moved.

    ``margins`` are how much nearer a profile was to its center than to any
    other. Since then the centers moved by ``shifts``, so a margin above its
    own center's shift and the largest one means that the profile stays, and
    no distance is measured. A label of -1 has no margin.
    """
    n_profiles = profiles.shape[0]
    n_blocks = (n_profiles + _BLOCK_ROWS - 1) // _BLOCK_ROWS
    bin_centers = centers.T.copy()
    largest = shifts.max()
    moved = np.zeros(n_blocks, dtype=np.int64)
    for block in prange(n_blocks):
        scratch = np.empty(centers.shape[0], dtype=np.float64)
        for row in range(
            block * _BLOCK_ROWS, min(n_profiles, (block + 1) * _BLOCK_ROWS)
        ):
            own = labels[row]
            if own >= 0:
                margins[row] -= shifts[own] + largest
                if margins[row] > _CLEAR_MARGIN:
                    continue
            nearest = _nearest_center(profiles[row], bin_centers, scratch)
            if own != nearest:
                labels[row] = nearest
                moved[block] += 1
            distance = scratch[nearest]
            scratch[nearest] = np.inf
            margins[row] = np.sqrt(scratch.min()) - np.sqrt(distance)
    return int(moved.sum())


@njit(cache=True, nogil=True)
def _average_profiles(
    profiles: np.ndarray, weights: np.ndarray, labels: np.ndarray, centers: np.ndarray
) -> np.ndarray:
    """Move each center to the weighted mean of its profiles and return the centers' weights.

    A center without profiles stays where it is.
    """
    n_centers, n_bins = centers.shape
    totals = np.zeros(n_centers, dtype=np.float64)
    sums = np.zeros((n_centers, n_bins), dtype=np.float64)
    for row in range(profiles.shape[0]):
        center = labels[row]
        totals[center] += weights[row]
        for index in range(n_bins):
            sums[center, index] += weights[row] * profiles[row, index]
    for center in range(n_centers):
        if totals[center] > 0.0:
            for index in range(n_bins):
                centers[center, index] = sums[center, index] / totals[center]
    return totals


@njit(cache=True, nogil=True)
def _settle_groups(
    groups: np.ndarray, weights: np.ndarray, centers: np.ndarray, steps: int
) -> tuple[float, np.ndarray]:
    """Settle ``centers`` in place on the weighted groups.

    Returns:
        The groups' weighted scatter about them, and the weight that each holds.
    """
    labels = np.full(groups.shape[0], -1, dtype=np.int64)
    scratch = np.empty(centers.shape[0], dtype=np.float64)
    sizes = np.zeros(centers.shape[0], dtype=np.float64)
    scatter = 0.0
    for _ in range(steps):
        bin_centers = centers.T.copy()
        moved = 0
        scatter = 0.0
        for group in range(groups.shape[0]):
            nearest = _nearest_center(groups[group], bin_centers, scratch)
            if labels[group] != nearest:
                labels[group] = nearest
                moved += 1
            scatter += weights[group] * scratch[nearest]
        if moved == 0:
            break
        sizes = _average_profiles(groups, weights, labels, centers)
    return scatter, sizes


@njit(cache=True, parallel=True, nogil=True)
def _settle_candidates(
    groups: np.ndarray,
    weights: np.ndarray,
    centers: np.ndarray,
    candidates: np.ndarray,
    steps: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Settle ``centers`` with each candidate group added as one more center.

    Returns:
        For each candidate the settled centers, and what :func:`_settle_groups`
        returns for them.
    """
    n_centers, n_bins = centers.shape
    settled = np.empty((len(candidates), n_centers + 1, n_bins), dtype=np.float64)
    scatter = np.empty(len(candidates), dtype=np.float64)
    sizes = np.empty((len(candidates), n_centers + 1), dtype=np.float64)
    for index in prange(len(candidates)):
        settled[index, :n_centers] = centers
        settled[index, n_centers] = groups[candidates[index]]
        scatter[index], sizes[index] = _settle_groups(
            groups, weights, settled[index], steps
        )
    return settled, scatter, sizes


@njit(cache=True, parallel=True, nogil=True)
def _added_center_gains(
    groups: np.ndarray, weights: np.ndarray, centers: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Return what one more center placed at each group would gain.

    Returns:
        How far the center would lower the weighted scatter, and the weight of
        the groups that are nearer to it than to any other center.
    """
    n_groups, n_bins = groups.shape
    nearest = np.full(n_groups, np.inf, dtype=np.float64)
    for group in range(n_groups):
        for center in range(centers.shape[0]):
            distance = 0.0
            for index in range(n_bins):
                distance += (groups[group, index] - centers[center, index]) ** 2
            nearest[group] = min(nearest[group], distance)
    reductions = np.zeros(n_groups, dtype=np.float64)
    taken = np.zeros(n_groups, dtype=np.float64)
    for place in prange(n_groups):
        for group in range(n_groups):
            distance = 0.0
            for index in range(n_bins):
                distance += (groups[group, index] - groups[place, index]) ** 2
            if distance < nearest[group]:
                reductions[place] += weights[group] * (nearest[group] - distance)
                taken[place] += weights[group]
    return reductions, taken


@njit(cache=True, nogil=True)
def _most_alike(averages: np.ndarray) -> tuple[float, int, int]:
    """Return the highest correlation of two averages and the first two that have it.

    With fewer than two averages the correlation is -1.
    """
    n_averages, n_bins = averages.shape
    centered = np.empty_like(averages)
    norms = np.empty(n_averages, dtype=np.float64)
    for row in range(n_averages):
        mean = 0.0
        for index in range(n_bins):
            mean += averages[row, index]
        mean /= n_bins
        square = 0.0
        for index in range(n_bins):
            centered[row, index] = averages[row, index] - mean
            square += centered[row, index] ** 2
        norms[row] = np.sqrt(square)
    highest = -1.0
    first = 0
    second = 0
    for left in range(n_averages):
        for right in range(left + 1, n_averages):
            product = 0.0
            for index in range(n_bins):
                product += centered[left, index] * centered[right, index]
            scale = norms[left] * norms[right]
            if scale > 0.0 and product / scale > highest:
                highest = product / scale
                first = left
                second = right
    return highest, first, second


def _settle_profiles(
    profiles: np.ndarray, centers: np.ndarray, steps: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Assign profiles to centers and move the centers to their profiles' means in turn.

    Returns:
        Each profile's label, how many profiles each center has, and the averages.
    """
    centers = centers.copy()
    ones = np.ones(len(profiles), dtype=np.float64)
    labels = np.full(len(profiles), -1, dtype=np.int64)
    margins = np.empty(len(profiles), dtype=np.float64)
    shifts = np.zeros(len(centers), dtype=np.float64)
    for _ in range(steps):
        if not _assign_profiles(profiles, centers, shifts, labels, margins):
            break
        before = centers.copy()
        _average_profiles(profiles, ones, labels, centers)
        shifts = np.sqrt(np.square(centers - before).sum(axis=1))
    return labels, np.bincount(labels, minlength=len(centers)), centers


def _small_groups(
    profiles: np.ndarray, order: np.ndarray, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    """Return the averages and the sizes of small groups of alike profiles.

    The groups start from profiles drawn with ``seed`` from ``order``, the
    rows by their profiles' values, so that the same profiles are drawn
    however the rows are ordered. Few profiles are each a group of their own.
    """
    if len(profiles) <= _SEED_GROUPS:
        return profiles[order], np.ones(len(profiles), dtype=np.float64)
    drawn = np.random.default_rng(seed).choice(
        len(profiles), _SEED_GROUPS, replace=False
    )
    _, sizes, groups = _settle_profiles(
        profiles, profiles[order[np.sort(drawn)]], _SEED_GROUP_STEPS
    )
    return groups[sizes > 0], sizes[sizes > 0].astype(np.float64)


def _add_module(
    groups: np.ndarray,
    weights: np.ndarray,
    averages: np.ndarray,
    max_correlation: float,
    least: float,
) -> np.ndarray | None:
    """Return the settled averages with one more module, or None if none fits.

    A module fits if no two averages then correlate above ``max_correlation``
    and every module holds a weight of ``least``. Its places are the groups
    where a center would hold as much, tried in turn from the one that would
    lower the scatter most.
    """
    reductions, taken = _added_center_gains(groups, weights, averages)
    places = np.flatnonzero(taken >= least)
    places = places[np.argsort(-reductions[places], kind="stable")]
    for start in range(0, len(places), _CANDIDATES):
        settled, scatter, sizes = _settle_candidates(
            groups,
            weights,
            averages,
            places[start : start + _CANDIDATES],
            _SETTLING_STEPS,
        )
        for index in np.argsort(scatter, kind="stable"):
            if (
                sizes[index].min() >= least
                and _most_alike(settled[index])[0] <= max_correlation
            ):
                # A view would hold every candidate's averages.
                return np.array(settled[index])
    return None


def _grow_modules(
    groups: np.ndarray, weights: np.ndarray, max_correlation: float, least: float
) -> list[np.ndarray]:
    """Return the averages of one module, of two, and so on, until no further one fits."""
    averages = np.empty((1, groups.shape[1]), dtype=np.float64)
    _average_profiles(groups, weights, np.zeros(len(groups), dtype=np.int64), averages)
    grown = [averages]
    while True:
        shutdown_checkpoint()
        added = _add_module(groups, weights, grown[-1], max_correlation, least)
        if added is None:
            return grown
        grown.append(added)


def _settle_modules(
    profiles: np.ndarray, grown: list[np.ndarray], max_correlation: float, least: float
) -> np.ndarray:
    """Return the labels of the most modules in ``grown`` that also fit every profile.

    The averages come from small groups of the profiles, so they move when
    every profile joins the nearest.
    """
    for averages in reversed(grown):
        shutdown_checkpoint()
        labels, sizes, averages = _settle_profiles(profiles, averages, _SETTLING_STEPS)
        if sizes.min() >= least and _most_alike(averages)[0] <= max_correlation:
            break
    return labels


def _most_agreeing(groupings: list[np.ndarray]) -> np.ndarray:
    """Return the first of the groupings that agree best with the others.

    Agreement is the adjusted Rand index.
    """
    from sklearn.metrics import adjusted_rand_score

    agreement = np.zeros((len(groupings), len(groupings)), dtype=np.float64)
    for left in range(len(groupings)):
        for right in range(left):
            agreement[left, right] = agreement[right, left] = adjusted_rand_score(
                groupings[left], groupings[right]
            )
    # Exact sums, so that equal agreements tie in whatever order they are added.
    return groupings[int(np.argmax([fsum(row) for row in agreement]))]


def distinct_modules_bytes(n_profiles: int, n_bins: int) -> int:
    """Return the bytes that :func:`distinct_modules` holds beside the profiles.

    These are the standardized copy of the profiles and their order; for each
    profile its weight, its margin and its label in the grouping being
    settled, and its labels of every start; and the small groups of a start.
    """
    count, bins = max(0, int(n_profiles)), max(0, int(n_bins))
    return (count * (bins + 4 + _STARTS) + min(count, _SEED_GROUPS) * bins) * 8


def distinct_modules(
    profiles: np.ndarray, max_correlation: float, nthreads: int = 1
) -> np.ndarray:
    """Group profiles by shape into as many modules as have distinct averages.

    Each profile is standardized over its bins, so only its shape counts, and
    belongs to the module of its nearest average, as in k-means. From one
    module, modules are added one at a time, each where it lowers the
    profiles' scatter about their modules' averages most among the places
    where it fits: no two averages then correlate above ``max_correlation``,
    and every module holds at least 2% of the profiles, five at least. The
    search ends when no further module fits. There are at most 50.

    Which modules a search finds depends on the profiles that it starts from,
    so 15 starts search on their own. The modules of the one that agrees best
    with the others are returned.

    The starts are seeded, and the profiles they draw do not depend on the
    order of the rows, so the same profiles give the same modules in any
    order and for any ``nthreads``.

    Args:
        profiles: The features' profiles, features by bins, finite.
        max_correlation: The highest Pearson correlation between the averages
            of two modules, between 0 and 1.
        nthreads: The threads that compare profiles.

    Returns:
        Each feature's module, numbered from 1 by the median bin of its
        features' peaks, and modules whose medians tie by size, the larger
        first.

    Raises:
        ValueError: If ``profiles`` is not a finite matrix of at least one
            feature and three bins.
    """
    values = np.ascontiguousarray(profiles, dtype=np.float64)
    if values.ndim != 2 or not len(values) or values.shape[1] < _MIN_BINS:
        raise ValueError(
            "profiles must be a matrix of at least one feature and "
            f"{_MIN_BINS} bins; its shape is {values.shape}"
        )
    if not np.isfinite(values).all():
        raise ValueError("Feature profiles must be finite")
    shapes = values - values.mean(axis=1, keepdims=True)
    spread = np.sqrt(np.einsum("ij,ij->i", shapes, shapes) / shapes.shape[1])
    shapes /= np.where(spread > 0.0, spread, 1.0)[:, None]
    # Up to this many profiles, each is a group of its own, so that every
    # start would be the same.
    n_starts = _STARTS if len(shapes) > _SEED_GROUPS else 1
    least = max(_MODULE_FEATURES, _MODULE_SHARE * len(shapes))
    order = np.lexsort(shapes.T)
    groupings = []
    with numba_threads(nthreads):
        for seed in iter_progress(
            range(n_starts), desc="Grouping feature profiles", total=n_starts
        ):
            groups, weights = _small_groups(shapes, order, seed)
            grown = _grow_modules(groups, weights, max_correlation, least)
            groupings.append(_settle_modules(shapes, grown, max_correlation, least))
    labels = _most_agreeing(groupings)
    # Numbering needs about the memory that these hold.
    del shapes, groupings
    _, by_size = np.unique(labels, return_inverse=True)
    order = np.argsort(-np.bincount(by_size), kind="stable")
    ranks = np.empty(len(order), dtype=np.int64)
    ranks[order] = np.arange(1, len(order) + 1)
    return number_modules_by_peak(values, ranks[by_size])
