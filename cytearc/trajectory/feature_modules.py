"""Feature modules whose number follows from the profiles along pseudotime.

Two questions replace a requested number of modules. Which features have a
profile at all: the ordered cells are split into two halves, and a feature is
kept when its profiles in the two halves agree more than noise would. How many
shapes the kept profiles take: modules are added one at a time, each where the
profiles fit their module's average worst, until the averages of two modules
would correlate above a limit.
"""

from dataclasses import dataclass

import numpy as np
from numba import prange
from scipy.stats import f as f_distribution

from ..features.statistical import adjust_pvalues
from ..utils.numba import njit, numba_threads
from ..utils.progress import iter_progress
from ..utils.shutdown import shutdown_checkpoint
from .feature_dynamics import number_modules_by_peak

__all__ = [
    "HalfProfileBins",
    "distinct_modules",
    "distinct_modules_bytes",
    "half_profile_bins",
    "half_profile_bins_bytes",
    "repeated_profile_p_values",
    "repeated_profiles",
    "require_half_profiles",
]

#: The false discovery rate among the features whose profiles repeat. At 5%,
#: the noise that passes can form small modules of its own.
REPEATED_PROFILE_FDR = 0.01
# With two bins every correlation of two profiles is 1 or -1.
_MIN_BINS = 3
# The small groups of alike profiles on which the modules are grown, so that
# growing them costs the same for any number of features.
_SEED_GROUPS = 200
_SEED_GROUP_STEPS = 5
# The starts whose median count is the number of modules. Each draws other
# profiles as the centers of its small groups.
_STARTS = 9
# The places tried for each added module, and the modules grown beyond the
# limit, so that a start holds the median count when its own is smaller.
_CANDIDATES = 12
_EXTRA_MODULES = 3
_SETTLING_STEPS = 50
_BLOCK_ROWS = 256


@dataclass(frozen=True, slots=True)
class HalfProfileBins:
    """The weights that average cells into the bins of two half profiles.

    The entries ``starts[half, b]`` to ``starts[half, b + 1]`` of ``cells``
    and ``weights`` are the positions and weights of the cells of bin ``b``.
    ``degrees_of_freedom`` counts the independent values among the smoothed
    bins of a profile that is only noise.
    """

    starts: np.ndarray
    cells: np.ndarray
    weights: np.ndarray
    degrees_of_freedom: float


def require_half_profiles(n_cells: int, n_bins: int) -> None:
    """Refuse cells and bins that cannot give two half profiles to compare.

    Raises:
        ValueError: If there are fewer than three bins, or fewer cells in a
            half than bins.
    """
    if n_bins < _MIN_BINS:
        raise ValueError(
            f"n_clusters='auto' compares profiles of at least {_MIN_BINS} bins; "
            f"chunk_size gives {n_bins}"
        )
    if n_cells // 2 < n_bins:
        raise ValueError(
            "n_clusters='auto' compares each feature's profiles in two halves of "
            f"the cells, which needs at least {2 * n_bins} cells for {n_bins} "
            f"bins; pseudotime scored {n_cells}. Lower chunk_size or pass a "
            "number as n_clusters"
        )


def half_profile_bins_bytes(n_cells: int, window_size: int, n_bins: int) -> int:
    """Return the most bytes that :func:`half_profile_bins` holds and returns.

    A half's bins hold its cells once and, on both sides of each bin, the
    cells that the smoothing window reaches. Building them holds each part
    twice.
    """
    entries = int(n_cells) + int(n_bins) * (int(window_size) + 2)
    return 2 * entries * 16


def half_profile_bins(
    ordered_cells: np.ndarray, window_size: int, n_bins: int
) -> HalfProfileBins:
    """Return the bins of the profiles of every other cell and of the cells between.

    ``ordered_cells`` are the cells' positions in order of pseudotime. Taking
    every other cell gives both halves the same stretch of pseudotime. In
    each half, a bin averages its cells after the centered rolling mean of
    :func:`~cytearc.trajectory.feature_dynamics.aggregate_feature_profiles`,
    over a window of half as many cells, so it spans the same pseudotime.
    """
    ordered = np.asarray(ordered_cells, dtype=np.int64)
    require_half_profiles(len(ordered), n_bins)
    starts = np.zeros((2, n_bins + 1), dtype=np.int64)
    cells: list[np.ndarray] = []
    weights: list[np.ndarray] = []
    covariance = np.zeros((n_bins, n_bins), dtype=np.float64)
    position = 0
    for half in range(2):
        members = ordered[half::2]
        rows = np.arange(len(members))
        window = min(max(1, round(window_size / 2)), len(members))
        first = np.maximum(0, rows - (window - 1) // 2)
        stop = np.minimum(len(members), rows + window // 2 + 1)
        reached: list[tuple[int, np.ndarray]] = []
        starts[half, 0] = position
        for index, bin_rows in enumerate(np.array_split(rows, n_bins)):
            low, high = int(first[bin_rows[0]]), int(stop[bin_rows[-1]])
            share = 1.0 / (stop[bin_rows] - first[bin_rows]) / len(bin_rows)
            steps = np.zeros(high - low + 1, dtype=np.float64)
            np.add.at(steps, first[bin_rows] - low, share)
            np.subtract.at(steps, stop[bin_rows] - low, share)
            values = np.cumsum(steps)[:-1]
            cells.append(members[low:high])
            weights.append(values)
            reached.append((low, values))
            position += len(values)
            starts[half, index + 1] = position
        # Two bins of white noise covary by the weights of the cells they share.
        for left in range(n_bins):
            low, values = reached[left]
            for right in range(left, n_bins):
                other_low, other = reached[right]
                shared = low + len(values) - other_low
                if shared <= 0:
                    break
                overlap = float(
                    values[other_low - low :][: len(other)] @ other[:shared]
                )
                covariance[left, right] += overlap
                if right != left:
                    covariance[right, left] += overlap
    # Profiles are compared about their own means.
    covariance -= covariance.mean(axis=0)
    covariance -= covariance.mean(axis=1, keepdims=True)
    # Satterthwaite's count: a variance of values with this covariance has the
    # mean and variance of a chi-squared variable with these degrees of freedom.
    degrees = float(np.trace(covariance) ** 2 / np.square(covariance).sum())
    return HalfProfileBins(
        starts=starts,
        cells=np.concatenate(cells),
        weights=np.concatenate(weights),
        degrees_of_freedom=degrees,
    )


@njit(cache=True, parallel=True, nogil=True)
def _agreement_ratios(
    values: np.ndarray, starts: np.ndarray, cells: np.ndarray, weights: np.ndarray
) -> np.ndarray:
    """Return, for each row, the variance of its two half profiles' mean over that of half their difference."""
    n_bins = starts.shape[1] - 1
    ratios = np.empty(values.shape[0], dtype=np.float64)
    for row in prange(values.shape[0]):
        mean = np.empty(n_bins, dtype=np.float64)
        difference = np.empty(n_bins, dtype=np.float64)
        for index in range(n_bins):
            first = 0.0
            for entry in range(starts[0, index], starts[0, index + 1]):
                first += weights[entry] * values[row, cells[entry]]
            second = 0.0
            for entry in range(starts[1, index], starts[1, index + 1]):
                second += weights[entry] * values[row, cells[entry]]
            mean[index] = first + second
            difference[index] = first - second
        mean_center = 0.0
        difference_center = 0.0
        for index in range(n_bins):
            mean_center += mean[index]
            difference_center += difference[index]
        mean_center /= n_bins
        difference_center /= n_bins
        agreement = 0.0
        noise = 0.0
        for index in range(n_bins):
            agreement += (mean[index] - mean_center) ** 2
            noise += (difference[index] - difference_center) ** 2
        if noise > 0.0:
            ratios[row] = agreement / noise
        else:
            ratios[row] = np.inf if agreement > 0.0 else 0.0
    return ratios


def repeated_profile_p_values(
    values: np.ndarray, bins: HalfProfileBins, nthreads: int = 1
) -> np.ndarray:
    """Test whether each feature's profile repeats in both halves of the cells.

    ``values`` is features by cells. The mean of a feature's two half
    profiles holds its profile and noise, and half their difference holds
    noise alone, of the same size, because the halves share no cell. The
    ratio of their variances therefore follows an F distribution for a
    feature without a profile, with the bins' degrees of freedom above and
    below, whatever the feature's expression and noise.

    Returns:
        The probability of at least the feature's ratio without a profile.
    """
    rows = np.ascontiguousarray(values, dtype=np.float64)
    with numba_threads(nthreads):
        ratios = _agreement_ratios(rows, bins.starts, bins.cells, bins.weights)
    degrees = bins.degrees_of_freedom
    return np.asarray(f_distribution.sf(ratios, degrees, degrees), dtype=np.float64)


def repeated_profiles(p_values: np.ndarray) -> np.ndarray:
    """Return which features have a profile that repeats, at a false discovery rate of 1%.

    ``p_values`` are those of :func:`repeated_profile_p_values`, NaN for
    features that are not tested, which are not among those returned.
    """
    return np.asarray(
        np.nan_to_num(adjust_pvalues(p_values), nan=1.0) <= REPEATED_PROFILE_FDR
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
    labels: np.ndarray,
    distances: np.ndarray,
) -> int:
    """Assign each profile to its nearest center and return how many moved."""
    n_profiles = profiles.shape[0]
    n_blocks = (n_profiles + _BLOCK_ROWS - 1) // _BLOCK_ROWS
    bin_centers = centers.T.copy()
    moved = np.zeros(n_blocks, dtype=np.int64)
    for block in prange(n_blocks):
        scratch = np.empty(centers.shape[0], dtype=np.float64)
        for row in range(
            block * _BLOCK_ROWS, min(n_profiles, (block + 1) * _BLOCK_ROWS)
        ):
            nearest = _nearest_center(profiles[row], bin_centers, scratch)
            if labels[row] != nearest:
                labels[row] = nearest
                moved[block] += 1
            distances[row] = scratch[nearest]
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
) -> float:
    """Settle ``centers`` in place on the weighted groups and return their scatter."""
    labels = np.full(groups.shape[0], -1, dtype=np.int64)
    scratch = np.empty(centers.shape[0], dtype=np.float64)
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
        _average_profiles(groups, weights, labels, centers)
    return scatter


@njit(cache=True, parallel=True, nogil=True)
def _settle_candidates(
    groups: np.ndarray,
    weights: np.ndarray,
    centers: np.ndarray,
    candidates: np.ndarray,
    steps: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Settle ``centers`` with each candidate group added as one more center."""
    n_centers, n_bins = centers.shape
    settled = np.empty((len(candidates), n_centers + 1, n_bins), dtype=np.float64)
    scatter = np.empty(len(candidates), dtype=np.float64)
    for index in prange(len(candidates)):
        settled[index, :n_centers] = centers
        settled[index, n_centers] = groups[candidates[index]]
        scatter[index] = _settle_groups(groups, weights, settled[index], steps)
    return settled, scatter


@njit(cache=True, parallel=True, nogil=True)
def _scatter_reductions(
    groups: np.ndarray, weights: np.ndarray, centers: np.ndarray
) -> np.ndarray:
    """Return how far a center placed at each group would lower the weighted scatter."""
    n_groups, n_bins = groups.shape
    nearest = np.full(n_groups, np.inf, dtype=np.float64)
    for group in range(n_groups):
        for center in range(centers.shape[0]):
            distance = 0.0
            for index in range(n_bins):
                distance += (groups[group, index] - centers[center, index]) ** 2
            nearest[group] = min(nearest[group], distance)
    reductions = np.empty(n_groups, dtype=np.float64)
    for place in prange(n_groups):
        reduction = 0.0
        for group in range(n_groups):
            distance = 0.0
            for index in range(n_bins):
                distance += (groups[group, index] - groups[place, index]) ** 2
            if distance < nearest[group]:
                reduction += weights[group] * (nearest[group] - distance)
        reductions[place] = reduction
    return reductions


@njit(cache=True, nogil=True)
def _highest_correlation(averages: np.ndarray) -> float:
    """Return the correlation of the two most alike averages, -1 with fewer than two."""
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
    for left in range(n_averages):
        for right in range(left + 1, n_averages):
            product = 0.0
            for index in range(n_bins):
                product += centered[left, index] * centered[right, index]
            scale = norms[left] * norms[right]
            if scale > 0.0:
                highest = max(highest, product / scale)
    return highest


def _settle_profiles(
    profiles: np.ndarray, centers: np.ndarray, steps: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Assign profiles to centers and move the centers to their profiles' means in turn.

    Returns:
        Each profile's label, each center's profiles, the averages, and the
        sum of the profiles' squared distances to their averages.
    """
    centers = centers.copy()
    ones = np.ones(len(profiles), dtype=np.float64)
    labels = np.full(len(profiles), -1, dtype=np.int64)
    distances = np.empty(len(profiles), dtype=np.float64)
    for _ in range(steps):
        if not _assign_profiles(profiles, centers, labels, distances):
            break
        _average_profiles(profiles, ones, labels, centers)
    sizes = np.bincount(labels, minlength=len(centers))
    return labels, sizes, centers, float(np.add.accumulate(distances)[-1])


def _grow_modules(
    profiles: np.ndarray, max_correlation: float, seed: int
) -> tuple[int, list[np.ndarray]]:
    """Add modules to one start until two averages correlate above the limit.

    Returns:
        The number of modules before the first that passes the limit, and the
        averages of one module, two modules, and so on, some beyond it.
    """
    n_profiles = len(profiles)
    if n_profiles > _SEED_GROUPS:
        drawn = np.random.default_rng(seed).choice(
            n_profiles, _SEED_GROUPS, replace=False
        )
        _, sizes, groups, _ = _settle_profiles(
            profiles, profiles[np.sort(drawn)], _SEED_GROUP_STEPS
        )
        groups = groups[sizes > 0]
        weights = sizes[sizes > 0].astype(np.float64)
    else:
        groups = profiles
        weights = np.ones(n_profiles, dtype=np.float64)
    centers = np.empty((1, profiles.shape[1]), dtype=np.float64)
    _average_profiles(groups, weights, np.zeros(len(groups), dtype=np.int64), centers)
    grown = [centers]
    count = 0
    while len(centers) < len(groups):
        reductions = _scatter_reductions(groups, weights, centers)
        candidates = np.argsort(-reductions, kind="stable")[:_CANDIDATES]
        settled, scatter = _settle_candidates(
            groups, weights, centers, candidates, _SETTLING_STEPS
        )
        # A view would hold every candidate's centers.
        centers = settled[int(np.argmin(scatter))].copy()
        grown.append(centers)
        if not count and _highest_correlation(centers) > max_correlation:
            count = len(centers) - 1
        if count and len(centers) >= count + _EXTRA_MODULES:
            break
    return count or len(grown), grown


def distinct_modules_bytes(n_profiles: int, n_bins: int) -> int:
    """Return the bytes that :func:`distinct_modules` holds beside the profiles.

    These are the standardized copy of the profiles, and for each profile its
    weight, its distance, and its label in the grouping being settled, in the
    best one so far and in the result. The averages kept while modules are
    added are not counted: their number does not follow the profiles', and
    the at most 200 modules of nine starts hold 72 MB over 50 bins.
    """
    return max(0, int(n_profiles)) * (max(0, int(n_bins)) + 5) * 8


def distinct_modules(
    profiles: np.ndarray, max_correlation: float, nthreads: int = 1
) -> np.ndarray:
    """Group profiles by shape into as many modules as have distinct averages.

    Each profile is standardized over its bins, so only its shape counts.
    From one module, modules are added one at a time where that lowers the
    profiles' scatter about their modules' averages most, and every profile
    joins the module of its nearest average, as in k-means. The number of
    modules is the last before the averages of two modules correlate above
    ``max_correlation``. It depends on the profiles that a start is grown
    from, so nine starts are grown and their median count taken, and of the
    groupings with that count, the one with the least scatter. No two of the
    returned modules' averages correlate above the limit, and there are at
    most 200 of them.

    The starts are seeded and every sum runs in a fixed order, so the same
    profiles give the same modules for any ``nthreads``.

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
    best: tuple[float, np.ndarray] | None = None
    with numba_threads(nthreads):
        starts = []
        for seed in iter_progress(
            range(n_starts), desc="Grouping feature profiles", total=n_starts
        ):
            shutdown_checkpoint()
            starts.append(_grow_modules(shapes, max_correlation, seed))
        count = int(np.median([found for found, _ in starts]))
        while best is None:
            for _, grown in starts:
                if len(grown) < count:
                    continue
                shutdown_checkpoint()
                labels, sizes, averages, scatter = _settle_profiles(
                    shapes, grown[count - 1], _SETTLING_STEPS
                )
                # Settling every profile moves the averages that the groups gave.
                if _highest_correlation(averages[sizes > 0]) > max_correlation:
                    continue
                if best is None or scatter < best[0]:
                    best = (scatter, labels)
            count -= 1
    # Numbering needs about the memory that these hold.
    del shapes, starts
    _, by_size = np.unique(best[1], return_inverse=True)
    order = np.argsort(-np.bincount(by_size), kind="stable")
    ranks = np.empty(len(order), dtype=np.int64)
    ranks[order] = np.arange(1, len(order) + 1)
    return number_modules_by_peak(values, ranks[by_size])
