"""Feature modules whose number follows from the profiles along pseudotime.

Two questions replace a requested number of modules. Which features change
along pseudotime: a feature is kept when its profile varies more than the
noise of its cells makes it vary. How many shapes the kept profiles take:
modules are added one at a time, each where the profiles fit their module's
average worst, until the averages of two modules would correlate above a
limit.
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
    "ProfileWeights",
    "changing_profile_p_values",
    "changing_profiles",
    "distinct_modules",
    "distinct_modules_bytes",
    "profile_weights",
    "profile_weights_bytes",
    "require_profile_bins",
]

#: The false discovery rate among the features whose profiles change. At 5%,
#: the noise that passes can form small modules of its own.
CHANGING_PROFILE_FDR = 0.01
# With two bins every correlation of two profiles is 1 or -1.
_MIN_BINS = 3
# The small groups of alike profiles on which the modules are grown, so that
# growing them costs the same for any number of features.
_SEED_GROUPS = 200
_SEED_GROUP_STEPS = 5
# The starts whose modules are grown together. Each draws other profiles as
# the centers of its small groups.
_STARTS = 15
# The places tried for each added module.
_CANDIDATES = 12
# The steps after which the starts are compared, of the steps that the best
# one then settles in.
_TRIAL_STEPS = 10
_SETTLING_STEPS = 50
_BLOCK_ROWS = 256


@dataclass(frozen=True, slots=True)
class ProfileWeights:
    """The weights that average ordered cells into the bins of a smoothed profile.

    ``cells`` are the cells' positions in order of pseudotime. The bin ``b``
    averages the ordered cells from ``first_cells[b]`` on with the weights
    from ``starts[b]`` to ``starts[b + 1]`` of ``weights``. A bin shares cells
    with fewer than ``width`` bins after it. ``pair_shares`` weighs half the
    squared difference between each ordered cell and the next in the scatter
    that noise is expected to give the bins about their mean.
    """

    cells: np.ndarray
    first_cells: np.ndarray
    starts: np.ndarray
    weights: np.ndarray
    pair_shares: np.ndarray
    width: int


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


def profile_weights_bytes(
    n_cells: int, window_size: int, n_bins: int, nthreads: int
) -> int:
    """Return the most bytes that :func:`profile_weights` and the test on its weights hold.

    The bins hold each cell once and, on both sides of each bin, the cells
    that the smoothing window reaches; building them holds the weights twice
    beside eight values for each cell. The test then holds each thread's
    ordered values and their variances.
    """
    cells = int(n_cells)
    weights = cells + int(n_bins) * (int(window_size) + 2)
    return max(2 * weights + 8 * cells, weights + 2 * cells * (1 + int(nthreads))) * 8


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
    first_cells = np.empty(n_bins, dtype=np.int64)
    starts = np.zeros(n_bins + 1, dtype=np.int64)
    weights: list[np.ndarray] = []
    totals = np.zeros(n_cells, dtype=np.float64)
    squares = np.zeros(n_cells, dtype=np.float64)
    for index, part in enumerate(np.array_split(rows, n_bins)):
        low, high = int(first[part[0]]), int(stop[part[-1]])
        share = 1.0 / (stop[part] - first[part]) / len(part)
        steps = np.zeros(high - low + 1, dtype=np.float64)
        np.add.at(steps, first[part] - low, share)
        np.subtract.at(steps, stop[part] - low, share)
        values = np.cumsum(steps)[:-1]
        weights.append(values)
        first_cells[index] = low
        starts[index + 1] = starts[index] + len(values)
        totals[low:high] += values
        squares[low:high] += values * values
    ends = first_cells + np.diff(starts)
    sharing = np.searchsorted(first_cells, ends, side="left") - np.arange(n_bins)
    # A cell's variance is the mean of its two differences, or its only one.
    shares = squares - totals * totals / n_bins
    shares[1:-1] *= 0.5
    return ProfileWeights(
        cells=cells,
        first_cells=first_cells,
        starts=starts,
        weights=np.concatenate(weights),
        pair_shares=shares[:-1] + shares[1:],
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
def _profile_scatter(
    values: np.ndarray,
    cells: np.ndarray,
    first_cells: np.ndarray,
    starts: np.ndarray,
    weights: np.ndarray,
    pair_shares: np.ndarray,
    width: int,
) -> tuple[float, float, float, float, float]:
    """Return the scatter of one feature's profile and what its noise is expected to give.

    The variance of a cell's value is half the squared difference to a
    neighbor in pseudotime, averaged over its two neighbors.

    Returns:
        The sum of the squared distances of the bins to their mean; the trace
        of the noise's covariance of the bins about their mean, which is the
        sum expected from noise; the traces of that covariance's square and
        cube; and the sum of the squared parts that the pairs of neighbors
        contribute to the expected sum.
    """
    n_cells = len(cells)
    n_bins = len(first_cells)
    ordered = np.empty(n_cells, dtype=np.float64)
    variances = np.empty(n_cells, dtype=np.float64)
    # Measured from the first cell's value, so that equal values stay equal.
    origin = values[cells[0]]
    for index in range(n_cells):
        ordered[index] = values[cells[index]] - origin
    pairs = 0.0
    before = 0.5 * (ordered[1] - ordered[0]) ** 2
    variances[0] = before
    for index in range(n_cells - 1):
        after = 0.5 * (ordered[index + 1] - ordered[index]) ** 2
        if index:
            variances[index] = 0.5 * (before + after)
        pairs += (pair_shares[index] * after) ** 2
        before = after
    variances[n_cells - 1] = before
    profile = np.zeros(n_bins, dtype=np.float64)
    band = np.zeros((n_bins, width), dtype=np.float64)
    for left in range(n_bins):
        # Where the weight of the ordered cell 0 would be.
        left_start = starts[left] - first_cells[left]
        stop = first_cells[left] + starts[left + 1] - starts[left]
        for index in range(first_cells[left], stop):
            weight = weights[left_start + index]
            profile[left] += weight * ordered[index]
            band[left, 0] += weight * weight * variances[index]
        for right in range(left + 1, min(n_bins, left + width)):
            right_start = starts[right] - first_cells[right]
            for index in range(first_cells[right], stop):
                band[left, right - left] += (
                    weights[left_start + index]
                    * weights[right_start + index]
                    * variances[index]
                )
    center = profile.sum() / n_bins
    scatter = 0.0
    for index in range(n_bins):
        scatter += (profile[index] - center) ** 2
    trace, square, cube = _band_traces(band)
    return scatter, trace, square, cube, pairs


@njit(cache=True, parallel=True, nogil=True)
def _profile_scatters(
    values: np.ndarray,
    cells: np.ndarray,
    first_cells: np.ndarray,
    starts: np.ndarray,
    weights: np.ndarray,
    pair_shares: np.ndarray,
    width: int,
) -> np.ndarray:
    """Return :func:`_profile_scatter` of each row, features by its five values."""
    scatters = np.empty((values.shape[0], 5), dtype=np.float64)
    for row in prange(values.shape[0]):
        scatters[row] = _profile_scatter(
            values[row], cells, first_cells, starts, weights, pair_shares, width
        )
    return scatters


def changing_profile_p_values(
    values: np.ndarray, weights: ProfileWeights, nthreads: int = 1
) -> np.ndarray:
    """Test whether each feature's profile varies more than noise makes it vary.

    ``values`` is features by cells. A profile of cells without a pattern
    still varies, because each bin averages a limited number of noisy cells.
    The differences between neighbors in pseudotime, which a gradual change
    leaves out, give the noise of each cell, and with the cells' weights the
    covariance of the bins from noise alone. The variance of the profile over
    the variance that this covariance expects is held against an F
    distribution. Its degrees of freedom above match the first three moments
    of a sum of squares with that covariance, and those below the precision of
    the noise's estimate, so each feature has its own: noise that changes
    along pseudotime, as with the cells' total counts, and values in a few
    cells leave fewer of them.

    Returns:
        The probability of at least the feature's variance without a pattern.
    """
    rows = np.ascontiguousarray(values, dtype=np.float64)
    with numba_threads(nthreads):
        scatters = _profile_scatters(
            rows,
            weights.cells,
            weights.first_cells,
            weights.starts,
            weights.weights,
            weights.pair_shares,
            weights.width,
        )
    # Without noise all values are equal, which is no pattern.
    p_values = np.ones(len(scatters), dtype=np.float64)
    noisy = scatters[:, 1] > 0.0
    scatter, trace, square, cube, pairs = scatters[noisy].T
    spread = square / trace**2
    above = spread**3 / (cube / trace**3) ** 2
    ratio = 1.0 + (scatter / trace - 1.0) / np.sqrt(above * spread)
    below = 2.0 * trace**2 / pairs
    p_values[noisy] = f_distribution.sf(np.maximum(ratio, 0.0), above, below)
    return p_values


def changing_profiles(p_values: np.ndarray) -> np.ndarray:
    """Return which features have a profile that changes, at a false discovery rate of 1%.

    ``p_values`` are those of :func:`changing_profile_p_values`, NaN for
    features that are not tested, which are not among those returned.
    """
    return np.asarray(
        np.nan_to_num(adjust_pvalues(p_values), nan=1.0) <= CHANGING_PROFILE_FDR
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


def _small_groups(profiles: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Return the averages and the sizes of small groups of alike profiles.

    The groups start from profiles drawn with ``seed``. Few profiles are each
    a group of their own.
    """
    if len(profiles) <= _SEED_GROUPS:
        return profiles, np.ones(len(profiles), dtype=np.float64)
    drawn = np.random.default_rng(seed).choice(
        len(profiles), _SEED_GROUPS, replace=False
    )
    _, sizes, groups, _ = _settle_profiles(
        profiles, profiles[np.sort(drawn)], _SEED_GROUP_STEPS
    )
    return groups[sizes > 0], sizes[sizes > 0].astype(np.float64)


def _add_module(
    groups: np.ndarray, weights: np.ndarray, averages: np.ndarray
) -> np.ndarray:
    """Return the settled averages with one more module, from the best of several places."""
    reductions = _scatter_reductions(groups, weights, averages)
    candidates = np.argsort(-reductions, kind="stable")[:_CANDIDATES]
    settled, scatter = _settle_candidates(
        groups, weights, averages, candidates, _SETTLING_STEPS
    )
    # A view would hold every candidate's averages.
    return np.array(settled[int(np.argmin(scatter))])


def _grow_modules(
    profiles: np.ndarray, max_correlation: float, n_starts: int
) -> list[np.ndarray]:
    """Add modules to every start until two averages correlate above the limit.

    How alike the two closest modules are depends on the small groups that a
    start is grown from, so the mean over the starts is held against the limit.

    Returns:
        Each start's averages, with the last number of modules within the limit.
    """
    starts = [_small_groups(profiles, seed) for seed in range(n_starts)]
    grown = []
    for groups, weights in starts:
        averages = np.empty((1, profiles.shape[1]), dtype=np.float64)
        everything = np.zeros(len(groups), dtype=np.int64)
        _average_profiles(groups, weights, everything, averages)
        grown.append(averages)
    while len(grown[0]) < min(len(groups) for groups, _ in starts):
        shutdown_checkpoint()
        added = [
            _add_module(groups, weights, averages)
            for (groups, weights), averages in zip(starts, grown, strict=True)
        ]
        alike = sum(_most_alike(averages)[0] for averages in added) / n_starts
        if alike > max_correlation:
            break
        grown = added
    return grown


def _settle_modules(
    profiles: np.ndarray, averages: np.ndarray, max_correlation: float, steps: int
) -> tuple[np.ndarray, np.ndarray, float]:
    """Settle averages on every profile, within the limit.

    Settling every profile moves the averages that the small groups gave. For
    as long as the two most alike correlate above the limit, one of them is
    dropped and its profiles join the nearest of the others.

    Returns:
        Each profile's label, the averages that have profiles, and the
        profiles' scatter about them.
    """
    while True:
        shutdown_checkpoint()
        labels, sizes, averages, scatter = _settle_profiles(profiles, averages, steps)
        averages = averages[sizes > 0]
        alike, _, dropped = _most_alike(averages)
        if alike <= max_correlation:
            return labels, averages, scatter
        averages = np.delete(averages, dropped, axis=0)


def distinct_modules_bytes(n_profiles: int, n_bins: int) -> int:
    """Return the bytes that :func:`distinct_modules` holds beside the profiles.

    These are the standardized copy of the profiles; for each profile its
    weight, its distance, and its label in the grouping being settled and in
    the one before it; and the small groups of every start.
    """
    count, bins = max(0, int(n_profiles)), max(0, int(n_bins))
    groups = _STARTS * _SEED_GROUPS if count > _SEED_GROUPS else 0
    return (count * (bins + 4) + groups * bins) * 8


def distinct_modules(
    profiles: np.ndarray, max_correlation: float, nthreads: int = 1
) -> np.ndarray:
    """Group profiles by shape into as many modules as have distinct averages.

    Each profile is standardized over its bins, so only its shape counts.
    From one module, modules are added one at a time where that lowers the
    profiles' scatter about their modules' averages most, and every profile
    joins the module of its nearest average, as in k-means. The number of
    modules is the last before the averages of the two most alike correlate
    above ``max_correlation``. How alike they are depends on the profiles that
    a start is grown from, so 15 starts are grown together and the mean of
    their highest correlations decides. Of the starts with the most modules
    within the limit, the one with the least scatter is returned. No
    two of its modules' averages correlate above the limit, and there are at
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
    with numba_threads(nthreads):
        grown = _grow_modules(shapes, max_correlation, n_starts)
        trials = (
            _settle_modules(shapes, averages, max_correlation, _TRIAL_STEPS)[1:]
            for averages in iter_progress(
                grown, desc="Grouping feature profiles", total=n_starts
            )
        )
        # The most modules, and of those the least scatter.
        averages, _ = min(trials, key=lambda trial: (-len(trial[0]), trial[1]))
        labels, _, _ = _settle_modules(
            shapes, averages, max_correlation, _SETTLING_STEPS
        )
    # Numbering needs about the memory that these hold.
    del shapes, grown
    _, by_size = np.unique(labels, return_inverse=True)
    order = np.argsort(-np.bincount(by_size), kind="stable")
    ranks = np.empty(len(order), dtype=np.int64)
    ranks[order] = np.arange(1, len(order) + 1)
    return number_modules_by_peak(values, ranks[by_size])
