"""Modules of features whose profiles have alike shapes, as many as have distinct averages.

Modules are added one at a time, for as long as one fits that holds enough
features and whose average does not correlate with another's above a limit.
Modules along pseudotime and gene programs across groups of cells are both
found this way.
"""

from collections.abc import Iterable
from math import fsum

import numpy as np
from numba import prange

from ..utils.numba import njit, numba_threads
from ..utils.progress import iter_progress
from ..utils.shutdown import shutdown_checkpoint

__all__ = ["find_modules", "find_modules_bytes", "standardized_shapes"]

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


def standardized_shapes(profiles: np.ndarray) -> np.ndarray:
    """Return profiles, features by bins, each with mean 0 and variance 1 over its bins.

    A constant profile, which has no shape, becomes zeros.
    """
    shapes = profiles - profiles.mean(axis=1, keepdims=True)
    spread = np.sqrt(np.einsum("ij,ij->i", shapes, shapes) / shapes.shape[1])
    shapes /= np.where(spread > 0.0, spread, 1.0)[:, None]
    return np.asarray(shapes)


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


def find_modules_bytes(n_profiles: int, n_bins: int) -> int:
    """Return the bytes that :func:`find_modules` holds beside the shapes.

    These are their order; for each profile its weight, its margin and its
    label in the grouping being settled, and its labels of every start; and
    the small groups of a start.
    """
    count, bins = max(0, int(n_profiles)), max(0, int(n_bins))
    return (count * (4 + _STARTS) + min(count, _SEED_GROUPS) * bins) * 8


def find_modules(
    shapes: np.ndarray,
    max_correlation: float,
    *,
    min_size: int = _MODULE_FEATURES,
    order: np.ndarray | None = None,
    nthreads: int = 1,
    description: str | None = None,
) -> np.ndarray:
    """Group profiles by shape into as many modules as have distinct averages.

    Each profile belongs to the module of its nearest average, as in k-means.
    From one module, modules are added one at a time, each where it lowers the
    profiles' scatter about their modules' averages most among the places
    where it fits: no two averages then correlate above ``max_correlation``,
    and every module holds at least 2% of the profiles, and no fewer than five
    or ``min_size``. The search ends when no further module fits. There are at
    most 50.

    Which modules a search finds depends on the profiles that it starts from,
    so 15 starts search on their own. The modules of the one that agrees best
    with the others are returned.

    The starts are seeded, and the profiles they draw do not depend on the
    order of the rows, so the same profiles give the same modules in any
    order and for any ``nthreads``.

    Args:
        shapes: The profiles, features by bins, as :func:`standardized_shapes`
            returns them, or other coordinates of them that add up to zero.
        max_correlation: The highest Pearson correlation between the averages
            of two modules, between 0 and 1.
        min_size: The fewest profiles of a module.
        order: The rows in an order that does not depend on theirs, from which
            the starts draw. The order of the profiles' values when omitted.
        nthreads: The threads that compare profiles.
        description: What a progress bar over the starts says. Omitted, there
            is none.

    Returns:
        Each profile's module, numbered from 1 by size, the largest first.
    """
    # Up to this many profiles, each is a group of its own, so that every
    # start would be the same.
    n_starts = _STARTS if len(shapes) > _SEED_GROUPS else 1
    least = max(_MODULE_FEATURES, min_size, _MODULE_SHARE * len(shapes))
    if order is None:
        order = np.lexsort(shapes.T)
    starts: Iterable[int] = range(n_starts)
    if description is not None:
        starts = iter_progress(starts, desc=description, total=n_starts)
    groupings = []
    with numba_threads(nthreads):
        for seed in starts:
            groups, weights = _small_groups(shapes, order, seed)
            grown = _grow_modules(groups, weights, max_correlation, least)
            groupings.append(_settle_modules(shapes, grown, max_correlation, least))
    _, by_size = np.unique(_most_agreeing(groupings), return_inverse=True)
    order = np.argsort(-np.bincount(by_size), kind="stable")
    ranks = np.empty(len(order), dtype=np.int64)
    ranks[order] = np.arange(1, len(order) + 1)
    return ranks[by_size]
