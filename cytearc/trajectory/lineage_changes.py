"""Which features change along each lineage of a fate map, by how much, and where their profiles peak.

The test of :mod:`~cytearc.trajectory.feature_changes` for cells that may
belong to several lineages, each by its fate probability. Three things differ
from one order of cells. The noise of a cell is measured against the cells
before it in the lineages that it may belong to. A cell enters the profile of
every lineage that it may belong to, so what the cells of other lineages may
bring into a profile is estimated, and does not count as a change. And the
bins of a small lineage average many cells before it parts from the others and
few at its end, so they are tested twice, counting alike and by how precisely
each is known.
"""

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, fields
from typing import Any, Self

import numpy as np
from numba import prange
from scipy.sparse import csc_matrix

from ..utils.numba import njit, numba_threads
from .feature_changes import (
    ProfileChanges,
    alike_features,
    log2_fold_changes,
    noise_levels,
    scatter_evidence,
)
from .lineages import (
    LINEAGE_OK,
    _block_profiles,
    _check_block,
    adjust_lineage_p_values,
    bin_operator_bytes,
    bin_smoothing_matrix,
    equal_mass_bin_operator,
)

__all__ = [
    "LineageNoise",
    "LineageWeights",
    "lineage_evidence",
    "lineage_noise_bytes",
    "lineage_profile_changes",
    "lineage_weights",
    "stream_lineage_noise",
]

# The stretches of cells along pseudotime, each as noisy as its cells are.
_STRETCHES = 50
# How often what the lineages bring into each other's profiles is estimated.
_ESTIMATES = 5
# Halving the values of a profile this often finds its level to the last digits.
_HALVINGS = 60


@dataclass(frozen=True, slots=True)
class LineageWeights:
    """How the cells of a fate map enter the smoothed profiles of its lineages, and their noise with them.

    ``cells`` are the cells' positions in order of pseudotime, ``weights``
    their fate weights in that order, cells by lineages, and the ordered cells
    from ``edges[s]`` to ``edges[s + 1]`` the stretch ``s``. ``tested`` are the
    columns of the lineages that are tested.

    ``operator`` averages the cells, in their given order, into the bins of
    every lineage, one lineage after the other. ``smoothing`` averages the
    bins of a lineage. For the tested lineages, ``bin_pseudotime`` holds the
    mean pseudotime of each bin, and ``totals`` the weight. ``precisions`` is
    one over the variance of each smoothed bin when all cells are as noisy, 1
    on average. ``leaks`` gives what the cells of other lineages bring into
    the smoothed bins of the tested lineages, one after the other, from the
    bins of every lineage.

    Two bins of a tested lineage share the noise of the cells that are in
    both. ``pairs`` holds those that share any, as their position in an array
    of tested lineages by bins by bins, with the stretch of the cells and the
    sum of their products of weights.
    """

    cells: np.ndarray
    weights: np.ndarray
    edges: np.ndarray
    tested: np.ndarray
    operator: csc_matrix
    smoothing: np.ndarray
    bin_pseudotime: np.ndarray
    totals: np.ndarray
    precisions: np.ndarray
    leaks: np.ndarray
    pairs: np.ndarray
    pair_stretches: np.ndarray
    pair_products: np.ndarray

    def bin_covariances(self, levels: np.ndarray) -> np.ndarray:
        """Return the covariance of each tested lineage's bins when a cell's variance is the level of its stretch."""
        n_tested, n_bins = self.precisions.shape
        shared = self.pair_products * levels[self.pair_stretches]
        return np.bincount(
            self.pairs, shared, minlength=n_tested * n_bins * n_bins
        ).reshape(n_tested, n_bins, n_bins)


@dataclass(frozen=True, slots=True)
class LineageNoise:
    """What :func:`lineage_evidence` needs of each feature, a row for each.

    ``lowest`` is the feature's lowest value and ``seen`` the number of cells
    above it. ``variances`` and ``values`` sum over each stretch the variances
    of the cells and their values above the lowest.

    The others have a column for each tested lineage. ``means`` is the
    weighted mean above the lowest value, and ``expressing`` the weight of the
    cells whose value is above zero. ``lineage_variances`` sums the cells'
    variances, each times the square of its fate weight, as it enters the
    variance of a mean, and ``lineage_squares`` the squares of these.
    ``lineage_values`` sums the values with the same weights over each stretch.

    ``profiles`` holds the smoothed profile, bin by bin, and ``scatters`` the
    least sum of the squared distances between one level and its bins, from
    each of which any part of what the cells of other lineages bring in may be
    taken: first with bins that count alike, then with bins that count by
    their precision.
    """

    lowest: np.ndarray
    seen: np.ndarray
    variances: np.ndarray
    values: np.ndarray
    means: np.ndarray
    expressing: np.ndarray
    lineage_variances: np.ndarray
    lineage_squares: np.ndarray
    lineage_values: np.ndarray
    profiles: np.ndarray
    scatters: np.ndarray

    @classmethod
    def zeros(
        cls, n_features: int, n_tested: int, n_stretches: int, n_bins: int
    ) -> Self:
        """Return the record of ``n_features`` features before any is read."""
        tested = (n_features, n_tested)
        return cls(
            lowest=np.zeros(n_features),
            seen=np.zeros(n_features, dtype=np.int64),
            variances=np.zeros((n_features, n_stretches)),
            values=np.zeros((n_features, n_stretches)),
            means=np.zeros(tested),
            expressing=np.zeros(tested),
            lineage_variances=np.zeros(tested),
            lineage_squares=np.zeros(tested),
            lineage_values=np.zeros((*tested, n_stretches)),
            profiles=np.zeros((*tested, n_bins)),
            scatters=np.zeros((*tested, 2)),
        )

    def rows(self, start: int, stop: int) -> Self:
        """Return views of the features from ``start`` to ``stop``."""
        return type(self)(
            **{
                field.name: getattr(self, field.name)[start:stop]
                for field in fields(self)
            }
        )


@njit(cache=True, nogil=True)
def _stretch_products(
    indptr: np.ndarray,
    indices: np.ndarray,
    data: np.ndarray,
    cells: np.ndarray,
    weights: np.ndarray,
    n_bins: int,
    shared: np.ndarray,
    brought: np.ndarray,
) -> None:
    """Add to ``shared`` and ``brought`` what the ``cells`` of one stretch give.

    ``shared`` sums over the cells the products of their weights in two bins
    of each lineage, as ``indptr``, ``indices`` and ``data`` store them by
    cell in the rows of the operator. ``brought`` gives for each bin how much
    more its cells are expected to hold than cells of its own lineage would,
    as weights of the bins of every lineage. A cell is expected to hold the
    mean of the lineages' profiles at its place in each, weighted by its fate
    weights.
    """
    for place in range(len(cells)):
        first = indptr[cells[place]]
        stop = indptr[cells[place] + 1]
        belonging = weights[place].sum()
        totals = np.zeros(weights.shape[1], dtype=np.float64)
        for entry in range(first, stop):
            totals[indices[entry] // n_bins] += data[entry]
        for left in range(first, stop):
            row = indices[left]
            lineage = row // n_bins
            others = belonging - weights[place, lineage]
            for right in range(first, stop):
                column = indices[right]
                other = column // n_bins
                product = data[left] * data[right]
                share = product / totals[other]
                if other == lineage:
                    shared[lineage, row % n_bins, column % n_bins] += product
                    brought[row, column] -= share * others
                else:
                    brought[row, column] += share * weights[place, other]


def lineage_weights(
    ordering: np.ndarray,
    fates: np.ndarray,
    tested: np.ndarray,
    n_bins: int,
    smoothing: float,
) -> LineageWeights:
    """Return how the cells enter the profiles of the lineages of a fate map.

    ``fates`` holds the probability of every cell for every lineage of the
    map, and ``tested`` the columns of the lineages to test. All of them take
    part, because what a lineage's profile holds of the cells of another
    matters whether the other is tested or not. The bins and their smoothing
    are those of :func:`~cytearc.trajectory.lineages.equal_mass_bin_operator`
    and :func:`~cytearc.trajectory.lineages.bin_smoothing_matrix`, also for a
    lineage of fewer cells than bins, where neighboring bins share a cell.

    Cells of equal pseudotime, such as those of one collection day, are put in
    a random order, the same in every call. The order in which they are stored
    can follow their donors or batches, whose differences would pass for
    changes.

    What the cells of other lineages bring into a profile follows from how
    the others' profiles differ from it. Every profile holds a part of the
    others, so the differences are first too small. They are taken again from
    the profiles without what the last estimate found, five estimates in all.
    Where the lineages can't be told apart yet, every cell brings the same
    into all of them, and nothing is found.

    Raises:
        ValueError: If a tested lineage has no weight.
    """
    present = np.flatnonzero(fates.sum(axis=0) > 0.0)
    if not np.isin(tested, present).all():
        raise ValueError("Every lineage needs a positive total weight")
    if len(present) < fates.shape[1]:
        fates = fates[:, present]
    shuffled = np.random.default_rng(0).permutation(len(ordering))
    cells = shuffled[np.argsort(ordering[shuffled], kind="stable")]
    places = np.empty(len(cells), dtype=np.float64)
    places[cells] = np.arange(len(cells))
    operator, _, totals = equal_mass_bin_operator(
        places, fates, n_bins, least_weight=0.0
    )
    del shuffled, places
    bin_pseudotime = (operator @ ordering).reshape(len(present), n_bins)
    columns = np.searchsorted(present, tested)
    weights = np.ascontiguousarray(fates[cells], dtype=np.float64)
    parts = np.array_split(np.arange(len(cells)), min(_STRETCHES, len(cells)))
    edges = np.array([0, *(part[-1] + 1 for part in parts)], dtype=np.int64)
    kernel = bin_smoothing_matrix(n_bins, smoothing)
    if kernel is None:
        kernel = np.eye(n_bins)

    n_lineages, n_rows = len(present), operator.shape[0]
    brought = np.zeros((n_rows, n_rows), dtype=np.float64)
    shared = np.empty((n_lineages, n_bins, n_bins), dtype=np.float64)
    even = np.zeros((len(columns), n_bins, n_bins), dtype=np.float64)
    pairs: list[np.ndarray] = []
    products: list[np.ndarray] = []
    for start, stop in zip(edges[:-1], edges[1:], strict=True):
        shared[:] = 0.0
        _stretch_products(
            operator.indptr,
            operator.indices,
            operator.data,
            cells[start:stop],
            weights[start:stop],
            n_bins,
            shared,
            brought,
        )
        of_tested = shared[columns]
        even += of_tested
        pairs.append(np.flatnonzero(of_tested))
        products.append(of_tested.ravel()[pairs[-1]])
    precisions = 1.0 / np.einsum("ab,tbc,ac->ta", kernel, even, kernel, optimize=True)
    precisions /= precisions.mean(axis=1, keepdims=True)
    # What the smoothed profiles bring into the bins is smoothed with them.
    by_lineage = (n_lineages, n_bins, n_rows)
    brought = (kernel @ brought.reshape(by_lineage)).reshape(n_rows, n_rows)
    first = brought.reshape(by_lineage)[columns].reshape(-1, n_rows)
    leaks = first
    for _ in range(_ESTIMATES - 1):
        leaks = first - leaks @ brought
    leaks = (leaks.reshape(-1, n_lineages, n_bins) @ kernel).reshape(-1, n_rows)
    return LineageWeights(
        cells=cells,
        weights=weights,
        edges=edges,
        tested=columns,
        operator=operator,
        smoothing=kernel,
        bin_pseudotime=bin_pseudotime[columns],
        totals=totals[columns],
        precisions=precisions,
        leaks=leaks,
        pairs=np.concatenate(pairs),
        pair_stretches=np.repeat(np.arange(len(pairs)), [len(part) for part in pairs]),
        pair_products=np.concatenate(products),
    )


@njit(cache=True, nogil=True)
def _feature_noise(
    values: np.ndarray,
    cells: np.ndarray,
    weights: np.ndarray,
    edges: np.ndarray,
    tested: np.ndarray,
    variances: np.ndarray,
    stretch_values: np.ndarray,
    means: np.ndarray,
    expressing: np.ndarray,
    lineage_variances: np.ndarray,
    lineage_squares: np.ndarray,
    lineage_values: np.ndarray,
) -> tuple[float, int]:
    """Add one feature's sums over the cells to its rows of a :class:`LineageNoise`.

    The variance of a cell's value is half the squared difference to the cell
    before it in a lineage, averaged over the lineages by the cell's weights.
    Each cell joins a lineage with its weight as the probability, so which cell
    came before is uncertain, and the difference is its expected value.

    Returns:
        The lowest value, and the number of cells above it.
    """
    n_lineages = weights.shape[1]
    lowest = values.min()
    seen = 0
    # For each lineage, the probability that some cell joined it already, and
    # the mean and the variance of the last one's value over which cell it was.
    joined = np.zeros(n_lineages, dtype=np.float64)
    last = np.zeros(n_lineages, dtype=np.float64)
    last_variance = np.zeros(n_lineages, dtype=np.float64)
    for stretch in range(len(edges) - 1):
        for place in range(edges[stretch], edges[stretch + 1]):
            measured = values[cells[place]]
            value = measured - lowest
            variance = 0.0
            compared = 0.0
            for lineage in range(n_lineages):
                weight = weights[place, lineage]
                if weight <= 0.0:
                    continue
                distance = value - last[lineage]
                squared = distance * distance
                if joined[lineage] > 0.0:
                    variance += weight * (squared + last_variance[lineage])
                    compared += weight
                joined[lineage] += weight * (1.0 - joined[lineage])
                share = weight / joined[lineage]
                last[lineage] += share * distance
                last_variance[lineage] = (1.0 - share) * (
                    last_variance[lineage] + share * squared
                )
            if compared > 0.0:
                variance *= 0.5 / compared
            variances[stretch] += variance
            for column in range(len(tested)):
                weight = weights[place, tested[column]]
                entering = weight * weight * variance
                lineage_variances[column] += entering
                lineage_squares[column] += entering * entering
            if measured > 0.0:
                for column in range(len(tested)):
                    expressing[column] += weights[place, tested[column]]
            if value > 0.0:
                seen += 1
                stretch_values[stretch] += value
                for column in range(len(tested)):
                    weight = weights[place, tested[column]]
                    means[column] += weight * value
                    lineage_values[column, stretch] += weight * weight * value
    return lowest, seen


@njit(cache=True, parallel=True, nogil=True)
def _features_noise(
    values: np.ndarray,
    cells: np.ndarray,
    weights: np.ndarray,
    edges: np.ndarray,
    tested: np.ndarray,
    lowest: np.ndarray,
    seen: np.ndarray,
    variances: np.ndarray,
    stretch_values: np.ndarray,
    means: np.ndarray,
    expressing: np.ndarray,
    lineage_variances: np.ndarray,
    lineage_squares: np.ndarray,
    lineage_values: np.ndarray,
) -> None:
    """Run :func:`_feature_noise` on each row of ``values``, features by cells."""
    for row in prange(values.shape[0]):
        lowest[row], seen[row] = _feature_noise(
            values[row],
            cells,
            weights,
            edges,
            tested,
            variances[row],
            stretch_values[row],
            means[row],
            expressing[row],
            lineage_variances[row],
            lineage_squares[row],
            lineage_values[row],
        )


@njit(cache=True, nogil=True)
def _least_scatter(
    lows: np.ndarray, highs: np.ndarray, counts: np.ndarray, halvings: int
) -> float:
    """Return the least sum of squared distances between one level and the ranges of a profile's bins.

    The range of a bin runs from ``lows`` to ``highs``, no distance separates
    it from a level inside, and its squared distance counts ``counts`` times.
    The sum falls toward the best level and rises after it, so the sign of its
    slope tells in which half of the values that level lies.
    """
    low = lows.min()
    high = highs.max()
    level = low
    for _ in range(halvings):
        level = 0.5 * (low + high)
        slope = 0.0
        for place in range(len(lows)):
            above = max(level - highs[place], 0.0)
            below = max(lows[place] - level, 0.0)
            slope += counts[place] * (above - below)
        if slope > 0.0:
            high = level
        else:
            low = level
    scatter = 0.0
    for place in range(len(lows)):
        distance = max(level - highs[place], 0.0) + max(lows[place] - level, 0.0)
        scatter += counts[place] * distance * distance
    return scatter


@njit(cache=True, parallel=True, nogil=True)
def _least_scatters(
    profiles: np.ndarray,
    bins: np.ndarray,
    leaks: np.ndarray,
    counts: np.ndarray,
    halvings: int,
    scatters: np.ndarray,
) -> None:
    """Fill ``scatters``, features by lineages by ways to count the bins.

    Each bin of ``profiles``, features by tested lineages by bins, may hold
    any part of what other lineages bring in, which ``leaks`` gives from the
    feature's ``bins``, features by bins of every lineage. ``counts`` holds
    how much a bin counts, for each lineage and way to count. Each sum runs
    over the bins in order, so a feature's results do not depend on the
    features beside it.
    """
    n_bins = profiles.shape[2]
    for feature in prange(profiles.shape[0]):
        lows = np.empty(n_bins, dtype=np.float64)
        highs = np.empty(n_bins, dtype=np.float64)
        for lineage in range(profiles.shape[1]):
            for place in range(n_bins):
                brought = 0.0
                for source in range(bins.shape[1]):
                    share = leaks[lineage * n_bins + place, source]
                    brought += share * bins[feature, source]
                measured = profiles[feature, lineage, place]
                lows[place] = min(measured, measured - brought)
                highs[place] = max(measured, measured - brought)
            for way in range(counts.shape[1]):
                scatters[feature, lineage, way] = _least_scatter(
                    lows, highs, counts[lineage, way], halvings
                )


def _bin_counts(weights: LineageWeights) -> np.ndarray:
    """Return how much each bin of the tested lineages counts when all count alike, and by their precision."""
    return np.stack([np.ones_like(weights.precisions), weights.precisions], axis=1)


def _fill_profiles(
    noise: LineageNoise, bins: np.ndarray, weights: LineageWeights
) -> None:
    """Fill the parts of ``noise`` that follow from the unsmoothed bins of every lineage."""
    for column, lineage in enumerate(weights.tested):
        np.einsum(
            "ab,fb->fa",
            weights.smoothing,
            bins[:, lineage],
            out=noise.profiles[:, column],
        )
    _least_scatters(
        noise.profiles,
        bins.reshape(len(bins), -1),
        weights.leaks,
        _bin_counts(weights),
        _HALVINGS,
        noise.scatters,
    )


def stream_lineage_noise(
    blocks: Iterable[tuple[np.ndarray, np.ndarray]],
    feature_order: np.ndarray,
    weights: LineageWeights,
    *,
    nthreads: int = 1,
    feature_names: Sequence[Any] | np.ndarray | None = None,
) -> LineageNoise:
    """Return what :func:`lineage_evidence` needs of streamed feature blocks.

    ``blocks`` yields cells-by-features values with the feature labels of
    their columns, which must follow ``feature_order`` without gaps.
    ``feature_names``, aligned with ``feature_order``, name features in errors
    instead of their labels.
    """
    order = np.asarray(feature_order)
    names = order if feature_names is None else np.asarray(feature_names)
    noise = LineageNoise.zeros(
        len(order),
        len(weights.tested),
        len(weights.edges) - 1,
        len(weights.smoothing),
    )
    n_lineages = weights.weights.shape[1]
    start = 0
    for values, labels in blocks:
        stop = _check_block(np.asarray(labels), order, start)
        bins, _, finite = _block_profiles(
            values, weights.operator, None, n_lineages, nthreads
        )
        if not finite.all():
            bad = start + int(np.argmin(finite))
            label = names[bad : bad + 1].tolist()[0]
            raise ValueError(f"Feature {label!r} contains non-finite normalized values")
        block = noise.rows(start, stop)
        with numba_threads(nthreads):
            _features_noise(
                np.ascontiguousarray(np.asarray(values, dtype=np.float64).T),
                weights.cells,
                weights.weights,
                weights.edges,
                weights.tested,
                block.lowest,
                block.seen,
                block.variances,
                block.values,
                block.means,
                block.expressing,
                block.lineage_variances,
                block.lineage_squares,
                block.lineage_values,
            )
            _fill_profiles(block, bins, weights)
        block.means[:] /= weights.totals
        start = stop
    if start != len(order):
        raise RuntimeError("Normalized feature batches must cover every feature")
    return noise


def _traces(covariance: np.ndarray) -> tuple[float, float, float]:
    """Return the traces of a symmetric matrix, of its square and of its cube."""
    squared = covariance @ covariance
    return (
        float(np.trace(covariance)),
        float(np.trace(squared)),
        float(np.einsum("ij,ij->", squared, covariance)),
    )


def _harmonic_mean(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    """Return the harmonic mean of two p-values, 0 where both are."""
    smaller, larger = np.minimum(first, second), np.maximum(first, second)
    ratio = np.divide(smaller, larger, out=np.zeros_like(smaller), where=larger > 0.0)
    return np.asarray(2.0 * smaller / (1.0 + ratio))


@njit(cache=True, nogil=True)
def _draw_in(
    profiles: np.ndarray,
    patterns: np.ndarray,
    scales: np.ndarray,
    spread: np.ndarray,
    rows: np.ndarray,
    lineage: int,
    extents: np.ndarray,
) -> None:
    """Fill ``extents`` with the lowest and the highest value of each profile without what noise adds to it.

    A profile's bins vary by its pattern, whose variance ``patterns`` holds,
    and each by its own noise, whose variance is the feature's value in
    ``scales`` times the bin's in ``spread``. Each bin is drawn toward the
    mean of its profile until the pattern's share of the two is left of its
    distance, so a bin of few cells moves further than one of many.
    """
    for place in range(len(rows)):
        profile = profiles[rows[place], lineage]
        pattern = patterns[place]
        mean = profile.mean()
        lowest = mean
        highest = mean
        if pattern > 0.0:
            for position in range(len(profile)):
                share = pattern / (pattern + scales[place] * spread[position])
                drawn = mean + share * (profile[position] - mean)
                lowest = min(lowest, drawn)
                highest = max(highest, drawn)
        extents[rows[place], lineage, 0] = lowest
        extents[rows[place], lineage, 1] = highest


def lineage_evidence(
    noise: LineageNoise, weights: LineageWeights, tested: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Test whether each feature's profile varies more along each lineage than noise and the cells of other lineages make it vary.

    ``tested`` marks the features to test in each tested lineage of
    ``weights``. As in :func:`~cytearc.trajectory.feature_changes.profile_evidence`,
    the test asks how much a profile would vary if the feature had the same
    expected value in every cell of the lineage, and features seen in about as
    many cells share how noisy each stretch of cells is. Every feature whose
    values differ takes part in that, tested or not, so a lineage's results do
    not depend on which others are tested.

    A feature's own noise in a lineage follows from its cells, each counting
    by the square of its fate weight, because that is how the cell's noise
    enters a weighted mean. It is taken for each unit of the feature's values,
    and then at the weighted mean of the lineage. In a lineage whose end holds
    few cells, most rare features have no value in them by chance. Their noise
    there would seem to be none, and the gap a pattern, if it were taken from
    those cells as it is.

    A cell that may belong to several lineages brings what the others express
    into a lineage's profile. What they bring into a bin is an estimate, so the
    lineage's own value there is taken to lie anywhere between the measured
    one and the one without that part. A feature changes if no single level
    fits all bins but for noise, and its scatter is the least that a level
    leaves. Where the estimate reaches what the others really bring in, a
    feature that does not change scatters no more than noise makes it, so
    neither the cells of other lineages nor their removal make it change.

    The bins of a small lineage average many cells before it parts from the
    others and few at its end. When all count alike, the noise of the last
    ones hides a change among the first. When each counts by its precision, a
    change among the last ones counts for little. Both ways are tested, and
    the harmonic mean of the two p-values counts. It is at most twice the
    smaller one, and equal to both where they agree, as they do when every
    cell belongs to one lineage. The larger of the two estimates of how much
    the bins vary beyond noise then tells how far :func:`_draw_in` draws a
    profile in, so every feature with little chance of being noise keeps a
    difference between its lowest and its highest value.

    Returns:
        For each feature and tested lineage the p-value, and the lowest and the
        highest value of its profile without what noise adds to them. They are
        NaN where ``tested`` is false.
    """
    p_values = np.full(tested.shape, np.nan, dtype=np.float64)
    extents = np.full((*tested.shape, 2), np.nan, dtype=np.float64)
    # The bins less the level that fits them best, times the root of how much
    # each counts, from the unsmoothed bins.
    counts = _bin_counts(weights)[..., np.newaxis]
    levels_of = (counts * weights.smoothing).sum(axis=2, keepdims=True)
    centered = np.sqrt(counts) * (
        weights.smoothing - levels_of / counts.sum(axis=2, keepdims=True)
    )
    varied = np.flatnonzero(noise.variances.sum(axis=1) > 0.0)
    for alike in alike_features(noise.seen, varied):
        if not tested[alike].any():
            continue
        levels, _ = noise_levels(noise.variances, noise.values, alike, weights.edges)
        for lineage, covariance in enumerate(weights.bin_covariances(levels)):
            rows = alike[tested[alike, lineage]]
            if not len(rows):
                continue
            variances = noise.lineage_variances[rows, lineage]
            values = noise.lineage_values[rows, lineage] @ levels
            at_mean = variances / values * noise.means[rows, lineage]
            precision = 2.0 * variances**2 / noise.lineage_squares[rows, lineage]
            # By each way to count the bins: their covariance about the level.
            about = centered[lineage] @ covariance @ centered[lineage].swapaxes(1, 2)
            tests = []
            varying = np.zeros(len(rows), dtype=np.float64)
            for way, of_bins in enumerate(about):
                scatters = noise.scatters[rows, lineage, way]
                traces = _traces(of_bins)
                chances, unexplained = scatter_evidence(
                    scatters, at_mean * traces[0], traces, precision
                )
                tests.append(chances)
                varying = np.maximum(varying, unexplained * scatters / len(of_bins))
            p_values[rows, lineage] = _harmonic_mean(*tests)
            _draw_in(
                noise.profiles,
                varying,
                at_mean,
                np.diag(about[0]).copy(),
                rows,
                lineage,
                extents,
            )
    return p_values, extents


def lineage_profile_changes(
    noise: LineageNoise,
    weights: LineageWeights,
    *,
    tested: np.ndarray,
    log_transform: bool,
) -> ProfileChanges:
    """Return how the profile of each feature changes along each tested lineage.

    ``noise`` is what :func:`stream_lineage_noise` returns, and ``tested``
    marks the features to test, features by tested lineages. A feature whose
    values do not differ along a lineage is not tested there. The arrays of
    the result are features by tested lineages. The p-values are adjusted by
    Benjamini-Hochberg within each lineage over its tested features. The peaks
    are those of the smoothed profiles, and the sizes of the changes follow
    from the same profiles without what noise adds to them.
    """
    tested = tested & (noise.lineage_variances > 0.0) & (noise.means > 0.0)
    p_values, extents = lineage_evidence(noise, weights, tested)
    peaks = weights.bin_pseudotime[
        np.arange(tested.shape[1]), noise.profiles.argmax(axis=2)
    ]
    return ProfileChanges(
        mean_expression=noise.lowest[:, np.newaxis] + noise.means,
        p_value=p_values,
        p_value_adjusted=adjust_lineage_p_values(
            p_values, np.full(tested.shape, LINEAGE_OK, dtype=np.int8)
        ),
        log2_fold_change=log2_fold_changes(
            extents[..., 0],
            extents[..., 1],
            noise.profiles.min(axis=2),
            log_transform=log_transform,
        ),
        peak_pseudotime=np.where(tested, peaks, np.nan),
    )


def lineage_noise_bytes(
    n_features: int, n_cells: int, n_lineages: int, n_tested: int, n_bins: int
) -> int:
    """Return the most bytes that testing features along the lineages of a fate map holds.

    ``n_lineages`` counts every lineage of the map and ``n_tested`` those that
    are tested. These are the weights of the cells, in their order and as an
    operator, beside what builds it; what links the bins of the lineages,
    which takes a few square matrices of them; and what the test needs of each
    feature, with a copy of its values in the stretches of a lineage while the
    features seen in about as many cells are tested, which may be all of them.
    """
    rows = int(n_lineages) * int(n_bins)
    tested = int(n_tested)
    cells = int(n_cells)
    operator = bin_operator_bytes(cells, int(n_lineages), int(n_bins))
    ordered = 8 * cells * (int(n_lineages) + 1)
    bins = 8 * rows * (4 * rows + 4 * tested * int(n_bins))
    each = 2 + 3 * _STRETCHES + tested * (_STRETCHES + int(n_bins) + 4 + 2 + 2 + 5)
    return operator + ordered + bins + 8 * int(n_features) * each
