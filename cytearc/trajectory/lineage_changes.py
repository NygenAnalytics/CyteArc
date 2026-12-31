"""Which features change along each lineage of a fate map, by how much, and where their profiles peak.

The test of :mod:`~cytearc.trajectory.feature_changes` for cells that may
belong to several lineages, each by its fate probability. Two things differ
from one order of cells. The noise of a cell is measured against the cells
before it in the lineages that it may belong to. And a cell enters the profile
of every lineage that it may belong to, so what the cells of other lineages
bring into a profile is estimated from their own profiles and removed.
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
    mean pseudotime of each bin, and ``totals`` the weight. ``leaks`` gives
    what the cells of other lineages bring into the smoothed bins of the
    tested lineages, one after the other, from the bins of every lineage.

    Two bins ``left * n_rows + right`` of the operator's ``n_rows`` share the
    noise of the cells that are in both. ``pairs`` holds those that share any,
    with the stretch of the cells and the sum of their products of weights.
    """

    cells: np.ndarray
    weights: np.ndarray
    edges: np.ndarray
    tested: np.ndarray
    operator: csc_matrix
    smoothing: np.ndarray
    bin_pseudotime: np.ndarray
    totals: np.ndarray
    leaks: np.ndarray
    pairs: np.ndarray
    pair_stretches: np.ndarray
    pair_products: np.ndarray

    def bin_covariance(self, levels: np.ndarray) -> np.ndarray:
        """Return the covariance of all bins when a cell's variance is the level of its stretch."""
        rows = self.operator.shape[0]
        shared = self.pair_products * levels[self.pair_stretches]
        return np.bincount(self.pairs, shared, minlength=rows * rows).reshape(
            rows, rows
        )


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

    ``scatters`` holds the sums of the squared distances of a profile's bins
    to their mean: of the smoothed profile, of the same without what the cells
    of other lineages bring in, and of what they bring in. ``extents`` holds
    the mean, the lowest and the highest bin of the smoothed profile, and
    ``peaks`` its highest bin's position.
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
    scatters: np.ndarray
    extents: np.ndarray
    peaks: np.ndarray

    @classmethod
    def zeros(cls, n_features: int, n_tested: int, n_stretches: int) -> Self:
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
            scatters=np.zeros((*tested, 3)),
            extents=np.zeros((*tested, 3)),
            peaks=np.zeros(tested, dtype=np.int64),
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

    ``shared`` sums over the cells the products of their weights in two bins,
    the rows of the operator that ``indptr``, ``indices`` and ``data`` store
    by cell. ``brought`` gives for each bin how much more its cells are
    expected to hold than cells of its own lineage would, as weights of the
    bins of every lineage. A cell is expected to hold the mean of the
    lineages' profiles at its place in each, weighted by its fate weights.
    """
    n_lineages = weights.shape[1]
    for place in range(len(cells)):
        first = indptr[cells[place]]
        stop = indptr[cells[place] + 1]
        totals = np.zeros(n_lineages, dtype=np.float64)
        for entry in range(first, stop):
            totals[indices[entry] // n_bins] += data[entry]
        for left in range(first, stop):
            row = indices[left]
            lineage = row // n_bins
            others = 0.0
            for other in range(n_lineages):
                if other != lineage and totals[other] > 0.0:
                    others += weights[place, other]
            for right in range(first, stop):
                column = indices[right]
                other = column // n_bins
                shared[row, column] += data[left] * data[right]
                share = data[left] * data[right] / totals[other]
                if other == lineage:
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
    part, because what a lineage's profile holds of the cells of another is
    removed whether the other is tested or not. The bins and their smoothing
    are those of :func:`~cytearc.trajectory.lineages.equal_mass_bin_operator`
    and :func:`~cytearc.trajectory.lineages.bin_smoothing_matrix`, also for a
    lineage of fewer cells than bins, where neighboring bins share a cell.

    Raises:
        ValueError: If a tested lineage has no weight.
    """
    present = np.flatnonzero(fates.sum(axis=0) > 0.0)
    if not np.isin(tested, present).all():
        raise ValueError("Every lineage needs a positive total weight")
    if len(present) < fates.shape[1]:
        fates = fates[:, present]
    operator, bin_pseudotime, totals = equal_mass_bin_operator(
        ordering, fates, n_bins, least_weight=0.0
    )
    columns = np.searchsorted(present, tested)
    cells = np.argsort(ordering, kind="stable")
    weights = np.ascontiguousarray(fates[cells], dtype=np.float64)
    parts = np.array_split(np.arange(len(cells)), min(_STRETCHES, len(cells)))
    edges = np.array([0, *(part[-1] + 1 for part in parts)], dtype=np.int64)
    kernel = bin_smoothing_matrix(n_bins, smoothing)
    if kernel is None:
        kernel = np.eye(n_bins)

    n_rows = operator.shape[0]
    brought = np.zeros((n_rows, n_rows), dtype=np.float64)
    shared = np.empty_like(brought)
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
        pairs.append(np.flatnonzero(shared))
        products.append(shared.ravel()[pairs[-1]])
    by_lineage = brought.reshape(-1, n_bins, len(present), n_bins)[columns]
    # The profiles that the others bring in are smoothed, and so is what they
    # bring into the bins.
    leaks = np.einsum("ab,tbmc,cd->tamd", kernel, by_lineage, kernel, optimize=True)
    return LineageWeights(
        cells=cells,
        weights=weights,
        edges=edges,
        tested=columns,
        operator=operator,
        smoothing=kernel,
        bin_pseudotime=bin_pseudotime[columns],
        totals=totals[columns],
        leaks=leaks.reshape(len(columns) * n_bins, n_rows),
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


def _scatter(profiles: np.ndarray) -> np.ndarray:
    """Return the sum of the squared distances of each profile's bins to their mean."""
    distances = profiles - profiles.mean(axis=-1, keepdims=True)
    return np.asarray(np.einsum("...b,...b->...", distances, distances))


def _fill_profiles(
    noise: LineageNoise, bins: np.ndarray, weights: LineageWeights
) -> None:
    """Fill the parts of ``noise`` that follow from the unsmoothed bins of every lineage."""
    profiles = np.einsum("ab,ftb->fta", weights.smoothing, bins[:, weights.tested])
    leaks = (bins.reshape(len(bins), -1) @ weights.leaks.T).reshape(profiles.shape)
    noise.scatters[..., 0] = _scatter(profiles)
    noise.scatters[..., 1] = _scatter(profiles - leaks)
    noise.scatters[..., 2] = _scatter(leaks)
    noise.extents[..., 0] = profiles.mean(axis=2)
    noise.extents[..., 1] = profiles.min(axis=2)
    noise.extents[..., 2] = profiles.max(axis=2)
    noise.peaks[:] = profiles.argmax(axis=2)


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
    noise = LineageNoise.zeros(len(order), len(weights.tested), len(weights.edges) - 1)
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
        block.means[:] /= weights.totals
        _fill_profiles(block, bins, weights)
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


def lineage_evidence(
    noise: LineageNoise, weights: LineageWeights, tested: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Test whether each feature's profile varies more along each lineage than noise makes it vary.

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
    into a lineage's profile. The profile is therefore tested as it is, and
    again after that part is removed, whose own scatter is then added to what
    noise explains, because the part is an estimate. The larger of the two
    p-values counts, so neither the cells of other lineages nor their removal
    make a feature change.

    Returns:
        For each feature and tested lineage the p-value, and the share of the
        profile's variance that noise does not explain, the smaller of the two
        tests. Both are NaN where ``tested`` is false.
    """
    p_values = np.full(tested.shape, np.nan, dtype=np.float64)
    patterns = np.full(tested.shape, np.nan, dtype=np.float64)
    n_bins = len(weights.smoothing)
    n_lineages = weights.weights.shape[1]
    # Each smoothed profile and what others leave of it, as weights of the
    # bins of every lineage, less the mean over the profile.
    by_lineage = np.zeros((len(weights.tested), n_bins, n_lineages, n_bins))
    by_lineage[np.arange(len(weights.tested)), :, weights.tested] = weights.smoothing
    smoothed = by_lineage.reshape(len(weights.tested), n_bins, -1)
    cleared = smoothed - weights.leaks.reshape(smoothed.shape)
    versions = [rows - rows.mean(axis=1, keepdims=True) for rows in (smoothed, cleared)]
    varied = np.flatnonzero(noise.variances.sum(axis=1) > 0.0)
    for alike in alike_features(noise.seen, varied):
        if not tested[alike].any():
            continue
        levels, _ = noise_levels(noise.variances, noise.values, alike, weights.edges)
        covariance = weights.bin_covariance(levels)
        for lineage in range(len(weights.tested)):
            rows = alike[tested[alike, lineage]]
            if not len(rows):
                continue
            variances = noise.lineage_variances[rows, lineage]
            values = noise.lineage_values[rows, lineage] @ levels
            at_mean = variances / values * noise.means[rows, lineage]
            precision = 2.0 * variances**2 / noise.lineage_squares[rows, lineage]
            tests = []
            for version, profile_rows in enumerate(versions):
                centered = profile_rows[lineage]
                traces = _traces(centered @ covariance @ centered.T)
                expected = at_mean * traces[0]
                if version == 1:
                    expected = expected + noise.scatters[rows, lineage, 2]
                tests.append(
                    scatter_evidence(
                        noise.scatters[rows, lineage, version],
                        expected,
                        traces,
                        precision,
                    )
                )
            p_values[rows, lineage] = np.maximum(tests[0][0], tests[1][0])
            patterns[rows, lineage] = np.minimum(tests[0][1], tests[1][1])
    return p_values, patterns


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
    Benjamini-Hochberg within each lineage over its tested features, and the
    peaks are those of the smoothed profiles.
    """
    tested = tested & (noise.lineage_variances > 0.0) & (noise.means > 0.0)
    p_values, patterns = lineage_evidence(noise, weights, tested)
    centers, lows, highs = np.moveaxis(noise.extents, 2, 0)
    peaks = weights.bin_pseudotime[np.arange(tested.shape[1]), noise.peaks]
    return ProfileChanges(
        mean_expression=noise.lowest[:, np.newaxis] + noise.means,
        p_value=p_values,
        p_value_adjusted=adjust_lineage_p_values(
            p_values, np.full(tested.shape, LINEAGE_OK, dtype=np.int8)
        ),
        log2_fold_change=log2_fold_changes(
            centers, lows, highs, patterns, log_transform=log_transform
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
    feature.
    """
    rows = int(n_lineages) * int(n_bins)
    tested = int(n_tested)
    cells = int(n_cells)
    operator = bin_operator_bytes(cells, int(n_lineages), int(n_bins))
    ordered = 8 * cells * (int(n_lineages) + 1)
    bins = 8 * rows * (4 * rows + 4 * tested * int(n_bins))
    each = 2 + 2 * _STRETCHES + tested * (_STRETCHES + 4 + 3 + 3 + 1 + 5)
    return operator + ordered + bins + 8 * int(n_features) * each
