"""Tests of which features change along each lineage of a fate map, by how much and where."""

from dataclasses import replace
from itertools import product
from typing import Any

import numpy as np
import pytest
from scipy.optimize import minimize_scalar
from scipy.stats import spearmanr

from cytearc.trajectory import lineage_changes
from cytearc.trajectory.feature_changes import (
    ProfileChanges,
    profile_changes,
    profile_noise,
    profile_weights,
)
from cytearc.trajectory.lineage_changes import (
    LineageNoise,
    LineageWeights,
    lineage_evidence,
    lineage_noise_bytes,
    lineage_profile_changes,
    lineage_weights,
    stream_lineage_noise,
)
from cytearc.trajectory.lineages import (
    adjust_lineage_p_values,
    bin_smoothing_matrix,
    equal_mass_bin_operator,
    kish_effective_sizes,
    kish_p_values,
    lineage_profiles,
    stream_weighted_correlations,
)
from tests.memory_helpers import held_within_charge, traced_charge
from tests.perturbation_helpers import use_python_kernels

_COMPILED = pytest.mark.parametrize("compiled", [True, False], ids=["jit", "python"])


def _noise(
    values: np.ndarray, weights: LineageWeights, *, block: int = 10_000, **settings: Any
) -> LineageNoise:
    """Stream features by cells in blocks of ``block`` features."""
    order = np.arange(len(values))
    parts = [order[start : start + block] for start in range(0, len(order), block)]
    return stream_lineage_noise(
        ((values[part].T, part) for part in parts), order, weights, **settings
    )


def _changes(
    values: np.ndarray,
    ordering: np.ndarray,
    fates: np.ndarray,
    *,
    tested: list[int] | None = None,
    n_bins: int = 50,
    min_cells: float = 10.0,
    log_transform: bool = False,
) -> ProfileChanges:
    """Test features by cells along the lineages ``tested``, all of them by default."""
    columns = np.arange(fates.shape[1]) if tested is None else np.array(tested)
    weights = lineage_weights(ordering, fates, columns, n_bins, 2.0)
    noise = _noise(values, weights, nthreads=2)
    return lineage_profile_changes(
        noise,
        weights,
        tested=noise.expressing >= min_cells,
        log_transform=log_transform,
    )


def _branching(
    n_cells: int, sizes: tuple[float, ...], *, seed: int = 0, settled: float = 0.9
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Cells of a trunk that parts at 0.5 into ends of the given shares.

    Returns the pseudotime, the end of each cell (-1 in the trunk) and the
    fate probabilities. Those of a cell near the branch point are uncertain,
    and at the ends all but ``settled`` is still shared by the others.
    """
    rng = np.random.default_rng(seed)
    time = np.sort(rng.random(n_cells))
    ends = np.where(time < 0.5, -1, rng.choice(len(sizes), n_cells, p=sizes))
    base = np.asarray(sizes)
    certain = np.clip((time - 0.5) / 0.2, 0.0, 1.0)[:, np.newaxis] * settled
    own = np.eye(len(sizes))[np.maximum(ends, 0)]
    return time, ends, (1.0 - certain) * base + certain * own


def _counts(
    rng: np.random.Generator, means: np.ndarray, depth: np.ndarray | float = 1.0
) -> np.ndarray:
    """Overdispersed counts of features by cells, over each cell's depth."""
    rates = means * depth
    return rng.negative_binomial(2.0, 2.0 / (2.0 + rates)) / depth


# What each cell and bin holds


def _written_out_variances(values: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Each cell's variance, from every set of earlier cells that may have joined a lineage."""
    variances = np.zeros(len(values))
    for place in range(len(values)):
        total = compared = 0.0
        for lineage in range(weights.shape[1]):
            earlier = weights[:place, lineage]
            chance = squares = 0.0
            for joined in product([False, True], repeat=place):
                members = np.flatnonzero(joined)
                if len(members):
                    probability = np.prod(np.where(joined, earlier, 1.0 - earlier))
                    chance += probability
                    difference = values[place] - values[members[-1]]
                    squares += probability * 0.5 * difference**2
            if chance > 0.0:
                total += weights[place, lineage] * squares / chance
                compared += weights[place, lineage]
        variances[place] = total / compared if compared > 0.0 else 0.0
    return variances


@_COMPILED
def test_the_noise_of_a_cell_is_its_expected_difference_to_the_one_before(
    monkeypatch, compiled
):
    if not compiled:
        use_python_kernels(monkeypatch, lineage_changes)
    rng = np.random.default_rng(1)
    fates = rng.dirichlet([1.0, 0.5, 0.3], 9)
    # Cells that belong wholly to one lineage, and one that is in no other.
    fates[4] = [0.0, 1.0, 0.0]
    fates[6] = [1.0, 0.0, 0.0]
    ordering = rng.permutation(9).astype(float)
    order = np.argsort(ordering)
    values = rng.gamma(1.0, size=(3, 9))
    values[1, values[1] < 0.6] = 0.0
    values[2] -= 1.5

    weights = lineage_weights(ordering, fates, np.array([2, 0]), 4, 1.0)
    noise = _noise(values, weights)

    np.testing.assert_array_equal(noise.lowest, values.min(1))
    np.testing.assert_array_equal(noise.seen, (values > noise.lowest[:, None]).sum(1))
    for row, feature in enumerate(values):
        above = feature[order] - feature.min()
        # As many stretches as cells, so each holds one.
        variances = _written_out_variances(above, fates[order])
        np.testing.assert_allclose(noise.variances[row], variances)
        np.testing.assert_allclose(noise.values[row], above)
        for column, lineage in enumerate([2, 0]):
            share = fates[order, lineage]
            assert noise.means[row, column] == pytest.approx(
                np.average(above, weights=share)
            )
            assert noise.expressing[row, column] == pytest.approx(
                share[feature[order] > 0.0].sum()
            )
            entering = share**2 * variances
            assert noise.lineage_variances[row, column] == pytest.approx(entering.sum())
            assert noise.lineage_squares[row, column] == pytest.approx(
                np.square(entering).sum()
            )
            np.testing.assert_allclose(
                noise.lineage_values[row, column], share**2 * above
            )


def _written_out_excess(
    own: np.ndarray, shares: np.ndarray, fates: np.ndarray
) -> np.ndarray:
    """What the cells of each bin hold beyond cells of its lineage alone.

    ``own`` holds the lineages' own profiles, lineages by bins, and ``shares``
    the cells' weights in them, lineages by bins by cells.
    """
    places = shares / shares.sum(1, keepdims=True)
    excess = np.zeros_like(own)
    for cell, belonging in enumerate(fates):
        held = [places[lineage, :, cell] @ own[lineage] for lineage in range(len(own))]
        for lineage in range(len(own)):
            beyond = sum(
                share * (other - held[lineage])
                for share, other in zip(belonging, held, strict=True)
            )
            excess[lineage] += shares[lineage, :, cell] * beyond
    return excess


@pytest.mark.parametrize("smoothing", [0.0, 1.5])
@_COMPILED
def test_a_bin_may_hold_any_part_of_what_the_cells_of_other_lineages_bring_in(
    monkeypatch, compiled, smoothing
):
    if not compiled:
        use_python_kernels(monkeypatch, lineage_changes)
    n_bins = 6
    ordering, _, fates = _branching(130, (0.6, 0.35, 0.05), seed=3)
    # The third lineage has fewer cells than bins, whose cells they share.
    assert fates[:, 2].sum() < 7
    rng = np.random.default_rng(3)
    # Genes of one lineage each, and one that changes before they part.
    levels = np.vstack([np.ones(130) * 0.2 + 4 * fates.T**2, 3 * (ordering < 0.4)])
    values = rng.gamma(4.0, 0.25, size=(4, 130)) * levels

    weights = lineage_weights(ordering, fates, np.array([1, 2]), n_bins, smoothing)
    noise = _noise(values, weights)

    kernel = bin_smoothing_matrix(n_bins, smoothing)
    kernel = np.eye(n_bins) if kernel is None else kernel
    shares = weights.operator.toarray().reshape(3, n_bins, 130)
    np.testing.assert_allclose(shares.sum(2), 1.0)
    precisions = 1.0 / np.square(kernel @ shares).sum(2)
    precisions /= precisions.mean(1, keepdims=True)
    assert precisions[2].max() > 2 * precisions[2].min()
    explained = []
    for row, feature in enumerate(values):
        measured = (shares @ feature) @ kernel.T
        own = measured
        for _ in range(5):
            own = measured - _written_out_excess(own, shares, fates) @ kernel.T
        for column, lineage in enumerate([1, 2]):
            np.testing.assert_allclose(noise.profiles[row, column], measured[lineage])
            lows = np.minimum(measured[lineage], own[lineage])
            highs = np.maximum(measured[lineage], own[lineage])
            for way, counts in enumerate((np.ones(n_bins), precisions[lineage])):

                def scatter(level, lows=lows, highs=highs, counts=counts) -> float:
                    return counts @ np.square(np.clip(level, lows, highs) - level)

                least = minimize_scalar(
                    scatter,
                    bounds=(lows.min(), highs.max()),
                    method="bounded",
                    options={"xatol": 1e-12},
                ).fun
                assert noise.scatters[row, column, way] == pytest.approx(
                    least, rel=1e-9, abs=1e-12
                )
                whole = np.average(measured[lineage], weights=counts)
                explained.append(
                    least / (counts @ np.square(measured[lineage] - whole))
                )
    # The cells of other lineages explain most of a scatter, or little of it.
    assert min(explained) < 0.4
    assert max(explained) > 0.7
    np.testing.assert_allclose(
        weights.bin_pseudotime, (shares @ ordering)[[1, 2]], rtol=1e-12
    )


@_COMPILED
def test_the_least_scatter_is_that_of_the_best_level(monkeypatch, compiled):
    if not compiled:
        use_python_kernels(monkeypatch, lineage_changes)
    rng = np.random.default_rng(4)
    ranges = [np.sort(rng.normal(size=(2, 12)), axis=0) for _ in range(20)]
    # A level between the two halves is pulled as much by either.
    ranges.append(np.repeat([[0.0, 2.0], [1.0, 3.0]], 6, axis=1))
    # One level lies in every range, and a range can be a single value.
    ranges.append(np.array([[-1.0, 0.0, 0.2], [2.0, 0.4, 0.2]]))
    ranges.append(np.full((2, 4), 7.0))

    for lows, highs in ranges:
        for counts in (np.ones(len(lows)), rng.gamma(1.0, size=len(lows))):

            def scatter(level, lows=lows, highs=highs, counts=counts) -> float:
                return counts @ np.square(np.clip(level, lows, highs) - level)

            # Between two ends of ranges the same ranges pull at every level,
            # and the best of these is the mean of the ends they pull to.
            ends = np.unique([lows, highs])
            levels = list(ends)
            for level in (ends[1:] + ends[:-1]) / 2:
                pulls = (level < lows) | (level > highs)
                if pulls.any():
                    nearest = np.clip(level, lows, highs)[pulls]
                    levels.append(np.average(nearest, weights=counts[pulls]))

            least = lineage_changes._least_scatter(lows, highs, counts, 60)

            assert least == pytest.approx(
                min(scatter(level) for level in levels), rel=1e-9, abs=1e-12
            )


def test_cells_that_belong_to_one_lineage_bring_nothing_into_the_others():
    ordering, ends, _ = _branching(400, (0.5, 0.5))
    fates = np.column_stack([ends != 1, ends == 1]).astype(float)

    weights = lineage_weights(ordering, fates, np.arange(2), 10, 2.0)

    np.testing.assert_array_equal(weights.leaks, 0.0)


@_COMPILED
def test_bins_share_the_noise_of_the_cells_in_both(monkeypatch, compiled):
    if not compiled:
        use_python_kernels(monkeypatch, lineage_changes)
    ordering, _, fates = _branching(220, (0.7, 0.3))
    weights = lineage_weights(ordering, fates, np.array([1]), 8, 1.0)
    levels = np.random.default_rng(0).gamma(2.0, size=50)

    by_cell = np.repeat(levels, np.diff(weights.edges))
    bins = weights.operator.toarray()[8:, np.argsort(ordering)]

    covariances = weights.bin_covariances(levels)

    assert covariances.shape == (1, 8, 8)
    np.testing.assert_allclose(covariances[0], (bins * by_cell) @ bins.T, atol=1e-15)


def test_cells_of_equal_pseudotime_come_in_no_stored_order():
    # Four collection days, whose cells are stored donor by donor.
    rng = np.random.default_rng(21)
    days = rng.integers(0, 4, 1200).astype(float)
    donors = np.repeat([0, 1], 600)
    fates = rng.dirichlet([3.0, 1.0], 1200)
    rates = np.vstack(
        [np.where(donors == 1, 2.0, 0.5) * np.ones((60, 1)), np.ones((240, 1200))]
    )
    rates[60:120] = 0.5 + days
    values = rng.poisson(rates).astype(float)

    weights = lineage_weights(days, fates, np.arange(2), 50, 2.0)
    changes = _changes(values, days, fates)

    assert (np.diff(days[weights.cells]) >= 0).all()
    for day in range(4):
        stored = donors[weights.cells][days[weights.cells] == day]
        # The two donors alternate about as often as chance has them.
        assert np.mean(np.diff(stored) != 0) == pytest.approx(0.5, abs=0.1)
    np.testing.assert_array_equal(
        weights.cells, lineage_weights(days, fates, np.arange(2), 50, 2.0).cells
    )
    found = np.array(
        [changes.changing[rows].mean() for rows in np.split(np.arange(300), [60, 120])]
    )
    np.testing.assert_allclose(found, [0.0, 1.0, 0.0], atol=0.02)
    # Bins within a day have its pseudotime.
    assert np.isin(weights.bin_pseudotime, range(4)).mean() > 0.9


# The test


def test_the_harmonic_mean_of_both_ways_to_count_the_bins_counts():
    rng = np.random.default_rng(5)
    ordering, _, fates = _branching(4000, (0.9, 0.1))
    weights = lineage_weights(ordering, fates, np.array([1]), 30, 2.0)
    noise = _noise(_counts(rng, np.full((300, 4000), 2.0)), weights)
    tested = np.ones((300, 1), dtype=bool)
    alike, precise = np.median(noise.scatters[:, 0], axis=0)
    # Without a scatter, without one in either way, and with two in both.
    scatters = [
        (0.0, 0.0),
        (9 * alike, 0.0),
        (0.0, 4 * precise),
        (9 * alike, 4 * precise),
        (1e6 * alike, 1e6 * precise),
        (1e9 * alike, 1e9 * precise),
    ]
    noise.scatters[:6, 0] = scatters
    # The features differ in nothing else.
    for name in LineageNoise.__dataclass_fields__:
        if name != "scatters":
            getattr(noise, name)[:6] = getattr(noise, name)[0]

    p_values, extents = lineage_evidence(noise, weights, tested)

    none, first, second, both, extreme, most_extreme = p_values[:6, 0]
    assert none == pytest.approx(1.0, abs=1e-3)
    # With a p-value of 1 the mean is 2 p / (1 + p).
    first, second = first / (2 - first), second / (2 - second)
    assert first < 1e-3 < 2 * second < 0.1
    assert both == pytest.approx(2 / (1 / first + 1 / second), rel=0.01)
    assert min(first, second) < both < 2 * min(first, second)
    assert 0.0 <= most_extreme <= extreme < 1e-30
    spans = np.diff(extents[:6, 0], axis=1)[:, 0]
    # Either way shows a pattern, and the larger one sets its size.
    assert spans[0] == 0.0
    assert min(spans[1:3]) > 0.0
    assert spans[3] == max(spans[1:3])


def test_p_values_are_the_tail_of_the_scatter_that_the_noise_gives():
    # Normal noise twice as wide in the first third of the cells. Cells of the
    # first half belong to the lineage with small probabilities, and a tenth of
    # the later ones with large ones, so its bins differ in how many cells they
    # average.
    rng = np.random.default_rng(6)
    n_cells = 20_000
    ordering = np.arange(n_cells, dtype=float)
    fates = rng.beta(0.7, 0.7, size=(n_cells, 1))
    fates[: n_cells // 2] *= 0.1
    fates[n_cells // 2 :] *= rng.random((n_cells - n_cells // 2, 1)) < 0.1
    spread = np.where(ordering < n_cells // 3, 2.0, 1.0)
    weights = lineage_weights(
        ordering, np.hstack([fates, 1.0 - fates]), np.array([0]), 50, 2.0
    )
    # The other lineage is the same, and nothing is taken from it here.
    weights = replace(weights, leaks=np.zeros_like(weights.leaks))
    wave = 0.1 * np.sin(np.linspace(0.0, 2 * np.pi, n_cells))
    values = rng.normal(size=(300, n_cells)) * spread + wave

    noise = _noise(values, weights)
    p_values, _ = lineage_evidence(noise, weights, np.ones((300, 1), dtype=bool))

    # Each way to count the bins has a tail of its own.
    bins = weights.smoothing @ weights.operator.toarray()[:50]
    precisions = 1.0 / np.square(bins).sum(1)
    assert precisions.max() > 10 * precisions.min()
    tails = []
    for counts in (np.ones(50), precisions):
        distances = bins - counts @ bins / counts.sum()
        rows = np.sqrt(counts)[:, np.newaxis] * distances * spread
        draws = rng.chisquare(1.0, size=(400_000, 50)) @ np.linalg.eigvalsh(
            rows @ rows.T
        )
        scatters = np.square(values @ distances.T) @ counts
        tails.append(1.0 - np.searchsorted(np.sort(draws), scatters) / len(draws))
    seen = np.minimum(*tails) > 2e-4
    assert np.abs(np.log(tails[0][seen] / tails[1][seen])).mean() > 0.5
    exact = 2.0 / (1.0 / tails[0][seen] + 1.0 / tails[1][seen])
    ratios = np.log(p_values[seen, 0] / exact)
    assert seen.sum() > 200
    assert np.median(exact) < 0.1
    # The noise is estimated for each feature, so features scatter about the
    # exact tail, on neither side.
    assert abs(np.median(ratios)) < 0.1


def test_p_values_allow_for_how_little_few_cells_tell_about_the_noise():
    # 60 cells of uneven weight give a feature's noise to within a fifth.
    rng = np.random.default_rng(1)
    fates = rng.beta(2.0, 2.0, size=(60, 1))
    weights = lineage_weights(np.arange(60.0), fates, np.array([0]), 20, 2.0)
    noise = _noise(rng.normal(size=(40_000, 60)), weights)

    p_values, _ = lineage_evidence(noise, weights, np.ones((40_000, 1), dtype=bool))

    # The share would be 0.0066 if the noise counted as half as certain as it
    # is, and 0.014 if it counted as twice as certain.
    assert np.mean(p_values <= 0.01) == pytest.approx(0.01, rel=0.2)


@pytest.mark.parametrize(
    "ends", [6, 25, 75, 300], ids=lambda cells: f"{cells} cells at the end"
)
def test_features_that_do_not_change_pass_along_no_lineage(ends):
    # The cells of a small lineage are a third as deep as the others, so
    # their values are noisier. Half of the features have less than one count
    # in 20 cells, and most of these have none among the cells of the end.
    rng = np.random.default_rng(ends)
    time = np.sort(rng.random(3000))
    small = np.zeros(3000, dtype=bool)
    small[rng.choice(np.flatnonzero(time > 0.5), ends, replace=False)] = True
    trunk = ends / 1500
    own = np.where(time > 0.5, np.where(small, 0.97, 0.004), trunk)
    depth = np.where(small, 0.33, 1.0) * rng.lognormal(0.0, 0.3, 3000)
    means = np.exp(rng.uniform(np.log(0.002), np.log(2.0), 4000))
    values = _counts(rng, means[:, np.newaxis], depth)

    changes = _changes(values, time, np.column_stack([own, 1.0 - own]), min_cells=1.0)

    assert np.isfinite(changes.p_value[:, 0]).sum() > 1500
    for lineage in range(2):
        p_values = changes.p_value[:, lineage]
        p_values = p_values[np.isfinite(p_values)]
        for level in (0.05, 0.01, 0.001):
            error = np.sqrt(level / len(p_values))
            assert np.mean(p_values <= level) < level + 4 * error
    assert not changes.changing.any()


def test_a_change_is_found_in_its_lineage_and_in_no_other():
    rng = np.random.default_rng(8)
    time, ends, fates = _branching(6000, (0.45, 0.45, 0.1))
    late = np.clip((time - 0.55) / 0.2, 0.0, 1.0)
    hump = np.exp(-0.5 * ((time - 0.75) / 0.06) ** 2)
    base = np.exp(rng.uniform(np.log(0.05), np.log(0.5), 60))[:, np.newaxis]
    # How much each kind of feature rises, and along which lineages it changes.
    kinds = [
        (14 * late * (ends == 0), [1, 0, 0]),
        (14 * late * (ends == 1), [0, 1, 0]),
        (14 * late * (ends == 2), [0, 0, 1]),
        (150 * late * (ends == 0), [1, 0, 0]),
        # Rises and falls along one lineage.
        (14 * hump * (ends == 0), [1, 0, 0]),
        # Changes before the branch point, which is on every lineage.
        (6 * np.clip((0.45 - time) / 0.2, 0.0, 1.0), [1, 1, 1]),
        *((np.zeros(6000), [0, 0, 0]) for _ in range(40)),
    ]
    values = _counts(
        rng,
        np.vstack([base * (1 + rise) for rise, _ in kinds]),
        rng.lognormal(0.0, 0.3, 6000),
    )

    changing = _changes(values, time, fates).changing.reshape(len(kinds), 60, 3)

    expected = np.array([lineages for _, lineages in kinds])
    np.testing.assert_allclose(changing.mean(1), expected, atol=0.05)
    assert changing[6:].mean() < 0.002


def test_a_feature_that_rises_and_falls_is_found_where_its_correlation_is_not():
    rng = np.random.default_rng(17)
    time, _, fates = _branching(2000, (0.6, 0.4))
    values = np.vstack(
        [
            _counts(rng, 0.3 * (1 + 4 * np.exp(-0.5 * ((time - 0.5) / 0.1) ** 2)))
            for _ in range(50)
        ]
        + [_counts(rng, np.full((200, 2000), 0.3))]
    )

    changes = _changes(values, time, fates)
    r_values, status = stream_weighted_correlations(
        [(values.T, np.arange(250))],
        np.arange(250),
        fates,
        np.repeat(time[:, np.newaxis], 2, axis=1),
        min_mass=10,
        nthreads=1,
    )
    p_values, status = kish_p_values(r_values, status, kish_effective_sizes(fates))

    assert changes.changing[:50].all()
    assert changes.changing[50:].mean() < 0.01
    assert np.mean(adjust_lineage_p_values(p_values, status)[:50] <= 0.01) < 0.1


def test_strong_markers_pass_along_other_lineages_unless_what_they_bring_is_allowed():
    # Their own cells belong to the other lineage with a twentieth.
    rng = np.random.default_rng(8)
    time, ends, fates = _branching(12_000, (0.5, 0.5))
    late = np.clip((time - 0.55) / 0.2, 0.0, 1.0)
    base = np.exp(rng.uniform(np.log(0.05), np.log(0.5), 40))[:, np.newaxis]
    markers = [base * (1 + 150 * late * (ends == end)) for end in range(2)]
    flat = np.repeat(base, 4, axis=0) * np.ones(12_000)
    values = _counts(rng, np.vstack([*markers, flat]))
    weights = lineage_weights(time, fates, np.arange(2), 50, 2.0)

    def called(weights: LineageWeights) -> np.ndarray:
        noise = _noise(values, weights, nthreads=2)
        changes = lineage_profile_changes(
            noise, weights, tested=noise.expressing >= 10, log_transform=False
        )
        parts = np.split(changes.changing, [40, 80])
        return np.array([part.mean(0) for part in parts])

    unaware = replace(weights, leaks=np.zeros_like(weights.leaks))
    np.testing.assert_allclose(called(weights), [[1, 0], [0, 1], [0, 0]], atol=0.03)
    np.testing.assert_allclose(called(unaware), [[1, 1], [1, 1], [0, 0]], atol=0.03)


def test_a_feature_that_changes_along_two_lineages_is_found_along_both():
    # Cells of uncertain fate bring the change of one lineage into the other,
    # where it hides one that runs against it.
    rng = np.random.default_rng(22)
    time, ends, fates = _branching(9000, (0.5, 0.3, 0.2), settled=1.0)
    late = np.clip((time - 0.55) / 0.2, 0.0, 1.0)
    rise = 1 + 7 * late * (ends == 0)
    kinds = [
        rise * (1 - 0.75 * late * (ends == 1)),
        rise * (1 + 3 * late * (ends == 1)),
        rise,
    ]
    base = np.exp(rng.uniform(np.log(0.2), np.log(1.0), 60))[:, np.newaxis]
    flat = np.repeat(base, 5, axis=0) * np.ones(9000)
    values = _counts(rng, np.vstack([*(base * kind for kind in kinds), flat]))

    changes = _changes(values, time, fates)

    found = changes.changing[:180].reshape(3, 60, 3).mean(1)
    np.testing.assert_allclose(found, [[1, 1, 0], [1, 1, 0], [1, 0, 0]], atol=0.1)
    sizes = np.median(changes.log2_fold_change[:120].reshape(2, 60, 3), axis=1)
    np.testing.assert_allclose(sizes[:, 0], 3.0, atol=0.5)
    np.testing.assert_allclose(sizes[:, 1], 2.0, atol=0.7)


def test_a_small_lineage_shows_changes_before_it_parts_and_at_its_end():
    # About 30 cells reach the end of the second lineage.
    rng = np.random.default_rng(23)
    time, ends, fates = _branching(4000, (0.985, 0.015))
    assert 20 < (fates[:, 1] > 0.9).sum() < 40
    early = np.exp(-0.5 * ((time - 0.25) / 0.08) ** 2)
    late = np.clip((time - 0.55) / 0.2, 0.0, 1.0)
    base = np.exp(rng.uniform(np.log(0.2), np.log(1.0), 80))[:, np.newaxis]
    values = _counts(
        rng,
        np.vstack(
            [
                base * (1 + 3 * early),
                base * (1 + 19 * late * (ends == 1)),
                np.repeat(base, 5, axis=0) * np.ones(4000),
            ]
        ),
    )

    changes = _changes(values, time, fates)

    parts = np.split(changes.changing, [80, 160])
    found = np.array([part.mean(0) for part in parts])
    np.testing.assert_allclose(found, [[1, 1], [0, 1], [0, 0]], atol=0.1)
    # The few noisy bins of its end do not add to the size of what both share.
    sizes = np.median(changes.log2_fold_change[:80], axis=0)
    assert sizes[1] == pytest.approx(sizes[0], abs=0.3)
    assert (changes.log2_fold_change[changes.changing] > 0.1).all()


def test_one_lineage_of_every_cell_is_tested_as_one_order_of_cells_is():
    rng = np.random.default_rng(9)
    n_cells = 2500
    time = rng.random(n_cells)
    base = np.exp(rng.uniform(np.log(0.02), np.log(2.0), 1500))[:, np.newaxis]
    size = np.repeat([0.0, 0.3, 1.0], 500)[:, np.newaxis]
    shape = np.where(np.arange(1500)[:, np.newaxis] % 2, time, np.abs(time - 0.5) * 2)
    values = _counts(rng, base * (1 + size * shape), rng.lognormal(0.0, 0.3, n_cells))
    # A window of 10 cells to the bin's 50 smooths about as much as 2 bins do.
    weights = profile_weights(np.argsort(time), 350, 50)
    one_order = profile_changes(
        profile_noise(values, weights),
        weights,
        tested=np.ones(1500, dtype=bool),
        mean_expression=values.mean(1),
        peak_pseudotime=np.zeros(1500),
        log_transform=False,
    )

    changes = _changes(values, time, np.ones((n_cells, 1)), min_cells=1.0)

    np.testing.assert_allclose(changes.mean_expression[:, 0], one_order.mean_expression)
    assert (
        spearmanr(changes.p_value[:, 0], one_order.p_value, nan_policy="omit").statistic
        > 0.97
    )
    assert np.mean(changes.changing[:, 0] == one_order.changing) > 0.95
    assert one_order.changing[1000:].mean() > 0.4


# What is reported


@_COMPILED
def test_each_bin_is_drawn_toward_the_mean_by_its_own_noise(monkeypatch, compiled):
    if not compiled:
        use_python_kernels(monkeypatch, lineage_changes)
    profiles = np.array(
        [[[9.0] * 3, [1, 2, 6]], [[9.0] * 3] * 2, [[9.0] * 3, [0, 1, 2]]]
    )
    extents = np.full((3, 2, 2), -1.0)

    lineage_changes._draw_in(
        profiles,
        np.array([2.0, 0.0]),
        np.array([2.0, 1.0]),
        np.array([1.0, 0.0, 3.0]),
        np.array([0, 2]),
        1,
        extents,
    )

    # A half, all and a quarter of the distances -2, -1 and 3 to the mean are
    # left, and none of them without a pattern.
    np.testing.assert_allclose(extents[0, 1], [2.0, 3.75])
    np.testing.assert_allclose(extents[2, 1], [1.0, 1.0])
    np.testing.assert_array_equal(extents[[0, 1, 1, 2], [0, 0, 1, 0]], -1.0)


def test_sizes_are_those_of_the_profiles_without_the_noise_of_each_bin():
    # Poisson counts, whose variance is their mean, of a lineage that one in
    # 20 of the later cells follow, and each of the earlier ones with as small
    # a probability. The others follow a second one, which is the same.
    rng = np.random.default_rng(24)
    time = np.sort(rng.random(8000))
    follows = (rng.random(8000) < 0.05).astype(float)
    fates = np.where(time < 0.5, 0.05, follows)[:, np.newaxis]
    early = np.exp(-0.5 * ((time - 0.25) / 0.08) ** 2)
    late = np.clip((time - 0.5) / 0.2, 0.0, 1.0)
    shapes = np.vstack([np.ones(8000), 1 + 3 * early, 1 + 5 * late])
    base = np.exp(rng.uniform(np.log(0.3), np.log(3.0), 400))[:, np.newaxis]
    values = rng.poisson(base * np.repeat(shapes, [200, 100, 100], axis=0))

    weights = lineage_weights(
        time, np.hstack([fates, 1.0 - fates]), np.array([0]), 50, 2.0
    )
    weights = replace(weights, leaks=np.zeros_like(weights.leaks))
    changes = lineage_profile_changes(
        _noise(values.astype(float), weights),
        weights,
        tested=np.ones((400, 1), dtype=bool),
        log_transform=False,
    )

    operator, _, _ = equal_mass_bin_operator(time, fates, 50)
    bins = bin_smoothing_matrix(50, 2.0) @ operator.toarray()
    profiles = values @ bins.T
    means = values @ fates / fates.sum()
    patterns = np.zeros((400, 1))
    for counts in (np.ones(50), 1.0 / np.square(bins).sum(1)):
        distances = bins - counts @ bins / counts.sum()
        scatters = np.square(values @ distances.T) @ counts
        expected = means[:, 0] * (np.square(distances).sum(1) @ counts)
        found = np.maximum(scatters - expected, 0.0) / counts.sum()
        patterns = np.maximum(patterns, found[:, np.newaxis])
    noise = means * np.square(bins - bins.mean(0)).sum(1)
    centers = profiles.mean(1, keepdims=True)
    drawn = centers + patterns / (patterns + noise) * (profiles - centers)
    sizes = np.log2(drawn.max(1) / drawn.min(1))
    # With the same noise in every bin, half of the errors would be above 0.006.
    errors = np.abs(changes.log2_fold_change[:, 0] - sizes)
    assert np.median(errors) < 0.003
    assert np.quantile(errors, 0.95) < 0.1
    # So they are close to the changes that the features have.
    found = [np.median(part) for part in np.split(sizes, [200, 300])]
    np.testing.assert_allclose(found, np.log2([1.0, 4.0, 6.0]), atol=0.25)


def test_the_table_of_changes_follows_from_the_profiles_that_are_returned():
    rng = np.random.default_rng(10)
    time, ends, fates = _branching(2000, (0.6, 0.4))
    late = np.clip((time - 0.5) / 0.3, 0.0, 1.0)
    means = np.vstack(
        [
            0.5 * (1 + 7 * late * (ends == 0)) * np.ones((40, 1)),
            0.5 * np.ones((260, 2000)),
        ]
    )
    values = _counts(rng, means)
    # Some of the features have a value in every cell.
    values[-20:] += 3.0
    operator, bin_pseudotime, _ = equal_mass_bin_operator(time, fates, 50)
    profiles = lineage_profiles(values.T, operator, bin_smoothing_matrix(50, 2.0), 2)

    changes = _changes(values, time, fates)

    np.testing.assert_allclose(
        changes.mean_expression,
        np.stack([np.average(values, axis=1, weights=w) for w in fates.T], axis=1),
    )
    np.testing.assert_allclose(
        changes.peak_pseudotime,
        bin_pseudotime[np.arange(2), profiles.argmax(2)],
        rtol=1e-12,
    )
    # No size exceeds the ratio of the profile as it is, and the smallest are
    # those of features that noise explains.
    ratios = np.log2(profiles.max(2) / profiles.min(2))
    sizes = changes.log2_fold_change
    assert ((sizes >= 0.0) & (sizes < ratios)).all()
    assert (changes.p_value[sizes == 0.0] > 0.3).all()
    assert 0.3 < np.mean(sizes[40:] == 0.0) < 0.8
    assert np.median(sizes[:40, 0]) == pytest.approx(3.0, abs=0.5)
    assert np.median(sizes[40:]) < 0.2


def test_log_transformed_profiles_have_differences_as_sizes():
    rng = np.random.default_rng(11)
    time, _, fates = _branching(1500, (1.0,))
    rate = 0.5 * (1 + 7 * np.clip((time - 0.3) / 0.3, 0.0, 1.0))
    values = np.log1p(_counts(rng, rate * np.ones((250, 1))))
    weights = lineage_weights(time, fates, np.array([0]), 50, 2.0)
    noise = _noise(values, weights)

    changes = lineage_profile_changes(
        noise, weights, tested=noise.expressing > 0, log_transform=True
    )

    spans = np.ptp(noise.profiles, axis=2) / np.log(2.0)
    shares = changes.log2_fold_change / spans
    assert ((shares > 0.8) & (shares < 1.0)).all()


def test_a_profile_that_falls_below_zero_has_no_size():
    # Residuals of features with ever higher means, of which noise takes some
    # below zero in a bin, though not in a profile without that noise.
    rng = np.random.default_rng(25)
    time, _, fates = _branching(1500, (1.0,))
    values = rng.normal(np.linspace(0.02, 0.6, 300)[:, np.newaxis], 1.0, (300, 1500))
    weights = lineage_weights(time, fates, np.array([0]), 50, 2.0)
    noise = _noise(values, weights)

    changes = lineage_profile_changes(
        noise, weights, tested=np.ones((300, 1), dtype=bool), log_transform=False
    )

    below = noise.profiles.min(axis=2) < 0.0
    assert 50 < below.sum() < 250
    np.testing.assert_array_equal(np.isnan(changes.log2_fold_change), below)
    assert np.isfinite(changes.p_value).all()


def test_p_values_are_adjusted_within_each_lineage_over_its_tested_features():
    rng = np.random.default_rng(12)
    time, _, fates = _branching(800, (0.8, 0.2))
    values = _counts(rng, np.full((400, 800), 0.05))

    changes = _changes(values, time, fates, min_cells=6.0)

    expressing = (values > 0.0).astype(float) @ fates
    np.testing.assert_array_equal(np.isnan(changes.p_value), expressing < 6.0)
    assert 0 < np.isnan(changes.p_value[:, 1]).sum() < 400
    for lineage in range(2):
        p_values = changes.p_value[:, lineage]
        rows = np.flatnonzero(np.isfinite(p_values))
        ranked = rows[np.argsort(p_values[rows])]
        steps = p_values[ranked] * len(rows) / np.arange(1, len(rows) + 1)
        expected = np.minimum.accumulate(steps[::-1])[::-1]
        np.testing.assert_allclose(
            changes.p_value_adjusted[ranked, lineage], np.minimum(expected, 1.0)
        )
    untested = np.isnan(changes.p_value)
    for name in ("p_value_adjusted", "log2_fold_change", "peak_pseudotime"):
        np.testing.assert_array_equal(np.isnan(getattr(changes, name)), untested)
    assert np.isfinite(changes.mean_expression).all()


def test_a_feature_whose_values_do_not_differ_along_a_lineage_is_not_tested_there():
    time, ends, _ = _branching(600, (0.5, 0.5))
    fates = np.column_stack([ends != 1, ends == 1]).astype(float)
    values = np.random.default_rng(13).poisson(2.0, size=(205, 600)).astype(float)
    # Without a value in the second lineage, with the same one in all of its
    # cells, and with one that differs.
    values[0, ends == 1] = 0.0
    values[1, ends == 1] = 3.0

    with np.errstate(divide="raise", invalid="raise"):
        changes = _changes(values, time, fates, min_cells=1.0)

    np.testing.assert_array_equal(
        np.isfinite(changes.p_value[:3]), [[True, False], [True, False], [True, True]]
    )
    np.testing.assert_allclose(changes.mean_expression[:2, 1], [0.0, 3.0])


def test_a_lineage_is_tested_alike_whichever_others_are():
    # The smallest lineage leaves many features with too little expression,
    # which the others have enough of.
    rng = np.random.default_rng(14)
    time, ends, fates = _branching(1200, (0.6, 0.3, 0.1))
    late = np.clip((time - 0.5) / 0.3, 0.0, 1.0)
    base = np.exp(rng.uniform(np.log(0.01), np.log(1.0), 700))[:, np.newaxis]
    values = _counts(rng, base * (1 + 20 * late * (ends == 1)))

    every = _changes(values, time, fates)
    alone = _changes(values, time, fates, tested=[2])
    # A lineage that no cell belongs to takes no part.
    empty = _changes(values, time, np.insert(fates, 1, 0.0, axis=1), tested=[0, 2, 3])

    tested = np.isfinite(every.p_value).sum(axis=0)
    assert tested[2] < 0.7 * tested[0]
    np.testing.assert_allclose(alone.p_value[:, 0], every.p_value[:, 2], rtol=1e-9)
    np.testing.assert_allclose(empty.p_value, every.p_value, rtol=1e-9)


def test_blocks_and_threads_do_not_change_what_is_read():
    rng = np.random.default_rng(15)
    time, _, fates = _branching(500, (0.5, 0.3, 0.2))
    values = rng.gamma(0.5, size=(203, 500)) - 1.0
    weights = lineage_weights(time, fates, np.array([2, 0]), 50, 2.0)

    whole = _noise(values, weights)
    for block, nthreads in ((1, 1), (7, 4), (100, 2)):
        parts = _noise(values, weights, block=block, nthreads=nthreads)

        # To the last digit, so that a memory budget, which sets how many
        # features are read at once, does not change what is saved.
        for name in LineageNoise.__dataclass_fields__:
            np.testing.assert_array_equal(getattr(parts, name), getattr(whole, name))


def test_streams_must_cover_the_features_in_order_with_finite_values():
    time, _, fates = _branching(100, (1.0,))
    weights = lineage_weights(time, fates, np.array([0]), 5, 1.0)
    values = np.ones((100, 3))
    order = np.array([4, 5, 9])

    with pytest.raises(RuntimeError, match="must follow the requested features"):
        stream_lineage_noise([(values, order[::-1])], order, weights)
    with pytest.raises(RuntimeError, match="must cover every feature"):
        stream_lineage_noise([(values[:, :2], order[:2])], order, weights)
    values[7, 1] = np.nan
    with pytest.raises(ValueError, match="Feature 5 contains non-finite"):
        stream_lineage_noise([(values, order)], order, weights)
    with pytest.raises(ValueError, match="Feature 'Sox9' contains non-finite"):
        stream_lineage_noise(
            [(values, order)], order, weights, feature_names=["Gcg", "Sox9", "Sst"]
        )


def test_the_tested_profiles_are_those_of_a_number_of_modules():
    rng = np.random.default_rng(17)
    ordering, fates = rng.random(300), rng.dirichlet(np.ones(3), 300)
    values = rng.poisson(1.0, size=(7, 300)).astype(float)
    weights = lineage_weights(ordering, fates, np.array([2, 0]), 10, 1.5)

    noise = _noise(values, weights, block=3)

    # Those of the two lineages by themselves, in the order they are tested.
    operator, _, _ = equal_mass_bin_operator(ordering, fates[:, [2, 0]], 10)
    expected = lineage_profiles(values.T, operator, bin_smoothing_matrix(10, 1.5), 2)
    np.testing.assert_allclose(noise.profiles, expected, rtol=1e-12)


def test_a_tested_lineage_needs_cells():
    fates = np.column_stack([np.ones(20), np.zeros(20)])

    with pytest.raises(ValueError, match="needs a positive total weight"):
        lineage_weights(np.arange(20.0), fates, np.array([1]), 5, 2.0)


# Memory


@pytest.mark.parametrize(
    ("n_features", "n_cells", "n_lineages", "n_tested", "rate"),
    [
        (12_000, 400, 3, 3, 0.5),
        # Values in every cell, as those of proteins are, put all features in
        # one group.
        (12_000, 400, 3, 1, 50.0),
        (20, 300_000, 4, 1, 0.5),
        (200, 2_000, 14, 14, 0.5),
    ],
    ids=["many features", "values in every cell", "many cells", "many lineages"],
)
def test_the_test_holds_no_more_than_it_charges(
    n_features, n_cells, n_lineages, n_tested, rate
):
    rng = np.random.default_rng(16)
    ordering = rng.random(n_cells)
    fates = rng.dirichlet(np.ones(n_lineages), n_cells)
    values = np.asfortranarray(rng.poisson(rate, size=(n_cells, 250)).astype(float))
    order = np.arange(n_features)
    starts = range(0, n_features, 250)

    def test(_ledger: Any) -> None:
        weights = lineage_weights(ordering, fates, np.arange(n_tested), 50, 2.0)
        blocks = (
            (values[:, : min(250, n_features - start)], order[start : start + 250])
            for start in starts
        )
        noise = stream_lineage_noise(blocks, order, weights, nthreads=2)
        lineage_profile_changes(
            noise, weights, tested=noise.expressing > 0, log_transform=False
        )

    charge = lineage_noise_bytes(n_features, n_cells, n_lineages, n_tested, 50)

    assert held_within_charge(traced_charge(test).held, charge)
