"""Tests of which features change along each lineage of a fate map, by how much and where."""

from itertools import product
from typing import Any

import numpy as np
import pytest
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
    n_cells: int, sizes: tuple[float, ...], *, seed: int = 0
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Cells of a trunk that parts at 0.5 into ends of the given shares.

    Returns the pseudotime, the end of each cell (-1 in the trunk) and the
    fate probabilities. Those of a cell near the branch point are uncertain,
    and a tenth is still shared by the others at the ends.
    """
    rng = np.random.default_rng(seed)
    time = np.sort(rng.random(n_cells))
    ends = np.where(time < 0.5, -1, rng.choice(len(sizes), n_cells, p=sizes))
    base = np.asarray(sizes)
    certain = np.clip((time - 0.5) / 0.2, 0.0, 1.0)[:, np.newaxis] * 0.9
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


@pytest.mark.parametrize("smoothing", [0.0, 1.5])
@_COMPILED
def test_what_other_lineages_bring_in_is_the_excess_that_their_cells_are_expected_to_hold(
    monkeypatch, compiled, smoothing
):
    if not compiled:
        use_python_kernels(monkeypatch, lineage_changes)
    n_bins = 6
    ordering, _, fates = _branching(130, (0.6, 0.35, 0.05), seed=3)
    # The third lineage has fewer cells than bins, whose cells they share.
    assert fates[:, 2].sum() < 7
    rng = np.random.default_rng(3)
    values = rng.gamma(1.0, size=(4, 130))

    weights = lineage_weights(ordering, fates, np.array([1, 2]), n_bins, smoothing)
    noise = _noise(values, weights)

    kernel = bin_smoothing_matrix(n_bins, smoothing)
    kernel = np.eye(n_bins) if kernel is None else kernel
    shares = weights.operator.toarray().reshape(3, n_bins, 130)
    np.testing.assert_allclose(shares.sum(2), 1.0)
    places = shares / shares.sum(1, keepdims=True)
    for row, feature in enumerate(values):
        profiles = kernel @ (shares @ feature).T
        for column, lineage in enumerate([1, 2]):
            brought = np.zeros(n_bins)
            for cell in range(130):
                at_place = [places[m, :, cell] @ profiles[:, m] for m in range(3)]
                excess = sum(
                    fates[cell, m] * (at_place[m] - at_place[lineage]) for m in range(3)
                )
                brought += shares[lineage, :, cell] * excess
            brought = kernel @ brought
            profile = profiles[:, lineage]
            for version, expected in enumerate((profile, profile - brought, brought)):
                assert noise.scatters[row, column, version] == pytest.approx(
                    np.square(expected - expected.mean()).sum()
                )
            np.testing.assert_allclose(
                noise.extents[row, column],
                [profile.mean(), profile.min(), profile.max()],
            )
            assert noise.peaks[row, column] == profile.argmax()
    np.testing.assert_allclose(
        weights.bin_pseudotime, (shares @ ordering)[[1, 2]], rtol=1e-12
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
    weights = lineage_weights(ordering, fates, np.arange(2), 8, 1.0)
    levels = np.random.default_rng(0).gamma(2.0, size=50)

    by_cell = np.repeat(levels, np.diff(weights.edges))
    bins = weights.operator.toarray()[:, np.argsort(ordering)]

    np.testing.assert_allclose(
        weights.bin_covariance(levels), (bins * by_cell) @ bins.T, atol=1e-15
    )


# The test


def test_the_larger_p_value_of_the_profile_and_of_what_others_leave_counts():
    rng = np.random.default_rng(5)
    ordering, _, fates = _branching(900, (0.6, 0.4))
    weights = lineage_weights(ordering, fates, np.array([0]), 30, 2.0)
    noise = _noise(_counts(rng, np.full((300, 900), 2.0)), weights)
    tested = np.ones((300, 1), dtype=bool)
    small = noise.scatters[0, 0, 0]
    scatters = np.array(
        [[small, small, 0.0], [small, 30 * small, 0.0], [30 * small, small, 0.0]]
    )
    noise.scatters[:4, 0] = [*scatters, [30 * small, 30 * small, 0.0]]
    # The four features differ in nothing else.
    for name in (
        "lineage_variances",
        "lineage_squares",
        "lineage_values",
        "means",
        "seen",
        "variances",
        "values",
    ):
        getattr(noise, name)[:4] = getattr(noise, name)[0]

    p_values, patterns = lineage_evidence(noise, weights, tested)

    neither, removed_only, plain_only, both = p_values[:4, 0]
    assert both < 1e-6 < 0.01 < min(neither, removed_only, plain_only)
    assert patterns[3, 0] > 0.8
    assert max(patterns[:3, 0]) < 0.5
    # What others bring in is an estimate, so its scatter counts as noise.
    noise.scatters[3, 0, 2] = 30 * small
    assert lineage_evidence(noise, weights, tested)[0][3, 0] > 0.01


def test_p_values_are_the_tail_of_the_scatter_that_the_noise_gives():
    # Normal noise twice as wide in the first third of the cells, of which
    # each counts by a weight of its own.
    rng = np.random.default_rng(6)
    n_cells = 3000
    ordering = np.arange(n_cells, dtype=float)
    fates = rng.beta(0.7, 0.7, size=(n_cells, 1))
    spread = np.where(ordering < n_cells // 3, 2.0, 1.0)
    weights = lineage_weights(ordering, fates, np.array([0]), 50, 2.0)
    bins = weights.smoothing @ weights.operator.toarray()
    centered = (bins - bins.mean(0)) * spread
    draws = rng.chisquare(1.0, size=(400_000, 50)) @ np.linalg.eigvalsh(
        centered @ centered.T
    )
    wave = 0.12 * np.sin(np.linspace(0.0, 2 * np.pi, n_cells))
    values = rng.normal(size=(400, n_cells)) * spread + wave

    noise = _noise(values, weights)
    p_values, _ = lineage_evidence(noise, weights, np.ones((400, 1), dtype=bool))

    scatters = np.square(values @ bins.T - (values @ bins.T).mean(1)[:, None]).sum(1)
    exact = 1.0 - np.searchsorted(np.sort(draws), scatters) / len(draws)
    seen = exact > 2e-4
    ratios = np.log(p_values[seen, 0] / exact[seen])
    assert seen.sum() > 300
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


def test_strong_markers_pass_along_other_lineages_unless_what_they_bring_is_removed():
    # Their own cells belong to the other lineage with a twentieth.
    rng = np.random.default_rng(8)
    time, ends, fates = _branching(12_000, (0.5, 0.5))
    late = np.clip((time - 0.55) / 0.2, 0.0, 1.0)
    base = np.exp(rng.uniform(np.log(0.05), np.log(0.5), 40))[:, np.newaxis]
    markers = [base * (1 + 150 * late * (ends == end)) for end in range(2)]
    flat = np.repeat(base, 4, axis=0) * np.ones(12_000)
    weights = lineage_weights(time, fates, np.arange(2), 50, 2.0)
    noise = _noise(_counts(rng, np.vstack([*markers, flat])), weights, nthreads=2)

    def called() -> np.ndarray:
        changes = lineage_profile_changes(
            noise, weights, tested=noise.expressing >= 10, log_transform=False
        )
        parts = np.split(changes.changing, [40, 80])
        return np.array([part.mean(0) for part in parts])

    np.testing.assert_allclose(called(), [[1, 0], [0, 1], [0, 0]], atol=0.02)
    noise.scatters[..., 1] = noise.scatters[..., 0]
    noise.scatters[..., 2] = 0.0
    np.testing.assert_allclose(called(), [[1, 1], [1, 1], [0, 0]], atol=0.02)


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
    # A profile is drawn toward its mean by the share that noise explains, the
    # same for its highest and lowest bin, so its size gives the share.
    centers, lows, highs = profiles.mean(2), profiles.min(2), profiles.max(2)
    ratios = 2.0**changes.log2_fold_change
    kept = centers * (ratios - 1) / (highs - centers + ratios * (centers - lows))
    assert ((kept >= -1e-12) & (kept < 1.0)).all()
    order = np.argsort(changes.p_value[:, 0])
    varied = kept[:, 0] > 1e-9
    assert 40 < varied.sum() < 300
    assert spearmanr(changes.p_value[varied, 0], -kept[varied, 0]).statistic > 0.95
    assert (kept[order[:40], 0] > 0.5).all()
    assert np.median(changes.log2_fold_change[:40, 0]) == pytest.approx(3.0, abs=0.5)
    assert np.median(changes.log2_fold_change[40:]) < 0.2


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

    spans = (noise.extents[..., 2] - noise.extents[..., 1]) / np.log(2.0)
    shares = changes.log2_fold_change / spans
    assert ((shares > 0.8) & (shares < 1.0)).all()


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
    time, _, fates = _branching(500, (0.7, 0.3))
    values = rng.poisson(0.5, size=(41, 500)).astype(float) - 1.0
    weights = lineage_weights(time, fates, np.arange(2), 20, 2.0)

    whole = _noise(values, weights)
    parts = _noise(values, weights, block=7, nthreads=4)

    for name in LineageNoise.__dataclass_fields__:
        np.testing.assert_allclose(
            getattr(parts, name), getattr(whole, name), rtol=1e-12, atol=1e-12
        )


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


def test_a_tested_lineage_needs_cells():
    fates = np.column_stack([np.ones(20), np.zeros(20)])

    with pytest.raises(ValueError, match="needs a positive total weight"):
        lineage_weights(np.arange(20.0), fates, np.array([1]), 5, 2.0)


# Memory


@pytest.mark.parametrize(
    ("n_features", "n_cells", "n_lineages", "n_tested"),
    [(12_000, 400, 3, 3), (20, 300_000, 4, 1), (200, 2_000, 14, 14)],
    ids=["many features", "many cells", "many lineages"],
)
def test_the_test_holds_no_more_than_it_charges(
    n_features, n_cells, n_lineages, n_tested
):
    rng = np.random.default_rng(16)
    ordering = rng.random(n_cells)
    fates = rng.dirichlet(np.ones(n_lineages), n_cells)
    values = np.asfortranarray(rng.poisson(0.5, size=(n_cells, 250)).astype(float))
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
