"""Tests of the feature modules whose number follows from the profiles."""

import tracemalloc
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
from scipy.stats import chi2

from cytearc.trajectory import feature_modules
from cytearc.trajectory.feature_dynamics import aggregate_feature_profiles
from cytearc.trajectory.feature_modules import (
    ProfileChanges,
    ProfileWeights,
    distinct_modules,
    distinct_modules_bytes,
    log2_fold_changes,
    profile_changes,
    profile_evidence,
    profile_noise,
    profile_noise_bytes,
    profile_weights,
    require_profile_bins,
)
from tests.memory_helpers import held_within_charge, traced_reruns
from tests.perturbation_helpers import use_python_kernels

_BINS = 50
_TIME = np.linspace(0.0, 1.0, _BINS)


def _peak_shapes(n_shapes: int) -> np.ndarray:
    """Return narrow peaks spread evenly over the bins, which barely correlate."""
    centers = (np.arange(n_shapes) + 0.5) / n_shapes
    return np.exp(-0.5 * ((_TIME - centers[:, None]) * 2.5 * n_shapes) ** 2)


def _planted_profiles(
    n_shapes: int, per_shape: int, noise: float = 0.15, seed: int = 0
) -> tuple[np.ndarray, np.ndarray]:
    """Return shuffled noisy profiles of known shapes, each on its own scale and offset."""
    rng = np.random.default_rng(seed)
    truth = rng.permutation(np.repeat(np.arange(n_shapes), per_shape))
    shapes = _peak_shapes(n_shapes)
    shapes = (shapes - shapes.mean(1, keepdims=True)) / shapes.std(1, keepdims=True)
    profiles = shapes[truth] + noise * rng.normal(size=(len(truth), _BINS))
    scale = rng.lognormal(size=(len(truth), 1))
    return profiles * scale + rng.normal(size=(len(truth), 1)), truth


def _gradual_profiles(n_features: int, seed: int = 0) -> np.ndarray:
    """Return profiles whose peaks move evenly along the bins, without any groups."""
    rng = np.random.default_rng(seed)
    centers = rng.uniform(0.0, 1.0, size=(n_features, 1))
    signal = np.exp(-0.5 * ((_TIME - centers) / 0.12) ** 2)
    return signal + 0.05 * rng.normal(size=signal.shape)


def _same_partition(left: np.ndarray, right: np.ndarray) -> bool:
    pairs = set(zip(left.tolist(), right.tolist(), strict=True))
    return len(pairs) == len(set(left.tolist())) == len(set(right.tolist()))


def _standardized(profiles: np.ndarray) -> np.ndarray:
    shapes = profiles - profiles.mean(1, keepdims=True)
    return shapes / profiles.std(1, keepdims=True)


def _module_correlations(profiles: np.ndarray, modules: np.ndarray) -> np.ndarray:
    """Correlate the averages of the modules' standardized profiles, two by two."""
    shapes = _standardized(profiles)
    averages = [shapes[modules == module].mean(0) for module in np.unique(modules)]
    correlations = np.corrcoef(averages)
    return correlations[np.triu_indices(len(averages), 1)]


# Features that change along pseudotime


def _bins_by_cells(weights: ProfileWeights) -> np.ndarray:
    """Write out the weights of the bins, bins by ordered cells."""
    matrix = np.zeros((len(weights.first_cells), len(weights.cells)))
    for index, first in enumerate(weights.first_cells):
        values = weights.weights[weights.starts[index] : weights.starts[index + 1]]
        matrix[index, first : first + len(values)] = values
    return matrix


def _centered(matrix: np.ndarray) -> np.ndarray:
    matrix = matrix - matrix.mean(0)
    return matrix - matrix.mean(1, keepdims=True)


def _p_values(
    values: np.ndarray, weights: ProfileWeights, nthreads: int = 1
) -> np.ndarray:
    return profile_evidence(profile_noise(values, weights, nthreads), weights)[0]


def _changes(
    values: np.ndarray,
    weights: ProfileWeights,
    *,
    tested: np.ndarray | None = None,
    nthreads: int = 1,
) -> ProfileChanges:
    rows = values if tested is None else values[tested]
    return profile_changes(
        profile_noise(rows, weights, nthreads),
        weights,
        tested=np.ones(len(values), dtype=bool) if tested is None else tested,
        mean_expression=values.mean(1),
        peak_pseudotime=np.arange(len(values), dtype=float),
        log_transform=False,
    )


def _counts(
    rng: np.random.Generator,
    totals: np.ndarray,
    n_features: int = 6000,
    median: float = 1.0,
) -> np.ndarray:
    """Return overdispersed counts of a constant rate over each cell's total."""
    means = rng.lognormal(np.log(median), 1.5, size=(n_features, 1))
    rates = means * totals * rng.gamma(2.0, 0.5, size=(n_features, len(totals)))
    return rng.poisson(rates) / totals


def _assert_no_more_pass_than_the_level(p_values: np.ndarray) -> None:
    # Four standard errors of a share of the features.
    for level in (0.05, 0.01, 0.001):
        error = np.sqrt(level * (1 - level) / len(p_values))
        assert np.mean(p_values <= level) <= level + 4 * error


@pytest.mark.parametrize(
    ("n_cells", "window", "n_bins"),
    [(400, 40, 20), (401, 41, 20), (100, 1000, 20), (400, 1, 20), (30, 7, 30)],
)
def test_weights_give_the_profiles_of_the_aggregation(n_cells, window, n_bins):
    rng = np.random.default_rng(1)
    ordered = rng.permutation(n_cells)
    values = rng.gamma(2.0, size=(3, n_cells))

    weights = profile_weights(ordered, window, n_bins)

    expected, _ = aggregate_feature_profiles(
        values.T,
        ordered,
        np.arange(3),
        min_expression=0.0,
        window_size=min(window, n_cells),
        n_bins=n_bins,
        smooth=window > 1,
        z_scale=False,
    )
    matrix = _bins_by_cells(weights)
    np.testing.assert_allclose(matrix.sum(1), 1.0)
    np.testing.assert_allclose(values[:, ordered] @ matrix.T, expected)
    parts = np.array_split(np.arange(n_cells), n_bins)
    np.testing.assert_array_equal(weights.edges, [0, *(part[-1] + 1 for part in parts)])


def test_p_values_of_noise_are_uniform_whatever_the_distribution():
    rng = np.random.default_rng(3)
    weights = profile_weights(np.arange(600), 60, 25)

    for values in (rng.normal(size=(6000, 600)), _counts(rng, np.ones(600))):
        p_values = _p_values(values, weights)

        # Counts in few cells leave the test on the safe side.
        _assert_no_more_pass_than_the_level(p_values)
        assert np.mean(p_values <= 0.05) > 0.03


def test_p_values_of_few_cells_follow_the_precision_of_their_noise():
    # The noise of 60 cells is known to about 44 degrees of freedom. With half
    # or twice as many, 0.2% or 2.6% of the features would pass at 1%.
    values = np.random.default_rng(21).normal(size=(20_000, 60))

    p_values = _p_values(values, profile_weights(np.arange(60), 5, 30))

    error = np.sqrt(0.01 * 0.99 / 20_000)
    assert abs(np.mean(p_values <= 0.01) - 0.01) < 4 * error


@pytest.mark.parametrize("median", [0.05, 1.0, 20.0])
@pytest.mark.parametrize(
    "totals",
    [
        np.where(np.arange(1000) < 200, 0.2, 1.0),
        np.where(np.arange(1000) < 900, 1.0, 0.05),
        np.where(np.arange(1000) < 900, 0.1, 1.0),
        20.0 ** -np.linspace(0.0, 1.0, 1000),
    ],
    ids=[
        "fifth of the counts",
        "twentieth at the end",
        "tenfold at the end",
        "falling",
    ],
)
def test_total_counts_that_change_along_pseudotime_are_no_pattern(totals, median):
    # Fewer counts spread the shares more, around the same mean. Where hardly
    # any are left, most features have none, and show no noise themselves.
    rng = np.random.default_rng(4)
    weights = profile_weights(np.arange(1000), 100, 50)

    changes = _changes(_counts(rng, totals, median=median), weights)

    _assert_no_more_pass_than_the_level(changes.p_value)
    assert not changes.changing.any()


def test_features_that_miss_a_stretch_by_chance_are_no_pattern():
    # A twentieth of the counts leaves the last tenth of the cells one count
    # of each feature. The features without any there would show no noise in
    # it if they were judged apart from those that have one.
    rng = np.random.default_rng(22)
    totals = np.where(np.arange(1000) < 900, 1.0, 0.05)
    rates = 0.2 * totals * rng.gamma(2.0, 0.5, size=(4000, 1000))
    values = rng.poisson(rates) / totals

    p_values = _p_values(values, profile_weights(np.arange(1000), 200, 50))

    assert 0.2 < np.mean(values[:, 900:].sum(1) == 0) < 0.6
    _assert_no_more_pass_than_the_level(p_values)


def test_noise_that_is_taken_as_even_would_be_a_pattern():
    # The counterpart of the test above: without the levels of the bins, the
    # noisy fifth holds most of the scatter in a few bins.
    rng = np.random.default_rng(4)
    totals = np.where(np.arange(1000) < 200, 0.2, 1.0)
    weights = profile_weights(np.arange(1000), 100, 50)
    noise = profile_noise(_counts(rng, totals), weights)
    matrix = _bins_by_cells(weights)
    even = _centered(matrix @ matrix.T)

    means = noise[:, 3:53].sum(1) / 1000
    shared = np.trace(even) ** 2 / np.square(even).sum()
    seen = means > 0
    ratios = noise[seen, 0] / (means[seen] * np.trace(even))

    assert np.mean(chi2.sf(ratios * shared, shared) <= 0.01) > 0.02


def test_a_pattern_of_few_cells_is_found():
    # Each of 200 features has counts in 15 of 2,000 cells, all in the first
    # tenth, among 2,000 features without a pattern.
    rng = np.random.default_rng(15)
    others = _counts(rng, np.ones(2000), 2000, median=0.3)
    values = np.zeros((200, 2000))
    for row in values:
        row[rng.choice(200, 15, replace=False)] = 1.0
    scattered = rng.permuted(values, axis=1)
    weights = profile_weights(np.arange(2000), 200, 50)

    p_values = _p_values(np.vstack([others, values, scattered]), weights)

    assert np.median(p_values[2000:2200]) < 1e-3
    assert np.mean(p_values[2200:] < 0.01) <= 0.01


def test_p_values_are_the_tail_of_the_scatter_that_the_noise_gives():
    # Noise five times as wide in the first fifth of the cells.
    rng = np.random.default_rng(5)
    spread = np.where(np.arange(2000) < 400, 5.0, 1.0)
    weights = profile_weights(np.arange(2000), 200, 50)
    matrix = _bins_by_cells(weights) * spread
    spectrum = np.linalg.eigvalsh(_centered(matrix @ matrix.T))
    # The scatter of the profile of normal noise is a sum of its squares, each
    # times an eigenvalue of the covariance of the bins.
    draws = rng.chisquare(1.0, size=(400_000, 50)) @ spectrum
    noise = rng.normal(size=(400, 2000)) * spread
    wave = np.sin(np.linspace(0.0, 2 * np.pi, 2000))

    values = noise + 0.45 * wave
    p_values = _p_values(values, weights)

    profiles = values @ _bins_by_cells(weights).T
    scatters = np.square(profiles - profiles.mean(1, keepdims=True)).sum(1)
    exact = 1.0 - np.searchsorted(np.sort(draws), scatters) / len(draws)
    seen = exact > 2e-4
    # The noise is estimated for each feature, so features scatter about the
    # exact tail, on neither side.
    ratios = np.log(p_values[seen] / exact[seen])
    assert seen.sum() > 100
    assert abs(np.median(ratios)) < 0.1


def test_p_values_separate_patterns_from_noise_whatever_the_scale():
    rng = np.random.default_rng(6)
    time = np.linspace(0.0, 1.0, 800)
    flat = rng.poisson(3.0, size=(50, 800))
    peaked = rng.poisson(
        1.0 + 6.0 * np.exp(-0.5 * ((time - 0.4) / 0.1) ** 2), (50, 800)
    )
    values = np.vstack([flat, peaked]).astype(float)
    weights = profile_weights(np.arange(800), 80, 40)

    p_values = _p_values(values, weights)

    assert p_values[50:].max() < 1e-12 < p_values[:50].min()
    scales = rng.lognormal(0.0, 5.0, size=(100, 1))
    np.testing.assert_allclose(
        _p_values((values - 7.0) * scales, weights), p_values, rtol=1e-6
    )
    np.testing.assert_array_equal(_p_values(values, weights, nthreads=4), p_values)


def test_strong_features_do_not_hide_what_few_counts_do_to_weak_ones():
    # Hardly any of the strong features' noise is that of counting, so it
    # stays nearly the same where the counts fall to a tenth, and that of the
    # weak ones rises tenfold.
    rng = np.random.default_rng(16)
    totals = np.where(np.arange(2000) < 1800, 1.0, 0.1)
    means = np.repeat([100.0, 0.5], [3000, 1000])
    rates = means[:, None] * totals * rng.gamma(2.0, 0.5, size=(4000, 2000))
    values = rng.poisson(rates) / totals
    weights = profile_weights(np.arange(2000), 200, 50)

    p_values = _p_values(values, weights)

    _assert_no_more_pass_than_the_level(p_values[:3000])
    _assert_no_more_pass_than_the_level(p_values[3000:])
    # The order of the features only decides the rounding of sums.
    order = rng.permutation(4000)
    np.testing.assert_allclose(
        _p_values(values[order], weights), p_values[order], rtol=1e-9
    )


def test_features_share_levels_with_those_seen_in_as_many_cells(monkeypatch):
    # Nine features each are seen in 1 to 50 cells. Those of up to 23 cells
    # are the first 200 or more, those of up to 46 the next, and the 36 left
    # over are too few for levels of their own.
    seen = np.repeat(np.arange(1, 51), 9)
    rng = np.random.default_rng(17)
    values = rng.permuted(np.arange(60) < rng.permutation(seen)[:, None], axis=1)
    weights = profile_weights(np.arange(60), 10, 10)
    groups = []
    fit = feature_modules._noise_levels

    def noise_levels(variances, sums, rows, *settings):
        groups.append(np.count_nonzero(values[rows], axis=1))
        return fit(variances, sums, rows, *settings)

    monkeypatch.setattr(feature_modules, "_noise_levels", noise_levels)

    _p_values(values, weights)

    assert [group.min() for group in groups] == [1, 24]
    np.testing.assert_array_equal(np.concatenate(groups), seen)


def test_p_values_read_the_cells_in_their_given_order():
    rng = np.random.default_rng(7)
    ordered = rng.permutation(300)
    values = np.empty((1, 300))
    values[0, ordered] = np.linspace(0.0, 1.0, 300) + rng.normal(0, 0.1, 300)

    in_order = _p_values(values, profile_weights(ordered, 30, 15))
    as_stored = _p_values(values, profile_weights(np.arange(300), 30, 15))

    assert in_order[0] < 1e-12 < as_stored[0]


def test_p_values_of_features_without_noise():
    # Only a step between two equal runs, and one value everywhere, 0.1, whose
    # weighted sums round differently from bin to bin.
    values = np.vstack([np.repeat([0.0, 1.0], 500), np.full(1000, 0.1)])
    weights = profile_weights(np.arange(1000), 100, 10)

    p_values = _p_values(values, weights)

    # The one difference between neighbors leaves two degrees of freedom.
    assert p_values[0] < 1e-4
    assert p_values[1] == 1.0


def test_changes_control_the_false_discovery_rate_over_the_tested_features(
    monkeypatch,
):
    # Of five tests at 1%, the sorted p-values are held against 0.2%, 0.4%,
    # 0.6%, 0.8% and 1%. The largest that passes, 0.58%, takes the smaller ones
    # with it, 0.41% included, which its own threshold refuses. A rate of 5%
    # would keep the 3% too.
    p_values = np.array([0.0058, 0.002, 0.9, 0.0041, 0.03])
    monkeypatch.setattr(
        feature_modules, "profile_evidence", lambda *_: (p_values, np.zeros(5))
    )
    tested = np.array([True, False, True, True, True, True])
    weights = profile_weights(np.arange(30), 1, 5)

    changes = _changes(np.eye(6, 30), weights, tested=tested)

    np.testing.assert_array_equal(changes.p_value, np.insert(p_values, 1, np.nan))
    # Five times the third, over three, is less than what the smaller two give.
    lowest = 5 * 0.0058 / 3
    np.testing.assert_allclose(
        changes.p_value_adjusted, [lowest, np.nan, lowest, 0.9, lowest, 0.0375]
    )
    np.testing.assert_array_equal(
        changes.changing, [True, False, True, False, True, False]
    )


def test_a_feature_that_is_not_tested_has_only_its_mean():
    rng = np.random.default_rng(24)
    values = rng.poisson(1.0 + 9.0 * np.linspace(0.0, 1.0, 300), (4, 300)).astype(float)
    weights = profile_weights(np.arange(300), 30, 15)
    tested = np.array([False, True, True, False])

    changes = _changes(values, weights, tested=tested)

    np.testing.assert_array_equal(changes.mean_expression, values.mean(1))
    # Each tested feature keeps its place, and its peak.
    np.testing.assert_array_equal(changes.peak_pseudotime, [np.nan, 1.0, 2.0, np.nan])
    alone = _changes(values[1:3], weights)
    for name in ("p_value", "p_value_adjusted", "log2_fold_change"):
        found = getattr(changes, name)
        np.testing.assert_array_equal(found[tested], getattr(alone, name))
        assert np.isnan(found[~tested]).all()
    np.testing.assert_array_equal(changes.changing, tested)


def test_the_pattern_is_the_share_of_the_variance_that_noise_does_not_explain():
    # Noise of a known variance, 4, in 20,000 cells, whose estimate is within
    # about a hundredth of it.
    n_cells = 20_000
    rng = np.random.default_rng(25)
    weights = profile_weights(np.arange(n_cells), 200, 50)
    wave = np.sin(np.linspace(0.0, 2 * np.pi, n_cells))
    heights = np.repeat([0.0, 0.05, 0.1, 0.3, 2.0], 40)[:, None]
    values = 2.0 * rng.normal(size=(200, n_cells)) + heights * wave

    patterns = profile_evidence(profile_noise(values, weights), weights)[1]

    bins = _bins_by_cells(weights)
    centered = bins - bins.mean(0)
    noise = 4.0 * np.square(centered).sum()
    scatters = np.square(values @ centered.T).sum(1)
    expected = np.maximum(1.0 - noise / scatters, 0.0)
    np.testing.assert_allclose(patterns, expected, atol=0.03)
    # All of what is no pattern is noise, and nearly none of the strongest.
    assert (patterns[:40] == 0.0).sum() > 10
    assert patterns[-40:].min() > 0.99


def test_fold_changes_are_those_of_the_profile_without_its_noise():
    # The mean, lowest and highest bin of a profile, and the share of it that is
    # a pattern.
    profiles = np.array(
        [
            [4.0, 2.0, 8.0, 1.0],
            # Drawn halfway toward 4, the profile runs from 3 to 6.
            [4.0, 2.0, 8.0, 0.5],
            # A profile that falls to zero has a ratio, 6 over 2, by its noise.
            [4.0, 0.0, 8.0, 0.5],
            [4.0, 0.0, 8.0, 0.0],
            # Without noise the ratio is infinite, and below zero there is none,
            # also where the profile is drawn above it.
            [4.0, 0.0, 8.0, 1.0],
            [4.0, -2.0, 8.0, 0.5],
            [-0.1, -0.3, 0.2, 0.0],
        ]
    ).T

    np.testing.assert_allclose(
        log2_fold_changes(*profiles, log_transform=False),
        [2.0, 1.0, np.log2(3.0), 0.0, np.nan, np.nan, np.nan],
        atol=1e-12,
    )


def test_fold_changes_of_log_transformed_profiles_are_differences():
    # Averages of log1p of the values: a difference of ln 4 is a fourfold change
    # of the values plus 1, and also has one where the profile falls to zero.
    centers = np.log([4.0, 4.0, 2.0])
    lows = np.log([2.0, 2.0, 1.0])
    highs = np.log([8.0, 8.0, 4.0])

    np.testing.assert_allclose(
        log2_fold_changes(
            centers, lows, highs, np.array([1.0, 0.5, 1.0]), log_transform=True
        ),
        [2.0, 1.0, 2.0],
    )


def test_fold_changes_follow_the_true_ones_and_not_the_noise():
    # Counts whose mean is from 0.01 to 3 in each cell, of which every other
    # feature rises up to sixteenfold. In bins of 60 cells the weakest often
    # have none, and the plain ratio of the bins is infinite.
    n_cells = 3_000
    rng = np.random.default_rng(26)
    weights = profile_weights(np.arange(n_cells), 60, 50)
    levels = np.exp(rng.uniform(np.log(0.01), np.log(3.0), 600))
    folds = np.where(np.arange(600) % 2, 2.0 ** rng.uniform(1.0, 4.0, 600), 1.0)
    rise = np.clip((np.linspace(0.0, 1.0, n_cells) - 0.3) / 0.4, 0.0, 1.0)
    means = levels[:, None] * (1.0 + (folds[:, None] - 1.0) * rise)

    values = rng.poisson(means).astype(float)
    changes = _changes(values, weights)

    found = changes.log2_fold_change
    assert np.isfinite(found).all()
    profiles = values @ _bins_by_cells(weights).T
    with np.errstate(divide="ignore"):
        plain = np.log2(profiles.max(1) / profiles.min(1))
    flat = folds == 1.0
    assert np.median(plain[flat]) > 1.0
    assert np.median(found[flat]) < 0.2
    assert np.quantile(found[flat], 0.95) < 1.5
    # The lowest of many bins lies below the true low, so what is left is on
    # the high side, by less than the plain ratio is.
    clear = ~flat & changes.changing
    assert clear.sum() > 200
    error = np.median(found[clear] - np.log2(folds[clear]))
    assert 0.0 < error < 0.5
    assert np.median(plain[clear] - np.log2(folds[clear])) > 1.5 * error


def test_strong_features_are_kept_when_they_are_tested_alone():
    # A rule that compares features with one another keeps none here.
    rng = np.random.default_rng(8)
    time = np.linspace(0.0, 1.0, 600)
    values = rng.poisson(1 + 9 * time, size=(3, 600)).astype(float)
    weights = profile_weights(np.arange(600), 60, 30)

    assert _changes(values, weights).changing.all()
    assert _changes(values[:1], weights).changing.all()


def test_profiles_need_three_bins():
    message = "at least 3 bins; chunk_size gives 2"
    with pytest.raises(ValueError, match=message):
        require_profile_bins(2)
    with pytest.raises(ValueError, match=message):
        profile_weights(np.arange(100), 10, 2)
    require_profile_bins(3)


def test_as_many_bins_as_cells_weigh_each_cell_alone():
    weights = profile_weights(np.arange(50)[::-1], 1, 50)

    np.testing.assert_array_equal(_bins_by_cells(weights), np.eye(50))
    np.testing.assert_array_equal(weights.cells, np.arange(50)[::-1])


# The number of modules


@pytest.mark.parametrize("n_shapes", [2, 3, 6, 10])
@pytest.mark.parametrize("per_shape", [15, 120])
def test_modules_recover_the_planted_shapes(n_shapes, per_shape):
    profiles, truth = _planted_profiles(n_shapes, per_shape)

    modules = distinct_modules(profiles, 0.85)

    # The shapes peak in the order of their numbers, which the modules follow.
    np.testing.assert_array_equal(modules, truth + 1)


def test_modules_of_one_shape_are_one_module():
    profiles, _ = _planted_profiles(1, 300)

    np.testing.assert_array_equal(distinct_modules(profiles, 0.85), np.ones(300))


@pytest.mark.parametrize(("size", "count"), [(20, 4), (12, 3)])
def test_a_module_holds_a_fiftieth_of_the_features(size, count):
    # One of four shapes is rare: 20 of 770 features, or 12 of 762.
    profiles, truth = _planted_profiles(4, 250)
    kept = (truth != 2) | (np.cumsum(truth == 2) <= size)

    modules = distinct_modules(profiles[kept], 0.85)

    assert modules.max() == count
    assert _same_partition(modules, truth[kept]) == (count == 4)


@pytest.mark.parametrize("n_features", [12, 60, 150, 400])
def test_few_features_alike_by_chance_are_no_module(n_features):
    # Noise as strong as the shapes, which peak anywhere.
    profiles = _gradual_profiles(n_features)
    profiles += profiles.std() * np.random.default_rng(21).normal(size=profiles.shape)

    sizes = np.bincount(distinct_modules(profiles, 0.85))[1:]

    assert sizes.min() >= max(5, 0.02 * n_features)


def test_shapes_of_few_features_are_found_beside_gradual_ones():
    # Rises that differ too little for two modules within the limit, and five
    # shapes of 4% of the features each. The shapes correlate with the average
    # rise by 0.7 and with one another by 0.49.
    rng = np.random.default_rng(18)
    midpoints = rng.uniform(0.34, 0.66, size=(2400, 1))
    rises = _standardized(1 / (1 + np.exp(-(_TIME - midpoints) / 0.05)))
    basis = [np.ones(_BINS), rises.mean(0)]
    basis += [
        np.exp(-0.5 * ((_TIME - c) / 0.05) ** 2) for c in (0.1, 0.3, 0.5, 0.7, 0.9)
    ]
    directions = np.linalg.qr(np.column_stack(basis))[0][:, 1:].T
    directions *= np.sign(directions[0] @ rises.mean(0)) * np.sqrt(_BINS)
    shapes = 0.7 * directions[0] + np.sqrt(0.51) * directions[1:]
    profiles = np.vstack([rises, np.repeat(shapes, 120, axis=0)])
    profiles += 0.3 * rng.normal(size=profiles.shape)
    truth = np.r_[np.zeros(2400, dtype=int), np.repeat(np.arange(1, 6), 120)]

    modules = distinct_modules(profiles, 0.85)

    assert modules.max() == 6
    found = [np.bincount(modules[truth == shape]).argmax() for shape in range(6)]
    assert len(set(found)) == 6
    assert np.mean(modules == np.array(found)[truth]) > 0.99


def test_modules_ignore_scale_offset_and_thread_count():
    profiles = _gradual_profiles(700)
    rng = np.random.default_rng(8)
    moved = profiles * rng.lognormal(size=(700, 1)) + rng.normal(size=(700, 1))

    modules = distinct_modules(profiles, 0.85)

    np.testing.assert_array_equal(distinct_modules(profiles, 0.85, 4), modules)
    np.testing.assert_array_equal(distinct_modules(moved, 0.85), modules)


@pytest.mark.parametrize("n_features", [150, 900])
def test_modules_ignore_the_order_of_the_features(n_features):
    profiles = _gradual_profiles(n_features)
    order = np.random.default_rng(19).permutation(n_features)

    modules = distinct_modules(profiles, 0.85)

    np.testing.assert_array_equal(
        distinct_modules(profiles[order], 0.85), modules[order]
    )


@pytest.mark.parametrize("n_features", [150, 900])
def test_no_two_modules_correlate_above_the_limit(n_features):
    # Peaks that move gradually leave no gaps, so only the limit decides.
    profiles = _gradual_profiles(n_features)
    counts = []
    for limit in (0.3, 0.6, 0.85, 0.95):
        modules = distinct_modules(profiles, limit)
        counts.append(modules.max())
        assert _module_correlations(profiles, modules).max() <= limit
        assert np.bincount(modules)[1:].min() >= max(5, 0.02 * n_features)

    assert counts == sorted(counts)
    assert counts[0] < counts[-1]


def test_modules_are_numbered_by_their_median_peak():
    profiles = _gradual_profiles(500)

    modules = distinct_modules(profiles, 0.85)

    peaks = profiles.argmax(1)
    medians = [np.median(peaks[modules == number]) for number in np.unique(modules)]
    assert medians == sorted(medians)


def test_modules_whose_peaks_tie_are_numbered_by_size():
    # All shapes peak in bin 25: without a slope, on a rising and on a falling
    # one. The search finds the smallest second, so that size alone orders them.
    peak = 4.0 * (np.arange(_BINS) == 25)
    rng = np.random.default_rng(9)
    slopes = np.repeat([0.0, 3.0, -3.0], [25, 20, 30])[:, None]
    profiles = peak + slopes * _TIME + 0.01 * rng.normal(size=(75, _BINS))

    modules = distinct_modules(profiles, 0.85)

    np.testing.assert_array_equal(modules, np.repeat([2, 3, 1], [25, 20, 30]))


def test_modules_of_few_or_equal_features():
    rising, falling = _TIME, _TIME[::-1]

    np.testing.assert_array_equal(distinct_modules(rising[None], 0.85), [1])
    # A module holds five features, however few there are.
    np.testing.assert_array_equal(
        distinct_modules(np.repeat([rising, falling], 4, axis=0), 0.85), np.ones(8)
    )
    np.testing.assert_array_equal(
        distinct_modules(np.repeat([rising, falling], 5, axis=0), 0.85),
        np.repeat([2, 1], 5),
    )
    np.testing.assert_array_equal(
        distinct_modules(np.tile(rising, (300, 1)), 0.85), np.ones(300)
    )
    # A feature without any change has no shape to standardize.
    flat = np.vstack([np.tile(rising, (5, 1)), np.ones((1, _BINS))])
    assert np.isfinite(distinct_modules(flat, 0.85)).all()


def test_an_added_module_starts_from_the_best_of_several_places():
    # Two modules of unrelated profiles, which settle differently from each place.
    profiles = _standardized(np.random.default_rng(13).normal(size=(60, 8)))

    def settled_scatter(place: int) -> float:
        centers = np.stack([profiles.mean(0), profiles[place]])
        for _ in range(100):
            nearest = ((profiles[:, None] - centers) ** 2).sum(2).argmin(1)
            centers = np.stack([profiles[nearest == c].mean(0) for c in range(2)])
        return ((profiles[:, None] - centers) ** 2).sum(2).min(1).sum()

    distances = ((profiles - profiles.mean(0)) ** 2).sum(1)
    between = ((profiles[:, None] - profiles) ** 2).sum(2)
    gains = np.maximum(distances[:, None] - between, 0).sum(0)
    places = np.argsort(-gains, kind="stable")
    scatter = [settled_scatter(place) for place in places[:12]]

    averages = feature_modules._add_module(
        profiles, np.ones(60), profiles.mean(0, keepdims=True), 1.0, 1.0
    )

    reached = ((profiles[:, None] - averages) ** 2).sum(2).min(1).sum()
    assert reached == pytest.approx(min(scatter))
    # The place that lowers the scatter most before settling is not the best.
    assert min(scatter) < scatter[0] * (1 - 1e-6)


@pytest.mark.parametrize("candidates", [1, 12])
@pytest.mark.parametrize(
    ("weight", "limit", "least", "expected"),
    [
        # Splitting the first pair lowers the scatter most.
        (0.2, 0.3, 0.2, "split"),
        # The halves of a pair correlate by 0.27, or are too small.
        (0.2, 0.2, 0.2, "own"),
        (1.25, 0.3, 1.25, "own"),
        # The last group is too small as well.
        (0.2, 0.2, 0.25, None),
        (0.2, 0.3, 1.25, None),
        # The first half is large enough, and what it leaves is not.
        (0.0, 0.3, 1.05, None),
    ],
)
def test_a_module_is_added_where_it_fits(
    weight, limit, least, expected, candidates, monkeypatch
):
    # Tried one at a time, the last group comes after every half of a pair.
    monkeypatch.setattr(feature_modules, "_CANDIDATES", candidates)
    # Shapes at right angles to each other, of variance 1.
    vectors = np.random.default_rng(20).normal(size=(12, 4))
    basis = np.linalg.qr(np.column_stack([np.ones(12), vectors]))[0]
    first, second, turn, other = basis[:, 1:].T * np.sqrt(12)
    # Two modules of a pair each, and a group unlike all others.
    groups = np.stack(
        [
            0.8 * first + 0.6 * turn,
            0.8 * first - 0.6 * turn,
            0.8 * second + 0.6 * turn,
            0.8 * second - 0.6 * turn,
            other,
        ]
    )
    weights = np.array([1.1, 1.0, 1.0, 1.0, weight])

    settled = feature_modules._add_module(
        groups, weights, 0.8 * np.stack([first, second]), limit, least
    )

    if expected is None:
        assert settled is None
        return
    assert len(settled) == 3
    modules = ((groups[:, None] - settled) ** 2).sum(2).argmin(1)
    if expected == "split":
        assert _same_partition(modules[:4], np.array([0, 1, 2, 2]))
    else:
        assert _same_partition(modules, np.array([0, 0, 1, 1, 2]))


def test_small_groups_average_every_profile_once():
    profiles = _gradual_profiles(700)
    rows = np.arange(700)

    groups, sizes = feature_modules._small_groups(profiles, rows, 0)

    assert len(groups) == len(sizes) <= 200
    assert sizes.sum() == 700
    np.testing.assert_allclose(sizes @ groups / 700, profiles.mean(0))
    # Another start draws other profiles, and few profiles stay as they are.
    other, _ = feature_modules._small_groups(profiles, rows, 1)
    assert not np.array_equal(other, groups)
    few, ones = feature_modules._small_groups(profiles[:200], rows[:200][::-1], 0)
    np.testing.assert_array_equal(few, profiles[:200][::-1])
    np.testing.assert_array_equal(ones, np.ones(200))


def test_modules_are_added_until_no_further_one_fits():
    profiles, truth = _planted_profiles(4, 30)
    shapes = _standardized(profiles)

    grown = feature_modules._grow_modules(shapes, np.ones(120), 0.85, 5.0)

    assert [len(averages) for averages in grown] == [1, 2, 3, 4]
    np.testing.assert_allclose(grown[0][0], shapes.mean(0))
    nearest = ((shapes[:, None] - grown[-1]) ** 2).sum(2).argmin(1)
    assert _same_partition(nearest, truth)


def test_the_most_modules_that_fit_every_profile_are_settled():
    profiles, truth = _planted_profiles(4, 100)
    # The first shape is rare.
    kept = (truth != 0) | (np.cumsum(truth == 0) <= 10)
    shapes, truth = _standardized(profiles[kept]), truth[kept]
    centers = np.stack([shapes[truth == shape].mean(0) for shape in range(4)])
    # The last shape has two averages in the largest set.
    split = np.vstack([centers[:3], shapes[truth == 3][:2]])
    grown = [shapes.mean(0, keepdims=True), centers[1:], centers, split]

    def modules(limit: float, least: float) -> np.ndarray:
        return feature_modules._settle_modules(shapes, grown, limit, least)

    assert _same_partition(modules(0.85, 5.0), truth)
    assert len(np.unique(modules(1.0, 5.0))) == 5
    # The rare shape is too small for a module, or all shapes are.
    assert len(np.unique(modules(0.85, 11.0))) == 3
    np.testing.assert_array_equal(modules(0.85, 200.0), np.zeros(310))


def test_the_grouping_that_agrees_best_with_all_others_is_returned():
    thirds = np.repeat([0, 1, 2], 20)
    # The same groups by other names, and three that each move other features.
    renamed = np.array([2, 0, 1])[thirds]
    halves = np.tile([0, 1], 30)
    moved = [halves.copy() for _ in range(3)]
    for index, grouping in enumerate(moved):
        grouping[4 * index : 4 * index + 4] = 1 - grouping[4 * index : 4 * index + 4]

    best = feature_modules._most_agreeing

    # Two groupings that match exactly lose to three that are close.
    assert best([thirds, renamed, *moved]) is moved[0]
    assert best([thirds, *moved[::-1], renamed]) is moved[2]
    # The first of equal ones, and one alone.
    assert best([halves, renamed, thirds]) is renamed
    assert best([thirds]) is thirds


@pytest.mark.parametrize(("per_shape", "n_starts"), [(50, 1), (100, 15)])
def test_every_start_searches_and_the_most_agreeing_one_is_returned(
    per_shape, n_starts, monkeypatch
):
    profiles, truth = _planted_profiles(3, per_shape)
    seeds, compared = [], []
    small_groups = feature_modules._small_groups

    def drawn_groups(shapes, order, seed):
        seeds.append(seed)
        return small_groups(shapes, order, seed)

    def most_agreeing(groupings):
        compared.extend(groupings)
        return truth

    monkeypatch.setattr(feature_modules, "_small_groups", drawn_groups)
    monkeypatch.setattr(feature_modules, "_most_agreeing", most_agreeing)

    np.testing.assert_array_equal(distinct_modules(profiles, 0.85), truth + 1)
    assert seeds == list(range(n_starts))
    assert all(_same_partition(grouping, truth) for grouping in compared)
    assert len(compared) == n_starts


@pytest.mark.parametrize(
    ("profiles", "message"),
    [
        (np.ones(5), r"its shape is \(5,\)"),
        (np.ones((0, 5)), r"its shape is \(0, 5\)"),
        (np.ones((4, 2)), r"its shape is \(4, 2\)"),
        (np.array([[0.0, 1.0, np.nan]]), "must be finite"),
    ],
)
def test_modules_refuse_profiles_without_shapes(profiles, message):
    with pytest.raises(ValueError, match=message):
        distinct_modules(profiles, 0.85)


# Kernels, compiled and as Python


def _kernel(name: str, compiled: bool) -> Any:
    kernel = getattr(feature_modules, name)
    return kernel if compiled else getattr(kernel, "py_func", kernel)


_COMPILED = pytest.mark.parametrize("compiled", [True, False], ids=["jit", "python"])


def _kernel_arguments(weights: ProfileWeights) -> tuple[Any, ...]:
    return weights.edges, weights.first_cells, weights.starts, weights.weights


_LAYOUTS = pytest.mark.parametrize(
    ("n_cells", "window", "n_bins"),
    [(60, 1, 10), (101, 20, 7), (120, 50, 40), (90, 90, 12), (3, 1, 3)],
)


@_COMPILED
@_LAYOUTS
def test_the_noise_of_features_matches_their_differences(
    monkeypatch, compiled, n_cells, window, n_bins
):
    if not compiled:
        use_python_kernels(monkeypatch, feature_modules)
    rng = np.random.default_rng(9)
    values = rng.gamma(1.0, size=(2, n_cells)) - 3.0
    values[1, values[1] < -2.0] = -2.0
    ordered = rng.permutation(n_cells)
    weights = profile_weights(ordered, window, n_bins)

    found = feature_modules._features_noise(
        values, ordered, *_kernel_arguments(weights)
    )

    for row, noise in zip(values[:, ordered], found, strict=True):
        profile = _bins_by_cells(weights) @ row
        halves = np.diff(row) ** 2 / 2
        # The first and the last cell have one neighbor, the others two.
        variances = np.r_[halves[0], (halves[1:] + halves[:-1]) / 2, halves[-1]]
        above = row - row.min()
        np.testing.assert_allclose(
            noise,
            [
                np.square(profile - profile.mean()).sum(),
                np.square(halves).sum(),
                np.count_nonzero(above),
                *(part.sum() for part in np.array_split(variances, n_bins)),
                *(part.sum() for part in np.array_split(above, n_bins)),
                profile.mean(),
                profile.min(),
                profile.max(),
            ],
            atol=1e-12,
        )


@_COMPILED
@_LAYOUTS
def test_the_covariance_of_the_bins_matches_the_one_written_out(
    compiled, n_cells, window, n_bins
):
    levels = np.random.default_rng(10).gamma(1.0, size=n_bins)
    weights = profile_weights(np.arange(n_cells), window, n_bins)
    matrix = _bins_by_cells(weights)
    parts = np.array_split(np.arange(n_cells), n_bins)
    variances = np.repeat(levels, [len(part) for part in parts])
    covariance = _centered((matrix * variances) @ matrix.T)

    band = _kernel("_noise_band", compiled)(
        levels, *_kernel_arguments(weights), weights.width
    )
    traces = _kernel("_band_traces", compiled)(band)

    np.testing.assert_allclose(
        traces,
        [
            np.trace(covariance),
            np.trace(covariance @ covariance),
            np.trace(covariance @ covariance @ covariance),
        ],
        atol=1e-12,
    )


@_COMPILED
def test_noise_levels_stop_at_their_limit_of_steps(compiled):
    # One feature in two bins of two cells, with variances of 3 and 1 and values
    # of 1 and 3. Even levels put the feature's factor at 1. With one more even
    # feature the bins' levels are (2 + 3) / (2 + 1) and (2 + 1) / (2 + 3), which
    # average 1 after a factor of 15 / 17. A second step would move them on.
    variances = np.array([[9.0, 0.0], [3.0, 1.0]])
    values = np.array([[5.0, 5.0], [1.0, 3.0]])
    # The first feature is not among those that share the levels.
    given = (variances, values, np.array([1]), np.array([0, 2, 4]), 1e-9)

    levels, even = _kernel("_noise_levels", compiled)(*given, 1)
    later, _ = _kernel("_noise_levels", compiled)(*given, 2)

    np.testing.assert_allclose(levels, [25 / 17, 9 / 17], rtol=1e-14)
    np.testing.assert_allclose(even, [1.0], rtol=1e-14)
    assert np.abs(later - levels).max() > 0.01


@_COMPILED
def test_noise_levels_are_those_that_all_features_share(compiled):
    # The noise of each feature is the product of its factor, its values and
    # the level of the bin, of which the last has twice as many cells.
    rng = np.random.default_rng(11)
    edges = np.array([0, 10, 20, 30, 50])
    levels = np.array([0.5, 2.0, 1.0, 0.75])
    values = rng.gamma(2.0, size=(5000, 4)) * np.diff(edges)
    factors = rng.lognormal(size=(5000, 1))
    variances = factors * values * levels
    rows = rng.permutation(5000)

    def fit(*sums):
        return _kernel("_noise_levels", compiled)(*sums, edges, 1e-9, 200)

    found, even = fit(variances, values, rows)

    # One more feature's worth of even noise moves them by 1 in 5,000.
    np.testing.assert_allclose(found, levels, rtol=1e-3)
    # The variance at an even value, in cells whose levels average 1.
    np.testing.assert_allclose(
        even, (factors[:, 0] * values.sum(1) / 50)[rows], rtol=1e-3
    )
    # Where no feature has values the level is that of even noise.
    variances[:, 1] = values[:, 1] = 0.0
    found, _ = fit(variances, values, np.arange(200))
    assert found[1] == pytest.approx(1.0, abs=0.2)
    np.testing.assert_allclose(
        found[[0, 2]] / found[3], levels[[0, 2]] / 0.75, rtol=0.02
    )


@_COMPILED
def test_the_nearest_center_is_the_first_of_equal_ones(compiled):
    # Centers in columns, at squared distances of 5, 1, 1 and 4 from the profile.
    bin_centers = np.array([[1.0, 0.0, 1.0, 2.0], [2.0, 1.0, 0.0, 0.0]])
    distances = np.empty(4)

    nearest = _kernel("_nearest_center", compiled)(np.zeros(2), bin_centers, distances)

    assert nearest == 1
    np.testing.assert_array_equal(distances, [5.0, 1.0, 1.0, 4.0])


@_COMPILED
def test_profiles_join_the_nearest_center_and_the_first_of_equal_ones(compiled):
    rng = np.random.default_rng(10)
    profiles = rng.normal(size=(300, 4))
    centers = rng.normal(size=(5, 4))
    centers[3] = centers[1]
    squares = ((profiles[:, None] - centers) ** 2).sum(2)
    labels = np.full(300, -1)
    margins = np.empty(300)
    assign = _kernel("_assign_profiles", compiled)
    state = (np.zeros(5), labels, margins)

    assert assign(profiles, centers, *state) == 300
    np.testing.assert_array_equal(labels, squares.argmin(1))
    assert 1 in labels and 3 not in labels
    ranked = np.sort(np.sqrt(squares), axis=1)
    np.testing.assert_allclose(margins, ranked[:, 1] - ranked[:, 0], atol=1e-12)
    assert assign(profiles, centers, *state) == 0


@_COMPILED
def test_profiles_that_centers_hardly_move_for_are_measured_once(compiled):
    rng = np.random.default_rng(12)
    profiles = rng.normal(size=(300, 4))
    centers = rng.normal(size=(6, 4))
    labels = np.full(300, -1)
    margins = np.empty(300)
    assign = _kernel("_assign_profiles", compiled)
    assign(profiles, centers, np.zeros(6), labels, margins)

    for step in (0.01, 0.3, 0.02, 1.0, 0.05):
        before = labels.copy()
        clear = margins.copy()
        moves = step * rng.normal(size=(6, 4))
        centers += moves
        shifts = np.sqrt((moves**2).sum(1))

        moved = assign(profiles, centers, shifts, labels, margins)

        squares = ((profiles[:, None] - centers) ** 2).sum(2)
        np.testing.assert_array_equal(labels, squares.argmin(1))
        assert moved == np.count_nonzero(labels != before)
        # A profile keeps the margin that the shifts leave it, if any.
        left = clear - shifts[before] - shifts.max()
        kept = left > 1e-6
        assert 0 < np.count_nonzero(kept) or step == 1.0
        np.testing.assert_allclose(margins[kept], left[kept])


@_COMPILED
def test_a_center_moves_to_the_weighted_mean_of_its_profiles(compiled):
    profiles = np.array([[1.0, 2.0], [4.0, 5.0], [7.0, 7.0]])
    centers = np.full((3, 2), 9.0)

    totals = _kernel("_average_profiles", compiled)(
        profiles, np.array([1.0, 2.0, 5.0]), np.array([0, 0, 2]), centers
    )

    np.testing.assert_array_equal(totals, [3.0, 0.0, 5.0])
    # The center without profiles stays.
    np.testing.assert_allclose(centers, [[3.0, 4.0], [9.0, 9.0], [7.0, 7.0]])


@_COMPILED
def test_added_centers_settle_on_the_groups_with_their_scatter_and_sizes(compiled):
    # Two pairs of groups, and one center between them.
    groups = np.array([[0.0, 0.0], [0.0, 2.0], [10.0, 0.0], [10.0, 2.0]])
    weights = np.array([1.0, 3.0, 1.0, 1.0])
    centers = np.array([[5.0, 1.0]])

    settled, scatter, sizes = _kernel("_settle_candidates", compiled)(
        groups, weights, centers, np.array([0, 3]), 20
    )

    pairs = [[0.0, 1.5], [10.0, 1.0]]
    for candidate, held in zip(settled, sizes, strict=True):
        order = np.argsort(candidate[:, 0])
        np.testing.assert_allclose(candidate[order], pairs)
        np.testing.assert_array_equal(held[order], [4.0, 2.0])
    # One group of weight 1 is 1.5 away and one of weight 3 is 0.5 away; the
    # other pair is 1 away on both sides.
    np.testing.assert_allclose(scatter, 1.5**2 + 3 * 0.5**2 + 2.0)
    # Too few steps leave the scatter of the last assignment.
    once, _ = _kernel("_settle_groups", compiled)(
        groups, weights, np.array([[0.0, 0.0], [10.0, 0.0]]), 1
    )
    assert once == pytest.approx(3 * 4.0 + 4.0)
    centers = np.array([[0.0, 0.0], [10.0, 0.0], [99.0, 0.0]])
    last, held = _kernel("_settle_groups", compiled)(groups, weights, centers, 20)
    assert last == pytest.approx(5.0)
    np.testing.assert_allclose(centers, [*pairs, [99.0, 0.0]])
    np.testing.assert_array_equal(held, [4.0, 2.0, 0.0])


@_COMPILED
def test_the_gains_of_a_center_match_the_distances_to_the_others(compiled):
    rng = np.random.default_rng(11)
    groups = rng.normal(size=(30, 6))
    weights = rng.uniform(1.0, 5.0, size=30)
    centers = 0.5 * rng.normal(size=(3, 6))
    nearest = ((groups[:, None] - centers) ** 2).sum(2).min(1)
    between = ((groups[:, None] - groups) ** 2).sum(2)

    reductions, taken = _kernel("_added_center_gains", compiled)(
        groups, weights, centers
    )

    np.testing.assert_allclose(
        reductions, (weights * np.maximum(nearest - between, 0.0)).sum(1)
    )
    np.testing.assert_allclose(taken, (between < nearest) @ weights)


@_COMPILED
def test_the_most_alike_averages_are_those_of_the_highest_correlation(compiled):
    most_alike = _kernel("_most_alike", compiled)
    averages = np.random.default_rng(12).normal(size=(6, 10)) + 5.0
    correlations = np.corrcoef(averages) - 2 * np.eye(6)

    highest, left, right = most_alike(averages)

    assert highest == pytest.approx(correlations.max())
    assert (left, right) == np.unravel_index(correlations.argmax(), (6, 6))
    assert most_alike(averages[:1])[0] == -1.0
    # An average that does not vary correlates with nothing.
    assert most_alike(np.vstack([averages[:1], np.ones((1, 10))]))[0] == -1.0


# Memory


def _peak_bytes(call: Callable[[], Any]) -> int:
    """Return the most bytes that ``call`` holds at once beside what is held already."""

    def traced() -> int:
        before, _ = tracemalloc.get_traced_memory()
        call()
        return tracemalloc.get_traced_memory()[1] - before

    return traced_reruns(traced)[0]


def test_modules_hold_no_more_than_they_charge():
    profiles = _gradual_profiles(8_000)

    peak = _peak_bytes(lambda: distinct_modules(profiles, 0.85))

    assert held_within_charge(peak, distinct_modules_bytes(*profiles.shape))


@pytest.mark.parametrize("window", [1, 200, 40_000])
@pytest.mark.parametrize("nthreads", [1, 4])
def test_the_profile_test_holds_no_more_than_it_charges(window, nthreads):
    ordered = np.arange(40_000)
    values = np.random.default_rng(10).normal(size=(8, 40_000))

    def test_profiles() -> None:
        _changes(values, profile_weights(ordered, window, 50), nthreads=nthreads)

    peak = _peak_bytes(test_profiles)

    assert held_within_charge(
        peak, profile_noise_bytes(8, 40_000, window, 50, nthreads)
    )


def test_the_test_of_many_features_holds_no_more_than_it_charges():
    # The features hold most here: their noise and what is found of each.
    values = np.random.default_rng(27).normal(size=(60_000, 24))
    weights = profile_weights(np.arange(24), 1, 6)

    peak = _peak_bytes(lambda: _changes(values, weights))

    assert held_within_charge(peak, profile_noise_bytes(60_000, 24, 1, 6, 1))
