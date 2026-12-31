"""Tests of which features change along pseudotime, by how much and where their profiles peak."""

from typing import Any

import numpy as np
import pytest
from scipy.stats import chi2

from cytearc.trajectory import feature_changes
from cytearc.trajectory.feature_dynamics import aggregate_feature_profiles
from cytearc.trajectory.feature_changes import (
    ProfileChanges,
    ProfileWeights,
    log2_fold_changes,
    profile_changes,
    profile_evidence,
    profile_noise,
    profile_noise_bytes,
    profile_weights,
    require_profile_bins,
)
from tests.memory_helpers import held_within_charge, traced_charge
from tests.perturbation_helpers import python_kernel, use_python_kernels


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
    fit = feature_changes._noise_levels

    def noise_levels(variances, sums, rows, *settings):
        groups.append(np.count_nonzero(values[rows], axis=1))
        return fit(variances, sums, rows, *settings)

    monkeypatch.setattr(feature_changes, "_noise_levels", noise_levels)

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
        feature_changes, "profile_evidence", lambda *_: (p_values, np.zeros(5))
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


# Kernels, compiled and as Python


def _kernel(name: str, compiled: bool) -> Any:
    kernel = getattr(feature_changes, name)
    return kernel if compiled else python_kernel(kernel)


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
        use_python_kernels(monkeypatch, feature_changes)
    rng = np.random.default_rng(9)
    values = rng.gamma(1.0, size=(2, n_cells)) - 3.0
    values[1, values[1] < -2.0] = -2.0
    ordered = rng.permutation(n_cells)
    weights = profile_weights(ordered, window, n_bins)

    found = feature_changes._features_noise(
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


@pytest.mark.parametrize("window", [1, 200, 40_000])
@pytest.mark.parametrize("nthreads", [1, 4])
def test_the_profile_test_holds_no_more_than_it_charges(window, nthreads):
    ordered = np.arange(40_000)
    values = np.random.default_rng(10).normal(size=(8, 40_000))

    def test_profiles() -> None:
        _changes(values, profile_weights(ordered, window, 50), nthreads=nthreads)

    peak = traced_charge(lambda _ledger: test_profiles()).held

    assert held_within_charge(
        peak, profile_noise_bytes(8, 40_000, window, 50, nthreads)
    )


def test_the_test_of_many_features_holds_no_more_than_it_charges():
    # The features hold most here: their noise and what is found of each.
    values = np.random.default_rng(27).normal(size=(60_000, 24))
    weights = profile_weights(np.arange(24), 1, 6)

    peak = traced_charge(lambda _ledger: _changes(values, weights)).held

    assert held_within_charge(peak, profile_noise_bytes(60_000, 24, 1, 6, 1))
