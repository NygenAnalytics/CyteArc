"""Tests of the feature modules whose number follows from the profiles."""

import tracemalloc
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
from scipy.stats import f as f_distribution

from cytearc.trajectory import feature_modules
from cytearc.trajectory.feature_dynamics import aggregate_feature_profiles
from cytearc.trajectory.feature_modules import (
    distinct_modules,
    distinct_modules_bytes,
    half_profile_bins,
    half_profile_bins_bytes,
    repeated_profile_p_values,
    repeated_profiles,
    require_half_profiles,
)
from tests.memory_helpers import held_within_charge, traced_reruns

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


def _module_correlations(profiles: np.ndarray, modules: np.ndarray) -> np.ndarray:
    """Correlate the averages of the modules' standardized profiles, two by two."""
    shapes = profiles - profiles.mean(1, keepdims=True)
    shapes /= profiles.std(1, keepdims=True)
    averages = [shapes[modules == module].mean(0) for module in np.unique(modules)]
    correlations = np.corrcoef(averages)
    return correlations[np.triu_indices(len(averages), 1)]


# Two half profiles


@pytest.mark.parametrize(("n_cells", "window"), [(400, 40), (401, 41), (100, 1000)])
def test_half_profiles_are_the_profiles_of_every_other_cell(n_cells, window):
    rng = np.random.default_rng(1)
    ordered = rng.permutation(n_cells)
    values = rng.gamma(2.0, size=(3, n_cells))

    bins = half_profile_bins(ordered, window, 20)

    for half in range(2):
        cells = ordered[half::2]
        # The aggregation's own profiles of the half, over half the window.
        expected, _ = aggregate_feature_profiles(
            values[:, cells].T,
            np.arange(len(cells)),
            np.arange(3),
            min_expression=0.0,
            window_size=min(round(window / 2), len(cells)),
            n_bins=20,
            smooth=True,
            z_scale=False,
        )
        for index in range(20):
            entries = slice(bins.starts[half, index], bins.starts[half, index + 1])
            assert set(bins.cells[entries]) <= set(cells)
            assert bins.weights[entries].sum() == pytest.approx(1.0)
            np.testing.assert_allclose(
                values[:, bins.cells[entries]] @ bins.weights[entries],
                expected[:, index],
            )


def test_unsmoothed_equal_bins_have_one_degree_of_freedom_less_than_bins():
    # Without smoothing, noise in equal bins is independent, and centering
    # takes one degree of freedom, as in any variance.
    bins = half_profile_bins(np.arange(400), 1, 20)

    assert bins.degrees_of_freedom == pytest.approx(19.0)


def test_smoothing_leaves_fewer_degrees_of_freedom_as_the_scatter_of_noise_shows():
    bins = half_profile_bins(np.arange(1000), 200, 50)
    noise = np.random.default_rng(2).normal(size=(4000, 1000))
    profiles = np.empty((2, 4000, 50))
    for half, index in np.ndindex(2, 50):
        entries = slice(bins.starts[half, index], bins.starts[half, index + 1])
        profiles[half, :, index] = noise[:, bins.cells[entries]] @ bins.weights[entries]
    variances = (profiles[0] - profiles[1]).var(axis=1)

    # A chi-squared variable with v degrees of freedom has a mean of v and a
    # variance of 2v, so twice the squared mean over the variance is v.
    observed = 2 * variances.mean() ** 2 / variances.var()

    assert bins.degrees_of_freedom < 15
    assert bins.degrees_of_freedom == pytest.approx(observed, rel=0.1)


@pytest.mark.parametrize("dispersion", [0.0, 1.0])
def test_p_values_of_features_without_a_profile_are_uniform(dispersion):
    rng = np.random.default_rng(3)
    # Counts from rare to abundant, with and without overdispersion.
    means = rng.lognormal(0.0, 1.5, size=(6000, 1))
    rates = means * np.ones((1, 600))
    if dispersion:
        rates = rates * rng.gamma(1 / dispersion, dispersion, size=rates.shape)
    values = rng.poisson(rates).astype(float)
    bins = half_profile_bins(np.arange(600), 60, 25)

    p_values = repeated_profile_p_values(values, bins)

    # Four standard errors of a share of 6,000 features.
    for level in (0.05, 0.01, 0.001):
        error = np.sqrt(level * (1 - level) / 6000)
        assert np.mean(p_values <= level) == pytest.approx(level, abs=4 * error)


def test_p_values_follow_the_f_distribution_of_the_two_variances():
    rng = np.random.default_rng(4)
    values = rng.normal(size=(5, 120))
    # Without smoothing, a bin of a half is the plain mean of its cells.
    bins = half_profile_bins(np.arange(120), 1, 10)
    first = values[:, 0::2].reshape(5, 10, 6).mean(2)
    second = values[:, 1::2].reshape(5, 10, 6).mean(2)
    ratios = (first + second).var(1) / (first - second).var(1)

    np.testing.assert_allclose(
        repeated_profile_p_values(values, bins), f_distribution.sf(ratios, 9, 9)
    )


def test_p_values_separate_profiles_from_noise_whatever_the_scale():
    rng = np.random.default_rng(5)
    time = np.linspace(0.0, 1.0, 800)
    flat = rng.poisson(3.0, size=(50, 800))
    peaked = rng.poisson(
        1.0 + 6.0 * np.exp(-0.5 * ((time - 0.4) / 0.1) ** 2), (50, 800)
    )
    values = np.vstack([flat, peaked]).astype(float)
    bins = half_profile_bins(np.arange(800), 80, 40)

    p_values = repeated_profile_p_values(values, bins)

    assert p_values[50:].max() < 1e-4 < p_values[:50].min()
    np.testing.assert_allclose(
        repeated_profile_p_values(values * 1e4 + 7.0, bins), p_values, rtol=1e-6
    )
    np.testing.assert_array_equal(
        repeated_profile_p_values(values, bins, nthreads=4), p_values
    )


def test_p_values_read_the_cells_in_their_given_order():
    rng = np.random.default_rng(6)
    ordered = rng.permutation(300)
    values = np.empty((1, 300))
    values[0, ordered] = np.linspace(0.0, 1.0, 300) + rng.normal(0, 0.1, 300)

    in_order = repeated_profile_p_values(values, half_profile_bins(ordered, 30, 15))
    as_stored = repeated_profile_p_values(
        values, half_profile_bins(np.arange(300), 30, 15)
    )

    assert in_order[0] < 1e-6 < as_stored[0]


def test_p_values_of_noiseless_features():
    # Neighbors hold equal values, so that the two halves agree exactly.
    rising = np.repeat(np.arange(50.0), 2)
    values = np.vstack([rising, np.full(100, 3.0)])
    bins = half_profile_bins(np.arange(100), 1, 10)

    np.testing.assert_array_equal(repeated_profile_p_values(values, bins), [0.0, 1.0])


def test_repeated_profiles_controls_the_false_discovery_rate():
    # Of four tests at 1%, the sorted p-values are held against 0.25%, 0.5%,
    # 0.75% and 1%. The largest that passes, 0.74%, takes the smaller ones with
    # it, 0.52% included, which its own threshold refuses.
    p_values = np.array([0.0074, np.nan, 0.002, 0.9, 0.0052])

    np.testing.assert_array_equal(
        repeated_profiles(p_values), [True, False, True, False, True]
    )
    assert not repeated_profiles(np.full(3, np.nan)).any()


def test_strong_features_are_kept_when_they_are_tested_alone():
    # A rule that estimates the noise from the other features keeps none here.
    rng = np.random.default_rng(7)
    time = np.linspace(0.0, 1.0, 600)
    values = rng.poisson(1 + 9 * time, size=(3, 600)).astype(float)
    bins = half_profile_bins(np.arange(600), 60, 30)

    assert repeated_profiles(repeated_profile_p_values(values, bins)).all()


@pytest.mark.parametrize(
    ("n_cells", "n_bins", "message"),
    [
        (100, 2, "at least 3 bins; chunk_size gives 2"),
        (99, 50, "at least 100 cells for 50 bins; pseudotime scored 99"),
    ],
)
def test_half_profiles_need_enough_cells_and_bins(n_cells, n_bins, message):
    with pytest.raises(ValueError, match=message):
        require_half_profiles(n_cells, n_bins)
    with pytest.raises(ValueError, match=message):
        half_profile_bins(np.arange(n_cells), 10, n_bins)


def test_half_profiles_take_the_fewest_cells_that_are_enough():
    require_half_profiles(100, 50)

    bins = half_profile_bins(np.arange(100), 1, 50)

    # Each bin of each half is one cell.
    np.testing.assert_array_equal(np.sort(bins.cells), np.arange(100))
    np.testing.assert_array_equal(bins.weights, np.ones(100))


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


def test_a_small_shape_is_a_module_of_its_own():
    profiles, truth = _planted_profiles(4, 250)
    kept = (truth != 2) | (np.cumsum(truth == 2) <= 12)

    modules = distinct_modules(profiles[kept], 0.85)

    assert _same_partition(modules, truth[kept])


def test_modules_ignore_scale_offset_and_thread_count():
    profiles = _gradual_profiles(700)
    rng = np.random.default_rng(8)
    moved = profiles * rng.lognormal(size=(700, 1)) + rng.normal(size=(700, 1))

    modules = distinct_modules(profiles, 0.85)

    np.testing.assert_array_equal(distinct_modules(profiles, 0.85, 4), modules)
    np.testing.assert_array_equal(distinct_modules(moved, 0.85), modules)


@pytest.mark.parametrize("n_features", [150, 900])
def test_no_two_modules_correlate_above_the_limit(n_features):
    # Peaks that move gradually leave no gaps, so only the limit decides.
    profiles = _gradual_profiles(n_features)
    counts = []
    for limit in (0.3, 0.6, 0.85, 0.95):
        modules = distinct_modules(profiles, limit)
        counts.append(modules.max())
        assert _module_correlations(profiles, modules).max() <= limit
        assert set(modules) == set(range(1, modules.max() + 1))

    assert counts == sorted(counts)
    assert counts[0] < counts[-1]


def test_modules_are_numbered_by_their_median_peak():
    profiles = _gradual_profiles(500)

    modules = distinct_modules(profiles, 0.85)

    peaks = profiles.argmax(1)
    medians = [np.median(peaks[modules == number]) for number in np.unique(modules)]
    assert medians == sorted(medians)


def test_modules_whose_peaks_tie_are_numbered_by_size():
    # Both shapes peak in bin 25, one on a rising and one on a falling slope.
    peak = 4.0 * (np.arange(_BINS) == 25)
    rng = np.random.default_rng(9)
    rising = np.tile(peak + 3 * _TIME, (20, 1))
    falling = np.tile(peak - 3 * _TIME, (30, 1))
    profiles = np.vstack([rising, falling]) + 0.01 * rng.normal(size=(50, _BINS))

    modules = distinct_modules(profiles, 0.85)

    np.testing.assert_array_equal(modules, np.repeat([2, 1], [20, 30]))


def test_modules_of_few_or_equal_features():
    rising, falling = _TIME, _TIME[::-1]

    np.testing.assert_array_equal(distinct_modules(rising[None], 0.85), [1])
    np.testing.assert_array_equal(
        distinct_modules(np.array([rising, falling]), 0.85), [2, 1]
    )
    np.testing.assert_array_equal(
        distinct_modules(np.tile(rising, (300, 1)), 0.85), np.ones(300)
    )
    # A feature without any change has no shape to standardize.
    flat = np.vstack([np.tile(rising, (5, 1)), np.ones((1, _BINS))])
    assert np.isfinite(distinct_modules(flat, 0.85)).all()


def test_an_added_module_starts_from_the_best_of_several_places():
    # Two modules of unrelated profiles, which settle differently from each place.
    profiles = np.random.default_rng(13).normal(size=(60, 8))
    profiles -= profiles.mean(1, keepdims=True)
    profiles /= profiles.std(1, keepdims=True)

    def settled_scatter(place: int) -> float:
        centers = np.stack([profiles.mean(0), profiles[place]])
        for _ in range(100):
            nearest = ((profiles[:, None] - centers) ** 2).sum(2).argmin(1)
            centers = np.stack([profiles[nearest == c].mean(0) for c in range(2)])
        return ((profiles[:, None] - centers) ** 2).sum(2).min(1).sum()

    gains = ((profiles - profiles.mean(0)) ** 2).sum(1)
    between = ((profiles[:, None] - profiles) ** 2).sum(2)
    places = np.argsort(-np.maximum(gains[:, None] - between, 0).sum(0), kind="stable")
    scatter = [settled_scatter(place) for place in places[:12]]

    _, grown = feature_modules._grow_modules(profiles, 0.85, 0)

    reached = ((profiles[:, None] - grown[1]) ** 2).sum(2).min(1).sum()
    assert reached == pytest.approx(min(scatter))
    # The place that lowers the scatter most before settling is not the best.
    assert min(scatter) < scatter[0] * (1 - 1e-6)


def test_modules_take_the_median_count_of_the_starts(monkeypatch):
    profiles, _ = _planted_profiles(6, 100)
    grow = feature_modules._grow_modules
    # The starts would stop at 2, 2, 2, 2, 4, 6, 6, 6 and 6 modules.
    counts = [6, 2, 6, 2, 4, 2, 6, 2, 6]

    def grow_to_count(shapes, limit, seed):
        return counts[seed], grow(shapes, limit, seed)[1]

    monkeypatch.setattr(feature_modules, "_grow_modules", grow_to_count)

    assert distinct_modules(profiles, 0.85).max() == 4


def test_modules_fall_back_to_fewer_when_settling_brings_averages_too_close(
    monkeypatch,
):
    profiles, truth = _planted_profiles(3, 100)
    grow = feature_modules._grow_modules

    def grow_one_too_many(shapes, limit, seed):
        count, grown = grow(shapes, limit, seed)
        # Eight starts did not even grow that far.
        return count + 1, grown if seed == 0 else grown[:count]

    monkeypatch.setattr(feature_modules, "_grow_modules", grow_one_too_many)

    # Four modules split one shape in two alike halves, so three remain.
    np.testing.assert_array_equal(distinct_modules(profiles, 0.85), truth + 1)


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


@_COMPILED
def test_agreement_ratios_compare_the_mean_and_the_difference_of_the_halves(compiled):
    # Two bins of two cells in each half; the halves of the last two rows agree.
    starts = np.array([[0, 2, 4], [4, 6, 8]])
    cells = np.arange(8)
    values = np.array(
        [
            [1.0, 3.0, 5.0, 7.0, 0.0, 2.0, 8.0, 8.0],
            [1.0, 1.0, 2.0, 2.0, 1.0, 1.0, 2.0, 2.0],
            [4.0, 4.0, 4.0, 4.0, 4.0, 4.0, 4.0, 4.0],
        ]
    )

    ratios = _kernel("_agreement_ratios", compiled)(
        values, starts, cells, np.full(8, 0.5)
    )

    # The halves are (2, 6) and (1, 8): their sums differ by 11 between the
    # bins and their differences by 3.
    np.testing.assert_allclose(ratios, [121 / 9, np.inf, 0.0])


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
    distances = np.empty(300)
    assign = _kernel("_assign_profiles", compiled)

    assert assign(profiles, centers, labels, distances) == 300
    np.testing.assert_array_equal(labels, squares.argmin(1))
    assert 1 in labels and 3 not in labels
    np.testing.assert_allclose(distances, squares.min(1))
    assert assign(profiles, centers, labels, distances) == 0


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
def test_added_centers_settle_on_the_groups_and_report_the_scatter(compiled):
    # Two pairs of groups, and one center between them.
    groups = np.array([[0.0, 0.0], [0.0, 2.0], [10.0, 0.0], [10.0, 2.0]])
    weights = np.array([1.0, 3.0, 1.0, 1.0])
    centers = np.array([[5.0, 1.0]])

    settled, scatter = _kernel("_settle_candidates", compiled)(
        groups, weights, centers, np.array([0, 3]), 20
    )

    pairs = [[0.0, 1.5], [10.0, 1.0]]
    for candidate in settled:
        np.testing.assert_allclose(candidate[np.argsort(candidate[:, 0])], pairs)
    # One group of weight 1 is 1.5 away and one of weight 3 is 0.5 away; the
    # other pair is 1 away on both sides.
    np.testing.assert_allclose(scatter, 1.5**2 + 3 * 0.5**2 + 2.0)
    # Too few steps leave the scatter of the last assignment.
    once = _kernel("_settle_groups", compiled)(
        groups, weights, np.array([[0.0, 0.0], [10.0, 0.0]]), 1
    )
    assert once == pytest.approx(3 * 4.0 + 4.0)
    centers = np.array([[0.0, 0.0], [10.0, 0.0]])
    settled_scatter = _kernel("_settle_groups", compiled)(groups, weights, centers, 20)
    assert settled_scatter == pytest.approx(5.0)
    np.testing.assert_allclose(centers, pairs)


@_COMPILED
def test_scatter_reductions_match_the_distances_to_the_centers(compiled):
    rng = np.random.default_rng(11)
    groups = rng.normal(size=(30, 6))
    weights = rng.uniform(1.0, 5.0, size=30)
    centers = rng.normal(size=(3, 6))
    nearest = ((groups[:, None] - centers) ** 2).sum(2).min(1)
    between = ((groups[:, None] - groups) ** 2).sum(2)
    expected = (weights * np.maximum(nearest - between, 0.0)).sum(1)

    np.testing.assert_allclose(
        _kernel("_scatter_reductions", compiled)(groups, weights, centers), expected
    )


@_COMPILED
def test_highest_correlation_is_that_of_the_two_most_alike_averages(compiled):
    highest = _kernel("_highest_correlation", compiled)
    averages = np.random.default_rng(12).normal(size=(6, 10)) + 5.0
    correlations = np.corrcoef(averages)

    assert highest(averages) == pytest.approx(correlations[np.triu_indices(6, 1)].max())
    assert highest(averages[:1]) == -1.0
    # An average that does not vary correlates with nothing.
    assert highest(np.vstack([averages[:1], np.ones((1, 10))])) == -1.0


# Memory


def _peak_bytes(call: Callable[[], Any]) -> int:
    """Return the most bytes that ``call`` holds at once beside what is held already."""

    def traced() -> int:
        before, _ = tracemalloc.get_traced_memory()
        call()
        return tracemalloc.get_traced_memory()[1] - before

    return traced_reruns(traced)[0]


def test_modules_hold_no_more_than_they_charge():
    profiles = _gradual_profiles(20_000)

    peak = _peak_bytes(lambda: distinct_modules(profiles, 0.85))

    assert held_within_charge(peak, distinct_modules_bytes(*profiles.shape))


@pytest.mark.parametrize("window", [1, 200, 40_000])
def test_half_profile_bins_hold_no_more_than_they_charge(window):
    ordered = np.arange(40_000)

    peak = _peak_bytes(lambda: half_profile_bins(ordered, window, 50))

    assert held_within_charge(peak, half_profile_bins_bytes(40_000, window, 50))
