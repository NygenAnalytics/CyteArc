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
    ProfileWeights,
    changing_profile_p_values,
    changing_profiles,
    distinct_modules,
    distinct_modules_bytes,
    profile_weights,
    profile_weights_bytes,
    require_profile_bins,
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


def _counts(
    rng: np.random.Generator, totals: np.ndarray, n_features: int = 6000
) -> np.ndarray:
    """Return overdispersed counts of a constant rate over each cell's total, and its share of it."""
    means = rng.lognormal(0.0, 1.5, size=(n_features, 1))
    rates = means * totals * rng.gamma(2.0, 0.5, size=(n_features, len(totals)))
    return rng.poisson(rates) / totals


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


def test_p_values_of_noise_are_uniform_whatever_the_distribution():
    rng = np.random.default_rng(3)
    weights = profile_weights(np.arange(600), 60, 25)

    for values in (rng.normal(size=(6000, 600)), _counts(rng, np.ones(600))):
        p_values = changing_profile_p_values(values, weights)

        # Four standard errors of a share of 6,000 features. Counts in few
        # cells leave the test on the safe side.
        for level in (0.05, 0.01, 0.001):
            error = np.sqrt(level * (1 - level) / 6000)
            assert np.mean(p_values <= level) <= level + 4 * error
        assert np.mean(p_values <= 0.05) > 0.03


def test_noise_that_changes_along_pseudotime_is_no_pattern():
    # The first fifth of the cells hold a fifth of the counts of the others,
    # which spreads their shares more, around the same mean.
    rng = np.random.default_rng(4)
    totals = np.where(np.arange(1000) < 200, 0.2, 1.0)
    weights = profile_weights(np.arange(1000), 100, 50)
    values = _counts(rng, totals)

    p_values = changing_profile_p_values(values, weights)

    for level in (0.05, 0.01, 0.001):
        error = np.sqrt(level * (1 - level) / 6000)
        assert np.mean(p_values <= level) <= level + 4 * error
    assert not changing_profiles(p_values).any()
    # Degrees of freedom shared by all features would call this noise a
    # pattern: the noisy fifth holds most of the scatter in a few bins.
    matrix = _bins_by_cells(weights)
    even = np.linalg.eigvalsh(_centered(matrix @ matrix.T))
    shared = even.sum() ** 2 / np.square(even).sum()
    scatters = feature_modules._profile_scatters(values, *_kernel_arguments(weights))
    seen = scatters[:, 1] > 0
    ratios = scatters[seen, 0] / scatters[seen, 1]
    assert np.mean(chi2.sf(ratios * shared, shared) <= 0.01) > 0.02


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
    p_values = changing_profile_p_values(values, weights)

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

    p_values = changing_profile_p_values(values, weights)

    assert p_values[50:].max() < 1e-12 < p_values[:50].min()
    np.testing.assert_allclose(
        changing_profile_p_values(values * 1e4 + 7.0, weights), p_values, rtol=1e-6
    )
    np.testing.assert_array_equal(
        changing_profile_p_values(values, weights, nthreads=4), p_values
    )


def test_p_values_read_the_cells_in_their_given_order():
    rng = np.random.default_rng(7)
    ordered = rng.permutation(300)
    values = np.empty((1, 300))
    values[0, ordered] = np.linspace(0.0, 1.0, 300) + rng.normal(0, 0.1, 300)

    in_order = changing_profile_p_values(values, profile_weights(ordered, 30, 15))
    as_stored = changing_profile_p_values(
        values, profile_weights(np.arange(300), 30, 15)
    )

    assert in_order[0] < 1e-12 < as_stored[0]


def test_p_values_of_features_without_noise():
    # Only a step between two equal runs, and one value everywhere, 0.1, whose
    # weighted sums round differently from bin to bin.
    values = np.vstack([np.repeat([0.0, 1.0], 500), np.full(1000, 0.1)])
    weights = profile_weights(np.arange(1000), 100, 10)

    p_values = changing_profile_p_values(values, weights)

    # The one difference between neighbors leaves two degrees of freedom.
    assert p_values[0] < 1e-4
    assert p_values[1] == 1.0


def test_changing_profiles_controls_the_false_discovery_rate():
    # Of four tests at 1%, the sorted p-values are held against 0.25%, 0.5%,
    # 0.75% and 1%. The largest that passes, 0.74%, takes the smaller ones with
    # it, 0.52% included, which its own threshold refuses.
    p_values = np.array([0.0074, np.nan, 0.002, 0.9, 0.0052])

    np.testing.assert_array_equal(
        changing_profiles(p_values), [True, False, True, False, True]
    )
    assert not changing_profiles(np.full(3, np.nan)).any()


def test_strong_features_are_kept_when_they_are_tested_alone():
    # A rule that estimates the noise from the other features keeps none here.
    rng = np.random.default_rng(8)
    time = np.linspace(0.0, 1.0, 600)
    values = rng.poisson(1 + 9 * time, size=(3, 600)).astype(float)
    weights = profile_weights(np.arange(600), 60, 30)

    assert changing_profiles(changing_profile_p_values(values, weights)).all()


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

    averages = feature_modules._add_module(
        profiles, np.ones(60), profiles.mean(0, keepdims=True)
    )

    reached = ((profiles[:, None] - averages) ** 2).sum(2).min(1).sum()
    assert reached == pytest.approx(min(scatter))
    # The place that lowers the scatter most before settling is not the best.
    assert min(scatter) < scatter[0] * (1 - 1e-6)


def test_small_groups_average_every_profile_once():
    profiles = _gradual_profiles(700)

    groups, sizes = feature_modules._small_groups(profiles, 0)

    assert len(groups) == len(sizes) <= 200
    assert sizes.sum() == 700
    np.testing.assert_allclose(sizes @ groups / 700, profiles.mean(0))
    # Another start draws other profiles, and few profiles stay as they are.
    assert not np.array_equal(feature_modules._small_groups(profiles, 1)[0], groups)
    few, ones = feature_modules._small_groups(profiles[:200], 0)
    np.testing.assert_array_equal(few, profiles[:200])
    np.testing.assert_array_equal(ones, np.ones(200))


def test_the_mean_over_the_starts_decides_the_number_of_modules(monkeypatch):
    # Three groups for each start. The third correlates with the first by 0.95,
    # 0.9 or 0.6, by 0.817 on average, while the median is 0.9.
    rng = np.random.default_rng(14)
    basis = np.linalg.qr(np.column_stack([np.ones(10), rng.normal(size=(10, 3))]))[0]
    first, second, third = basis[:, 1:].T

    def small_groups(profiles, seed):
        alike = [0.95, 0.9, 0.6][seed]
        mixed = alike * first + np.sqrt(1 - alike**2) * third
        return np.stack([first, second, mixed]), np.ones(3)

    monkeypatch.setattr(feature_modules, "_small_groups", small_groups)

    for limit, count in ((0.82, 3), (0.81, 2)):
        grown = feature_modules._grow_modules(basis.T, limit, 3)
        assert [len(averages) for averages in grown] == [count] * 3


def test_averages_that_settle_too_close_become_one():
    profiles, truth = _planted_profiles(4, 100)
    # The first shape is rare, so it is lost when its average is dropped.
    kept = (truth != 0) | (np.cumsum(truth == 0) <= 10)
    profiles, truth = profiles[kept], truth[kept]
    profiles -= profiles.mean(1, keepdims=True)
    profiles /= profiles.std(1, keepdims=True)
    centers = np.stack([profiles[truth == shape].mean(0) for shape in range(4)])
    # The last shape has three averages.
    split = np.vstack([centers, profiles[truth == 3][:2]])

    _, apart, _ = feature_modules._settle_modules(profiles, split, 1.0, 50)
    labels, averages, scatter = feature_modules._settle_modules(
        profiles, split, 0.85, 50
    )

    assert (len(apart), len(averages)) == (6, 4)
    assert _same_partition(labels, truth)
    assert scatter == pytest.approx(((profiles - centers[truth]) ** 2).sum())
    # An average that no profile joins is no module.
    unused = np.vstack([centers, -centers[:1]])
    _, averages, _ = feature_modules._settle_modules(profiles, unused, 1.0, 50)
    np.testing.assert_allclose(averages, centers)
    # Averages that are all alike leave one module.
    alike = profiles[truth == 3]
    labels, averages, _ = feature_modules._settle_modules(alike, alike[:4], 0.85, 50)
    assert len(averages) == len(np.unique(labels)) == 1


def test_the_start_with_the_most_modules_and_then_the_least_scatter_is_settled(
    monkeypatch,
):
    profiles, truth = _planted_profiles(3, 100)
    # The number of modules and the scatter of each start after a few steps.
    trials = [(2, 1.0), (3, 9.0), (3, 5.0), (2, 0.5)] + [(3, 6.0)] * 11
    settle = feature_modules._settle_modules
    settled = []

    def settle_modules(shapes, averages, limit, steps):
        if len(settled) == len(trials):
            settled.append((averages[0, 0], steps))
            return settle(shapes, shapes[[0, 100, 200]], limit, steps)
        count, scatter = trials[len(settled)]
        settled.append((None, steps))
        return truth, np.full((count, _BINS), float(len(settled))), scatter

    monkeypatch.setattr(feature_modules, "_settle_modules", settle_modules)

    np.testing.assert_array_equal(distinct_modules(profiles, 0.85), truth + 1)
    # The third start goes on, for more steps than the 15 were compared after.
    start, steps = settled.pop()
    assert start == 3.0
    assert len(settled) == 15
    assert steps > settled[0][1]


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
    return (
        weights.cells,
        weights.first_cells,
        weights.starts,
        weights.weights,
        weights.pair_shares,
        weights.width,
    )


@_COMPILED
@pytest.mark.parametrize(
    ("n_cells", "window", "n_bins"),
    [(60, 1, 10), (101, 20, 7), (120, 50, 40), (90, 90, 12), (3, 1, 3)],
)
def test_the_scatter_and_its_expectation_match_the_covariance_written_out(
    compiled, n_cells, window, n_bins
):
    rng = np.random.default_rng(9)
    values = rng.gamma(1.0, size=(2, n_cells))
    ordered = rng.permutation(n_cells)
    weights = profile_weights(ordered, window, n_bins)
    matrix = _bins_by_cells(weights)

    def covariance(halves: np.ndarray) -> np.ndarray:
        """The covariance of centered bins whose cells differ by these squares from the next."""
        inner = (halves[1:] + halves[:-1]) / 2
        return _centered((matrix * np.r_[halves[0], inner, halves[-1]]) @ matrix.T)

    scatters = _kernel("_profile_scatters", compiled)(
        values, *_kernel_arguments(weights)
    )

    for row, found in zip(values, scatters, strict=True):
        profile = matrix @ row[ordered]
        halves = np.diff(row[ordered]) ** 2 / 2
        noise = covariance(halves)
        pairs = [np.trace(covariance(pair)) for pair in np.diag(halves)]
        np.testing.assert_allclose(
            found,
            [
                np.square(profile - profile.mean()).sum(),
                np.trace(noise),
                np.trace(noise @ noise),
                np.trace(noise @ noise @ noise),
                np.square(pairs).sum(),
            ],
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
        weights = profile_weights(ordered, window, 50)
        changing_profile_p_values(values, weights, nthreads)

    peak = _peak_bytes(test_profiles)

    assert held_within_charge(peak, profile_weights_bytes(40_000, window, 50, nthreads))
