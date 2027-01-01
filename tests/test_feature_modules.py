"""Tests of the feature modules whose number follows from the profiles."""

from typing import Any

import numpy as np
import pytest

from cytearc.clustering import profile_modules
from cytearc.trajectory import feature_modules
from cytearc.trajectory.feature_modules import (
    distinct_modules,
    distinct_modules_bytes,
)
from tests.memory_helpers import held_within_charge, traced_charge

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

    averages = profile_modules._add_module(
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
    monkeypatch.setattr(profile_modules, "_CANDIDATES", candidates)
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

    settled = profile_modules._add_module(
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

    groups, sizes = profile_modules._small_groups(profiles, rows, 0)

    assert len(groups) == len(sizes) <= 200
    assert sizes.sum() == 700
    np.testing.assert_allclose(sizes @ groups / 700, profiles.mean(0))
    # Another start draws other profiles, and few profiles stay as they are.
    other, _ = profile_modules._small_groups(profiles, rows, 1)
    assert not np.array_equal(other, groups)
    few, ones = profile_modules._small_groups(profiles[:200], rows[:200][::-1], 0)
    np.testing.assert_array_equal(few, profiles[:200][::-1])
    np.testing.assert_array_equal(ones, np.ones(200))


def test_modules_are_added_until_no_further_one_fits():
    profiles, truth = _planted_profiles(4, 30)
    shapes = _standardized(profiles)

    grown = profile_modules._grow_modules(shapes, np.ones(120), 0.85, 5.0)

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
        return profile_modules._settle_modules(shapes, grown, limit, least)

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

    best = profile_modules._most_agreeing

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
    small_groups = profile_modules._small_groups

    def drawn_groups(shapes, order, seed):
        seeds.append(seed)
        return small_groups(shapes, order, seed)

    def most_agreeing(groupings):
        compared.extend(groupings)
        return truth

    monkeypatch.setattr(profile_modules, "_small_groups", drawn_groups)
    monkeypatch.setattr(profile_modules, "_most_agreeing", most_agreeing)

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
    search = hasattr(profile_modules, name)
    kernel = getattr(profile_modules if search else feature_modules, name)
    return kernel if compiled else getattr(kernel, "py_func", kernel)


_COMPILED = pytest.mark.parametrize("compiled", [True, False], ids=["jit", "python"])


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


def test_modules_hold_no_more_than_they_charge():
    profiles = _gradual_profiles(8_000)

    peak = traced_charge(lambda _ledger: distinct_modules(profiles, 0.85)).held

    assert held_within_charge(peak, distinct_modules_bytes(*profiles.shape))
