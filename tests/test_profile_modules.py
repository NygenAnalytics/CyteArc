"""Tests of the search for modules of alike profiles, as other packages call it."""

import numpy as np
import pytest

from cytearc.clustering.profile_modules import find_modules, standardized_shapes


def _gradual_shapes(n_features: int) -> np.ndarray:
    """Return profiles that turn evenly from one shape to the next, without groups."""
    rng = np.random.default_rng(0)
    bins = np.linspace(0.0, 1.0, 40)
    centers = rng.uniform(0.0, 1.0, size=(n_features, 1))
    signal = np.exp(-0.5 * ((bins - centers) / 0.12) ** 2)
    return standardized_shapes(signal + 0.05 * rng.normal(size=signal.shape))


def test_modules_are_numbered_by_size():
    rng = np.random.default_rng(1)
    truth = rng.permutation(np.repeat([0, 1, 2], [30, 90, 60]))
    shapes = rng.normal(size=(3, 25))[truth] + 0.2 * rng.normal(size=(180, 25))

    modules = find_modules(standardized_shapes(shapes), 0.85)

    np.testing.assert_array_equal(modules, np.array([3, 1, 2])[truth])


@pytest.mark.parametrize("min_size", [5, 20, 60])
def test_modules_hold_the_least_number_of_profiles(min_size):
    shapes = _gradual_shapes(300)

    sizes = np.bincount(find_modules(shapes, 0.95, min_size=min_size))[1:]

    assert sizes.sum() == 300
    assert sizes.min() >= min_size
    # Modules are added as long as one fits, so fewer fit of a larger size.
    assert {5: 12, 20: 7, 60: 3}[min_size] <= len(sizes) <= 300 // min_size


@pytest.mark.parametrize("n_features", [150, 600])
def test_an_order_that_follows_the_features_gives_the_same_modules(n_features):
    shapes = _gradual_shapes(n_features)
    rows = np.random.default_rng(2).permutation(n_features)

    expected = find_modules(shapes, 0.85, order=np.arange(n_features))
    modules = find_modules(shapes[rows], 0.85, order=np.argsort(rows), nthreads=2)

    assert expected.max() > 2
    np.testing.assert_array_equal(modules, expected[rows])


def test_shapes_have_no_scale_or_offset():
    profiles = np.array([[1.0, 2.0, 3.0], [-10.0, 0.0, 10.0], [4.0, 4.0, 4.0]])

    shapes = standardized_shapes(profiles)

    step = np.sqrt(1.5)
    np.testing.assert_allclose(shapes, [[-step, 0, step], [-step, 0, step], [0, 0, 0]])
