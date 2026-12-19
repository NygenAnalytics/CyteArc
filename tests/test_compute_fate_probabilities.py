"""The fate probabilities that ``compute_fate_probabilities`` gives for arrays, without a store.

Expected values come by hand, or from ``_ends_of_walk``, which takes the cells
out of the walk one by one. It only adds, multiplies and divides numbers above
zero, so it is right to about 13 digits for a walk of any length, which no solver
of the walk's equations is.
"""

import gc
import inspect
import math
import re
import subprocess
import sys
import warnings
import weakref
from typing import Any

import numpy as np
import pandas as pd
import pytest
import zarr
from scipy.sparse import block_diag, csr_matrix

import cytearc.trajectory.fate as fate_module
from cytearc.datastore.namespaces import TrajectoryAccessor
from cytearc.trajectory import (
    SourceSinkLabelsError,
    compute_fate_probabilities,
    compute_pseudotime,
)
from tests.storage_helpers import by_cell_id
from tests.test_compute_pseudotime import (
    _FIVE,
    _LABELED,
    _REFUSED as _REFUSED_FOR_A_PSEUDOTIME,
    _in_two_parts,
    _path,
    _symmetric,
    warnings_logged as warnings_logged,
)
from tests.test_fate_mapping import _elongated_y_graph, _scored_y_store
from tests.thread_helpers import blas_threads, raised_threads

# float32 holds a probability to within half of this.
_ROUNDING = float(np.finfo(np.float32).eps)


def _walk(graph: csr_matrix, pseudotime: Any, beta: float = 10.0) -> np.ndarray:
    """Return the chance of each step of the walk that the docstring describes."""
    weights = graph.toarray().astype(float)
    np.fill_diagonal(weights, 0.0)
    scores = np.asarray(pseudotime, dtype=float)
    scaled = (scores - scores.min()) / np.ptp(scores)
    drop = np.maximum(scaled[:, np.newaxis] - scaled, 0.0)
    weights *= 2.0 / (1.0 + np.exp(beta * drop))
    return np.asarray(weights / weights.sum(axis=1, keepdims=True))


def _ends_of_walk(
    walk: np.ndarray, labels: Any, sinks: list[Any], cost: Any = 1.0
) -> tuple[np.ndarray, np.ndarray]:
    """Return each cell's chances to end at each sink, and its expected steps.

    A walk into a cell that is taken out goes on from there at once. What leaves
    the cell is summed over its links, not taken as one minus what stays. With a
    ``cost`` of a step from each cell, the walk's expected cost replaces its steps.
    """
    walk = walk.copy()
    chances = np.array([[label == sink for sink in sinks] for label in labels], float)
    inner = np.flatnonzero(chances.sum(axis=1) == 0.0)
    steps = np.zeros(len(walk))
    steps[inner] = np.broadcast_to(cost, len(walk))[inner]
    for place, cell in enumerate(inner):
        walk[cell, cell] = 0.0
        leaving = walk[cell].sum()
        walk[cell] /= leaving
        steps[cell] /= leaving
        rest = inner[place + 1 :]
        into = walk[rest, cell]
        walk[rest] += np.outer(into, walk[cell])
        steps[rest] += into * steps[cell]
        walk[rest, cell] = 0.0
    for cell in inner[::-1]:
        chances[cell] = walk[cell] @ chances
        steps[cell] += walk[cell] @ steps
    assert np.isfinite(steps).all(), "a cell reaches no sink"
    return chances, steps


def _exact(
    graph: csr_matrix,
    pseudotime: Any,
    labels: Any,
    sinks: list[Any],
    beta: float = 10.0,
) -> np.ndarray:
    return _ends_of_walk(_walk(graph, pseudotime, beta), labels, sinks)[0]


def _tissue(n_cells: int = 400) -> tuple[csr_matrix, np.ndarray, np.ndarray]:
    """Return a stem that splits into two branches, which end in sinks A and B."""
    graph, pseudotime, labels = _elongated_y_graph(n_cells)
    for branch, sink in (("a", "A"), ("b", "B")):
        cells = np.flatnonzero(np.isin(labels, [branch, sink]))
        labels[cells] = branch
        labels[cells[np.argsort(pseudotime[cells])[-5:]]] = sink
    return graph, pseudotime, labels


def _with_groups(
    link: float, *, later: bool, n_groups: int = 6, size: int = 25
) -> tuple[csr_matrix, np.ndarray, np.ndarray]:
    """Join groups of cells to the tissue, each by one link that weighs ``link``.

    Within a group, the weights are like the tissue's. Its cells have the
    pseudotime of the cell that the group is linked to, or a later one.
    """
    tissue, pseudotime, labels = _tissue()
    rng = np.random.default_rng(4)
    anchors = rng.choice(np.flatnonzero(~np.isin(labels, ["A", "B"])), n_groups)
    blocks, scores = [tissue], [pseudotime]
    for anchor in anchors:
        inside = np.triu(rng.uniform(0.2, 1.0, (size, size)), 1)
        inside[rng.random((size, size)) < 0.6] = 0.0
        inside[np.arange(size - 1), np.arange(1, size)] = 0.5
        blocks.append(csr_matrix(inside + inside.T))
        scores.append(np.full(size, pseudotime[anchor] + (0.3 if later else 0.0)))
    firsts = tissue.shape[0] + size * np.arange(n_groups)
    graph = block_diag(blocks, format="csr") + _symmetric(
        np.column_stack((anchors, firsts)),
        tissue.shape[0] + size * n_groups,
        np.full(n_groups, link),
    )
    return (
        csr_matrix(graph),
        np.concatenate(scores),
        np.append(labels, np.full(size * n_groups, "group")),
    )


def _with_duplicates(
    weight: float, n_duplicated: int = 60
) -> tuple[csr_matrix, np.ndarray, np.ndarray]:
    """Return the tissue with some of its cells twice, joined by ``weight``."""
    tissue, pseudotime, labels = _tissue()
    inner = np.flatnonzero(~np.isin(labels, ["A", "B"]))
    twice = np.random.default_rng(5).choice(inner, n_duplicated, replace=False)
    cells = np.append(np.arange(tissue.shape[0]), twice)
    pairs = np.column_stack((twice, tissue.shape[0] + np.arange(n_duplicated)))
    graph = tissue[cells][:, cells] + _symmetric(
        pairs, len(cells), np.full(n_duplicated, weight)
    )
    return csr_matrix(graph), pseudotime[cells], labels[cells]


@pytest.fixture(params=["eliminated", "in-levels"])
def each_way(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> str:
    """Solve walks of few cells by elimination, as they are, and piece by piece."""
    if request.param == "in-levels":
        monkeypatch.setattr(fate_module, "_MOST_ELIMINATED", 1)
    return str(request.param)


# Values derived by hand

# What a link keeps of its weight when the pseudotime drops along it by a
# quarter and by half of its range, at the default beta of 10.
_QUARTER = 2.0 / (1.0 + math.exp(2.5))
_HALF = 2.0 / (1.0 + math.exp(5.0))

_DERIVED: dict[str, tuple[csr_matrix, Any, str, float, Any]] = {
    # Without a bias, a walk on a path is the gambler's ruin.
    "even-path": (
        _path(range(5), 5),
        [0.0, 0.3, 0.1, 0.9, 1.0],
        "AxxxB",
        0.0,
        [[1.0, 0.0], [0.75, 0.25], [0.5, 0.5], [0.25, 0.75], [0.0, 1.0]],
    ),
    # Weights are conductances in series. The chance of B is the resistance
    # passed since A over all of it: 1, 1/2 and 1/4, which add up to 7/4.
    "weighted-path": (
        _path(range(4), 4, [1.0, 2.0, 4.0]),
        [0.0, 0.5, 0.5, 1.0],
        "AxxB",
        0.0,
        [[1.0, 0.0], [3 / 7, 4 / 7], [1 / 7, 6 / 7], [0.0, 1.0]],
    ),
    # Each step back is _QUARTER times as likely as one forward, the ruin of a
    # gambler with those odds.
    "biased-path": (
        _path(range(5), 5),
        [0.0, 0.25, 0.5, 0.75, 1.0],
        "AxxxB",
        10.0,
        [
            [(_QUARTER**i - _QUARTER**4) / (1 - _QUARTER**4) for i in range(5)],
            [(1 - _QUARTER**i) / (1 - _QUARTER**4) for i in range(5)],
        ],
    ),
    # One step decides: back to A with a weight of 2 _HALF, or on to B with 1.
    "one-step-between-sinks": (
        _path(range(3), 3, [2.0, 1.0]),
        [3.0, 4.0, 5.0],
        "AxB",
        10.0,
        [
            [1.0, 2 * _HALF / (2 * _HALF + 1), 0.0],
            [0.0, 1 / (2 * _HALF + 1), 1.0],
        ],
    ),
    # The first cell steps to the sinks by their weights, 1, 2 and 5. The last one
    # hangs on it alone, so it shares its chances.
    "three-sinks-by-weight": (
        _symmetric([[0, 1], [0, 2], [0, 3], [0, 4]], 5, [1.0, 2.0, 5.0, 7.0]),
        [0.0, 1.0, 1.0, 1.0, 0.0],
        "xABCx",
        10.0,
        [[1 / 8, 1, 0, 0, 1 / 8], [2 / 8, 0, 1, 0, 2 / 8], [5 / 8, 0, 0, 1, 5 / 8]],
    ),
    # A link between the cells of one sink and a cell's link to itself carry no
    # part of the walk.
    "links-that-do-not-count": (
        csr_matrix(_path(range(4), 4, [9.0, 1.0, 1.0]) + np.diag([4.0, 0.0, 3.0, 0.0])),
        [0.0, 0.5, 0.5, 1.0],
        "AAxB",
        0.0,
        [[1.0, 0.0], [1.0, 0.0], [0.5, 0.5], [0.0, 1.0]],
    ),
}


@pytest.mark.usefixtures("each_way")
@pytest.mark.parametrize("case", _DERIVED)
def test_the_chances_derived_by_hand(case):
    graph, pseudotime, text, beta, expected = _DERIVED[case]
    labels, sinks = list(text), sorted(set(text) - {"x"})
    expected = np.array(expected, dtype=float)
    if len(expected) != len(labels):
        expected = expected.T

    computed = compute_fate_probabilities(
        graph, pseudotime=pseudotime, sink_labels=labels, sinks=sinks, beta=beta
    )

    assert computed.dtype == np.float32 and computed.shape == expected.shape
    np.testing.assert_allclose(computed, expected, rtol=0.0, atol=1e-6)
    # The reference of the other tests gives them too.
    exact = _exact(graph, pseudotime, labels, sinks, beta)
    np.testing.assert_allclose(exact, expected, rtol=0.0, atol=1e-14)


@pytest.mark.usefixtures("each_way")
@pytest.mark.parametrize("link", [1.0, 0.1, 1e-2, 1e-4, 1e-8, 1e-12])
@pytest.mark.parametrize("later", [False, True], ids=["same-time", "later"])
def test_groups_that_hang_on_a_weak_link_are_right(link, later):
    graph, pseudotime, labels = _with_groups(link, later=later)
    expected = _exact(graph, pseudotime, labels, ["A", "B"])
    # The groups hang on both branches and on the stem.
    assert np.ptp(expected[labels == "group", 0]) > 0.9

    computed = compute_fate_probabilities(
        graph, pseudotime=pseudotime, sink_labels=labels, sinks=["A", "B"]
    )

    np.testing.assert_allclose(computed, expected, rtol=0.0, atol=1e-6 + _ROUNDING)


@pytest.mark.usefixtures("each_way")
@pytest.mark.parametrize("weight", [1.0, 1e4, 1e8, 1e12, 1e16])
def test_cells_that_a_heavy_link_pairs_are_right(weight):
    graph, pseudotime, labels = _with_duplicates(weight)
    expected = _exact(graph, pseudotime, labels, ["A", "B"])

    computed = compute_fate_probabilities(
        graph, pseudotime=pseudotime, sink_labels=labels, sinks=["A", "B"]
    )

    np.testing.assert_allclose(computed, expected, rtol=0.0, atol=1e-6 + _ROUNDING)


def _random_walk_problem(seed: int) -> tuple[csr_matrix, np.ndarray, np.ndarray, float]:
    """Return a connected graph of 30 to 80 cells with four sinks and any weights.

    The weights span up to 12 orders of magnitude, and some pseudotimes are tied.
    """
    rng = np.random.default_rng(seed)
    n_cells = int(rng.integers(30, 80))
    linked = np.triu(rng.random((n_cells, n_cells)) < rng.uniform(0.02, 0.2), 1)
    order = rng.permutation(n_cells)
    linked[np.minimum(order[:-1], order[1:]), np.maximum(order[:-1], order[1:])] = True
    edges = np.argwhere(linked)
    span = rng.choice([0.0, 3.0, 12.0])
    weights = 10.0 ** rng.uniform(-span / 2, span / 2, len(edges))
    pseudotime = rng.random(n_cells)
    if rng.random() < 0.3:
        pseudotime = np.round(pseudotime * 5)
    labels = np.full(n_cells, "x")
    labels[rng.choice(n_cells, 8, replace=False)] = list("ABCDABCD")
    beta = float(rng.choice([0.0, 2.0, 10.0]))
    return _symmetric(edges, n_cells, weights), pseudotime, labels, beta


@pytest.mark.parametrize("solver_tol", [0.3, 1e-2, 1e-4, 1e-6])
def test_no_probability_is_off_by_more_than_the_tolerance(each_way, solver_tol):
    worst = 0.0
    for seed in range(60):
        graph, pseudotime, labels, beta = _random_walk_problem(seed)
        computed = compute_fate_probabilities(
            graph,
            pseudotime=pseudotime,
            sink_labels=labels,
            sinks=list("ABCD"),
            beta=beta,
            solver_tol=solver_tol,
        )
        exact = _exact(graph, pseudotime, labels, list("ABCD"), beta)
        worst = max(worst, float(np.abs(computed - exact).max()))

    assert worst <= solver_tol + _ROUNDING
    # Solves in levels stop at the tolerance, and do not all end at the rounding.
    if each_way == "in-levels" and solver_tol > 1e-6:
        assert worst > 1e-3 * solver_tol


# Walks that stay in many groups of cells for long


def _thin_branches() -> tuple[csr_matrix, np.ndarray, np.ndarray]:
    """Return cells along thin branches, linked by the distance over one width.

    Cells in sparse stretches hang on the others by links many orders lighter.
    """
    rng = np.random.default_rng(5)
    n_cells = 1000
    branch, along = rng.integers(0, 4, n_cells), rng.random(n_cells)
    ways = rng.normal(size=(4, 3))
    ways /= np.linalg.norm(ways, axis=1, keepdims=True)
    cells = along[:, None] * ways[branch] + np.where(branch[:, None] > 0, ways[0], 0)
    cells += rng.normal(0.0, 0.02, cells.shape)
    apart = np.linalg.norm(cells[:, None] - cells, axis=2)
    tenth = np.sort(apart, axis=1)[:, [10]]
    weights = np.exp(-((apart / np.median(tenth)) ** 2) / (2 * 0.3**2))
    weights[(apart > tenth) & (apart > tenth.T)] = 0.0
    np.fill_diagonal(weights, 0.0)
    labels = np.where((branch > 0) & (along > 0.9), np.array(list("xABC"))[branch], "x")
    return csr_matrix(weights), along + (branch > 0), labels


def _with_small_parts() -> tuple[csr_matrix, np.ndarray, np.ndarray]:
    """Return the tissue beside 40 components of 12 cells with a sink cell each."""
    tissue, pseudotime, labels = _tissue(300)
    rng = np.random.default_rng(1)
    part, n_parts = np.ones((12, 12)) - np.eye(12), 40
    ends = np.full((n_parts, 12), "x", dtype=object)
    ends[:, 0] = rng.choice(["A", "B"], n_parts)
    return (
        block_diag([tissue, *[part] * n_parts], format="csr"),
        np.append(pseudotime, rng.uniform(0.2, 1.8, 12 * n_parts)),
        np.append(labels, ends),
    )


def _with_one_way_out() -> tuple[csr_matrix, np.ndarray, np.ndarray]:
    """Return 60 groups of 8 cells that leave over a cell beside the sinks alone.

    That cell hardly ever steps back to its group, whose link to it weighs 1e-6.
    """
    rng = np.random.default_rng(2)
    n_groups = 60
    firsts = 9 * np.arange(n_groups)
    inside = [(a, b) for a in range(8) for b in range(a)]
    edges = [firsts[:, None] + pair for pair in inside] + [firsts[:, None] + (0, 8)]
    edges += [np.column_stack((firsts[1:] + 3, firsts[:-1] + 5))]
    weights = [np.ones(n_groups * len(inside)), np.full(2 * n_groups - 1, 1e-6)]
    for side in (0, 2):
        sinks = 9 * n_groups + side + rng.integers(0, 2, n_groups)
        edges.append(np.column_stack((firsts + 8, sinks)))
        weights.append(rng.uniform(0.5, 1.5, n_groups))
    n_cells = 9 * n_groups + 4
    labels = np.append(np.full(9 * n_groups, "x"), list("AABB"))
    graph = _symmetric(np.concatenate(edges), n_cells, np.concatenate(weights))
    return graph, rng.random(n_cells), labels


def _rising_weights() -> tuple[csr_matrix, np.ndarray, np.ndarray]:
    """Return the tissue with weights that rise by a factor of 5 from cell to cell.

    They rise along the pseudotime and start again after eight cells, so that hardly
    any link is strong for both of its cells.
    """
    graph, pseudotime, labels = _tissue(700)
    factors = csr_matrix(np.diag(5.0 ** (np.argsort(np.argsort(pseudotime)) % 8)))
    scaled = factors @ graph @ factors
    return csr_matrix(scaled + scaled.T), pseudotime, labels


_LINGERING = {
    "thin-branches": _thin_branches,
    "more-pairs-than-single-cells": lambda: _with_duplicates(1e6, 380),
    "small-parts": _with_small_parts,
    "one-way-out": _with_one_way_out,
    "rising-weights": _rising_weights,
}


@pytest.mark.parametrize("case", _LINGERING)
def test_walks_that_linger_in_many_groups_are_solved_in_few_iterations(
    monkeypatch, case
):
    graph, pseudotime, labels = _LINGERING[case]()
    sinks = [sink for sink in "ABC" if sink in labels]
    monkeypatch.setattr(fate_module, "_MOST_ELIMINATED", 20)
    solves, levels = _Solves(monkeypatch), []
    start = fate_module._AbsorbedWalk.__init__

    def counted(walk: Any, *arguments: Any) -> None:
        levels.append(0)
        start(walk, *arguments)

    monkeypatch.setattr(fate_module._AbsorbedWalk, "__init__", counted)
    computed = _probabilities(graph, pseudotime, labels, sinks)

    assert len(levels) >= 3
    expected = _exact(graph, pseudotime, labels, sinks)
    np.testing.assert_allclose(computed, expected, rtol=0.0, atol=1e-6 + _ROUNDING)
    assert max(iterations for _, _, iterations in solves.seen) <= 60


# Relations between maps


def _probabilities(
    graph: csr_matrix, pseudotime: Any, labels: Any, sinks: Any = ("A", "B"), **settings
) -> np.ndarray:
    return compute_fate_probabilities(
        graph,
        pseudotime=pseudotime,
        sink_labels=labels,
        sinks=list(sinks),
        **settings,
    )


@pytest.mark.usefixtures("each_way")
@pytest.mark.parametrize("solver_tol", [1e-6, 0.5])
def test_the_probabilities_of_a_cell_are_shares_of_one(solver_tol):
    # What a solve leaves of 1 is slightly below 0 in about one of 20 problems.
    for seed in range(100):
        graph, pseudotime, labels, beta = _random_walk_problem(seed)

        computed = _probabilities(
            graph, pseudotime, labels, "ABCD", beta=beta, solver_tol=solver_tol
        )

        np.testing.assert_allclose(
            computed.sum(axis=1, dtype=float), 1.0, rtol=0.0, atol=2 * _ROUNDING
        )
        assert computed.min() >= 0.0 and computed.max() <= 1.0
        # A sink cell has reached its own sink.
        for place, sink in enumerate("ABCD"):
            np.testing.assert_array_equal(
                computed[labels == sink], np.eye(4)[[place] * 2]
            )


def test_reordered_sinks_reorder_the_columns():
    graph, pseudotime, labels, beta = _random_walk_problem(3)
    forward = _probabilities(graph, pseudotime, labels, "ABCD", beta=beta)

    # Each sink is also the last one once, which is not solved but left over.
    for order in ([1, 2, 3, 0], [2, 3, 0, 1], [3, 0, 1, 2], [3, 2, 1, 0]):
        computed = _probabilities(
            graph, pseudotime, labels, ["ABCD"[place] for place in order], beta=beta
        )
        np.testing.assert_allclose(
            computed, forward[:, order], rtol=0.0, atol=2e-6 + _ROUNDING
        )


def test_renumbered_cells_renumber_the_rows():
    graph, pseudotime, labels = _with_groups(1e-2, later=True)
    order = np.random.default_rng(1).permutation(graph.shape[0])

    renumbered = _probabilities(
        csr_matrix(graph[order][:, order]), pseudotime[order], labels[order]
    )

    np.testing.assert_allclose(
        renumbered,
        _probabilities(graph, pseudotime, labels)[order],
        rtol=0.0,
        atol=2e-6 + _ROUNDING,
    )


def test_the_order_of_the_cells_changes_no_bit_where_no_pseudotimes_tie():
    # The solver takes the cells by their pseudotime. At a loose tolerance, it stops
    # where another order would still show.
    graph, pseudotime, labels = _tissue()
    assert len(np.unique(pseudotime)) == len(pseudotime)
    order = np.random.default_rng(1).permutation(graph.shape[0])

    renumbered = _probabilities(
        csr_matrix(graph[order][:, order]),
        pseudotime[order],
        labels[order],
        solver_tol=0.1,
    )

    computed = _probabilities(graph, pseudotime, labels, solver_tol=0.1)
    np.testing.assert_array_equal(renumbered, computed[order])


def test_two_sinks_made_one_add_up_their_chances():
    graph, pseudotime, labels, beta = _random_walk_problem(7)
    apart = _probabilities(graph, pseudotime, labels, "ABCD", beta=beta)

    together = _probabilities(
        graph, pseudotime, np.where(labels == "C", "A", labels), "ABD", beta=beta
    )

    np.testing.assert_allclose(
        together,
        np.column_stack((apart[:, 0] + apart[:, 2], apart[:, 1], apart[:, 3])),
        rtol=0.0,
        atol=3e-6 + _ROUNDING,
    )


def test_without_a_bias_the_pseudotime_changes_nothing():
    graph, pseudotime, labels = _tissue()
    shuffled = np.random.default_rng(2).permutation(pseudotime)

    plain = _probabilities(graph, pseudotime, labels, beta=0.0)

    np.testing.assert_allclose(
        _probabilities(graph, shuffled, labels, beta=0.0),
        plain,
        rtol=0.0,
        atol=2e-6 + _ROUNDING,
    )
    # With a bias it does: the plain walk returns to the stem far more often.
    biased = _probabilities(graph, pseudotime, labels)
    assert np.abs(biased - plain).max() > 0.1
    assert np.abs(biased - _probabilities(graph, shuffled, labels)).max() > 0.1


@pytest.mark.parametrize(
    ("weight", "scale", "shift"),
    [(1e-200, 1.0, 0.0), (1e200, 1.0, 0.0), (1.0, 1e-9, 0.0), (1.0, 1e200, -3e199)],
)
def test_the_units_of_the_weights_and_of_the_pseudotime_change_nothing(
    weight, scale, shift
):
    graph, pseudotime, labels = _tissue()

    np.testing.assert_allclose(
        _probabilities(csr_matrix(graph * weight), pseudotime * scale + shift, labels),
        _probabilities(graph, pseudotime, labels),
        rtol=0.0,
        atol=1e-6,
    )


# Cells that the map leaves out


def test_cells_without_a_pseudotime_or_a_sink_to_reach_get_nan(warnings_logged):
    five = _path(range(5), 5)
    graph = block_diag([five, five, five, five, csr_matrix((1, 1))], format="csr")
    rising = np.linspace(0.0, 1.0, 5)
    missing = np.full(5, np.nan)
    pseudotime = np.concatenate((rising, missing, rising, rising[::-1], [0.5]))
    # The second part holds sinks but no pseudotime. The third and the last hold
    # no sink, and the fourth holds one of the two.
    labels = list("AxxxB") * 2 + list("xxxxx") + list("Bxxxx") + ["x"]

    computed = _probabilities(graph, pseudotime, labels)

    assert warnings_logged == [
        "Fate mapping covers 10 of 21 cells. The others get NaN: 5 without a "
        "pseudotime and 6 in graph components without a sink"
    ]
    covered = np.r_[0:5, 15:20]
    assert np.isnan(np.delete(computed, covered, axis=0)).all()
    np.testing.assert_array_equal(
        computed[:5], _probabilities(five, rising, list("AxxxB"))
    )
    np.testing.assert_array_equal(computed[15:20], [[0.0, 1.0]] * 5)


@pytest.mark.parametrize(
    ("pseudotime", "labels", "left_out"),
    [
        ([0, 1, 2, 3, 4, np.nan, np.nan], "AxxxBxx", "2 without a pseudotime"),
        ([0, 1, 2, 3, 4, 0, 4], "AxxxBxx", "2 in graph components without a sink"),
    ],
)
def test_a_warning_names_only_the_reason_that_applies(
    warnings_logged, pseudotime, labels, left_out
):
    graph = block_diag([_path(range(5), 5), _path(range(2), 2)], format="csr")

    _probabilities(graph, pseudotime, list(labels))

    assert warnings_logged == [
        f"Fate mapping covers 5 of 7 cells. The others get NaN: {left_out}"
    ]


def test_a_map_of_every_cell_warns_of_nothing(warnings_logged):
    _probabilities(*_tissue())

    assert warnings_logged == []


@pytest.mark.parametrize(
    "mark",
    [
        lambda values, missing: np.where(missing, np.inf, values),
        lambda values, missing: np.where(missing, -np.inf, values),
        lambda values, missing: np.ma.masked_array(values, mask=missing),
        lambda values, missing: pd.Series(values).mask(missing),
        lambda values, missing: np.where(missing, np.nan, values).astype(np.float32),
    ],
    ids=["inf", "-inf", "masked", "series", "float32"],
)
def test_a_cell_without_a_pseudotime_may_be_marked_in_any_way(mark):
    graph = block_diag([_FIVE, _FIVE], format="csr")
    values = np.r_[0:5, 0:5].astype(float)
    missing = np.arange(10) >= 5
    labels = list("AxxxB") * 2

    np.testing.assert_array_equal(
        _probabilities(graph, mark(values, missing), labels),
        _probabilities(graph, np.where(missing, np.nan, values), labels),
    )


def test_a_computed_pseudotime_directs_a_map_of_the_cells_that_it_scores():
    # Of the two parts, the pseudotime scores the larger one.
    tissue, _, labels = _tissue()
    graph = block_diag([tissue, _path(range(6), 6)], format="csr")
    labels = np.append(labels, list("Axxxxx"))
    start = np.where(np.isin(labels, ["A", "B"]), "end", "other")
    start[:20] = "start"
    pseudotime = compute_pseudotime(
        graph, source_sink=start, sources=["start"], sinks=["end"]
    )
    assert np.isnan(pseudotime[-6:]).all() and not np.isnan(pseudotime[:-6]).any()

    computed = _probabilities(graph, pseudotime, labels)

    assert np.isnan(computed[-6:]).all()
    np.testing.assert_allclose(
        computed[:-6],
        _exact(tissue, pseudotime[:-6], labels[:-6], ["A", "B"]),
        rtol=0.0,
        atol=1e-6 + _ROUNDING,
    )


def test_one_sink_takes_every_cell_of_its_components():
    graph = block_diag([_FIVE, _FIVE, _FIVE], format="csr")
    pseudotime = np.r_[0:5, 0:5, np.full(5, np.nan)]

    computed = _probabilities(graph, pseudotime, list("xxxxA" + "Axxxx" + "A" * 5), "A")

    np.testing.assert_array_equal(computed, [[1.0]] * 10 + [[np.nan]] * 5)


def test_a_map_of_sink_cells_alone_needs_no_walk():
    computed = _probabilities(_FIVE, range(5), list("ABBAB"), ["B", "A"])

    np.testing.assert_array_equal(computed[:, 0], [0.0, 1.0, 1.0, 0.0, 1.0])
    np.testing.assert_array_equal(computed[:, 1], [1.0, 0.0, 0.0, 1.0, 0.0])


# The map that a store saves


@pytest.mark.parametrize("beta", [10.0, 2.5])
def test_a_stored_map_is_the_map_of_its_arrays(beta):
    scored = _scored_y_store(include_disconnected_cells=True)
    trajectory = scored.store.trajectory
    stored = trajectory.load_fate(
        trajectory.fate(scored.pseudotime, scored.labels, sinks=["B", "A"], beta=beta)
    )
    graph = scored.store.graph.load(scored.graph, symmetric=True, upper_only=False)
    pseudotime = trajectory.load_pseudotime(scored.pseudotime).values

    computed = _probabilities(
        graph, pseudotime, scored.label_values, ["B", "A"], beta=beta
    )

    assert np.isnan(computed[5:]).all() and 0.0 < computed[0, 0] < 1.0
    np.testing.assert_array_equal(stored.values, computed)


def test_a_stored_map_of_a_score_is_the_map_of_its_arrays():
    # The score covers both graph components, and each holds a sink.
    scored = _scored_y_store(include_disconnected_cells=True)
    trajectory = scored.store.trajectory
    score = np.array([0.2, 0.9, 0.4, 0.1, 0.7, 0.0, 1.0])
    stored = trajectory.load_fate(
        trajectory.fate(
            sink_labels=scored.labels,
            graph=scored.graph,
            direction=by_cell_id(scored.store.cells, score),
            sinks=["A", "other", "B"],
        )
    )
    graph = scored.store.graph.load(scored.graph, symmetric=True, upper_only=False)

    computed = _probabilities(graph, score, scored.label_values, ["A", "other", "B"])

    assert 0.0 < computed[0, 0] < 1.0
    np.testing.assert_array_equal(stored.values, computed)


def test_the_settings_are_those_of_the_stored_map():
    stored = inspect.signature(TrajectoryAccessor.fate).parameters
    computed = inspect.signature(compute_fate_probabilities).parameters

    shared = ["beta", "solver_tol", "max_iterations"]
    assert [name for name in computed if name in stored] == (
        ["graph", "pseudotime", "sink_labels", "sinks", *shared]
    )
    for name in shared:
        assert computed[name].default == stored[name].default


# Graphs and labels as callers may hold them


def test_the_callers_arrays_are_only_read():
    tissue, pseudotime, labels = _tissue()
    graph = _in_two_parts(tissue.astype(np.float32).astype(np.float64))
    arrays = [graph.data, graph.indices, graph.indptr, pseudotime, labels]
    before = [array.copy() for array in arrays]

    computed = _probabilities(graph, pseudotime, labels)

    for held, array in zip((graph.data, graph.indices, graph.indptr), arrays):
        assert held is array
    for array, value in zip(arrays, before):
        np.testing.assert_array_equal(array, value)
    # Each weight is stored as two parts, which add up.
    np.testing.assert_allclose(
        computed,
        _probabilities(tissue.astype(np.float32), pseudotime, labels),
        rtol=0.0,
        atol=1e-6,
    )


def test_a_stored_zero_is_no_link(warnings_logged):
    # A stored zero joins cells 4 and 5, so cells 5 to 8 reach no sink.
    joined = _path(range(9), 9, [1.0] * 4 + [5.0] + [1.0] * 3)
    joined.data[joined.data == 5.0] = 0.0

    computed = _probabilities(joined, range(9), list("AxxxBxxxx"))

    assert np.isnan(computed[5:]).all() and len(warnings_logged) == 1
    np.testing.assert_allclose(
        computed[:5], _probabilities(_FIVE, range(5), list("AxxxB")), atol=1e-7
    )


@pytest.mark.parametrize("dtype", [bool, np.uint8, np.int64, np.float32, np.longdouble])
def test_a_graph_may_hold_any_real_type(dtype):
    np.testing.assert_array_equal(
        _probabilities(_FIVE.astype(dtype), range(5), list("AxxxB")),
        _probabilities(_FIVE, range(5), list("AxxxB")),
    )


@pytest.mark.parametrize(("dtype", "weight"), [(bool, 1), (np.uint8, 200)])
def test_entries_of_a_link_add_up_beyond_what_their_type_holds(dtype, weight):
    # The second link of the path has two entries each way, which weigh twice as much.
    columns = [1, 0, 2, 2, 1, 1, 3, 2, 4, 3]
    weights = np.full(len(columns), weight, dtype=dtype)
    graph = csr_matrix((weights, columns, [0, 1, 4, 7, 9, 10]), shape=(5, 5))

    computed = _probabilities(graph, range(5), list("AxxxB"))

    summed = _path(range(5), 5, [1.0, 2.0, 1.0, 1.0])
    np.testing.assert_array_equal(
        computed, _probabilities(summed, range(5), list("AxxxB"))
    )


@pytest.mark.parametrize(
    "holds",
    [pd.Categorical, pd.Index, zarr.array, lambda labels: labels.tolist()],
    ids=["categorical", "index", "zarr", "list"],
)
@pytest.mark.parametrize("sinks", [[True, 3], [3, 1]], ids=["bool", "int"])
def test_labels_match_as_those_of_a_pseudotime_do(holds, sinks):
    # compute_pseudotime takes the same labels in the same containers.
    labels = np.array([1, 2, 2, 0, 0, 2, 0, 3])
    path = _path(range(8), 8)

    computed = _probabilities(path, range(8), holds(labels), sinks)

    place = [sinks.index(1), sinks.index(3)]
    expected = _exact(path, range(8), labels, [1, 3])
    np.testing.assert_allclose(computed[:, place], expected, rtol=0.0, atol=1e-6)


def test_the_masked_cells_of_a_label_array_are_unlabeled():
    labels = np.array([1, 1, 2, 2, 1, 2, 3, 3])
    path = _path(range(8), 8)

    computed = _probabilities(
        path, range(8), np.ma.masked_array(labels, np.arange(8) == 4), [1, 3]
    )

    unlabeled = [1, 1, 2, 2, None, 2, 3, 3]
    np.testing.assert_array_equal(
        computed, _probabilities(path, range(8), unlabeled, [1, 3])
    )
    assert 0.0 < computed[4, 0] < 1.0


# Inputs that cannot be mapped

_MAPPED: dict[str, Any] = {
    "pseudotime": range(5),
    "sink_labels": list("axxxb"),
    "sinks": ["a", "b"],
}

# The checks of a caller's graph are those of compute_pseudotime.
_REFUSED: dict[str, tuple[Any, dict[str, Any], type[Exception], str]] = {
    case: (graph, _MAPPED, error, message)
    for case, (graph, given, error, message) in _REFUSED_FOR_A_PSEUDOTIME.items()
    if given is _LABELED
} | {
    "no-cells": (
        csr_matrix((0, 0)),
        {**_MAPPED, "pseudotime": [], "sink_labels": []},
        ValueError,
        "^graph holds no cells$",
    ),
    # The pseudotime.
    "pseudotime-for-some-cells-of-a-component": (
        block_diag([_FIVE, _path(range(3), 3)], format="csr"),
        {
            **_MAPPED,
            "pseudotime": [0, np.nan, 2, np.nan, 4, 0, 1, 2],
            "sink_labels": list("axxxbxxx"),
        },
        ValueError,
        "^pseudotime holds no finite value for 2 of the 5 cells of graph components "
        "whose other cells have one. Select only the cells that have one, or give "
        "every cell of these components a finite value$",
    ),
    "pseudotime-of-no-cell": (
        _FIVE,
        {**_MAPPED, "pseudotime": [np.nan] * 5},
        ValueError,
        "^pseudotime holds no finite value$",
    ),
    "pseudotime-of-one-value": (
        _FIVE,
        {**_MAPPED, "pseudotime": [0.3] * 5},
        ValueError,
        "^pseudotime must hold at least two distinct values in the graph components "
        "that hold a sink",
    ),
    "too-few-pseudotimes": (
        _FIVE,
        {**_MAPPED, "pseudotime": range(4)},
        ValueError,
        r"^pseudotime must hold one value for each of the graph's 5 cells, but its "
        r"shape is \(4,\)$",
    ),
    "pseudotime-of-text": (
        _FIVE,
        {**_MAPPED, "pseudotime": list("01234")},
        TypeError,
        "^pseudotime must hold real numbers",
    ),
    # The sinks.
    "too-few-labels": (
        _FIVE,
        {**_MAPPED, "sink_labels": list("axxb")},
        ValueError,
        r"^sink_labels must hold one label for each of the graph's 5 cells, but its "
        r"shape is \(4,\)$",
    ),
    "labels-that-print-alike": (
        _FIVE,
        {**_MAPPED, "sink_labels": [1, "1", "x", "x", "b"], "sinks": [1, "b"]},
        ValueError,
        "^sink_labels holds values that",
    ),
    "sink-of-no-cell": (
        _FIVE,
        {**_MAPPED, "sinks": ["z", "a", "y"]},
        SourceSinkLabelsError,
        r"^Sink labels were not found in the selected cells: \['z', 'y'\]$",
    ),
    "sink-of-no-cell-with-a-pseudotime": (
        block_diag([_FIVE, _path(range(2), 2)], format="csr"),
        {
            "pseudotime": [0, 1, 2, 3, 4, np.nan, np.nan],
            "sink_labels": list("axxxbcc"),
            "sinks": ["a", "c"],
        },
        SourceSinkLabelsError,
        r"^Sink labels were not found in the cells with a pseudotime: \['c'\]\. The "
        "graph's connected components have sizes 5, 2$",
    ),
    "sinks-as-text": (
        _FIVE,
        {**_MAPPED, "sinks": "ab"},
        TypeError,
        "^sinks must be a list$",
    ),
    "sinks-in-a-tuple": (
        _FIVE,
        {**_MAPPED, "sinks": ("a", "b")},
        TypeError,
        "^sinks must be a list$",
    ),
    "no-sinks": (_FIVE, {**_MAPPED, "sinks": []}, ValueError, "at least one label"),
    "a-sink-twice": (
        _FIVE,
        {**_MAPPED, "sinks": ["a", "b", "a"]},
        ValueError,
        "^sinks must not contain duplicate labels",
    ),
    "sinks-that-are-no-labels": (
        _FIVE,
        {**_MAPPED, "sinks": [["a", "b"]]},
        TypeError,
        "^sinks must contain scalar labels",
    ),
    # Settings.
    "bias-as-text": (_FIVE, {**_MAPPED, "beta": "10"}, TypeError, "^beta must be"),
    "bias-toward-earlier-cells": (
        _FIVE,
        {**_MAPPED, "beta": -1.0},
        ValueError,
        "^beta must be",
    ),
    "bias-that-is-not-finite": (
        _FIVE,
        {**_MAPPED, "beta": np.nan},
        ValueError,
        "^beta must be",
    ),
    "tolerance-of-zero": (
        _FIVE,
        {**_MAPPED, "solver_tol": 0.0},
        ValueError,
        "^solver_tol must be",
    ),
    "tolerance-of-one": (
        _FIVE,
        {**_MAPPED, "solver_tol": 1.0},
        ValueError,
        "^solver_tol must be",
    ),
    "no-iterations": (
        _FIVE,
        {**_MAPPED, "max_iterations": 0},
        ValueError,
        "^max_iterations must be",
    ),
    "iterations-as-a-flag": (
        _FIVE,
        {**_MAPPED, "max_iterations": True},
        TypeError,
        "^max_iterations must be",
    ),
}


@pytest.mark.parametrize("case", _REFUSED)
def test_an_input_that_cannot_be_mapped_is_refused_by_name(case):
    graph, arguments, error, message = _REFUSED[case]

    with pytest.raises(error, match=message) as raised:
        compute_fate_probabilities(graph, **arguments)
    assert type(raised.value) is error


def test_missing_sinks_are_held_by_the_error():
    with pytest.raises(SourceSinkLabelsError) as raised:
        _probabilities(_FIVE, range(5), list("AxxxB"), ["Z", "A", "Y"])

    error = raised.value
    assert (error.missing_sources, error.missing_sinks) == ((), ("Z", "Y"))
    assert (error.missing_from, error.component_sizes) == ("labels", None)


# Solves that cannot be confirmed


def _refusal(*arguments: Any, **settings: Any) -> str:
    with pytest.raises(RuntimeError) as raised:
        _probabilities(*arguments, **settings)
    assert type(raised.value) is RuntimeError
    return str(raised.value)


def test_a_walk_too_long_to_follow_is_refused_with_what_to_change():
    # The pseudotime rises to the middle of the path from both sinks, and a walk
    # climbs back out of there about once in 1e27 steps.
    path = _path(range(41), 41)
    pseudotime = 1.0 - np.abs(np.linspace(-1.0, 1.0, 41))
    labels = ["A"] + ["x"] * 39 + ["B"]

    refusal = _refusal(path, pseudotime, labels, beta=80.0)

    pattern = (
        r"Fate mapping cannot confirm its probabilities to solver_tol=1e-06: those of "
        r"sink 'A' can still be off by (\S+) after (\d+) iterations\. From some cells, "
        r"the walk takes about (\S+) steps to a sink\. A strong bias against earlier "
        r"cells \(beta=80\) makes a walk long, and so do links far weaker than the "
        r"others where they alone join parts of the graph\. To confirm them, lower "
        r"beta, leave out such links or raise solver_tol"
    )
    found = re.fullmatch(pattern, refusal)
    assert found is not None, refusal
    bound, iterations, steps = map(float, found.groups())
    assert 1e-6 < bound <= 1.0
    exact_steps = _ends_of_walk(_walk(path, pseudotime, 80.0), labels, ["A", "B"])[1]
    assert exact_steps.max() / 2 < steps < 4 * exact_steps.max()
    # It gives up long before the 1,000 iterations that it may take.
    assert iterations < 400
    # Of a walk of 1e77 steps, two floats cannot even tell the number, which no
    # tolerance of the probabilities changes.
    refusal = _refusal(path, pseudotime, labels, beta=200.0)
    assert "the expected number of steps of the walk was not solved after" in refusal
    assert refusal.endswith("To confirm them, lower beta or leave out such links")
    # What it names helps.
    computed = _probabilities(path, pseudotime, labels, beta=40.0)
    np.testing.assert_allclose(
        computed,
        _exact(path, pseudotime, labels, ["A", "B"], 40.0),
        rtol=0.0,
        atol=1e-6 + _ROUNDING,
    )


def test_groups_that_hang_on_far_too_weak_a_link_are_refused():
    graph, pseudotime, labels = _with_groups(1e-40, later=False)

    assert "leave out such links" in _refusal(graph, pseudotime, labels)
    # Without those links, the groups are components that reach no sink.
    graph.data[graph.data < 1e-39] = 0.0
    computed = _probabilities(graph, pseudotime, labels)
    np.testing.assert_array_equal(np.isnan(computed[:, 0]), labels == "group")


def test_a_refusal_comes_without_warnings_of_numpy():
    # A walk between the two middle cells takes 1e200 steps, whose squares overflow in
    # the norms of GMRES.
    path = _path(range(4), 4, [1e-200, 1.0, 1e-200])

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert "cannot confirm" in _refusal(path, range(4), list("AxxB"), beta=0.0)


@pytest.mark.parametrize("max_iterations", [1, 7, 23])
def test_a_solve_takes_no_more_than_its_iterations(monkeypatch, max_iterations):
    gmres, taken = fate_module.gmres, []

    def watched(*arguments: Any, callback: Any, **settings: Any) -> Any:
        taken.append(0)

        def counted(residual: float) -> None:
            taken[-1] += 1
            callback(residual)

        return gmres(*arguments, callback=counted, **settings)

    monkeypatch.setattr(fate_module, "gmres", watched)
    refusal = _refusal(
        *_with_groups(1e-8, later=True),
        solver_tol=1e-10,
        max_iterations=max_iterations,
    )

    # One iteration does not solve the steps of the walk. Seven do, in one restart of
    # GMRES, and then neither 7 nor 23 solve the chances of A.
    last = taken if max_iterations == 1 else taken[1:]
    assert sum(last) == max_iterations and len(last) == math.ceil(max_iterations / 20)
    assert ("those of sink 'A'" in refusal) == (max_iterations > 1)
    assert f"after {max_iterations} iterations" in refusal
    assert "To confirm them, raise max_iterations, lower beta" in refusal


class _Solves:
    """Record each solve of a walk: what it returned, and the limit that it had."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.seen: list[tuple[np.ndarray, float, int]] = []
        solve = fate_module._AbsorbedWalk.solve

        def recorded(*arguments: Any) -> tuple[np.ndarray, float, int]:
            values, excess, iterations = solve(*arguments)
            self.seen.append((values.copy(), excess, iterations))
            return values, excess, iterations

        monkeypatch.setattr(fate_module._AbsorbedWalk, "solve", recorded)


@pytest.mark.parametrize("seed", range(8))
def test_the_bound_holds_for_a_solve_that_is_cut_short(monkeypatch, seed):
    # The steps are solved in full, and then the chances of A for 1 to 25
    # iterations. Their bound is the excess over the limit times the tolerance.
    monkeypatch.setattr(fate_module, "_MOST_ELIMINATED", 1)
    graph, pseudotime, labels, beta = _random_walk_problem(seed)
    labels = np.where(labels == "C", "A", np.where(labels == "D", "B", labels))
    # The solver takes the cells by their pseudotime, so its values are in that order.
    order = np.argsort(pseudotime, kind="stable")
    graph, pseudotime = csr_matrix(graph[order][:, order]), pseudotime[order]
    labels = labels[order]
    chances, steps = _ends_of_walk(_walk(graph, pseudotime, beta), labels, ["A", "B"])
    solves = _Solves(monkeypatch)
    solve = fate_module._AbsorbedWalk.solve
    allowed = [0]

    def cut_short(walk: Any, values: Any, above: float, limit: Any, most: int) -> Any:
        return solve(walk, values, above, limit, most if above else allowed[0])

    monkeypatch.setattr(fate_module._AbsorbedWalk, "solve", cut_short)
    errors, bounds = [], []
    for allowed[0] in range(1, 26):
        solves.seen.clear()
        try:
            _probabilities(graph, pseudotime, labels, beta=beta, solver_tol=1e-9)
        except RuntimeError:
            pass
        (counted, _, _), (values, excess, _) = solves.seen
        errors.append(np.abs(values - chances[:, 0]).max())
        bounds.append(excess * 1e-9)

    # Twice the counted steps are no fewer than the walk takes, nor three times them.
    inner = steps > 0
    assert (2.0 * counted[inner] >= steps[inner] * (1 - 1e-9)).all()
    assert (2.0 * counted[inner] <= 3.0 * steps[inner] * (1 + 1e-9)).all()
    assert (np.array(errors) <= np.array(bounds) + 1e-12).all()
    # The errors are there to be bounded, and the bound follows them down.
    assert max(errors) > 1e-4 and min(bounds) < 1e-8 < max(bounds)


@pytest.mark.parametrize(
    ("change", "right"),
    [
        (lambda correction: 0.2 * correction, "steps and sink"),
        (lambda correction: 1.7 * correction, "steps and sink"),
        # A hundredth of a step is well within the limit of the steps.
        (lambda correction: correction + 0.01, "steps"),
        (lambda correction: 0.05 * correction, ""),
        (lambda correction: 0.0 * correction, ""),
        (lambda correction: -correction, ""),
        (lambda correction: 3.0 * correction, ""),
        (lambda correction: np.nan * correction, ""),
        (lambda correction: np.inf * np.ones_like(correction), ""),
    ],
    ids=["short", "long", "off", "tiny", "none", "back", "far", "nan", "inf"],
)
@pytest.mark.parametrize("solve", ["steps", "sink"])
def test_what_gmres_gets_wrong_is_solved_again_or_refused(
    monkeypatch, change, right, solve
):
    graph, pseudotime, labels = _tissue()
    gmres, started = fate_module.gmres, []

    def wrong(
        operator: Any, residual: np.ndarray, **settings: Any
    ) -> tuple[np.ndarray, int]:
        correction, info = gmres(operator, residual, **settings)
        # The equations of the steps are off by 1 at first, and those of a sink have
        # the smaller limits.
        started.append(settings["atol"])
        if (settings["atol"] == started[0]) == (solve == "steps"):
            correction = change(correction)
        return correction, info

    monkeypatch.setattr(fate_module, "gmres", wrong)
    with np.errstate(all="ignore"):
        if solve not in right:
            assert "cannot confirm" in _refusal(graph, pseudotime, labels)
            return
        computed = _probabilities(graph, pseudotime, labels)
    np.testing.assert_allclose(
        computed,
        _exact(graph, pseudotime, labels, ["A", "B"]),
        rtol=0.0,
        atol=1e-6 + _ROUNDING,
    )


@pytest.mark.parametrize("solve", ["steps", "sink"])
def test_a_gmres_that_returns_without_an_iteration_does_not_loop(monkeypatch, solve):
    # GMRES does so for a residual below 1e-162, whose square is 0 in float64.
    gmres, idle = fate_module.gmres, []

    def returned(operator: Any, residual: np.ndarray, **settings: Any) -> Any:
        # The limit of the steps is 1/2.
        if (settings["atol"] == 0.5) == (solve == "steps"):
            idle.append(residual)
            assert len(idle) < 20
            return np.zeros_like(residual), 0
        return gmres(operator, residual, **settings)

    monkeypatch.setattr(fate_module, "gmres", returned)

    assert "after 0 iterations" in _refusal(*_tissue())
    assert len(idle) > 1


@pytest.mark.parametrize("cells", [[2], [1, 2, 3]], ids=str)
@pytest.mark.parametrize("far", [[1e17, 1e35, -1e35], [1e40, 1e60, -1e60]], ids=str)
def test_corrections_that_go_far_too_far_are_taken_back(monkeypatch, far, cells):
    # The second and third corrections cancel, and leave the first one behind in
    # what the sums rounded away.
    gmres, calls = fate_module.gmres, []

    def scripted(operator: Any, residual: np.ndarray, **settings: Any) -> Any:
        calls.append(residual)
        if 2 <= len(calls) < 5:
            correction = np.zeros_like(residual)
            correction[cells] = far[len(calls) - 2]
            return correction, 0
        return gmres(operator, residual, **settings)

    monkeypatch.setattr(fate_module, "gmres", scripted)
    computed = _probabilities(_FIVE, range(5), list("AxxxB"))

    assert len(calls) > 5
    np.testing.assert_allclose(
        computed,
        _exact(_FIVE, range(5), list("AxxxB"), ["A", "B"]),
        rtol=0.0,
        atol=1e-6 + _ROUNDING,
    )


def test_the_worst_solutions_that_pass_are_within_the_tolerance(monkeypatch):
    # Two sinks hang on the first cell of a path, and the third is its last cell. The
    # strong bias sends each walk straight there, where the steps fall by one at a
    # time and errors add up the most.
    n_cells, solver_tol = 43, 1e-3
    graph = _symmetric(
        [[0, 2], [1, 2], *([cell, cell + 1] for cell in range(2, 42))], n_cells
    )
    pseudotime = np.append([0.0, 0.0], np.arange(1.0, 42.0))
    labels = ["A", "B"] + ["x"] * 40 + ["C"]
    walk = _walk(graph, pseudotime, beta=700.0)
    exact, steps = _ends_of_walk(walk, labels, list("ABC"))
    assert steps[2] == pytest.approx(40.0)
    solved = []

    def worst(_walk: Any, values: Any, above: float, limit: Any, _most: int) -> Any:
        # Each equation is off by its limit, all to the same side.
        if above == 1.0:
            return _ends_of_walk(walk, labels, list("ABC"), 1.0 - limit)[1], 1.0, 1
        solved.append(_ends_of_walk(walk, labels, list("ABC"), limit)[1])
        return exact[:, len(solved) - 1] + solved[-1], 1.0, 1

    monkeypatch.setattr(fate_module._AbsorbedWalk, "solve", worst)
    computed = _probabilities(
        graph, pseudotime, labels, "ABC", beta=700.0, solver_tol=solver_tol
    )

    # The last sink takes the errors of both others, nine tenths of the tolerance.
    off = np.abs(computed - exact).max(axis=0)
    assert len(solved) == 2
    np.testing.assert_allclose(off[:2], off[2] / 2, rtol=1e-3)
    assert 0.85 * solver_tol < off[2] <= solver_tol


def test_a_looser_tolerance_takes_fewer_iterations(monkeypatch):
    solves = _Solves(monkeypatch)
    taken = []
    for solver_tol in (1e-1, 1e-4, 1e-8):
        solves.seen.clear()
        _probabilities(*_with_groups(1.0, later=False), solver_tol=solver_tol)
        taken.append(solves.seen[1][2])

    assert taken[0] < taken[1] < taken[2]


# Memory


@pytest.mark.parametrize(
    "settings", [{}, {"max_iterations": 1}], ids=["result", "error"]
)
def test_a_call_frees_its_walk_without_the_cyclic_collector(monkeypatch, settings):
    # A walk holds several arrays as large as the graph. In a reference cycle, they
    # would stay until Python's cyclic collector happens to run.
    walks, start = [], fate_module._AbsorbedWalk.__init__

    def watched(walk: Any, *arguments: Any) -> None:
        start(walk, *arguments)
        walks.append(weakref.ref(walk))

    monkeypatch.setattr(fate_module._AbsorbedWalk, "__init__", watched)
    cells, refused = _with_groups(1.0, later=False), False
    gc.disable()
    try:
        try:
            _probabilities(*cells, **settings)
        except RuntimeError:
            refused = True
        alive = [walk() is not None for walk in walks]
    finally:
        gc.enable()

    assert refused == bool(settings)
    # The walk of the cells and the one between its pieces.
    assert alive == [False, False]


# BLAS threads


def test_a_solve_runs_on_one_blas_thread_whatever_its_caller_has_set(monkeypatch):
    gmres, during = fate_module.gmres, []

    def watched(*arguments: Any, **settings: Any) -> Any:
        during.append(blas_threads())
        return gmres(*arguments, **settings)

    monkeypatch.setattr(fate_module, "gmres", watched)
    cells = _with_groups(1.0, later=False)
    with raised_threads(blas=3):
        _probabilities(*cells)
        after_a_result = blas_threads()
        _refusal(*cells, max_iterations=1)
        after_an_error = blas_threads()

    assert len(during) >= 3 and all(threads == {1} for threads in during)
    assert after_a_result == after_an_error == {3}


def test_the_map_is_the_same_whatever_number_of_threads_the_caller_has():
    # OpenBLAS spreads products of more than 10,000 values over its threads, and
    # each number of threads rounds their sums differently.
    cells = _elongated_y_graph(12_000)
    maps = []
    for threads in (1, 2, 3):
        with raised_threads(blas=threads):
            maps.append(_probabilities(*cells))

    np.testing.assert_array_equal(maps[1], maps[0])
    np.testing.assert_array_equal(maps[2], maps[0])


# Importing


def test_computing_a_fate_map_loads_no_storage_package():
    code = """
import sys

import numpy as np
from scipy.sparse import csr_matrix

STORAGE = {"zarr", "numcodecs", "fsspec", "obstore", "huggingface_hub"}


def loaded():
    return sorted(STORAGE & {name.split(".")[0] for name in sys.modules})


from cytearc.trajectory import compute_fate_probabilities

print("import", loaded())
path = csr_matrix(np.diag(np.ones(4), 1) + np.diag(np.ones(4), -1))
compute_fate_probabilities(
    path, pseudotime=range(5), sink_labels=list("AxxxB"), sinks=["A", "B"]
)
print("call", loaded())
import cytearc.trajectory.artifacts

print("artifacts", loaded())
"""
    result = subprocess.run(
        [sys.executable, "-c", code], check=True, capture_output=True, text=True
    )

    lines = [line for line in result.stdout.splitlines() if re.search(r"\[.*\]$", line)]
    assert lines[:2] == ["import []", "call []"]
    # The stored trajectories do load Zarr, so the check sees a package that loads.
    assert lines[2].startswith("artifacts [") and "'zarr'" in lines[2]
