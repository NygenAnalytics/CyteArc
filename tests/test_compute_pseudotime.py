"""The pseudotime that ``compute_pseudotime`` gives for arrays, without a store.

Expected values come from scarf 0.32.5's saved scores, from dense
decompositions by NumPy, or by hand. The potential ``V`` of a connected graph
with weights ``W`` and degrees ``d`` solves ``V_i - sum_j W_ij V_j / d_i = R_i``,
once the source-sink vector ``R`` has lost its component along ``d``. That
fixes ``V`` up to a constant, which scaling to between 0 and 1 removes.
"""

import inspect
import re
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from scipy.sparse import block_diag, coo_matrix, csr_array, csr_matrix

from cytearc.datastore.namespaces import TrajectoryAccessor
from cytearc.metadata.artifacts import artifact_values
from cytearc.storage.artifacts import artifact_group
from cytearc.trajectory import (
    PseudotimeConvergenceError,
    SourceSinkLabelsError,
    compute_pseudotime,
)
from cytearc.trajectory.errors import describe_component_sizes
from cytearc.utils import logger
from cytearc.utils.arrays import sorted_places
from tests import test_trajectory_cells as branching
from tests.storage_helpers import by_cell_id
from tests.test_trajectory_record_paths import _trajectory_store, _y_graph

_DATA = Path(__file__).parent / "data" / "pseudotime"
_METHODS = ("untruncated", "truncated")


def _symmetric(edges: Any, n_cells: int, weights: Any = None) -> csr_matrix:
    """Return the graph of edges that are each listed once."""
    rows, columns = np.asarray(edges).T
    values = np.ones(len(rows)) if weights is None else np.asarray(weights, float)
    directed = coo_matrix((values, (rows, columns)), shape=(n_cells, n_cells))
    return csr_matrix(directed + directed.T)


def _path(cells: Any, n_cells: int, weights: Any = None) -> csr_matrix:
    """Return the graph that joins each of ``cells`` to the next one."""
    return _symmetric(list(zip(cells[:-1], cells[1:])), n_cells, weights)


@pytest.fixture
def warnings_logged() -> Iterator[list[str]]:
    """The warnings that CyteArc logs during a test."""
    messages: list[str] = []
    sink = logger.add(
        lambda message: messages.append(message.record["message"]), level="WARNING"
    )
    yield messages
    logger.remove(sink)


@pytest.fixture(scope="module")
def scarf_cells() -> pd.DataFrame:
    return pd.read_csv(_DATA / "scarf_0_32_5_cells.csv")


@pytest.fixture(scope="module")
def scarf_graph(scarf_cells) -> csr_matrix:
    """A connected graph of 60 cells whose weights and degrees all differ."""
    edges = pd.read_csv(_DATA / "scarf_0_32_5_edges.csv")
    return _symmetric(
        edges[["cell", "neighbor"]].to_numpy(), len(scarf_cells), edges["weight"]
    )


# Reference values


def test_the_truncated_method_gives_the_scores_that_scarf_saved(
    scarf_graph, scarf_cells
):
    # scarf computes its pseudotimes with compute_pseudotime, and its own test lets
    # them differ from these by little more than 1e-9.
    subset = scarf_cells["subset_vector"].notna().to_numpy()
    assert subset.sum() == 40
    computed = {
        "pseudotime_of_vector": compute_pseudotime(
            scarf_graph, method="truncated", ss_vec=scarf_cells["vector"]
        ),
        "pseudotime_of_stage": compute_pseudotime(
            scarf_graph,
            method="truncated",
            source_sink=scarf_cells["stage"],
            sources=["early"],
            sinks=["late"],
        ),
        "pseudotime_of_subset": compute_pseudotime(
            scarf_graph[subset][:, subset],
            method="truncated",
            n_singular_vals=10,
            random_seed=7,
            ss_vec=scarf_cells["subset_vector"][subset],
        ),
    }
    for name, values in computed.items():
        np.testing.assert_allclose(
            values, scarf_cells[name].dropna(), rtol=0.0, atol=1e-9, err_msg=name
        )


def _dense_potential(graph: csr_matrix, vector: Any, n_modes: int) -> np.ndarray:
    """Apply the pseudoinverse of ``I - D^-1 W`` over its smallest singular modes.

    ``n_modes`` counts the null mode, which the pseudoinverse leaves out, so
    the number of cells keeps every other mode.
    """
    weights = graph.toarray()
    laplacian = np.eye(len(weights)) - weights / weights.sum(axis=1, keepdims=True)
    left, singular, right = np.linalg.svd(laplacian)
    assert singular[-1] < 1e-12 < singular[-2]
    kept = slice(len(weights) - n_modes, len(weights) - 1)
    return right[kept].T @ ((left[:, kept].T @ np.asarray(vector)) / singular[kept])


@pytest.mark.parametrize("n_singular_vals", [2, 12, 59, None])
def test_the_potential_is_the_dense_pseudoinverse_over_its_modes(
    scarf_graph, scarf_cells, n_singular_vals
):
    # The untruncated method is the truncated one's limit, with every mode kept.
    method = "untruncated" if n_singular_vals is None else "truncated"

    potential = compute_pseudotime(
        scarf_graph,
        method=method,
        n_singular_vals=n_singular_vals,
        ss_vec=scarf_cells["vector"],
        min_max_norm_ptime=False,
    )

    expected = _dense_potential(
        scarf_graph, scarf_cells["vector"], n_singular_vals or scarf_graph.shape[0]
    )
    np.testing.assert_allclose(
        potential, expected, rtol=0.0, atol=1e-10 * np.abs(expected).max()
    )


@pytest.mark.parametrize(
    ("weights", "arguments", "expected"),
    [
        # Each inner cell of a path lies at the weighted mean of its neighbors,
        # so steps are inverse to weights: 1, 1/2, 1 of a total of 5/2.
        pytest.param(
            [1.0, 2.0, 1.0],
            {"ss_vec": [-1.0, 0.0, 0.0, 1.0]},
            [0.0, 0.4, 0.6, 1.0],
            id="weighted-path",
        ),
        pytest.param(
            [1.0, 1.0, 1.0, 1.0],
            {"source_sink": list("axxxb"), "sources": ["a"], "sinks": ["b"]},
            [0.0, 0.25, 0.5, 0.75, 1.0],
            id="labels",
        ),
        # The sink balances as R = [1, -1/3, -1/3, -1/3]. With d = [1, 2, 2, 1],
        # R + d / 15 is orthogonal to d, and the equation gives the steps
        # 16/15, 2/3 and 4/15, which add up to 2.
        pytest.param(
            [1.0, 1.0, 1.0],
            {"source_sink": list("bxxx"), "sinks": ["b"]},
            [1.0, 7 / 15, 2 / 15, 0.0],
            id="only-sinks",
        ),
        pytest.param(
            [1.0, 1.0, 1.0],
            {"source_sink": list("axxx"), "sources": ["a"]},
            [0.0, 8 / 15, 13 / 15, 1.0],
            id="only-sources",
        ),
        # R = [-1, -1, 1, 1] is orthogonal to d, and the equation gives the steps
        # 1, 3 and 1.
        pytest.param(
            [1.0, 1.0, 1.0],
            {"source_sink": list("aabb"), "sources": ["a"], "sinks": ["b"]},
            [0.0, 0.2, 0.8, 1.0],
            id="every-cell-labeled",
        ),
    ],
)
def test_pseudotimes_of_a_path_derived_by_hand(weights, arguments, expected):
    n_cells = len(weights) + 1
    graph = _path(range(n_cells), n_cells, weights)

    np.testing.assert_allclose(
        compute_pseudotime(graph, **arguments), expected, rtol=0.0, atol=1e-12
    )


@pytest.mark.parametrize(
    ("n_singular_vals", "expected"),
    [
        (3, [0, 0, 1, 1]),
        (4, [0, 0, 1, 1]),
        (11, [0, 0, 0.2, 0.4, 0.6, 0.8, 1, 1, 0.8, 0.6, 0.4, 0.2]),
        (30, [0, 0, 0.2, 0.4, 0.6, 0.8, 1, 1, 0.8, 0.6, 0.4, 0.2]),
    ],
)
def test_a_small_component_keeps_every_mode_but_the_largest(
    n_singular_vals, expected, warnings_logged
):
    # Around a ring, pseudotime rises in equal steps from two neighboring sources
    # to the two sinks across. The largest mode of a ring changes sign from cell
    # to cell, so the neighbors cancel along it, and any other mode left out
    # would show.
    n_cells = len(expected)
    ring = _symmetric([(i, (i + 1) % n_cells) for i in range(n_cells)], n_cells)
    vector = np.zeros(n_cells)
    vector[:2] = -1.0
    vector[n_cells // 2 : n_cells // 2 + 2] = 1.0

    computed = compute_pseudotime(
        ring, method="truncated", n_singular_vals=n_singular_vals, ss_vec=vector
    )

    np.testing.assert_allclose(computed, expected, rtol=0.0, atol=1e-9)
    assert warnings_logged == (
        []
        if n_singular_vals < n_cells
        else [
            f"Reducing n_singular_vals from {n_singular_vals} to {n_cells - 1}, because "
            f"it must be smaller than the number of scored cells ({n_cells})"
        ]
    )


@pytest.mark.parametrize("scale", [0.01, 1e6])
def test_a_vector_may_miss_zero_by_rounding(scale):
    # The sum of a balanced vector of many cells rounds, and scarf accepts sums up
    # to 1e-10 times the values' total size, or 1e-10 for a smaller total.
    limit = 1e-10 * max(1.0, 2.0 * scale)
    vector = np.array([-scale, 0.0, 0.0, 0.0, scale])

    vector[2] = 0.9 * limit
    accepted = compute_pseudotime(_path(range(5), 5), ss_vec=vector)
    np.testing.assert_allclose(accepted, [0, 0.25, 0.5, 0.75, 1], atol=1e-7)

    vector[2] = -1.1 * limit
    with pytest.raises(ValueError, match="The values in ss_vec must sum to zero"):
        compute_pseudotime(_path(range(5), 5), ss_vec=vector)


# The store's pseudotime


def test_the_arguments_are_those_of_the_stored_pseudotime():
    stored = inspect.signature(TrajectoryAccessor.pseudotime).parameters
    of_arrays = inspect.signature(compute_pseudotime).parameters

    of_stores = {"self", "cells", "invalidate_cache"}
    assert list(of_arrays) == [name for name in stored if name not in of_stores]
    for name, parameter in of_arrays.items():
        assert parameter.default == stored[name].default, name


def test_a_stored_pseudotime_is_the_pseudotime_of_its_arrays(
    datastore, connectivity_graph, leiden_clustering, pseudotime_scoring
):
    labels = artifact_values(artifact_group(datastore.zw, leiden_clustering), "values")

    computed = compute_pseudotime(
        datastore.graph.load(connectivity_graph, symmetric=True),
        source_sink=labels,
        sources=[1],
        sinks=[2],
    )

    stored = datastore.trajectory.load_pseudotime(pseudotime_scoring)
    np.testing.assert_array_equal(computed, stored.values)


@pytest.mark.parametrize(
    "options",
    [
        {},
        {"method": "truncated"},
        {"method": "truncated", "n_singular_vals": 9, "random_seed": 3},
        {"min_max_norm_ptime": False},
        {"component_policy": "sources"},
        {"solver_tol": 1e-4, "max_iterations": 400},
    ],
    ids=["defaults", "truncated", "modes", "raw", "sources", "bounds"],
)
# The graph holds a branching trajectory and a ring apart from it, the part is
# the trajectory's connected cells, and the split falls into several components.
@pytest.mark.parametrize("cells", ["graph", "part", "split"])
@pytest.mark.parametrize("given", ["labels", "vector"])
def test_a_stored_pseudotime_of_some_cells_is_the_pseudotime_of_their_arrays(
    cells, given, options
):
    trajectory = branching._store()
    store = trajectory.store
    rows = trajectory.rows(cells)
    labels = trajectory.labels[rows]
    if given == "labels":
        # Cluster a1 is in the component that every policy scores.
        arrays = {"source_sink": labels, "sources": ["a1"]}
        stored = {
            "source_sink": trajectory.label_artifact("graph"),
            "sources": ["a1"],
        }
    else:
        vector = np.zeros(len(rows))
        first, *_, last = np.flatnonzero(labels == "a1")
        vector[[first, last]] = [-2.0, 2.0]
        arrays = {"ss_vec": vector}
        # The store finds each cell's value by its ID, in whatever order.
        keyed = by_cell_id(store.cells, vector, rows=rows)
        stored = {"ss_vec": keyed.sample(frac=1.0, random_state=0)}

    ref = store.trajectory.pseudotime(
        trajectory.graph,
        cells=None if cells == "graph" else trajectory.selections[cells],
        **stored,
        **options,
    )

    places = sorted_places(rows, trajectory.graph_rows)
    graph = store.graph.load(trajectory.graph, symmetric=True)[places][:, places]
    computed = compute_pseudotime(graph, **arrays, **options)
    result = store.trajectory.load_pseudotime(ref)
    np.testing.assert_array_equal(computed, result.values)
    np.testing.assert_array_equal(~np.isnan(computed), result.valid)
    assert np.isnan(computed).any() == (cells != "part")


@pytest.mark.parametrize("method", _METHODS)
def test_the_store_scores_and_loads_a_vector_that_its_component_unbalances(
    method, warnings_logged
):
    trajectory = branching._store()
    store = trajectory.store
    labels = trajectory.labels[trajectory.graph_rows]
    # Sinks on the ring, apart from the trajectory, balance the rest of its sources.
    vector = np.select(
        [labels == "t1", labels == "a2", labels == "ring"], [-4, 3, 2.25]
    )
    assert vector.sum() == 0.0 and vector[labels != "ring"].sum() == -18.0

    ref = store.trajectory.pseudotime(
        trajectory.graph,
        ss_vec=by_cell_id(store.cells, vector, rows=trajectory.graph_rows),
        method=method,
    )
    stored, by_store = store.trajectory.load_pseudotime(ref), list(warnings_logged)
    warnings_logged.clear()
    computed = compute_pseudotime(
        store.graph.load(trajectory.graph, symmetric=True), method=method, ss_vec=vector
    )

    np.testing.assert_array_equal(stored.values, computed)
    assert np.isnan(computed[labels == "ring"]).all()
    # Both paths log the same warnings, each once.
    assert by_store == warnings_logged


def test_a_reused_pseudotime_warns_of_no_solve(warnings_logged):
    trajectory = _trajectory_store(_y_graph())
    arguments = {
        "source_sink": trajectory.labels(["root", "x", "A", "x", "B"]),
        "sources": ["root"],
        "method": "truncated",
    }
    ref = trajectory.store.trajectory.pseudotime(trajectory.graph, **arguments)
    solved = list(warnings_logged)
    warnings_logged.clear()
    again = trajectory.store.trajectory.pseudotime(trajectory.graph, **arguments)

    assert again == ref
    assert len(solved) == 1 and "Reducing n_singular_vals from 30 to 4" in solved[0]
    assert warnings_logged == []


def test_a_vector_that_marks_no_scored_cell_is_not_saved():
    trajectory = _trajectory_store(
        block_diag((_path(range(5), 5), _path(range(4), 4))).toarray()
    )
    store = trajectory.store
    vector = np.zeros(9)
    vector[[5, 8]] = [-1.0, 1.0]
    before = store.artifacts.list(kind="metadata_snapshot", scope="datastore")

    with pytest.raises(ValueError, match="ss_vec has the same value, 0, for each"):
        store.trajectory.pseudotime(
            trajectory.graph, ss_vec=by_cell_id(store.cells, vector)
        )

    after = store.artifacts.list(kind="metadata_snapshot", scope="datastore")
    assert after == before


# Rules that any pseudotime follows


@pytest.mark.parametrize("method", _METHODS)
def test_renumbering_the_cells_renumbers_their_pseudotimes(
    scarf_graph, scarf_cells, method
):
    order = np.random.default_rng(0).permutation(scarf_graph.shape[0])
    stage = scarf_cells["stage"].to_numpy()
    arguments = {"method": method, "sources": ["early"], "sinks": ["late"]}

    renumbered = compute_pseudotime(
        scarf_graph[order][:, order], source_sink=stage[order], **arguments
    )

    expected = compute_pseudotime(scarf_graph, source_sink=stage, **arguments)
    np.testing.assert_allclose(renumbered, expected[order], rtol=0.0, atol=1e-10)


@pytest.mark.parametrize("method", _METHODS)
def test_the_potential_follows_the_vector_and_not_the_scale_of_the_weights(
    scarf_graph, scarf_cells, method
):
    vector = scarf_cells["vector"].to_numpy()

    def potential(graph, values):
        return compute_pseudotime(
            graph, method=method, ss_vec=values, min_max_norm_ptime=False
        )

    expected = potential(scarf_graph, vector)
    close = {"rtol": 0.0, "atol": 1e-10 * np.abs(expected).max()}
    np.testing.assert_allclose(potential(scarf_graph * 7.0, vector), expected, **close)
    # Sources and sinks trade places when the vector changes its sign.
    np.testing.assert_allclose(
        potential(scarf_graph, -3.0 * vector) / -3.0, expected, **close
    )


@pytest.mark.parametrize("method", _METHODS)
def test_cells_outside_the_scored_component_change_nothing_in_it(
    scarf_graph, scarf_cells, method
):
    stage = scarf_cells["stage"].to_numpy()
    arguments = {"method": method, "sources": ["early"], "sinks": ["late"]}
    # The other cells are 9 on a path, with labels that would shift the balance
    # of the unlabeled cells, and one cell without an edge.
    graph = csr_matrix(
        block_diag((_path(range(9), 9), scarf_graph, csr_matrix((1, 1))))
    )
    labels = np.concatenate((["early"] * 9, stage, ["late"]))

    computed = compute_pseudotime(graph, source_sink=labels, **arguments)

    assert np.isnan(computed[:9]).all() and np.isnan(computed[-1])
    np.testing.assert_array_equal(
        computed[9:-1], compute_pseudotime(scarf_graph, source_sink=stage, **arguments)
    )


@pytest.mark.parametrize(
    ("method", "n_modes"), [("untruncated", 60), ("truncated", 30)]
)
def test_a_vector_that_its_component_unbalances_is_scored_as_the_pseudoinverse_does(
    scarf_graph, scarf_cells, method, n_modes, warnings_logged
):
    # Cell 62 of a path beside the graph balances 0.75 of cell 0.
    graph = csr_matrix(block_diag((scarf_graph, _path(range(5), 5))))
    vector = np.concatenate((scarf_cells["vector"], np.zeros(5)))
    vector[0] += 0.75
    vector[62] -= 0.75

    potential = compute_pseudotime(
        graph, method=method, ss_vec=vector, min_max_norm_ptime=False
    )

    expected = _dense_potential(scarf_graph, vector[:60], n_modes)
    close = {"rtol": 0.0, "atol": 1e-10 * np.abs(expected).max()}
    np.testing.assert_allclose(potential[:60], expected, **close)
    assert np.isnan(potential[60:]).all()
    assert warnings_logged == [
        "The graph has 2 connected components, with sizes 60, 5. Scoring the largest "
        "component with 60 cells; the other 5 cells get NaN",
        "The values in ss_vec sum to 0.75 over the 60 scored cells, not to zero. They "
        "are scored without the part that cannot be balanced there",
    ]


def test_long_lists_of_component_sizes_are_cut():
    assert describe_component_sizes([5, 3, 8, 3]) == "8, 5, 3 (2 times)"
    sizes = range(16, 3, -1)
    graph = csr_matrix(block_diag([_path(range(size), size) for size in sizes]))
    cut = "sizes 16, 15, 14, 13, 12, 11, 10, 9, 8, 7 and smaller$"
    labels = ["x"] * (graph.shape[0] - 1) + ["b"]

    with pytest.raises(SourceSinkLabelsError, match=cut) as raised:
        compute_pseudotime(graph, source_sink=labels, sinks=["b"])
    assert raised.value.component_sizes == tuple(sizes)
    with pytest.raises(ValueError, match=f"13 connected components with {cut}"):
        compute_pseudotime(
            graph, source_sink=labels, sinks=["b"], component_policy="error"
        )


def test_of_equal_components_the_one_with_the_first_cell_is_scored():
    # Two paths of five cells whose rows alternate.
    even, odd = np.arange(0, 10, 2), np.arange(1, 10, 2)
    graph = _path(odd, 10) + _path(even, 10)
    vector = np.zeros(10)
    vector[[0, 1]] = -1.0
    vector[[8, 9]] = 1.0

    computed = compute_pseudotime(csr_matrix(graph), ss_vec=vector)

    np.testing.assert_allclose(computed[even], [0, 0.25, 0.5, 0.75, 1], atol=1e-12)
    assert np.isnan(computed[odd]).all()


@pytest.mark.parametrize("given", ["labels", "vector"])
def test_the_sources_policy_scores_the_component_with_the_most_sources(given):
    graph = csr_matrix(block_diag((_path(range(6), 6), _path(range(4), 4))))
    labels = np.array(list("axxxxx" + "aaxb"))
    marks = {"a": -1.0, "b": 2.0, "x": 0.0}
    arguments = (
        {"source_sink": labels, "sources": ["a"]}
        if given == "labels"
        else {"ss_vec": [-1.0, 1.0, 0, 0, 0, 0, *(marks[x] for x in labels[6:])]}
    )

    by_sources = compute_pseudotime(graph, component_policy="sources", **arguments)
    by_size = compute_pseudotime(graph, **arguments)

    np.testing.assert_array_equal(np.isnan(by_sources), np.arange(10) < 6)
    np.testing.assert_array_equal(np.isnan(by_size), np.arange(10) >= 6)
    assert by_sources[6] == 0.0 and by_sources[9] == 1.0


# Graphs as callers may hold them


def _in_two_parts(graph: csr_matrix) -> csr_matrix:
    """Return a graph that stores each weight as two entries, in descending columns.

    The parts are halves in one direction of an edge and a quarter and the
    rest in the other, so only their sums are symmetric.
    """
    rows = np.repeat(np.arange(graph.shape[0]), np.diff(graph.indptr))
    order = np.lexsort((-graph.indices, rows))
    weights, columns = graph.data[order], graph.indices[order]
    first = np.where(rows < columns, weights / 2.0, weights / 4.0)
    parts = np.column_stack((first, weights - first)).ravel()
    return csr_matrix(
        (parts, np.repeat(columns, 2), graph.indptr * 2), shape=graph.shape
    )


@pytest.mark.parametrize("method", _METHODS)
def test_duplicate_entries_are_summed_without_changing_the_callers_arrays(
    scarf_graph, scarf_cells, method
):
    # Weights of float32 precision, whose parts add up exactly.
    whole = scarf_graph.astype(np.float32).astype(np.float64)
    parts = _in_two_parts(whole)
    vector = scarf_cells["vector"].to_numpy()
    before = [array.copy() for array in (parts.data, parts.indices, vector)]
    assert parts.nnz == 2 * whole.nnz and not parts.has_canonical_format

    computed = compute_pseudotime(parts, method=method, ss_vec=vector)

    np.testing.assert_allclose(
        computed,
        compute_pseudotime(whole, method=method, ss_vec=vector),
        rtol=0.0,
        atol=1e-12,
    )
    for array, expected in zip((parts.data, parts.indices, vector), before):
        np.testing.assert_array_equal(array, expected)


@pytest.mark.parametrize("method", _METHODS)
def test_a_stored_zero_is_no_edge(method):
    # Cells 4 and 5 are joined by a stored zero, which SciPy's component search
    # follows.
    joined = _path(range(9), 9, [1.0] * 4 + [5.0] + [1.0] * 3)
    joined.data[joined.data == 5.0] = 0.0
    assert joined.nnz == 16

    computed = compute_pseudotime(
        joined, method=method, ss_vec=[-1.0, 0, 0, 0, 1.0, 0, 0, 0, 0]
    )

    alone = compute_pseudotime(
        _path(range(5), 5), method=method, ss_vec=[-1.0, 0, 0, 0, 1.0]
    )
    np.testing.assert_allclose(computed[:5], alone, rtol=0.0, atol=1e-12)
    assert np.isnan(computed[5:]).all()


def test_an_edge_to_the_cell_itself_weighs_in_its_walk(scarf_graph, scarf_cells):
    loops = np.random.default_rng(1).uniform(0.5, 2.0, scarf_graph.shape[0])
    looped = csr_matrix(scarf_graph + csr_matrix(np.diag(loops)))
    vector = scarf_cells["vector"].to_numpy()

    potential = compute_pseudotime(looped, ss_vec=vector, min_max_norm_ptime=False)

    expected = _dense_potential(looped, vector, len(vector))
    atol = 1e-10 * np.abs(expected).max()
    np.testing.assert_allclose(potential, expected, rtol=0.0, atol=atol)
    without = _dense_potential(scarf_graph, vector, len(vector))
    assert np.abs(expected - without).max() > 0.1 * np.abs(without).max()


@pytest.mark.parametrize("method", _METHODS)
@pytest.mark.parametrize("dtype", [bool, np.uint8, np.int64, np.float32])
def test_an_unweighted_graph_may_hold_any_real_type(dtype, method):
    graph = _path(range(8), 8)
    vector = [-1.0, 0, 0, 0, 0, 0, 0, 1.0]

    np.testing.assert_allclose(
        compute_pseudotime(graph.astype(dtype), method=method, ss_vec=vector),
        compute_pseudotime(graph, method=method, ss_vec=vector),
        rtol=0.0,
        atol=1e-12,
    )


# Inputs that cannot be scored

_FIVE = _path(range(5), 5)
_LABELED: dict[str, Any] = {
    "source_sink": list("axxxb"),
    "sources": ["a"],
    "sinks": ["b"],
}
_TWO_PARTS = csr_matrix(block_diag((_path(range(5), 5), _path(range(4), 4))))


def _changed(first: int, second: int, weight: float) -> csr_matrix:
    """Return the path of five cells with one direction of an edge changed."""
    dense = _FIVE.toarray()
    dense[first, second] = weight
    return csr_matrix(dense)


def _both_ways(weight: float) -> csr_matrix:
    dense = _FIVE.toarray()
    dense[1, 2] = dense[2, 1] = weight
    return csr_matrix(dense)


def _malformed() -> csr_matrix:
    graph = _FIVE.copy()
    graph.indices[0] = 99
    return graph


_REFUSED: dict[str, tuple[Any, dict[str, Any], type[Exception], str]] = {
    # The six that scarf relies on.
    "no-source-or-sink-input": (
        _FIVE,
        {},
        ValueError,
        "Provide source/sink labels or a custom zero-sum ss_vec: pass source_sink, "
        "the cells' labels, .* or pass ss_vec, the cells' values",
    ),
    "one-singular-value": (
        _FIVE,
        {**_LABELED, "method": "truncated", "n_singular_vals": 1},
        ValueError,
        "^n_singular_vals must be at least 2",
    ),
    "label-in-both": (
        _FIVE,
        {**_LABELED, "sinks": ["b", "a"]},
        ValueError,
        r"sources and sinks must be disjoint, but both hold \['a'\]; leave each label "
        "in one of them",
    ),
    "label-of-no-cell": (
        _FIVE,
        {**_LABELED, "sources": ["a", "z"]},
        SourceSinkLabelsError,
        r"not found in the selected cells\. Missing sources: \['z'\]; missing sinks: "
        r"\[\]; name only labels that these cells hold$",
    ),
    "sources-without-labels": (
        _FIVE,
        {"sources": ["a"]},
        ValueError,
        "source_sink is required when sources or sinks are provided: pass the cells' "
        "labels",
    ),
    "negative-weight": (
        _both_ways(-1.0),
        _LABELED,
        ValueError,
        "Graph weights must be non-negative",
    ),
    # Other source and sink inputs.
    "labels-and-vector": (
        _FIVE,
        {**_LABELED, "ss_vec": [-1.0, 0, 0, 0, 1.0]},
        ValueError,
        "Provide either ss_vec or source_sink with source/sink labels, not both",
    ),
    "labels-without-sources-or-sinks": (
        _FIVE,
        {"source_sink": list("axxxb"), "sources": [], "sinks": []},
        ValueError,
        "At least one source or sink label must be provided",
    ),
    "sources-as-text": (
        _FIVE,
        {**_LABELED, "sources": "a"},
        TypeError,
        "sources must be a list",
    ),
    "too-few-labels": (
        _FIVE,
        {**_LABELED, "source_sink": list("axxb")},
        ValueError,
        r"source_sink must hold one label for each of the graph's 5 cells, but its "
        r"shape is \(4,\)",
    ),
    "a-table-of-labels": (
        _FIVE,
        {**_LABELED, "source_sink": [["a", "b"]] * 5},
        ValueError,
        r"source_sink must hold one label .* shape is \(5, 2\)",
    ),
    "labels-that-print-alike": (
        _FIVE,
        {"source_sink": [1, "1", "x", "x", "b"], "sources": [1], "sinks": ["b"]},
        ValueError,
        "labels holds values that",
    ),
    "more-sources-than-sinks-on-every-cell": (
        _FIVE,
        {**_LABELED, "source_sink": list("aaabb")},
        ValueError,
        r"All selected cells are labeled as sources or sinks \(sources: 3, sinks: 2\)",
    ),
    "label-outside-the-scored-component": (
        _TWO_PARTS,
        {**_LABELED, "source_sink": list("axxxxxxxb")},
        SourceSinkLabelsError,
        r"not found in the retained connected component\. Missing sources: \[\]; "
        r"missing sinks: \['b'\].* have sizes 5, 4$",
    ),
    "vector-of-another-length": (
        _FIVE,
        {"ss_vec": [-1.0, 1.0]},
        ValueError,
        r"Size mismatch between ss_vec \(2\) and graph \(5\)",
    ),
    "vector-of-text": (
        _FIVE,
        {"ss_vec": list("axxxb")},
        TypeError,
        "ss_vec must contain numeric values",
    ),
    "vector-with-a-missing-value": (
        _FIVE,
        {"ss_vec": [-1.0, np.nan, 0, 0, 1.0]},
        ValueError,
        "ss_vec must contain only finite values",
    ),
    "unbalanced-vector": (
        _FIVE,
        {"ss_vec": [-1.0, 0, 0, 0, 2.0]},
        ValueError,
        "The values in ss_vec must sum to zero",
    ),
    "vector-of-zeros": (
        _FIVE,
        {"ss_vec": np.zeros(5)},
        ValueError,
        "ss_vec has the same value, 0, for each of the 5 scored cells",
    ),
    "vector-constant-on-the-scored-component": (
        _TWO_PARTS,
        {"ss_vec": [0.4] * 5 + [-0.5] * 4},
        ValueError,
        "ss_vec has the same value, 0.4, for each of the 5 scored cells",
    ),
    # Graphs.
    "dense-graph": (
        _FIVE.toarray(),
        _LABELED,
        TypeError,
        "graph must be a scipy.sparse.csr_matrix",
    ),
    "coordinate-graph": (_FIVE.tocoo(), _LABELED, TypeError, "csr_matrix"),
    "sparse-array": (csr_array(_FIVE), _LABELED, TypeError, "csr_matrix"),
    "graph-of-complex-weights": (
        _FIVE.astype(complex),
        _LABELED,
        TypeError,
        "Graph weights must be real numeric values",
    ),
    "oblong-graph": (
        csr_matrix((5, 4)),
        _LABELED,
        ValueError,
        r"graph must be square, .* its shape is \(5, 4\)",
    ),
    "malformed-graph": (_malformed(), _LABELED, ValueError, "invalid CSR structure"),
    "edge-in-one-direction": (
        _changed(1, 3, 1.0),
        _LABELED,
        ValueError,
        "graph must be symmetric",
    ),
    "edge-of-two-weights": (
        _changed(1, 2, 1.0 + 1e-15),
        _LABELED,
        ValueError,
        r"graph must be symmetric, .*; \(graph \+ graph\.T\) / 2 removes differences",
    ),
    "missing-weight": (
        _both_ways(np.nan),
        _LABELED,
        ValueError,
        "Graph weights must be finite",
    ),
    "infinite-weight": (
        _both_ways(np.inf),
        _LABELED,
        ValueError,
        "Graph weights must be finite",
    ),
    "three-cells": (
        _path(range(3), 3),
        {"ss_vec": [-1.0, 0, 1.0]},
        ValueError,
        "at least 4 connected cells, but the scored component has 3",
    ),
    "one-cell": (
        csr_matrix((1, 1)),
        {"ss_vec": [0.0]},
        ValueError,
        "at least 4 connected cells, but the scored component has 1",
    ),
    "no-cells": (
        csr_matrix((0, 0)),
        {"ss_vec": []},
        ValueError,
        "at least 4 connected cells, but the scored component has 0",
    ),
    "cells-without-edges": (
        csr_matrix((5, 5)),
        {"ss_vec": np.zeros(5)},
        ValueError,
        "at least 4 connected cells, but the scored component has 1",
    ),
    # Settings.
    "two-components-refused": (
        _TWO_PARTS,
        {"ss_vec": np.zeros(9), "component_policy": "error"},
        ValueError,
        "2 connected components with sizes 5, 4$",
    ),
    "unknown-policy": (
        _FIVE,
        {**_LABELED, "component_policy": "smallest"},
        ValueError,
        "component_policy must be 'largest', 'sources' or 'error'",
    ),
    "unknown-method": (
        _FIVE,
        {**_LABELED, "method": "exact"},
        ValueError,
        "method must be 'untruncated' or 'truncated'",
    ),
    "modes-of-the-untruncated-method": (
        _FIVE,
        {**_LABELED, "n_singular_vals": 30, "random_seed": 4444},
        ValueError,
        "n_singular_vals and random_seed apply only to method='truncated'",
    ),
    "scaling-that-is-no-flag": (
        _FIVE,
        {**_LABELED, "min_max_norm_ptime": 1},
        TypeError,
        "min_max_norm_ptime must be a boolean",
    ),
    "tolerance-of-one": (
        _FIVE,
        {**_LABELED, "solver_tol": 1.0},
        ValueError,
        "solver_tol must be less than 1.0",
    ),
}


# The refusals of source_sink itself. scarf shows its users every other message as
# it is, and they give their labels under another name.
_ABOUT_SOURCE_SINK = {
    "no-source-or-sink-input",
    "sources-without-labels",
    "labels-and-vector",
    "too-few-labels",
    "a-table-of-labels",
}


@pytest.mark.parametrize("case", _REFUSED)
def test_an_input_that_cannot_be_scored_is_refused_by_name(case):
    graph, arguments, error, message = _REFUSED[case]

    with pytest.raises(error, match=message) as raised:
        compute_pseudotime(graph, **arguments)
    assert type(raised.value) is error
    assert ("source_sink" in str(raised.value)) == (case in _ABOUT_SOURCE_SINK)


@pytest.mark.parametrize(
    ("method", "n_singular_vals"), [("untruncated", None), ("truncated", 2)]
)
def test_a_solve_stops_at_the_bounds_of_its_call(
    scarf_graph, scarf_cells, method, n_singular_vals
):
    with pytest.raises(PseudotimeConvergenceError) as raised:
        compute_pseudotime(
            scarf_graph,
            method=method,
            n_singular_vals=n_singular_vals,
            ss_vec=scarf_cells["vector"],
            solver_tol=1e-12,
            max_iterations=1,
        )

    error = raised.value
    assert (error.method, error.max_iterations, error.solver_tol) == (method, 1, 1e-12)


# Importing


def test_computing_a_pseudotime_loads_no_storage_package():
    code = """
import sys

import numpy as np
from scipy.sparse import csr_matrix

STORAGE = {"zarr", "numcodecs", "fsspec", "obstore", "huggingface_hub"}


def loaded():
    return sorted(STORAGE & {name.split(".")[0] for name in sys.modules})


from cytearc.trajectory import compute_pseudotime

print("import", loaded())
path = csr_matrix(np.diag(np.ones(4), 1) + np.diag(np.ones(4), -1))
for method in ("untruncated", "truncated"):
    compute_pseudotime(path, method=method, ss_vec=[-1.0, 0, 0, 0, 1.0])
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
