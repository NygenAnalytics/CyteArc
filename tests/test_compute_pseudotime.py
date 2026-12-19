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
import warnings
from collections.abc import Iterator
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import zarr
from scipy.sparse import block_diag, coo_matrix, csr_array, csr_matrix

import cytearc.trajectory.pseudotime as pseudotime_module
from cytearc.datastore.namespaces import TrajectoryAccessor
from cytearc.metadata.artifacts import artifact_values
from cytearc.storage.artifacts import artifact_group
from cytearc.trajectory import (
    PseudotimeConvergenceError,
    SourceSinkLabelsError,
    compute_pseudotime,
    pba_potential,
    validate_source_sink_labels,
)
from cytearc.trajectory.errors import describe_component_sizes
from cytearc.utils import logger
from cytearc.utils.arrays import sorted_places
from tests import test_trajectory_cells as branching
from tests.storage_helpers import by_cell_id
from tests.test_trajectory_record_paths import _trajectory_store, _y_graph
from tests.thread_helpers import blas_threads, raised_threads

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


@pytest.mark.parametrize(
    ("n_cells", "draws"), [(7, 60), (30, 60), (300, 40), (3_000, 30), (30_000, 8)]
)
def test_stars_are_scored_by_their_closed_form(n_cells, draws):
    # A solve of a star is done after two steps, and one that goes on must not lose
    # it to rounding.
    rng = np.random.default_rng(n_cells)
    all_weights = [rng.integers(1, 10, n_cells - 1) for _ in range(draws)]
    if n_cells == 7:
        all_weights[0] = np.array([9, 2, 6, 2, 8, 9])
    labels = np.array(["hub"] + ["other"] * (n_cells - 1))
    for weights in all_weights:
        hub = np.zeros(n_cells - 1, dtype=int)
        star = _symmetric(np.column_stack((hub, range(1, n_cells))), n_cells, weights)

        computed = compute_pseudotime(star, source_sink=labels, sources=["hub"])

        # Every other cell hangs on the hub alone, so V_i - V_hub is R_i - c d_i, with
        # R_hub = -1, R_i = 1 / (n - 1) and c = d.R / d.d.
        degree = np.append(weights.sum(), weights).astype(float)
        vector = np.append(-1.0, np.full(n_cells - 1, 1.0 / (n_cells - 1)))
        potential = vector - degree * (degree @ vector) / (degree @ degree)
        potential[0] = 0.0
        expected = (potential - potential.min()) / np.ptp(potential)
        np.testing.assert_allclose(computed, expected, rtol=0.0, atol=1e-9)


@pytest.mark.parametrize("kind", ["hub-and-edges", "complete", "bipartite", "regular"])
def test_graphs_of_few_distinct_modes_are_scored_by_their_pseudoinverse(kind):
    rng = np.random.default_rng(5)
    for _ in range(60):
        n_cells = int(rng.integers(8, 40))
        adjacency = np.zeros((n_cells, n_cells))
        if kind == "hub-and-edges":
            adjacency[0] = rng.integers(1, 10, n_cells)
            pairs = rng.integers(1, n_cells, (2, 3))
            adjacency[pairs[0], pairs[1]] = rng.integers(1, 10, 3)
        elif kind == "complete":
            adjacency[:] = 1.0
        elif kind == "bipartite":
            adjacency[: n_cells // 3, n_cells // 3 :] = 1.0
        else:
            adjacency += np.roll(np.eye(n_cells), 1, axis=1)
            adjacency += np.roll(np.eye(n_cells), 3, axis=1)
        np.fill_diagonal(adjacency, 0.0)
        graph = csr_matrix(np.maximum(adjacency, adjacency.T))
        vector = rng.permutation([-1.0, 1.0] + [0.0] * (n_cells - 2))

        computed = compute_pseudotime(graph, ss_vec=vector)

        expected = _dense_potential(graph, vector, n_cells)
        expected = (expected - expected.min()) / np.ptp(expected)
        np.testing.assert_allclose(computed, expected, rtol=0.0, atol=1e-10)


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
    # The unit of the weights cancels out, down to the least and up to the largest
    # that float64 holds.
    vector = scarf_cells["vector"].to_numpy()

    def potential(graph, values):
        return compute_pseudotime(
            graph, method=method, ss_vec=values, min_max_norm_ptime=False
        )

    expected = potential(scarf_graph, vector)
    close = {"rtol": 0.0, "atol": 1e-10 * np.abs(expected).max()}
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for scale in (1e-300, 1e-160, 7.0, 1e160, 1e306):
            scaled = potential(scarf_graph * scale, vector)
            np.testing.assert_allclose(scaled, expected, err_msg=str(scale), **close)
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


@pytest.mark.parametrize("size", [1e-18, 1e-12, 1e6, 1e300])
@pytest.mark.parametrize("method", _METHODS)
def test_the_size_of_the_vector_changes_no_score(
    scarf_graph, scarf_cells, method, size
):
    vector = scarf_cells["vector"].to_numpy()

    np.testing.assert_allclose(
        compute_pseudotime(scarf_graph, method=method, ss_vec=size * vector),
        compute_pseudotime(scarf_graph, method=method, ss_vec=vector),
        rtol=0.0,
        atol=1e-12,
    )


def test_a_vector_that_no_kept_mode_holds_is_refused():
    # Cells 0 and 1 have the same neighbors and weights, so the vector between them is
    # a mode of its own. It is not among the 30 smallest, which leave only rounding.
    rng = np.random.default_rng(0)
    points = rng.normal(size=(60, 3))
    points[1] = points[0]
    distances = np.linalg.norm(points[:, np.newaxis] - points, axis=2)
    weights = np.exp(-(distances**2))
    np.fill_diagonal(weights, 0.0)
    graph = csr_matrix((weights + weights.T) / 2)
    vector = np.zeros(60)
    vector[:2] = [-1.0, 1.0]
    assert np.ptp(_dense_potential(graph, vector, 30)) < 1e-12

    with pytest.raises(ValueError, match="constant potential"):
        compute_pseudotime(graph, method="truncated", ss_vec=vector)


def test_a_vector_along_the_degrees_has_no_potential():
    # The solve of a long path divides by an eigenvalue of about 1e-7, which would
    # lift the rounding that is left of the vector above the limit of a constant.
    path = _path(range(5000), 5000, np.random.default_rng(0).uniform(0.1, 1.0, 4999))
    degree = np.asarray(path.sum(axis=1)).ravel()

    np.testing.assert_array_equal(pba_potential(path, degree), np.zeros(5000))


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
@pytest.mark.parametrize(
    ("sizes", "link"),
    [([60], 1.0), ([9], 1.0), ([9, 4], 1e-7)],
    ids=["one-part", "a-small-component", "weakly-joined-parts"],
)
def test_float32_weights_are_scored_as_the_same_weights_in_float64(sizes, link, method):
    # A DataStore keeps its graphs in float32, whose values float64 holds exactly.
    graph = _chain(sizes, link).astype(np.float32)
    vector = next(_one_source_and_sink(sizes))

    np.testing.assert_array_equal(
        compute_pseudotime(graph, ss_vec=vector, method=method),
        compute_pseudotime(graph.astype(np.float64), ss_vec=vector, method=method),
    )


@pytest.mark.parametrize("method", _METHODS)
def test_arrays_that_view_an_edge_table_are_scored_as_their_copies(
    scarf_graph, scarf_cells, method
):
    # The columns of a table are not contiguous, and SciPy's component search refuses
    # indices that are not.
    table = np.repeat(scarf_graph.indices[:, np.newaxis], 2, axis=1)
    view = csr_matrix(
        (scarf_graph.data, table[:, 0], scarf_graph.indptr), shape=scarf_graph.shape
    )
    assert not view.indices.flags.contiguous
    arguments = {"method": method, "ss_vec": scarf_cells["vector"]}

    np.testing.assert_array_equal(
        compute_pseudotime(view, **arguments),
        compute_pseudotime(scarf_graph, **arguments),
    )


@pytest.mark.parametrize("method", _METHODS)
def test_the_callers_graph_is_only_read(scarf_graph, scarf_cells, method):
    # SciPy replaces arrays that are longer than a matrix needs when it checks the
    # matrix, which another thread that shares it would see.
    graph = scarf_graph.copy()
    graph.data = np.append(graph.data, [5.0, 5.0])
    graph.indices = np.append(graph.indices, graph.indices[:2])
    arrays = [graph.data, graph.indices, graph.indptr]
    values = [array.copy() for array in arrays]
    arguments = {"method": method, "ss_vec": scarf_cells["vector"]}

    computed = compute_pseudotime(graph, **arguments)

    for array, held, value in zip(
        arrays, (graph.data, graph.indices, graph.indptr), values
    ):
        assert held is array
        np.testing.assert_array_equal(array, value)
    np.testing.assert_array_equal(
        computed, compute_pseudotime(scarf_graph, **arguments)
    )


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
@pytest.mark.parametrize("dtype", [bool, np.uint8, np.int64, np.float32, np.longdouble])
def test_an_unweighted_graph_may_hold_any_real_type(dtype, method):
    graph = _path(range(8), 8)
    vector = [-1.0, 0, 0, 0, 0, 0, 0, 1.0]

    np.testing.assert_allclose(
        compute_pseudotime(graph.astype(dtype), method=method, ss_vec=vector),
        compute_pseudotime(graph, method=method, ss_vec=vector),
        rtol=0.0,
        atol=1e-12,
    )


@pytest.mark.parametrize(
    "holds",
    [pd.Categorical, pd.Index, zarr.array, lambda labels: labels.tolist()],
    ids=["categorical", "index", "zarr", "list"],
)
@pytest.mark.parametrize(
    "named", [{"sources": [True]}, {"sources": [1], "sinks": [3]}], ids=["bool", "int"]
)
def test_labels_match_alike_whatever_holds_them(holds, named):
    # True and 1 are equal, so a column of 0 and 1 may name its cells by either.
    labels = np.array([1, 2, 2, 0, 0, 2, 0, 3])
    path = _path(range(8), 8)

    np.testing.assert_array_equal(
        compute_pseudotime(path, source_sink=holds(labels), **named),
        compute_pseudotime(path, source_sink=labels, **named),
    )


def test_the_masked_cells_of_a_label_array_are_unlabeled():
    labels = np.array([1, 1, 2, 2, 2, 2, 2, 1, 3, 3])
    masked = np.ma.masked_array(labels, mask=np.arange(10) == 7)
    path = _path(range(10), 10)

    np.testing.assert_array_equal(
        compute_pseudotime(path, source_sink=masked, sources=[1], sinks=[3]),
        compute_pseudotime(
            path,
            source_sink=[1, 1, 2, 2, 2, 2, 2, None, 3, 3],
            sources=[1],
            sinks=[3],
        ),
    )
    with pytest.raises(SourceSinkLabelsError, match=r"Missing sources: \[9\]"):
        compute_pseudotime(
            path,
            source_sink=np.ma.masked_array([9, *labels[1:]], mask=np.arange(10) == 0),
            sources=[9],
            sinks=[3],
        )


def test_naming_many_cells_searches_their_labels_as_often_as_naming_two(monkeypatch):
    searches = []
    search = pd.Series.isin

    def counted(labels, values):
        searches.append(len(labels))
        return search(labels, values)

    monkeypatch.setattr(pd.Series, "isin", counted)
    cells = [f"cell {number}" for number in range(400)]
    path = _path(range(400), 400)
    taken = {}
    for named in (1, 150):
        searches.clear()
        compute_pseudotime(
            path, source_sink=cells, sources=cells[:named], sinks=cells[-named:]
        )
        taken[named] = len(searches)

    assert taken[150] == taken[1]


def test_a_label_that_marks_no_cell_is_missing():
    # pandas does not match True with a category 1, though the two are equal.
    labels = pd.Series(pd.Categorical([1, 2, 2, 0, 3]))
    assert not labels.isin([True]).any()

    with pytest.raises(SourceSinkLabelsError) as raised:
        validate_source_sink_labels(labels, [True], [3], "test cells")
    assert raised.value.missing_sources == (True,)
    assert raised.value.missing_sinks == ()

    # Each missing label is named, in the caller's order, whichever others match.
    with pytest.raises(SourceSinkLabelsError) as raised:
        validate_source_sink_labels(labels, [9, 1, 8, 0], [2, 7, 3], "test cells")
    assert raised.value.missing_sources == (9, 8)
    assert raised.value.missing_sinks == (7,)


def test_a_seed_that_misses_the_null_mode_is_told_to_change():
    # ARPACK misses the null mode of this path for about a third of the seeds.
    weights = np.random.default_rng([77, 0]).uniform(0.1, 1.0, 76)
    path = _path(range(77), 77, weights)
    vector = np.append(-1.0, np.append(np.zeros(75), 1.0))
    expected = _dense_potential(path, vector, 30)
    expected = (expected - expected.min()) / np.ptp(expected)

    refusals = []
    for seed in range(40):
        try:
            computed = compute_pseudotime(
                path, method="truncated", random_seed=seed, ss_vec=vector
            )
        except ValueError as error:
            refusals.append(str(error))
            continue
        np.testing.assert_allclose(computed, expected, rtol=0.0, atol=1e-7)

    assert 0 < len(refusals) < 40
    for refusal in refusals:
        assert "did not find the null mode" in refusal
        assert refusal.endswith("set another random_seed")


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


def _in_halves_that_overflow() -> csr_matrix:
    """Return the path of five cells with two entries for each weight, each the largest."""
    largest = np.full(2 * _FIVE.nnz, np.finfo(np.float64).max)
    return csr_matrix(
        (largest, np.repeat(_FIVE.indices, 2), 2 * _FIVE.indptr), shape=(5, 5)
    )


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
        r"not found in the scored component\. Missing sources: \[\]; "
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
    "vector-with-a-masked-value": (
        _FIVE,
        {"ss_vec": np.ma.masked_array([-1.0, 0, 7.0, 0, 1.0], mask=[0, 0, 1, 0, 0])},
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
        "^graph must be symmetric, with the same weight on each edge in both "
        r"directions\. Load a stored graph with symmetric=True in ds\.graph\.load\. "
        r"Take \(graph \+ graph\.T\) / 2 only where the directions differ by rounding$",
    ),
    "edge-of-two-weights": (
        _changed(1, 2, 1.0 + 1e-15),
        _LABELED,
        ValueError,
        "graph must be symmetric",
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
    "entries-that-overflow-when-summed": (
        _in_halves_that_overflow(),
        _LABELED,
        ValueError,
        "^Duplicate entries of graph add up to more than float64 holds$",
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


# BLAS threads


@pytest.mark.parametrize(
    ("method", "n_singular_vals", "solver"),
    [("untruncated", None, "_conjugate_gradients"), ("truncated", 2, "svds")],
)
def test_a_solve_runs_on_one_blas_thread_whatever_its_caller_has_set(
    scarf_graph, scarf_cells, monkeypatch, method, n_singular_vals, solver
):
    solve, during = getattr(pseudotime_module, solver), []

    def watched(*arguments, **settings):
        during.append(blas_threads())
        return solve(*arguments, **settings)

    monkeypatch.setattr(pseudotime_module, solver, watched)
    arguments = {
        "method": method,
        "n_singular_vals": n_singular_vals,
        "ss_vec": scarf_cells["vector"],
    }
    with raised_threads(blas=3):
        compute_pseudotime(scarf_graph, **arguments)
        after_a_result = blas_threads()
        with pytest.raises(PseudotimeConvergenceError):
            compute_pseudotime(
                scarf_graph, solver_tol=1e-12, max_iterations=1, **arguments
            )
        after_an_error = blas_threads()

    assert during == [{1}, {1}]
    assert after_a_result == after_an_error == {3}


def test_the_scores_are_the_same_whatever_number_of_threads_the_caller_has():
    # OpenBLAS spreads products of more than 10,000 values over its threads, and
    # each number of threads rounds their sums differently.
    graph = _chain([6000, 6000], 0.5)
    vector = np.repeat([-1.0, 0.0, 1.0], [100, 11_800, 100])
    scores = []
    for threads in (1, 2, 3):
        with raised_threads(blas=threads):
            scores.append(compute_pseudotime(graph, ss_vec=vector))

    np.testing.assert_array_equal(scores[1], scores[0])
    np.testing.assert_array_equal(scores[2], scores[0])


# Parts joined by weak links


def _two_groups(link: float) -> csr_matrix:
    """Return two groups of 6 cells, each cell joined to its group, and one link."""
    group = np.ones((6, 6)) - np.eye(6)
    dense = np.block([[group, np.zeros((6, 6))], [np.zeros((6, 6)), group]])
    dense[0, 6] = dense[6, 0] = link
    return csr_matrix(dense)


# A source in the first group and a sink at the same place in the second.
_ACROSS = np.zeros(12)
_ACROSS[[1, 7]] = [-1.0, 1.0]


@pytest.mark.parametrize("link", [1e-3, 1e-6, 1e-10])
def test_a_weak_link_that_float64_can_follow_is_scored(link):
    computed = compute_pseudotime(_two_groups(link), ss_vec=_ACROSS)
    raw = compute_pseudotime(
        _two_groups(link), ss_vec=_ACROSS, min_max_norm_ptime=False
    )

    # By symmetry V of the second group is -V of the first. With V_0 at the link,
    # V_1 at the source and c in the other four cells, the equation gives
    # 2 c = V_0 + V_1, 3 V_1 = 3 V_0 - 5 and (3 + 2 link) V_0 = 3 V_1.
    at_link, others = link / (3 + 2 * link), link / (6 + 4 * link)
    first = np.array([at_link, 0.0, others, others, others, others])
    # The smallest eigenvalue of the Laplacian is link / 15, and the solve's rounding
    # weighs against it.
    precision = 2 * np.finfo(float).eps / (link / 15)
    np.testing.assert_allclose(
        computed, np.concatenate((first, 1.0 - first)), rtol=0.0, atol=precision
    )
    assert np.ptp(raw) == pytest.approx(5 / link + 10 / 3, rel=precision)


@pytest.mark.parametrize("link", [1e-16, 1e-30])
def test_parts_joined_by_a_link_that_float64_cannot_follow_are_refused(link):
    message = (
        r"potential's relative error is \S+, above the 0.03 .* accepts\. One possible "
        r"cause is that only links too weak for float64 arithmetic join parts of the "
        r"graph; then select the cells of one part and score them on their own$"
    )
    for vector in (_ACROSS, -_ACROSS):
        with pytest.raises(ValueError, match=message):
            compute_pseudotime(_two_groups(link), ss_vec=vector)

    trajectory = _trajectory_store(_two_groups(link).toarray())
    with pytest.raises(ValueError, match=message):
        trajectory.store.trajectory.pseudotime(
            trajectory.graph, ss_vec=by_cell_id(trajectory.store.cells, _ACROSS)
        )
    assert trajectory.artifacts("pseudotime") == []


def test_a_long_solve_is_refused_only_across_a_weak_link():
    # The solve takes about 8,000 iterations on this path, whose weights span three
    # orders of magnitude.
    weights = 10.0 ** np.random.default_rng(1).uniform(-3, 0, 1999)
    vector = np.repeat([-1.0, 1.0], 1000)
    computed = compute_pseudotime(_path(range(2000), 2000, weights), ss_vec=vector)

    # Over each link of a path, V rises by the flow across it divided by its weight,
    # and the flow is what the cells before the link take up.
    degree = np.append(weights, 0.0) + np.append(0.0, weights)
    taken_up = degree * (vector - degree * (degree @ vector) / (degree @ degree))
    rises = -np.cumsum(taken_up)[:-1] / weights
    potential = np.append(0.0, np.cumsum(rises))
    expected = (potential - potential.min()) / np.ptp(potential)
    np.testing.assert_allclose(computed, expected, rtol=0.0, atol=1e-8)

    # A weak link would leave it to chance which half scores higher.
    weights[999] = 1e-16
    with pytest.raises(ValueError, match="potential's relative error is"):
        compute_pseudotime(_path(range(2000), 2000, weights), ss_vec=vector)


@pytest.mark.parametrize("link", [1.0, 1e-6])
@pytest.mark.parametrize("wrong", [0.0, -1.0, 0.9, 1.1, np.nan, np.inf])
@pytest.mark.filterwarnings("ignore:invalid value:RuntimeWarning")
def test_a_solution_that_the_solver_gets_wrong_is_refused(monkeypatch, wrong, link):
    def conjugate_gradients(*arguments):
        solution, eigenvalue, ended = solver(*arguments)
        # A solver that reports success with nothing solved, the solution
        # reversed, a tenth of it missing or too much, or no numbers.
        return wrong * solution, eigenvalue, ended

    solver = pseudotime_module._conjugate_gradients
    monkeypatch.setattr(pseudotime_module, "_conjugate_gradients", conjugate_gradients)

    with pytest.raises(ValueError, match="potential's relative error is"):
        compute_pseudotime(_two_groups(link), ss_vec=_ACROSS)


def test_a_solution_with_no_error_at_all_is_scored():
    # The neighbors of each cell on this ring cancel, so V is R. The solve's
    # numbers are powers of two, so its residual is exactly zero.
    ring = _symmetric([(0, 1), (1, 2), (2, 3), (3, 0)], 4, [2.0] * 4)

    computed = compute_pseudotime(ring, ss_vec=np.array([-1.0, -1.0, 1.0, 1.0]))

    np.testing.assert_array_equal(computed, [0.0, 0.0, 1.0, 1.0])


def test_a_tolerance_too_loose_for_the_graph_is_refused_by_name(
    scarf_graph, scarf_cells
):
    arguments = {"ss_vec": scarf_cells["vector"]}
    compute_pseudotime(scarf_graph, solver_tol=1e-6, **arguments)

    with pytest.raises(
        ValueError,
        match=r"at solver_tol=0\.05, above .* Lower solver_tol or leave it unset\. One",
    ):
        compute_pseudotime(scarf_graph, solver_tol=0.05, **arguments)


@pytest.mark.parametrize("solver_tol", [1e-4, 1e-8, 1e-11])
def test_a_solve_stops_once_its_residual_meets_the_tolerance(
    scarf_graph, scarf_cells, solver_tol
):
    vector = scarf_cells["vector"].to_numpy()
    potential = pba_potential(scarf_graph, vector, solver_tol=solver_tol)

    # The solution is x = D^1/2 V, without its part along the null mode D^1/2 1.
    weights = scarf_graph.toarray().astype(float)
    degree = weights.sum(axis=1)
    root = np.sqrt(degree)
    solution = root * (potential - degree @ potential / degree.sum())
    target = root * (vector - degree * (degree @ vector) / (degree @ degree))
    residual = target - (solution - weights @ (solution / root) / root)
    share = np.linalg.norm(residual) / np.linalg.norm(solution)
    assert solver_tol / 50 < share <= solver_tol * (1 + 1e-3)


def test_a_tolerance_below_machine_precision_is_machine_precision(
    scarf_graph, scarf_cells
):
    vector = scarf_cells["vector"].to_numpy()

    np.testing.assert_array_equal(
        pba_potential(scarf_graph, vector, solver_tol=1e-300),
        pba_potential(scarf_graph, vector),
    )


def test_the_solve_returns_the_smallest_eigenvalue_along_its_right_hand_side():
    rng = np.random.default_rng(3)
    vectors, _ = np.linalg.qr(rng.normal(size=(40, 40)))
    eigenvalues = np.geomspace(1e-7, 2.0, 40)
    matrix = vectors * eigenvalues @ vectors.T
    everywhere = vectors.sum(axis=1)
    for right_hand_side, smallest in (
        (everywhere, eigenvalues[0]),
        (everywhere - vectors[:, 0], eigenvalues[1]),
    ):
        solution, eigenvalue, ended = pseudotime_module._conjugate_gradients(
            lambda x: matrix @ x, right_hand_side, 1e-14, 2000
        )

        assert ended
        assert eigenvalue == pytest.approx(smallest, rel=1e-5)
        expected = vectors @ ((vectors.T @ right_hand_side) / eigenvalues)
        error = np.linalg.norm(solution - expected) / np.linalg.norm(expected)
        assert error < 1e-14 / smallest


def test_a_direction_that_rounding_leaves_without_curvature_is_refused():
    # The solve's second direction on this path is zero in the matrix's products.
    path = _path(range(4), 4, [1.0, 1e-17, 1.0])

    with pytest.raises(ValueError, match="potential's relative error is inf, above"):
        compute_pseudotime(path, ss_vec=np.array([-1.0, 0.0, 0.0, 1.0]))


def test_a_link_far_too_weak_ends_the_solve_early(monkeypatch):
    products = []
    solver = pseudotime_module._conjugate_gradients

    def counted(matrix, *arguments):
        def product(values):
            products.append(values)
            return matrix(values)

        return solver(product, *arguments)

    monkeypatch.setattr(pseudotime_module, "_conjugate_gradients", counted)
    # Two strips of 200 cells, each cell joined to the next four. The solve may take
    # ten products a cell, and left to itself it takes two on some of these graphs.
    edges = [
        (start + cell, start + cell + step)
        for start in (0, 200)
        for cell in range(200)
        for step in range(1, 5)
        if cell + step < 200
    ]
    for seed in range(8):
        weights = np.random.default_rng(seed).uniform(0.1, 1.0, len(edges))
        graph = _symmetric([*edges, (199, 200)], 400, np.append(weights, 1e-20))
        products.clear()
        with pytest.raises(ValueError, match="potential's relative error is"):
            compute_pseudotime(graph, ss_vec=np.repeat([-1.0, 1.0], 200))
        assert len(products) < 200


def _exact_potential(graph: csr_matrix, vector: np.ndarray) -> list[Fraction]:
    """Solve for the potential in rational arithmetic, with 0 at the last cell."""
    n_cells = graph.shape[0]
    weights = [[Fraction(w) for w in row] for row in graph.toarray().tolist()]
    degree = [sum(row) for row in weights]
    balance = [Fraction(value) for value in vector.tolist()]
    excess = sum(d * r for d, r in zip(degree, balance)) / sum(d * d for d in degree)
    # d_i V_i - sum_j W_ij V_j = d_i (R_i - excess d_i), with the last cell's V at 0.
    system = [
        [(degree[i] if i == j else 0) - weights[i][j] for j in range(n_cells - 1)]
        + [degree[i] * (balance[i] - excess * degree[i])]
        for i in range(n_cells - 1)
    ]
    for pivot in range(n_cells - 1):
        # The matrix is diagonally dominant, so its pivots are never zero.
        top = system[pivot] = [x / system[pivot][pivot] for x in system[pivot]]
        for i, row in enumerate(system):
            if i != pivot and row[pivot]:
                system[i] = [x - row[pivot] * y for x, y in zip(row, top)]
    return [row[-1] for row in system] + [Fraction(0)]


def _exact_scores(graph: csr_matrix, vector: np.ndarray) -> np.ndarray:
    potential = _exact_potential(graph, vector)
    low, high = min(potential), max(potential)
    return np.array([float((value - low) / (high - low)) for value in potential])


def _chain(sizes: list[int], link: float) -> csr_matrix:
    """Return random connected parts, each joined to the next by one link."""
    rng = np.random.default_rng(1)
    edges, start = [], 0
    for size in sizes:
        cells = range(start, start + size)
        edges += [(int(rng.integers(start, cell)), cell) for cell in cells[1:]]
        edges += [(cell, cell + 2) for cell in cells[:-2]]
        start += size
    weights = rng.uniform(0.1, 1.0, len(edges)).tolist()
    ends = np.cumsum(sizes)[:-1].tolist()
    return _symmetric(
        edges + [(end - 1, end) for end in ends], start, weights + [link] * len(ends)
    )


def _one_source_and_sink(sizes: list[int]) -> Iterator[np.ndarray]:
    """Yield vectors with the sink in the last part, and in the source's own."""
    for sink in (sum(sizes) - 1, sizes[0] - 1):
        vector = np.zeros(sum(sizes))
        vector[[0, sink]] = [-1.0, 1.0]
        yield vector


@pytest.mark.parametrize("solver_tol", [None, 1e-12, 1e-10, 1e-8])
def test_a_reversed_solution_is_refused_at_every_tolerance(solver_tol):
    # The residual of a reversed solution is as small as that of a right one.
    graph = _chain([30, 10], 1e-16)
    for vector in _one_source_and_sink([30, 10]):
        with pytest.raises(ValueError, match="potential's relative error is"):
            compute_pseudotime(graph, ss_vec=vector, solver_tol=solver_tol)


@pytest.mark.parametrize("sizes", [[6, 6], [9, 4], [5, 5, 5]], ids=str)
@pytest.mark.parametrize("solver_tol", [None, 1e-12, 1e-10, 1e-8, 1e-6])
def test_a_pseudotime_across_weak_links_is_right_or_refused(sizes, solver_tol):
    scored = set()
    for exponent in (-30, -17, -16, -15, -14, -13, -12, -11, -10, -8, -6, -3):
        graph = _chain(sizes, 10.0**exponent)
        for vector in _one_source_and_sink(sizes):
            try:
                computed = compute_pseudotime(
                    graph, ss_vec=vector, solver_tol=solver_tol
                )
            except ValueError as error:
                assert "potential's relative error is" in str(error)
                continue
            scored.add(exponent)
            assert np.abs(computed - _exact_scores(graph, vector)).max() < 0.05

    # Links that float64 can follow are not refused at machine precision.
    if solver_tol is None:
        assert {-11, -10, -8, -6, -3} <= scored


@pytest.mark.parametrize("n_groups", [3, 4, 10])
def test_the_flow_over_each_weak_link_places_the_groups_of_a_chain(n_groups):
    # Complete groups of 20 cells. A link carries what the cells before it take up,
    # and V rises over it by that flow over its weight, far more than within a group.
    n_cells, link = 20 * n_groups, 1e-9
    dense = np.kron(np.eye(n_groups), np.ones((20, 20)) - np.eye(20))
    ends = np.arange(19, n_cells - 1, 20)
    dense[ends, ends + 1] = dense[ends + 1, ends] = link
    vector = np.zeros(n_cells)
    vector[[0, -1]] = [-1.0, 1.0]

    computed = compute_pseudotime(csr_matrix(dense), ss_vec=vector)

    degree = dense.sum(axis=1)
    taken_up = degree * (vector - degree * (degree @ vector) / (degree @ degree))
    levels = np.append(0.0, np.cumsum(-np.cumsum(taken_up)[ends] / link))
    expected = (levels - levels.min()) / np.ptp(levels)
    np.testing.assert_allclose(computed, np.repeat(expected, 20), rtol=0.0, atol=1e-3)


@pytest.mark.parametrize("sizes", [[9, 4], [5, 5, 5], [12, 8]], ids=str)
def test_a_part_that_little_flow_reaches_is_right_or_refused(sizes):
    # The source and the sink lie in the first part and balance but for a small
    # share, which is all that crosses the link to the rest.
    refused = 0
    for link in (1e-6, 1e-9, 1e-12, 1e-13, 1e-15):
        graph = _chain(sizes, link)
        degree = np.asarray(graph.sum(axis=1)).ravel()
        for share in 10.0 ** -np.arange(6, 15):
            vector = np.zeros(sum(sizes))
            vector[[0, 2]] = [-1.0, degree[0] / degree[2] * (1 + share)]
            try:
                potential = pba_potential(graph, vector)
            except ValueError as error:
                assert "potential's relative error is" in str(error)
                refused += 1
                continue
            computed = (potential - potential.min()) / np.ptp(potential)
            assert np.abs(computed - _exact_scores(graph, vector)).max() < 0.03

    assert refused >= 9


def test_a_raw_potential_across_a_weak_link_is_right_or_refused():
    # Pairs of random trees whose link is near the weakest that float64 can follow. The
    # scores are 0 and 1 beside such a link even where the potential's height is off.
    rng = np.random.default_rng(0)
    refused = 0
    for _ in range(400):
        half = int(rng.integers(4, 7))
        edges = [
            (start + int(rng.integers(cell)), start + cell)
            for start in (0, half)
            for cell in range(1, half)
        ]
        weights = np.append(
            rng.uniform(0.1, 1.0, len(edges)), 10.0 ** rng.uniform(-15.5, -12.5)
        )
        graph = _symmetric([*edges, (half - 1, half)], 2 * half, weights)
        vector = rng.permutation([-1.0, 1.0] + [0.0] * (2 * half - 2))
        try:
            potential = compute_pseudotime(
                graph, ss_vec=vector, min_max_norm_ptime=False
            )
        except ValueError as error:
            assert "potential's relative error is" in str(error)
            refused += 1
            continue
        exact = _exact_potential(graph, vector)
        mean = sum(exact) / len(exact)
        expected = np.array([float(value - mean) for value in exact])
        assert np.abs(potential - expected).max() < 0.02 * np.ptp(expected)

    assert 100 < refused < 390


@pytest.mark.parametrize("sizes", [[9, 4], [5, 5, 5], [8, 8], [12, 12]], ids=str)
def test_the_truncated_method_scores_weakly_joined_float32_parts_or_refuses_them(sizes):
    for exponent in (-30, -16, -11, -9, -7, -6):
        graph = _chain(sizes, 10.0**exponent).astype(np.float32)
        for vector in _one_source_and_sink(sizes):
            if exponent <= -16:
                with pytest.raises(ValueError, match="additional near-zero singular"):
                    compute_pseudotime(graph, ss_vec=vector, method="truncated")
                continue
            computed = compute_pseudotime(graph, ss_vec=vector, method="truncated")
            # Across links this weak, the modes left out change little.
            assert np.abs(computed - _exact_scores(graph, vector)).max() < 0.01


# Degrees summed in float32 score the first graph in the reverse order and leave the
# second without its null mode.
@pytest.mark.parametrize("sizes", [[6, 11], [7, 10]], ids=str)
@pytest.mark.parametrize("method", _METHODS)
def test_a_store_scores_weakly_joined_parts_of_its_float32_graph_in_order(
    sizes, method
):
    trajectory = _trajectory_store(_chain(sizes, 1e-7).toarray())
    store = trajectory.store
    graph = store.graph.load(trajectory.graph, symmetric=True)
    vector = next(_one_source_and_sink(sizes))
    assert graph.dtype == np.float32

    ref = store.trajectory.pseudotime(
        trajectory.graph, ss_vec=by_cell_id(store.cells, vector), method=method
    )

    np.testing.assert_allclose(
        store.trajectory.load_pseudotime(ref).values,
        _exact_scores(graph, vector),
        rtol=0.0,
        atol=1e-5,
    )


# Importing


def test_a_graph_is_checked_before_its_entries_are_summed():
    # A process of its own, since SciPy's cast of weights to another type sums the
    # entries, and follows the row pointers of such a graph outside its arrays.
    code = """
import numpy as np
from scipy.sparse import csr_matrix

from cytearc.trajectory import compute_pseudotime
from cytearc.utils import configure_output

configure_output(progress=False)


def ring(n_cells):
    i = np.arange(n_cells)
    j = (i + 1) % n_cells
    edges = (np.ones(2 * n_cells), (np.r_[i, j], np.r_[j, i]))
    return csr_matrix(edges, shape=(n_cells, n_cells))


first, second = ring(5000), ring(3000)
vector = np.zeros(8000)
vector[[0, -1]] = [-1.0, 1.0]
for dtype in (np.float32, np.int64, np.float64):
    graph = csr_matrix(
        (
            np.r_[first.data, second.data].astype(dtype),
            np.r_[first.indices, second.indices + 5000],
            # The second graph's row pointers lack the first one's entries.
            np.r_[first.indptr, second.indptr[1:]],
        ),
        shape=(8000, 8000),
    )
    try:
        compute_pseudotime(graph, ss_vec=vector)
    except ValueError as error:
        print(error)
"""
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True
    )

    assert result.returncode == 0, result.stderr
    assert result.stdout.splitlines() == ["graph has invalid CSR structure"] * 3


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.int64])
def test_a_negative_weight_is_refused_also_beside_a_larger_one(dtype):
    # The edge between cells 0 and 1 has two entries in each direction, 2 and -1.
    rows = np.array([0, 1, 1, 2, 2, 3, 3, 4, 0, 1])
    columns = np.array([1, 0, 2, 1, 3, 2, 4, 3, 1, 0])
    weights = np.array([2, 2, 2, 2, 2, 2, 2, 2, -1, -1], dtype=dtype)
    order = np.lexsort((columns, rows))
    pointers = np.append(0, np.cumsum(np.bincount(rows)))
    graph = csr_matrix((weights[order], columns[order], pointers), shape=(5, 5))

    with pytest.raises(ValueError, match="Graph weights must be non-negative"):
        compute_pseudotime(graph, ss_vec=[-1.0, 0, 0, 0, 1.0])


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
