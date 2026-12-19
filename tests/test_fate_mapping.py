import tracemalloc
from dataclasses import dataclass
from typing import Any

import numpy as np
import pytest
from scipy.sparse import block_diag, csr_matrix, diags

from cytearc.datastore.graph_datastore import GraphDataStore
from cytearc.metadata import MetaData
from cytearc.storage.artifacts import ArtifactRef, artifact_group, list_artifacts
from cytearc.storage.selections import (
    resolve_metadata_snapshot,
    resolve_stored_selection_artifact,
)
from cytearc.trajectory.curves import lineage_ranks
from cytearc.trajectory.fate import (
    _make_transition,
    _normalize_pseudotime,
    compute_fate_probabilities,
    fate_mapping_bytes,
    fate_solver_bytes,
    graph_of_components,
    mapped_cells_graph,
    solve_fates,
)
from cytearc.trajectory.results import FateMappingResult
from cytearc.utils.logging import collect_warnings

from .test_graph_coverage import _memory_graph_store
from .test_graph_feature_projection import _native_chain
from tests.storage_helpers import by_cell_id
from tests.memory_helpers import held_within_charge, traced_reruns


def _y_graph() -> tuple[csr_matrix, np.ndarray, np.ndarray]:
    adjacency = np.zeros((5, 5), dtype=np.float64)
    for first, second in ((0, 1), (1, 2), (0, 3), (3, 4)):
        adjacency[first, second] = adjacency[second, first] = 1.0
    pseudotime = np.array([0.0, 0.5, 1.0, 0.5, 1.0])
    labels = np.array(["root", "a-mid", "A", "b-mid", "B"])
    return csr_matrix(adjacency), pseudotime, labels


def _biased_transition_reference(
    graph: csr_matrix,
    pseudotime: np.ndarray,
    beta: float,
) -> csr_matrix:
    """Row-normalize a graph after biasing its backward edges, edge by edge.

    An edge from a later to an earlier cell keeps ``2 / (1 + exp(beta * d))``
    of its weight, where ``d`` is the drop in min-max scaled pseudotime.
    Self-loops are dropped.
    """
    edges = graph.tocoo()
    keep = edges.row != edges.col
    rows, cols = edges.row[keep], edges.col[keep]
    values = np.asarray(pseudotime, dtype=np.float64)
    scaled = (values - values.min()) / (values.max() - values.min())
    drop = scaled[rows] - scaled[cols]
    weights = np.asarray(edges.data[keep], dtype=np.float64) * np.where(
        drop > 0, 2.0 / (1.0 + np.exp(beta * drop)), 1.0
    )
    biased = csr_matrix((weights, (rows, cols)), shape=graph.shape)
    biased.sum_duplicates()
    return csr_matrix(diags(1.0 / np.asarray(biased.sum(axis=1)).ravel()) @ biased)


def _direct_fate_reference(
    graph: csr_matrix,
    pseudotime: np.ndarray,
    labels: np.ndarray,
    sinks: list[str],
    beta: float = 10.0,
) -> np.ndarray:
    """Solve the fate Dirichlet system directly on the transient cells."""
    from scipy.sparse import identity
    from scipy.sparse.linalg import spsolve

    absorbing = np.isin(labels, sinks)
    transition = _biased_transition_reference(graph, pseudotime, beta)
    transient = np.flatnonzero(~absorbing)
    system = (
        identity(transient.size, format="csc")
        - transition[transient][:, transient].tocsc()
    )
    to_sinks = transition[transient][:, np.flatnonzero(absorbing)]
    probabilities = np.zeros((graph.shape[0], len(sinks)), dtype=np.float64)
    for column, sink in enumerate(sinks):
        boundary = np.asarray(labels[absorbing] == sink, dtype=np.float64)
        probabilities[transient, column] = spsolve(system, to_sinks @ boundary)
        probabilities[absorbing, column] = boundary
    return probabilities


def test_soft_transition_preserves_support_and_normalizes_rows():
    graph, pseudotime, _ = _y_graph()
    graph.setdiag(2.0)
    expected_support = graph.toarray() > 0
    np.fill_diagonal(expected_support, False)
    # The middle cell of each branch keeps its forward edge and 2 / (1 + e^5)
    # of its backward one; the root has only forward edges.
    backward = 2.0 / (1.0 + np.exp(5.0))
    expected_middle = np.array([backward, 1.0]) / (1.0 + backward)

    transition = _make_transition(
        graph.copy(),
        _normalize_pseudotime(pseudotime),
        np.zeros(graph.shape[0], dtype=bool),
        beta=10.0,
    )

    np.testing.assert_array_equal(transition.toarray() > 0, expected_support)
    assert transition.dtype == np.float64
    np.testing.assert_allclose(
        transition.toarray(),
        _biased_transition_reference(graph, pseudotime, 10.0).toarray(),
        rtol=1e-12,
        atol=0.0,
    )
    np.testing.assert_allclose(transition[1, [0, 2]].toarray()[0], expected_middle)
    np.testing.assert_allclose(transition[3, [0, 4]].toarray()[0], expected_middle)
    np.testing.assert_allclose(transition[0, [1, 3]].toarray()[0], [0.5, 0.5])
    # A branch tip has one neighbor, so its only edge keeps all of its weight.
    np.testing.assert_array_equal(
        transition[[2, 4]].toarray(),
        [[0.0, 1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0, 0.0]],
    )


def test_soft_transition_is_affine_invariant_and_beta_zero_is_unbiased():
    graph, pseudotime, _ = _y_graph()
    transformed = (pseudotime * 23.0) - 7.0

    first = _make_transition(
        graph.copy(),
        _normalize_pseudotime(pseudotime),
        np.zeros(graph.shape[0], dtype=bool),
        beta=10.0,
    )
    second = _make_transition(
        graph.copy(),
        _normalize_pseudotime(transformed),
        np.zeros(graph.shape[0], dtype=bool),
        beta=10.0,
    )
    unbiased = _make_transition(
        graph.copy(),
        _normalize_pseudotime(pseudotime),
        np.zeros(graph.shape[0], dtype=bool),
        beta=0.0,
    )
    expected_unbiased = graph.toarray()
    expected_unbiased /= expected_unbiased.sum(axis=1, keepdims=True)

    np.testing.assert_allclose(first.toarray(), second.toarray())
    np.testing.assert_allclose(unbiased.toarray(), expected_unbiased)


def test_soft_transition_preserves_extreme_penalty_ratios():
    adjacency = np.zeros((3, 3), dtype=np.float64)
    adjacency[0, 1] = adjacency[1, 0] = 1.0
    adjacency[0, 2] = adjacency[2, 0] = 1.0

    transition = _make_transition(
        csr_matrix(adjacency),
        np.array([1.0, 0.2, 0.0]),
        np.zeros(3, dtype=bool),
        beta=1000.0,
    )

    # Both edges of cell 0 point backward, by 0.8 and 1.0. Their biased
    # weights, 2 / (1 + e^800) and 2 / (1 + e^1000), underflow in linear space,
    # but their ratio is e^-200, which the normalized row must keep.
    ratio = np.exp(-200.0)
    np.testing.assert_allclose(
        transition[0, [1, 2]].toarray()[0],
        [1.0 / (1.0 + ratio), ratio / (1.0 + ratio)],
        rtol=1e-12,
        atol=0.0,
    )
    np.testing.assert_array_equal(transition[[1, 2], 0].toarray().ravel(), [1.0, 1.0])
    np.testing.assert_allclose(np.asarray(transition.sum(axis=1)).ravel(), 1.0)


def test_soft_transition_normalizes_maximum_finite_weights():
    adjacency = np.full((3, 3), np.finfo(np.float64).max)
    np.fill_diagonal(adjacency, 0.0)

    transition = _make_transition(
        csr_matrix(adjacency),
        np.array([0.0, 0.5, 1.0]),
        np.zeros(3, dtype=bool),
        beta=0.0,
    )

    assert np.isfinite(transition.data).all()
    np.testing.assert_allclose(transition.toarray().sum(axis=1), 1.0)
    np.testing.assert_allclose(transition.data, 0.5)


def test_pseudotime_normalization_handles_extreme_finite_values():
    normalized = _normalize_pseudotime(np.array([-1e308, 0.0, 1e308], dtype=np.float64))

    np.testing.assert_allclose(normalized, [0.0, 0.5, 1.0])


def _probabilities(
    graph: csr_matrix,
    pseudotime: np.ndarray,
    labels: np.ndarray,
    sinks: list[str],
) -> np.ndarray:
    return compute_fate_probabilities(
        graph, pseudotime=pseudotime, sink_labels=labels, sinks=sinks
    )


def test_single_sink_assigns_probability_one_without_solver(
    monkeypatch: pytest.MonkeyPatch,
):
    from cytearc.trajectory import fate as fate_module

    graph, pseudotime, labels = _y_graph()
    monkeypatch.setattr(
        fate_module,
        "gmres",
        lambda *_args, **_kwargs: pytest.fail("GMRES must not run for one sink"),
    )

    probabilities = _probabilities(graph, pseudotime, labels, ["A"])

    np.testing.assert_array_equal(probabilities, np.ones((graph.shape[0], 1)))


def test_two_sink_branch_matches_direct_dirichlet_reference():
    graph, pseudotime, labels = _y_graph()
    expected = _direct_fate_reference(graph, pseudotime, labels, ["A", "B"])

    probabilities = _probabilities(graph, pseudotime, labels, ["A", "B"])

    assert probabilities.dtype == np.float32
    np.testing.assert_allclose(probabilities, expected, rtol=1e-5, atol=1e-7)
    np.testing.assert_array_equal(probabilities[2], [1.0, 0.0])
    np.testing.assert_array_equal(probabilities[4], [0.0, 1.0])
    np.testing.assert_allclose(probabilities.sum(axis=1), 1.0)


def test_three_sink_branch_matches_direct_dirichlet_reference():
    adjacency = np.zeros((7, 7), dtype=np.float64)
    for first, second in ((0, 1), (1, 2), (0, 3), (3, 4), (0, 5), (5, 6)):
        adjacency[first, second] = adjacency[second, first] = 1.0
    graph = csr_matrix(adjacency)
    pseudotime = np.array([0.0, 0.5, 1.0, 0.5, 1.0, 0.5, 1.0])
    labels = np.array(["root", "a-mid", "A", "b-mid", "B", "c-mid", "C"])
    sinks = ["A", "B", "C"]
    expected = _direct_fate_reference(graph, pseudotime, labels, sinks)

    probabilities = _probabilities(graph, pseudotime, labels, sinks)

    np.testing.assert_allclose(probabilities, expected, rtol=1e-5, atol=1e-7)
    np.testing.assert_allclose(probabilities.sum(axis=1), 1.0)


def test_components_without_a_sink_get_nan_and_the_others_their_probabilities():
    adjacency = np.zeros((8, 8), dtype=np.float64)
    for first, second in ((0, 1), (1, 2), (3, 4), (4, 5), (6, 7)):
        adjacency[first, second] = adjacency[second, first] = 1.0
    pseudotime = np.array([0.0, 0.5, 1.0, 0.0, 0.5, 1.0, 0.2, 0.8])
    labels = np.array(["root", "mid", "A", "root", "mid", "B", "other", "other"])

    probabilities = _probabilities(
        csr_matrix(adjacency), pseudotime, labels, ["A", "B"]
    )

    np.testing.assert_allclose(probabilities[:3], [[1.0, 0.0]] * 3, atol=1e-7)
    np.testing.assert_allclose(probabilities[3:6], [[0.0, 1.0]] * 3, atol=1e-7)
    assert np.isnan(probabilities[6:]).all()


def _branching_path(
    trunk: int, arms: dict[str, int]
) -> tuple[csr_matrix, np.ndarray, np.ndarray]:
    """Build a path of ``trunk`` cells that splits into one arm per sink label.

    The pseudotime counts the steps from the first cell, and the last ten
    cells of each arm hold its sink label.
    """
    edges = [(cell, cell + 1) for cell in range(trunk - 1)]
    pseudotime = list(range(trunk))
    labels = ["trunk"] * trunk
    for label, length in arms.items():
        start = len(pseudotime)
        edges.append((trunk - 1, start))
        edges += [(start + step, start + step + 1) for step in range(length - 1)]
        pseudotime += [trunk + step for step in range(length)]
        labels += ["arm"] * (length - 10) + [label] * 10
    rows, cols = np.array(edges).T
    n_cells = len(pseudotime)
    graph = csr_matrix((np.ones(len(edges)), (rows, cols)), shape=(n_cells, n_cells))
    return (
        (graph + graph.T).tocsr(),
        np.array(pseudotime, dtype=float),
        np.array(labels),
    )


def _disconnected(
    *parts: tuple[csr_matrix, np.ndarray, np.ndarray],
) -> tuple[csr_matrix, np.ndarray, np.ndarray, np.ndarray]:
    """Join graphs without an edge between them, and number each cell's graph."""
    graphs, pseudotimes, labels = zip(*parts, strict=True)
    component = np.concatenate(
        [np.full(graph.shape[0], number) for number, graph in enumerate(graphs)]
    )
    return (
        block_diag(graphs, format="csr"),
        np.concatenate(pseudotimes),
        np.concatenate(labels),
        component,
    )


@pytest.mark.parametrize("sinks", [["A", "B", "C"], ["C", "B", "A"]])
def test_a_cell_gets_no_probability_for_sinks_outside_its_component(
    sinks: list[str],
) -> None:
    # Three trajectories that share no edge: the first ends in sinks A and B,
    # the second in B and C, and the third, a path, in A alone. A walk never
    # leaves its component, so a cell reaches only the sinks of its own,
    # also where the last sink, which takes one minus the solved columns, is
    # not among them.
    graph, pseudotime, labels, component = _disconnected(
        _branching_path(200, {"A": 100, "B": 100}),
        _branching_path(150, {"B": 60, "C": 120}),
        _branching_path(80, {"A": 120}),
    )
    held = np.array([[sink in part for sink in sinks] for part in ("AB", "BC", "A")])
    reaches = held[component]

    probabilities = _probabilities(graph, pseudotime, labels, sinks)

    np.testing.assert_array_equal(probabilities[~reaches], 0.0)
    # The path's cells reach A alone, so their probability of A is one.
    path = component == 2
    np.testing.assert_array_equal(
        probabilities[path], np.tile(held[2], (int(path.sum()), 1))
    )
    np.testing.assert_allclose(
        probabilities,
        _direct_fate_reference(graph, pseudotime, labels, sinks),
        rtol=0.0,
        atol=1e-5,
    )
    np.testing.assert_allclose(
        probabilities.sum(axis=1, dtype=np.float64), 1.0, rtol=0.0, atol=1e-6
    )
    # A cell without weight has no rank along a lineage, so no cell is placed
    # on a lineage whose sink it cannot reach.
    ranks = lineage_ranks(pseudotime, probabilities.astype(np.float64))
    assert not np.isfinite(ranks[~reaches]).any()
    assert np.isfinite(ranks[reaches & (probabilities > 0)]).all()


def test_a_solved_sink_outside_a_component_gets_no_probability_there(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from cytearc.trajectory import fate as fate_module

    # The first trajectory, cells 0 to 49, ends in A and B, and the second, a
    # path, in C alone. A is solved, not the last sink, so a solve that
    # leaves 1e-7 of A at cell 55 of the second, within every tolerance,
    # must still give that cell no probability of A.
    graph, pseudotime, labels, component = _disconnected(
        _branching_path(20, {"A": 15, "B": 15}),
        _branching_path(20, {"C": 15}),
    )
    # The solver takes the cells by their pseudotime, and solves for the steps of the
    # walk before it solves for A.
    place = int(np.flatnonzero(np.argsort(pseudotime, kind="stable") == 55)[0])
    solve, solved = fate_module._AbsorbedWalk.solve, []

    def leaking(*arguments: Any) -> Any:
        solution, excess, iterations = solve(*arguments)
        solved.append(solution)
        if len(solved) == 2:
            assert abs(solution[place]) < 1e-9
            solution[place] = 1e-7
        return solution, excess, iterations

    monkeypatch.setattr(fate_module._AbsorbedWalk, "solve", leaking)
    probabilities = _probabilities(graph, pseudotime, labels, ["A", "B", "C"])

    second = component == 1
    assert second[55] and len(solved) == 3
    np.testing.assert_array_equal(
        probabilities[second], np.tile([0.0, 0.0, 1.0], (int(second.sum()), 1))
    )


def test_weights_that_overflow_float64_are_rejected():
    if np.finfo(np.longdouble).max <= np.finfo(np.float64).max:
        pytest.skip("long double does not exceed float64 on this platform")
    graph, pseudotime, labels = _y_graph()
    graph = graph.astype(np.longdouble)
    graph.data[0] = np.finfo(np.longdouble).max

    with np.errstate(over="ignore"):
        with pytest.raises(ValueError, match="must be finite"):
            _probabilities(graph, pseudotime, labels, ["A", "B"])


@dataclass(frozen=True)
class _ScoredStore:
    store: Any
    graph: ArtifactRef
    pseudotime: ArtifactRef
    labels: ArtifactRef
    label_values: np.ndarray


def _scored_y_store(*, include_disconnected_cells: bool = False) -> _ScoredStore:
    """Store the Y graph, a pseudotime scored on it, and its cell labels.

    With ``include_disconnected_cells`` a separate two-cell component joins
    the graph; the pseudotime keeps only the Y, so those cells stay unscored.
    """
    graph, _, label_values = _y_graph()
    source_sink = np.array([-1.0, 0.0, 0.6, 0.0, 0.4])
    if include_disconnected_cells:
        graph = block_diag((graph, csr_matrix([[0.0, 1.0], [1.0, 0.0]])))
        label_values = np.concatenate((label_values, ["other", "other"]))
        source_sink = np.concatenate((source_sink, [0.0, 0.0]))
    store = _memory_graph_store()
    cells = store.z.create_group("cellData")
    cell_ids = np.array([f"c{i}" for i in range(graph.shape[0])])
    cells.create_array("ids", data=cell_ids)
    cells.create_array("I", data=np.ones(len(cell_ids), dtype=bool))
    store.cells = MetaData(cells)
    selection = resolve_stored_selection_artifact(
        store.zw,
        table_path="cellData",
        id_column="ids",
        source_column="I",
        scope="datastore",
        kind="cell_selection",
        operation="test_selection",
        parameters={},
        inputs={},
    )
    graph_ref, _, _ = _native_chain(store.zw, "RNA", cell_selection=selection)
    graph_group = artifact_group(store.zw, graph_ref)
    edges = np.column_stack(graph.nonzero()).astype(np.uint64)
    graph_group.create_array("edges", data=edges)
    graph_group.create_array("weights", data=np.full(len(edges), 0.5))
    graph_group.attrs.update({"n_cells": len(cell_ids), "n_neighbors": 2})
    pseudotime = store.trajectory.pseudotime(
        graph_ref, ss_vec=by_cell_id(store.cells, source_sink)
    )
    labels = resolve_metadata_snapshot(
        store.zw,
        values=label_values,
        row_ids=cell_ids,
        operation="test_labels",
        parameters={},
        inputs={"cell_selection": selection},
        source_columns=["label"],
    )
    return _ScoredStore(
        store=store,
        graph=graph_ref,
        pseudotime=pseudotime,
        labels=labels,
        label_values=label_values,
    )


def _fate_maps(store: Any) -> list[ArtifactRef]:
    return list_artifacts(store.zw, scope="assay", assay="RNA", kind="fate_map")


def _cell_metadata(store: Any) -> dict[str, np.ndarray]:
    table = store.zw["cellData"]
    return {name: np.asarray(table[name][:]).copy() for name in table.array_keys()}


def _assert_cell_metadata_unchanged(store: Any, before: dict[str, np.ndarray]):
    after = _cell_metadata(store)
    assert set(after) == set(before)
    for name, expected in before.items():
        np.testing.assert_array_equal(after[name], expected)


@pytest.mark.parametrize(
    "include_disconnected_cells", [False, True], ids=["all-cells", "largest-component"]
)
def test_datastore_fate_mapping_is_reproducible_and_keeps_the_graph(
    include_disconnected_cells: bool,
):
    scored_store = _scored_y_store(
        include_disconnected_cells=include_disconnected_cells
    )
    store = scored_store.store
    pseudotime = scored_store.pseudotime
    labels = scored_store.labels
    label_values = scored_store.label_values

    original_graph = store.graph.load(
        scored_store.graph, symmetric=True, upper_only=False
    )
    results = {}
    for beta in (10.0, 5.0):
        ref = store.trajectory.fate(pseudotime, labels, sinks=["A", "B"], beta=beta)
        results[beta] = store.trajectory.load_fate(ref)
    assert (
        store.trajectory.fate(pseudotime, labels, sinks=["A", "B"], beta=5.0)
        == results[5.0].ref
    )
    # The solve biases its own copy of the graph, never the stored edges.
    reloaded_graph = store.graph.load(
        scored_store.graph, symmetric=True, upper_only=False
    )
    np.testing.assert_array_equal(reloaded_graph.data, original_graph.data)
    np.testing.assert_array_equal(reloaded_graph.indices, original_graph.indices)
    np.testing.assert_array_equal(reloaded_graph.indptr, original_graph.indptr)

    scored = store.trajectory.load_pseudotime(pseudotime)
    retained = np.flatnonzero(scored.valid)
    np.testing.assert_array_equal(retained, np.arange(5))
    for beta, result in results.items():
        fresh = store.trajectory.fate(
            pseudotime, labels, sinks=["A", "B"], beta=beta, invalidate_cache=True
        )
        fresh_result = store.trajectory.load_fate(fresh)
        np.testing.assert_array_equal(result.valid, np.arange(len(label_values)) < 5)
        np.testing.assert_array_equal(result.valid, fresh_result.valid)
        np.testing.assert_array_equal(result.values, fresh_result.values)
        # The stored probabilities solve the Dirichlet system on the scored
        # cells of the stored graph, with the stored pseudotime.
        np.testing.assert_allclose(
            result.values[retained],
            _direct_fate_reference(
                original_graph[retained][:, retained].tocsr(),
                scored.values[retained],
                label_values[retained],
                ["A", "B"],
                beta,
            ),
            rtol=0.0,
            atol=1e-6,
        )
        assert np.isnan(result.values[~result.valid]).all()
    # A weaker backward penalty sends the branch middles back more often.
    assert not np.allclose(results[10.0].values[:5], results[5.0].values[:5])


def test_datastore_fate_mapping_returns_an_artifact_without_metadata_writes():
    scored_store = _scored_y_store(include_disconnected_cells=True)
    store = scored_store.store
    metadata_before = _cell_metadata(store)

    ref = store.trajectory.fate(
        scored_store.pseudotime,
        scored_store.labels,
        sinks=["A"],
    )
    result = store.trajectory.load_fate(ref)

    assert isinstance(ref, ArtifactRef)
    assert isinstance(result, FateMappingResult)
    assert result.ref == ref
    assert result.graph == scored_store.graph
    assert result.pseudotime == scored_store.pseudotime
    assert result.sink_labels_artifact == scored_store.labels
    assert result.sink_labels == ("A",)
    # One sink absorbs every walk of its component, so each fate-mapped cell
    # has probability one; the unscored component keeps NaN.
    np.testing.assert_array_equal(result.valid, np.arange(7) < 5)
    np.testing.assert_array_equal(result.values[:5], np.ones((5, 1)))
    assert np.isnan(result.values[5:]).all()
    assert _fate_maps(store) == [ref]
    _assert_cell_metadata_unchanged(store, metadata_before)


def test_datastore_fate_names_sinks_outside_the_scored_cells():
    from cytearc.trajectory import SourceSinkLabelsError

    scored_store = _scored_y_store(include_disconnected_cells=True)
    store = scored_store.store

    # "other" labels only the two cells that the pseudotime left unscored.
    with pytest.raises(SourceSinkLabelsError) as raised:
        store.trajectory.fate(
            scored_store.pseudotime, scored_store.labels, sinks=["A", "other"]
        )
    error = raised.value
    assert (error.missing_sources, error.missing_sinks) == ((), ("other",))
    assert (error.missing_from, error.component_sizes) == ("scored component", (5, 2))
    assert str(error).startswith(
        "Sink labels were not found in the cells that the pseudotime scored: ['other']"
    )

    with pytest.raises(ValueError, match="not found in the selected cells") as raised:
        store.trajectory.fate(
            scored_store.pseudotime, scored_store.labels, sinks=["A", "Z"]
        )
    assert isinstance(raised.value, SourceSinkLabelsError)
    assert raised.value.missing_sinks == ("Z",)
    assert (raised.value.missing_from, raised.value.component_sizes) == (
        "labels",
        None,
    )
    assert _fate_maps(store) == []


def test_datastore_fate_mapping_leaves_no_component_without_a_sink_out():
    # The pseudotime scores one connected component of the graph, and the
    # fate map's sinks lie in it, so the solve leaves no component out and
    # gives no warning of one, whether it computes the map or reuses it.
    scored_store = _scored_y_store(include_disconnected_cells=True)
    store = scored_store.store
    refs = []
    for _ in range(2):
        with collect_warnings() as messages:
            refs.append(
                store.trajectory.fate(
                    scored_store.pseudotime, scored_store.labels, sinks=["A", "B"]
                )
            )
        assert messages == []
    assert refs[1] == refs[0]
    # The other component's two cells were never scored.
    np.testing.assert_array_equal(
        store.trajectory.load_fate(refs[0]).valid,
        store.trajectory.load_pseudotime(scored_store.pseudotime).valid,
    )


@pytest.mark.parametrize(
    ("sinks", "error", "message"),
    [
        (None, ValueError, "sinks must be provided"),
        ([], ValueError, "At least one sink label must be provided"),
        (("A",), TypeError, "sinks must be a list"),
    ],
)
def test_datastore_rejects_invalid_sink_container_before_loading_graph(
    sinks: Any,
    error: type[Exception],
    message: str,
):
    ref = ArtifactRef(
        scope="assay",
        assay="RNA",
        kind="pseudotime",
        artifact_id="f" * 64,
    )

    # The bare object has no store, so any graph or label read would fail
    # with an AttributeError instead of the argument error.
    with pytest.raises(error, match=message):
        GraphDataStore._trajectory_fate(
            object(),
            ref,
            ref,
            sinks=sinks,
        )


def test_failed_solver_writes_no_metadata(monkeypatch: pytest.MonkeyPatch):
    from cytearc.datastore._operations import trajectory as trajectory_operations

    scored_store = _scored_y_store()
    store = scored_store.store
    metadata_before = _cell_metadata(store)

    def fail(*_args: Any, **_kwargs: Any):
        raise RuntimeError("forced non-convergence")

    monkeypatch.setattr(
        trajectory_operations,
        "_solve_fates_impl",
        fail,
    )
    with pytest.raises(RuntimeError, match="forced non-convergence"):
        store.trajectory.fate(
            scored_store.pseudotime,
            scored_store.labels,
            sinks=["A", "B"],
        )

    assert _fate_maps(store) == []
    _assert_cell_metadata_unchanged(store, metadata_before)


def test_fate_mapping_loads_graph_once_and_not_on_reuse(
    monkeypatch: pytest.MonkeyPatch,
):
    scored_store = _scored_y_store()
    store = scored_store.store
    original_load = store._store_to_sparse
    loaded: list[str] = []

    def counted_load(location: str, *args: Any, **kwargs: Any):
        loaded.append(location)
        return original_load(location, *args, **kwargs)

    monkeypatch.setattr(store, "_store_to_sparse", counted_load)
    arguments = (scored_store.pseudotime, scored_store.labels)
    computed = store.trajectory.fate(*arguments, sinks=["A", "B"])
    # Validating the pseudotime loads its graph once and the solve reuses it.
    assert len(loaded) == 1

    loaded.clear()
    reused = store.trajectory.fate(*arguments, sinks=["A", "B"])
    # Reuse only validates the pseudotime; the fate solve loads nothing more.
    assert reused == computed
    assert len(loaded) == 1

    monkeypatch.setattr(store, "_store_to_sparse", original_load)
    result = store.trajectory.load_fate(reused)
    np.testing.assert_allclose(result.values.sum(axis=1), 1.0, atol=1e-6)


def test_a_stored_map_is_solved_with_the_settings_of_its_call(
    monkeypatch: pytest.MonkeyPatch,
):
    from cytearc.datastore._operations import trajectory as trajectory_operations

    scored_store = _scored_y_store()
    solve, given = trajectory_operations._solve_fates_impl, []

    def watched(*arguments: Any, **settings: Any) -> np.ndarray:
        given.append(settings)
        return solve(*arguments, **settings)

    monkeypatch.setattr(trajectory_operations, "_solve_fates_impl", watched)
    settings = {"beta": 3.5, "solver_tol": 1e-4, "max_iterations": 77}
    ref = scored_store.store.trajectory.fate(
        scored_store.pseudotime, scored_store.labels, sinks=["A", "B"], **settings
    )

    assert given == [settings]
    recorded = scored_store.store.artifacts.inspect(ref).parameters
    assert recorded == {"sinks": ["A", "B"], **settings}


def test_fate_maps_of_earlier_releases_are_computed_anew():
    scored_store = _scored_y_store()
    store = scored_store.store

    def fate(sinks: list[str], **options: Any) -> ArtifactRef:
        return store.trajectory.fate(
            scored_store.pseudotime, scored_store.labels, sinks=sinks, **options
        )

    saved = fate(["A", "B"])
    assert store.artifacts.inspect(saved).revision == 2
    # Releases before 1.6.0 recorded no revision of a fate map.
    group = artifact_group(store.zw, saved)
    provenance = dict(group.attrs["provenance"])
    assert provenance.pop("revision") == 2
    group.attrs["provenance"] = provenance

    anew = fate(["A", "B"])

    assert anew != saved and fate(["A", "B"]) == anew
    earlier = store.artifacts.inspect(saved)
    assert (earlier.revision, earlier.current_revision) == (1, 2)
    assert "No probability is off by more than solver_tol" in (
        earlier.superseded_by[0].change
    )
    # The superseded map still loads. One sink takes every walk, so a map of one
    # records no revision, and those that earlier releases saved are still used.
    np.testing.assert_allclose(
        store.trajectory.load_fate(saved).values,
        store.trajectory.load_fate(anew).values,
    )
    single = store.artifacts.inspect(fate(["A"]))
    assert (single.revision, single.is_current) == (1, True)


@pytest.mark.parametrize(
    ("parameters", "expected"),
    [
        ({"sinks": ["A", "B"], "solver_tol": 1e-6}, 2),
        ({"sinks": [1, 2, 3]}, 2),
        ({"sinks": ["AB"]}, 1),
        # A record of another release may lack the sinks, or hold any value.
        ({}, 2),
        ({"sinks": "A"}, 2),
        ({"sinks": None}, 2),
    ],
)
def test_the_fate_revision_applies_to_maps_of_two_sinks_or_more(
    parameters: dict[str, Any], expected: int
):
    from cytearc.storage.operation_revisions import effective_revision

    assert effective_revision("run_fate_mapping", "fate_map", parameters, {}) == (
        expected
    )


def _ring_sinks_with_chain(
    ring_size: int,
    chain_length: int,
) -> tuple[csr_matrix, np.ndarray, np.ndarray]:
    rows: list[int] = []
    cols: list[int] = []

    def link(first: int, second: int) -> None:
        rows.extend((first, second))
        cols.extend((second, first))

    for offset in (0, ring_size):
        for cell in range(ring_size):
            for step in range(1, 4):
                link(offset + cell, offset + (cell + step) % ring_size)
    chain_start = 2 * ring_size
    for cell in range(chain_length - 1):
        link(chain_start + cell, chain_start + cell + 1)
    link(chain_start, 0)
    link(chain_start + chain_length - 1, ring_size)
    n_cells = 2 * ring_size + chain_length
    graph = csr_matrix(
        (np.ones(len(rows)), (rows, cols)),
        shape=(n_cells, n_cells),
    )
    labels = np.array(
        ["A"] * ring_size + ["B"] * ring_size + ["chain"] * chain_length,
        dtype=object,
    )
    middle = (chain_length - 1) / 2
    distance = np.abs(np.arange(chain_length) - middle) / middle
    pseudotime = np.concatenate([np.ones(2 * ring_size), 0.9 * distance])
    return graph, pseudotime, labels


def test_large_sink_groups_do_not_loosen_solver_stopping():
    # A GMRES tolerance relative to the boundary norm grows with the square
    # root of the sink size, so these 2000-cell sinks once stopped the solve
    # before the chain met the residual limit.
    graph, pseudotime, labels = _ring_sinks_with_chain(2000, 30)

    probabilities = _probabilities(graph, pseudotime, labels, ["A", "B"])

    expected = _direct_fate_reference(graph, pseudotime, labels, ["A", "B"])
    np.testing.assert_allclose(probabilities, expected, rtol=0.0, atol=1e-6)
    chain = probabilities[labels == "chain", 0]
    assert np.all(np.diff(chain) < 0)
    assert chain[0] > 0.99 and chain[-1] < 0.01


def _elongated_y_graph(
    n_cells: int,
    *,
    k: int = 10,
    seed: int = 0,
) -> tuple[csr_matrix, np.ndarray, np.ndarray]:
    from scipy.spatial import cKDTree

    rng = np.random.default_rng(seed)
    n_branch = n_cells // 3
    n_stem = n_cells - 2 * n_branch
    stem = np.column_stack([np.sort(rng.uniform(0, 1, n_stem)), np.zeros(n_stem)])
    up = np.array([np.cos(np.pi / 6), np.sin(np.pi / 6)])
    down = up * np.array([1.0, -1.0])
    branch_a = np.array([1.0, 0.0]) + np.sort(rng.uniform(0, 1, n_branch))[:, None] * up
    branch_b = (
        np.array([1.0, 0.0]) + np.sort(rng.uniform(0, 1, n_branch))[:, None] * down
    )
    points = np.vstack([stem, branch_a, branch_b])
    points += rng.normal(scale=0.02, size=points.shape)
    # Pseudotime is the arc position of each noisy point, so it is smooth on
    # the neighborhood graph as a scored pseudotime would be.
    pseudotime = np.concatenate(
        [
            points[:n_stem, 0],
            1.0 + (points[n_stem : n_stem + n_branch] - [1.0, 0.0]) @ up,
            1.0 + (points[n_stem + n_branch :] - [1.0, 0.0]) @ down,
        ]
    )
    labels = np.full(n_cells, "other", dtype=object)
    labels[:n_stem] = "stem"
    labels[n_stem : n_stem + n_branch] = "a"
    labels[n_stem + n_branch :] = "b"
    tips = pseudotime > 1.97
    labels[tips & (labels == "a")] = "A"
    labels[tips & (labels == "b")] = "B"
    distances, neighbors = cKDTree(points).query(points, k=k + 1)
    rows = np.repeat(np.arange(n_cells), k)
    weights = np.exp(-distances[:, 1:].ravel() / distances[:, 1:].mean())
    graph = csr_matrix(
        (weights, (rows, neighbors[:, 1:].ravel())),
        shape=(n_cells, n_cells),
    )
    return graph.maximum(graph.T).tocsr(), pseudotime, labels


@pytest.mark.slow
def test_elongated_trajectory_converges_with_default_iterations():
    graph, pseudotime, labels = _elongated_y_graph(9000)

    probabilities = _probabilities(graph, pseudotime, labels, ["A", "B"])

    expected = _direct_fate_reference(graph, pseudotime, labels, ["A", "B"])
    np.testing.assert_allclose(probabilities, expected, rtol=0.0, atol=1e-6)
    root = pseudotime < 0.05
    assert 0.4 < probabilities[root, 0].mean() < 0.6
    assert probabilities[labels == "a", 0].mean() > 0.7
    assert probabilities[labels == "b", 0].mean() < 0.3


def test_fate_mapping_checks_solver_memory_before_solving(
    monkeypatch: pytest.MonkeyPatch,
):
    from cytearc.datastore._operations import trajectory as trajectory_operations

    scored_store = _scored_y_store()
    store = scored_store.store
    arguments = (scored_store.pseudotime, scored_store.labels)

    def forbidden(*_args: Any, **_kwargs: Any):
        raise AssertionError("the solve must not start")

    # Two sinks on the five-cell Y graph, with eight directed edges, need 32 bytes an
    # edge, for the walk's float64 weight and twice an entry of 12, and 364 a cell, for
    # two float32 probabilities, 38 float64 vectors and 52 of the pieces. The chances
    # between all five cells take 8 bytes, twice: 256 + 1820 + 400 = 2476. Beside them
    # the call holds the graph of its mapped cells, eight float64 weights with int32
    # indices and six int32 row pointers, 120 bytes, and 64 bytes for each of the 5
    # cells: 120 + 320 + 2476 = 2916.
    monkeypatch.setattr(store, "memoryBytes", 2915)
    monkeypatch.setattr(trajectory_operations, "_solve_fates_impl", forbidden)
    with pytest.raises(MemoryError, match="Fate mapping needs about 2916 bytes"):
        store.trajectory.fate(*arguments, sinks=["A", "B"])
    assert _fate_maps(store) == []

    monkeypatch.undo()
    monkeypatch.setattr(store, "memoryBytes", 2916)
    ref = store.trajectory.fate(*arguments, sinks=["A", "B"])
    assert store.trajectory.load_fate(ref).valid.all()


def test_fate_mapping_bytes_count_the_graph_the_cells_and_the_solve() -> None:
    # 20,000 cells with a graph of 100,000 entries, 880,004 bytes, and 2 sinks: 8 + 24
    # bytes an entry, 8 + 304 + 52 a cell and 16 for each two of the 500 cells of the
    # last walk, beside the graph and 64 bytes a cell.
    assert fate_mapping_bytes(20_000, 880_004, 100_000, 2) == (
        880_004 + 64 * 20_000 + 32 * 100_000 + 364 * 20_000 + 16 * 500**2
    )
    # 145 cells are all in the last walk.
    assert fate_mapping_bytes(145, 12_184, 1_450, 2) == (
        12_184 + 64 * 145 + 32 * 1_450 + 364 * 145 + 16 * 145**2
    )
    # A graph of 2**31 entries takes int64 indices beside float64 weights, 16 bytes an
    # entry and 8 a row pointer. A third sink adds 4 bytes a cell.
    entries = 2**31
    graph_bytes = 16 * entries + 8 * 1_001
    assert fate_mapping_bytes(1_000, graph_bytes, entries, 3) == (
        graph_bytes + 64 * 1_000 + 40 * entries + 368 * 1_000 + 16 * 500**2
    )


@pytest.mark.parametrize(("index_bytes", "n_entries"), [(4, 0), (4, 2**30), (8, 2**32)])
def test_taking_the_mapped_cells_graph_holds_less_than_the_solve(
    index_bytes: int, n_entries: int
) -> None:
    # The estimate counts the solve alone. A graph of float64 weights is the largest.
    n_cells = 10
    graph_bytes = (8 + index_bytes) * n_entries + index_bytes * (n_cells + 1)
    taking = graph_bytes + index_bytes * n_entries + (8 + 4 * index_bytes) * n_cells

    assert taking < fate_solver_bytes(n_cells, n_entries, 1)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_taking_the_mapped_cells_graph_holds_what_its_estimate_states(
    dtype: type,
) -> None:
    # With all but three of 3,000 cells mapped, the mapped rows and their
    # mapped columns are each nearly a copy of the graph, beside SciPy's
    # positions of the mapped cells and row pointers.
    rng = np.random.default_rng(3)
    n_cells, neighbors = 3_000, 11
    directed = csr_matrix(
        (
            rng.random(n_cells * neighbors).astype(dtype),
            (
                np.repeat(np.arange(n_cells), neighbors),
                rng.integers(0, n_cells, n_cells * neighbors),
            ),
        ),
        shape=(n_cells, n_cells),
    )
    graph = (directed + directed.T).tocsr()
    graph_bytes = graph.data.nbytes + graph.indices.nbytes + graph.indptr.nbytes
    mapped = np.ones(n_cells, dtype=bool)
    mapped[[5, 1_000, 2_999]] = False

    def take() -> tuple[csr_matrix, int]:
        before, _ = tracemalloc.get_traced_memory()
        retained = mapped_cells_graph(graph, mapped)
        _, peak = tracemalloc.get_traced_memory()
        return retained, peak - before

    ((retained, held),) = traced_reruns(take)
    np.testing.assert_array_equal(
        retained.toarray(), graph.toarray()[mapped][:, mapped]
    )
    assert 1.9 * graph_bytes < held
    assert held_within_charge(held, 2 * graph_bytes + 24 * n_cells)
    # A graph that maps every cell is kept as it is.
    assert mapped_cells_graph(graph, np.ones(n_cells, dtype=bool)) is graph


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_the_graph_of_components_in_a_new_order_holds_one_copy(dtype: type) -> None:
    # Two components of 2,000 and 1,000 cells, mixed in the numbering of the cells,
    # of which the first is taken in a scattered order.
    rng = np.random.default_rng(3)
    numbers = rng.permutation(3_000)
    first, second = numbers[:2_000], numbers[2_000:]
    rows = np.repeat(numbers, 11)
    cols = np.append(rng.choice(first, 22_000), rng.choice(second, 11_000))
    weights = rng.random(33_000).astype(dtype)
    directed = csr_matrix((weights, (rows, cols)), shape=(3_000, 3_000))
    graph = (directed + directed.T).tocsr()

    def take() -> tuple[csr_matrix, int]:
        before, _ = tracemalloc.get_traced_memory()
        taken = graph_of_components(graph, first)
        _, peak = tracemalloc.get_traced_memory()
        return taken, peak - before

    ((taken, held),) = traced_reruns(take)
    assert taken.data.dtype == dtype
    np.testing.assert_array_equal(taken.toarray(), graph.toarray()[first][:, first])
    copy = taken.data.nbytes + taken.indices.nbytes + taken.indptr.nbytes
    assert copy < held
    assert held_within_charge(held, copy + taken.indices.nbytes + 24 * 3_000)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize(
    ("n_cells", "neighbors", "reach"),
    [
        # With few links to nearby cells, the vectors of a solve hold the most.
        (4_000, 4, 40),
        # Links to any cell lead to other pieces. Among many cells, the walks between
        # the pieces hold more entries than the graph,
        (100_000, 5, 100_000),
        # and with many links, building the first of them holds the most.
        (4_000, 12, 4_000),
    ],
    ids=["vectors", "levels", "building"],
)
def test_solving_fates_holds_what_its_estimate_states(
    n_cells: int, neighbors: int, reach: int, dtype: type
) -> None:
    rng = np.random.default_rng(6)
    rows = np.repeat(np.arange(n_cells), neighbors)
    steps = rng.integers(1, reach, len(rows))
    weights = rng.uniform(0.5, 1.0, len(rows))
    shape = (n_cells, n_cells)
    directed = csr_matrix((weights, (rows, (rows + steps) % n_cells)), shape=shape)
    graph = (directed + directed.T).tocsr().astype(dtype)
    groups = np.full(n_cells, -1)
    groups[:90] = np.arange(90) % 3
    scores = rng.random(n_cells)

    def solve() -> tuple[np.ndarray, int]:
        taken = graph.copy()
        before, _ = tracemalloc.get_traced_memory()
        tracemalloc.reset_peak()
        probabilities = solve_fates(
            taken,
            scores,
            np.zeros(n_cells, dtype=int),
            groups,
            ["A", "B", "C"],
            beta=1.0,
            solver_tol=1e-6,
            max_iterations=1000,
        )
        return probabilities, tracemalloc.get_traced_memory()[1] - before

    ((probabilities, held),) = traced_reruns(solve)

    assert np.isfinite(probabilities).all()
    charged = fate_solver_bytes(n_cells, graph.nnz, 3)
    assert held_within_charge(held, charged)
    # The charge counts twice the graph's entries for the walks between pieces, and the
    # walk's float64 weights beside those of the graph, also where these are the same.
    assert held > 0.6 * charged


def _entries_between_pieces(graph: csr_matrix, scores: np.ndarray) -> float:
    """Return the entries of all walks between pieces over those of ``graph``."""
    from cytearc.trajectory import fate as fate_module

    ends = np.arange(graph.shape[0]) % 50 == 0
    walk = fate_module._AbsorbedWalk(
        fate_module._make_transition(graph.copy(), scores, ends, 1.0), ends
    )
    entries = 0
    while (walk := walk._between) is not None:
        entries += walk._steps[0].size
    return entries / graph.nnz


@pytest.mark.parametrize("dims", [2, 10, 50])
def test_the_walks_between_pieces_of_neighbors_hold_fewer_entries_than_the_graph(
    dims: int,
) -> None:
    # In more dimensions, fewer neighbors of a cell are neighbors of each other, and
    # their links lead to more pieces.
    from scipy.spatial import cKDTree

    n_cells, neighbors = 5_000, 15
    points = np.random.default_rng(2).normal(size=(n_cells, dims))
    distances, nearest = cKDTree(points).query(points, k=neighbors + 1)
    weights = np.exp(-distances[:, 1:] / distances[:, 1:].mean())
    rows = np.repeat(np.arange(n_cells), neighbors)
    directed = csr_matrix(
        (weights.ravel(), (rows, nearest[:, 1:].ravel())), shape=(n_cells, n_cells)
    )
    graph = csr_matrix(directed.maximum(directed.T))

    assert 0.05 < _entries_between_pieces(graph, points[:, 0]) < 0.9


def test_random_links_give_the_walks_between_pieces_the_most_entries() -> None:
    # They lead from each piece to as many others, so a walk between pieces hardly
    # loses entries until few pieces are left. The estimate counts twice the graph's.
    rng = np.random.default_rng(1)
    n_cells, links = 100_000, 5
    rows = np.repeat(np.arange(n_cells), links)
    others = rng.integers(0, n_cells, len(rows))
    directed = csr_matrix(
        (rng.uniform(0.1, 1.0, len(rows)), (rows, others)), shape=(n_cells, n_cells)
    )

    share = _entries_between_pieces(
        csr_matrix(directed + directed.T), rng.random(n_cells)
    )

    assert 1.0 < share < 1.5
