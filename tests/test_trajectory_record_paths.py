"""Persisted trajectory records are validated before they are loaded or reused.

Most tests store a small trajectory, change one persisted fact or pass one
inconsistent input, and check that the public operation, or the payload
validator it relies on, refuses it instead of loading, reusing or writing it.
The others pin the record and payload forms that validation must accept.
"""

import re
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, replace
from functools import cache
from typing import Any

import numpy as np
import pandas as pd
import pytest
import zarr
from loguru import logger
from scipy.sparse import block_diag, csr_matrix
from zarr.storage import MemoryStore

from cytearc.metadata import MetaData
from cytearc.metadata.artifacts import plan_cell_data_artifact, write_cell_data_artifact
from cytearc.storage.artifacts import (
    ArtifactRef,
    artifact_group,
    fingerprint_stored_arrays,
    fingerprint_stored_strings,
    list_artifacts,
    new_artifact_id,
)
from cytearc.storage.budget import ResourceBudget
from cytearc.storage.selections import (
    resolve_metadata_snapshot,
    resolve_stored_selection_artifact,
)
from cytearc.trajectory.artifacts import (
    AGGREGATION_PAYLOAD,
    CHANGE_STATISTICS,
    FOUND_AGGREGATION_PAYLOAD,
    FATE_PAYLOAD,
    MARKER_PAYLOAD,
    MARKER_SEARCHES,
    PSEUDOTIME_PAYLOAD,
    aggregation_payload,
    aggregation_payload_is_valid,
    fate_payload_is_valid,
    marker_payload_is_valid,
    marker_search,
    pseudotime_payload_is_valid,
    recorded_marker_method,
    true_array_indices,
    validate_aggregation_parameters,
    validate_marker_parameters,
)
from cytearc.trajectory.parameters import (
    resolve_aggregation_ann_params,
    validate_fate_parameters,
)
from cytearc.utils.memory_budget import MemoryBudgetError

from .test_graph_coverage import _memory_graph_store
from .test_graph_feature_projection import _native_chain
from tests.storage_helpers import by_cell_id

_Y_EDGES = ((0, 1), (1, 2), (0, 3), (3, 4))
_Y_LABELS = np.array(["root", "a-mid", "A", "b-mid", "B"])
_Y_SOURCE_SINK = np.array([-1.0, 0.0, 0.6, 0.0, 0.4])


def _adjacency(n_cells: int, edges: Any) -> np.ndarray:
    adjacency = np.zeros((n_cells, n_cells), dtype=np.float64)
    for first, second in edges:
        adjacency[first, second] = adjacency[second, first] = 1.0
    return adjacency


def _y_graph() -> np.ndarray:
    return _adjacency(5, _Y_EDGES)


def _path(n_cells: int) -> np.ndarray:
    return _adjacency(n_cells, [(cell, cell + 1) for cell in range(n_cells - 1)])


def _cell_selection(store: Any, operation: str) -> ArtifactRef:
    return resolve_stored_selection_artifact(
        store.zw,
        table_path="cellData",
        id_column="ids",
        source_column="I",
        scope="datastore",
        kind="cell_selection",
        operation=operation,
        parameters={},
        inputs={},
    )


def _write_graph_payload(
    store: Any, graph: ArtifactRef, adjacency: np.ndarray, dtype: Any = np.float32
) -> None:
    """Store a graph's edges and weights, in float32 as a DataStore keeps them."""
    rows, cols = np.nonzero(adjacency)
    group = artifact_group(store.zw, graph)
    group.create_array("edges", data=np.column_stack((rows, cols)).astype(np.uint64))
    group.create_array("weights", data=adjacency[rows, cols].astype(dtype))
    group.attrs.update({"n_cells": adjacency.shape[0], "n_neighbors": 2})


@dataclass(frozen=True)
class _Trajectory:
    store: Any
    cell_ids: np.ndarray
    selection: ArtifactRef
    other_selection: ArtifactRef
    graphs: dict[str, ArtifactRef]

    @property
    def graph(self) -> ArtifactRef:
        return self.graphs["RNA"]

    def labels(
        self,
        values: Any,
        *,
        selection: ArtifactRef | None = None,
    ) -> ArtifactRef:
        return resolve_metadata_snapshot(
            self.store.zw,
            values=np.asarray(values),
            row_ids=self.cell_ids,
            operation="test_labels",
            parameters={},
            inputs={"cell_selection": selection or self.selection},
            source_columns=["label"],
        )

    def artifacts(self, kind: str) -> list[ArtifactRef]:
        return list_artifacts(self.store.zw, scope="assay", assay="RNA", kind=kind)


def _copy_store(store: Any) -> Any:
    """Return an independent copy of an in-memory trajectory store.

    Every stored buffer is copied, so even an in-place partial write to one
    store never reaches the other.
    """
    copied = _memory_graph_store(list(store._assay_names))
    buffers = {
        key: type(buffer).from_bytes(buffer.to_bytes())
        for key, buffer in store.z.store._store_dict.items()
    }
    copied.z = zarr.open_group(store=MemoryStore(buffers), mode="r+")
    copied.cells = MetaData(copied.z["cellData"])
    return copied


def _trajectory_store(
    adjacency: np.ndarray,
    *,
    assays: tuple[str, ...] = ("RNA",),
    dtype: Any = np.float32,
) -> _Trajectory:
    """Store one native graph per assay over one shared cell selection.

    A second selection holds the same cells under a different identity, so
    an artifact aligned to it has the right length but the wrong lineage.
    Each test receives its own copy of a store built once per graph.
    """
    values = np.asarray(adjacency, dtype=np.float64)
    template = _trajectory_template(values.tobytes(), values.shape, assays, dtype)
    return replace(template, store=_copy_store(template.store))


@cache
def _trajectory_template(
    adjacency_bytes: bytes,
    shape: tuple[int, ...],
    assays: tuple[str, ...],
    dtype: Any,
) -> _Trajectory:
    adjacency = np.frombuffer(adjacency_bytes, dtype=np.float64).reshape(shape)
    n_cells = adjacency.shape[0]
    store = _memory_graph_store()
    table = store.z.create_group("cellData")
    cell_ids = np.array([f"c{cell}" for cell in range(n_cells)])
    table.create_array("ids", data=cell_ids)
    table.create_array("I", data=np.ones(n_cells, dtype=bool))
    store.cells = MetaData(table)
    selection = _cell_selection(store, "test_selection")
    graphs: dict[str, ArtifactRef] = {}
    for assay in assays:
        graph, _neighbors, _coordinates = _native_chain(
            store.zw,
            assay,
            cell_selection=selection,
        )
        _write_graph_payload(store, graph, adjacency, dtype)
        graphs[assay] = graph
    return _Trajectory(
        store=store,
        cell_ids=cell_ids,
        selection=selection,
        other_selection=_cell_selection(store, "test_other_selection"),
        graphs=graphs,
    )


def _embedding(trajectory: _Trajectory) -> ArtifactRef:
    """Store a two-dimensional embedding, laid out as UMAP and t-SNE store theirs."""
    n_cells = len(trajectory.cell_ids)
    planned = plan_cell_data_artifact(
        trajectory.store.zw,
        scope="assay",
        assay="RNA",
        kind="embedding",
        operation="test_embedding",
        parameters={},
        inputs={},
        execution_options={},
        cell_selection=trajectory.selection,
        arrays={"values": ((n_cells, 2), "f")},
    )
    write_cell_data_artifact(
        trajectory.store.zw,
        planned,
        {"values": np.zeros((n_cells, 2))},
    )
    return planned.ref


def _missing(kind: str) -> ArtifactRef:
    return ArtifactRef(
        scope="assay",
        assay="RNA",
        kind=kind,
        artifact_id=new_artifact_id(),
    )


def _rewrite_record(store: Any, ref: ArtifactRef, **fields: Any) -> None:
    group = artifact_group(store.zw, ref)
    group.attrs["provenance"] = {**group.attrs["provenance"], **fields}


def _rewrite_parameters(store: Any, ref: ArtifactRef, **parameters: Any) -> None:
    recorded = artifact_group(store.zw, ref).attrs["provenance"]["parameters"]
    _rewrite_record(store, ref, parameters={**recorded, **parameters})


def _set_budget(store: Any, budget: int) -> None:
    """Give a store the memory budget that DataStore(mem_budget=budget) gives."""
    store.memoryBytes = budget
    store.resources = ResourceBudget(budget, 1)


def _count_calls(
    monkeypatch: pytest.MonkeyPatch, store: Any, *names: str
) -> Counter[str]:
    """Count the calls of the store's methods ``names`` from now on."""
    calls: Counter[str] = Counter()
    for name in names:
        original = getattr(store, name)

        def counted(
            *args: Any, _name: str = name, _original: Any = original, **kwargs: Any
        ) -> Any:
            calls[_name] += 1
            return _original(*args, **kwargs)

        monkeypatch.setattr(store, name, counted)
    return calls


def _rewrite_inputs(store: Any, ref: ArtifactRef, **inputs: ArtifactRef) -> None:
    recorded = artifact_group(store.zw, ref).attrs["provenance"]["inputs"]
    _rewrite_record(
        store,
        ref,
        inputs={
            **recorded,
            **{name: value.to_dict() for name, value in inputs.items()},
        },
    )


def _resize_graph(trajectory: _Trajectory, n_cells: int) -> None:
    artifact_group(trajectory.store.zw, trajectory.graph).attrs["n_cells"] = n_cells


def _selection_of(trajectory: _Trajectory, cells: list[int]) -> ArtifactRef:
    """Select some of the trajectory's cells through a boolean cell column."""
    flags = np.zeros(len(trajectory.cell_ids), dtype=bool)
    flags[cells] = True
    column = f"cells_{'_'.join(map(str, cells))}"
    trajectory.store.z["cellData"].create_array(column, data=flags)
    return resolve_stored_selection_artifact(
        trajectory.store.zw,
        table_path="cellData",
        id_column="ids",
        source_column=column,
        scope="datastore",
        kind="cell_selection",
        operation="test_selection_of_cells",
        parameters={},
        inputs={},
    )


def _replace_array(group: zarr.Group, name: str, values: np.ndarray) -> None:
    del group[name]
    group.create_array(name, data=values)


# Diffusion operator


def test_diffusion_operator_refuses_graphs_it_cannot_align() -> None:
    trajectory = _trajectory_store(_y_graph())
    store = trajectory.store

    with pytest.raises(TypeError, match="graph must be an ArtifactRef"):
        store.imputation.diffusion("graph")
    with pytest.raises(ValueError, match="Graph artifact is unavailable or incomplete"):
        store.imputation.diffusion(_missing("connectivity_map"))
    _resize_graph(trajectory, 6)
    with pytest.raises(
        ValueError,
        match="Graph cell count does not match its stored cell selection",
    ):
        store.imputation.diffusion(trajectory.graph)

    assert trajectory.artifacts("diffusion_operator") == []


def test_diffusion_loader_requires_a_complete_diffusion_artifact() -> None:
    trajectory = _trajectory_store(_y_graph())
    store = trajectory.store

    with pytest.raises(TypeError, match="diffusion must be an ArtifactRef"):
        store.imputation.load_diffusion("diffusion")
    with pytest.raises(ValueError, match="must be a diffusion_operator artifact"):
        store.imputation.load_diffusion(trajectory.graph)
    with pytest.raises(ValueError, match="artifact is unavailable or incomplete"):
        store.imputation.load_diffusion(_missing("diffusion_operator"))


_DIFFUSION_RECORD_TAMPERS: dict[
    str,
    tuple[Callable[[_Trajectory, ArtifactRef], None], str],
] = {
    "foreign-operation": (
        lambda trajectory, ref: _rewrite_record(
            trajectory.store, ref, operation="run_imputation"
        ),
        "was not produced by run_diffusion_operator",
    ),
    "extra-parameter": (
        lambda trajectory, ref: _rewrite_parameters(trajectory.store, ref, steps=1),
        "Diffusion-operator parameters are malformed",
    ),
    "zero-power": (
        lambda trajectory, ref: _rewrite_parameters(trajectory.store, ref, t=0),
        "Diffusion-operator power is malformed",
    ),
    "missing-selection-input": (
        lambda trajectory, ref: _rewrite_record(
            trajectory.store,
            ref,
            inputs={"connectivity_map": trajectory.graph.to_dict()},
        ),
        "Diffusion-operator lineage inputs are malformed",
    ),
    "graph-of-another-assay": (
        lambda trajectory, ref: _rewrite_inputs(
            trajectory.store, ref, connectivity_map=trajectory.graphs["ADT"]
        ),
        "scope does not match its graph input",
    ),
    "deleted-graph": (
        lambda trajectory, ref: _rewrite_inputs(
            trajectory.store, ref, connectivity_map=_missing("connectivity_map")
        ),
        "Diffusion-operator graph is unavailable or incomplete",
    ),
    "resized-graph": (
        lambda trajectory, _ref: _resize_graph(trajectory, 6),
        "graph count does not match its cell selection",
    ),
}


@pytest.mark.parametrize("tamper", sorted(_DIFFUSION_RECORD_TAMPERS))
def test_diffusion_loader_rejects_each_tampered_record(tamper: str) -> None:
    trajectory = _trajectory_store(_y_graph(), assays=("RNA", "ADT"))
    diffusion = trajectory.store.imputation.diffusion(trajectory.graph, t=1)
    change, message = _DIFFUSION_RECORD_TAMPERS[tamper]
    change(trajectory, diffusion)

    with pytest.raises(ValueError, match=message):
        trajectory.store.imputation.load_diffusion(diffusion)


def _narrow_diffusion_values(group: zarr.Group) -> None:
    _replace_array(group, "data", np.asarray(group["data"][:], dtype=np.float32))


_DIFFUSION_PAYLOAD_TAMPERS: dict[str, Callable[[zarr.Group], None]] = {
    "unknown-attribute": lambda group: group.attrs.update({"schema_version": 1}),
    "blank-fingerprint": lambda group: group.attrs.update({"payload_fingerprint": ""}),
    "annotated-array": lambda group: group["row"].attrs.update({"unit": "cell"}),
    "float32-values": _narrow_diffusion_values,
}


@pytest.mark.parametrize("tamper", sorted(_DIFFUSION_PAYLOAD_TAMPERS))
def test_tampered_diffusion_payload_is_neither_loaded_nor_reused(tamper: str) -> None:
    trajectory = _trajectory_store(_y_graph())
    store = trajectory.store
    diffusion = store.imputation.diffusion(trajectory.graph, t=1)
    expected = store.imputation.load_diffusion(diffusion).toarray()
    _DIFFUSION_PAYLOAD_TAMPERS[tamper](artifact_group(store.zw, diffusion))

    with pytest.raises(ValueError, match="sparse payload is malformed"):
        store.imputation.load_diffusion(diffusion)
    recomputed = store.imputation.diffusion(trajectory.graph, t=1)
    assert recomputed != diffusion
    np.testing.assert_array_equal(
        store.imputation.load_diffusion(recomputed).toarray(),
        expected,
    )


# Pseudotime scoring


def _labels_argument(trajectory: _Trajectory) -> ArtifactRef:
    return trajectory.labels(_Y_LABELS)


_PSEUDOTIME_ARGUMENT_ERRORS: dict[
    str,
    tuple[Callable[[_Trajectory], dict[str, Any]], type[Exception], str],
] = {
    "no-source-sink": (
        lambda trajectory: {},
        ValueError,
        "Provide source/sink labels or a custom zero-sum ss_vec",
    ),
    "labels-without-artifact": (
        lambda trajectory: {"sources": ["root"]},
        ValueError,
        "source_sink is required when sources or sinks are provided",
    ),
    "vector-by-position": (
        lambda trajectory: {"ss_vec": _Y_SOURCE_SINK},
        TypeError,
        r"^trajectory\.pseudotime\(ss_vec=\) takes per-cell values only as a "
        r"pandas Series keyed by cell ID, whose index holds the cell IDs; got a "
        r"NumPy array, which would assign values to cells by position",
    ),
    "vector-with-a-range-index": (
        lambda trajectory: {"ss_vec": pd.Series(_Y_SOURCE_SINK)},
        TypeError,
        "got a pandas Series with a RangeIndex",
    ),
    "vector-and-labels": (
        lambda trajectory: {
            "ss_vec": by_cell_id(trajectory.store.cells, _Y_SOURCE_SINK),
            "sinks": ["A"],
        },
        ValueError,
        "Provide either ss_vec or source_sink",
    ),
    "artifact-without-labels": (
        lambda trajectory: {"source_sink": _labels_argument(trajectory)},
        ValueError,
        "At least one source or sink label must be provided",
    ),
    "tuple-sources": (
        lambda trajectory: {
            "source_sink": _labels_argument(trajectory),
            "sources": ("root",),
        },
        TypeError,
        "sources must be a list",
    ),
    "tuple-sinks": (
        lambda trajectory: {
            "source_sink": _labels_argument(trajectory),
            "sinks": ("A",),
        },
        TypeError,
        "sinks must be a list",
    ),
    "unknown-component-policy": (
        lambda trajectory: {
            "ss_vec": by_cell_id(trajectory.store.cells, _Y_SOURCE_SINK),
            "component_policy": "smallest",
        },
        ValueError,
        "component_policy must be 'largest', 'sources' or 'error'",
    ),
    "zero-max-iterations": (
        lambda trajectory: {
            "ss_vec": by_cell_id(trajectory.store.cells, _Y_SOURCE_SINK),
            "max_iterations": 0,
        },
        ValueError,
        "max_iterations must be at least 1",
    ),
    "solver-tol-of-one": (
        lambda trajectory: {
            "ss_vec": by_cell_id(trajectory.store.cells, _Y_SOURCE_SINK),
            "solver_tol": 1.0,
        },
        ValueError,
        "solver_tol must be less than 1.0",
    ),
    "unknown-method": (
        lambda trajectory: {
            "ss_vec": by_cell_id(trajectory.store.cells, _Y_SOURCE_SINK),
            "method": "exact",
        },
        ValueError,
        "method must be 'untruncated' or 'truncated'",
    ),
    "modes-of-the-untruncated-potential": (
        lambda trajectory: {
            "ss_vec": by_cell_id(trajectory.store.cells, _Y_SOURCE_SINK),
            "n_singular_vals": 3,
        },
        ValueError,
        "n_singular_vals applies only to method='truncated'; leave it unset",
    ),
    "seed-of-the-untruncated-potential": (
        lambda trajectory: {
            "ss_vec": by_cell_id(trajectory.store.cells, _Y_SOURCE_SINK),
            "method": "untruncated",
            "random_seed": 4444,
        },
        ValueError,
        "random_seed applies only to method='truncated'",
    ),
    "modes-and-seed-of-the-untruncated-potential": (
        lambda trajectory: {
            "ss_vec": by_cell_id(trajectory.store.cells, _Y_SOURCE_SINK),
            "n_singular_vals": 30,
            "random_seed": 4444,
        },
        ValueError,
        "n_singular_vals and random_seed apply only to method='truncated'; leave "
        "them unset",
    ),
    "one-mode-of-the-truncated-potential": (
        lambda trajectory: {
            "ss_vec": by_cell_id(trajectory.store.cells, _Y_SOURCE_SINK),
            "method": "truncated",
            "n_singular_vals": 1,
        },
        ValueError,
        "n_singular_vals must be at least 2",
    ),
}


@pytest.mark.parametrize("case", sorted(_PSEUDOTIME_ARGUMENT_ERRORS))
def test_pseudotime_scoring_rejects_ambiguous_source_sink_arguments(case: str) -> None:
    trajectory = _trajectory_store(_y_graph())
    arguments, error, message = _PSEUDOTIME_ARGUMENT_ERRORS[case]

    with pytest.raises(error, match=message):
        trajectory.store.trajectory.pseudotime(
            trajectory.graph,
            **arguments(trajectory),
        )
    assert trajectory.artifacts("pseudotime") == []


def _truncated_labels(trajectory: _Trajectory) -> ArtifactRef:
    labels = trajectory.labels(_Y_LABELS)
    group = artifact_group(trajectory.store.zw, labels)
    _replace_array(group, "values", np.asarray(group["values"][:-1]))
    return labels


_SOURCE_SINK_INPUTS: dict[
    str,
    tuple[Callable[[_Trajectory], Any], type[Exception], str],
] = {
    "column-name": (
        lambda trajectory: "clusters",
        TypeError,
        "cell data input must be an ArtifactRef",
    ),
    "missing-artifact": (
        lambda trajectory: _missing("cluster_labels"),
        ValueError,
        "Cell-aligned artifact is unavailable or incomplete",
    ),
    "diffusion-operator": (
        lambda trajectory: trajectory.store.imputation.diffusion(trajectory.graph, t=1),
        ValueError,
        "'diffusion_operator' is not a cell-aligned artifact kind",
    ),
    "truncated-labels": (
        _truncated_labels,
        ValueError,
        "Cell-aligned artifact must contain one row per source-selected cell",
    ),
    "labels-of-another-selection": (
        lambda trajectory: trajectory.labels(
            _Y_LABELS, selection=trajectory.other_selection
        ),
        ValueError,
        "Source/sink labels do not match the graph selection",
    ),
    "two-values-per-cell": (
        _embedding,
        ValueError,
        "Source/sink labels do not align with graph rows",
    ),
}


@pytest.mark.parametrize("case", sorted(_SOURCE_SINK_INPUTS))
def test_pseudotime_scoring_requires_one_label_per_graph_cell(case: str) -> None:
    trajectory = _trajectory_store(_y_graph())
    source_sink, error, message = _SOURCE_SINK_INPUTS[case]

    with pytest.raises(error, match=message):
        trajectory.store.trajectory.pseudotime(
            trajectory.graph,
            source_sink=source_sink(trajectory),
            sources=["root"],
            sinks=["A", "B"],
        )
    assert trajectory.artifacts("pseudotime") == []


def _empty_graph_payload(trajectory: _Trajectory) -> None:
    group = artifact_group(trajectory.store.zw, trajectory.graph)
    _replace_array(group, "edges", np.empty((0, 2), dtype=np.uint64))
    _replace_array(group, "weights", np.empty(0, dtype=np.float64))
    _resize_graph(trajectory, 0)


def test_a_source_sink_vector_keyed_by_cell_id_scores_the_cells_of_its_ids() -> None:
    trajectory = _trajectory_store(_y_graph())
    store = trajectory.store
    ids = store.cells.fetch_all("ids")
    in_order = store.trajectory.pseudotime(
        trajectory.graph, ss_vec=pd.Series(_Y_SOURCE_SINK, index=ids)
    )
    # The same values in reverse order, and beside a value of a cell outside
    # the graph, which is left out, give the same artifact: its identity holds
    # the values aligned to the scored cells.
    reversed_ids = store.trajectory.pseudotime(
        trajectory.graph, ss_vec=pd.Series(_Y_SOURCE_SINK[::-1], index=ids[::-1])
    )
    with_another_cell = store.trajectory.pseudotime(
        trajectory.graph,
        ss_vec=pd.Series([*_Y_SOURCE_SINK, 5.0], index=[*ids, "elsewhere"]),
    )
    assert reversed_ids == in_order
    assert with_another_cell == in_order
    snapshot = store.artifacts.inspect(in_order).input_ref("source_sink")
    np.testing.assert_array_equal(
        artifact_group(store.zw, snapshot)["values"][:], _Y_SOURCE_SINK
    )
    # Values moved to other cells are other values, with another pseudotime.
    moved = store.trajectory.pseudotime(
        trajectory.graph, ss_vec=pd.Series(_Y_SOURCE_SINK, index=ids[::-1])
    )
    assert moved != in_order


def test_pseudotime_scoring_requires_a_graph_of_at_least_four_cells() -> None:
    triangle = _trajectory_store(_adjacency(3, [(0, 1), (1, 2), (0, 2)]))
    with pytest.raises(ValueError, match="at least 4 connected cells"):
        triangle.store.trajectory.pseudotime(
            triangle.graph,
            ss_vec=by_cell_id(triangle.store.cells, np.array([-1.0, 0.0, 1.0])),
        )
    assert triangle.artifacts("pseudotime") == []

    # A graph payload emptied after its lineage was written has no cells left.
    emptied = _trajectory_store(_y_graph())
    _empty_graph_payload(emptied)
    with pytest.raises(ValueError, match="No cells were selected for pseudotime"):
        emptied.store.trajectory.pseudotime(
            emptied.graph, ss_vec=by_cell_id(emptied.store.cells, _Y_SOURCE_SINK)
        )
    with pytest.raises(TypeError, match="graph must be an ArtifactRef"):
        emptied.store.trajectory.pseudotime(
            "graph", ss_vec=by_cell_id(emptied.store.cells, _Y_SOURCE_SINK)
        )
    assert emptied.artifacts("pseudotime") == []


def test_pseudotime_scoring_refuses_a_graph_larger_than_its_selection() -> None:
    trajectory = _trajectory_store(_y_graph())
    # A sixth, isolated graph cell has no row in the five-cell selection.
    _resize_graph(trajectory, 6)

    with pytest.raises(
        ValueError,
        match="Graph cell count does not match its stored cell selection",
    ):
        trajectory.store.trajectory.pseudotime(
            trajectory.graph,
            ss_vec=by_cell_id(trajectory.store.cells, _Y_SOURCE_SINK),
        )
    assert trajectory.artifacts("pseudotime") == []


def test_a_pseudotime_of_some_cells_charges_the_subgraph_before_reading_the_graph(
    monkeypatch,
) -> None:
    # A path of 12 cells stored one edge a pair, 11 entries of uint64 pairs
    # and float32 weights, as the pipeline stores weights, and pseudotimes of
    # all its cells and of the first ten.
    trajectory = _trajectory_store(np.eye(12, k=1))
    store = trajectory.store
    group = artifact_group(store.zw, trajectory.graph)
    _replace_array(group, "weights", np.asarray(group["weights"][:], np.float32))
    ids = trajectory.cell_ids
    whole = store.trajectory.pseudotime(
        trajectory.graph,
        ss_vec=pd.Series(np.r_[-1.0, np.zeros(10), 1.0], index=ids),
    )
    some = store.trajectory.pseudotime(
        trajectory.graph,
        cells=_selection_of(trajectory, list(range(10))),
        ss_vec=pd.Series(np.r_[-1.0, np.zeros(8), 1.0], index=ids[:10]),
    )
    reads = _count_calls(monkeypatch, store, "_store_to_sparse")
    # The allowance of the load's read, which outweighs so small a graph, is
    # set aside, so the bytes that grow with it decide.
    monkeypatch.setattr("cytearc.neighbors.graph.READ_ALLOWANCE_BYTES", 0)
    # SciPy loads an entry as an int32 index and a float32 weight, 8 bytes,
    # beside 13 int32 row pointers, 52 bytes, so the union keeps
    # 2 * 11 * 8 + 52 = 228 bytes, and forming it holds 7 * 11 * 8 + 5 * 52 =
    # 876. Numbering the union's components is charged three copies of it, 4
    # bytes an entry and 12 a cell, 684 + 88 + 144 = 916 beside it, which
    # outgrows forming it, and the pseudotime of all cells holds the
    # positions of the graph's 12 cells beside both, 96 bytes, and its stored
    # source/sink vector and source cells, 12 * 9 = 108. The pseudotime of ten
    # cells also holds their positions and their places among the graph's,
    # 80 bytes each, its vector and sources for ten cells, 90, and taking
    # their subgraph adds 12 bytes a cell, 144.
    for ref, needed in (
        (whole, 96 + 108 + 228 + 916),
        (some, 96 + 160 + 90 + 228 + 916 + 144),
    ):
        _set_budget(store, needed // 2)
        with pytest.raises(MemoryBudgetError) as refused:
            store.trajectory.load_pseudotime(ref)
        assert refused.value.needed_bytes == needed
        assert refused.value.item == "the graph of 11 edges and its work"
        assert reads == {}
        # Reading the stored vector refuses on its own when it needs more.
        budget = needed
        for _ in range(3):
            _set_budget(store, budget)
            try:
                store.trajectory.load_pseudotime(ref)
                break
            except MemoryBudgetError as larger:
                assert larger.needed_bytes > budget
                budget = larger.needed_bytes
        assert reads == {"_store_to_sparse": 1}
        reads.clear()


@pytest.mark.parametrize("method", ["untruncated", "truncated"])
def test_pseudotime_scoring_keeps_requested_modes_and_raw_potential(
    method: str,
) -> None:
    trajectory = _trajectory_store(_y_graph())
    store = trajectory.store
    messages: list[str] = []
    sink = logger.add(
        lambda message: messages.append(message.record["message"]),
        level="WARNING",
    )
    try:
        normalized = store.trajectory.pseudotime(
            trajectory.graph,
            ss_vec=by_cell_id(store.cells, _Y_SOURCE_SINK),
            method=method,
        )
        raw = store.trajectory.pseudotime(
            trajectory.graph,
            ss_vec=by_cell_id(store.cells, _Y_SOURCE_SINK),
            min_max_norm_ptime=False,
            method=method,
        )
    finally:
        logger.remove(sink)

    parameters = store.artifacts.inspect(raw).parameters or {}
    if method == "truncated":
        # Five cells have four singular modes beside the largest, so the default
        # 30 is reduced.
        assert (
            messages
            == [
                "Reducing n_singular_vals from 30 to 4, because it must be smaller than "
                "the number of scored cells (5)"
            ]
            * 2
        )
        assert parameters["n_singular_vals"] == 30
    else:
        # The untruncated potential has no modes to reduce, and records none.
        assert not any("n_singular_vals" in message for message in messages)
        assert "n_singular_vals" not in parameters
    assert parameters["min_max_norm_ptime"] is False
    assert raw != normalized
    raw_values = store.trajectory.load_pseudotime(raw).values
    # The raw potential is centered, so it spans zero instead of [0, 1].
    assert raw_values.min() < 0.0 < raw_values.max()
    np.testing.assert_allclose(
        (raw_values - raw_values.min()) / np.ptp(raw_values),
        store.trajectory.load_pseudotime(normalized).values,
        rtol=0.0,
        atol=1e-12,
    )


_TWO_COMPONENTS = block_diag((csr_matrix(_y_graph()), csr_matrix(_path(2)))).toarray()


@pytest.mark.parametrize(
    ("adjacency", "ss_vec", "message"),
    [
        pytest.param(
            _TWO_COMPONENTS,
            np.array([0.0, 0.0, 0.0, 0.0, 0.0, -1.0, 1.0]),
            "ss_vec has the same value, 0, for each of the 5 scored cells",
            id="source-sink-outside-retained-component",
        ),
        # Values in the proportions of the cells' degrees leave nothing to score.
        pytest.param(
            _TWO_COMPONENTS,
            np.array([0.2, 0.2, 0.1, 0.2, 0.1, -0.4, -0.4]),
            "Pseudotime calculation produced a constant potential",
            id="source-sink-along-the-degrees",
        ),
        # The source/sink validator accepts any finite zero-sum vector, so a
        # potential beyond the float64 range must be refused before writing.
        pytest.param(
            _path(4),
            np.array([-1e308, 0.0, 0.0, 1e308]),
            "Pseudotime calculation produced non-finite values",
            id="overflowing-potential",
        ),
        pytest.param(
            _path(4),
            np.array([-7.5e307, 0.0, 0.0, 7.5e307]),
            "Pseudotime normalization produced non-finite values",
            id="overflowing-potential-range",
        ),
    ],
)
def test_pseudotime_scoring_refuses_degenerate_potentials(
    adjacency: np.ndarray,
    ss_vec: np.ndarray,
    message: str,
) -> None:
    trajectory = _trajectory_store(adjacency)

    with (
        np.errstate(over="ignore", invalid="ignore"),
        pytest.raises(ValueError, match=message),
    ):
        trajectory.store.trajectory.pseudotime(
            trajectory.graph,
            ss_vec=by_cell_id(trajectory.store.cells, ss_vec),
            method="truncated",
            n_singular_vals=2,
        )
    assert trajectory.artifacts("pseudotime") == []


@pytest.mark.parametrize(
    ("adjacency", "ss_vec", "message"),
    [
        pytest.param(
            _TWO_COMPONENTS,
            np.array([0.0, 0.0, 0.0, 0.0, 0.0, -1.0, 1.0]),
            "ss_vec has the same value, 0, for each of the 5 scored cells",
            id="source-sink-outside-retained-component",
        ),
        # Values in the proportions of the cells' degrees leave nothing to score.
        pytest.param(
            _TWO_COMPONENTS,
            np.array([0.2, 0.2, 0.1, 0.2, 0.1, -0.4, -0.4]),
            "Pseudotime calculation produced a constant potential",
            id="source-sink-along-the-degrees",
        ),
        # The untruncated potential of the path from -1 to 1 is -1.5, -0.5,
        # 0.5 and 1.5, so 1.5e308 overflows it, and 1e308 only its range.
        pytest.param(
            _path(4),
            np.array([-1.5e308, 0.0, 0.0, 1.5e308]),
            "Pseudotime calculation produced non-finite values",
            id="overflowing-potential",
        ),
        pytest.param(
            _path(4),
            np.array([-1e308, 0.0, 0.0, 1e308]),
            "Pseudotime normalization produced non-finite values",
            id="overflowing-potential-range",
        ),
    ],
)
def test_the_untruncated_potential_refuses_degenerate_potentials(
    adjacency: np.ndarray,
    ss_vec: np.ndarray,
    message: str,
) -> None:
    trajectory = _trajectory_store(adjacency)

    with (
        np.errstate(over="ignore", invalid="ignore"),
        pytest.raises(ValueError, match=message),
    ):
        trajectory.store.trajectory.pseudotime(
            trajectory.graph, ss_vec=by_cell_id(trajectory.store.cells, ss_vec)
        )
    assert trajectory.artifacts("pseudotime") == []


# Pseudotime loading


@dataclass(frozen=True)
class _ScoredTrajectory:
    trajectory: _Trajectory
    labels: ArtifactRef
    from_labels: ArtifactRef
    from_vector: ArtifactRef
    truncated: ArtifactRef

    @property
    def store(self) -> Any:
        return self.trajectory.store


def _scored_trajectory() -> _ScoredTrajectory:
    """Return a private copy of the scored Y trajectory, built once."""
    template = _scored_template()
    trajectory = replace(template.trajectory, store=_copy_store(template.store))
    return replace(template, trajectory=trajectory)


@cache
def _scored_template() -> _ScoredTrajectory:
    trajectory = _trajectory_store(_y_graph(), assays=("RNA", "ADT"))
    labels = trajectory.labels(_Y_LABELS)
    return _ScoredTrajectory(
        trajectory=trajectory,
        labels=labels,
        from_labels=trajectory.store.trajectory.pseudotime(
            trajectory.graph,
            source_sink=labels,
            sources=["root"],
            sinks=["A", "B"],
        ),
        from_vector=trajectory.store.trajectory.pseudotime(
            trajectory.graph,
            ss_vec=by_cell_id(trajectory.store.cells, _Y_SOURCE_SINK),
        ),
        truncated=trajectory.store.trajectory.pseudotime(
            trajectory.graph,
            source_sink=labels,
            sources=["root"],
            sinks=["A", "B"],
            method="truncated",
            n_singular_vals=3,
        ),
    )


def test_pseudotime_loader_requires_a_complete_pseudotime_artifact() -> None:
    scored = _scored_trajectory()

    with pytest.raises(TypeError, match="ref must be an ArtifactRef"):
        scored.store.trajectory.load_pseudotime("pseudotime")
    with pytest.raises(ValueError, match="ref must be a pseudotime artifact"):
        scored.store.trajectory.load_pseudotime(scored.labels)
    with pytest.raises(ValueError, match="Pseudotime artifact is unavailable"):
        scored.store.trajectory.load_pseudotime(_missing("pseudotime"))


def _reverse_source_sink_snapshot(scored: _ScoredTrajectory) -> None:
    inputs = scored.store.artifacts.inspect(scored.from_vector).inputs or {}
    snapshot = artifact_group(
        scored.store.zw,
        ArtifactRef.from_dict(inputs["source_sink"]),
    )
    snapshot["values"][:] = -np.asarray(snapshot["values"][:])


def _alter_pseudotime_values(scored: _ScoredTrajectory) -> None:
    values = artifact_group(scored.store.zw, scored.from_labels)["pseudotime"]
    values[0] = float(values[0]) + 0.25


_PSEUDOTIME_RECORD_TAMPERS: dict[
    str,
    tuple[str, Callable[[_ScoredTrajectory], None], str],
] = {
    "malformed-parameters": (
        "truncated",
        lambda scored: _rewrite_parameters(
            scored.store, scored.truncated, n_singular_vals=1
        ),
        "Pseudotime parameters are malformed",
    ),
    "unknown-method": (
        "from_labels",
        lambda scored: _rewrite_parameters(
            scored.store, scored.from_labels, method="exact"
        ),
        "Pseudotime parameters are malformed",
    ),
    "modes-of-the-untruncated-potential": (
        "from_labels",
        lambda scored: _rewrite_parameters(
            scored.store, scored.from_labels, n_singular_vals=3, random_seed=4444
        ),
        "Pseudotime parameters does not match its persisted contract",
    ),
    "truncated-potential-without-its-seed": (
        "truncated",
        lambda scored: _rewrite_record(
            scored.store,
            scored.truncated,
            parameters={
                key: value
                for key, value in scored.store.artifacts.inspect(
                    scored.truncated
                ).parameters.items()
                if key != "random_seed"
            },
        ),
        "Pseudotime parameters does not match its persisted contract",
    ),
    "zero-max-iterations": (
        "from_labels",
        lambda scored: _rewrite_parameters(
            scored.store, scored.from_labels, max_iterations=0
        ),
        "Pseudotime parameters are malformed",
    ),
    "unset-solver-tol": (
        "from_labels",
        lambda scored: _rewrite_parameters(
            scored.store, scored.from_labels, solver_tol=None
        ),
        "Pseudotime parameters are malformed",
    ),
    "unknown-parameter": (
        "from_labels",
        lambda scored: _rewrite_parameters(
            scored.store, scored.from_labels, solver="arpack"
        ),
        "Pseudotime parameters does not match its persisted contract",
    ),
    # A record of some of the graph's cells, here every cell but a-mid, whose
    # payload holds every cell.
    "selection-of-fewer-cells": (
        "from_labels",
        lambda scored: _rewrite_inputs(
            scored.store,
            scored.from_labels,
            cell_selection=_selection_of(scored.trajectory, [0, 2, 3, 4]),
        ),
        "Pseudotime artifact payload is invalid",
    ),
    "graph-of-another-assay": (
        "from_labels",
        lambda scored: _rewrite_inputs(
            scored.store,
            scored.from_labels,
            connectivity_map=scored.trajectory.graphs["ADT"],
        ),
        "Pseudotime artifact does not share its graph scope",
    ),
    "resized-graph": (
        "from_labels",
        lambda scored: _resize_graph(scored.trajectory, 6),
        "Pseudotime graph does not match its stored selection",
    ),
    "altered-values": (
        "from_labels",
        _alter_pseudotime_values,
        "Pseudotime artifact payload is invalid",
    ),
    "labels-of-another-selection": (
        "from_labels",
        lambda scored: _rewrite_inputs(
            scored.store,
            scored.from_labels,
            source_sink=scored.trajectory.labels(
                _Y_LABELS, selection=scored.trajectory.other_selection
            ),
        ),
        "Pseudotime source/sink input uses a different selection",
    ),
    "reversed-source-sink-vector": (
        "from_vector",
        _reverse_source_sink_snapshot,
        "Pseudotime source/sink snapshot is invalid",
    ),
}


@pytest.mark.parametrize("tamper", sorted(_PSEUDOTIME_RECORD_TAMPERS))
def test_pseudotime_loader_rejects_each_tampered_record(tamper: str) -> None:
    scored = _scored_trajectory()
    name, change, message = _PSEUDOTIME_RECORD_TAMPERS[tamper]
    change(scored)

    with pytest.raises(ValueError, match=message):
        scored.store.trajectory.load_pseudotime(getattr(scored, name))


# Fate mapping


@dataclass(frozen=True)
class _MappedTrajectory:
    scored: _ScoredTrajectory
    fate: ArtifactRef

    @property
    def store(self) -> Any:
        return self.scored.store

    @property
    def trajectory(self) -> _Trajectory:
        return self.scored.trajectory


def _mapped_trajectory() -> _MappedTrajectory:
    """Return a private copy of the fate-mapped Y trajectory, built once."""
    template = _mapped_template()
    scored = template.scored
    trajectory = replace(scored.trajectory, store=_copy_store(scored.store))
    return replace(template, scored=replace(scored, trajectory=trajectory))


@cache
def _mapped_template() -> _MappedTrajectory:
    scored = _scored_trajectory()
    return _MappedTrajectory(
        scored=scored,
        fate=scored.store.trajectory.fate(
            scored.from_vector,
            scored.labels,
            sinks=["A", "B"],
        ),
    )


def test_fate_mapping_requires_sink_labels_for_the_pseudotime_cells() -> None:
    scored = _scored_trajectory()
    store = scored.store
    pseudotime = scored.from_vector

    with pytest.raises(ValueError, match="sinks must be provided"):
        store.trajectory.fate(pseudotime, scored.labels)
    with pytest.raises(TypeError, match="pseudotime must be an ArtifactRef"):
        store.trajectory.fate("pseudotime", scored.labels, sinks=["A"])
    with pytest.raises(TypeError, match="sink_labels must be an ArtifactRef"):
        store.trajectory.fate(pseudotime, "labels", sinks=["A"])
    with pytest.raises(
        ValueError,
        match="Sink labels do not match the pseudotime cell selection",
    ):
        store.trajectory.fate(
            pseudotime,
            scored.trajectory.labels(
                _Y_LABELS, selection=scored.trajectory.other_selection
            ),
            sinks=["A"],
        )
    with pytest.raises(ValueError, match="Sink labels must be one-dimensional"):
        store.trajectory.fate(pseudotime, _embedding(scored.trajectory), sinks=[0.0])
    assert scored.trajectory.artifacts("fate_map") == []


def test_fate_loader_requires_a_complete_fate_artifact() -> None:
    mapped = _mapped_trajectory()

    with pytest.raises(TypeError, match="ref must be an ArtifactRef"):
        mapped.store.trajectory.load_fate("fate")
    with pytest.raises(ValueError, match="ref must be a fate_map artifact"):
        mapped.store.trajectory.load_fate(mapped.scored.from_vector)
    with pytest.raises(ValueError, match="Fate-map artifact is unavailable"):
        mapped.store.trajectory.load_fate(_missing("fate_map"))


def _move_fate_to_another_assay(mapped: _MappedTrajectory) -> None:
    other_graph = mapped.trajectory.graphs["ADT"]
    other_pseudotime = mapped.store.trajectory.pseudotime(
        other_graph,
        ss_vec=by_cell_id(mapped.store.cells, _Y_SOURCE_SINK),
    )
    _rewrite_inputs(
        mapped.store,
        mapped.fate,
        connectivity_map=other_graph,
        pseudotime=other_pseudotime,
    )


def _alter_fate_probabilities(mapped: _MappedTrajectory) -> None:
    probabilities = artifact_group(mapped.store.zw, mapped.fate)["probabilities"]
    probabilities[1] = np.array([0.25, 0.75], dtype=probabilities.dtype)


_FATE_RECORD_TAMPERS: dict[str, tuple[Callable[[_MappedTrajectory], None], str]] = {
    "malformed-parameters": (
        lambda mapped: _rewrite_parameters(mapped.store, mapped.fate, beta=-1.0),
        "Fate-map parameters are malformed",
    ),
    "graph-of-another-assay": (
        lambda mapped: _rewrite_inputs(
            mapped.store,
            mapped.fate,
            connectivity_map=mapped.trajectory.graphs["ADT"],
        ),
        "Fate-map lineage does not match its pseudotime",
    ),
    "lineage-of-another-assay": (
        _move_fate_to_another_assay,
        "Fate-map artifact does not share its graph scope",
    ),
    "labels-of-another-selection": (
        lambda mapped: _rewrite_inputs(
            mapped.store,
            mapped.fate,
            sink_labels=mapped.trajectory.labels(
                _Y_LABELS, selection=mapped.trajectory.other_selection
            ),
        ),
        "Fate-map sink labels use a different cell selection",
    ),
    "unknown-sink": (
        lambda mapped: _rewrite_parameters(mapped.store, mapped.fate, sinks=["A", "Z"]),
        "Fate-map sink labels are malformed",
    ),
    "altered-probabilities": (
        _alter_fate_probabilities,
        "Fate-map artifact payload is invalid",
    ),
}


@pytest.mark.parametrize("tamper", sorted(_FATE_RECORD_TAMPERS))
def test_fate_loader_rejects_each_tampered_record(tamper: str) -> None:
    mapped = _mapped_trajectory()
    change, message = _FATE_RECORD_TAMPERS[tamper]
    change(mapped)

    with pytest.raises(ValueError, match=message):
        mapped.store.trajectory.load_fate(mapped.fate)


# Pseudotime feature analyses


def test_marker_loader_rejects_altered_correlations(
    datastore,
    pseudotime_markers,
) -> None:
    r_values = artifact_group(datastore.zw, pseudotime_markers)["r_value"]
    tested = int(np.flatnonzero(np.isfinite(r_values[:]))[0])
    original = float(r_values[tested])
    try:
        r_values[tested] = 0.25 if original == 0.5 else 0.5
        with pytest.raises(
            ValueError,
            match="Pseudotime-marker artifact payload is invalid",
        ):
            datastore.trajectory.load_markers(pseudotime_markers)
    finally:
        r_values[tested] = original
    assert datastore.trajectory.load_markers(pseudotime_markers).ref == (
        pseudotime_markers
    )


def test_marker_search_stores_no_correlation_that_is_not_finite(
    datastore,
    pseudotime_scoring,
    detected_features,
    monkeypatch,
) -> None:
    # Forty detected features keep the forced recomputation quick.
    detected = np.asarray(
        artifact_group(datastore.zw, detected_features)["values"][:], dtype=bool
    )
    features = datastore.features.snapshot(
        from_assay="RNA",
        feature_indexes=np.flatnonzero(detected)[:40].tolist(),
    )
    import cytearc.features.markers as marker_algorithms

    original_search = marker_algorithms.find_markers_by_regression

    def overflowing_search(*args: Any, **kwargs: Any) -> Any:
        # A raw pseudotime near the float64 limit overflows the Pearson sums,
        # and the kernel then reports NaN for the feature.
        markers = original_search(*args, **kwargs)
        markers.iloc[0, markers.columns.get_loc("r_value")] = np.nan
        return markers

    monkeypatch.setattr(
        marker_algorithms,
        "find_markers_by_regression",
        overflowing_search,
    )
    before = set(datastore.artifacts.list(kind="pseudotime_markers", from_assay="RNA"))

    with pytest.raises(
        ValueError,
        match="Pseudotime marker correlations are missing or not finite",
    ):
        datastore.trajectory.markers(
            pseudotime_scoring,
            features=features,
            invalidate_cache=True,
        )
    assert (
        set(datastore.artifacts.list(kind="pseudotime_markers", from_assay="RNA"))
        == before
    )


def test_aggregation_loader_rejects_unresolved_ann_parameters(
    datastore,
    pseudotime_aggregation,
) -> None:
    group = artifact_group(datastore.zw, pseudotime_aggregation)
    original = group.attrs["provenance"]
    try:
        # Records always hold the resolved HNSW settings, never an empty request.
        group.attrs["provenance"] = {
            **original,
            "parameters": {**original["parameters"], "ann_params": {}},
        }
        with pytest.raises(
            ValueError,
            match="Pseudotime-aggregation ANN parameters are malformed",
        ):
            datastore.trajectory.load_aggregation(pseudotime_aggregation)
    finally:
        group.attrs["provenance"] = original
    assert datastore.trajectory.load_aggregation(pseudotime_aggregation).ref == (
        pseudotime_aggregation
    )


def test_aggregation_needs_more_features_than_its_feature_graph_uses(
    datastore,
    pseudotime_scoring,
) -> None:
    single = datastore.features.snapshot(from_assay="RNA", feature_indexes=[0])
    triple = datastore.features.snapshot(
        from_assay="RNA",
        feature_indexes=[0, 1, 2],
    )
    before = set(
        datastore.artifacts.list(kind="pseudotime_aggregation", from_assay="RNA")
    )

    for features, options, message in (
        (single, {}, "At least two selected features are required"),
        (
            triple,
            {"n_neighbors": 3},
            "n_neighbors must be smaller than the selected feature count",
        ),
        (
            triple,
            {"n_neighbors": 2, "n_clusters": 4},
            "n_clusters cannot exceed the selected feature count",
        ),
    ):
        with pytest.raises(ValueError, match=message):
            datastore.trajectory.aggregation(
                pseudotime_scoring,
                features=features,
                **options,
            )
    assert (
        set(datastore.artifacts.list(kind="pseudotime_aggregation", from_assay="RNA"))
        == before
    )


# Persisted parameter records


_FATE_RECORD = {
    "sinks": ["A"],
    "beta": 10.0,
    "solver_tol": 1e-6,
    "max_iterations": 1000,
}
_MARKER_RECORD = {
    "normalization": {"log_transform": False, "renormalize_subset": False},
    "normalization_method": {
        "module": "cytearc.assay.normalization",
        "qualname": "norm_lib_size",
    },
    "size_factor": 1000.0,
    "association_method": "pearson",
    "p_value_method": "student_t",
    "adjustment_method": "fdr_bh",
    "adjustment_scope": "tested_features",
    "min_cells": 10,
}
_SHAPE_MARKER_RECORD = {
    **_MARKER_RECORD,
    "association_method": "profile_variance",
    "p_value_method": "f_distribution",
    "window_size": 200,
    "window_fraction": 0.1,
    "n_bins": 50,
}
_AGGREGATION_RECORD = {
    "normalization": _MARKER_RECORD["normalization"],
    "normalization_method": _MARKER_RECORD["normalization_method"],
    "size_factor": 1000.0,
    "min_exp": 1e-3,
    "window_size": 20,
    "chunk_size": 10,
    "smoothen": True,
    "z_scale": True,
    "n_neighbours": 2,
    "n_clusters": 3,
    "ann_params": {},
    "nan_cluster_value": -1,
}


@pytest.mark.parametrize(
    ("changes", "error", "message"),
    [
        pytest.param(
            {"beta": "fast"}, TypeError, "beta must be a real number", id="text-beta"
        ),
        pytest.param(
            {"beta": np.inf}, ValueError, "beta must be finite", id="infinite-beta"
        ),
        pytest.param(
            {"solver_tol": 1.0},
            ValueError,
            "solver_tol must be less than 1.0",
            id="unit-tolerance",
        ),
        pytest.param(
            {"sinks": "A"}, TypeError, "sinks must be a list", id="text-sinks"
        ),
        pytest.param(
            {"sinks": [np.nan]},
            ValueError,
            "sinks must contain finite scalar labels",
            id="nan-sink",
        ),
        pytest.param(
            {"sinks": [None]},
            TypeError,
            "sinks must contain scalar labels",
            id="none-sink",
        ),
        pytest.param(
            {"sinks": []},
            ValueError,
            "sinks must contain at least one label",
            id="no-sinks",
        ),
    ],
)
def test_fate_record_rejects_each_malformed_parameter(
    changes: dict[str, Any],
    error: type[Exception],
    message: str,
) -> None:
    with pytest.raises(error, match=message):
        validate_fate_parameters({**_FATE_RECORD, **changes})


@pytest.mark.parametrize(
    ("changes", "error", "message"),
    [
        pytest.param(
            {"normalization": {"log_transform": False}},
            ValueError,
            "normalization parameters are malformed",
            id="partial-normalization",
        ),
        pytest.param(
            {"normalization_method": "norm_lib_size"},
            TypeError,
            "normalization_method must be a mapping",
            id="method-name",
        ),
        pytest.param(
            {"normalization_method": {"module": "cytearc.assay.normalization"}},
            ValueError,
            "normalization_method is malformed",
            id="method-without-qualname",
        ),
        pytest.param(
            {"normalization_method": {"identity": ""}},
            ValueError,
            "normalization_method is malformed",
            id="blank-identity",
        ),
        pytest.param(
            {
                "normalization_method": {
                    "code": "",
                    "module": "__main__",
                    "qualname": "normalize",
                }
            },
            ValueError,
            "normalization_method is malformed",
            id="blank-code",
        ),
    ],
)
def test_marker_record_rejects_malformed_normalization(
    changes: dict[str, Any],
    error: type[Exception],
    message: str,
) -> None:
    with pytest.raises(error, match=message):
        validate_marker_parameters({**_MARKER_RECORD, **changes})


def test_marker_record_keeps_the_code_digest_of_a_custom_normalizer() -> None:
    # A normalizer defined outside CyteArc is identified by its code as well.
    method = {"code": "0f" * 16, "module": "__main__", "qualname": "normalize"}

    validated = validate_marker_parameters(
        {**_MARKER_RECORD, "normalization_method": method}
    )

    assert validated["normalization_method"] == method


def test_marker_record_of_an_assay_without_size_factor_is_valid() -> None:
    # Only RNA assays set a size factor; other assays record None.
    record = {**_MARKER_RECORD, "size_factor": None}

    assert validate_marker_parameters(record) == record


def test_each_marker_method_records_what_it_does() -> None:
    assert set(MARKER_SEARCHES) == {"correlation", "any_shape"}
    for method, record in (
        ("correlation", _MARKER_RECORD),
        ("any_shape", _SHAPE_MARKER_RECORD),
    ):
        assert validate_marker_parameters(record) == record
        assert recorded_marker_method(MARKER_SEARCHES, record) == method
        search = marker_search(MARKER_SEARCHES, method)
        assert search.methods.items() <= record.items()
    assert MARKER_SEARCHES["correlation"].payload == MARKER_PAYLOAD
    assert MARKER_SEARCHES["any_shape"].payload == (
        "mean_expression",
        "p_value",
        "p_value_adjusted",
        "log2_fold_change",
        "peak_pseudotime",
        "feature_names",
        "feature_ids",
    )


@pytest.mark.parametrize("method", ["any shape", "pearson", None, ["any_shape"]])
def test_an_unknown_marker_method_is_refused_by_name(method: Any) -> None:
    with pytest.raises(
        ValueError,
        match=re.escape(f"method must be 'correlation' or 'any_shape', got {method!r}"),
    ):
        marker_search(MARKER_SEARCHES, method)


@pytest.mark.parametrize(
    ("record", "changes", "message"),
    [
        (_SHAPE_MARKER_RECORD, {"n_bins": 40}, "n_bins must be 50"),
        (_SHAPE_MARKER_RECORD, {"window_size": 100}, "window_size must be 200"),
        (_SHAPE_MARKER_RECORD, {"window_fraction": 1}, "window_fraction must be 0.1"),
        (
            _SHAPE_MARKER_RECORD,
            {"p_value_method": "student_t"},
            "p_value_method must be 'f_distribution'",
        ),
        (
            _SHAPE_MARKER_RECORD,
            {"association_method": "pearson"},
            "does not match its persisted contract",
        ),
        (_MARKER_RECORD, {"n_bins": 50}, "does not match its persisted contract"),
        (
            _MARKER_RECORD,
            {"association_method": "spearman"},
            "association_method must be 'pearson' or 'profile_variance'",
        ),
    ],
    ids=[
        "bins",
        "window",
        "fraction",
        "p-values",
        "correlation",
        "bins-of-one",
        "neither",
    ],
)
def test_marker_record_rejects_settings_of_the_other_method(
    record: dict[str, Any], changes: dict[str, Any], message: str
) -> None:
    with pytest.raises(ValueError, match=re.escape(message)):
        validate_marker_parameters({**record, **changes})


def test_aggregation_record_accepts_only_supported_ann_spaces() -> None:
    cosine = validate_aggregation_parameters(
        {**_AGGREGATION_RECORD, "ann_params": {"space": "cosine", "M": 16}}
    )

    assert cosine["ann_params"] == {"space": "cosine", "M": 16}
    with pytest.raises(ValueError, match="ann_params.space is unsupported"):
        validate_aggregation_parameters(
            {**_AGGREGATION_RECORD, "ann_params": {"space": "hamming"}}
        )


_AUTO_AGGREGATION_RECORD = {
    **_AGGREGATION_RECORD,
    "n_neighbours": None,
    "n_clusters": "auto",
    "max_module_correlation": 0.85,
}


def test_aggregation_record_of_found_modules_keeps_its_limit() -> None:
    assert (
        validate_aggregation_parameters(_AUTO_AGGREGATION_RECORD)
        == _AUTO_AGGREGATION_RECORD
    )


@pytest.mark.parametrize(
    ("record", "changes", "message"),
    [
        pytest.param(
            _AGGREGATION_RECORD,
            {"max_module_correlation": 0.85},
            "does not match its persisted contract",
            id="limit-with-a-number",
        ),
        pytest.param(
            _AGGREGATION_RECORD,
            {"n_clusters": "auto", "n_neighbours": None},
            "does not match its persisted contract",
            id="auto-without-a-limit",
        ),
        pytest.param(
            _AUTO_AGGREGATION_RECORD,
            {"n_neighbours": 11},
            "records no neighbor graph",
            id="auto-with-neighbors",
        ),
        pytest.param(
            _AUTO_AGGREGATION_RECORD,
            {"ann_params": {"space": "l2"}},
            "records no neighbor graph",
            id="auto-with-a-distance",
        ),
        pytest.param(
            _AUTO_AGGREGATION_RECORD,
            {"nan_cluster_value": 1},
            "nan_cluster_value must be below 1",
            id="auto-with-a-module-as-missing",
        ),
        pytest.param(
            _AUTO_AGGREGATION_RECORD,
            {"max_module_correlation": 1.0},
            "max_module_correlation must be less than 1.0",
            id="limit-of-one",
        ),
    ],
)
def test_aggregation_record_rejects_settings_of_the_other_way(
    record: dict[str, Any], changes: dict[str, Any], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        validate_aggregation_parameters({**record, **changes})


# Stored payloads


_RECORD_ATTRIBUTES = {
    "artifact_id": "a" * 64,
    "kind": "test_payload",
    "provenance": {},
    "execution_options": {},
    "created_at_ns": 1,
    "cytearc_version": "test",
    "complete": True,
}


def _refresh_fingerprint(group: zarr.Group, names: tuple[str, ...]) -> None:
    group.attrs["payload_fingerprint"] = fingerprint_stored_arrays(group, names)


def _payload_group(
    payload: dict[str, Any],
    names: tuple[str, ...],
    *,
    chunk_rows: int | None = None,
    **attributes: Any,
) -> zarr.Group:
    """Store a complete candidate payload fingerprinted over ``names``."""
    group = zarr.open_group(store=MemoryStore(), mode="w").create_group("candidate")
    for name, raw in payload.items():
        values = np.asarray(raw)
        chunks = "auto" if chunk_rows is None else (chunk_rows, *values.shape[1:])
        group.create_array(name, data=values, chunks=chunks)
    group.attrs.update({**_RECORD_ATTRIBUTES, **attributes})
    _refresh_fingerprint(group, names)
    return group


def test_true_indices_are_gathered_across_blocks_without_true_values() -> None:
    root = zarr.open_group(store=MemoryStore(), mode="w")
    valid = root.create_array(
        "valid",
        data=np.array([True, False, False, False, True]),
        chunks=(2,),
    )

    indices = true_array_indices(valid)

    np.testing.assert_array_equal(indices, [0, 4])
    assert indices.dtype == np.int64


def test_pseudotime_payload_validation_spans_blocks_without_scored_cells() -> None:
    valid = np.array([True, True, False, False, True, True])
    group = _payload_group(
        {
            "pseudotime": np.array([0.0, 0.4, np.nan, np.nan, 0.6, 1.0]),
            "valid": valid,
        },
        PSEUDOTIME_PAYLOAD,
        chunk_rows=2,
    )
    arguments = {"n_cells": 6, "min_max_normalized": True, "expected_valid": valid}
    assert pseudotime_payload_is_valid(group, **arguments)

    # An unscored cell must keep its NaN placeholder.
    group["pseudotime"][2] = 0.5
    _refresh_fingerprint(group, PSEUDOTIME_PAYLOAD)
    assert not pseudotime_payload_is_valid(group, **arguments)


def _replace_and_refresh(
    names: tuple[str, ...],
    name: str,
    values: np.ndarray,
) -> Callable[[zarr.Group], None]:
    def replace(group: zarr.Group) -> None:
        _replace_array(group, name, values)
        _refresh_fingerprint(group, names)

    return replace


def _set_and_refresh(
    names: tuple[str, ...],
    name: str,
    index: int,
    value: Any,
) -> Callable[[zarr.Group], None]:
    def change(group: zarr.Group) -> None:
        group[name][index] = value
        _refresh_fingerprint(group, names)

    return change


def _delete_validity(group: zarr.Group) -> None:
    del group["valid"]


def _validity_as_group(group: zarr.Group) -> None:
    del group["valid"]
    group.create_group("valid")


_PSEUDOTIME_ARRAY_TAMPERS: dict[str, Callable[[zarr.Group], None]] = {
    "missing-validity": _delete_validity,
    "validity-group": _validity_as_group,
    "short-values": _replace_and_refresh(
        PSEUDOTIME_PAYLOAD, "pseudotime", np.array([0.0, 1.0])
    ),
    "integer-validity": _replace_and_refresh(
        PSEUDOTIME_PAYLOAD, "valid", np.ones(3, dtype=np.int8)
    ),
}


@pytest.mark.parametrize("tamper", sorted(_PSEUDOTIME_ARRAY_TAMPERS))
def test_pseudotime_payload_requires_its_exact_arrays(tamper: str) -> None:
    valid = np.ones(3, dtype=bool)
    group = _payload_group(
        {"pseudotime": np.array([0.0, 0.5, 1.0]), "valid": valid},
        PSEUDOTIME_PAYLOAD,
    )
    arguments = {"n_cells": 3, "min_max_normalized": True, "expected_valid": valid}
    assert pseudotime_payload_is_valid(group, **arguments)

    _PSEUDOTIME_ARRAY_TAMPERS[tamper](group)
    assert not pseudotime_payload_is_valid(group, **arguments)


_FATE_LABELS = np.array(["A", "mid", "B", "mid", "A", "B"], dtype=object)
_FATE_VALID = np.ones(6, dtype=bool)
_FATE_PROBABILITIES = np.array(
    [[1.0, 0.0], [0.4, 0.6], [0.0, 1.0], [0.7, 0.3], [1.0, 0.0], [0.0, 1.0]],
    dtype=np.float32,
)


def _fate_group(*, chunk_rows: int | None = None) -> zarr.Group:
    return _payload_group(
        {"probabilities": _FATE_PROBABILITIES, "valid": _FATE_VALID},
        FATE_PAYLOAD,
        chunk_rows=chunk_rows,
    )


def _fate_is_valid(group: zarr.Group, sink_values: np.ndarray = _FATE_LABELS) -> bool:
    return fate_payload_is_valid(
        group,
        n_cells=6,
        n_sinks=2,
        expected_valid=_FATE_VALID,
        sink_values=sink_values,
        sink_labels=["A", "B"],
    )


def test_fate_payload_validation_spans_blocks_without_boundary_cells() -> None:
    # The first two-row block holds no B cell and the second no A cell.
    assert _fate_is_valid(_fate_group(chunk_rows=2))


def test_fate_payload_requires_a_valid_boundary_cell_for_every_sink() -> None:
    relabeled = np.where(_FATE_LABELS == "B", "C", _FATE_LABELS)

    assert not _fate_is_valid(_fate_group(), sink_values=relabeled)


_FATE_PAYLOAD_TAMPERS: dict[str, Callable[[zarr.Group], None]] = {
    "unknown-attribute": lambda group: group.attrs.update({"schema_version": 1}),
    "extra-array": lambda group: group.create_array("notes", data=np.zeros(6)),
    # A scalar array cannot be fingerprinted, so the comparison fails closed.
    "scalar-validity": lambda group: _replace_array(group, "valid", np.array(True)),
    "third-sink-column": _replace_and_refresh(
        FATE_PAYLOAD,
        "probabilities",
        np.hstack([_FATE_PROBABILITIES, np.zeros((6, 1), dtype=np.float32)]),
    ),
    "shifted-validity": _replace_and_refresh(
        FATE_PAYLOAD, "valid", np.array([True] * 5 + [False])
    ),
    "unnormalized-row": _set_and_refresh(
        FATE_PAYLOAD, "probabilities", 1, np.array([0.4, 0.7], dtype=np.float32)
    ),
}


@pytest.mark.parametrize("tamper", sorted(_FATE_PAYLOAD_TAMPERS))
def test_fate_payload_rejects_each_tampered_array(tamper: str) -> None:
    group = _fate_group()
    assert _fate_is_valid(group)

    _FATE_PAYLOAD_TAMPERS[tamper](group)
    assert not _fate_is_valid(group)


def _marker_payload() -> tuple[zarr.Group, Callable[[], bool]]:
    group = _payload_group(
        {
            "r_value": np.array([0.5, np.nan, -0.4]),
            "p_value": np.array([0.01, np.nan, 0.02]),
            "p_value_adjusted": np.array([0.02, np.nan, 0.03]),
            "feature_names": np.array(["g0", "g1", "g2"]),
            "feature_ids": np.array(["id0", "id1", "id2"]),
        },
        MARKER_PAYLOAD,
    )
    ids = fingerprint_stored_strings(group["feature_ids"])
    names = fingerprint_stored_strings(group["feature_names"])

    def is_valid() -> bool:
        return marker_payload_is_valid(
            group,
            n_features=3,
            selected_features=np.array([0, 2]),
            expected_feature_ids_fingerprint=ids,
            expected_feature_names_fingerprint=names,
        )

    return group, is_valid


_MARKER_PAYLOAD_TAMPERS: dict[str, Callable[[zarr.Group], None]] = {
    "unknown-attribute": lambda group: group.attrs.update({"schema_version": 1}),
    "integer-correlations": _replace_and_refresh(
        MARKER_PAYLOAD, "r_value", np.array([1, 0, -1])
    ),
    "undecodable-ids": _replace_and_refresh(
        MARKER_PAYLOAD,
        "feature_ids",
        np.array([b"\xff", b"id1", b"id2"], dtype="S3"),
    ),
    "correlation-above-one": _set_and_refresh(MARKER_PAYLOAD, "r_value", 0, 1.5),
    "p-value-above-one": _set_and_refresh(MARKER_PAYLOAD, "p_value", 2, 1.5),
}


# Byte-string identities exercise decoding, which Zarr warns has no V3 spec.
@pytest.mark.filterwarnings("ignore::zarr.errors.UnstableSpecificationWarning")
@pytest.mark.parametrize("tamper", sorted(_MARKER_PAYLOAD_TAMPERS))
def test_marker_payload_rejects_each_tampered_array(tamper: str) -> None:
    group, is_valid = _marker_payload()
    assert is_valid()

    _MARKER_PAYLOAD_TAMPERS[tamper](group)
    assert not is_valid()


def _shape_marker_payload(
    chunk_rows: int | None = None,
) -> tuple[zarr.Group, Callable[..., bool]]:
    """Store changes of features 0, 2 and 3 of four, of which feature 2 was not tested."""
    payload = MARKER_SEARCHES["any_shape"].payload
    group = _payload_group(
        {
            "mean_expression": np.array([0.5, np.nan, 0.0, 2.0]),
            "p_value": np.array([0.01, np.nan, np.nan, 1.0]),
            "p_value_adjusted": np.array([0.02, np.nan, np.nan, 1.0]),
            "log2_fold_change": np.array([1.5, np.nan, np.nan, 0.0]),
            "peak_pseudotime": np.array([0.9, np.nan, np.nan, 0.1]),
            "feature_names": np.array(["g0", "g1", "g2", "g3"]),
            "feature_ids": np.array(["id0", "id1", "id2", "id3"]),
        },
        payload,
        chunk_rows=chunk_rows,
    )
    ids = fingerprint_stored_strings(group["feature_ids"])
    names = fingerprint_stored_strings(group["feature_names"])

    def is_valid(**changes: Any) -> bool:
        arguments = {
            "payload": payload,
            "n_features": 4,
            "selected_features": np.array([0, 2, 3]),
            "expected_feature_ids_fingerprint": ids,
            "expected_feature_names_fingerprint": names,
        }
        return marker_payload_is_valid(group, **(arguments | changes))

    return group, is_valid


_SHAPE = MARKER_SEARCHES["any_shape"].payload
_SHAPE_MARKER_TAMPERS: dict[str, Callable[[zarr.Group], None]] = {
    "unknown-attribute": lambda group: group.attrs.update({"schema_version": 1}),
    "changed-value": lambda group: group["p_value"].__setitem__(0, 0.011),
    "extra-array": lambda group: group.create_array("r_value", data=np.zeros(4)),
    "integer-means": _replace_and_refresh(
        _SHAPE, "mean_expression", np.array([1, 0, 0, 2])
    ),
    "undecodable-ids": _replace_and_refresh(
        _SHAPE, "feature_ids", np.array([b"\xff", b"id1", b"id2", b"id3"], dtype="S3")
    ),
    "value-of-unselected-feature": _set_and_refresh(_SHAPE, "mean_expression", 1, 0.5),
    "peak-without-a-test": _set_and_refresh(_SHAPE, "peak_pseudotime", 2, 0.5),
    "adjusted-above-one": _set_and_refresh(_SHAPE, "p_value_adjusted", 3, 1.5),
}


@pytest.mark.filterwarnings("ignore::zarr.errors.UnstableSpecificationWarning")
@pytest.mark.parametrize("chunk_rows", [None, 1])
@pytest.mark.parametrize("tamper", sorted(_SHAPE_MARKER_TAMPERS))
def test_shape_marker_payload_rejects_each_tampered_array(
    tamper: str, chunk_rows: int | None
) -> None:
    group, is_valid = _shape_marker_payload(chunk_rows)
    assert is_valid()

    _SHAPE_MARKER_TAMPERS[tamper](group)
    assert not is_valid()


@pytest.mark.filterwarnings("ignore::zarr.errors.UnstableSpecificationWarning")
def test_shape_marker_payload_must_match_its_features_and_method() -> None:
    _, is_valid = _shape_marker_payload()

    assert is_valid()
    assert not is_valid(selected_features=np.array([0, 2]))
    assert not is_valid(selected_features=np.array([0, 1, 2, 3]))
    assert not is_valid(n_features=5)
    assert not is_valid(expected_feature_names_fingerprint="0" * 64)
    assert not is_valid(payload=MARKER_PAYLOAD)


def _aggregation_payload(
    *,
    chunk_rows: int | None = None,
    found_modules: bool = False,
    space: str = "l2",
    n_neighbors: int | None = 1,
    n_clusters: int = 2,
) -> tuple[zarr.Group, Callable[[], bool]]:
    """Store features 0, 2 and 3 of four, with feature 2 excluded from modules.

    With ``found_modules``, the record is of ``n_clusters="auto"``, which has
    no distance ``space`` and says how each feature changes. Feature 2 was not
    tested.
    """
    missing = np.nan
    statistics = {
        "mean_expression": np.array([1.5, 0.0, 2.0]),
        "p_value": np.array([1e-6, missing, 1e-4]),
        "p_value_adjusted": np.array([2e-6, missing, 1e-4]),
        "log2_fold_change": np.array([1.5, missing, 0.5]),
        "peak_pseudotime": np.array([0.25, missing, 0.75]),
    }
    group = _payload_group(
        {
            **(statistics if found_modules else {}),
            "data": np.array([[0.0, 1.0], [0.0, 0.0], [1.0, 0.0]]),
            "feature_indices": np.array([0, 2, 3], dtype=np.uint64),
            "valid_features": np.array([True, False, True]),
            "feature_clusters": np.array([1, -1, 2]),
            "cluster_values": np.array([1, -1, -1, 2]),
            "feature_names": np.array(["g0", "g1", "g2", "g3"]),
            "feature_ids": np.array(["id0", "id1", "id2", "id3"]),
        },
        aggregation_payload("auto" if found_modules else n_clusters),
        chunk_rows=chunk_rows,
        input_fingerprints=["cells", "features", "ordering"],
        nan_cluster_value=-1,
        effective_window=2,
        effective_bins=2,
    )
    ids = fingerprint_stored_strings(group["feature_ids"])
    names = fingerprint_stored_strings(group["feature_names"])

    def is_valid() -> bool:
        return aggregation_payload_is_valid(
            group,
            n_features=4,
            selected_features=np.array([0, 2, 3]),
            n_bins=2,
            n_clusters="auto" if found_modules else n_clusters,
            n_neighbors=None if found_modules else n_neighbors,
            nan_cluster_value=-1,
            ann_params={}
            if found_modules
            else {**resolve_aggregation_ann_params(None, dim=2), "space": space},
            expected_input_fingerprints=["cells", "features", "ordering"],
            expected_feature_ids_fingerprint=ids,
            expected_feature_names_fingerprint=names,
            effective_window=2,
        )

    return group, is_valid


def test_aggregation_payload_validation_spans_unselected_feature_blocks() -> None:
    # One-row blocks put the unselected feature 1 in a block of its own.
    _group, is_valid = _aggregation_payload(chunk_rows=1)

    assert is_valid()


@pytest.mark.parametrize(
    ("n_neighbors", "n_clusters"),
    [(None, 2), (2, 2), (1, 3)],
    ids=["no neighbors", "as many neighbors as features", "more modules than features"],
)
def test_aggregation_payload_needs_a_graph_and_a_number_that_its_features_allow(
    n_neighbors: int | None, n_clusters: int
) -> None:
    _group, is_valid = _aggregation_payload(
        n_neighbors=n_neighbors, n_clusters=n_clusters
    )

    assert not is_valid()


def test_aggregation_payload_of_an_unknown_distance_is_not_valid() -> None:
    _group, is_valid = _aggregation_payload(space="hamming")

    assert not is_valid()


def _keep_one_valid_feature(
    group: zarr.Group, names: tuple[str, ...] = AGGREGATION_PAYLOAD
) -> None:
    group["valid_features"][2] = False
    group["data"][2] = np.zeros(2)
    group["feature_clusters"][2] = -1
    group["cluster_values"][3] = -1
    _refresh_fingerprint(group, names)


_AGGREGATION_PAYLOAD_TAMPERS: dict[str, Callable[[zarr.Group], None]] = {
    "unknown-attribute": lambda group: group.attrs.update({"schema_version": 1}),
    "signed-feature-indices": _replace_and_refresh(
        AGGREGATION_PAYLOAD, "feature_indices", np.array([0, 2, 3], dtype=np.int64)
    ),
    "other-input-fingerprints": lambda group: group.attrs.update(
        {"input_fingerprints": ["cells", "features", "reordered"]}
    ),
    "other-unassigned-value": lambda group: group.attrs.update(
        {"nan_cluster_value": -2}
    ),
    "other-window": lambda group: group.attrs.update({"effective_window": 3}),
    "other-bins": lambda group: group.attrs.update({"effective_bins": 3}),
    "undecodable-names": _replace_and_refresh(
        AGGREGATION_PAYLOAD,
        "feature_names",
        np.array([b"g0", b"\xff", b"g2", b"g3"], dtype="S2"),
    ),
    "renamed-feature": _replace_and_refresh(
        AGGREGATION_PAYLOAD,
        "feature_names",
        np.array(["g0", "renamed", "g2", "g3"]),
    ),
    "values-for-excluded-feature": _set_and_refresh(
        AGGREGATION_PAYLOAD, "data", 1, np.array([0.5, 0.0])
    ),
    "one-valid-feature": _keep_one_valid_feature,
    "relabeled-module": _set_and_refresh(AGGREGATION_PAYLOAD, "cluster_values", 0, 2),
}


@pytest.mark.filterwarnings("ignore::zarr.errors.UnstableSpecificationWarning")
@pytest.mark.parametrize("tamper", sorted(_AGGREGATION_PAYLOAD_TAMPERS))
def test_aggregation_payload_rejects_each_tampered_record(tamper: str) -> None:
    group, is_valid = _aggregation_payload()
    assert is_valid()

    _AGGREGATION_PAYLOAD_TAMPERS[tamper](group)
    assert not is_valid()


def _label_modules(group: zarr.Group, first: int, last: int) -> None:
    group["feature_clusters"][:] = np.array([first, -1, last])
    group["cluster_values"][:] = np.array([first, -1, -1, last])
    _refresh_fingerprint(group, FOUND_AGGREGATION_PAYLOAD)


@pytest.mark.filterwarnings("ignore::zarr.errors.UnstableSpecificationWarning")
@pytest.mark.parametrize("chunk_rows", [None, 1])
def test_aggregation_payload_of_found_modules_numbers_them_without_a_gap(
    chunk_rows: int | None,
) -> None:
    group, is_valid = _aggregation_payload(chunk_rows=chunk_rows, found_modules=True)
    assert is_valid()

    for first, last, valid in (
        (2, 1, True),
        (1, 1, True),
        (1, 3, False),
        (2, 2, False),
        (1, 4, False),
        (0, 1, False),
    ):
        _label_modules(group, first, last)
        assert is_valid() is valid, (first, last)

    _label_modules(group, 1, 2)
    _keep_one_valid_feature(group, FOUND_AGGREGATION_PAYLOAD)
    assert not is_valid()


@pytest.mark.filterwarnings("ignore::zarr.errors.UnstableSpecificationWarning")
@pytest.mark.parametrize("chunk_rows", [None, 1])
@pytest.mark.parametrize(
    ("row", "changes", "valid"),
    [
        # A tested feature that does not change, and one without a ratio.
        (
            1,
            {
                "mean_expression": 0.3,
                "p_value": 0.5,
                "p_value_adjusted": 0.5,
                "log2_fold_change": 0.0,
                "peak_pseudotime": 0.5,
            },
            True,
        ),
        (0, {"log2_fold_change": np.nan}, True),
        (0, {"p_value": 0.0, "p_value_adjusted": 0.0}, True),
        # Every selected feature has a mean.
        (0, {"mean_expression": np.nan}, False),
        (1, {"mean_expression": np.inf}, False),
        # A feature that was not tested does not change, and has nothing else.
        (0, dict.fromkeys(CHANGE_STATISTICS[1:], np.nan), False),
        (1, {"p_value_adjusted": 0.5}, False),
        (1, {"log2_fold_change": 0.0}, False),
        (1, {"peak_pseudotime": 0.5}, False),
        # A tested one has both p-values, which are probabilities, and a peak.
        (2, {"p_value_adjusted": np.nan}, False),
        (2, {"p_value_adjusted": 5e-5}, False),
        (
            1,
            {
                "mean_expression": 0.3,
                "p_value": 0.5,
                "p_value_adjusted": 1.5,
                "log2_fold_change": 0.0,
                "peak_pseudotime": 0.5,
            },
            False,
        ),
        (2, {"p_value": -1e-4}, False),
        (2, {"peak_pseudotime": np.nan}, False),
        (2, {"peak_pseudotime": np.inf}, False),
        (2, {"log2_fold_change": -0.5}, False),
        (2, {"log2_fold_change": np.inf}, False),
        # The features with a module are those whose adjusted p-value is at
        # most 0.01.
        (0, {"p_value_adjusted": 0.01}, True),
        (0, {"p_value_adjusted": 0.0101}, False),
        (
            1,
            {
                "p_value": 0.005,
                "p_value_adjusted": 0.01,
                "log2_fold_change": 1.0,
                "peak_pseudotime": 0.5,
            },
            False,
        ),
    ],
)
def test_aggregation_payload_of_found_modules_checks_how_its_features_change(
    chunk_rows: int | None, row: int, changes: dict[str, float], valid: bool
) -> None:
    group, is_valid = _aggregation_payload(chunk_rows=chunk_rows, found_modules=True)
    for name, value in changes.items():
        group[name][row] = value
    _refresh_fingerprint(group, FOUND_AGGREGATION_PAYLOAD)

    assert is_valid() is valid


@pytest.mark.filterwarnings("ignore::zarr.errors.UnstableSpecificationWarning")
@pytest.mark.parametrize("name", CHANGE_STATISTICS)
def test_aggregation_payload_of_found_modules_needs_each_statistic(name: str) -> None:
    group, is_valid = _aggregation_payload(found_modules=True)
    assert is_valid()

    for values in (np.zeros(3, dtype=np.int64), np.zeros(2)):
        _replace_array(group, name, values)
        _refresh_fingerprint(group, FOUND_AGGREGATION_PAYLOAD)
        assert not is_valid()
    del group[name]
    assert not is_valid()


def test_the_aggregation_payload_of_a_number_of_modules_is_what_it_was() -> None:
    # Aggregations saved by earlier releases are read with this list.
    assert aggregation_payload(10) == (
        "data",
        "feature_indices",
        "valid_features",
        "feature_clusters",
        "cluster_values",
        "feature_names",
        "feature_ids",
    )


@pytest.mark.parametrize("reused", [False, True], ids=["computed", "reused"])
def test_scoring_a_pseudotime_is_refused_before_its_graph_is_read(
    monkeypatch, reused: bool
) -> None:
    # A pseudotime finds its graph's components before it knows whether a
    # saved one matches, so a call that reuses one reads the graph too, and
    # both check the graph's load and the solve before they read it.
    trajectory = _trajectory_store(np.eye(40, k=1) + np.eye(40, k=2))
    store = trajectory.store
    source_sink = pd.Series(np.r_[-1.0, np.zeros(38), 1.0], index=trajectory.cell_ids)
    saved = store.trajectory.pseudotime(trajectory.graph, ss_vec=source_sink)
    reads = _count_calls(monkeypatch, store, "_store_to_sparse")
    options = {} if reused else {"invalidate_cache": True}
    _set_budget(store, 1)
    with pytest.raises(MemoryBudgetError) as refused:
        store.trajectory.pseudotime(trajectory.graph, ss_vec=source_sink, **options)
    assert str(refused.value).startswith(
        "Calculating a pseudotime of 40 cells needs about"
    )
    assert reads == {}
    assert trajectory.artifacts("pseudotime") == [saved]
    # The budgets that the refusals name run the call, which reads the graph
    # once.
    budget = refused.value.needed_bytes
    for _ in range(3):
        _set_budget(store, budget)
        try:
            ref = store.trajectory.pseudotime(
                trajectory.graph, ss_vec=source_sink, **options
            )
            break
        except MemoryBudgetError as larger:
            budget = larger.needed_bytes
    assert reads == {"_store_to_sparse": 1}
    assert (ref == saved) is reused


def test_a_graph_of_no_cells_is_read_without_a_budget_check() -> None:
    # A graph payload emptied after its lineage was written holds nothing to
    # load, so its readers skip the graph's check, under a budget of one
    # byte, and refuse it in their own words or read an empty graph.
    emptied = _trajectory_store(_y_graph())
    _empty_graph_payload(emptied)
    store = emptied.store
    _set_budget(store, 1)
    assert store.graph.load(emptied.graph).shape == (0, 0)
    # Potency checks its smoothing before it reads the counts.
    store._require_potency_smoothing_budget(emptied.graph, held_bytes=0)
    assert store._smoothed_potency(emptied.graph, np.zeros(0), 0.9).shape == (0,)
    with pytest.raises(ValueError, match="Graph cell count does not match"):
        store.imputation.diffusion(emptied.graph, t=1, invalidate_cache=True)
    # A graph of cells checks its use_k against its k before it is read.
    trajectory = _trajectory_store(_y_graph())
    for use_k in (0, 3):
        with pytest.raises(ValueError, match="use_k must be between 1 and"):
            trajectory.store.graph.load(trajectory.graph, use_k=use_k)
