import math
import re
import warnings

import numpy as np
import pandas as pd
import pytest
import zarr
from scipy.sparse import csr_matrix

from cytearc.trajectory.feature_dynamics import (
    aggregate_feature_profiles,
    knn_clustering,
    nearest_feature_profiles,
)
from cytearc.trajectory.feature_dynamics import (
    scatter_feature_clusters as _scatter_feature_clusters,
    validate_pseudotime_regressor as _validated_pseudotime_regressor,
)
from cytearc.trajectory.pseudotime import (
    make_source_sink_vector as _make_source_sink_vector,
    random_walk_laplacian_transpose as _random_walk_laplacian_transpose,
    select_pseudotime_component as _select_pseudotime_component,
    truncated_pba_potential as _truncated_pba_potential,
    validate_source_sink_labels as _validate_source_sink_labels,
    validate_source_sink_vector as _validate_source_sink_vector,
)
from cytearc.trajectory.parameters import AGGREGATION_ANN_DEFAULTS
from cytearc.trajectory.results import PseudotimeMarkerResult
from tests.storage_helpers import by_cell_id, graph_rows
from tests.memory_helpers import held_within_charge
from tests.perturbation_helpers import use_python_kernels


def _metadata_values(table):
    return {
        column: np.asarray(table.fetch_all(column)).copy() for column in table.columns
    }


@pytest.fixture(scope="module")
def few_features(datastore, detected_features):
    """Forty detected features: enough for each check, and quick to analyze."""
    from cytearc.storage.artifacts import artifact_group

    detected = np.asarray(
        artifact_group(datastore.zw, detected_features)["values"][:], dtype=bool
    )
    return datastore.features.snapshot(
        from_assay="RNA",
        feature_indexes=np.flatnonzero(detected)[:40].tolist(),
    )


def _pearson_markers(datastore, pseudotime, feature_indices, normalization):
    """Correlate lib-size normalized counts with pseudotime over scored cells."""
    from cytearc.storage.selections import read_stored_selection_indices

    scored = datastore.trajectory.load_pseudotime(pseudotime)
    cells = read_stored_selection_indices(
        datastore.zw,
        scored.cell_selection,
        kind="cell_selection",
        scope="datastore",
        assay=None,
        table_path="cellData",
    )[scored.valid]
    counts = np.asarray(
        datastore.RNA.rawData._backing.oindex[cells, feature_indices],
        dtype=np.float64,
    )
    totals = np.asarray(datastore.cells.fetch_all("RNA_nCounts"), dtype=np.float64)
    values = counts / totals[cells, np.newaxis] * normalization["size_factor"]
    if normalization["log_transform"]:
        values = np.log1p(values)
    ptime = scored.values[scored.valid]
    return np.array(
        [np.corrcoef(column, ptime)[0, 1] for column in values.T], dtype=np.float64
    )


def _assert_metadata_unchanged(table, before):
    assert set(table.columns) == set(before)
    for column, values in before.items():
        np.testing.assert_array_equal(table.fetch_all(column), values)


def test_source_sink_vector_supports_one_sided_supervision():
    labels = pd.Series(["source", "source", "other", "other"])
    vector = _make_source_sink_vector(labels, ["source"], [])

    np.testing.assert_array_equal(vector, [-1.0, -1.0, 1.0, 1.0])
    assert vector.sum() == pytest.approx(0.0)


def test_source_sink_labels_reject_missing_and_overlap():
    labels = pd.Series(["a", "b", "c"])

    with pytest.raises(ValueError, match="overlap"):
        _validate_source_sink_labels(labels, ["a"], ["a"], "test cells")
    with pytest.raises(ValueError, match="Missing sources"):
        _validate_source_sink_labels(labels, ["missing"], [], "test cells")


def test_source_sink_labels_refuse_labels_that_print_otherwise_than_they_compare():
    # 1, 1.0 and True compare equal, so a sink of 1 would take all six of
    # their cells, and balance the vector over the two cells of u alone.
    merged = pd.Series([1, 1, 1.0, 1.0, True, True, 2, 2, "u", "u"], dtype=object)
    found = (
        "labels holds values that would form one label but print differently, such "
        "as 1, 1.0 and True; convert them to text, or to one type, first"
    )

    with pytest.raises(ValueError, match=re.escape(found)):
        _make_source_sink_vector(merged, [2], [1])
    with pytest.raises(ValueError, match=re.escape(found)):
        _validate_source_sink_labels(merged, [2], [1], "test cells")
    # Labels of two types that print apart mark their own cells.
    mixed = pd.Series(["a", "a", 1, 1, 2.5, 2.5], dtype=object)
    vector = _make_source_sink_vector(mixed, [1], [2.5])
    np.testing.assert_array_equal(vector, [0.0, 0.0, -1.0, -1.0, 1.0, 1.0])


def test_source_sink_vector_rejects_unbalanced_and_nonfinite_values():
    for values, message in (
        (np.array([-2.0, 1.0]), "The values in ss_vec must sum to zero"),
        (np.array([-1.0, 2.0]), "The values in ss_vec must sum to zero"),
        # The tolerance scales with the vector, so a rounding residue passes
        # but a residue of the same size on a unit vector does not.
        (np.array([-1.0, 1.0 + 1e-9]), "The values in ss_vec must sum to zero"),
        (np.array([-1.0, np.nan]), "ss_vec must contain only finite values"),
        (np.array([-1.0, np.inf]), "ss_vec must contain only finite values"),
    ):
        with pytest.raises(ValueError, match=message):
            _validate_source_sink_vector(values, 2, "ss_vec")
    with pytest.raises(TypeError, match="ss_vec must contain numeric values"):
        _validate_source_sink_vector(np.array(["source", "sink"]), 2, "ss_vec")

    column = _validate_source_sink_vector(
        np.array([[-1.0], [1.0]]),
        2,
        "ss_vec",
    )
    np.testing.assert_array_equal(column, [-1.0, 1.0])
    balanced = _validate_source_sink_vector(
        np.array([-1e12, 1e12 + 1e-3]),
        2,
        "ss_vec",
    )
    np.testing.assert_array_equal(balanced, [-1e12, 1e12 + 1e-3])


def test_source_sink_vector_rejects_wrong_shapes():
    for values, message in (
        (np.zeros((2, 2)), r"must be one-dimensional or have shape \(2, 1\)"),
        (np.zeros((1, 2)), r"must be one-dimensional or have shape \(2, 1\)"),
        (np.zeros(3), r"Size mismatch between ss_vec \(3\) and graph \(2\)"),
    ):
        with pytest.raises(ValueError, match=message):
            _validate_source_sink_vector(values, 2, "ss_vec")


def test_raw_source_sink_scoring_round_trips_and_validates_snapshot(
    datastore,
    connectivity_graph,
):
    from scipy.sparse.csgraph import connected_components

    from cytearc.storage.artifacts import ArtifactRef, artifact_group

    graph = datastore.graph.load(
        connectivity_graph,
        symmetric=True,
        upper_only=False,
    )
    _, components = connected_components(graph, directed=False)
    component_sizes = np.bincount(components)
    retained = np.flatnonzero(components == int(np.argmax(component_sizes)))
    source_sink = np.zeros(graph.shape[0], dtype=np.float64)
    source_sink[retained[0]] = -1.0
    source_sink[retained[-1]] = 1.0

    with pytest.raises(TypeError, match="min_max_norm_ptime"):
        datastore.trajectory.pseudotime(
            connectivity_graph,
            ss_vec=by_cell_id(
                datastore.cells,
                source_sink,
                rows=graph_rows(datastore, connectivity_graph),
            ),
            min_max_norm_ptime=1,
        )

    ref = datastore.trajectory.pseudotime(
        connectivity_graph,
        ss_vec=by_cell_id(
            datastore.cells,
            source_sink,
            rows=graph_rows(datastore, connectivity_graph),
        ),
    )
    result = datastore.trajectory.load_pseudotime(ref)
    assert result.graph == connectivity_graph
    np.testing.assert_array_equal(
        result.valid, components == np.argmax(component_sizes)
    )

    status = datastore.artifacts.inspect(ref)
    snapshot = ArtifactRef.from_dict(status.inputs["source_sink"])
    snapshot_status = datastore.artifacts.inspect(snapshot)
    assert snapshot_status.operation == "snapshot_pseudotime_source_sink"
    assert snapshot_status.parameters == {"shape": [graph.shape[0]]}
    np.testing.assert_array_equal(
        artifact_group(datastore.zw, snapshot)["values"][:],
        source_sink,
    )

    snapshot_group = artifact_group(datastore.zw, snapshot)
    original_provenance = dict(snapshot_group.attrs["provenance"])
    corrupted = dict(original_provenance)
    corrupted["parameters"] = {"shape": [graph.shape[0], 1]}
    snapshot_group.attrs["provenance"] = corrupted
    try:
        with pytest.raises(ValueError, match="snapshot is invalid"):
            datastore.trajectory.load_pseudotime(ref)
    finally:
        snapshot_group.attrs["provenance"] = original_provenance

    datastore.trajectory.load_pseudotime(ref)


def test_raw_source_sink_scoring_owns_the_vector_before_validation_and_snapshot(
    datastore,
    connectivity_graph,
    monkeypatch,
):
    import cytearc.datastore._operations.trajectory as trajectory_operations
    from scipy.sparse.csgraph import connected_components

    graph = datastore.graph.load(
        connectivity_graph,
        symmetric=True,
        upper_only=False,
    )
    _, components = connected_components(graph, directed=False)
    component_sizes = np.bincount(components)
    retained = np.flatnonzero(components == int(np.argmax(component_sizes)))
    source_sink = np.zeros(graph.shape[0], dtype=np.float64)
    source_sink[retained[0]] = -1.0
    source_sink[retained[-1]] = 1.0
    expected = source_sink.copy()
    original_validator = trajectory_operations._validate_source_sink_vector_impl
    original_solve = trajectory_operations._solve_pseudotime_impl
    received: list[np.ndarray] = []

    def mutate_caller_after_validation(values, n_cells, context):
        validated = original_validator(values, n_cells, context)
        if context == "ss_vec":
            source_sink[:] *= -1.0
        return validated

    def capture_source_sink(component, **parameters):
        received.append(np.array(component.source_sink_vector, copy=True))
        return original_solve(component, **parameters)

    monkeypatch.setattr(
        trajectory_operations,
        "_validate_source_sink_vector_impl",
        mutate_caller_after_validation,
    )
    monkeypatch.setattr(
        trajectory_operations,
        "_solve_pseudotime_impl",
        capture_source_sink,
    )
    ref = datastore.trajectory.pseudotime(
        connectivity_graph,
        ss_vec=by_cell_id(
            datastore.cells,
            source_sink,
            rows=graph_rows(datastore, connectivity_graph),
        ),
        invalidate_cache=True,
    )
    result = datastore.trajectory.load_pseudotime(ref)

    assert len(received) == 1
    np.testing.assert_array_equal(received[0], expected[result.valid])
    np.testing.assert_array_equal(source_sink, -expected)


def test_fully_labeled_cells_balance_only_with_as_many_sources_as_sinks():
    labels = pd.Series(["source", "sink", "sink", "source"])
    np.testing.assert_array_equal(
        _make_source_sink_vector(labels, ["source"], ["sink"]), [-1.0, 1.0, 1.0, -1.0]
    )
    with pytest.raises(
        ValueError, match=r"All selected cells are labeled .*sources: 1, sinks: 2"
    ):
        _make_source_sink_vector(labels[:3], ["source"], ["sink"])


def test_largest_component_selection_is_deterministic_on_ties():
    adjacency = np.zeros((6, 6), dtype=float)
    for start in (0, 3):
        adjacency[start, start + 1] = adjacency[start + 1, start] = 1.0
        adjacency[start + 1, start + 2] = adjacency[start + 2, start + 1] = 1.0
    selected_indices = np.array([10, 11, 12, 1, 2, 3])

    retained, sizes = _select_pseudotime_component(
        csr_matrix(adjacency),
        selected_indices,
        "largest",
    )

    assert sizes == [3, 3]
    np.testing.assert_array_equal(retained, [False, False, False, True, True, True])
    with pytest.raises(ValueError, match="connected components"):
        _select_pseudotime_component(
            csr_matrix(adjacency),
            selected_indices,
            "error",
        )


def test_largest_component_selection_keeps_a_unique_largest_component():
    adjacency = np.zeros((6, 6), dtype=float)
    # A pair, a path of three cells, and an isolated cell.
    for left, right in ((0, 1), (2, 3), (3, 4)):
        adjacency[left, right] = adjacency[right, left] = 1.0
    # The pair holds the smallest selected index, but the path is larger.
    selected_indices = np.array([1, 2, 30, 31, 32, 0])

    retained, sizes = _select_pseudotime_component(
        csr_matrix(adjacency),
        selected_indices,
        "largest",
    )

    # Sizes are listed largest first.
    assert sizes == [3, 2, 1]
    np.testing.assert_array_equal(retained, [False, False, True, True, True, False])


@pytest.mark.parametrize("seed", range(12))
def test_largest_component_selection_matches_a_scan_of_every_component(seed):
    from scipy.sparse.csgraph import connected_components

    rng = np.random.default_rng(seed)
    # Components of a few repeated sizes tie often; singletons are components.
    sizes = rng.choice([1, 2, 3, 3, 5], size=int(rng.integers(2, 40)))
    n_cells = int(sizes.sum())
    order = rng.permutation(n_cells)
    rows, columns = [], []
    start = 0
    for size in sizes.tolist():
        members = order[start : start + size]
        rows.extend(members[:-1].tolist())
        columns.extend(members[1:].tolist())
        start += size
    graph = csr_matrix((np.ones(len(rows)), (rows, columns)), shape=(n_cells, n_cells))
    # Unsorted selected indices, which repeat when seeds are odd.
    selected = rng.permutation(np.arange(100, 100 + n_cells))
    if seed % 2:
        selected[rng.integers(0, n_cells, size=3)] = selected[0]

    retained, component_sizes = _select_pseudotime_component(graph, selected, "largest")

    n_components, labels = connected_components(
        graph, directed=False, return_labels=True
    )
    counts = np.bincount(labels, minlength=n_components).tolist()
    # Every component scanned in label order, the earlier selection rule.
    expected = min(
        range(n_components),
        key=lambda label: (-counts[label], int(selected[labels == label].min())),
    )
    assert component_sizes == sorted(counts, reverse=True)
    if n_components > 1:
        np.testing.assert_array_equal(retained, labels == expected)


@pytest.mark.parametrize(
    ("shape", "n_selected"), [((6, 6), 5), ((6, 5), 6), ((5, 6), 5)]
)
def test_component_selection_rejects_graphs_that_do_not_match_the_selection(
    shape, n_selected
):
    with pytest.raises(ValueError, match="one row per selected cell index"):
        _select_pseudotime_component(
            csr_matrix(shape), np.arange(n_selected), "largest"
        )


def test_truncated_pba_operator_matches_dense_svd_reference():
    adjacency = np.zeros((8, 8), dtype=float)
    weights = [1.0, 2.0, 1.5, 3.0, 0.75, 2.5, 1.25]
    for index, weight in enumerate(weights):
        adjacency[index, index + 1] = weight
        adjacency[index + 1, index] = weight
    laplacian_transpose = _random_walk_laplacian_transpose(csr_matrix(adjacency))
    source_sink = np.array([-1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0])
    k = 5

    actual = _truncated_pba_potential(
        laplacian_transpose,
        k,
        17,
        source_sink,
    )

    left, singular_values, right_t = np.linalg.svd(
        laplacian_transpose.toarray(),
        full_matrices=False,
    )
    retained_modes = np.argsort(singular_values)[:k]
    retained_modes = retained_modes[np.argsort(singular_values[retained_modes])]
    nonzero_modes = retained_modes[1:]
    expected = left[:, nonzero_modes] @ (
        (1.0 / singular_values[nonzero_modes])
        * (right_t[nonzero_modes, :] @ source_sink)
    )

    # ARPACK converges to machine precision, and the smallest nonzero singular
    # value, about 0.08, amplifies its rounding about tenfold.
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=0)


def test_truncated_pba_logs_svd_stage_start():
    from loguru import logger

    adjacency = np.zeros((6, 6), dtype=float)
    for index in range(5):
        adjacency[index, index + 1] = 1.0
        adjacency[index + 1, index] = 1.0
    laplacian_transpose = _random_walk_laplacian_transpose(csr_matrix(adjacency))
    source_sink = np.array([-1.0, 0.0, 0.0, 0.0, 0.0, 1.0])
    messages: list[str] = []
    sink = logger.add(
        lambda message: messages.append(message.record["message"]),
        level="DEBUG",
    )
    try:
        _truncated_pba_potential(laplacian_transpose, 3, 7, source_sink)
    finally:
        logger.remove(sink)

    # A path of six cells has five edges each way and six diagonal entries.
    assert messages == [
        "Pseudotime scoring: calculating SVD (shape=(6, 6), nnz=16, k=3)"
    ]


def test_dense_pba_reference_orders_a_path_from_source_to_sink():
    adjacency = np.zeros((7, 7), dtype=float)
    for index, weight in enumerate([1.0, 2.0, 1.5, 3.0, 0.75, 2.5]):
        adjacency[index, index + 1] = weight
        adjacency[index + 1, index] = weight
    laplacian_transpose = _random_walk_laplacian_transpose(csr_matrix(adjacency))
    source_sink = np.array([-1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0])

    # The transposed random-walk Laplacian is I - A D^-1: column j of the
    # adjacency is divided by the degree of cell j.
    degree = adjacency.sum(axis=1)
    np.testing.assert_allclose(
        laplacian_transpose.toarray(),
        np.eye(7) - adjacency / degree[np.newaxis, :],
        rtol=0.0,
        atol=1e-15,
    )
    potential = np.linalg.pinv(laplacian_transpose.toarray().T) @ source_sink

    assert potential[0] < potential[-1]
    assert np.all(np.diff(potential) > 0)
    with pytest.raises(ValueError, match="contains isolated cells"):
        _random_walk_laplacian_transpose(csr_matrix(np.pad(adjacency, (0, 1))))


def test_marker_search_returns_an_explicit_artifact_without_feature_writes(
    datastore,
    pseudotime_scoring,
    few_features,
):
    from cytearc.storage.artifacts import (
        ArtifactRef,
        artifact_path,
        fingerprint_stored_strings,
    )

    feature_metadata_before = _metadata_values(datastore.RNA.feats)
    ref = datastore.trajectory.markers(
        pseudotime_scoring,
        features=few_features,
        min_cells=1,
    )
    result = datastore.trajectory.load_markers(ref)

    assert isinstance(ref, ArtifactRef)
    assert isinstance(result, PseudotimeMarkerResult)
    assert result.ref == ref
    assert result.pseudotime == pseudotime_scoring
    assert result.feature_selection == few_features
    # Each stored correlation is the Pearson r of the recorded normalization of
    # one selected feature with the pseudotime of the scored cells.
    parameters = datastore.artifacts.inspect(ref).parameters or {}
    tested = result.table.dropna(subset=["r_value"])
    assert len(tested) > 30
    np.testing.assert_allclose(
        tested.r_value.to_numpy(),
        _pearson_markers(
            datastore,
            pseudotime_scoring,
            tested.feature_index.to_numpy(),
            {
                "size_factor": parameters["size_factor"],
                "log_transform": parameters["normalization"]["log_transform"],
            },
        ),
        rtol=0.0,
        atol=1e-6,
    )
    _assert_metadata_unchanged(datastore.RNA.feats, feature_metadata_before)
    group = datastore.zw[artifact_path(ref)]
    assert set(group.array_keys()) == {
        "feature_ids",
        "feature_names",
        "p_value",
        "p_value_adjusted",
        "r_value",
    }
    inputs = datastore.artifacts.inspect(ref).inputs or {}
    assert inputs["ordered_feature_ids_fingerprint"] == fingerprint_stored_strings(
        group["feature_ids"]
    )
    assert inputs["ordered_feature_names_fingerprint"] == (
        fingerprint_stored_strings(group["feature_names"])
    )
    assert "p_value_adjusted" in result.table.columns


def test_marker_search_validates_refs_before_reading(
    datastore,
    pseudotime_scoring,
    detected_features,
    auto_filter_cells,
):
    with pytest.raises(TypeError, match="pseudotime must be an ArtifactRef"):
        datastore.trajectory.markers("ptime", features=detected_features)
    with pytest.raises(TypeError, match="features must be an ArtifactRef"):
        datastore.trajectory.markers(pseudotime_scoring, features="genes")
    with pytest.raises(ValueError, match="assay-scoped feature selection"):
        datastore.trajectory.markers(
            pseudotime_scoring,
            features=auto_filter_cells,
        )


def _scaled_by_totals(assay, counts):
    """A custom RNA normalizer that reads the totals ``normed`` hands it."""
    return 50.0 * counts / assay.scalar.reshape(-1, 1)


def _logged_scaled_by_totals(assay, counts):
    """``_scaled_by_totals`` that takes ``log1p`` of its own output."""
    return np.log1p(_scaled_by_totals(assay, counts))


def test_marker_search_logs_the_configured_normalizer(
    datastore,
    pseudotime_scoring,
    few_features,
    monkeypatch,
):
    from cytearc.assay.normalization import norm_clr, norm_dummy

    monkeypatch.setattr(datastore.RNA, "normMethod", _scaled_by_totals)
    ref = datastore.trajectory.markers(
        pseudotime_scoring,
        features=few_features,
        min_cells=1,
        log_transform=True,
    )

    status = datastore.artifacts.inspect(ref)
    # _scaled_by_totals is defined outside CyteArc, so its results record the
    # revision that identifies a normalizer by its code.
    assert status.revision == 2
    assert status.parameters["normalization"] == {
        "log_transform": True,
        "renormalize_subset": False,
    }
    # A flag of None means its default, as an omitted flag does.
    assert (
        datastore.trajectory.markers(
            pseudotime_scoring,
            features=few_features,
            min_cells=1,
            log_transform=True,
            renormalize_subset=None,
        )
        == ref
    )
    tested = datastore.trajectory.load_markers(ref).table.dropna(subset=["r_value"])
    np.testing.assert_allclose(
        tested.r_value.to_numpy(),
        _pearson_markers(
            datastore,
            pseudotime_scoring,
            tested.feature_index.to_numpy(),
            {"size_factor": 50.0, "log_transform": True},
        ),
        rtol=0.0,
        atol=1e-6,
    )
    # CLR values are already log ratios, and norm_dummy reads no totals.
    monkeypatch.setattr(datastore.RNA, "normMethod", norm_clr)
    with pytest.raises(ValueError, match="does not support log_transform"):
        datastore.trajectory.markers(
            pseudotime_scoring, features=few_features, log_transform=True
        )
    monkeypatch.setattr(datastore.RNA, "normMethod", norm_dummy)
    with pytest.raises(ValueError, match="does not support renormalize_subset"):
        datastore.trajectory.aggregation(
            pseudotime_scoring, features=few_features, renormalize_subset=True
        )


@pytest.mark.slow
def test_aggregation_logs_the_configured_normalizer(
    datastore,
    pseudotime_scoring,
    few_features,
    monkeypatch,
):
    arguments = {
        "features": few_features,
        "n_clusters": 3,
        "n_neighbors": 5,
        "window_size": 50,
        "chunk_size": 10,
    }
    monkeypatch.setattr(datastore.RNA, "normMethod", _scaled_by_totals)
    logged = datastore.trajectory.aggregation(
        pseudotime_scoring, log_transform=True, **arguments
    )
    # A normalizer defined outside CyteArc brings the code-digest revision,
    # 2, which revision 3 of every aggregation follows.
    from cytearc.storage.operation_revisions import applicable_revisions

    status = datastore.artifacts.inspect(logged)
    assert status.revision == 3
    applicable = applicable_revisions(
        "run_pseudotime_aggregation", logged.kind, status.parameters, status.inputs
    )
    assert [entry.revision for entry in applicable] == [2, 3]

    # The same values from a normalizer that logs its own output.
    monkeypatch.setattr(datastore.RNA, "normMethod", _logged_scaled_by_totals)
    direct = datastore.trajectory.aggregation(pseudotime_scoring, **arguments)
    assert datastore.artifacts.inspect(direct).revision == 3
    np.testing.assert_allclose(
        np.asarray(datastore.trajectory.load_aggregation(logged).data),
        np.asarray(datastore.trajectory.load_aggregation(direct).data),
        rtol=1e-6,
        atol=1e-6,
    )


@pytest.mark.parametrize("fixture", ["pseudotime_markers", "pseudotime_shape_markers"])
def test_marker_loader_rejects_each_tampered_record(
    request,
    datastore,
    detected_features,
    fixture,
):
    from cytearc.storage.artifacts import artifact_group

    pseudotime_markers = request.getfixturevalue(fixture)
    with pytest.raises(TypeError, match="ref must be an ArtifactRef"):
        datastore.trajectory.load_markers("markers")
    with pytest.raises(ValueError, match="assay-scoped pseudotime_markers"):
        datastore.trajectory.load_markers(detected_features)
    group = artifact_group(datastore.zw, pseudotime_markers)
    original = group.attrs["provenance"]
    unrelated = detected_features.to_dict()
    try:
        for section, key, value, message in (
            (
                "parameters",
                "min_cells",
                0,
                "parameters do not match the required contract",
            ),
            (
                "parameters",
                "association_method",
                "spearman",
                "parameters do not match the required contract",
            ),
            (
                "inputs",
                "ordered_feature_ids_fingerprint",
                1,
                "identities are malformed",
            ),
            (
                "inputs",
                "ordered_feature_ids_fingerprint",
                "x",
                "ID identity has changed",
            ),
            ("inputs", "dataset_fingerprint", "x", "dataset identity has changed"),
            ("inputs", "cell_selection", unrelated, "cell selection does not match"),
        ):
            provenance = dict(original)
            provenance[section] = dict(provenance[section]) | {key: value}
            group.attrs["provenance"] = provenance
            with pytest.raises(ValueError, match=message):
                datastore.trajectory.load_markers(pseudotime_markers)
    finally:
        group.attrs["provenance"] = original
    assert datastore.trajectory.load_markers(pseudotime_markers).ref == (
        pseudotime_markers
    )


def test_trajectory_feature_selection_indices_are_read_blockwise(
    datastore,
    detected_features,
    monkeypatch,
):
    import cytearc.datastore._operations.trajectory as trajectory_operations
    from cytearc.storage.artifacts import artifact_path

    selection_values_path = f"{artifact_path(detected_features)}/values"
    expected = np.flatnonzero(
        np.asarray(datastore.zw[selection_values_path][:], dtype=bool)
    )
    original_getitem = zarr.Array.__getitem__

    def reject_full_selection_read(array, key):
        if array.path == selection_values_path and (
            key is Ellipsis
            or (
                isinstance(key, slice)
                and key.start is None
                and key.stop is None
                and key.step is None
            )
        ):
            raise AssertionError("trajectory materialized the full feature selection")
        return original_getitem(array, key)

    monkeypatch.setattr(zarr.Array, "__getitem__", reject_full_selection_read)

    resolved, indices = trajectory_operations._resolve_feature_indices(
        datastore,
        datastore.RNA,
        detected_features,
    )

    assert resolved == detected_features
    assert indices.dtype == np.int64
    assert 0 < len(expected) < datastore.RNA.feats.N
    np.testing.assert_array_equal(indices, expected)


def test_marker_loader_uses_frozen_feature_names(
    datastore,
    pseudotime_markers,
):
    expected = datastore.trajectory.load_markers(
        pseudotime_markers
    ).table.feature_name.to_numpy(copy=True)
    live_names = datastore.RNA.feats._get_array("names")
    original = np.asarray(live_names[:]).copy()
    try:
        renamed = original.astype(str)
        renamed[:] = [f"renamed_{index}" for index in range(len(renamed))]
        live_names[:] = renamed
        loaded = datastore.trajectory.load_markers(pseudotime_markers)
        np.testing.assert_array_equal(
            loaded.table.feature_name.to_numpy(),
            expected,
        )
    finally:
        live_names[:] = original


def test_trajectory_loaders_do_not_depend_on_live_normalization_settings(
    datastore,
    pseudotime_markers,
    pseudotime_aggregation,
    pseudotime_scoring,
    detected_features,
    monkeypatch,
):
    marker_before = datastore.trajectory.load_markers(pseudotime_markers)
    aggregation_before = datastore.trajectory.load_aggregation(pseudotime_aggregation)
    monkeypatch.setattr(datastore.RNA, "sf", float(datastore.RNA.sf) * 2.0)

    marker_after = datastore.trajectory.load_markers(pseudotime_markers)
    aggregation_after = datastore.trajectory.load_aggregation(pseudotime_aggregation)
    pd.testing.assert_frame_equal(marker_after.table, marker_before.table)
    np.testing.assert_array_equal(
        aggregation_after.feature_indices,
        aggregation_before.feature_indices,
    )
    np.testing.assert_array_equal(
        aggregation_after.feature_clusters,
        aggregation_before.feature_clusters,
    )

    # A new search with the arguments of the stored one does follow the live
    # size factor.
    rerun = datastore.trajectory.markers(
        pseudotime_scoring,
        features=detected_features,
    )
    assert rerun != pseudotime_markers
    size_factors = [
        (datastore.artifacts.inspect(ref).parameters or {})["size_factor"]
        for ref in (pseudotime_markers, rerun)
    ]
    assert size_factors[1] == 2.0 * size_factors[0]


def test_aggregation_provenance_records_resolved_ann_defaults(
    datastore,
    pseudotime_aggregation,
    few_features,
):
    status = datastore.artifacts.inspect(pseudotime_aggregation)
    # The record holds the distance and the bins, and no search settings.
    expected = {"space": "l2", "dim": 10}
    assert dict(AGGREGATION_ANN_DEFAULTS) == {"space": "l2"}
    assert (status.parameters or {})["ann_params"] == expected

    result = datastore.trajectory.load_aggregation(pseudotime_aggregation)
    arguments = {
        "pseudotime": result.pseudotime,
        "features": few_features,
        "n_clusters": 3,
        "window_size": 50,
        "chunk_size": 10,
    }
    default = datastore.trajectory.aggregation(**arguments)
    overridden = datastore.trajectory.aggregation(
        **arguments, ann_params={"space": "cosine"}
    )
    assert overridden != default
    default_parameters = datastore.artifacts.inspect(default).parameters or {}
    overridden_parameters = datastore.artifacts.inspect(overridden).parameters or {}
    assert default_parameters["ann_params"] == expected
    assert overridden_parameters["ann_params"] == {**expected, "space": "cosine"}
    # Only the requested distance differs between the two records.
    for parameters in (default_parameters, overridden_parameters):
        parameters.pop("ann_params")
    assert overridden_parameters == default_parameters
    assert (
        datastore.trajectory.aggregation(**arguments, ann_params={"space": "cosine"})
        == overridden
    )
    # Naming the default distance asks for the same modules.
    assert datastore.trajectory.aggregation(
        **arguments, ann_params={"space": "l2"}
    ) == (default)


@pytest.mark.parametrize(
    "ann_params",
    [
        {"ef": 40},
        {"ef": 1.5},
        {"M": 16, "space": "l2"},
        {"random_seed": 445, "ef_construction": 100},
        {"num_threads": 2},
        {"max_elements": 10_000},
    ],
)
def test_aggregation_refuses_the_settings_of_an_approximate_search(
    datastore,
    pseudotime_scoring,
    few_features,
    ann_params,
):
    before = _aggregation_artifacts(datastore)
    names = ", ".join(repr(name) for name in sorted(ann_params) if name != "space")

    with pytest.raises(ValueError) as refused:
        datastore.trajectory.aggregation(
            pseudotime_scoring,
            features=few_features,
            n_clusters=3,
            window_size=50,
            chunk_size=10,
            ann_params=ann_params,
        )

    # CyteArc 1.6.0 left the settings out with a warning that 1.7.0 refuses them.
    assert str(refused.value) == (
        f"ann_params contains unsupported parameters: {names}; it takes 'space', "
        "the distance between profiles: 'l2', 'ip' or 'cosine', and no settings "
        "of a search, which is exact"
    )
    assert _aggregation_artifacts(datastore) == before


def test_aggregation_charges_the_neighbor_search_to_its_memory_budget(
    datastore, pseudotime_scoring, few_features, monkeypatch
):
    import cytearc.datastore._operations.trajectory as operations
    from cytearc.utils.memory_budget import MemoryBudgetError

    before = _aggregation_artifacts(datastore)
    charged: list[tuple] = []

    def search_bytes(*args, **kwargs):
        charged.append((args, kwargs))
        return 1 << 50

    monkeypatch.setattr(
        operations, "_nearest_feature_profiles_bytes_impl", search_bytes
    )

    with pytest.raises(MemoryBudgetError):
        datastore.trajectory.aggregation(
            pseudotime_scoring,
            features=few_features,
            window_size=50,
            chunk_size=10,
            n_clusters=3,
            ann_params={"space": "cosine"},
            invalidate_cache=True,
        )

    # The 40 selected features over 10 bins, with 11 neighbors each.
    assert charged == [((40, 10, 11, datastore.nthreads), {"space": "cosine"})]
    assert _aggregation_artifacts(datastore) == before


@pytest.mark.parametrize(
    ("ann_params", "names"),
    [
        ({"n_trees": 10}, "'n_trees'"),
        # A setting of the search is named with the parameters no release took.
        ({"ef": 40, "n_trees": 10, "metric": "l2"}, "'ef', 'metric', 'n_trees'"),
    ],
)
def test_aggregation_refuses_parameters_that_ann_params_never_took(
    datastore,
    pseudotime_scoring,
    few_features,
    ann_params,
    names,
):
    before = _aggregation_artifacts(datastore)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(
            ValueError,
            match=re.escape(f"ann_params contains unsupported parameters: {names}; it"),
        ):
            datastore.trajectory.aggregation(
                pseudotime_scoring,
                features=few_features,
                window_size=50,
                chunk_size=10,
                ann_params=ann_params,
            )

    assert _aggregation_artifacts(datastore) == before


# The ann_params that CyteArc 1.4.0 recorded for its default HNSW search over
# 10 bins.
_ANN_PARAMS_SAVED_BY_1_4 = {
    "space": "l2",
    "ef_construction": 80,
    "M": 50,
    "random_seed": 444,
    "ef": 80,
    "num_threads": 1,
    "dim": 10,
}


def test_aggregation_records_revision_3_and_computes_earlier_modules_anew(
    datastore,
    pseudotime_scoring,
    few_features,
):
    from cytearc.storage.artifacts import artifact_group
    from cytearc.storage.operation_revisions import effective_revision

    arguments = {
        "features": few_features,
        "n_clusters": 4,
        "window_size": 50,
        "chunk_size": 10,
    }
    saved = datastore.trajectory.aggregation(pseudotime_scoring, **arguments)
    assert datastore.artifacts.inspect(saved).revision == 3
    # Rewrite the record as 1.4.0 saved the same call: with the settings of
    # its HNSW search, and without a revision.
    group = artifact_group(datastore.zw, saved)
    provenance = dict(group.attrs["provenance"])
    assert provenance.pop("revision") == 3
    provenance["parameters"] = {
        **provenance["parameters"],
        "ann_params": _ANN_PARAMS_SAVED_BY_1_4,
    }
    group.attrs["provenance"] = provenance

    status = datastore.artifacts.inspect(saved)
    assert status.revision == 1
    assert not status.is_current
    assert [entry.revision for entry in status.superseded_by] == [3]
    # The earlier modules still load, and a call computes them anew.
    assert datastore.trajectory.load_aggregation(saved).ref == saved
    computed = datastore.trajectory.aggregation(pseudotime_scoring, **arguments)
    assert computed != saved
    assert datastore.artifacts.inspect(computed).revision == 3
    assert datastore.trajectory.aggregation(pseudotime_scoring, **arguments) == computed
    # Every record is revision 3, whatever its normalizer.
    for parameters in (
        {},
        provenance["parameters"],
        {"normalization_method": {"module": "lab.norms", "qualname": "scaled"}},
    ):
        assert (
            effective_revision(
                "run_pseudotime_aggregation", "pseudotime_aggregation", parameters, {}
            )
            == 3
        )


def test_aggregation_takes_n_neighbors_and_saves_it_under_the_released_key(
    datastore,
    pseudotime_aggregation,
    few_features,
):
    result = datastore.trajectory.load_aggregation(pseudotime_aggregation)
    arguments = {
        "pseudotime": result.pseudotime,
        "features": few_features,
        "n_clusters": 3,
        "window_size": 50,
        "chunk_size": 10,
    }
    four = datastore.trajectory.aggregation(**arguments, n_neighbors=4)

    # 1.3.0 saved the argument as n_neighbours, and the record keeps that key
    # so that the results it computed are still reused.
    parameters = datastore.artifacts.inspect(four).parameters or {}
    assert parameters["n_neighbours"] == 4
    assert "n_neighbors" not in parameters
    assert datastore.trajectory.aggregation(**arguments, n_neighbors=4) == four
    assert datastore.trajectory.aggregation(**arguments, n_neighbors=3) != four

    with pytest.raises(TypeError, match="unexpected keyword argument 'n_neighbours'"):
        datastore.trajectory.aggregation(**arguments, n_neighbours=4)
    with pytest.raises(ValueError, match="^n_neighbors must be at least 1$"):
        datastore.trajectory.aggregation(**arguments, n_neighbors=0)
    with pytest.raises(TypeError, match="^n_neighbors must be an integer$"):
        datastore.trajectory.aggregation(**arguments, n_neighbors=4.0)


@pytest.mark.parametrize(
    ("batch_size", "error_type"),
    [
        (True, TypeError),
        (False, TypeError),
        (0, ValueError),
        (-1, ValueError),
        (1.5, TypeError),
    ],
)
def test_trajectory_feature_batch_sizes_are_strictly_positive_integers(
    datastore,
    pseudotime_scoring,
    detected_features,
    batch_size,
    error_type,
):
    with pytest.raises(error_type, match="gene_batch_size"):
        datastore.trajectory.markers(
            pseudotime_scoring,
            features=detected_features,
            gene_batch_size=batch_size,
        )
    with pytest.raises(error_type, match="batch_size"):
        datastore.trajectory.aggregation(
            pseudotime_scoring,
            features=detected_features,
            batch_size=batch_size,
        )


def test_aggregation_rejects_nonmapping_ann_parameters(
    datastore,
    pseudotime_scoring,
    detected_features,
):
    with pytest.raises(TypeError, match="ann_params must be a mapping"):
        datastore.trajectory.aggregation(
            pseudotime_scoring,
            features=detected_features,
            ann_params=[("M", 20)],  # type: ignore[arg-type]
        )


def test_trajectory_operations_require_boolean_cache_invalidation(
    datastore,
    connectivity_graph,
    pseudotime_scoring,
    detected_features,
):
    with pytest.raises(TypeError, match="invalidate_cache"):
        datastore.trajectory.pseudotime(
            connectivity_graph,
            invalidate_cache=1,
        )
    with pytest.raises(TypeError, match="invalidate_cache"):
        datastore.trajectory.fate(
            pseudotime_scoring,
            pseudotime_scoring,
            sinks=[1],
            invalidate_cache=1,
        )
    with pytest.raises(TypeError, match="invalidate_cache"):
        datastore.trajectory.markers(
            pseudotime_scoring,
            features=detected_features,
            invalidate_cache=1,
        )
    with pytest.raises(TypeError, match="invalidate_cache"):
        datastore.trajectory.aggregation(
            pseudotime_scoring,
            features=detected_features,
            invalidate_cache=1,
        )


def test_raw_source_sink_scoring_refuses_read_only_store_before_snapshot(
    datastore,
    connectivity_graph,
):
    from scipy.sparse.csgraph import connected_components

    from cytearc.datastore.datastore import DataStore

    graph = datastore.graph.load(
        connectivity_graph,
        symmetric=True,
        upper_only=False,
    )
    _, components = connected_components(graph, directed=False)
    retained = np.flatnonzero(components == int(np.argmax(np.bincount(components))))
    source_sink = np.zeros(graph.shape[0], dtype=np.float64)
    source_sink[retained[1]] = -1.0
    source_sink[retained[-2]] = 1.0
    snapshots = datastore.artifacts.list(kind="metadata_snapshot", scope="datastore")

    read_only = DataStore(datastore.zarr_loc, default_assay="RNA", zarr_mode="r")
    with pytest.raises(PermissionError, match="zarr_mode='r\\+'"):
        read_only.trajectory.pseudotime(
            connectivity_graph,
            ss_vec=by_cell_id(
                read_only.cells,
                source_sink,
                rows=graph_rows(read_only, connectivity_graph),
            ),
        )
    assert (
        datastore.artifacts.list(kind="metadata_snapshot", scope="datastore")
        == snapshots
    )


def test_trajectory_feature_producers_refuse_read_only_stores_before_computing(
    datastore,
    pseudotime_scoring,
    detected_features,
    monkeypatch,
):
    from cytearc.datastore.datastore import DataStore

    read_only = DataStore(datastore.zarr_loc, default_assay="RNA", zarr_mode="r")

    def forbidden(*_args, **_kwargs):
        raise AssertionError("a read-only store must refuse before computing")

    monkeypatch.setattr(
        type(read_only.get_assay("RNA")),
        "_aggregate_ordering_profiles",
        forbidden,
    )
    monkeypatch.setattr(
        "cytearc.features.markers.find_markers_by_regression", forbidden
    )
    with pytest.raises(PermissionError, match="run_pseudotime_aggregation"):
        read_only.trajectory.aggregation(
            pseudotime_scoring,
            features=detected_features,
            window_size=17,
            n_clusters=3,
        )
    with pytest.raises(PermissionError, match="run_pseudotime_marker_search"):
        read_only.trajectory.markers(
            pseudotime_scoring,
            features=detected_features,
            min_cells=7,
        )


def test_marker_identity_change_during_computation_discards_the_artifact(
    datastore,
    pseudotime_scoring,
    few_features,
    monkeypatch,
):
    import cytearc.features.markers as marker_algorithms

    before = set(
        datastore.artifacts.list(
            kind="pseudotime_markers",
            from_assay="RNA",
        )
    )
    live_names = datastore.RNA.feats._get_array("names")
    original_names = np.asarray(live_names[:]).copy()
    renamed = original_names.astype(str)
    renamed[:] = [f"changed_{index}" for index in range(len(renamed))]
    original_search = marker_algorithms.find_markers_by_regression

    def mutate_after_computation(*args, **kwargs):
        result = original_search(*args, **kwargs)
        live_names[:] = renamed
        return result

    monkeypatch.setattr(
        marker_algorithms,
        "find_markers_by_regression",
        mutate_after_computation,
    )
    try:
        with pytest.raises(ValueError, match="identities changed"):
            datastore.trajectory.markers(
                pseudotime_scoring,
                features=few_features,
                min_cells=1,
                invalidate_cache=True,
            )
    finally:
        live_names[:] = original_names

    created = (
        set(
            datastore.artifacts.list(
                kind="pseudotime_markers",
                from_assay="RNA",
            )
        )
        - before
    )
    # A failed write deletes its incomplete slot.
    assert created == set()


def test_marker_normalization_change_during_computation_discards_the_artifact(
    datastore,
    pseudotime_scoring,
    few_features,
    monkeypatch,
):
    import cytearc.features.markers as marker_algorithms

    before = set(
        datastore.artifacts.list(
            kind="pseudotime_markers",
            from_assay="RNA",
        )
    )
    original_size_factor = datastore.RNA.sf
    assert original_size_factor is not None
    original_search = marker_algorithms.find_markers_by_regression

    def mutate_after_computation(*args, **kwargs):
        result = original_search(*args, **kwargs)
        datastore.RNA.sf = original_size_factor * 2
        return result

    monkeypatch.setattr(
        marker_algorithms,
        "find_markers_by_regression",
        mutate_after_computation,
    )
    try:
        with pytest.raises(ValueError, match="normalization settings changed"):
            datastore.trajectory.markers(
                pseudotime_scoring,
                features=few_features,
                min_cells=1,
                invalidate_cache=True,
            )
    finally:
        datastore.RNA.sf = original_size_factor

    created = (
        set(
            datastore.artifacts.list(
                kind="pseudotime_markers",
                from_assay="RNA",
            )
        )
        - before
    )
    # A failed write deletes its incomplete slot.
    assert created == set()


def test_aggregation_normalization_change_discards_the_artifact(
    datastore,
    pseudotime_scoring,
    few_features,
    monkeypatch,
):
    before = set(
        datastore.artifacts.list(
            kind="pseudotime_aggregation",
            from_assay="RNA",
        )
    )
    original_size_factor = datastore.RNA.sf
    assert original_size_factor is not None
    original_writer = datastore.RNA._write_aggregated_ordering_group

    def mutate_after_aggregation(*args, **kwargs):
        result = original_writer(*args, **kwargs)
        datastore.RNA.sf = original_size_factor * 2
        return result

    monkeypatch.setattr(
        datastore.RNA,
        "_write_aggregated_ordering_group",
        mutate_after_aggregation,
    )
    try:
        with pytest.raises(ValueError, match="normalization settings changed"):
            datastore.trajectory.aggregation(
                pseudotime_scoring,
                features=few_features,
                window_size=10,
                chunk_size=5,
                n_neighbors=11,
                n_clusters=3,
                invalidate_cache=True,
            )
    finally:
        datastore.RNA.sf = original_size_factor

    created = (
        set(
            datastore.artifacts.list(
                kind="pseudotime_aggregation",
                from_assay="RNA",
            )
        )
        - before
    )
    # A failed write deletes its incomplete slot.
    assert created == set()


def test_incomplete_pseudotime_marker_artifact_is_recomputed(
    datastore,
    pseudotime_scoring,
    few_features,
    monkeypatch,
):
    import cytearc.features.markers as marker_algorithms
    from cytearc.storage.artifacts import artifact_path

    arguments = {
        "pseudotime": pseudotime_scoring,
        "features": few_features,
        "min_cells": 1,
        "gene_batch_size": 8,
    }
    first = datastore.trajectory.markers(**arguments)
    old_artifact = datastore.zw[artifact_path(first)]
    del old_artifact["p_value_adjusted"]
    feature_metadata_before = _metadata_values(datastore.RNA.feats)

    original = marker_algorithms.find_markers_by_regression
    calls = 0

    def tracked_marker_search(*args, **kwargs):
        nonlocal calls
        calls += 1
        return original(*args, **kwargs)

    monkeypatch.setattr(
        marker_algorithms,
        "find_markers_by_regression",
        tracked_marker_search,
    )
    second = datastore.trajectory.markers(**arguments)

    assert calls == 1
    assert second != first
    assert "p_value_adjusted" not in old_artifact
    assert "p_value_adjusted" in datastore.zw[artifact_path(second)]
    _assert_metadata_unchanged(datastore.RNA.feats, feature_metadata_before)


def test_regressor_validation_points_to_component_validity_key():
    with pytest.raises(ValueError, match="ptime__valid"):
        _validated_pseudotime_regressor(
            np.array([0.0, np.nan]),
            2,
            "ptime",
            "I",
            has_validity_column=True,
        )


@pytest.mark.parametrize(
    ("values", "expected_size", "error_type", "match"),
    [
        (["early", "late"], 2, TypeError, "must be numeric"),
        (np.array([[0.0, 1.0]]), 1, ValueError, "one-dimensional"),
        (np.array([0.0]), 2, ValueError, "selects 2 cells"),
        (np.array([0.0, np.inf]), 2, ValueError, "non-finite"),
        (np.array([0.5, 0.5]), 2, ValueError, "distinct values"),
    ],
)
def test_regressor_validation_rejects_invalid_columns(
    values,
    expected_size,
    error_type,
    match,
):
    with pytest.raises(error_type, match=match):
        _validated_pseudotime_regressor(
            values,
            expected_size,
            "ptime",
            "I",
            has_validity_column=False,
        )


def test_knn_clustering_rejects_infeasible_parameters():
    square = np.eye(3)
    with pytest.raises(ValueError, match="two-dimensional"):
        knn_clustering(np.zeros(3), 1, 1, 1)
    with pytest.raises(ValueError, match="At least two"):
        knn_clustering(np.zeros((1, 3)), 1, 1, 1)
    with pytest.raises(TypeError, match="n_neighbors"):
        knn_clustering(square, True, 2, 1)
    with pytest.raises(ValueError, match="n_neighbors"):
        knn_clustering(square, np.int64(3), np.int32(2), 1)
    with pytest.raises(ValueError, match="n_clusters"):
        knn_clustering(square, np.int32(1), np.int64(4), 1)
    with pytest.raises(TypeError, match="n_clusters"):
        knn_clustering(square, 1, np.bool_(True), 1)
    with pytest.raises(ValueError, match="space must be one of"):
        knn_clustering(square, 1, 2, 1, space="hamming")


def test_feature_cluster_scatter_honors_custom_unassigned_value():
    values = _scatter_feature_clusters(
        5,
        np.array([1, 3]),
        np.array([1, 2]),
        0,
    )

    np.testing.assert_array_equal(values, [0, 1, 0, 2, 0])
    with pytest.raises(ValueError, match="misaligned"):
        _scatter_feature_clusters(3, np.array([0, 1]), np.array([1]), 0)
    with pytest.raises(ValueError, match="conflicts"):
        _scatter_feature_clusters(3, np.array([0]), np.array([1]), 1)


def test_aggregate_feature_profiles_orders_filters_and_bins():
    values = np.array(
        [
            [3.0, 5.0, 0.01],
            [1.0, 5.0, 0.01],
            [2.0, 5.0, 0.01],
            [0.0, 5.0, 0.01],
        ],
        dtype=float,
    )
    ordering = np.array([3, 1, 2, 0])
    feature_indices = np.array([10, 11, 12])

    binned, valid = aggregate_feature_profiles(
        values,
        ordering,
        feature_indices,
        min_expression=0.1,
        window_size=2,
        n_bins=2,
        smooth=False,
        z_scale=False,
    )

    np.testing.assert_array_equal(valid, [True, False, False])
    assert binned.shape == (3, 2)
    np.testing.assert_allclose(binned[0], [0.5, 2.5])
    np.testing.assert_array_equal(binned[1], 0.0)
    np.testing.assert_array_equal(binned[2], 0.0)

    z_binned, z_valid = aggregate_feature_profiles(
        values,
        ordering,
        feature_indices,
        min_expression=0.1,
        window_size=2,
        n_bins=2,
        smooth=False,
        z_scale=True,
    )
    np.testing.assert_array_equal(z_valid, valid)
    # The ordered profile 0, 1, 2, 3 has mean 1.5 and population standard
    # deviation sqrt(1.25), so its two bins average to -+1 / sqrt(1.25).
    np.testing.assert_allclose(z_binned[0], np.array([-1.0, 1.0]) / np.sqrt(1.25))
    np.testing.assert_array_equal(z_binned[1:], 0.0)

    with pytest.raises(ValueError, match="non-finite values"):
        aggregate_feature_profiles(
            np.array([[1.0, np.nan], [2.0, 3.0]]),
            np.array([0, 1]),
            np.array([0, 1]),
            min_expression=0.0,
            window_size=1,
            n_bins=1,
            smooth=False,
            z_scale=False,
        )


@pytest.mark.parametrize("n_features", [0, 1, 2, 3, 5, 9, 22])
def test_profiles_have_the_same_bits_on_any_number_of_threads(monkeypatch, n_features):
    from cytearc.trajectory import feature_dynamics

    rng = np.random.default_rng(n_features)
    values = rng.lognormal(size=(3_001, n_features))
    values[:, 1::4] = 0.0
    ordering = rng.permutation(len(values))
    numbers = 7 * np.arange(n_features)
    widths: list[int] = []
    profiles = feature_dynamics._binned_profiles

    def recorded(part, *args, **options):
        widths.append(part.shape[1])
        return profiles(part, *args, **options)

    monkeypatch.setattr(feature_dynamics, "_binned_profiles", recorded)

    def aggregated(nthreads: int) -> tuple[np.ndarray, np.ndarray, list[int]]:
        widths.clear()
        binned, valid = aggregate_feature_profiles(
            values,
            ordering,
            numbers,
            min_expression=0.01,
            window_size=40,
            n_bins=20,
            smooth=True,
            z_scale=True,
            nthreads=nthreads,
        )
        return binned, valid, sorted(widths)

    expected, kept, whole = aggregated(1)
    assert whole == [n_features]
    assert expected.shape == (n_features, 20)
    np.testing.assert_array_equal(kept, np.arange(n_features) % 4 != 1)
    for nthreads in (2, 3, 4, 50):
        binned, valid, parts = aggregated(nthreads)
        np.testing.assert_array_equal(binned, expected)
        np.testing.assert_array_equal(valid, kept)
        # Each thread has an even share of the features, two at the least.
        assert sum(parts) == n_features
        assert len(parts) == max(1, min(nthreads, n_features // 2))
        assert parts[-1] - parts[0] <= 1


def test_profiles_on_several_threads_name_the_features_without_finite_values():
    values = np.ones((4, 8))
    values[2, [1, 5, 6]] = np.nan

    # Also those of the other thread.
    with pytest.raises(ValueError, match=r"non-finite values: \[11, 15, 16\]"):
        aggregate_feature_profiles(
            values,
            np.arange(4),
            np.arange(10, 18),
            min_expression=0.0,
            window_size=1,
            n_bins=2,
            smooth=False,
            z_scale=False,
            nthreads=2,
        )


def test_aggregations_divide_their_features_among_the_threads_of_the_assay(
    datastore, pseudotime_scoring, detected_features, monkeypatch
):
    from cytearc.trajectory import feature_dynamics

    threads: list[int] = []
    profiles = feature_dynamics.aggregate_feature_profiles

    def recorded(*args, **options):
        threads.append(options["nthreads"])
        return profiles(*args, **options)

    monkeypatch.setattr(feature_dynamics, "aggregate_feature_profiles", recorded)
    monkeypatch.setattr(datastore.RNA, "nthreads", 3)
    datastore.trajectory.aggregation(
        pseudotime_scoring,
        features=detected_features,
        window_size=20,
        chunk_size=10,
        n_clusters=3,
        invalidate_cache=True,
    )

    assert set(threads) == {3}


@pytest.mark.parametrize("nthreads", [1, 2])
def test_aggregate_feature_profiles_rejects_profiles_that_lose_finiteness(nthreads):
    import warnings

    options = {"min_expression": 0.0, "z_scale": False, "nthreads": nthreads}
    # Finite values near the float64 limit overflow the rolling-window sums.
    with (
        pytest.warns(RuntimeWarning, match="overflow"),
        pytest.raises(ValueError, match="Smoothed feature profiles contain non-finite"),
    ):
        aggregate_feature_profiles(
            np.array([[1e308, 0.0, 1.0, 1.0], [1e308, 1.0, 1.0, 2.0]]),
            np.arange(2),
            np.array([4, 7, 8, 9]),
            window_size=2,
            n_bins=1,
            smooth=True,
            **options,
        )
    # More bins than ordered cells leave an empty bin without a mean.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        with pytest.raises(
            ValueError, match="Binned feature profiles contain non-finite"
        ):
            aggregate_feature_profiles(
                np.array([[1.0, 2.0], [3.0, 5.0]]),
                np.arange(2),
                np.array([4, 7]),
                window_size=1,
                n_bins=3,
                smooth=False,
                **options,
            )


def _ring_profiles(n_features: int) -> np.ndarray:
    theta = 2 * np.pi * np.arange(n_features) / n_features
    return 10.0 * np.column_stack([np.cos(theta), np.sin(theta)])


def test_knn_clustering_reports_disconnected_feature_graph():
    rng = np.random.default_rng(3)
    centers = np.array([[0.0, 0.0], [100.0, 0.0], [0.0, 100.0]])
    profiles = np.repeat(centers, 5, axis=0) + rng.normal(scale=0.01, size=(15, 2))

    with pytest.raises(ValueError, match="3 disconnected components") as error:
        knn_clustering(profiles, 2, 2, 1)
    assert "n_neighbors" in str(error.value)

    labels = knn_clustering(profiles, 2, 3, 1)
    assert sorted(np.unique(labels)) == [1, 2, 3]
    for group in range(3):
        assert np.unique(labels[5 * group : 5 * group + 5]).size == 1


def test_knn_clustering_never_exceeds_requested_clusters_on_tied_heights():
    n_features = 12
    # The two nearest neighbors of each ring point are its ring neighbors,
    # so the feature graph is a cycle whose Paris merges tie in height.
    profiles = _ring_profiles(n_features)
    for n_clusters in range(1, n_features + 1):
        labels = knn_clustering(profiles, 2, n_clusters, 1)
        assert sorted(np.unique(labels)) == list(range(1, n_clusters + 1))


def _reference_neighbors(distances: np.ndarray, k: int) -> np.ndarray:
    """Each row's k nearest other rows by a full distance matrix, the earlier of equals first."""
    distances = np.array(distances, dtype=np.float64)
    np.fill_diagonal(distances, np.inf)
    order = np.argsort(distances, axis=1, kind="stable")
    ranked = np.take_along_axis(distances, order, axis=1)[:, : k + 1]
    # The profiles lie far from ties, so rounding cannot reorder the k nearest.
    assert np.diff(ranked, axis=1).min() > 1e-9
    return order[:, :k]


@pytest.mark.parametrize("space", ["l2", "ip", "cosine"])
def test_nearest_feature_profiles_rank_every_distance_of_their_space(space):
    from scipy.spatial.distance import cdist

    profiles = np.random.default_rng(7).normal(size=(61, 9))
    distances = {
        "l2": cdist(profiles, profiles, "sqeuclidean"),
        "ip": 1.0 - profiles @ profiles.T,
        "cosine": cdist(profiles, profiles, "cosine"),
    }[space]

    neighbors = nearest_feature_profiles(profiles, 7, space=space)

    np.testing.assert_array_equal(neighbors, _reference_neighbors(distances, 7))
    assert neighbors.dtype == np.int64


def _summed_neighbors(profiles: np.ndarray, k: int, space: str = "l2") -> np.ndarray:
    """Each row's k nearest other rows by distances summed over the bins in order, the earlier of equals first.

    Each bin's difference, or product, is rounded, squared and added in turn,
    one array operation at a time, as the exact search sums them.
    """
    values = np.asarray(profiles, dtype=np.float64)
    with np.errstate(over="ignore", invalid="ignore"):
        if space == "cosine":
            squares = np.zeros(len(values))
            for column in values.T:
                squares += column * column
            values = values / np.sqrt(squares)[:, None]
        sums = np.zeros((len(values), len(values)))
        for column in values.T:
            if space == "l2":
                offset = column[None, :] - column[:, None]
                sums += offset * offset
            else:
                sums += column[None, :] * column[:, None]
    if space != "l2":
        sums = 1.0 - sums
    order = np.argsort(sums, axis=1, kind="stable")
    return np.array([ranked[ranked != row][:k] for row, ranked in enumerate(order)])


def _every_distance_neighbors(monkeypatch, profiles, n_neighbors, **options):
    """The neighbors of the search that sums every distance, with no candidates from BLAS."""
    from cytearc.trajectory import feature_dynamics

    with monkeypatch.context() as patch:
        # As many candidates beyond the neighbors as profiles leave none out.
        patch.setattr(feature_dynamics, "_EXTRA_CANDIDATES", len(profiles))
        return nearest_feature_profiles(profiles, n_neighbors, **options)


# The small case runs the search as Python, whose lines coverage sees.
@pytest.mark.parametrize("space", ["l2", "ip", "cosine"])
@pytest.mark.parametrize(
    ("n_profiles", "n_bins", "n_neighbors", "nthreads", "source"),
    [
        (600, 50, 11, 4, "jit"),
        (300, 2, 1, 1, "jit"),
        (200, 7, 30, 3, "jit"),
        (40, 6, 2, 2, "python"),
    ],
)
def test_nearest_feature_profiles_rank_candidates_from_blas_as_every_sum_ranks_them(
    monkeypatch, space, n_profiles, n_bins, n_neighbors, nthreads, source
):
    from cytearc.trajectory import feature_dynamics

    if source == "python":
        use_python_kernels(monkeypatch, feature_dynamics)
    profiles = np.random.default_rng(n_bins).normal(size=(n_profiles, n_bins))

    neighbors = nearest_feature_profiles(
        profiles, n_neighbors, space=space, nthreads=nthreads
    )

    np.testing.assert_array_equal(
        neighbors, _summed_neighbors(profiles, n_neighbors, space)
    )
    np.testing.assert_array_equal(
        neighbors,
        _every_distance_neighbors(
            monkeypatch, profiles, n_neighbors, space=space, nthreads=nthreads
        ),
    )


@pytest.mark.parametrize("space", ["l2", "ip", "cosine"])
def test_nearest_feature_profiles_keep_the_earliest_of_more_equal_profiles_than_candidates(
    monkeypatch, space
):
    # One profile repeated 30 times among 200, more than the 3 + 8 candidates
    # that each takes, so BLAS's distances, tied or rounded apart, cannot
    # pick the earliest copies.
    rng = np.random.default_rng(14)
    profiles = rng.normal(size=(200, 20))
    copies = np.sort(rng.choice(200, size=30, replace=False))
    profiles[copies] = rng.normal(size=20)

    neighbors = nearest_feature_profiles(profiles, 3, space=space, nthreads=2)

    if space != "ip":
        # Each copy lies nearest its copies, the earliest first; an inner
        # product prefers longer profiles.
        for copy in copies:
            np.testing.assert_array_equal(neighbors[copy], copies[copies != copy][:3])
    np.testing.assert_array_equal(neighbors, _summed_neighbors(profiles, 3, space))
    np.testing.assert_array_equal(
        neighbors,
        _every_distance_neighbors(monkeypatch, profiles, 3, space=space, nthreads=2),
    )


# Over 8,000 bins, the rounding of each sum grows with the bins. The small cases
# run the search as Python.
@pytest.mark.parametrize(
    ("space", "n_profiles", "n_bins", "source"),
    [
        ("l2", 300, 50, "jit"),
        ("l2", 100, 8000, "jit"),
        ("ip", 300, 50, "jit"),
        ("cosine", 300, 50, "jit"),
        ("l2", 40, 6, "python"),
        ("ip", 40, 6, "python"),
        ("cosine", 40, 6, "python"),
    ],
)
def test_nearest_feature_profiles_rank_every_profile_that_blas_rounding_could_leave_out(
    monkeypatch, space, n_profiles, n_bins, source
):
    from cytearc.trajectory import feature_dynamics

    if source == "python":
        use_python_kernels(monkeypatch, feature_dynamics)
    # Rows of mean 2**26 put each squared norm near 2**52 times the bins,
    # where floats lie 32 apart for 50 bins and 4,096 for 8,000, farther than
    # the distances between the profiles, about a sixth of the bins, and than
    # their products differ, so BLAS cannot order the profiles on any
    # platform.
    rng = np.random.default_rng(15)
    spread = rng.random((n_profiles, n_bins))
    profiles = 2.0**26 + (spread - spread.mean(axis=1, keepdims=True))
    if space == "l2":
        # A profile of zeros, whose distances round as much as the norms of
        # the others, which its own norm does not bound.
        profiles[0] = 0.0
    values = profiles
    if space == "cosine":
        values = profiles / np.linalg.norm(profiles, axis=1, keepdims=True)
    products = values @ values.T
    norms = np.einsum("ij,ij->i", values, values)
    fast = (
        norms[:, None] + norms[None, :] - 2.0 * products
        if space == "l2"
        else 1.0 - products
    )
    np.fill_diagonal(fast, np.inf)
    expected = _summed_neighbors(profiles, 11, space)
    by_blas = np.sort(np.argsort(fast, axis=1, kind="stable")[:, :11], axis=1)
    assert np.mean((by_blas != np.sort(expected, axis=1)).any(axis=1)) > 0.5

    neighbors = nearest_feature_profiles(profiles, 11, space=space, nthreads=2)

    np.testing.assert_array_equal(neighbors, expected)
    np.testing.assert_array_equal(
        neighbors,
        _every_distance_neighbors(monkeypatch, profiles, 11, space=space, nthreads=2),
    )


def test_nearest_feature_profiles_rank_distances_that_underflow(monkeypatch):
    # Differences of about 1e-162 square to a few multiples of the smallest
    # subnormal number or to 0, so the sums tie and BLAS rounds its distances
    # apart by as much as they differ.
    profiles = np.random.default_rng(16).normal(size=(300, 20)) * 3e-162

    neighbors = nearest_feature_profiles(profiles, 5, nthreads=2)

    np.testing.assert_array_equal(neighbors, _summed_neighbors(profiles, 5))
    np.testing.assert_array_equal(
        neighbors, _every_distance_neighbors(monkeypatch, profiles, 5, nthreads=2)
    )


# The square of 1e200 overflows, so the last profile lies infinitely far from
# every other; four squares of 6e153 sum to 1.4e308, which eight times over
# would overflow. Either way the last profile lies as far from every other,
# so its neighbors are the first five.
@pytest.mark.parametrize("value", [1e200, 6e153])
def test_nearest_feature_profiles_rank_profiles_whose_squares_overflow(value):
    profiles = np.random.default_rng(17).normal(size=(60, 4))
    profiles[-1] = value

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        neighbors = nearest_feature_profiles(profiles, 5, nthreads=2)

    np.testing.assert_array_equal(neighbors[-1], [0, 1, 2, 3, 4])
    np.testing.assert_array_equal(neighbors, _summed_neighbors(profiles, 5))


def test_nearest_feature_profiles_rank_two_profiles_whose_norms_overflow_together():
    # Profiles of 6e153 and 6e153 (1 + 2**-40) have finite squared norms,
    # 1.4e308 each, whose sum overflows, so BLAS's distance between them
    # would be infinity minus infinity; each is the other's nearest.
    profiles = np.random.default_rng(19).normal(size=(60, 4))
    profiles[-2] = 6e153
    profiles[-1] = 6e153 * (1 + 2.0**-40)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        neighbors = nearest_feature_profiles(profiles, 5, nthreads=2)

    assert neighbors[-2, 0] == 59
    assert neighbors[-1, 0] == 58
    np.testing.assert_array_equal(neighbors, _summed_neighbors(profiles, 5))


def _two_product(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Products a * b as p + e exactly, by Dekker's splitting."""
    product = a * b
    split = 2.0**27 + 1
    a_high = a * split - (a * split - a)
    b_high = b * split - (b * split - b)
    a_low, b_low = a - a_high, b - b_high
    error = ((a_high * b_high - product) + a_high * b_low + a_low * b_high) + (
        a_low * b_low
    )
    return product, error


def _within(target: float, center: float, radius: float) -> float:
    """``target`` rounded, then moved toward ``center`` until within ``radius`` of it."""
    value = float(target)
    while abs(value - center) > radius:
        value = math.nextafter(value, center)
    return value


def _worst_blas_neighbors(monkeypatch, profiles, n_neighbors, space, expected, scale):
    """The search's neighbors when BLAS rounds each product as far as ``scale`` times its bound allows.

    Every inner product of n terms, in any order, lies within n u of the
    exact one relative to the sum of their magnitudes (Jeannerod and Rump
    2013), and every squared norm within n u of itself. Here the products of
    each profile with its ``expected`` neighbors move down by ``scale`` times
    that bound, so those neighbors look farther, the products with every
    other profile move up, and the squared norms move up.
    """
    from cytearc.trajectory import feature_dynamics

    kernel = feature_dynamics._nearest_candidates
    unit = 2.0**-53
    moved: dict[str, np.ndarray] = {}

    def worst_case(values, norms, products, first, *rest):
        n_profiles, n_bins = values.shape
        if not moved:
            exact = np.empty((n_profiles, n_profiles))
            bound = np.empty((n_profiles, n_profiles))
            for row in range(n_profiles):
                product, error = _two_product(values[row][None, :], values)
                for other in range(n_profiles):
                    exact[row, other] = math.fsum([*product[other], *error[other]])
                    bound[row, other] = (
                        n_bins
                        * unit
                        * math.fsum(np.abs(product[other]))
                        * (1 - 4 * unit)
                    )
            moved["exact"], moved["bound"] = exact, bound
            squares = np.diag(exact)
            moved["norms"] = np.array(
                [
                    _within(
                        square * (1 + scale * n_bins * unit),
                        square,
                        scale * n_bins * unit * square * (1 - 4 * unit),
                    )
                    for square in squares
                ]
            )
        exact, bound = moved["exact"], moved["bound"]
        for index in range(products.shape[0]):
            row = first + index
            near = set(expected[row].tolist())
            for other in range(n_profiles):
                reach = scale * bound[row, other]
                sign = -1.0 if other in near else 1.0
                products[index, other] = _within(
                    exact[row, other] + sign * reach, exact[row, other], reach
                )
        squared = norms if space != "l2" else moved["norms"]
        return kernel(values, squared, products, first, *rest)

    with monkeypatch.context() as patch:
        patch.setattr(feature_dynamics, "_nearest_candidates", worst_case)
        neighbors = nearest_feature_profiles(
            profiles, n_neighbors, space=space, nthreads=2
        )
    assert moved, "the search ranked every distance without candidates"
    return neighbors


def _worst_blas_profiles(case: str) -> tuple[np.ndarray, int, str]:
    rng = np.random.default_rng(20)
    if case == "pairs":
        # Pairs of profiles 1e-3 apart near 2**19, whose nearest sum lies far
        # below the n_neighbors-th.
        pairs = 2.0**19 + rng.random((60, 50))
        spread = np.tile([[0.0], [1e-3]], (60, 1)) * rng.random((120, 50))
        return np.repeat(pairs, 2, axis=0) + spread, 11, "l2"
    if case == "offset":
        # Profiles near 2**20, and one of zeros, whose distances round with
        # the others' norms, not its own.
        profiles = 2.0**20 + rng.random((120, 50))
        profiles[0] = 0.0
        return profiles, 11, "l2"
    if case == "long":
        # One profile of 2**20 in its first bin, and 120 in the other bins
        # whose squared norms are all 16: from the long profile, their sums
        # round apart by up to 2.7e-3, each square rounded beside 2**40, while
        # BLAS's distances tie at 2**40 + 16, rounded once. Only the long
        # profile's own share of the bound covers that rounding.
        others = np.zeros((120, 50))
        others[:, 1:] = rng.random((120, 49))
        others *= np.sqrt(16.0 / np.einsum("ij,ij->i", others, others))[:, None]
        long = np.zeros((1, 50))
        long[0, 0] = 2.0**20
        return np.vstack([long, others]), 11, "l2"
    # Inner products near 2**-54, where 1 - a.b rounds to 1 or to 1 - u:
    # the nearest profile's product, 2**-54 + 2**-106, lies just above u / 2,
    # and a product moved down by its bound, 1.5 * 2**-106, rounds 1 - a.b
    # to 1, as for the farther profiles. Only the 1 that the bound adds for
    # an inner product covers that rounding: the norms lie near 2**-48.
    query = [2.0**-30, 0.0, 0.0]
    near = [2.0**-24 + 2.0**-76, 0.0, 0.0]
    far = [-(2.0**-20), 0.0, 0.0]
    return np.array([query] + [near] * 10 + [far] * 10), 1, "ip"


# Products moved by their whole bound, which any BLAS could return, and by
# four times their bound, which the limit's margin of four still covers.
@pytest.mark.parametrize(
    ("case", "scale"),
    [
        ("pairs", 1.0),
        ("offset", 1.0),
        ("offset", 4.0),
        ("long", 1.0),
        ("tiny inner products", 1.0),
    ],
)
def test_nearest_feature_profiles_stay_exact_where_blas_rounds_its_worst(
    monkeypatch, case, scale
):
    profiles, n_neighbors, space = _worst_blas_profiles(case)
    expected = _summed_neighbors(profiles, n_neighbors, space)

    neighbors = _worst_blas_neighbors(
        monkeypatch, profiles, n_neighbors, space, expected, scale
    )

    np.testing.assert_array_equal(neighbors, expected)


def test_nearest_feature_profiles_put_the_earlier_of_equally_near_profiles_first():
    profiles = np.array([[2.0], [0.0], [4.0], [3.0], [1.0]])

    # Squared distances of whole numbers are exact. From 2, the values 3 and 1
    # lie at 1 and the values 0 and 4 at 4; each pair keeps its rows' order.
    np.testing.assert_array_equal(
        nearest_feature_profiles(profiles, 4),
        [[3, 4, 1, 2], [4, 0, 3, 2], [3, 0, 4, 1], [0, 2, 4, 1], [0, 1, 3, 2]],
    )
    # A full list keeps the earlier of two equally near profiles.
    np.testing.assert_array_equal(
        nearest_feature_profiles(profiles, 1).ravel(), [3, 4, 3, 0, 0]
    )
    # A profile equal to another is its nearest, and never its own neighbor;
    # the middle profile lies as near to both, and takes the first.
    duplicated = np.array([[1.0, 2.0], [5.0, 5.0], [1.0, 2.0]])
    np.testing.assert_array_equal(
        nearest_feature_profiles(duplicated, 1).ravel(), [2, 0, 0]
    )


def _beside_far_profiles(profiles: np.ndarray, n_far: int) -> np.ndarray:
    """The profiles followed by profiles far from them, so that a search can leave some out."""
    far = 1e3 + np.random.default_rng(18).random((n_far, profiles.shape[1]))
    return np.vstack([profiles, far])


# Three profiles alone are ranked by every distance; beside 30 far ones, by
# the candidates that BLAS picks, 2 + 8 for each.
@pytest.mark.parametrize("n_far", [0, 30])
def test_nearest_feature_profiles_sum_each_distance_over_the_bins_in_order(n_far):
    # 2**-54, the square of 2**-27, is a quarter of the spacing of floats at 1.
    quarter = 2.0**-27
    profiles = np.array(
        [
            [0.0, 0.0, 0.0, 0.0, 0.0],
            # Four quarters first make 2**-52, which 1 then keeps: 1 + 2**-52.
            [quarter, quarter, quarter, quarter, 1.0],
            # 1 first rounds each quarter away: the sum is 1.
            [1.0, quarter, quarter, quarter, quarter],
        ]
    )

    # Both sums are 1 + 2**-52 exactly, which would put row 1 first; summed in
    # order, row 2 is nearer.
    neighbors = nearest_feature_profiles(_beside_far_profiles(profiles, n_far), 2)
    assert neighbors[0].tolist() == [2, 1]


@pytest.mark.parametrize("n_far", [0, 30])
def test_nearest_feature_profiles_round_each_product_before_adding_it(n_far):
    # x**2 and y**2 round to 1 + 2**-29 and 1 + 24 * 2**-30 + 2**-52, and both
    # sums round to 2 + 26 * 2**-30, a tie that the earlier row wins. A fused
    # multiply-add rounds the second product only with the sum, which puts
    # [x, y] one unit in the last place nearer than [y, x].
    x, y = 1 + 2**-30, 1 + 12 * 2**-30
    profiles = np.array([[0.0, 0.0], [y, x], [x, y]])

    neighbors = nearest_feature_profiles(_beside_far_profiles(profiles, n_far), 2)
    assert neighbors[0].tolist() == [1, 2]


@pytest.mark.parametrize("n_far", [0, 20])
def test_nearest_feature_profiles_rank_equal_sums_in_the_order_of_the_profiles(n_far):
    # From [2**26, 0], the profiles [2**26 - 1, 0] and [2**26 + 1, 0] both lie
    # at 1. BLAS's distance of the later is 0: its squared norm plus that of
    # [2**26, 0], 2**53 + 2**27 + 1, rounds to an even number. That of the
    # earlier stays 1. Ranked in BLAS's order, the later would come first.
    base = 2.0**26
    profiles = np.array([[base, 0.0], [base - 1.0, 0.0], [base + 1.0, 0.0]])

    neighbors = nearest_feature_profiles(_beside_far_profiles(profiles, n_far), 1)
    assert neighbors[0].tolist() == [1]


# Twelve profiles, which leave none out of 4 + 8 candidates, are ranked by
# every distance, here in blocks of one row for each of the two threads: 6
# blocks. Forty are ranked from candidates, in blocks of two rows for each
# thread, as many as the 3 bins rounded up to whole rows: 10 blocks.
@pytest.mark.parametrize(("n_profiles", "n_blocks"), [(12, 6), (40, 10)])
def test_nearest_feature_profiles_stop_between_blocks_and_report_each(
    monkeypatch, n_profiles, n_blocks
):
    from cytearc.trajectory import feature_dynamics
    from cytearc.utils.progress import observe_progress
    from cytearc.utils.shutdown import ShutdownRequested, ShutdownToken, shutdown_scope

    profiles = np.random.default_rng(12).normal(size=(n_profiles, 3))
    monkeypatch.setattr(feature_dynamics, "_BLOCK_OPERATIONS", 1)
    updates: list[tuple[str | None, int, int | None]] = []

    def observe(_bar: int, description: str | None, done: int, total: int | None):
        updates.append((description, done, total))

    with observe_progress(observe):
        blocked = nearest_feature_profiles(profiles, 4, nthreads=2)

    np.testing.assert_array_equal(blocked, _summed_neighbors(profiles, 4))
    assert updates == [
        ("Finding feature neighbors", done, n_blocks) for done in range(1, n_blocks + 1)
    ]

    # A request to stop, made once the first block is done, ends the search
    # before the second.
    token = ShutdownToken()
    updates.clear()

    def stop(_bar: int, description: str | None, done: int, total: int | None):
        updates.append((description, done, total))
        token.request(reason="stop the search")

    with shutdown_scope(token), observe_progress(stop):
        with pytest.raises(ShutdownRequested, match="stop the search"):
            nearest_feature_profiles(profiles, 4, nthreads=2)
    assert updates == [("Finding feature neighbors", 1, n_blocks)]


# Profiles of about 1, ranked from candidates, and of 1e160, whose squared
# norms overflow, ranked by every distance.
@pytest.mark.parametrize("scale", [1.0, 1e160])
@pytest.mark.parametrize(
    ("n_profiles", "n_bins", "nthreads", "space"),
    [(3000, 50, 4, "l2"), (2000, 200, 2, "ip")],
)
def test_nearest_feature_profiles_bytes_count_what_the_search_holds(
    n_profiles, n_bins, nthreads, space, scale
):
    import tracemalloc

    from cytearc.trajectory.feature_dynamics import nearest_feature_profiles_bytes

    profiles = np.random.default_rng(13).normal(size=(n_profiles, n_bins)) * scale
    # A first search compiles the kernel and makes what a process makes once.
    nearest_feature_profiles(profiles, 11, nthreads=nthreads, space=space)
    tracemalloc.start()
    before, _ = tracemalloc.get_traced_memory()
    nearest_feature_profiles(profiles, 11, nthreads=nthreads, space=space)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    # The transposed copy, a row of distances for each thread and the
    # neighbors, held at once, beside the progress bar's objects.
    arrays = n_profiles * n_bins * 8 + nthreads * n_profiles * 8 + n_profiles * 11 * 8
    if scale == 1.0:
        # Or the squared norms, at least as many rows of products as bins,
        # and the neighbors.
        least = n_profiles * 8 + n_bins * n_profiles * 8 + n_profiles * 11 * 8
    else:
        least = arrays
    held = peak - before
    assert least <= held
    assert held_within_charge(
        held,
        nearest_feature_profiles_bytes(n_profiles, n_bins, 11, nthreads, space=space),
    )
    charged = nearest_feature_profiles_bytes(
        n_profiles, n_bins, 11, nthreads, space=space
    )
    assert charged >= arrays
    # A cosine search also holds the unit profiles.
    assert (
        nearest_feature_profiles_bytes(n_profiles, n_bins, 11, nthreads, space="cosine")
        == charged + n_profiles * n_bins * 8
    )


def test_nearest_feature_profiles_do_not_depend_on_the_threads():
    profiles = np.random.default_rng(11).normal(size=(101, 6))

    one = nearest_feature_profiles(profiles, 5, nthreads=1)

    for nthreads in (3, 200):
        np.testing.assert_array_equal(
            nearest_feature_profiles(profiles, 5, nthreads=nthreads), one
        )


@pytest.mark.parametrize(
    ("profiles", "options", "message"),
    [
        (np.zeros(4), {}, "matrix of features by bins"),
        (np.array([[0.0, 1.0], [np.nan, 1.0], [1.0, 1.0]]), {}, "must be finite"),
        (np.array([[0.0, 1.0], [np.inf, 1.0], [1.0, 1.0]]), {}, "must be finite"),
        (np.eye(3), {"n_neighbors": 0}, r"1 <= n_neighbors < 3"),
        (np.eye(3), {"n_neighbors": 3}, r"1 <= n_neighbors < 3"),
        (np.eye(3), {"space": "hamming"}, "space must be one of"),
        (np.eye(3), {"nthreads": 0}, "nthreads must be at least 1"),
        (
            np.array([[1.0, 0.0], [0.0, 0.0], [0.0, 1.0]]),
            {"space": "cosine"},
            r"not all zeros; the profiles at \[1\] are",
        ),
    ],
)
def test_nearest_feature_profiles_refuse_what_they_cannot_rank(
    profiles, options, message
):
    with pytest.raises(ValueError, match=message):
        nearest_feature_profiles(profiles, **{"n_neighbors": 1, **options})


@pytest.mark.parametrize(
    "options", [{"n_neighbors": True}, {"n_neighbors": 1.0}, {"nthreads": 2.0}]
)
def test_nearest_feature_profiles_take_whole_numbers(options):
    name = next(iter(options))
    with pytest.raises(TypeError, match=f"^{name} must be an integer$"):
        nearest_feature_profiles(np.eye(3), **{"n_neighbors": 1, **options})


def test_knn_clustering_numbers_modules_from_the_earliest_median_peak():
    # Three far-apart groups whose profiles peak at the last, the first and
    # the third of four bins, in row order.
    centers = 3.0 * np.eye(4)[[3, 0, 2]]
    rng = np.random.default_rng(6)
    profiles = np.repeat(centers, 5, axis=0) + rng.normal(scale=0.01, size=(15, 4))

    labels = knn_clustering(profiles, 2, 3, 1)

    np.testing.assert_array_equal(labels, np.repeat([3, 1, 2], 5))


def test_knn_clustering_numbers_modules_whose_peaks_tie_in_the_order_of_the_cut():
    # Twenty far-apart groups of 3 to 22 profiles, all peaking at the first
    # bin, so the median peaks of their modules tie; NumPy's quicksort keeps
    # the order of 16 tied values but not of 20. The rows hold the groups in
    # an order that their sizes do not follow.
    sizes = np.arange(3, 23)
    rng = np.random.default_rng(5)
    centers = np.zeros((20, 21))
    centers[:, 0] = 100.0
    centers[np.arange(20), np.arange(1, 21)] = 50.0
    order = rng.permutation(20)
    profiles = np.concatenate(
        [
            centers[group] + rng.normal(scale=0.01, size=(sizes[group], 21))
            for group in order
        ]
    )
    assert (profiles.argmax(axis=1) == 0).all()

    labels = knn_clustering(profiles, 2, 20, 1)

    # The cut labels its clusters by decreasing size, so the group of s
    # profiles is module 23 - s.
    np.testing.assert_array_equal(
        labels,
        np.concatenate([np.full(sizes[group], 23 - sizes[group]) for group in order]),
    )


def test_knn_clustering_measures_the_distance_that_space_names():
    # Two rays 0.3 radians apart, each with four profiles near length 1 and
    # four near length 10. Cosine distances join each ray; squared Euclidean
    # distances join the near profiles of both rays, and the far ones.
    lengths = np.array([1.0, 1.01, 1.02, 1.03, 10.0, 10.01, 10.02, 10.03])
    rays = (np.array([1.0, 0.0]), np.array([np.cos(0.3), np.sin(0.3)]))
    profiles = np.concatenate([np.outer(lengths, ray) for ray in rays])
    ray = np.repeat([0, 1], 8)
    far = np.tile(lengths > 5, 2)

    by_angle = knn_clustering(profiles, 4, 2, 1, space="cosine")
    by_position = knn_clustering(profiles, 4, 2, 1)

    assert len(set(zip(ray.tolist(), by_angle.tolist(), strict=True))) == 2
    assert len(set(zip(far.tolist(), by_position.tolist(), strict=True))) == 2


def test_knn_clustering_gives_the_same_modules_on_any_thread_count():
    rng = np.random.default_rng(9)
    profiles = np.repeat(rng.normal(scale=3.0, size=(6, 8)), 20, axis=0)
    profiles += rng.normal(size=profiles.shape)

    one = knn_clustering(profiles, 5, 6, 1)

    np.testing.assert_array_equal(knn_clustering(profiles, 5, 6, 4), one)
    assert sorted(np.unique(one)) == list(range(1, 7))


def _aggregation_artifacts(datastore) -> set:
    return set(
        datastore.artifacts.list(
            kind="pseudotime_aggregation",
            from_assay="RNA",
        )
    )


def test_aggregation_rejects_infeasible_clustering_before_starting_artifact(
    datastore,
    pseudotime_scoring,
    few_features,
):
    before = _aggregation_artifacts(datastore)

    # With one neighbor, mutual nearest pairs split the feature graph into
    # far more components than two modules can hold.
    with pytest.raises(ValueError, match="disconnected components"):
        datastore.trajectory.aggregation(
            pseudotime_scoring,
            features=few_features,
            window_size=10,
            chunk_size=5,
            n_neighbors=1,
            n_clusters=2,
            invalidate_cache=True,
        )

    assert _aggregation_artifacts(datastore) == before


def test_aggregation_min_exp_filter_failure_creates_no_artifact(
    datastore,
    pseudotime_scoring,
    few_features,
):
    before = _aggregation_artifacts(datastore)

    with pytest.raises(ValueError, match="min_exp") as error:
        datastore.trajectory.aggregation(
            pseudotime_scoring,
            features=few_features,
            min_exp=1e12,
            window_size=10,
            chunk_size=5,
            n_neighbors=3,
            n_clusters=2,
            invalidate_cache=True,
        )

    assert "Only 0 of" in str(error.value)
    assert _aggregation_artifacts(datastore) == before


# The options of the aggregations that find their number of modules.
_FOUND = {"window_size": 100, "chunk_size": 20, "n_clusters": "auto"}


def test_aggregation_finds_modules_of_the_features_that_change(
    datastore, pseudotime_scoring, detected_features
):
    from scipy.stats import f as f_distribution
    from scipy.stats import false_discovery_control

    from cytearc.storage.artifacts import artifact_group
    from cytearc.storage.selections import read_stored_selection_indices

    # A quarter of the features have a lower mean than this one.
    ref = datastore.trajectory.aggregation(
        pseudotime_scoring, features=detected_features, min_exp=0.02, **_FOUND
    )

    group = artifact_group(datastore.zw, ref)
    selected = np.asarray(group["feature_indices"][:], dtype=np.int64)
    data = np.asarray(group["data"][:])
    valid = np.asarray(group["valid_features"][:])
    modules = np.asarray(group["feature_clusters"][:])
    table = datastore.trajectory.load_aggregation(ref).table

    # The same test from the raw counts: the bins are the means of rolling
    # means, and the covariance that noise gives them is written out from the
    # differences between neighbors in pseudotime.
    scored = datastore.trajectory.load_pseudotime(pseudotime_scoring)
    cells = read_stored_selection_indices(
        datastore.zw,
        scored.cell_selection,
        kind="cell_selection",
        scope="datastore",
        assay=None,
        table_path="cellData",
    )[scored.valid]
    order = np.argsort(scored.values[scored.valid], kind="stable")
    counts = np.asarray(
        datastore.RNA.rawData._backing.oindex[cells, selected], dtype=float
    )[order]
    cells = cells[order]
    totals = np.asarray(datastore.cells.fetch_all("RNA_nCounts"), dtype=float)[cells]
    values = float(datastore.RNA.sf) * counts / totals[:, None]

    def binned(matrix):
        # A centered window of an even width reaches one cell further on the
        # right, where the window of pandas reaches it on the left.
        smooth = (
            pd.DataFrame(matrix[::-1])
            .rolling(100, min_periods=1, center=True)
            .mean()
            .to_numpy()[::-1]
        )
        return np.stack([part.mean(0) for part in np.array_split(smooth, 20)])

    n_cells = len(cells)
    unit = binned(np.eye(n_cells))
    unit -= unit.mean(0)
    profiles = binned(values)
    centers = profiles.mean(0)
    scatters = np.square(profiles - centers).sum(0)
    halves = np.diff(values, axis=0) ** 2 / 2
    # The first and the last cell have one neighbor, the others two.
    variances = np.vstack([halves[:1], (halves[1:] + halves[:-1]) / 2, halves[-1:]])
    above = values - values.min(0)
    parts = np.array_split(np.arange(n_cells), 20)
    sizes = np.array([len(part) for part in parts])
    # What part of its noise, and how many cells' worth of its values, each
    # feature has in each bin.
    varied = halves.sum(0) > 0
    noise = np.stack([variances[part].sum(0) for part in parts])
    noise = np.divide(noise, variances.sum(0), where=varied, out=np.zeros_like(noise))
    worth = np.stack([above[part].sum(0) for part in parts]) * n_cells
    worth = np.divide(worth, above.sum(0), where=varied, out=np.zeros_like(worth))
    expressed = values.mean(0) > 0.02
    seen = np.count_nonzero(above, axis=0)
    left = np.flatnonzero(expressed & varied)
    p_values = np.ones(len(selected))
    patterns = np.zeros(len(selected))
    groups = 0
    while len(left):
        # At least 200 features seen in the fewest cells share noise levels.
        most = np.sort(seen[left])[min(200, len(left)) - 1]
        group = left[seen[left] <= most]
        if len(left) - len(group) < 200:
            group = left
        left = np.setdiff1d(left, group)
        groups += 1
        levels = np.ones(20)
        for _ in range(100):
            fitted = (noise[:, group] * (levels @ worth[:, group])).sum(1)
            levels = (sizes + fitted) / (sizes + worth[:, group].sum(1))
            levels *= n_cells / (sizes @ levels)
        spectrum = np.linalg.eigvalsh((unit * np.repeat(levels, sizes)) @ unit.T)
        trace, square, cube = (np.sum(spectrum**power) for power in (1, 2, 3))
        # The variance of each cell if the feature had the same value in all.
        even = variances[:, group].sum(0) / (levels @ worth[:, group])
        degrees = square**3 / cube**2
        excess = scatters[group] / even - trace
        patterns[group] = np.maximum(1 - even * trace / scatters[group], 0)
        p_values[group] = f_distribution.sf(
            np.maximum(1 + excess / np.sqrt(square * degrees), 0.0),
            degrees,
            2 * variances[:, group].sum(0) ** 2 / np.square(halves[:, group]).sum(0),
        )
    assert groups > 1
    adjusted = np.full(len(selected), np.nan)
    adjusted[expressed] = false_discovery_control(p_values[expressed])
    expected = np.nan_to_num(adjusted, nan=1.0) <= 0.01

    np.testing.assert_array_equal(valid, expected)
    assert 0 < valid.sum() < expressed.sum() < 0.9 * len(selected)

    # The table says the same of every selected feature.
    np.testing.assert_array_equal(table["feature_index"], selected)
    np.testing.assert_array_equal(
        table["status"],
        np.select([expected, expressed], ["changes", "does not change"], "not tested"),
    )
    np.testing.assert_allclose(table["mean_expression"], values.mean(0), rtol=1e-6)
    shrunk = centers + patterns * (profiles - centers)
    pseudotime = scored.values[scored.valid][order]
    bins = np.array([pseudotime[part].mean() for part in parts])
    folds = np.log2(shrunk.max(0) / shrunk.min(0))
    # P-values are compared by their ratio, down to the smallest, and fold
    # changes, which may be zero, by their difference.
    for name, found, rtol, atol in (
        ("p_value", p_values, 1e-3, 0.0),
        ("p_value_adjusted", adjusted, 1e-3, 0.0),
        ("log2_fold_change", folds, 0.0, 1e-5),
        ("peak_pseudotime", bins[profiles.argmax(0)], 1e-9, 0.0),
    ):
        np.testing.assert_allclose(
            table[name],
            np.where(expressed, found, np.nan),
            rtol=rtol,
            atol=atol,
            err_msg=name,
        )

    np.testing.assert_array_equal(data[~valid], 0.0)
    np.testing.assert_array_equal(modules[~valid], -1)
    count = modules.max()
    assert count > 1
    assert set(modules[valid]) == set(range(1, count + 1))
    shapes = data[valid] - data[valid].mean(1, keepdims=True)
    shapes /= shapes.std(1, keepdims=True)
    averages = [
        shapes[modules[valid] == number].mean(0) for number in range(1, count + 1)
    ]
    assert (np.corrcoef(averages) - np.eye(count)).max() <= 0.85


def test_found_modules_are_loaded_and_grouped_without_the_features_left_out(
    datastore, pseudotime_scoring, detected_features, tmp_path
):
    import shutil

    from cytearc.datastore.datastore import DataStore
    from cytearc.storage.artifacts import artifact_group

    ref = datastore.trajectory.aggregation(
        pseudotime_scoring, features=detected_features, **_FOUND
    )

    group = artifact_group(datastore.zw, ref)
    valid = np.asarray(group["valid_features"][:])
    loaded = datastore.trajectory.load_aggregation(ref)

    assert not valid.all()
    np.testing.assert_array_equal(
        loaded.feature_indices, np.asarray(group["feature_indices"][:])[valid]
    )
    assert loaded.feature_clusters.min() == 1
    # The table has a row for each of them all, and a module where they have one.
    table = loaded.table
    assert list(table.columns) == [
        "feature_index",
        "feature_name",
        "feature_id",
        "status",
        "mean_expression",
        "p_value",
        "p_value_adjusted",
        "log2_fold_change",
        "peak_pseudotime",
        "module",
    ]
    assert table["module"].dtype == "Int64"
    np.testing.assert_array_equal(table["module"].notna(), valid)
    kept = table[valid]
    np.testing.assert_array_equal(kept["module"], loaded.feature_clusters)
    np.testing.assert_array_equal(kept["feature_name"], loaded.feature_names)
    np.testing.assert_array_equal(kept["feature_id"], loaded.feature_ids)
    names, ids = (datastore.RNA.feats.fetch_all(name) for name in ("names", "ids"))
    np.testing.assert_array_equal(table["feature_name"], names[table["feature_index"]])
    np.testing.assert_array_equal(table["feature_id"], ids[table["feature_index"]])
    # Each peak is where the profile that the result returns is highest.
    peaks = np.asarray(loaded.data).argmax(1)
    assert kept.groupby(peaks)["peak_pseudotime"].nunique().max() == 1
    assert kept.groupby(peaks)["peak_pseudotime"].first().is_monotonic_increasing
    # The other tests share the store, which must not gain an assay.
    shutil.copytree(datastore.zarr_loc, tmp_path / "copy.zarr")
    copied = DataStore(str(tmp_path / "copy.zarr"), default_assay="RNA")
    copied.add_grouped_assay(ref, assay_label="FOUND_MODULES")
    assert copied.FOUND_MODULES.feats.N == loaded.feature_clusters.max()


def test_what_draws_found_modules_is_charged_beside_their_table(
    datastore, pseudotime_scoring, detected_features, pseudotime_aggregation
):
    from cytearc.storage.budget import ResourceBudget
    from cytearc.utils.memory_budget import MemoryBudgetError

    # Modules of the same features and profiles, whose number was found or
    # given. Only the first have a table, which stays loaded while a drawing
    # holds a gigabyte.
    trajectory = datastore.trajectory
    found = trajectory.aggregation(
        pseudotime_scoring,
        features=detected_features,
        n_clusters="auto",
        window_size=50,
        chunk_size=10,
    )
    table = trajectory.load_aggregation(found).table
    assert trajectory.load_aggregation(pseudotime_aggregation).table is None
    whole = datastore.memoryBytes, datastore.resources
    datastore.memoryBytes, datastore.resources = 1, ResourceBudget(1, 1)
    needed = []
    try:
        for ref in (found, pseudotime_aggregation):
            with pytest.raises(MemoryBudgetError) as refusal:
                datastore._load_aggregation_with_pseudotime(
                    ref, drawing_bytes=lambda *_sizes: 10**9
                )
            needed.append(refusal.value.needed_bytes)
    finally:
        datastore.memoryBytes, datastore.resources = whole
    size = int(table.memory_usage(deep=True).sum())
    assert size > 1_000_000
    assert needed[0] - needed[1] >= size


def test_found_modules_saved_without_their_statistics_are_computed_anew(
    datastore, pseudotime_scoring, detected_features, tmp_path
):
    import shutil

    from cytearc.datastore.datastore import DataStore
    from cytearc.storage.artifacts import artifact_group, fingerprint_stored_arrays
    from cytearc.trajectory.artifacts import AGGREGATION_PAYLOAD, CHANGE_STATISTICS

    saved = datastore.trajectory.aggregation(
        pseudotime_scoring, features=detected_features, **_FOUND
    )
    # A copy whose aggregation is in the form from before the statistics were
    # saved: without their arrays, with the fingerprint of the others.
    shutil.copytree(datastore.zarr_loc, tmp_path / "copy.zarr")
    copied = DataStore(str(tmp_path / "copy.zarr"), default_assay="RNA")
    group = artifact_group(copied.zw, saved)
    del group[CHANGE_STATISTICS[0]]
    # One that lost a single array is damaged, whatever version saved it.
    for use in (
        lambda: copied.trajectory.load_aggregation(saved),
        lambda: copied.plots.pseudotime_heatmap(aggregation=saved, show=False),
    ):
        with pytest.raises(ValueError, match="payload") as damaged:
            use()
        assert "earlier version" not in str(damaged.value)
    for name in CHANGE_STATISTICS[1:]:
        del group[name]
    group.attrs["payload_fingerprint"] = fingerprint_stored_arrays(
        group, AGGREGATION_PAYLOAD
    )

    with pytest.raises(
        ValueError,
        match="saved by an earlier version of CyteArc, without the arrays "
        "mean_expression, p_value, p_value_adjusted, log2_fold_change, "
        r"peak_pseudotime; call ds\.trajectory\.aggregation with the same "
        "arguments again, which saves it anew",
    ):
        copied.trajectory.load_aggregation(saved)
    again = copied.trajectory.aggregation(
        pseudotime_scoring, features=detected_features, **_FOUND
    )

    assert again != saved
    pd.testing.assert_frame_equal(
        copied.trajectory.load_aggregation(again).table,
        datastore.trajectory.load_aggregation(saved).table,
    )


@pytest.mark.parametrize("log_transform", [False, True])
def test_fold_changes_are_those_of_the_returned_profiles(
    datastore, pseudotime_scoring, mark_hvgs, log_transform
):
    from scipy.stats import spearmanr

    loaded = datastore.trajectory.load_aggregation(
        datastore.trajectory.aggregation(
            pseudotime_scoring,
            features=mark_hvgs,
            log_transform=log_transform,
            z_scale=False,
            **_FOUND,
        )
    )

    table = loaded.table[loaded.table["status"] == "changes"]
    profiles = np.asarray(loaded.data)
    found = table["log2_fold_change"].to_numpy()
    center, low, high = profiles.mean(1), profiles.min(1), profiles.max(1)
    # What part of its distances from its mean a profile must keep to change
    # by that much: the difference of profiles of log1p values, and the ratio
    # of others.
    if log_transform:
        kept = found * np.log(2.0) / (high - low)
    else:
        ratio = 2.0**found
        kept = center * (ratio - 1) / ((high - center) - ratio * (low - center))
    assert len(table) > 50
    assert ((kept > 0.0) & (kept < 1.0)).all()
    # The clearer the change, the more is kept.
    assert spearmanr(table["p_value"], kept).statistic < -0.9


def test_found_modules_are_reused_for_the_same_limit_only(
    datastore, pseudotime_scoring, detected_features
):
    def aggregate(**options):
        return datastore.trajectory.aggregation(
            pseudotime_scoring, features=detected_features, **{**_FOUND, **options}
        )

    found = aggregate()

    # The default limit is recorded by its value.
    assert aggregate(max_module_correlation=0.85) == found
    parameters = datastore.artifacts.inspect(found).provenance["parameters"]
    assert parameters["max_module_correlation"] == 0.85
    assert parameters["n_neighbours"] is None
    finer = aggregate(max_module_correlation=0.95)
    assert finer != found
    assert (
        datastore.trajectory.load_aggregation(finer).feature_clusters.max()
        > datastore.trajectory.load_aggregation(found).feature_clusters.max()
    )


def test_a_number_of_modules_keeps_the_record_that_earlier_releases_saved(
    datastore, pseudotime_scoring, few_features
):
    options = {"features": few_features, "window_size": 50, "chunk_size": 10}
    default = datastore.trajectory.aggregation(
        pseudotime_scoring, n_clusters=3, **options
    )

    assert default == datastore.trajectory.aggregation(
        pseudotime_scoring, n_clusters=3, n_neighbors=11, **options
    )
    parameters = datastore.artifacts.inspect(default).provenance["parameters"]
    assert parameters["n_neighbours"] == 11
    assert "max_module_correlation" not in parameters
    # Its features are not tested for a change, so there is no table.
    assert datastore.trajectory.load_aggregation(default).table is None


@pytest.mark.parametrize(
    ("options", "error", "message"),
    [
        ({"n_neighbors": 11}, ValueError, "n_neighbors is only valid when n_clusters"),
        ({"ann_params": {}}, ValueError, "ann_params is only valid when n_clusters"),
        ({"n_clusters": "best"}, ValueError, "an integer or 'auto', not 'best'"),
        ({"n_clusters": 3.0}, TypeError, "n_clusters must be an integer or 'auto'"),
        ({"n_clusters": True}, TypeError, "n_clusters must be an integer or 'auto'"),
        ({"n_clusters": 0}, ValueError, "n_clusters must be at least 1"),
        (
            {"n_clusters": 3, "max_module_correlation": 0.85},
            ValueError,
            "only valid when n_clusters='auto'",
        ),
        ({"max_module_correlation": 1.0}, ValueError, "must be less than 1.0"),
        ({"max_module_correlation": 0}, ValueError, "must be greater than 0.0"),
        ({"max_module_correlation": "0.9"}, TypeError, "must be a real number"),
        ({"nan_cluster_value": 40}, ValueError, "nan_cluster_value must be below 1"),
        ({"chunk_size": 2}, ValueError, "at least 3 bins; chunk_size gives 2"),
        ({"min_exp": 1e12}, ValueError, "Only 0 of 40 selected features .* 0 of them"),
    ],
)
def test_aggregation_refuses_settings_that_cannot_find_modules(
    datastore, pseudotime_scoring, few_features, options, error, message
):
    before = _aggregation_artifacts(datastore)

    with pytest.raises(error, match=message):
        datastore.trajectory.aggregation(
            pseudotime_scoring, features=few_features, **{**_FOUND, **options}
        )

    assert _aggregation_artifacts(datastore) == before


def test_aggregation_charges_finding_modules_to_its_memory_budget(
    datastore, pseudotime_scoring, few_features, monkeypatch
):
    import cytearc.datastore._operations.trajectory as operations
    from cytearc.utils.memory_budget import MemoryBudgetError

    before = _aggregation_artifacts(datastore)
    charged = []

    def modules_bytes(*args):
        charged.append(args)
        return 1 << 50

    monkeypatch.setattr(operations, "_distinct_modules_bytes_impl", modules_bytes)

    with pytest.raises(MemoryBudgetError):
        datastore.trajectory.aggregation(
            pseudotime_scoring, features=few_features, **_FOUND, invalidate_cache=True
        )

    assert charged == [(40, 20)]
    assert _aggregation_artifacts(datastore) == before


@pytest.mark.slow
def test_aggregation_and_marker_search_complete_within_a_small_budget(tmp_path):
    from scipy.sparse import random as sparse_random

    from cytearc.datastore.datastore import DataStore
    from cytearc.writers import SparseToZarr
    from tests.fixtures_datastore import build_neighborhood_graph

    # All 2000 features form one 32 MB read group, so a 128 MiB budget holds
    # the reads but not every normalized value together with its scratch,
    # about 256 MB.
    n_cells, n_features = 4_000, 2_000
    budget = 128 * 1024**2
    rng = np.random.default_rng(7)
    counts = sparse_random(
        n_cells,
        n_features,
        density=0.05,
        format="lil",
        random_state=rng,
        data_rvs=lambda size: rng.integers(1, 20, size=size),
    ).astype(np.uint32)
    ordering = np.linspace(0.0, 1.0, n_cells)
    counts[:, :20] = rng.poisson(5 * ordering[:, None], size=(n_cells, 20))
    path = str(tmp_path / "budget.zarr")
    SparseToZarr(
        counts.tocsr(),
        path,
        cell_ids=[f"c{i}" for i in range(n_cells)],
        feature_ids=[f"g{i}" for i in range(n_features)],
        nthreads=2,
    ).dump()
    del counts
    datastore = DataStore(
        path,
        default_assay="RNA",
        min_features_per_cell=0,
        nthreads=2,
        mem_budget=budget,
    )
    cells = datastore.snapshot_cell_selection("I")
    features = datastore.features.universe(from_assay="RNA")
    graph = build_neighborhood_graph(
        datastore,
        cell_selection=cells,
        features=datastore.features.hvgs(
            cells,
            top_n=100,
            show_plot=False,
            min_cells=5,
            max_cells=np.inf,
        ),
        dims=5,
        k=10,
        n_centroids=10,
        local_cache=False,
    )
    source_sink = np.zeros(n_cells)
    source_sink[[0, -1]] = [-1.0, 1.0]
    pseudotime = datastore.trajectory.pseudotime(
        graph, ss_vec=by_cell_id(datastore.cells, source_sink)
    )
    # Every cell is scored, so both analyses read the counts of all 4000 cells.
    assert datastore.trajectory.load_pseudotime(pseudotime).valid.all()

    for run in (
        lambda: datastore.trajectory.aggregation(
            pseudotime,
            features=features,
            n_clusters=5,
        ),
        lambda: datastore.trajectory.markers(
            pseudotime,
            features=features,
        ),
    ):
        ref = run()
        assert datastore.artifacts.inspect(ref).complete


# Solver bounds, progress, and graph components of pseudotime scoring


def _clusters_on_a_tree(n_cells: int, n_clusters: int, seed: int = 0) -> csr_matrix:
    """Return a neighbor graph of Gaussian clusters, each one step from another.

    Neighboring clusters share few edges, so the smallest singular values of
    the graph's Laplacian lie close together, as on a large atlas.
    """
    from scipy.spatial import cKDTree

    rng = np.random.default_rng(seed)
    centers = np.zeros((n_clusters, 10))
    for index in range(1, n_clusters):
        step = rng.normal(size=10)
        centers[index] = centers[rng.integers(0, index)] + 5.0 * step / np.linalg.norm(
            step
        )
    points = centers[rng.integers(0, n_clusters, n_cells)] + rng.normal(
        size=(n_cells, 10)
    )
    distances, indices = cKDTree(points).query(points, k=11)
    weights = np.exp(-((distances[:, 1:] / np.median(distances[:, -1])) ** 2))
    rows = np.repeat(np.arange(n_cells), 10)
    graph = csr_matrix(
        (weights.ravel(), (rows, indices[:, 1:].ravel())), shape=(n_cells, n_cells)
    )
    return graph.maximum(graph.T).tocsr()


def _first_to_last_source_sink(n_cells: int) -> np.ndarray:
    source_sink = np.zeros(n_cells)
    source_sink[[0, -1]] = [-1.0, 1.0]
    return source_sink


def _count_svds_products(monkeypatch) -> list[int]:
    """Count the Laplacian products that svds takes, apart from the solve's count.

    Each call appends one count to the returned list.
    """
    from scipy.sparse.linalg import LinearOperator, aslinearoperator

    import cytearc.trajectory.pseudotime as pseudotime_module

    original = pseudotime_module.svds
    counts: list[int] = []

    def counting_svds(operator, **arguments):
        inner = aslinearoperator(operator)
        counts.append(0)

        def matvec(values):
            counts[-1] += 1
            return inner.matvec(values)

        def rmatvec(values):
            counts[-1] += 1
            return inner.rmatvec(values)

        counted = LinearOperator(
            shape=inner.shape,
            matvec=matvec,
            rmatvec=rmatvec,
            matmat=inner.matmat,
            dtype=inner.dtype,
        )
        return original(counted, **arguments)

    monkeypatch.setattr(pseudotime_module, "svds", counting_svds)
    return counts


def test_a_bounded_solve_stops_with_the_counts_of_the_solve(monkeypatch):
    import re

    from scipy.sparse.linalg import ArpackNoConvergence

    from cytearc.trajectory import PseudotimeConvergenceError

    laplacian_transpose = _random_walk_laplacian_transpose(_clusters_on_a_tree(600, 60))
    counts = _count_svds_products(monkeypatch)

    with pytest.raises(PseudotimeConvergenceError) as raised:
        _truncated_pba_potential(
            laplacian_transpose,
            30,
            4444,
            _first_to_last_source_sink(600),
            max_iterations=1,
        )

    error = raised.value
    cause = error.__cause__
    assert isinstance(error, RuntimeError)
    assert isinstance(cause, ArpackNoConvergence)
    # ARPACK counts its first basis as an iteration, so it reports one more
    # iteration than the restarts it ran, and the modes that converged.
    iterations, converged = map(
        int, re.search(r"\((\d+) iterations, (\d+)/30 ", str(cause)).groups()
    )
    assert (error.n_cells, error.n_modes, error.max_iterations) == (600, 30, 1)
    assert error.solver_tol is None
    assert error.restarts == iterations - 1 == 1
    assert error.converged_modes == converged == len(cause.eigenvalues)
    assert error.operator_products == counts[0]
    # A first basis of 2 * 30 + 1 vectors takes 62 products of L Lᵀ and the
    # restart at most 31 more, each two products of the Laplacian.
    assert 0 < error.operator_products <= 2 * (62 + 31)
    assert "max_iterations=1" in str(error)
    assert "fewer modes do not help" in str(error)


def test_counting_the_products_leaves_the_potential_unchanged(monkeypatch):
    import cytearc.trajectory.pseudotime as pseudotime_module

    laplacian_transpose = _random_walk_laplacian_transpose(
        _clusters_on_a_tree(300, 10, seed=1)
    )
    source_sink = _first_to_last_source_sink(300)
    counted = _truncated_pba_potential(laplacian_transpose, 10, 7, source_sink)
    # A bound that the solve meets changes nothing it computes.
    bounded = _truncated_pba_potential(
        laplacian_transpose, 10, 7, source_sink, max_iterations=10_000
    )

    # Without the counting operator, svds reads the matrix as it did before.
    monkeypatch.setattr(
        pseudotime_module, "_counted_operator", lambda matrix, _progress: matrix
    )
    plain = _truncated_pba_potential(laplacian_transpose, 10, 7, source_sink)

    np.testing.assert_array_equal(counted, plain)
    np.testing.assert_array_equal(bounded, plain)


def test_the_solver_bounds_reach_svds(monkeypatch):
    import cytearc.trajectory.pseudotime as pseudotime_module

    received: list[dict] = []
    original = pseudotime_module.svds

    def recording_svds(operator, **arguments):
        received.append({name: arguments[name] for name in ("tol", "maxiter")})
        return original(operator, **arguments)

    monkeypatch.setattr(pseudotime_module, "svds", recording_svds)
    laplacian_transpose = _random_walk_laplacian_transpose(
        _clusters_on_a_tree(300, 10, seed=1)
    )
    source_sink = _first_to_last_source_sink(300)
    default = _truncated_pba_potential(laplacian_transpose, 10, 7, source_sink)
    bounded = _truncated_pba_potential(
        laplacian_transpose, 10, 7, source_sink, solver_tol=1e-8, max_iterations=500
    )

    # SciPy's own defaults: machine precision and ten restarts per cell.
    assert received == [
        {"tol": 0.0, "maxiter": None},
        {"tol": 1e-8, "maxiter": 500},
    ]
    np.testing.assert_allclose(bounded, default, rtol=0.0, atol=1e-9)


def test_a_result_without_the_null_mode_names_a_set_solver_tolerance(monkeypatch):
    import cytearc.trajectory.pseudotime as pseudotime_module

    laplacian_transpose = _random_walk_laplacian_transpose(_clusters_on_a_tree(40, 4))
    original = pseudotime_module.svds

    def search_that_missed_the_null_mode(operator, **arguments):
        # Drop the smallest singular value, as a loose search can.
        left, values, right = original(operator, **arguments)
        order = np.argsort(values)[1:]
        return left[:, order], values[order], right[order]

    monkeypatch.setattr(pseudotime_module, "svds", search_that_missed_the_null_mode)
    source_sink = _first_to_last_source_sink(40)

    with pytest.raises(ValueError, match="did not find the null mode .* random_seed$"):
        _truncated_pba_potential(laplacian_transpose, 5, 7, source_sink)
    with pytest.raises(
        ValueError, match="random_seed, or lower solver_tol=0.01 or leave it unset$"
    ):
        _truncated_pba_potential(
            laplacian_transpose, 5, 7, source_sink, solver_tol=0.01
        )


@pytest.mark.parametrize(
    ("bounds", "error", "message"),
    [
        ({"solver_tol": 0.0}, ValueError, "greater than 0 and less than 1"),
        ({"solver_tol": 1.0}, ValueError, "greater than 0 and less than 1"),
        ({"solver_tol": float("nan")}, ValueError, "solver_tol must be finite"),
        ({"solver_tol": "1e-4"}, TypeError, "solver_tol must be a real number"),
        ({"solver_tol": True}, TypeError, "solver_tol must be a real number"),
        ({"max_iterations": 0}, ValueError, "max_iterations must be at least 1"),
        ({"max_iterations": 2.0}, TypeError, "max_iterations must be an integer"),
        ({"max_iterations": True}, TypeError, "max_iterations must be an integer"),
    ],
)
def test_solver_bounds_are_checked_before_the_solve(
    bounds, error, message, monkeypatch
):
    import cytearc.trajectory.pseudotime as pseudotime_module

    def unreachable(*_args, **_kwargs):
        raise AssertionError("the bounds were not checked before the solve")

    monkeypatch.setattr(pseudotime_module, "svds", unreachable)
    laplacian_transpose = _random_walk_laplacian_transpose(_clusters_on_a_tree(40, 4))

    with pytest.raises(error, match=message):
        _truncated_pba_potential(
            laplacian_transpose, 3, 7, _first_to_last_source_sink(40), **bounds
        )


@pytest.mark.parametrize("max_iterations", [200, None], ids=["bounded", "unbounded"])
def test_the_solve_reports_progress_to_observers_and_the_log(
    max_iterations, monkeypatch
):
    from loguru import logger

    import cytearc.trajectory.pseudotime as pseudotime_module
    from cytearc.utils.logging import configure_output, progress_enabled
    from cytearc.utils.progress import observe_progress

    # Report every product, so a quick solve reports as a long one does.
    monkeypatch.setattr(pseudotime_module, "_PROGRESS_INTERVAL_SECONDS", 0.0)
    monkeypatch.setattr(pseudotime_module, "_BAR_INTERVAL_SECONDS", 0.0)
    counts = _count_svds_products(monkeypatch)
    laplacian_transpose = _random_walk_laplacian_transpose(_clusters_on_a_tree(40, 4))
    observed: list[tuple[str | None, int, int | None]] = []
    messages: list[str] = []
    sink = logger.add(
        lambda message: messages.append(message.record["message"]),
        level="INFO",
        filter=lambda record: record["message"].startswith("Pseudotime scoring: "),
    )
    displayed = progress_enabled()
    # Observers receive the bar whether or not it is displayed.
    configure_output(progress=False)
    try:
        with observe_progress(
            lambda _bar, description, completed, total: observed.append(
                (description, completed, total)
            )
        ):
            _truncated_pba_potential(
                laplacian_transpose,
                5,
                7,
                _first_to_last_source_sink(40),
                max_iterations=max_iterations,
            )
    finally:
        configure_output(progress=displayed)
        logger.remove(sink)

    products = counts[0]
    assert products > 0
    assert {description for description, _, _ in observed} == {"Pseudotime solve"}
    completed = [done for _, done, _ in observed]
    assert completed == sorted(completed)
    record_counts = [int(message.split()[2]) for message in messages]
    assert record_counts == list(range(1, products + 1))
    if max_iterations is None:
        assert {total for _, _, total in observed} == {None}
        assert completed[-1] == products
        assert messages[-1].endswith("; set max_iterations to bound the solve")
    else:
        # A basis of 20 vectors takes 21 products of L Lᵀ and each of 200
        # restarts at most 15 more, each two products of the Laplacian.
        bound = 2 * (21 + 200 * 15)
        assert {total for _, _, total in observed} == {bound}
        # The solve converged, so its bar completes.
        assert completed[-2:] == [products, bound]
        assert f"{products} of at most {bound} operator products" in messages[-1]
        assert messages[-1].endswith("cells (max_iterations=200)")


def test_graph_components_are_numbered_by_decreasing_size():
    from cytearc.trajectory.pseudotime import pseudotime_components

    # Paths of 3, 5, and 4 cells, laid out in a shuffled cell order.
    order = np.random.default_rng(3).permutation(12)
    paths = [order[:3], order[3:8], order[8:]]
    adjacency = np.zeros((12, 12))
    for members in paths:
        for first, second in zip(members[:-1], members[1:], strict=True):
            adjacency[first, second] = adjacency[second, first] = 1.0
    graph = csr_matrix(adjacency)
    expected = np.empty(12, dtype=np.int64)
    for number, members in enumerate((paths[1], paths[2], paths[0])):
        expected[members] = number

    component, sizes, scored = pseudotime_components(graph, np.arange(12), "largest")

    assert sizes == (5, 4, 3)
    np.testing.assert_array_equal(component, expected)
    assert scored == 0

    # "sources" scores the component that holds the most source cells.
    source_cells = np.isin(np.arange(12), paths[0][:2])
    _, _, scored = pseudotime_components(
        graph, np.arange(12), "sources", source_cells=source_cells
    )
    assert scored == 2
    retained, listed = _select_pseudotime_component(
        graph, np.arange(12), "sources", source_cells=source_cells
    )
    np.testing.assert_array_equal(retained, np.isin(np.arange(12), paths[0]))
    assert listed == [5, 4, 3]
    # A tie goes to the lower number, the larger component.
    source_cells[paths[2][:2]] = True
    _, _, scored = pseudotime_components(
        graph, np.arange(12), "sources", source_cells=source_cells
    )
    assert scored == 1


@pytest.mark.parametrize(
    ("policy", "source_cells", "message"),
    [
        ("sources", None, "needs the source cells"),
        ("sources", np.zeros(4, dtype=bool), "needs at least one source cell"),
        ("sources", np.ones(3, dtype=bool), "one entry per graph row"),
        ("sources", np.ones(4), "one entry per graph row"),
        ("largest", np.ones(4, dtype=bool), "applies only to component_policy"),
        ("smallest", None, "'largest', 'sources' or 'error'"),
    ],
)
def test_component_selection_refuses_unusable_source_cells(
    policy, source_cells, message
):
    from cytearc.trajectory.pseudotime import pseudotime_components

    with pytest.raises(ValueError, match=message):
        pseudotime_components(
            csr_matrix(np.ones((4, 4))),
            np.arange(4),
            policy,
            source_cells=source_cells,
        )


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("subgraph", [False, True], ids=["graph", "subgraph"])
def test_component_numbering_bytes_cover_what_numbering_holds(dtype, subgraph):
    import tracemalloc

    from scipy.sparse import random as sparse_random

    from cytearc.trajectory.pseudotime import (
        component_numbering_bytes,
        pseudotime_components,
    )

    # The fuzzy union of a random graph of 20,000 cells with about ten entries
    # a cell, and the subgraph of every cell but the first, which copies the
    # most that a subgraph can.
    n_cells = 20_000
    directed = sparse_random(
        n_cells,
        n_cells,
        density=5 / n_cells,
        format="csr",
        random_state=np.random.default_rng(0),
        dtype=dtype,
    )
    graph = ((directed + directed.T) - directed.multiply(directed.T)).tocsr()
    kept = np.arange(1, n_cells)
    # A loader holds the union and its cells' positions while it takes the
    # subgraph, and then numbers the subgraph in the union's place.
    if subgraph:
        taken = graph[kept][:, kept].tocsr()
        steps = [
            lambda: graph[kept][:, kept].tocsr(),
            lambda: pseudotime_components(taken, kept, "largest"),
        ]
    else:
        positions = np.arange(n_cells)
        steps = [lambda: pseudotime_components(graph, positions, "largest")]

    def held(step) -> int:
        # A first call imports what the step imports lazily, which would count.
        step()
        tracemalloc.start()
        try:
            before, _ = tracemalloc.get_traced_memory()
            step()
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        return peak - before

    most = max(held(step) for step in steps)
    graph_bytes = graph.data.nbytes + graph.indices.nbytes + graph.indptr.nbytes
    estimate = component_numbering_bytes(
        n_cells, graph_bytes, graph.nnz, subgraph=subgraph
    )
    # The estimate covers what numbering holds beside the graph on every
    # supported SciPy. SciPy 1.16, the oldest, holds what the estimate counts
    # for float32 weights; later releases hold less.
    assert held_within_charge(most, estimate)


def test_component_numbering_bytes_pin_the_copies_that_numbering_holds():
    from cytearc.trajectory.pseudotime import component_numbering_bytes

    # A graph of 10 cells and 30 entries, of int32 indices and float32
    # weights, takes 30 * 8 + 11 * 4 = 284 bytes. SciPy 1.16 casts it to
    # float64, 30 * 12 + 44 = 404 bytes, copies the cast's transpose, 404, and
    # its index arrays, 30 * 4 + 44 = 164, and the labels and numbers take
    # 10 * (4 + 8) = 120.
    assert component_numbering_bytes(10, 284, 30) == 404 + 404 + 164 + 120
    # Taking a subgraph first holds up to 24 bytes a cell beside two copies,
    # less than numbering, and the estimate adds 12 a cell to cover both.
    assert component_numbering_bytes(10, 284, 30, subgraph=True) == 972 + 240
    # A graph of no entries keeps its row pointers and the cells' labels.
    assert component_numbering_bytes(3, 16, 0) == 3 * 16 + 36
    assert component_numbering_bytes(0, 4, 0) == 12


def test_missing_source_and_sink_labels_raise_a_typed_error():
    from cytearc.trajectory import SourceSinkLabelsError

    labels = pd.Series(["a", "b", "c"])

    with pytest.raises(SourceSinkLabelsError) as raised:
        _validate_source_sink_labels(labels, ["a", "x"], ["y", "c"], "test cells")
    error = raised.value
    assert (error.missing_sources, error.missing_sinks) == (("x",), ("y",))
    assert (error.missing_from, error.component_sizes) == ("labels", None)
    assert str(error) == (
        "Source/sink labels were not found in test cells. "
        "Missing sources: ['x']; missing sinks: ['y']; name only labels that these "
        "cells hold"
    )

    # The error is a ValueError, so earlier handlers still catch it.
    with pytest.raises(ValueError, match="missing sinks: \\['z'\\]") as raised:
        _validate_source_sink_labels(
            labels,
            [],
            ["z"],
            "the scored component",
            missing_from="scored component",
            component_sizes=[3, 2],
        )
    assert isinstance(raised.value, SourceSinkLabelsError)
    assert raised.value.missing_from == "scored component"
    assert raised.value.component_sizes == (3, 2)
    assert str(raised.value).endswith(
        "The graph's connected components have sizes 3, 2"
    )

    # The sizes go with the scored component and only with it.
    for arguments in (
        {"missing_from": "scored component"},
        {"component_sizes": [3]},
        {"missing_from": "graph", "component_sizes": [3]},
    ):
        with pytest.raises(ValueError, match="component_sizes|missing_from"):
            _validate_source_sink_labels(labels, ["a"], [], "cells", **arguments)


# Pseudotime scoring on stored graphs


def _pseudotime_parameters(method: str = "untruncated", **changes):
    """Return the parameters that a pseudotime of the Y graph records."""
    parameters = {
        "method": method,
        "sources": ["root"],
        "sinks": ["A", "B"],
        "min_max_norm_ptime": True,
        "component_policy": "largest",
    }
    if method == "truncated":
        parameters |= {"n_singular_vals": 3, "random_seed": 4444}
    return parameters | changes


def _method_arguments(method: str) -> dict:
    """Return the arguments that ask a pseudotime of the Y graph for ``method``."""
    if method == "truncated":
        return {"method": "truncated", "n_singular_vals": 3}
    return {"method": method}


@pytest.mark.parametrize("method", ["untruncated", "truncated"])
def test_a_pseudotime_records_its_method_and_the_parameters_of_its_method(method):
    from .test_trajectory_record_paths import _Y_LABELS, _trajectory_store, _y_graph

    trajectory = _trajectory_store(_y_graph())
    labels = trajectory.labels(_Y_LABELS)
    arguments = {"source_sink": labels, "sources": ["root"], "sinks": ["A", "B"]}
    ref = trajectory.store.trajectory.pseudotime(
        trajectory.graph, **arguments, **_method_arguments(method)
    )

    status = trajectory.store.artifacts.inspect(ref)
    assert status.parameters == _pseudotime_parameters(method)
    assert set(status.inputs or {}) == {
        "connectivity_map",
        "source_sink",
        "cell_selection",
    }
    # The untruncated potential is revision 2 of pseudotime scoring, and the
    # truncated potential revision 3.
    assert (status.revision, status.is_current) == (
        (2, True) if method == "untruncated" else (3, True)
    )
    if method == "untruncated":
        # A call that leaves the method unset asks for the same artifact.
        assert trajectory.store.trajectory.pseudotime(
            trajectory.graph, **arguments
        ) == (ref)


@pytest.mark.parametrize("method", ["untruncated", "truncated"])
def test_a_set_solver_bound_enters_the_record_and_makes_another_artifact(method):
    from .test_trajectory_record_paths import _Y_LABELS, _trajectory_store, _y_graph

    trajectory = _trajectory_store(_y_graph())
    store = trajectory.store
    arguments = {
        "source_sink": trajectory.labels(_Y_LABELS),
        "sources": ["root"],
        "sinks": ["A", "B"],
        **_method_arguments(method),
    }
    default = store.trajectory.pseudotime(trajectory.graph, **arguments)
    unset = store.trajectory.pseudotime(
        trajectory.graph, solver_tol=None, max_iterations=None, **arguments
    )
    bounded = store.trajectory.pseudotime(
        trajectory.graph, max_iterations=500, **arguments
    )
    tolerant = store.trajectory.pseudotime(
        trajectory.graph, solver_tol=1e-6, **arguments
    )

    assert unset == default
    assert len({default, bounded, tolerant}) == 3
    assert store.artifacts.inspect(bounded).parameters == _pseudotime_parameters(
        method, max_iterations=500
    )
    assert store.artifacts.inspect(tolerant).parameters == _pseudotime_parameters(
        method, solver_tol=1e-6
    )
    # Each is reused by a call that sets its bound again.
    assert (
        store.trajectory.pseudotime(trajectory.graph, max_iterations=500, **arguments)
        == bounded
    )
    expected = store.trajectory.load_pseudotime(default).values
    np.testing.assert_array_equal(
        store.trajectory.load_pseudotime(bounded).values, expected
    )
    np.testing.assert_allclose(
        store.trajectory.load_pseudotime(tolerant).values,
        expected,
        rtol=0.0,
        atol=1e-6,
    )


@pytest.mark.parametrize("method", ["untruncated", "truncated"])
def test_a_solve_stopped_at_its_bound_saves_no_pseudotime(method):
    from cytearc.trajectory import PseudotimeConvergenceError

    from .test_trajectory_record_paths import _trajectory_store

    trajectory = _trajectory_store(_clusters_on_a_tree(300, 30).toarray())
    values = np.full(300, "middle", dtype=object)
    values[:5] = "start"
    values[-5:] = "end"

    with pytest.raises(PseudotimeConvergenceError) as raised:
        trajectory.store.trajectory.pseudotime(
            trajectory.graph,
            source_sink=trajectory.labels(values.astype(str)),
            sources=["start"],
            sinks=["end"],
            method=method,
            max_iterations=1,
        )

    error = raised.value
    assert (error.method, error.n_cells, error.max_iterations) == (method, 300, 1)
    if method == "truncated":
        assert (error.n_modes, error.restarts) == (30, 1)
    else:
        # SciPy's symmetry check takes two products and the one iteration one.
        assert (error.operator_products, error.n_modes, error.restarts) == (
            3,
            None,
            None,
        )
    assert trajectory.artifacts("pseudotime") == []


def test_loaded_pseudotime_numbers_the_graph_components_by_size():
    from scipy.sparse import block_diag
    from scipy.sparse.csgraph import connected_components

    from .test_trajectory_record_paths import (
        _Y_LABELS,
        _adjacency,
        _path,
        _trajectory_store,
        _y_graph,
    )

    # A path of 4 cells, a pair, and a Y of 5 cells, in a shuffled cell order.
    blocks = block_diag(
        (
            csr_matrix(_path(4)),
            csr_matrix(_adjacency(2, [(0, 1)])),
            csr_matrix(_y_graph()),
        )
    ).toarray()
    order = np.random.default_rng(5).permutation(11)
    trajectory = _trajectory_store(blocks[np.ix_(order, order)])
    block_labels = np.array(["other"] * 6 + list(_Y_LABELS))
    ref = trajectory.store.trajectory.pseudotime(
        trajectory.graph,
        source_sink=trajectory.labels(block_labels[order]),
        sources=["root"],
        sinks=["A", "B"],
    )

    result = trajectory.store.trajectory.load_pseudotime(ref)

    # Cells 0 to 3 of the blocks form the path, 4 and 5 the pair, the rest the Y.
    block_component = np.array([1] * 4 + [2] * 2 + [0] * 5)
    assert result.component_sizes == (5, 4, 2)
    np.testing.assert_array_equal(result.component, block_component[order])
    np.testing.assert_array_equal(result.valid, result.component == 0)
    graph = trajectory.store.graph.load(trajectory.graph, symmetric=True)
    _, scipy_labels = connected_components(graph, directed=False)
    assert sorted(np.bincount(scipy_labels).tolist(), reverse=True) == [5, 4, 2]

    connected = _trajectory_store(_y_graph())
    whole = connected.store.trajectory.load_pseudotime(
        connected.store.trajectory.pseudotime(
            connected.graph,
            source_sink=connected.labels(_Y_LABELS),
            sources=["root"],
            sinks=["A", "B"],
        )
    )
    assert whole.component_sizes == (5,)
    np.testing.assert_array_equal(whole.component, np.zeros(5))


def _path_and_y() -> tuple[np.ndarray, np.ndarray]:
    """Return a path of 8 cells beside a Y of 5, and labels for the Y."""
    from scipy.sparse import block_diag

    from .test_trajectory_record_paths import _Y_LABELS, _path, _y_graph

    adjacency = block_diag((csr_matrix(_path(8)), csr_matrix(_y_graph()))).toarray()
    return adjacency, np.concatenate((np.full(8, "other"), _Y_LABELS))


def test_the_sources_policy_scores_the_component_that_holds_the_sources():
    from cytearc.trajectory import SourceSinkLabelsError

    from .test_trajectory_record_paths import (
        _Y_LABELS,
        _Y_SOURCE_SINK,
        _trajectory_store,
        _y_graph,
    )

    adjacency, labels = _path_and_y()
    trajectory = _trajectory_store(adjacency)
    store = trajectory.store
    arguments = {
        "source_sink": trajectory.labels(labels),
        "sources": ["root"],
        "sinks": ["A", "B"],
    }

    # The largest component, the path, holds none of the labels.
    with pytest.raises(SourceSinkLabelsError) as raised:
        store.trajectory.pseudotime(trajectory.graph, **arguments)
    assert (raised.value.missing_sources, raised.value.missing_sinks) == (
        ("root",),
        ("A", "B"),
    )
    assert raised.value.missing_from == "scored component"
    assert raised.value.component_sizes == (8, 5)

    ref = store.trajectory.pseudotime(
        trajectory.graph, component_policy="sources", **arguments
    )
    result = store.trajectory.load_pseudotime(ref)
    np.testing.assert_array_equal(result.valid, np.arange(13) >= 8)
    np.testing.assert_array_equal(result.component, np.repeat([0, 1], [8, 5]))
    assert result.component_sizes == (8, 5)
    assert np.isnan(result.values[:8]).all()
    # The Y is scored as it is on a graph of the Y alone.
    alone = _trajectory_store(_y_graph())
    alone_ref = alone.store.trajectory.pseudotime(
        alone.graph,
        source_sink=alone.labels(_Y_LABELS),
        sources=["root"],
        sinks=["A", "B"],
    )
    np.testing.assert_allclose(
        result.values[8:],
        alone.store.trajectory.load_pseudotime(alone_ref).values,
        rtol=0.0,
        atol=1e-12,
    )

    # A custom vector's sources are its negative values.
    from_vector = store.trajectory.pseudotime(
        trajectory.graph,
        ss_vec=by_cell_id(store.cells, np.concatenate((np.zeros(8), _Y_SOURCE_SINK))),
        component_policy="sources",
    )
    np.testing.assert_array_equal(
        store.trajectory.load_pseudotime(from_vector).valid, np.arange(13) >= 8
    )


@pytest.mark.parametrize(
    ("sources", "sinks", "expected"),
    [
        # The path holds two source cells and the Y one, so the path is scored.
        (["early", "root"], ["late"], (("root",), (), "scored component", (8, 5))),
        (["root"], ["late", "A"], ((), ("late",), "scored component", (8, 5))),
        (["absent"], ["A"], (("absent",), (), "labels", None)),
    ],
    ids=["sources-in-two-components", "sink-outside", "label-absent"],
)
def test_the_sources_policy_names_labels_outside_the_scored_component(
    sources, sinks, expected
):
    from cytearc.trajectory import SourceSinkLabelsError

    from .test_trajectory_record_paths import _trajectory_store

    adjacency, labels = _path_and_y()
    labels[[0, 1]] = "early"
    labels[7] = "late"
    trajectory = _trajectory_store(adjacency)

    with pytest.raises(SourceSinkLabelsError) as raised:
        trajectory.store.trajectory.pseudotime(
            trajectory.graph,
            source_sink=trajectory.labels(labels),
            sources=sources,
            sinks=sinks,
            component_policy="sources",
        )

    error = raised.value
    assert (
        error.missing_sources,
        error.missing_sinks,
        error.missing_from,
        error.component_sizes,
    ) == expected
    assert trajectory.artifacts("pseudotime") == []


# The untruncated potential


def _random_walk_laplacian(adjacency: np.ndarray) -> np.ndarray:
    """Return the dense random-walk Laplacian ``I - D^-1 W`` of a graph."""
    degree = adjacency.sum(axis=1)
    return np.eye(len(degree)) - adjacency / degree[:, np.newaxis]


def _pseudoinverse_potential(adjacency: np.ndarray, source_sink: np.ndarray):
    """Return NumPy's dense ``pinv(L) R'`` and ``R'``, the treated source-sink vector.

    ``R'`` is ``R`` without its component along the degree vector, which
    spans the left null space of the random-walk Laplacian ``L``.
    """
    degree = adjacency.sum(axis=1)
    laplacian = _random_walk_laplacian(adjacency)
    # A connected graph's Laplacian has one null mode, which a cutoff far
    # above rounding and far below the other singular values drops.
    assert np.linalg.matrix_rank(laplacian, rtol=1e-10) == len(degree) - 1
    projected = source_sink - degree * (degree @ source_sink) / (degree @ degree)
    return np.linalg.pinv(laplacian, rtol=1e-10) @ projected, projected


def _weighted_path(weights: list[float]) -> np.ndarray:
    adjacency = np.zeros((len(weights) + 1,) * 2)
    for index, weight in enumerate(weights):
        adjacency[index, index + 1] = adjacency[index + 1, index] = weight
    return adjacency


def _random_connected_graph(n_cells: int, seed: int) -> np.ndarray:
    """Return a weighted graph of a random spanning tree and random extra edges."""
    rng = np.random.default_rng(seed)
    adjacency = np.zeros((n_cells, n_cells))
    for cell in range(1, n_cells):
        other = int(rng.integers(0, cell))
        adjacency[cell, other] = adjacency[other, cell] = rng.uniform(0.1, 1.0)
    for _ in range(2 * n_cells):
        first, second = rng.integers(0, n_cells, size=2)
        if first != second:
            adjacency[first, second] = adjacency[second, first] = rng.uniform(0.1, 1.0)
    return adjacency


def _small_graphs() -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Graphs whose degrees differ, each with a source-sink vector that sums to zero."""
    from .test_trajectory_record_paths import _Y_SOURCE_SINK, _y_graph

    path = _weighted_path([1.0, 2.0, 1.5, 3.0, 0.75, 2.5, 1.25])
    trees = _clusters_on_a_tree(300, 10, seed=1).toarray()
    groups = pd.Series(np.arange(300) // 30)
    random_graph = _random_connected_graph(60, seed=4)
    return {
        "weighted-path": (path, _first_to_last_source_sink(8)),
        "y": (_y_graph(), _Y_SOURCE_SINK),
        "clusters-on-a-tree": (trees, _make_source_sink_vector(groups, [0], [9])),
        "random": (random_graph, np.random.default_rng(5).normal(size=60)),
    }


@pytest.mark.parametrize("name", ["weighted-path", "y", "clusters-on-a-tree", "random"])
def test_the_untruncated_potential_equals_the_dense_pseudoinverse(name):
    from cytearc.trajectory import pba_potential

    adjacency, source_sink = _small_graphs()[name]
    if name == "random":
        source_sink = source_sink - source_sink.mean()
    degree = adjacency.sum(axis=1)
    # The degrees differ and R has a component along them, so the treatment
    # of that component decides the potential.
    assert np.ptp(degree) > 0.1
    assert abs(degree @ source_sink) > 1e-3 * np.linalg.norm(degree)
    expected, projected = _pseudoinverse_potential(adjacency, source_sink)

    potential = pba_potential(csr_matrix(adjacency), source_sink)

    np.testing.assert_allclose(
        potential, expected, rtol=0.0, atol=1e-8 * np.abs(expected).max()
    )
    # Removing a constant instead, which also balances the degree-weighted
    # sum, would give another potential.
    balanced = source_sink - (degree @ source_sink) / degree.sum()
    other = np.linalg.pinv(_random_walk_laplacian(adjacency), rtol=1e-10) @ balanced
    assert np.abs(other - expected).max() > 1e-3 * np.abs(expected).max()
    # The pseudoinverse drops the component itself.
    np.testing.assert_allclose(
        np.linalg.pinv(_random_walk_laplacian(adjacency), rtol=1e-10) @ source_sink,
        expected,
        rtol=0.0,
        atol=1e-10 * np.abs(expected).max(),
    )
    assert abs(projected @ degree) < 1e-12 * np.linalg.norm(degree)


def test_the_untruncated_potential_orders_a_path_from_source_to_sink():
    from cytearc.trajectory import pba_potential

    from .test_trajectory_record_paths import _trajectory_store

    # Stored edge weights are united with the fuzzy union, so they stay in (0, 1].
    adjacency = _weighted_path([0.9, 0.3, 0.6, 1.0, 0.45, 0.8, 0.2, 0.7])
    source_sink = _first_to_last_source_sink(9)

    potential = pba_potential(csr_matrix(adjacency), source_sink)

    assert np.all(np.diff(potential) > 0)
    trajectory = _trajectory_store(adjacency)
    store = trajectory.store
    values = store.trajectory.load_pseudotime(
        store.trajectory.pseudotime(
            trajectory.graph, ss_vec=by_cell_id(store.cells, source_sink)
        )
    ).values
    assert (values[0], values[-1]) == (0.0, 1.0)
    assert np.all(np.diff(values) > 0)
    scored = pba_potential(
        store.graph.load(trajectory.graph, symmetric=True, upper_only=False),
        source_sink,
    )
    np.testing.assert_allclose(
        values, (scored - scored.min()) / np.ptp(scored), rtol=0.0, atol=1e-12
    )


def test_the_untruncated_potential_finishes_where_the_truncated_solve_cannot():
    from scipy.sparse import diags, identity

    from cytearc.trajectory import PseudotimeConvergenceError, pba_potential

    # 400 clusters of about ten cells, each joined to another by few edges,
    # pack the smallest singular values of the Laplacian closely.
    graph = _clusters_on_a_tree(4000, 400)
    source_sink = _first_to_last_source_sink(4000)

    with pytest.raises(PseudotimeConvergenceError) as raised:
        _truncated_pba_potential(
            _random_walk_laplacian_transpose(graph),
            30,
            4444,
            source_sink,
            max_iterations=250,
        )
    # A restart takes up to 62 products, so the singular value solve stopped
    # after more than 10,000.
    assert raised.value.converged_modes < 30
    assert raised.value.operator_products > 10_000

    bounded = pba_potential(graph, source_sink, max_iterations=300)

    # The bound changes nothing that the solve computes.
    np.testing.assert_array_equal(bounded, pba_potential(graph, source_sink))
    degree = np.asarray(graph.sum(axis=1)).ravel()
    laplacian = identity(4000) - diags(1.0 / degree) @ graph
    projected = source_sink - degree * (degree @ source_sink) / (degree @ degree)
    residual = np.linalg.norm(laplacian @ bounded - projected)
    assert residual < 1e-9 * np.linalg.norm(projected)
    assert abs(bounded.mean()) < 1e-12 * np.abs(bounded).max()


def _count_graph_products(monkeypatch) -> list[int]:
    """Count the products of a graph with a vector, apart from the solve's count.

    The returned list holds one number, the count so far.
    """
    counts = [0]
    original = csr_matrix.dot

    def counting_dot(matrix, other):
        counts[0] += np.ndim(other) == 1
        return original(matrix, other)

    monkeypatch.setattr(csr_matrix, "dot", counting_dot)
    return counts


def test_a_bounded_untruncated_solve_stops_with_the_counts_of_the_solve(monkeypatch):
    from scipy.sparse.linalg import LinearOperator, cg

    from cytearc.trajectory import PseudotimeConvergenceError, pba_potential

    graph = _clusters_on_a_tree(600, 60)
    source_sink = _first_to_last_source_sink(600)
    counts = _count_graph_products(monkeypatch)

    with pytest.raises(PseudotimeConvergenceError) as raised:
        pba_potential(graph, source_sink, max_iterations=5)

    error = raised.value
    assert isinstance(error, RuntimeError)
    assert (error.method, error.n_cells, error.max_iterations) == (
        "untruncated",
        600,
        5,
    )
    assert (error.solver_tol, error.n_modes, error.converged_modes) == (
        None,
        None,
        None,
    )
    assert error.restarts is None
    # The symmetry check takes two products and each iteration one. One more, for the
    # residual of the error, is not part of the solve.
    assert error.operator_products == counts[0] - 1 == 5 + 2
    # The residual is that of SciPy's solve of the symmetric system after
    # five iterations.
    degree = np.asarray(graph.sum(axis=1)).ravel()
    scale = 1.0 / np.sqrt(degree)
    symmetric = LinearOperator(
        shape=graph.shape,
        matvec=lambda values: values - scale * (graph @ (scale * values)),
        dtype=np.float64,
    )
    projected = source_sink - degree * (degree @ source_sink) / (degree @ degree)
    right_hand_side = projected / scale
    solution, info = cg(symmetric, right_hand_side, rtol=0.0, atol=0.0, maxiter=5)
    assert info == 5
    expected = np.linalg.norm(symmetric @ solution - right_hand_side) / np.linalg.norm(
        right_hand_side
    )
    assert error.relative_residual == pytest.approx(expected, rel=1e-8)
    assert "The solve reached max_iterations=5 after 7 operator products" in str(error)
    assert "Raise max_iterations" in str(error)


def test_the_untruncated_solve_takes_its_bounds(monkeypatch):
    import cytearc.trajectory.pseudotime as pseudotime_module
    from cytearc.trajectory import pba_potential

    received: list[tuple[float, int]] = []
    original = pseudotime_module._conjugate_gradients

    def recording(matrix, right_hand_side, tolerance, max_iterations):
        received.append((tolerance, max_iterations))
        return original(matrix, right_hand_side, tolerance, max_iterations)

    monkeypatch.setattr(pseudotime_module, "_conjugate_gradients", recording)
    graph = _clusters_on_a_tree(300, 10, seed=1)
    source_sink = _first_to_last_source_sink(300)
    default = pba_potential(graph, source_sink)
    bounded = pba_potential(graph, source_sink, solver_tol=1e-8, max_iterations=500)

    # Machine precision and ten iterations per cell by default.
    assert received == [(np.finfo(float).eps, 3000), (1e-8, 500)]
    # A looser tolerance moves the potential smoothly, far less than its range.
    np.testing.assert_allclose(bounded, default, rtol=0.0, atol=1e-4 * np.ptp(default))


@pytest.mark.parametrize(
    ("bounds", "error", "message"),
    [
        ({"solver_tol": 0.0}, ValueError, "greater than 0 and less than 1"),
        ({"solver_tol": 1.0}, ValueError, "greater than 0 and less than 1"),
        ({"solver_tol": float("nan")}, ValueError, "solver_tol must be finite"),
        ({"solver_tol": "1e-4"}, TypeError, "solver_tol must be a real number"),
        ({"max_iterations": 0}, ValueError, "max_iterations must be at least 1"),
        ({"max_iterations": 2.0}, TypeError, "max_iterations must be an integer"),
        ({"max_iterations": True}, TypeError, "max_iterations must be an integer"),
    ],
)
def test_untruncated_solver_bounds_are_checked_before_the_solve(
    bounds, error, message, monkeypatch
):
    import cytearc.trajectory.pseudotime as pseudotime_module
    from cytearc.trajectory import pba_potential

    def unreachable(*_args, **_kwargs):
        raise AssertionError("the bounds were not checked before the solve")

    monkeypatch.setattr(pseudotime_module, "_conjugate_gradients", unreachable)

    with pytest.raises(error, match=message):
        pba_potential(
            _clusters_on_a_tree(40, 4), _first_to_last_source_sink(40), **bounds
        )


@pytest.mark.parametrize("scale", [1e-12, 1.0, 1e12])
def test_the_untruncated_potential_takes_weights_that_differ_by_rounding(scale):
    from cytearc.trajectory import pba_potential

    # Each direction of an edge rounded on its own, as float32 weights can be.
    graph = _clusters_on_a_tree(300, 10, seed=1).astype(np.float64) * scale
    source_sink = _first_to_last_source_sink(300)
    expected = pba_potential(graph, source_sink)
    rng = np.random.default_rng(0)
    for difference, accepted in ((1e-7, True), (1e-2, False)):
        uneven = graph.copy()
        uneven.data *= 1 + rng.uniform(-difference, difference, uneven.nnz)
        if accepted:
            np.testing.assert_allclose(
                pba_potential(uneven, source_sink),
                expected,
                rtol=0.0,
                atol=1e-5 * np.ptp(expected),
            )
        else:
            with pytest.raises(ValueError, match="graph must be symmetric"):
                pba_potential(uneven, source_sink)


@pytest.mark.parametrize("max_iterations", [200, None], ids=["bounded", "unbounded"])
def test_the_untruncated_solve_reports_progress_to_observers_and_the_log(
    max_iterations, monkeypatch
):
    from loguru import logger

    import cytearc.trajectory.pseudotime as pseudotime_module
    from cytearc.trajectory import pba_potential
    from cytearc.utils.logging import configure_output, progress_enabled
    from cytearc.utils.progress import observe_progress

    # Report every product, so a quick solve reports as a long one does.
    monkeypatch.setattr(pseudotime_module, "_PROGRESS_INTERVAL_SECONDS", 0.0)
    monkeypatch.setattr(pseudotime_module, "_BAR_INTERVAL_SECONDS", 0.0)
    counts = _count_graph_products(monkeypatch)
    observed: list[tuple[str | None, int, int | None]] = []
    messages: list[str] = []
    sink = logger.add(
        lambda message: messages.append(message.record["message"]),
        level="INFO",
        filter=lambda record: record["message"].startswith("Pseudotime scoring: "),
    )
    displayed = progress_enabled()
    # Observers receive the bar whether or not it is displayed.
    configure_output(progress=False)
    try:
        with observe_progress(
            lambda _bar, description, completed, total: observed.append(
                (description, completed, total)
            )
        ):
            pba_potential(
                _clusters_on_a_tree(40, 4),
                _first_to_last_source_sink(40),
                max_iterations=max_iterations,
            )
    finally:
        configure_output(progress=displayed)
        logger.remove(sink)

    # The residual that the error bound takes is not part of the solve.
    products = counts[0] - 1
    assert products > 2
    assert {description for description, _, _ in observed} == {"Pseudotime solve"}
    completed = [done for _, done, _ in observed]
    assert completed == sorted(completed)
    record_counts = [int(message.split()[2]) for message in messages]
    assert record_counts == list(range(1, products + 1))
    assert "solving for the untruncated potential of 40 cells" in messages[-1]
    if max_iterations is None:
        assert {total for _, _, total in observed} == {None}
        assert completed[-1] == products
        assert messages[-1].endswith("; set max_iterations to bound the solve")
    else:
        # Two products of the symmetry check and one per iteration.
        bound = 200 + 2
        assert {total for _, _, total in observed} == {bound}
        # The solve converged, so its bar completes.
        assert completed[-2:] == [products, bound]
        assert f"{products} of at most {bound} operator products" in messages[-1]
        assert messages[-1].endswith("cells (max_iterations=200)")


def _unusable_inputs():
    path = csr_matrix(_weighted_path([0.5, 1.0, 0.25, 0.75, 1.0]))
    directed = path.toarray()
    directed[np.tril_indices(6, -1)] = 0.0
    directed[5, 0] = 1.0
    two_paths = csr_matrix(
        np.block(
            [[path.toarray(), np.zeros((6, 6))], [np.zeros((6, 6)), path.toarray()]]
        )
    )
    isolated = path.toarray()
    isolated[4, 5] = isolated[5, 4] = 0.0
    source_sink = _first_to_last_source_sink(6)
    return {
        "dense-graph": (
            path.toarray(),
            source_sink,
            TypeError,
            "graph must be a SciPy sparse matrix",
        ),
        "rectangular-graph": (
            csr_matrix(np.ones((6, 5))),
            source_sink,
            ValueError,
            "graph must be square",
        ),
        "directed-graph": (
            csr_matrix(directed),
            source_sink,
            ValueError,
            "graph must be symmetric",
        ),
        "two-components": (
            two_paths,
            _first_to_last_source_sink(12),
            ValueError,
            "graph must be connected, but it has 2 connected components",
        ),
        "isolated-cell": (
            csr_matrix(isolated),
            source_sink,
            ValueError,
            "^graph contains isolated cells$",
        ),
        "short-vector": (path, source_sink[:5], ValueError, "one finite value"),
        "missing-value": (
            path,
            np.r_[np.nan, source_sink[1:]],
            ValueError,
            "one finite value for each of the 6 cells",
        ),
    }


@pytest.mark.parametrize(
    "case",
    [
        "dense-graph",
        "rectangular-graph",
        "directed-graph",
        "two-components",
        "isolated-cell",
        "short-vector",
        "missing-value",
    ],
)
def test_the_untruncated_potential_refuses_unusable_graphs_and_vectors(case):
    from cytearc.trajectory import pba_potential

    graph, source_sink, error, message = _unusable_inputs()[case]

    with pytest.raises(error, match=message):
        pba_potential(graph, source_sink)


def test_the_untruncated_potential_is_linear_up_to_the_float64_range():
    from cytearc.trajectory import pba_potential

    graph = _clusters_on_a_tree(300, 10, seed=1)
    source_sink = _first_to_last_source_sink(300)
    potential = pba_potential(graph, source_sink)

    # A vector near the largest float64 values would overflow the norms of
    # an unscaled solve, so the solve scales it to a largest magnitude of 1.
    np.testing.assert_allclose(
        pba_potential(graph, 1e300 * source_sink), 1e300 * potential, rtol=1e-12
    )
    np.testing.assert_array_equal(pba_potential(graph, np.zeros(300)), np.zeros(300))
    # A vector along the degree vector has no component in the range of L.
    degree = np.asarray(graph.sum(axis=1)).ravel()
    np.testing.assert_allclose(pba_potential(graph, degree), 0.0, rtol=0.0, atol=1e-12)


def test_the_convergence_error_carries_the_fields_of_its_solve():
    import pickle

    from cytearc.trajectory import PseudotimeConvergenceError

    fields = {
        "n_cells": 600,
        "operator_products": 186,
        "max_iterations": 1,
        "solver_tol": None,
    }
    truncated = PseudotimeConvergenceError(
        method="truncated", n_modes=30, converged_modes=0, restarts=1, **fields
    )
    untruncated = PseudotimeConvergenceError(
        method="untruncated", relative_residual=2.5e-3, **fields
    )

    for error in (truncated, untruncated):
        restored = pickle.loads(pickle.dumps(error))
        assert type(restored) is PseudotimeConvergenceError
        assert (restored.args, vars(restored)) == (error.args, vars(error))
    assert "0 of 30 singular modes converged" in str(truncated)
    assert "fewer modes do not help" in str(truncated)
    assert "with a relative residual of 2.5e-03 (solver_tol=None)" in str(untruncated)
    for arguments in (
        {"method": "truncated", "n_modes": 30, "converged_modes": 0},
        {
            "method": "truncated",
            "n_modes": 30,
            "converged_modes": 0,
            "restarts": 1,
            "relative_residual": 1e-3,
        },
        {"method": "untruncated"},
        {"method": "untruncated", "relative_residual": 1e-3, "restarts": 1},
        {"method": "exact", "relative_residual": 1e-3},
    ):
        with pytest.raises(ValueError, match="must be|method must be one of"):
            PseudotimeConvergenceError(**fields, **arguments)


def test_the_truncated_method_reproduces_the_earlier_potential_bit_for_bit():
    from .test_trajectory_record_paths import _trajectory_store

    trajectory = _trajectory_store(_clusters_on_a_tree(120, 6, seed=2).toarray())
    store = trajectory.store
    source_sink = _first_to_last_source_sink(120)

    ref = store.trajectory.pseudotime(
        trajectory.graph,
        ss_vec=by_cell_id(store.cells, source_sink),
        method="truncated",
    )

    # Releases before 1.4.0 scored every pseudotime so: the 30 smallest
    # singular modes from the seed 4444, scaled to [0, 1].
    graph = store.graph.load(trajectory.graph, symmetric=True, upper_only=False)
    earlier = _truncated_pba_potential(
        _random_walk_laplacian_transpose(graph), 30, 4444, source_sink
    )
    earlier = np.clip((earlier - earlier.min()) / np.ptp(earlier), 0.0, 1.0)
    np.testing.assert_array_equal(store.trajectory.load_pseudotime(ref).values, earlier)
    # The record is the earlier one with the method.
    assert store.artifacts.inspect(ref).parameters == {
        "method": "truncated",
        "n_singular_vals": 30,
        "sources": [],
        "sinks": [],
        "min_max_norm_ptime": True,
        "random_seed": 4444,
        "component_policy": "largest",
    }


def test_saved_default_pseudotimes_are_computed_again_and_truncated_ones_reused():
    from cytearc.storage.artifacts import artifact_group
    from cytearc.storage.operation_revisions import OPERATION_REVISIONS

    from .test_trajectory_record_paths import _trajectory_store

    trajectory = _trajectory_store(_clusters_on_a_tree(120, 6, seed=2).toarray())
    store = trajectory.store
    source_sink = _first_to_last_source_sink(120)
    # A release before 1.4.0 saved the truncated potential by default, with no
    # method and no revision in its record.
    earlier = store.trajectory.pseudotime(
        trajectory.graph,
        ss_vec=by_cell_id(store.cells, source_sink),
        method="truncated",
    )
    group = artifact_group(store.zw, earlier)
    provenance = dict(group.attrs["provenance"])
    provenance["parameters"] = {
        key: value for key, value in provenance["parameters"].items() if key != "method"
    }
    del provenance["revision"]
    group.attrs["provenance"] = provenance

    default = store.trajectory.pseudotime(
        trajectory.graph, ss_vec=by_cell_id(store.cells, source_sink)
    )
    truncated = store.trajectory.pseudotime(
        trajectory.graph,
        ss_vec=by_cell_id(store.cells, source_sink),
        method="truncated",
    )

    revision, _ = OPERATION_REVISIONS["run_pseudotime_scoring"]
    assert len({earlier, default, truncated}) == 3
    old = store.artifacts.inspect(earlier)
    assert (old.revision, old.current_revision, old.is_current) == (1, 2, False)
    assert old.superseded_by == (revision,)
    markdown = store.artifacts.lineage(earlier).to_markdown()
    assert "- Status: `stale`" in markdown
    assert f"- Revision: `1, current 2: {revision.change}`" in markdown
    new = store.artifacts.inspect(default)
    assert (new.revision, new.is_current) == (2, True)
    assert new.parameters["method"] == "untruncated"
    # The earlier pseudotime still loads, with the potential of the truncated
    # method, which an explicit call reuses and keeps current.
    np.testing.assert_array_equal(
        store.trajectory.load_pseudotime(earlier).values,
        store.trajectory.load_pseudotime(truncated).values,
    )
    again = store.trajectory.pseudotime(
        trajectory.graph,
        ss_vec=by_cell_id(store.cells, source_sink),
        method="truncated",
    )
    assert again == truncated
    kept = store.artifacts.inspect(truncated)
    assert (kept.revision, kept.current_revision, kept.is_current) == (3, 3, True)
    assert kept.superseded_by == ()
    assert (
        store.trajectory.pseudotime(
            trajectory.graph, ss_vec=by_cell_id(store.cells, source_sink)
        )
        == default
    )


@pytest.mark.parametrize(
    ("parameters", "expected"),
    [
        (_pseudotime_parameters("untruncated"), 2),
        (_pseudotime_parameters("truncated"), 3),
        (_pseudotime_parameters("truncated", n_singular_vals=2), 3),
        (_pseudotime_parameters("untruncated", solver_tol=1e-8), 3),
        (_pseudotime_parameters("untruncated", max_iterations=500), 2),
        # Records of releases before 1.4.0 hold no method.
        (
            {
                key: value
                for key, value in _pseudotime_parameters("truncated").items()
                if key != "method"
            },
            2,
        ),
        # A record of another release may lack any parameter, or hold any value.
        ({}, 2),
        ({"method": ["truncated"]}, 2),
        ({"method": "truncated"}, 3),
    ],
)
def test_each_pseudotime_revision_applies_to_the_records_that_it_names(
    parameters, expected
):
    from cytearc.storage.operation_revisions import (
        OPERATION_REVISIONS,
        effective_revision,
    )

    inputs = {"connectivity_map": {"artifact_id": "a" * 64}}

    assert (
        effective_revision("run_pseudotime_scoring", "pseudotime", parameters, inputs)
        == expected
    )
    assert [
        (revision.revision, revision.release)
        for revision in OPERATION_REVISIONS["run_pseudotime_scoring"]
    ] == [(2, "1.4.0"), (3, "1.6.0")]


def test_a_refresh_that_fails_leaves_the_saved_pseudotime_in_use(monkeypatch):
    import cytearc.trajectory.pseudotime as pseudotime_module

    from .test_trajectory_record_paths import (
        _Y_SOURCE_SINK,
        _trajectory_store,
        _y_graph,
    )

    trajectory = _trajectory_store(_y_graph())
    store = trajectory.store

    def score(**options):
        return store.trajectory.pseudotime(
            trajectory.graph,
            ss_vec=by_cell_id(store.cells, _Y_SOURCE_SINK),
            **options,
        )

    def interrupted(*_arguments, **_settings):
        raise KeyboardInterrupt

    saved = score()
    vectors = store.artifacts.list(kind="metadata_snapshot", scope="datastore")
    with monkeypatch.context() as patch:
        patch.setattr(pseudotime_module, "_conjugate_gradients", interrupted)
        with pytest.raises(KeyboardInterrupt):
            score(invalidate_cache=True)
    assert score() == saved

    # A refresh that ends takes the saved pseudotime's place, for the same vector.
    refreshed = score(invalidate_cache=True)
    assert refreshed != saved
    assert score() == refreshed
    assert store.artifacts.list(kind="metadata_snapshot", scope="datastore") == vectors


@pytest.mark.parametrize("n_singular_vals", [2, 3, 30])
def test_truncated_pseudotimes_of_earlier_releases_are_computed_anew(n_singular_vals):
    from cytearc.storage.artifacts import artifact_group

    from .test_trajectory_record_paths import (
        _Y_SOURCE_SINK,
        _trajectory_store,
        _y_graph,
    )

    trajectory = _trajectory_store(_y_graph())
    store = trajectory.store

    def score(**arguments):
        return store.trajectory.pseudotime(
            trajectory.graph,
            ss_vec=by_cell_id(store.cells, _Y_SOURCE_SINK),
            **arguments,
        )

    truncated = {"method": "truncated", "n_singular_vals": n_singular_vals}
    saved, default = score(**truncated), score()
    # Releases before 1.6.0 recorded no revision of a truncated pseudotime.
    group = artifact_group(store.zw, saved)
    provenance = dict(group.attrs["provenance"])
    assert provenance.pop("revision") == 3
    group.attrs["provenance"] = provenance

    anew = score(**truncated)

    assert anew != saved
    assert store.artifacts.inspect(anew).revision == 3
    earlier = store.artifacts.inspect(saved)
    assert (earlier.revision, earlier.current_revision) == (1, 3)
    assert "sums the graph's weights in float64" in earlier.superseded_by[0].change
    # The superseded pseudotime still loads, and the other method's is reused.
    store.trajectory.load_pseudotime(saved)
    assert score() == default


def _two_arm_union(n_arm: int, dtype: type) -> csr_matrix:
    """The fuzzy union of 11 nearest neighbors on the two-armed layout, its largest component."""
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree

    from tests.test_trajectory_membership import _DOWN, _UP, _Arm, _trajectory_cells

    layout = tuple(
        _Arm(name, heading, n_cells=n_arm, sink_cells=n_arm // 2, step=3.0 / n_arm)
        for name, heading in (("a", _UP), ("b", _DOWN))
    )
    points = _trajectory_cells(layout)[3]
    distances, neighbors = cKDTree(points).query(points, k=12)
    weights = (np.exp(-((distances[:, 1:].ravel() / 0.15) ** 2)) + 1e-6).astype(dtype)
    rows = np.repeat(np.arange(len(points)), 11)
    directed = csr_matrix(
        (weights, (rows, neighbors[:, 1:].ravel())), shape=(len(points),) * 2
    )
    union = ((directed + directed.T) - directed.multiply(directed.T)).tocsr()
    labels = connected_components(union, directed=False)[1]
    keep = labels == np.bincount(labels).argmax()
    return union[keep][:, keep].tocsr()


@pytest.mark.slow
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("method", ["untruncated", "truncated"])
def test_pseudotime_solve_bytes_cover_what_the_solves_hold(method, dtype):
    import tracemalloc

    from cytearc.trajectory.pseudotime import pba_potential, pseudotime_solve_bytes

    # 1,065 cells of the two-armed layout, whose truncated solve converges,
    # scored from the trunk to the arms' ends.
    graph = _two_arm_union(500, dtype)
    n_cells = graph.shape[0]
    vector = np.zeros(n_cells)
    vector[:100] = -1 / 100
    vector[-100:] = 1 / 100

    def solve() -> None:
        if method == "untruncated":
            pba_potential(graph, vector)
        else:
            laplacian = _random_walk_laplacian_transpose(graph)
            _truncated_pba_potential(laplacian, 10, 4444, vector)

    # A first solve makes what a process makes once, such as the progress
    # bar's machinery, which a solve of any size holds alike.
    solve()
    tracemalloc.start()
    before, _ = tracemalloc.get_traced_memory()
    solve()
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert held_within_charge(
        peak - before,
        pseudotime_solve_bytes(n_cells, graph.nnz, method=method, n_modes=10),
    )


def test_pseudotime_solve_and_scoring_bytes_pin_their_terms() -> None:
    from cytearc.trajectory.pseudotime import (
        pseudotime_solve_bytes,
        pseudotime_working_bytes,
    )

    # 100 cells and 1,000 entries: a float64 copy of the graph, 12 bytes an
    # entry and 4 a row pointer, 12,404 bytes. The solve numbers the copy's
    # components beside it, a copy of its transpose, 4 bytes an entry and 20
    # a cell, 18,404, and then holds 168 bytes of vectors a cell, 16,800.
    assert pseudotime_solve_bytes(100, 1_000, method="untruncated", n_modes=0) == (
        12_404 + 18_404
    )
    # With 500 entries, the vectors outgrow the copy, and with 10,000 the copy
    # outgrows them.
    assert pseudotime_solve_bytes(100, 500, method="untruncated", n_modes=0) == (
        6_404 + 16_800
    )
    assert pseudotime_solve_bytes(100, 10_000, method="untruncated", n_modes=0) == (
        2 * 120_404 + 40_000 + 2_000
    )
    # The truncated solve of 30 modes: the Laplacian, two float64 copies of
    # the graph and 12 bytes a cell, a basis of 61 vectors and 8 of ARPACK's
    # own, and four sets of 30 singular vectors, all of 8 bytes a cell.
    assert pseudotime_solve_bytes(100, 1_000, method="truncated", n_modes=30) == (
        2 * 12_404 + 1_200 + 8 * 100 * (61 + 8) + 4 * 8 * 100 * 30
    )
    # A basis holds a vector a cell at most.
    assert pseudotime_solve_bytes(10, 50, method="truncated", n_modes=30) == (
        2 * 644 + 120 + 8 * 10 * (10 + 8) + 4 * 8 * 10 * 30
    )
    with pytest.raises(ValueError, match="method must be"):
        pseudotime_solve_bytes(10, 50, method="exact", n_modes=1)
    # Scoring a float32 union of 8,404 bytes: numbering its components, three
    # copies and 4 bytes an entry and 12 a cell, 30,412, or taking the scored
    # component's graph, two copies, or keeping it beside the solve, which
    # is the most: 9 bytes a cell beside 8,404 + 30,808.
    assert (
        pseudotime_working_bytes(
            100,
            8_404,
            1_000,
            subgraph=False,
            method="untruncated",
            n_modes=0,
            snapshot_bytes=0,
        )
        == 900 + 8_404 + 30_808
    )
    # An ss_vec snapshot of more bytes than the solve takes its place.
    assert (
        pseudotime_working_bytes(
            100,
            8_404,
            1_000,
            subgraph=True,
            method="untruncated",
            n_modes=0,
            snapshot_bytes=50_000,
        )
        == 900 + 8_404 + 50_000
    )
