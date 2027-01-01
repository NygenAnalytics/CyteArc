"""Lineage-resolved trajectory operations store what their inputs define.

The producers run on the session PBMC store, whose fate map has three sinks.
Their payloads are compared with dense recomputations from the normalized
expression, coordinates, and fate probabilities, and their loaders refuse
records whose lineage, parameters, or payload were changed. Records are
changed on copies under new identities, so the session results stay intact.
"""

import dataclasses
from typing import Any

import numpy as np
import pandas as pd
import pytest
import zarr
from scipy.stats import norm
from scipy.stats import t as student_t
from statsmodels.stats.multitest import multipletests

from cytearc.assay.normalization import resolve_normalization_params
from cytearc.graph.feature_projection import resolve_native_graph_inputs
from cytearc.matrix import ChunkedArray
from cytearc.storage.artifacts import (
    ArtifactRef,
    artifact_group,
    artifact_path,
    fingerprint_stored_arrays,
    inspect_artifact,
    new_artifact_id,
)
from cytearc.storage.budget import ResourceBudget
from cytearc.storage.feature_selection import read_feature_selection_indices
from cytearc.storage.selections import (
    read_stored_selection_indices,
    resolve_metadata_snapshot,
)
from cytearc.trajectory import (
    ClusterTree,
    LineageAggregationResult,
    LineageCurvesResult,
    LineageDriverResult,
    LineageMarkerResult,
    LineageTreeResult,
)
from cytearc.trajectory.artifacts import (
    FOUND_LINEAGE_AGGREGATION_PAYLOAD,
    LINEAGE_AGGREGATION_PAYLOAD,
    LINEAGE_CURVE_PAYLOAD,
    LINEAGE_DRIVER_PAYLOAD,
    LINEAGE_MARKER_PAYLOAD,
    LINEAGE_MARKER_SEARCHES,
    LINEAGE_TREE_PAYLOAD,
)
from cytearc.trajectory.curves import (
    fit_lineage_curves,
    lineage_ranks,
    project_onto_curve,
)
from cytearc.trajectory import build_cluster_tree
from cytearc.trajectory.feature_dynamics import nearest_feature_profiles_bytes
from cytearc.trajectory.feature_modules import distinct_modules_bytes
from cytearc.trajectory.lineage_changes import lineage_noise_bytes
from cytearc.trajectory.lineage_tree import (
    cluster_distances,
    cluster_moments,
    spanning_tree,
)
from cytearc.trajectory.lineages import (
    bin_smoothing_matrix,
    equal_mass_bin_operator,
    finalize_lineage_profiles,
    lineage_profiles,
)

from cytearc.utils.memory_budget import MemoryBudgetError

from .fixtures_lineages import LINEAGE_SINKS
from tests.storage_helpers import by_cell_id

_OPERATIONS = "cytearc.datastore._operations.trajectory"


def _selected_indices(datastore, selection: ArtifactRef) -> np.ndarray:
    return read_stored_selection_indices(
        datastore.zw,
        selection,
        kind="cell_selection",
        scope="datastore",
        assay=None,
        table_path="cellData",
    ).astype(np.int64)


def _feature_indices(datastore, features: ArtifactRef) -> np.ndarray:
    return read_feature_selection_indices(
        datastore.zw, "RNA", datastore.features.resolve("RNA", features)
    ).astype(np.int64)


def _normalized(datastore, cells: np.ndarray, features: np.ndarray) -> np.ndarray:
    assay = datastore.get_assay("RNA")
    parameters = resolve_normalization_params(
        assay, {}, caller="run_lineage_marker_search"
    )
    return np.asarray(
        assay.normed(cell_idx=cells, feat_idx=features, **parameters).compute(),
        dtype=np.float64,
    )


def _scored(datastore, fate_ref: ArtifactRef) -> dict[str, Any]:
    fate = datastore.trajectory.load_fate(fate_ref)
    pseudotime = datastore.trajectory.load_pseudotime(fate.pseudotime)
    cells = _selected_indices(datastore, fate.cell_selection)[fate.valid]
    return {
        "fate": fate,
        "cells": cells,
        "ordering": pseudotime.values[fate.valid],
        "weights": np.asarray(fate.values[fate.valid], dtype=np.float64),
    }


def _sink_mask(datastore, leiden_clustering, fate) -> np.ndarray:
    labels = np.asarray(datastore.artifacts.load_values(leiden_clustering).values)
    return np.isin(labels[fate.valid], LINEAGE_SINKS)


def _weighted_pearson(x: np.ndarray, z: np.ndarray, w: np.ndarray) -> np.ndarray:
    total = w.sum()
    centered_x = x - (w[:, None] * x).sum(axis=0) / total
    centered_z = z - (w * z).sum() / total
    covariance = (w[:, None] * centered_x * centered_z[:, None]).sum(axis=0)
    variance_x = (w[:, None] * centered_x**2).sum(axis=0)
    variance_z = (w * centered_z**2).sum()
    # Constant features, which the operations leave untested, divide 0 by 0.
    with np.errstate(invalid="ignore", divide="ignore"):
        return covariance / np.sqrt(variance_x * variance_z)


def _forged(
    datastore,
    ref: ArtifactRef,
    *,
    payload: tuple[str, ...],
    provenance: dict[str, Any] | None = None,
    attrs: dict[str, Any] | None = None,
    arrays: dict[str, np.ndarray] | None = None,
) -> ArtifactRef:
    """Copy an artifact to a new identity with changed records or arrays.

    The copy's payload fingerprint is recomputed after any array change, so
    only the changed fact can fail validation.
    """
    source = artifact_group(datastore.zw, ref)
    forged = ArtifactRef(
        scope=ref.scope,
        kind=ref.kind,
        artifact_id=new_artifact_id(),
        assay=ref.assay,
    )
    group = datastore.zw.create_group(artifact_path(forged))
    for name in source.array_keys():
        values = (arrays or {}).get(name)
        group.create_array(
            name,
            data=np.asarray(source[name][...]) if values is None else values,
        )
    copied = dict(source.attrs)
    copied["artifact_id"] = forged.artifact_id
    if provenance is not None:
        copied["provenance"] = {**copied["provenance"], **provenance}
    copied["payload_fingerprint"] = fingerprint_stored_arrays(group, payload)
    if attrs is not None:
        copied.update(attrs)
    group.attrs.update(copied)
    return forged


def _record(datastore, ref: ArtifactRef) -> dict[str, Any]:
    return dict(artifact_group(datastore.zw, ref).attrs["provenance"])


def _with_parameters(datastore, ref: ArtifactRef, **parameters: Any) -> dict[str, Any]:
    record = _record(datastore, ref)
    return {"parameters": {**record["parameters"], **parameters}}


def _with_inputs(datastore, ref: ArtifactRef, **inputs: Any) -> dict[str, Any]:
    record = _record(datastore, ref)
    changed = {
        name: value.to_dict() if isinstance(value, ArtifactRef) else value
        for name, value in inputs.items()
    }
    return {"inputs": {**record["inputs"], **changed}}


def _without_input(datastore, ref: ArtifactRef, name: str) -> dict[str, Any]:
    record = _record(datastore, ref)
    return {
        "inputs": {key: value for key, value in record["inputs"].items() if key != name}
    }


def _subset_selection(datastore, name: str, keep: np.ndarray) -> ArtifactRef:
    datastore.cells.insert(
        name, by_cell_id(datastore.cells, keep), key="I", overwrite=True
    )
    return datastore.snapshot_cell_selection(name)


# Lineage markers


def test_lineage_markers_match_fate_weighted_correlations(
    datastore, lineage_fate, lineage_markers, mark_hvgs
):
    result = datastore.trajectory.load_lineage_markers(lineage_markers)
    scored = _scored(datastore, lineage_fate)
    features = _feature_indices(datastore, mark_hvgs)
    values = _normalized(datastore, scored["cells"], features)
    weights = scored["weights"]

    assert isinstance(result, LineageMarkerResult)
    assert result.lineages == tuple(LINEAGE_SINKS)
    assert result.fate == lineage_fate
    np.testing.assert_allclose(
        result.effective_cells,
        weights.sum(axis=0) ** 2 / (weights**2).sum(axis=0),
        rtol=1e-12,
    )
    assert len(result.table) == len(features) * len(LINEAGE_SINKS)
    for column, lineage in enumerate(LINEAGE_SINKS):
        rows = result.table[result.table["lineage"] == lineage]
        np.testing.assert_array_equal(rows["feature_index"], features)
        w = weights[:, column]
        expected = _weighted_pearson(values, scored["ordering"], w)
        mass = (w[:, None] * (values > 0)).sum(axis=0)
        tested = mass >= 10.0
        np.testing.assert_allclose(
            rows["r_value"].to_numpy()[tested], expected[tested], atol=1e-10
        )
        assert (
            rows["r_value"].to_numpy()[~tested].size == 0
            or np.isnan(rows["r_value"].to_numpy()[~tested]).all()
        )
        degrees = result.effective_cells[column] - 2.0
        r = expected[tested]
        statistic = r * np.sqrt(degrees / ((1.0 - r) * (1.0 + r)))
        p_values = 2.0 * student_t.sf(np.abs(statistic), degrees)
        np.testing.assert_allclose(
            rows["p_value"].to_numpy()[tested], p_values, rtol=1e-6, atol=1e-300
        )
        np.testing.assert_allclose(
            rows["p_value_adjusted"].to_numpy()[tested],
            multipletests(p_values, method="fdr_bh")[1],
            rtol=1e-6,
            atol=1e-300,
        )


def test_feature_analyses_charge_their_features_beside_the_graph_load(
    datastore,
    monkeypatch,
    pseudotime_scoring,
    pseudotime_markers,
    pseudotime_shape_markers,
    pseudotime_aggregation,
    detected_features,
    lineage_fate,
    lineage_markers,
    lineage_shape_markers,
    lineage_drivers,
    lineage_aggregation,
    mark_hvgs,
) -> None:
    reads: list[str] = []
    read_graph = datastore._store_to_sparse
    monkeypatch.setattr(
        datastore,
        "_store_to_sparse",
        lambda *args, **kwargs: reads.append("graph") or read_graph(*args, **kwargs),
    )

    def refused(call: Any) -> MemoryBudgetError:
        """The refusal of the call under a budget of one byte."""
        monkeypatch.setattr(datastore, "memoryBytes", 1)
        monkeypatch.setattr(datastore, "resources", ResourceBudget(1, 1))
        with pytest.raises(MemoryBudgetError) as refusal:
            call()
        return refusal.value

    trajectory = datastore.trajectory
    pseudotime = refused(lambda: trajectory.load_pseudotime(pseudotime_scoring))
    fate = refused(lambda: trajectory.load_fate(lineage_fate))
    # Each feature analysis holds the int64 positions of its features while
    # the graph of its pseudotime or fate map loads.
    n_detected = len(_feature_indices(datastore, detected_features))
    n_hvgs = len(_feature_indices(datastore, mark_hvgs))
    detected, hvgs = 8 * n_detected, 8 * n_hvgs
    computing = {
        "markers": lambda: trajectory.markers(
            pseudotime_scoring, features=detected_features, invalidate_cache=True
        ),
        "shape_markers": lambda: trajectory.markers(
            pseudotime_scoring,
            features=detected_features,
            method="any_shape",
            invalidate_cache=True,
        ),
        "lineage_markers": lambda: trajectory.lineage_markers(
            lineage_fate, features=mark_hvgs, invalidate_cache=True
        ),
        "lineage_shape_markers": lambda: trajectory.lineage_markers(
            lineage_fate, features=mark_hvgs, method="any_shape", invalidate_cache=True
        ),
        "drivers": lambda: trajectory.drivers(
            lineage_fate, features=mark_hvgs, invalidate_cache=True
        ),
        "lineage_aggregation": lambda: trajectory.lineage_aggregation(
            lineage_fate, features=mark_hvgs, invalidate_cache=True
        ),
    }
    assert {name: refused(call).needed_bytes for name, call in computing.items()} == {
        "markers": pseudotime.needed_bytes + detected,
        "shape_markers": pseudotime.needed_bytes + detected,
        "lineage_markers": fate.needed_bytes + hvgs,
        "lineage_shape_markers": fate.needed_bytes + hvgs,
        "drivers": fate.needed_bytes + hvgs,
        "lineage_aggregation": fate.needed_bytes + hvgs,
    }
    loaders = [
        *(
            (
                "Loading pseudotime markers",
                lambda ref=ref: trajectory.load_markers(ref),
                ref,
                pseudotime.needed_bytes + detected,
                n_detected,
            )
            for ref in (pseudotime_markers, pseudotime_shape_markers)
        ),
        (
            "Loading a pseudotime aggregation",
            lambda: trajectory.load_aggregation(pseudotime_aggregation),
            pseudotime_aggregation,
            pseudotime.needed_bytes + detected,
            n_detected,
        ),
        *(
            (
                "Loading lineage markers",
                lambda ref=ref: trajectory.load_lineage_markers(ref),
                ref,
                fate.needed_bytes + hvgs,
                n_hvgs,
            )
            for ref in (lineage_markers, lineage_shape_markers)
        ),
        (
            "Loading lineage drivers",
            lambda: trajectory.load_drivers(lineage_drivers),
            lineage_drivers,
            fate.needed_bytes + hvgs,
            n_hvgs,
        ),
        (
            "Loading a lineage aggregation",
            lambda: trajectory.load_lineage_aggregation(lineage_aggregation),
            lineage_aggregation,
            fate.needed_bytes + hvgs,
            n_hvgs,
        ),
    ]
    for work, call, ref, graph_only, n_features in loaders:
        reads.clear()
        refusal = refused(call)
        # The loader's refusal names its saved table, whose check reads the
        # frozen names of every feature whole, beside a stored chunk of them
        # as decoded, before the graph is read.
        names = artifact_group(datastore.zw, ref)["feature_names"]
        whole = names.nbytes + names.chunks[0] * names.dtype.itemsize
        assert refusal.needed_bytes > graph_only
        assert refusal.needed_bytes > whole
        table = f"the saved table of {n_features} features and its work"
        assert refusal.item == table
        assert str(refusal).startswith(f"{work} of ")
        assert (
            f" cells needs about {refusal.needed_bytes} bytes in memory for {table}, "
            in str(refusal)
        )
        assert reads == []
        # The budget that the refusal names loads the analysis, reading the
        # graph once.
        monkeypatch.setattr(datastore, "memoryBytes", refusal.needed_bytes)
        monkeypatch.setattr(
            datastore, "resources", ResourceBudget(refusal.needed_bytes, 1)
        )
        assert call().ref == ref
        assert reads == ["graph"]


def test_a_saved_feature_analysis_is_checked_against_the_budget_before_it_is_reused(
    datastore,
    monkeypatch,
    pseudotime_scoring,
    pseudotime_markers,
    detected_features,
    lineage_fate,
    lineage_aggregation,
    mark_hvgs,
) -> None:
    from cytearc.datastore._operations import trajectory as operations

    checked: list[str] = []
    for name in ("_marker_payload_is_valid", "_lineage_aggregation_payload_is_valid"):
        check = getattr(operations, name)
        monkeypatch.setattr(
            operations,
            name,
            lambda *args, _check=check, _name=name, **kwargs: (
                checked.append(_name) or _check(*args, **kwargs)
            ),
        )

    def run_at(budget: int, call: Any) -> Any:
        monkeypatch.setattr(datastore, "memoryBytes", budget)
        monkeypatch.setattr(datastore, "resources", ResourceBudget(budget, 1))
        return call()

    calls = {
        "Pseudotime marker search": (
            lambda: datastore.trajectory.markers(
                pseudotime_scoring, features=detected_features
            ),
            pseudotime_markers,
        ),
        "Lineage aggregation": (
            lambda: datastore.trajectory.lineage_aggregation(
                lineage_fate, features=mark_hvgs, n_bins=12, n_clusters=5
            ),
            lineage_aggregation,
        ),
    }
    for work, (call, ref) in calls.items():
        saved = _artifacts_of(datastore, ref.kind)
        with pytest.raises(MemoryBudgetError) as graph:
            run_at(1, call)
        # At the budget of its graph's load, the call refuses to check the
        # saved result it would reuse, naming the budget that checks it,
        # before it reads the result.
        checked.clear()
        with pytest.raises(MemoryBudgetError) as reuse:
            run_at(graph.value.needed_bytes, call)
        needed = reuse.value.needed_bytes
        assert needed > graph.value.needed_bytes
        assert reuse.value.item == "checking a saved result before reusing it"
        assert str(reuse.value).startswith(
            f"{work} holds about {needed} bytes for checking a saved result"
        )
        assert checked == []
        assert run_at(needed, call).kind == ref.kind
        assert checked
        assert _artifacts_of(datastore, ref.kind) == saved


def test_a_feature_analysis_computed_anew_is_not_refused_once_it_has_computed(
    datastore,
    monkeypatch,
    pseudotime_scoring,
    lineage_fate,
    mark_hvgs,
) -> None:
    from cytearc.storage import artifact_writer

    # Thirty of the highly variable genes: their analyses compute within less
    # than checking a saved table of every feature of the assay holds, the
    # check that each result passes before it is published.
    few = datastore.features.snapshot(
        from_assay="RNA", feature_indexes=_feature_indices(datastore, mark_hvgs)[:30]
    )
    refused_at_publication: list[str] = []
    validate = artifact_writer.validate_artifact_payload

    def validated(group: Any, planned: Any) -> None:
        try:
            validate(group, planned)
        except MemoryBudgetError as error:
            refused_at_publication.append(str(error))
            raise

    monkeypatch.setattr(artifact_writer, "validate_artifact_payload", validated)
    fresh = {"invalidate_cache": True}
    trajectory = datastore.trajectory
    calls = [
        (
            "pseudotime_markers",
            lambda: trajectory.markers(pseudotime_scoring, features=few, **fresh),
        ),
        (
            "pseudotime_markers",
            lambda: trajectory.markers(
                pseudotime_scoring, features=few, method="any_shape", **fresh
            ),
        ),
        (
            "pseudotime_aggregation",
            lambda: trajectory.aggregation(
                pseudotime_scoring, features=few, n_clusters=2, n_neighbors=3, **fresh
            ),
        ),
        (
            "lineage_markers",
            lambda: trajectory.lineage_markers(lineage_fate, features=few, **fresh),
        ),
        (
            "lineage_markers",
            lambda: trajectory.lineage_markers(
                lineage_fate, features=few, method="any_shape", **fresh
            ),
        ),
        (
            "lineage_drivers",
            lambda: trajectory.drivers(lineage_fate, features=few, **fresh),
        ),
        (
            "lineage_aggregation",
            lambda: trajectory.lineage_aggregation(
                lineage_fate, features=few, n_clusters=2, n_neighbors=3, **fresh
            ),
        ),
    ]
    for kind, call in calls:
        saved = _artifacts_of(datastore, kind)
        # Each refusal names a budget, which runs the call or at which a
        # later step refuses and names more, before the call computes.
        budget = 1
        for _ in range(6):
            monkeypatch.setattr(datastore, "memoryBytes", budget)
            monkeypatch.setattr(datastore, "resources", ResourceBudget(budget, 1))
            try:
                result = call()
                break
            except MemoryBudgetError as refused:
                budget = refused.needed_bytes
        assert refused_at_publication == []
        assert result.kind == kind and result not in saved


def test_saved_feature_analyses_load_without_looking_for_arrays_that_they_lack(
    datastore,
    pseudotime_scoring,
    pseudotime_markers,
    pseudotime_aggregation,
    detected_features,
    lineage_markers,
    lineage_shape_markers,
    lineage_drivers,
    lineage_aggregation,
    monkeypatch,
) -> None:
    trajectory = datastore.trajectory
    shape_markers = trajectory.markers(
        pseudotime_scoring, features=detected_features, method="any_shape"
    )
    # Looking up an array that a Zarr group lacks reads the store in vain, and
    # the error keeps the arrays of each caller until the garbage collector runs.
    lookup = zarr.Group.__getitem__
    lacking: list[str] = []

    def recorded(group: zarr.Group, path: str) -> Any:
        try:
            return lookup(group, path)
        except KeyError:
            lacking.append(path)
            raise

    monkeypatch.setattr(zarr.Group, "__getitem__", recorded)
    for markers in (pseudotime_markers, shape_markers):
        trajectory.load_markers(markers)
    for markers in (lineage_markers, lineage_shape_markers):
        trajectory.load_lineage_markers(markers)
    trajectory.load_aggregation(pseudotime_aggregation)
    trajectory.load_drivers(lineage_drivers)
    trajectory.load_lineage_aggregation(lineage_aggregation)
    datastore.plots.pseudotime_heatmap(
        aggregation=pseudotime_aggregation, show=False
    ).close()
    datastore.plots.lineage_heatmap(aggregation=lineage_aggregation, show=False).close()
    reused = trajectory.aggregation(
        pseudotime_scoring,
        features=detected_features,
        n_clusters=15,
        window_size=50,
        chunk_size=10,
    )

    assert reused == pseudotime_aggregation
    assert lacking == []


def _artifacts_of(datastore: Any, kind: str) -> list[ArtifactRef]:
    from cytearc.storage.artifacts import list_artifacts

    return list_artifacts(datastore.zw, scope="assay", assay="RNA", kind=kind)


@pytest.mark.slow
@pytest.mark.parametrize(
    "identity_rows",
    [None, 100_000],
    ids=["identities-in-a-chunk-of-their-own", "identities-in-chunks-of-100000"],
)
def test_feature_analysis_loaders_run_within_the_budget_they_name(
    tmp_path,
    datastore,
    pseudotime_scoring,
    pseudotime_markers,
    pseudotime_shape_markers,
    pseudotime_aggregation,
    detected_features,
    lineage_fate,
    lineage_markers,
    lineage_shape_markers,
    lineage_drivers,
    lineage_aggregation,
    mark_hvgs,
    identity_rows,
) -> None:
    import shutil

    from cytearc.datastore.datastore import DataStore
    from tests.storage_helpers import rechunk_column

    from .test_trajectory_membership import (
        _assert_calls_run_within_the_budget_they_name,
    )

    # A copy of the session store, whose saved analyses freeze the names and
    # IDs of every one of the assay's features. Analyses saved before those
    # were chunked as a feature table's columns hold them in chunks of
    # 100,000 rows, which a check decodes whole.
    shutil.copytree(datastore.zarr_loc, tmp_path / "store.zarr")
    store = DataStore(str(tmp_path / "store.zarr"), default_assay="RNA")
    saved = (
        pseudotime_markers,
        pseudotime_shape_markers,
        pseudotime_aggregation,
        lineage_markers,
        lineage_shape_markers,
        lineage_drivers,
        lineage_aggregation,
    )
    if identity_rows is not None:
        for ref in saved:
            for name in ("feature_names", "feature_ids"):
                rechunk_column(artifact_group(store.zw, ref), name, rows=identity_rows)
    trajectory = store.trajectory
    trend_features = [
        str(name)
        for name in trajectory.load_lineage_aggregation(
            lineage_aggregation
        ).feature_names[:3]
    ]
    calls = {
        "load_markers": lambda: trajectory.load_markers(pseudotime_markers),
        "load_markers in any shape": lambda: trajectory.load_markers(
            pseudotime_shape_markers
        ),
        "load_aggregation": lambda: trajectory.load_aggregation(pseudotime_aggregation),
        "pseudotime_heatmap": lambda: store.plots.pseudotime_heatmap(
            aggregation=pseudotime_aggregation, show=False
        ).close(),
        "load_lineage_markers": lambda: trajectory.load_lineage_markers(
            lineage_markers
        ),
        "load_lineage_markers in any shape": lambda: trajectory.load_lineage_markers(
            lineage_shape_markers
        ),
        "load_drivers": lambda: trajectory.load_drivers(lineage_drivers),
        "load_lineage_aggregation": lambda: trajectory.load_lineage_aggregation(
            lineage_aggregation
        ),
        "lineage_heatmap": lambda: store.plots.lineage_heatmap(
            aggregation=lineage_aggregation, show=False
        ).close(),
        "lineage_trends": lambda: store.plots.lineage_trends(
            aggregation=lineage_aggregation, features=trend_features, show=False
        ).close(),
        "reused markers": lambda: trajectory.markers(
            pseudotime_scoring, features=detected_features
        ),
        "reused markers in any shape": lambda: trajectory.markers(
            pseudotime_scoring, features=detected_features, method="any_shape"
        ),
        "reused aggregation": lambda: trajectory.aggregation(
            pseudotime_scoring,
            features=detected_features,
            n_clusters=15,
            window_size=50,
            chunk_size=10,
        ),
        "reused lineage_markers": lambda: trajectory.lineage_markers(
            lineage_fate, features=mark_hvgs
        ),
        "reused lineage_markers in any shape": lambda: trajectory.lineage_markers(
            lineage_fate, features=mark_hvgs, method="any_shape"
        ),
        "reused drivers": lambda: trajectory.drivers(lineage_fate, features=mark_hvgs),
        "reused lineage_aggregation": lambda: trajectory.lineage_aggregation(
            lineage_fate, features=mark_hvgs, n_bins=12, n_clusters=5
        ),
    }

    def check(name: str, result: Any) -> None:
        # A call that reuses a saved analysis returns it.
        if name.startswith("reused"):
            assert result in saved

    _assert_calls_run_within_the_budget_they_name(store, calls, check=check)


@pytest.mark.slow
def test_loaders_of_analyses_of_every_expressed_feature_run_within_the_budget_they_name(
    datastore,
    auto_filter_cells,
    pseudotime_scoring,
    lineage_fate,
) -> None:
    from .test_trajectory_membership import (
        _assert_calls_run_within_the_budget_they_name,
    )

    # Analyses of every feature that a cell expresses, half of the assay's:
    # loading one, or drawing its heatmap, holds more of its saved table than
    # checking the table holds.
    features = datastore.features.detected(auto_filter_cells, min_cells=1)
    trajectory = datastore.trajectory
    saved = {
        "load_markers": (
            trajectory.load_markers,
            trajectory.markers(pseudotime_scoring, features=features),
        ),
        "load_aggregation": (
            trajectory.load_aggregation,
            trajectory.aggregation(
                pseudotime_scoring,
                features=features,
                n_clusters=15,
                window_size=50,
                chunk_size=10,
            ),
        ),
        # Modules whose number was found come with a table of every feature.
        "load_found_aggregation": (
            trajectory.load_aggregation,
            trajectory.aggregation(
                pseudotime_scoring,
                features=features,
                n_clusters="auto",
                window_size=50,
                chunk_size=10,
            ),
        ),
        "load_shape_markers": (
            trajectory.load_markers,
            trajectory.markers(
                pseudotime_scoring, features=features, method="any_shape"
            ),
        ),
        "load_lineage_markers": (
            trajectory.load_lineage_markers,
            trajectory.lineage_markers(lineage_fate, features=features),
        ),
        "load_lineage_shape_markers": (
            trajectory.load_lineage_markers,
            trajectory.lineage_markers(
                lineage_fate, features=features, method="any_shape"
            ),
        ),
        "load_drivers": (
            trajectory.load_drivers,
            trajectory.drivers(lineage_fate, features=features),
        ),
        "load_lineage_aggregation": (
            trajectory.load_lineage_aggregation,
            trajectory.lineage_aggregation(
                lineage_fate, features=features, n_bins=12, n_clusters=5
            ),
        ),
        "load_found_lineage_aggregation": (
            trajectory.load_lineage_aggregation,
            trajectory.lineage_aggregation(
                lineage_fate, features=features, n_bins=12, n_clusters="auto"
            ),
        ),
    }
    plots = datastore.plots
    _assert_calls_run_within_the_budget_they_name(
        datastore,
        {
            **{
                name: (lambda load=load, ref=ref: load(ref))
                for name, (load, ref) in saved.items()
            },
            **{
                f"pseudotime_heatmap of {name}": (
                    lambda ref=saved[name][1]: plots.pseudotime_heatmap(
                        aggregation=ref, show=False
                    ).close()
                )
                for name in ("load_aggregation", "load_found_aggregation")
            },
            **{
                f"lineage_heatmap of {name}": (
                    lambda ref=saved[name][1]: plots.lineage_heatmap(
                        aggregation=ref, show=False
                    ).close()
                )
                for name in (
                    "load_lineage_aggregation",
                    "load_found_lineage_aggregation",
                )
            },
            "reused found lineage_aggregation": lambda: trajectory.lineage_aggregation(
                lineage_fate, features=features, n_bins=12, n_clusters="auto"
            ),
        },
    )


@pytest.mark.slow
def test_heatmaps_of_many_bins_run_within_the_budget_they_name(
    datastore,
    pseudotime_scoring,
    detected_features,
    lineage_fate,
) -> None:
    from .test_trajectory_membership import (
        _assert_calls_run_within_the_budget_they_name,
    )

    # Profiles of 200 bins, and of 40 for each of the fate map's three
    # lineages, of the features detected in 20 cells, which drawing a heatmap
    # copies more often than loading their aggregation reads them.
    trajectory = datastore.trajectory
    pseudotime = trajectory.aggregation(
        pseudotime_scoring,
        features=detected_features,
        n_clusters=15,
        window_size=50,
        chunk_size=200,
    )
    lineage = trajectory.lineage_aggregation(
        lineage_fate, features=detected_features, n_bins=40, n_clusters=5
    )
    plots = datastore.plots
    _assert_calls_run_within_the_budget_they_name(
        datastore,
        {
            "pseudotime_heatmap": lambda: plots.pseudotime_heatmap(
                aggregation=pseudotime, show=False
            ).close(),
            "lineage_heatmap": lambda: plots.lineage_heatmap(
                aggregation=lineage, show=False
            ).close(),
        },
    )


def test_lineage_markers_reuse_and_recompute_identically(
    datastore, lineage_fate, lineage_markers, mark_hvgs
):
    assert (
        datastore.trajectory.lineage_markers(lineage_fate, features=mark_hvgs)
        == lineage_markers
    )
    fresh = datastore.trajectory.lineage_markers(
        lineage_fate, features=mark_hvgs, invalidate_cache=True
    )
    first = datastore.trajectory.load_lineage_markers(lineage_markers).table
    second = datastore.trajectory.load_lineage_markers(fresh).table
    pd.testing.assert_frame_equal(first, second)


def test_lineage_marker_subset_follows_the_requested_lineage_order(
    datastore, lineage_fate, lineage_markers, mark_hvgs
):
    ref = datastore.trajectory.lineage_markers(
        lineage_fate, features=mark_hvgs, lineages=[4, 2], gene_batch_size=7
    )
    subset = datastore.trajectory.load_lineage_markers(ref)
    full = datastore.trajectory.load_lineage_markers(lineage_markers)
    assert subset.lineages == (4, 2)
    for lineage in (4, 2):
        np.testing.assert_allclose(
            subset.table.loc[subset.table["lineage"] == lineage, "r_value"],
            full.table.loc[full.table["lineage"] == lineage, "r_value"],
            atol=1e-12,
        )


def test_lineage_marker_arguments_are_checked(datastore, lineage_fate, mark_hvgs):
    markers = datastore.trajectory.lineage_markers
    with pytest.raises(TypeError, match="fate must be an ArtifactRef"):
        markers("fate", features=mark_hvgs)
    with pytest.raises(TypeError, match="features must be an ArtifactRef"):
        markers(lineage_fate, features="features")
    with pytest.raises(ValueError, match="assay-scoped feature selection"):
        markers(lineage_fate, features=datastore.snapshot_cell_selection("I"))
    with pytest.raises(TypeError, match="lineages must be a list"):
        markers(lineage_fate, features=mark_hvgs, lineages=(2,))
    with pytest.raises(ValueError, match="not a sink"):
        markers(lineage_fate, features=mark_hvgs, lineages=[99])
    with pytest.raises(ValueError, match="min_cells"):
        markers(lineage_fate, features=mark_hvgs, min_cells=0)
    with pytest.raises(ValueError, match="gene_batch_size"):
        markers(lineage_fate, features=mark_hvgs, gene_batch_size=0)
    with pytest.raises(TypeError, match="invalidate_cache"):
        markers(lineage_fate, features=mark_hvgs, invalidate_cache=1)
    with pytest.raises(TypeError):
        markers(lineage_fate, features=mark_hvgs, unknown_option=True)


# Lineage drivers


def test_lineage_drivers_match_fisher_statistics(
    datastore, lineage_fate, lineage_drivers, mark_hvgs, leiden_clustering
):
    result = datastore.trajectory.load_drivers(lineage_drivers)
    scored = _scored(datastore, lineage_fate)
    driving = ~_sink_mask(datastore, leiden_clustering, scored["fate"])
    features = _feature_indices(datastore, mark_hvgs)
    values = _normalized(datastore, scored["cells"][driving], features)
    probabilities = scored["weights"][driving]

    assert isinstance(result, LineageDriverResult)
    assert result.n_cells == int(driving.sum())
    assert result.driver_cells == scored["fate"].cell_selection
    n_cells = result.n_cells
    for column, lineage in enumerate(LINEAGE_SINKS):
        rows = result.table[result.table["lineage"] == lineage]
        expected = _weighted_pearson(values, probabilities[:, column], np.ones(n_cells))
        tested = (values > 0).sum(axis=0) >= 10
        r = rows["r_value"].to_numpy()
        np.testing.assert_allclose(r[tested], expected[tested], atol=1e-10)
        z = np.arctanh(expected[tested])
        error = 1.0 / np.sqrt(n_cells - 3)
        np.testing.assert_allclose(
            rows["p_value"].to_numpy()[tested],
            2.0 * norm.sf(np.abs(z) / error),
            rtol=1e-6,
            atol=1e-300,
        )
        quantile = norm.ppf(0.975)
        np.testing.assert_allclose(
            rows["ci_low"].to_numpy()[tested], np.tanh(z - quantile * error), atol=1e-9
        )
        np.testing.assert_allclose(
            rows["ci_high"].to_numpy()[tested], np.tanh(z + quantile * error), atol=1e-9
        )


def test_lineage_drivers_can_include_sinks_and_restrict_cells(
    datastore, lineage_fate, lineage_drivers, mark_hvgs, leiden_clustering
):
    assert (
        datastore.trajectory.drivers(lineage_fate, features=mark_hvgs)
        == lineage_drivers
    )
    scored = _scored(datastore, lineage_fate)
    with_sinks = datastore.trajectory.load_drivers(
        datastore.trajectory.drivers(
            lineage_fate, features=mark_hvgs, include_sinks=True, confidence_level=0.9
        )
    )
    assert with_sinks.n_cells == len(scored["cells"])

    labels = np.asarray(datastore.artifacts.load_values(leiden_clustering).values)
    keep = np.zeros(datastore.cells.N, dtype=bool)
    chosen = scored["cells"][np.isin(labels[scored["fate"].valid], [5, 6])]
    keep[chosen] = True
    subset = _subset_selection(datastore, "lineage_driver_test_cells", keep)
    restricted = datastore.trajectory.load_drivers(
        datastore.trajectory.drivers(lineage_fate, features=mark_hvgs, cells=subset)
    )
    assert restricted.n_cells == len(chosen)
    assert restricted.driver_cells == subset


def test_lineage_driver_arguments_are_checked(datastore, lineage_fate, mark_hvgs):
    drivers = datastore.trajectory.drivers
    with pytest.raises(TypeError, match="cells must be a cell-selection"):
        drivers(lineage_fate, features=mark_hvgs, cells="cells")
    with pytest.raises(TypeError, match="lineages must be a list"):
        drivers(lineage_fate, features=mark_hvgs, lineages=(2,))
    with pytest.raises(ValueError, match="confidence_level"):
        drivers(lineage_fate, features=mark_hvgs, confidence_level=1.0)
    with pytest.raises(TypeError, match="include_sinks"):
        drivers(lineage_fate, features=mark_hvgs, include_sinks=1)
    with pytest.raises(ValueError, match="gene_batch_size"):
        drivers(lineage_fate, features=mark_hvgs, gene_batch_size=0)
    everyone = _subset_selection(
        datastore, "lineage_driver_all_cells", np.ones(datastore.cells.N, dtype=bool)
    )
    if _selected_indices(datastore, everyone).size > len(
        _scored(datastore, lineage_fate)["cells"]
    ):
        with pytest.raises(ValueError, match="subset of the fate map"):
            drivers(lineage_fate, features=mark_hvgs, cells=everyone)
    scored = _scored(datastore, lineage_fate)
    few = np.zeros(datastore.cells.N, dtype=bool)
    few[scored["cells"][:2]] = True
    with pytest.raises(ValueError, match="at least four correlated cells"):
        drivers(
            lineage_fate,
            features=mark_hvgs,
            cells=_subset_selection(datastore, "lineage_driver_few_cells", few),
        )


# Lineage aggregation


def test_lineage_aggregation_matches_dense_binned_profiles(
    datastore, lineage_fate, lineage_aggregation, mark_hvgs
):
    result = datastore.trajectory.load_lineage_aggregation(lineage_aggregation)
    scored = _scored(datastore, lineage_fate)
    features = _feature_indices(datastore, mark_hvgs)
    values = _normalized(datastore, scored["cells"], features)
    operator, bin_ordering, totals = equal_mass_bin_operator(
        scored["ordering"], scored["weights"], 12
    )
    profiles = lineage_profiles(
        values, operator, bin_smoothing_matrix(12, 2.0), len(LINEAGE_SINKS)
    )
    expected, valid = finalize_lineage_profiles(
        profiles, values.mean(axis=0), min_expression=1e-3, z_scale=True
    )

    assert isinstance(result, LineageAggregationResult)
    np.testing.assert_array_equal(result.feature_indices, features[valid])
    np.testing.assert_allclose(result.data, expected[valid], atol=1e-10)
    np.testing.assert_allclose(result.bin_pseudotime, bin_ordering, atol=1e-12)
    np.testing.assert_allclose(result.lineage_weight, totals, rtol=1e-12)
    np.testing.assert_allclose(result.lineage_weight, scored["weights"].sum(axis=0))
    assert result.data.shape == (int(valid.sum()), len(LINEAGE_SINKS), 12)
    assert set(np.unique(result.feature_clusters)) <= set(range(1, 6))
    assert (np.diff(result.bin_pseudotime, axis=1) >= -1e-12).all()
    assert result.feature_names.shape == result.feature_ids.shape


def test_lineage_aggregation_without_scaling_keeps_weighted_means(
    datastore, lineage_fate, mark_hvgs
):
    ref = datastore.trajectory.lineage_aggregation(
        lineage_fate,
        features=mark_hvgs,
        lineages=[3],
        n_bins=8,
        smoothing=0.0,
        z_scale=False,
        n_clusters=3,
        batch_size=13,
        ann_params={"space": "cosine"},
    )
    result = datastore.trajectory.load_lineage_aggregation(ref)
    scored = _scored(datastore, lineage_fate)
    features = _feature_indices(datastore, mark_hvgs)
    values = _normalized(datastore, scored["cells"], features)
    weights = scored["weights"][:, [1]]
    operator, _, _ = equal_mass_bin_operator(scored["ordering"], weights, 8)
    means = (operator @ values).T
    position = np.searchsorted(features, result.feature_indices)
    np.testing.assert_allclose(result.data[:, 0, :], means[position], atol=1e-10)
    assert result.lineages == (3,)
    assert (
        datastore.trajectory.lineage_aggregation(
            lineage_fate,
            features=mark_hvgs,
            lineages=[3],
            n_bins=8,
            smoothing=0.0,
            z_scale=False,
            n_clusters=3,
            batch_size=13,
            ann_params={"space": "cosine"},
        )
        == ref
    )


def test_lineage_aggregation_arguments_are_checked(datastore, lineage_fate, mark_hvgs):
    aggregate = datastore.trajectory.lineage_aggregation
    two = datastore.features.snapshot(
        from_assay="RNA", feature_indexes=_feature_indices(datastore, mark_hvgs)[:2]
    )
    one = datastore.features.snapshot(
        from_assay="RNA", feature_indexes=_feature_indices(datastore, mark_hvgs)[:1]
    )
    with pytest.raises(TypeError, match="lineages must be a list"):
        aggregate(lineage_fate, features=mark_hvgs, lineages=(2,))
    with pytest.raises(ValueError, match="At least two selected features"):
        aggregate(lineage_fate, features=one)
    with pytest.raises(ValueError, match="n_neighbors must be smaller"):
        aggregate(lineage_fate, features=two, n_neighbors=2, n_clusters=1)
    with pytest.raises(ValueError, match="n_clusters cannot exceed"):
        aggregate(lineage_fate, features=two, n_neighbors=1, n_clusters=3)
    with pytest.raises(ValueError, match="below n_bins"):
        aggregate(lineage_fate, features=mark_hvgs, n_bins=100_000)
    # The error names the light lineage by its sink label.
    with pytest.raises(ValueError, match=r"Lineage 4 carries a total fate weight of"):
        aggregate(lineage_fate, features=mark_hvgs, lineages=[4, 3], n_bins=100_000)
    with pytest.raises(ValueError, match="Only 0 of"):
        aggregate(lineage_fate, features=mark_hvgs, min_exp=1e9)
    with pytest.raises(ValueError, match="nan_cluster_value"):
        aggregate(lineage_fate, features=mark_hvgs, nan_cluster_value=1)
    with pytest.raises(ValueError, match="batch_size"):
        aggregate(lineage_fate, features=mark_hvgs, batch_size=0)


def test_lineage_aggregation_takes_n_neighbors_under_the_aggregation_key(
    datastore, lineage_fate, mark_hvgs, lineage_aggregation
):
    # The record keeps the key of the pseudotime aggregation, which 1.3.0
    # saved as n_neighbours, so both artifacts name the argument alike.
    parameters = inspect_artifact(datastore.zw, lineage_aggregation).parameters
    assert parameters["n_neighbours"] == 11
    assert "n_neighbors" not in parameters
    assert (
        datastore.trajectory.lineage_aggregation(
            lineage_fate, features=mark_hvgs, n_bins=12, n_clusters=5, n_neighbors=11
        )
        == lineage_aggregation
    )

    aggregate = datastore.trajectory.lineage_aggregation
    with pytest.raises(TypeError, match="unexpected keyword argument 'n_neighbours'"):
        aggregate(lineage_fate, features=mark_hvgs, n_neighbours=11)
    with pytest.raises(ValueError, match="^n_neighbors must be at least 1$"):
        aggregate(lineage_fate, features=mark_hvgs, n_neighbors=0)
    with pytest.raises(TypeError, match="^n_neighbors must be an integer$"):
        aggregate(lineage_fate, features=mark_hvgs, n_neighbors=True)


def test_lineage_aggregation_records_the_distance_and_refuses_search_settings(
    datastore, lineage_fate, mark_hvgs, lineage_aggregation
):
    # Three lineages of 12 bins: each profile has 36 values.
    parameters = inspect_artifact(datastore.zw, lineage_aggregation).parameters
    assert parameters["ann_params"] == {"space": "l2", "dim": 36}
    arguments = {"features": mark_hvgs, "n_bins": 12, "n_clusters": 5}
    before = set(datastore.artifacts.list(kind="lineage_aggregation", from_assay="RNA"))

    with pytest.raises(
        ValueError,
        match="unsupported parameters: 'M', 'ef'; .* no settings of a search",
    ):
        datastore.trajectory.lineage_aggregation(
            lineage_fate, **arguments, ann_params={"ef": 40.5, "M": 16}
        )
    with pytest.raises(
        ValueError, match="ann_params contains unsupported parameters: 'n_trees'"
    ):
        datastore.trajectory.lineage_aggregation(
            lineage_fate, **arguments, ann_params={"n_trees": 10}
        )
    after = set(datastore.artifacts.list(kind="lineage_aggregation", from_assay="RNA"))
    assert after == before


def test_lineage_aggregation_charges_the_neighbor_search_to_its_memory_budget(
    datastore, lineage_fate, mark_hvgs, monkeypatch
):
    import cytearc.datastore._operations.trajectory as operations
    from cytearc.utils.memory_budget import MemoryBudgetError

    before = set(datastore.artifacts.list(kind="lineage_aggregation", from_assay="RNA"))
    charged: list[tuple] = []

    def search_bytes(*args, **kwargs):
        charged.append((args, kwargs))
        return 1 << 50

    monkeypatch.setattr(
        operations, "_nearest_feature_profiles_bytes_impl", search_bytes
    )

    with pytest.raises(MemoryBudgetError):
        datastore.trajectory.lineage_aggregation(
            lineage_fate,
            features=mark_hvgs,
            n_bins=9,
            n_clusters=4,
            invalidate_cache=True,
        )

    # Every selected feature over three lineages of 9 bins, with 11 neighbors.
    n_selected = len(_feature_indices(datastore, mark_hvgs))
    assert charged == [((n_selected, 27, 11, datastore.nthreads), {"space": "l2"})]
    after = set(datastore.artifacts.list(kind="lineage_aggregation", from_assay="RNA"))
    assert after == before


def test_lineage_aggregation_records_revision_2_and_computes_earlier_modules_anew(
    datastore, lineage_fate, mark_hvgs
):
    from cytearc.storage.operation_revisions import effective_revision

    arguments = {"features": mark_hvgs, "n_bins": 10, "n_clusters": 4}
    saved = datastore.trajectory.lineage_aggregation(lineage_fate, **arguments)
    assert datastore.artifacts.inspect(saved).revision == 2
    # Rewrite the record as 1.4.0 saved the same call: with the settings of
    # its HNSW search over three lineages of 10 bins, and without a revision.
    group = artifact_group(datastore.zw, saved)
    provenance = dict(group.attrs["provenance"])
    assert provenance.pop("revision") == 2
    provenance["parameters"] = {
        **provenance["parameters"],
        "ann_params": {
            "space": "l2",
            "ef_construction": 80,
            "M": 50,
            "random_seed": 444,
            "ef": 80,
            "num_threads": 1,
            "dim": 30,
        },
    }
    group.attrs["provenance"] = provenance

    status = datastore.artifacts.inspect(saved)
    assert status.revision == 1
    assert not status.is_current
    assert [entry.revision for entry in status.superseded_by] == [2]
    # The earlier modules still load, and a call computes them anew.
    assert datastore.trajectory.load_lineage_aggregation(saved).ref == saved
    computed = datastore.trajectory.lineage_aggregation(lineage_fate, **arguments)
    assert computed != saved
    assert datastore.artifacts.inspect(computed).revision == 2
    assert (
        datastore.trajectory.lineage_aggregation(lineage_fate, **arguments) == computed
    )
    assert (
        effective_revision("run_lineage_aggregation", "lineage_aggregation", {}, {})
        == 2
    )


def test_lineage_aggregation_reuse_builds_no_bin_operator(
    datastore, lineage_fate, mark_hvgs, lineage_aggregation, monkeypatch
):
    def refuse(*args, **kwargs):
        raise AssertionError("a reused aggregation must not bin the cells")

    monkeypatch.setattr(f"{_OPERATIONS}._equal_mass_bin_operator_impl", refuse)

    assert (
        datastore.trajectory.lineage_aggregation(
            lineage_fate, features=mark_hvgs, n_bins=12, n_clusters=5
        )
        == lineage_aggregation
    )


def test_lineage_streams_reserve_the_arrays_their_callers_hold(
    datastore, lineage_fate, mark_hvgs, monkeypatch
):
    """Feature batches are sized after what stays allocated beside them."""
    assay_type = type(datastore._get_assay("RNA"))
    original = assay_type.iter_normed_feature_wise
    reserved: list[int] = []

    def recording(self, *args, **kwargs):
        reserved.append(kwargs["resident_bytes"])
        return original(self, *args, **kwargs)

    monkeypatch.setattr(assay_type, "iter_normed_feature_wise", recording)
    # Parameters of their own make new results without touching the shared ones.
    datastore.trajectory.lineage_markers(lineage_fate, features=mark_hvgs, min_cells=9)
    datastore.trajectory.lineage_markers(
        lineage_fate, features=mark_hvgs, min_cells=9, method="any_shape", lineages=[3]
    )
    datastore.trajectory.drivers(lineage_fate, features=mark_hvgs, min_cells=9)
    datastore.trajectory.lineage_aggregation(
        lineage_fate, features=mark_hvgs, n_bins=11, n_clusters=5
    )
    datastore.trajectory.lineage_aggregation(
        lineage_fate, features=mark_hvgs, n_bins=11, n_clusters="auto"
    )

    scored = _scored(datastore, lineage_fate)
    probabilities = scored["fate"].values.nbytes
    weights = scored["weights"].nbytes
    markers, shapes, drivers, aggregation, found = reserved
    # The fate probabilities and the cells' weights stay allocated, and the
    # correlations also hold their regressors and a centered copy of them.
    assert markers >= probabilities + 3 * weights
    # A test along one lineage holds the weights of all, in the order of the
    # cells and as an operator, and what it needs of each feature.
    features = _feature_indices(datastore, mark_hvgs)
    assert shapes >= probabilities + weights + lineage_noise_bytes(
        len(features), len(scored["cells"]), len(LINEAGE_SINKS), 1, 50
    )
    assert drivers >= probabilities + weights
    # An aggregation then holds three copies of the profiles beside the
    # operator that bins the cells and the search for nearest profiles, and the
    # search for the number of modules what it needs of them.
    n_lineages = len(LINEAGE_SINKS)
    profiles = 3 * 8 * len(features) * n_lineages * 11
    operator, _, _ = equal_mass_bin_operator(scored["ordering"], scored["weights"], 11)
    assert aggregation >= (
        probabilities
        + weights
        + operator.data.nbytes
        + operator.indices.nbytes
        + operator.indptr.nbytes
        + profiles
        + nearest_feature_profiles_bytes(
            len(features), n_lineages * 11, 11, datastore.nthreads
        )
    )
    assert found >= probabilities + weights + profiles + lineage_noise_bytes(
        len(features), len(scored["cells"]), n_lineages, n_lineages, 11
    ) + distinct_modules_bytes(len(features), n_lineages * 11)


def test_what_draws_found_modules_over_lineages_is_charged_beside_their_table(
    datastore, lineage_fate, mark_hvgs, lineage_aggregation
):
    # Modules of the same features and profiles, whose number was found or
    # given. Only the first have a table, which stays loaded while a drawing
    # holds a gigabyte.
    found = datastore.trajectory.lineage_aggregation(
        lineage_fate, features=mark_hvgs, n_bins=12, n_clusters="auto"
    )
    load = datastore.trajectory.load_lineage_aggregation
    table = load(found).table
    assert load(lineage_aggregation).table is None
    whole = datastore.memoryBytes, datastore.resources
    datastore.memoryBytes, datastore.resources = 1, ResourceBudget(1, 1)
    needed = []
    try:
        for ref in (found, lineage_aggregation):
            with pytest.raises(MemoryBudgetError) as refusal:
                datastore._load_lineage_aggregation(
                    ref, drawing_bytes=lambda *_sizes: 10**9
                )
            needed.append(refusal.value.needed_bytes)
    finally:
        datastore.memoryBytes, datastore.resources = whole
    size = int(table.memory_usage(deep=True).sum())
    assert size > 50_000
    assert needed[0] - needed[1] >= size


def test_found_modules_over_lineages_that_lost_an_array_are_refused(
    datastore, lineage_fate, mark_hvgs
):
    found = datastore.trajectory.lineage_aggregation(
        lineage_fate, features=mark_hvgs, n_bins=12, n_clusters="auto"
    )
    load = datastore.trajectory.load_lineage_aggregation
    copied = _forged(datastore, found, payload=FOUND_LINEAGE_AGGREGATION_PAYLOAD)
    pd.testing.assert_frame_equal(load(copied).table, load(found).table)

    del artifact_group(datastore.zw, copied)["p_value"]
    for use in (
        lambda: load(copied),
        lambda: datastore.plots.lineage_heatmap(aggregation=copied, show=False),
    ):
        with pytest.raises(ValueError, match="payload is invalid"):
            use()


def test_lineage_aggregation_checks_the_bin_operator_against_the_budget(
    datastore, lineage_fate, mark_hvgs, monkeypatch
):
    sizes = []

    def huge(n_cells, n_lineages, n_bins):
        sizes.append((n_cells, n_lineages, n_bins))
        return datastore.memoryBytes

    monkeypatch.setattr(f"{_OPERATIONS}._bin_operator_bytes_impl", huge)

    with pytest.raises(
        MemoryError, match=rf"Binning \d+ cells along {len(LINEAGE_SINKS)} lineages"
    ):
        datastore.trajectory.lineage_aggregation(
            lineage_fate,
            features=mark_hvgs,
            n_bins=12,
            n_clusters=5,
            invalidate_cache=True,
        )
    scored = _scored(datastore, lineage_fate)
    assert sizes == [(len(scored["cells"]), len(LINEAGE_SINKS), 12)]


# Lineage curves


def _graph_coordinates(datastore, fate) -> tuple[ArtifactRef, np.ndarray]:
    coordinates = resolve_native_graph_inputs(datastore.zw, fate.graph).coordinates
    values = np.asarray(
        artifact_group(datastore.zw, coordinates)["data"][...], dtype=np.float64
    )
    return coordinates, values


def test_curves_match_the_domain_fit_and_projection(
    datastore, lineage_fate, lineage_curves
):
    result = datastore.trajectory.load_curves(lineage_curves)
    scored = _scored(datastore, lineage_fate)
    fate = scored["fate"]
    coordinates, values = _graph_coordinates(datastore, fate)
    weights = np.zeros((len(fate.valid), len(LINEAGE_SINKS)))
    weights[fate.valid] = scored["weights"]
    ordering = np.zeros(len(fate.valid))
    ordering[fate.valid] = scored["ordering"]
    ranks = np.full_like(weights, np.nan)
    ranks[fate.valid] = lineage_ranks(scored["ordering"], scored["weights"])
    fit = fit_lineage_curves(
        [(0, values)],
        ranks,
        weights,
        ordering,
        n_dims=values.shape[1],
        n_points=40,
        degrees_of_freedom=10.0,
    )

    assert isinstance(result, LineageCurvesResult)
    assert result.coordinates == coordinates
    assert result.lineages == tuple(LINEAGE_SINKS)
    np.testing.assert_allclose(result.points, fit.points, atol=1e-9)
    np.testing.assert_allclose(result.curve_pseudotime, fit.ordering, atol=1e-9)
    np.testing.assert_array_equal(result.valid, fate.valid)
    # The weights are the fate probabilities each cell carried in the fit.
    np.testing.assert_array_equal(result.weights[fate.valid], scored["weights"])
    assert np.isnan(result.weights[~fate.valid]).all()
    for lineage in range(len(LINEAGE_SINKS)):
        position, distance = project_onto_curve(
            values[fate.valid], fit.points[lineage], fit.progress
        )
        np.testing.assert_allclose(
            result.progress[fate.valid, lineage], position, atol=1e-9
        )
        np.testing.assert_allclose(
            result.distance[fate.valid, lineage], distance, atol=1e-9
        )
    projected = result.project(values[:5])
    np.testing.assert_allclose(projected.progress, result.progress[:5], atol=1e-9)
    # Cell positions read like any cell-aligned result.
    progress = datastore.artifacts.load_values(lineage_curves)
    np.testing.assert_allclose(progress.values, result.progress, atol=0.0)
    distance = datastore.artifacts.load_values(lineage_curves, value="distance")
    np.testing.assert_allclose(distance.values, result.distance, atol=0.0)


def test_curves_accept_explicit_coordinates_and_lineage_subsets(
    datastore, lineage_fate, lineage_curves
):
    fate = datastore.trajectory.load_fate(lineage_fate)
    coordinates, _ = _graph_coordinates(datastore, fate)
    ref = datastore.trajectory.curves(
        lineage_fate,
        lineages=[3],
        coordinates=coordinates,
        n_points=40,
        batch_size=97,
    )
    subset = datastore.trajectory.load_curves(ref)
    full = datastore.trajectory.load_curves(lineage_curves)
    np.testing.assert_allclose(subset.points[0], full.points[1], atol=1e-9)
    assert datastore.trajectory.curves(lineage_fate, n_points=40) == lineage_curves


def test_curve_placements_are_written_a_whole_chunk_band_at_a_time(
    datastore, lineage_fate, monkeypatch
):
    # Blocks of placements fill a chunk band of each array before it is
    # written, so no block rewrites a chunk of up to 100,000 rows.
    before = zarr.config.get("async.concurrency")
    setitem = zarr.Array.__setitem__
    writes: dict[str, list[tuple[int, int]]] = {"progress": [], "distance": []}
    layout: dict[str, tuple[int, int]] = {}

    def recorded(array, selection, value):
        name = array.path.rsplit("/", 1)[-1]
        if name in writes:
            writes[name].append((selection.start, selection.stop))
            layout[name] = (int(array.shape[0]), int(array.chunks[0]))
        return setitem(array, selection, value)

    monkeypatch.setattr(zarr.Array, "__setitem__", recorded)
    datastore.trajectory.curves(lineage_fate, lineages=[2], n_points=24, batch_size=97)
    monkeypatch.undo()
    for name, spans in writes.items():
        n_cells, chunk_rows = layout[name]
        bands = list(range(0, n_cells, chunk_rows))
        assert spans == [(start, min(start + chunk_rows, n_cells)) for start in bands]
        # Batches of 97 cells place many more blocks than the bands written.
        assert -(-n_cells // 97) > len(spans)
    assert zarr.config.get("async.concurrency") == before


def test_curve_arguments_are_checked(datastore, lineage_fate, umap, monkeypatch):
    curves = datastore.trajectory.curves
    with pytest.raises(TypeError, match="fate must be an ArtifactRef"):
        curves("fate")
    with pytest.raises(TypeError, match="invalidate_cache"):
        curves(lineage_fate, invalidate_cache="yes")
    with pytest.raises(ValueError, match="batch_size"):
        curves(lineage_fate, batch_size=0)
    with pytest.raises(ValueError, match="n_points"):
        curves(lineage_fate, n_points=1)
    with pytest.raises(ValueError, match="df"):
        curves(lineage_fate, df=2.0)
    with pytest.raises(ValueError, match="not a sink"):
        curves(lineage_fate, lineages=[99])
    # Like the other lineage operations, curves take lineages as a list.
    with pytest.raises(TypeError, match="lineages must be a list of sink labels"):
        curves(lineage_fate, lineages=(2,))
    with pytest.raises(TypeError, match="coordinates must be an ArtifactRef"):
        curves(lineage_fate, coordinates="pca")
    with pytest.raises(ValueError, match="coordinates must be a reduction"):
        curves(lineage_fate, coordinates=umap)
    monkeypatch.setattr(
        datastore,
        "_coordinate_data",
        lambda coordinates, *, batch_size: ChunkedArray.from_numpy(np.zeros((3, 2))),
    )
    with pytest.raises(ValueError, match="do not align with the fate map"):
        curves(lineage_fate, n_points=31)


def test_curves_refuse_explicit_coordinates_of_other_cells(
    datastore, lineage_fate, monkeypatch
):
    fate = datastore.trajectory.load_fate(lineage_fate)
    coordinates, _ = _graph_coordinates(datastore, fate)
    other = datastore.snapshot_cell_selection("I")

    class _Lineage:
        cell_selection = other

    monkeypatch.setattr(
        f"{_OPERATIONS}.resolve_coordinate_inputs", lambda root, ref: _Lineage()
    )
    if other != fate.cell_selection:
        with pytest.raises(ValueError, match="cells of the trajectory"):
            datastore.trajectory.curves(lineage_fate, coordinates=coordinates)


def test_integrated_graphs_need_explicit_coordinates(datastore, lineage_fate):
    fate = datastore.trajectory.load_fate(lineage_fate)
    integrated = ArtifactRef(
        scope="datastore", kind="integrated_graph", artifact_id=new_artifact_id()
    )
    with pytest.raises(ValueError, match="no coordinates of its own"):
        datastore._lineage_coordinates(integrated, None, fate.cell_selection)


def test_curves_reuse_ranks_no_cells(
    datastore, lineage_fate, lineage_curves, monkeypatch
):
    def refuse(*args, **kwargs):
        raise AssertionError("reused curves must not rank the cells")

    monkeypatch.setattr(f"{_OPERATIONS}._lineage_ranks_impl", refuse)

    assert datastore.trajectory.curves(lineage_fate, n_points=40) == lineage_curves


def test_curves_validate_the_pseudotime_like_other_lineage_operations(
    datastore, lineage_fate, monkeypatch
):
    # The fate map's pseudotime, loaded with its graph, gives every scored cell
    # the same value.
    load = datastore._load_pseudotime_scoring_with_graph

    def flat(ref: ArtifactRef, **options: Any) -> Any:
        scored = load(ref, **options)
        pseudotime = scored.pseudotime
        return dataclasses.replace(
            scored,
            pseudotime=dataclasses.replace(
                pseudotime, values=np.where(pseudotime.valid, 0.5, np.nan)
            ),
        )

    monkeypatch.setattr(datastore, "_load_pseudotime_scoring_with_graph", flat)

    with pytest.raises(ValueError, match="at least two distinct values"):
        datastore.trajectory.curves(lineage_fate, n_points=35)


def test_curves_check_the_memory_budget_before_reading(
    datastore, lineage_fate, monkeypatch
):
    monkeypatch.setattr(datastore, "memoryBytes", 4096)
    with pytest.raises(MemoryError, match="Lineage curves need about"):
        datastore.trajectory.curves(lineage_fate, n_points=33)


# Lineage tree


def test_lineage_tree_matches_the_domain_tree(
    datastore, connectivity_graph, leiden_clustering, lineage_tree
):
    result = datastore.trajectory.load_lineage_tree(lineage_tree)
    native = resolve_native_graph_inputs(datastore.zw, connectivity_graph)
    values = np.asarray(
        artifact_group(datastore.zw, native.coordinates)["data"][...], dtype=np.float64
    )
    labels = np.asarray(datastore.artifacts.load_values(leiden_clustering).values)
    clusters = sorted(set(labels.tolist()))
    codes = np.searchsorted(clusters, labels)
    counts, means, covariances = cluster_moments(
        [(0, values)], codes, n_clusters=len(clusters), n_dims=values.shape[1]
    )
    tree = spanning_tree(cluster_distances(means, covariances), root=0)

    assert isinstance(result, LineageTreeResult)
    assert result.clusters == tuple(clusters)
    np.testing.assert_array_equal(result.sizes, counts)
    np.testing.assert_allclose(result.means, means, atol=1e-10)
    np.testing.assert_array_equal(
        result.edges[["source", "target"]].to_numpy(),
        np.asarray(clusters)[tree.edges],
    )
    np.testing.assert_allclose(result.edges["length"], tree.lengths, rtol=1e-10)
    assert result.root == 1
    assert result.lineages == tuple(
        tuple(clusters[index] for index in path) for path in tree.lineages
    )
    assert result.candidate_sinks == tuple(
        clusters[leaf] for leaf in tree.leaves if leaf != 0
    )


def _tree_inputs(store, tree) -> tuple[np.ndarray, np.ndarray]:
    """The coordinates and labels of a saved tree's cells, read as a caller reads them."""
    coordinates = np.asarray(store.artifacts.load(tree.coordinates)["data"][...])
    labels = store.artifacts.load_values(
        tree.labels, cell_selection=tree.cell_selection, cell_ids=False
    ).values
    return coordinates, np.asarray(labels)


def _assert_same_tree(built: ClusterTree, saved: LineageTreeResult) -> None:
    assert isinstance(built, ClusterTree)
    assert built.clusters == saved.clusters
    np.testing.assert_array_equal(built.sizes, saved.sizes)
    np.testing.assert_allclose(built.means, saved.means, rtol=1e-12, atol=1e-12)
    pd.testing.assert_frame_equal(
        built.edges[["source", "target"]], saved.edges[["source", "target"]]
    )
    np.testing.assert_allclose(built.edges["length"], saved.edges["length"], rtol=1e-9)
    assert built.root == saved.root
    assert built.ends == saved.ends
    assert built.leaves == saved.leaves
    assert built.lineages == saved.lineages
    assert built.candidate_sinks == saved.candidate_sinks


def test_a_tree_built_without_a_store_equals_the_one_lineage_tree_saves(
    datastore, connectivity_graph, leiden_clustering, lineage_tree
):
    from cytearc.datastore.datastore import DataStore

    # The coordinates and labels are read from a store opened read-only,
    # which cannot save a tree.
    read_only = DataStore(datastore.zarr_loc, default_assay="RNA", zarr_mode="r")
    saved = read_only.trajectory.load_lineage_tree(lineage_tree)
    coordinates, labels = _tree_inputs(read_only, saved)
    _assert_same_tree(build_cluster_tree(coordinates, labels, root=1), saved)
    # A tree with ends, whose saved coordinates were summed in blocks of 101
    # cells, and whose ends are recorded in cluster order.
    with_ends = datastore.trajectory.load_lineage_tree(
        datastore.trajectory.lineage_tree(
            connectivity_graph, leiden_clustering, root=1, ends=[3, 2], batch_size=101
        )
    )
    _assert_same_tree(
        build_cluster_tree(coordinates, labels, root=1, ends=[3, 2]), with_ends
    )
    unrooted = build_cluster_tree(coordinates, labels)
    assert (unrooted.root, unrooted.lineages) == (None, ())
    assert unrooted.candidate_sinks == unrooted.leaves
    # The read-only store refuses to save a tree that it does not hold, and
    # names the call that builds it without saving.
    clusters = saved.clusters
    with pytest.raises(PermissionError) as refused:
        read_only.trajectory.lineage_tree(
            connectivity_graph, leiden_clustering, root=clusters[0], ends=[clusters[-1]]
        )
    assert str(refused.value) == (
        "build_lineage_tree requires a DataStore opened with zarr_mode='r+', "
        "because it saves the tree as an artifact; "
        "cytearc.trajectory.build_cluster_tree builds the same tree without "
        "saving it"
    )
    built = build_cluster_tree(
        coordinates, labels, root=clusters[0], ends=[clusters[-1]]
    )
    assert built.root == clusters[0]
    assert clusters[-1] in built.leaves
    # A tree that the store holds is reused on a read-only store.
    assert (
        read_only.trajectory.lineage_tree(connectivity_graph, leiden_clustering, root=1)
        == lineage_tree
    )


def test_lineage_tree_ends_become_leaves(
    datastore, connectivity_graph, leiden_clustering
):
    ref = datastore.trajectory.lineage_tree(
        connectivity_graph, leiden_clustering, root=1, ends=[2, 3], batch_size=101
    )
    result = datastore.trajectory.load_lineage_tree(ref)
    assert {2, 3} <= set(result.leaves)
    assert result.ends == (2, 3)
    unrooted = datastore.trajectory.load_lineage_tree(
        datastore.trajectory.lineage_tree(connectivity_graph, leiden_clustering)
    )
    assert unrooted.root is None
    assert unrooted.lineages == ()
    assert unrooted.candidate_sinks == unrooted.leaves
    assert (
        datastore.trajectory.lineage_tree(
            connectivity_graph, leiden_clustering, root=1, ends=[2, 3], batch_size=101
        )
        == ref
    )
    # The tree does not depend on the order of the ends, so any order reuses
    # the tree, whose record lists the ends in cluster order.
    assert (
        datastore.trajectory.lineage_tree(
            connectivity_graph, leiden_clustering, root=1, ends=[3, 2], batch_size=101
        )
        == ref
    )
    assert inspect_artifact(datastore.zw, ref).parameters["ends"] == [2, 3]


def _labels_artifact(datastore, selection: ArtifactRef, values: np.ndarray):
    ids = np.asarray(datastore.cells.fetch_all("ids"))[
        _selected_indices(datastore, selection)
    ]
    return resolve_metadata_snapshot(
        datastore.zw,
        values=values,
        row_ids=ids,
        operation="test_lineage_tree_labels",
        parameters={},
        inputs={"cell_selection": selection},
        source_columns=["labels"],
    )


def test_lineage_tree_arguments_are_checked(
    datastore, connectivity_graph, leiden_clustering, umap, monkeypatch
):
    tree = datastore.trajectory.lineage_tree
    with pytest.raises(TypeError, match="graph must be an ArtifactRef"):
        tree("graph", leiden_clustering)
    with pytest.raises(TypeError, match="labels must be an ArtifactRef"):
        tree(connectivity_graph, "labels")
    with pytest.raises(ValueError):
        tree(umap, leiden_clustering)
    with pytest.raises(TypeError, match="ends must be a list"):
        tree(connectivity_graph, leiden_clustering, ends=(2,))
    with pytest.raises(ValueError, match="root cannot also be an end"):
        tree(connectivity_graph, leiden_clustering, root=2, ends=[2])
    with pytest.raises(ValueError, match="root 99 is not a cluster label"):
        tree(connectivity_graph, leiden_clustering, root=99)
    with pytest.raises(ValueError, match="End 99 is not a cluster label"):
        tree(connectivity_graph, leiden_clustering, ends=[99])
    with pytest.raises(ValueError, match="batch_size"):
        tree(connectivity_graph, leiden_clustering, batch_size=0)
    with pytest.raises(TypeError, match="invalidate_cache"):
        tree(connectivity_graph, leiden_clustering, invalidate_cache=None)

    selection = datastore.trajectory.load_lineage_tree(
        datastore.trajectory.lineage_tree(connectivity_graph, leiden_clustering)
    ).cell_selection
    n_cells = _selected_indices(datastore, selection).size
    constant = _labels_artifact(datastore, selection, np.full(n_cells, "same"))
    with pytest.raises(ValueError, match="at least two clusters"):
        tree(connectivity_graph, constant)
    other = _labels_artifact(
        datastore,
        datastore.snapshot_cell_selection("I"),
        np.full(datastore.cells.fetch("I").size, "x"),
    )
    if datastore.snapshot_cell_selection("I") != selection:
        with pytest.raises(ValueError, match="cells of the graph"):
            tree(connectivity_graph, other)


def test_lineage_tree_refuses_unlabeled_cells_and_bad_shapes(
    datastore, connectivity_graph, leiden_clustering, monkeypatch
):
    selection = datastore.trajectory.load_lineage_tree(
        datastore.trajectory.lineage_tree(connectivity_graph, leiden_clustering)
    ).cell_selection
    labels = np.asarray(datastore.artifacts.load_values(leiden_clustering).values)
    missing = np.zeros(labels.size, dtype=bool)
    missing[0] = True
    monkeypatch.setattr(
        f"{_OPERATIONS}._load_cell_artifact_values",
        lambda root, ref: (labels, selection, missing),
    )
    with pytest.raises(ValueError, match="Every cell needs a label"):
        datastore.trajectory.lineage_tree(connectivity_graph, leiden_clustering, root=2)
    monkeypatch.setattr(
        f"{_OPERATIONS}._load_cell_artifact_values",
        lambda root, ref: (labels.reshape(-1, 1), selection, None),
    )
    with pytest.raises(ValueError, match="one label per cell"):
        datastore.trajectory.lineage_tree(connectivity_graph, leiden_clustering, root=2)


def test_lineage_tree_checks_alignment_and_memory(
    datastore, connectivity_graph, leiden_clustering, monkeypatch
):
    monkeypatch.setattr(
        datastore,
        "_coordinate_data",
        lambda coordinates, *, batch_size: ChunkedArray.from_numpy(np.zeros((3, 2))),
    )
    with pytest.raises(ValueError, match="do not align with the graph"):
        datastore.trajectory.lineage_tree(connectivity_graph, leiden_clustering, root=3)
    monkeypatch.undo()
    monkeypatch.setattr(datastore, "memoryBytes", 1024)
    with pytest.raises(MemoryError, match="lineage tree needs about"):
        datastore.trajectory.lineage_tree(connectivity_graph, leiden_clustering, root=4)


# Sink labels missing outside the sinks


def test_sink_labels_missing_outside_the_sinks_give_the_same_lineages(
    datastore,
    pseudotime_scoring,
    leiden_clustering,
    lineage_fate,
    lineage_drivers,
    lineage_curves,
    mark_hvgs,
):
    from cytearc.storage.artifact_writer import (
        finish_artifact,
        plan_artifact,
        start_artifact,
    )
    from cytearc.trajectory.artifacts import load_cell_artifact_values

    # Leiden labels kept on the cells of the sinks and missing elsewhere, the
    # labels a search for terminal states gives. Every missing row holds the
    # first sink underneath, so labels read without their mask would make each
    # of those cells a sink.
    labels, selection, missing = load_cell_artifact_values(
        datastore.zw, leiden_clustering
    )
    assert missing is None
    sink_cells = np.isin(labels, LINEAGE_SINKS)
    planned = plan_artifact(
        datastore.zw,
        scope="assay",
        assay="RNA",
        kind="cluster_labels",
        operation="import_cluster_labels",
        parameters={"labels": "Leiden clusters of the sink cells"},
        inputs={"cell_selection": selection},
        execution_options={},
    )
    group = start_artifact(datastore.zw, planned)
    values = group.create_array(
        "values", data=np.where(sink_cells, labels, LINEAGE_SINKS[0])
    )
    group.create_array("__cytearc_missing__values", data=~sink_cells)
    values.attrs["missing_mask"] = "__cytearc_missing__values"
    finish_artifact(group, planned)

    fate_ref = datastore.trajectory.fate(
        pseudotime_scoring, planned.ref, sinks=LINEAGE_SINKS
    )
    assert (
        datastore.trajectory.fate(pseudotime_scoring, planned.ref, sinks=LINEAGE_SINKS)
        == fate_ref
    )

    fate = datastore.trajectory.load_fate(fate_ref)
    expected = datastore.trajectory.load_fate(lineage_fate)
    assert fate_ref != lineage_fate
    np.testing.assert_array_equal(fate.valid, expected.valid)
    np.testing.assert_array_equal(fate.values, expected.values)
    # Only the cells labeled with the first sink are fixed at its probability one.
    np.testing.assert_array_equal(
        np.flatnonzero(fate.values[:, 0] == 1.0),
        np.flatnonzero(fate.valid & (labels == LINEAGE_SINKS[0])),
    )

    drivers = datastore.trajectory.load_drivers(
        datastore.trajectory.drivers(fate_ref, features=mark_hvgs)
    )
    expected_drivers = datastore.trajectory.load_drivers(lineage_drivers)
    assert drivers.n_cells == expected_drivers.n_cells
    pd.testing.assert_frame_equal(drivers.table, expected_drivers.table)
    curves = datastore.trajectory.load_curves(
        datastore.trajectory.curves(fate_ref, n_points=40)
    )
    expected_curves = datastore.trajectory.load_curves(lineage_curves)
    np.testing.assert_array_equal(curves.points, expected_curves.points)
    np.testing.assert_array_equal(curves.progress, expected_curves.progress)


# Read-only stores


def test_lineage_producers_refuse_read_only_stores(
    datastore, lineage_fate, mark_hvgs, connectivity_graph, leiden_clustering
):
    from cytearc.datastore.datastore import DataStore

    read_only = DataStore(datastore.zarr_loc, default_assay="RNA", zarr_mode="r")
    trajectory = read_only.trajectory
    with pytest.raises(PermissionError, match="run_lineage_marker_search"):
        trajectory.lineage_markers(lineage_fate, features=mark_hvgs, min_cells=3)
    with pytest.raises(PermissionError, match="run_lineage_marker_search"):
        trajectory.lineage_markers(
            lineage_fate, features=mark_hvgs, min_cells=3, method="any_shape"
        )
    with pytest.raises(PermissionError, match="run_lineage_driver_search"):
        trajectory.drivers(lineage_fate, features=mark_hvgs, min_cells=3)
    with pytest.raises(PermissionError, match="run_lineage_aggregation"):
        trajectory.lineage_aggregation(lineage_fate, features=mark_hvgs, n_bins=7)
    with pytest.raises(PermissionError, match="fit_lineage_curves"):
        trajectory.curves(lineage_fate, n_points=17)
    with pytest.raises(PermissionError, match="build_lineage_tree"):
        trajectory.lineage_tree(connectivity_graph, leiden_clustering, root=5)


# Loaders refuse changed records


def _missing_ref(kind: str, scope: str = "assay") -> ArtifactRef:
    return ArtifactRef(
        scope=scope,
        kind=kind,
        artifact_id=new_artifact_id(),
        assay="RNA" if scope == "assay" else None,
    )


@pytest.mark.parametrize(
    ("fixture", "loader", "kind"),
    [
        ("lineage_markers", "load_lineage_markers", "lineage_markers"),
        ("lineage_drivers", "load_drivers", "lineage_drivers"),
        ("lineage_aggregation", "load_lineage_aggregation", "lineage_aggregation"),
        ("lineage_curves", "load_curves", "lineage_curves"),
        ("lineage_tree", "load_lineage_tree", "lineage_tree"),
    ],
)
def test_loaders_refuse_wrong_types_kinds_and_missing_artifacts(
    request, datastore, fixture, loader, kind
):
    load = getattr(datastore.trajectory, loader)
    ref = request.getfixturevalue(fixture)
    with pytest.raises(TypeError, match="ref must be an ArtifactRef"):
        load("ref")
    other = "lineage_tree" if kind != "lineage_tree" else "lineage_curves"
    with pytest.raises(ValueError):
        load(_missing_ref(other))
    with pytest.raises(ValueError, match="unavailable or invalid"):
        load(_missing_ref(kind, ref.scope))


_FEATURE_LOADERS = {
    "lineage_markers": ("load_lineage_markers", LINEAGE_MARKER_PAYLOAD),
    "lineage_shape_markers": (
        "load_lineage_markers",
        LINEAGE_MARKER_SEARCHES["any_shape"].payload,
    ),
    "lineage_drivers": ("load_drivers", LINEAGE_DRIVER_PAYLOAD),
    "lineage_aggregation": ("load_lineage_aggregation", LINEAGE_AGGREGATION_PAYLOAD),
}


@pytest.mark.parametrize("fixture", sorted(_FEATURE_LOADERS))
def test_feature_loaders_refuse_changed_records(request, datastore, fixture):
    loader, payload = _FEATURE_LOADERS[fixture]
    load = getattr(datastore.trajectory, loader)
    ref = request.getfixturevalue(fixture)
    assert load(_forged(datastore, ref, payload=payload)).ref != ref

    tampered = [
        ({"operation": "other_operation"}, "unavailable or invalid"),
        (_without_input(datastore, ref, "fate"), "inputs"),
        (_with_parameters(datastore, ref, lineages=[]), "parameters do not match"),
        (
            _with_inputs(datastore, ref, ordered_feature_ids_fingerprint=7),
            "feature identities are malformed",
        ),
        (
            _with_inputs(datastore, ref, ordered_feature_ids_fingerprint="0" * 64),
            "feature ID identity has changed",
        ),
        (
            _with_inputs(datastore, ref, dataset_fingerprint="0" * 64),
            "dataset identity has changed",
        ),
        (_with_parameters(datastore, ref, lineages=[2, 99]), "lineages are not sinks"),
    ]
    for provenance, message in tampered:
        with pytest.raises(ValueError, match=message):
            load(_forged(datastore, ref, payload=payload, provenance=provenance))
    fate = datastore.trajectory.load_fate(
        ArtifactRef.from_dict(_record(datastore, ref)["inputs"]["fate"])
    )
    changed_selection = datastore.snapshot_cell_selection("I")
    if changed_selection != fate.cell_selection:
        with pytest.raises(ValueError, match="does not match its fate map"):
            load(
                _forged(
                    datastore,
                    ref,
                    payload=payload,
                    provenance=_with_inputs(
                        datastore, ref, cell_selection=changed_selection
                    ),
                )
            )
    with pytest.raises(ValueError, match="ref must be an assay-scoped"):
        load(
            ArtifactRef(scope="datastore", kind=ref.kind, artifact_id=new_artifact_id())
        )


@pytest.mark.parametrize("fixture", sorted(_FEATURE_LOADERS))
def test_feature_loaders_report_other_failures_as_they_are(
    request, datastore, fixture, monkeypatch
):
    """Only a lineage mismatch is reported as one; other errors keep their cause."""
    load = getattr(datastore.trajectory, _FEATURE_LOADERS[fixture][0])
    ref = request.getfixturevalue(fixture)

    def broken_axes(fate, lineages):
        raise ValueError("Pseudotime column 'x' must contain at least two values")

    monkeypatch.setattr(datastore, "_lineage_axes", broken_axes)

    with pytest.raises(ValueError, match="must contain at least two values") as caught:
        load(ref)
    assert "lineages are not sinks" not in str(caught.value)


@pytest.mark.parametrize(
    ("fixture", "name"),
    [
        ("lineage_markers", "r_value"),
        ("lineage_shape_markers", "log2_fold_change"),
        ("lineage_drivers", "ci_low"),
        ("lineage_aggregation", "lineage_weight"),
    ],
)
def test_feature_loaders_refuse_changed_payloads(request, datastore, fixture, name):
    loader, payload = _FEATURE_LOADERS[fixture]
    ref = request.getfixturevalue(fixture)
    values = np.asarray(artifact_group(datastore.zw, ref)[name][...]).copy()
    values[...] = np.inf
    with pytest.raises(ValueError, match="payload is invalid"):
        getattr(datastore.trajectory, loader)(
            _forged(datastore, ref, payload=payload, arrays={name: values})
        )


def test_the_marker_loader_refuses_a_record_of_the_other_method(
    datastore, lineage_markers, lineage_shape_markers
):
    methods = {
        lineage_markers: LINEAGE_MARKER_SEARCHES["correlation"],
        lineage_shape_markers: LINEAGE_MARKER_SEARCHES["any_shape"],
    }
    for ref, other in ((lineage_markers, 1), (lineage_shape_markers, 0)):
        # The record of one method over the arrays of the other.
        parameters = {
            name: value
            for name, value in _record(datastore, ref)["parameters"].items()
            if name not in methods[ref].methods
        }
        claimed = list(methods.values())[other].methods
        with pytest.raises(ValueError, match="payload is invalid"):
            datastore.trajectory.load_lineage_markers(
                _forged(
                    datastore,
                    ref,
                    payload=methods[ref].payload,
                    provenance={"parameters": {**parameters, **claimed}},
                )
            )


def test_driver_loader_recounts_its_cells(datastore, lineage_drivers):
    forged = _forged(
        datastore, lineage_drivers, payload=LINEAGE_DRIVER_PAYLOAD, attrs={"n_cells": 3}
    )
    with pytest.raises(ValueError, match="payload is invalid"):
        datastore.trajectory.load_drivers(forged)


def test_curve_loader_refuses_changed_records(datastore, lineage_curves, lineage_fate):
    load = datastore.trajectory.load_curves
    assert load(_forged(datastore, lineage_curves, payload=LINEAGE_CURVE_PAYLOAD))
    tampered = [
        ({"operation": "other_operation"}, "unavailable or invalid"),
        (_without_input(datastore, lineage_curves, "coordinates"), "inputs"),
        (_with_parameters(datastore, lineage_curves, n_points=1), "malformed"),
        (
            _with_parameters(datastore, lineage_curves, lineages=[2, 99]),
            "not sinks of the fate map",
        ),
    ]
    for provenance, message in tampered:
        with pytest.raises(ValueError, match=message):
            load(
                _forged(
                    datastore,
                    lineage_curves,
                    payload=LINEAGE_CURVE_PAYLOAD,
                    provenance=provenance,
                )
            )
    fate = datastore.trajectory.load_fate(lineage_fate)
    changed_selection = datastore.snapshot_cell_selection("I")
    if changed_selection != fate.cell_selection:
        with pytest.raises(ValueError, match="do not use their fate map's cells"):
            load(
                _forged(
                    datastore,
                    lineage_curves,
                    payload=LINEAGE_CURVE_PAYLOAD,
                    provenance=_with_inputs(
                        datastore, lineage_curves, cell_selection=changed_selection
                    ),
                )
            )
    progress = np.asarray(
        artifact_group(datastore.zw, lineage_curves)["progress"][...]
    ).copy()
    progress[0, 0] = 2.0
    with pytest.raises(ValueError, match="payload is invalid"):
        load(
            _forged(
                datastore,
                lineage_curves,
                payload=LINEAGE_CURVE_PAYLOAD,
                arrays={"progress": progress},
            )
        )


def test_curve_loader_requires_the_fate_scope(datastore, lineage_curves):
    source = artifact_group(datastore.zw, lineage_curves)
    forged = ArtifactRef(
        scope="datastore", kind="lineage_curves", artifact_id=new_artifact_id()
    )
    group = datastore.zw.create_group(artifact_path(forged))
    for name in source.array_keys():
        group.create_array(name, data=np.asarray(source[name][...]))
    group.attrs.update({**dict(source.attrs), "artifact_id": forged.artifact_id})
    with pytest.raises(ValueError, match="does not share its fate scope"):
        datastore.trajectory.load_curves(forged)


def test_tree_loader_refuses_changed_records(
    datastore, lineage_tree, leiden_clustering
):
    load = datastore.trajectory.load_lineage_tree
    assert load(_forged(datastore, lineage_tree, payload=LINEAGE_TREE_PAYLOAD))
    tampered = [
        ({"operation": "other_operation"}, "unavailable or invalid"),
        (_without_input(datastore, lineage_tree, "labels"), "inputs"),
        (_with_parameters(datastore, lineage_tree, ends="x"), "malformed"),
        (
            _with_parameters(datastore, lineage_tree, root=99),
            "root or ends are not cluster labels",
        ),
    ]
    for provenance, message in tampered:
        with pytest.raises(ValueError, match=message):
            load(
                _forged(
                    datastore,
                    lineage_tree,
                    payload=LINEAGE_TREE_PAYLOAD,
                    provenance=provenance,
                )
            )
    with pytest.raises(ValueError, match="payload is invalid"):
        load(
            _forged(
                datastore,
                lineage_tree,
                payload=LINEAGE_TREE_PAYLOAD,
                attrs={"cluster_labels": ["a"]},
            )
        )


def test_tree_loader_checks_its_coordinates_cells(datastore, lineage_tree, monkeypatch):
    recorded = ArtifactRef.from_dict(
        _record(datastore, lineage_tree)["inputs"]["cell_selection"]
    )
    # Coordinates of every cell of the tree but one. Coordinates of more
    # cells, such as the graph's for a tree of some of them, serve.
    keep = np.zeros(datastore.cells.N, dtype=bool)
    keep[_selected_indices(datastore, recorded)[1:]] = True
    fewer = _subset_selection(datastore, "tree_loader_test_cells", keep)

    class _Lineage:
        cell_selection = fewer

    monkeypatch.setattr(
        f"{_OPERATIONS}.resolve_coordinate_inputs", lambda root, ref: _Lineage()
    )
    with pytest.raises(ValueError, match="coordinates do not hold its cells"):
        datastore.trajectory.load_lineage_tree(lineage_tree)
