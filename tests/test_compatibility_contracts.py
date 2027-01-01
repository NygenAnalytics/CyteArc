from cytearc.datastore.namespaces import MappingAccessor
import inspect
from dataclasses import fields
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import cytearc
import cytearc.datastore.summary as datastore_summary
import cytearc.features as feature_algorithms
import cytearc.mapping as mapping
import cytearc.regulons as regulons
import cytearc.trajectory as trajectory


_EXPECTED_TRAJECTORY_EXPORTS = (
    "ClusterTree",
    "CurveProjection",
    "FateMappingResult",
    "LineageAggregationResult",
    "LineageCurvesResult",
    "LineageDriverResult",
    "LineageMarkerResult",
    "LineageMembershipResult",
    "LineageTreeResult",
    "PotencyResult",
    "PseudotimeAggregationResult",
    "PseudotimeConvergenceError",
    "PseudotimeMarkerResult",
    "PseudotimeScoreResult",
    "SourceSinkLabelsError",
    "TrajectoryStatesResult",
    "aggregate_feature_profiles",
    "build_cluster_tree",
    "compute_fate_probabilities",
    "compute_pseudotime",
    "make_source_sink_vector",
    "pba_potential",
    "random_walk_laplacian_transpose",
    "select_pseudotime_component",
    "scatter_feature_clusters",
    "truncated_pba_potential",
    "validate_source_sink_labels",
    "validate_source_sink_vector",
    "validate_pseudotime_regressor",
)

_EXPECTED_REGULON_EXPORTS = (
    "GeneProgramParameters",
    "GrnParameters",
    "GrnResult",
    "IndexedFasta",
    "ModuleParameters",
    "Motif",
    "PruningParameters",
    "RankingDatabase",
    "binding_cistromes",
    "cistromes_from_motifs",
    "closest_programs",
    "coexpression_links",
    "compute_aucell",
    "connection_specificity",
    "gc_content",
    "gene_programs",
    "infer_grn",
    "link_regions_to_genes",
    "match_motifs",
    "modules_from_adjacencies",
    "motif_annotations",
    "program_regulators",
    "program_scores",
    "prune_modules",
    "rank_genes_by_motifs",
    "read_gene_annotation",
    "read_jaspar_motifs",
    "read_meme_motifs",
    "read_motif_annotations",
    "read_peak_file",
    "region_gene_links",
    "regulon_modules",
    "regulon_specificity",
    "regulons_from_motifs",
    "set_overlaps",
)

_EXPECTED_RESULT_FIELDS = {
    datastore_summary.ResourceSummary: (
        "memory_bytes",
        "workers",
        "storage_profile",
    ),
    datastore_summary.ArtifactSummary: (
        "ref",
        "operation",
        "complete",
    ),
    datastore_summary.AssaySummary: (
        "name",
        "assay_type",
        "normalized_values",
        "total_features",
        "active_features",
        "feature_columns",
        "dataset_fingerprint",
        "artifacts",
    ),
    datastore_summary.DataStoreSummary: (
        "zarr_mode",
        "workspace",
        "default_assay",
        "cytearc_version",
        "resources",
        "total_cells",
        "active_cells",
        "cell_columns",
        "assays",
        "artifacts",
        "pipeline_run_counts",
        "labeled_pipeline_runs",
    ),
    feature_algorithms.EnrichmentResult: (
        "data",
        "source_names",
        "source_sizes",
        "cell_index",
        "artifact",
        "storage_path",
        "assay",
        "cell_selection",
        "feature_selection",
        "method",
        "deviations",
    ),
    mapping.MappingResult: (
        "ref",
        "n_cells",
        "correction_method",
        "diagnostics",
        "reference",
        "indices",
        "distances",
        "uninformative",
    ),
    trajectory.FateMappingResult: (
        "ref",
        "graph",
        "pseudotime",
        "sink_labels_artifact",
        "cell_selection",
        "sink_labels",
        "values",
        "valid",
        "direction",
    ),
    trajectory.PseudotimeScoreResult: (
        "ref",
        "graph",
        "cell_selection",
        "values",
        "valid",
        "component",
        "component_sizes",
    ),
    trajectory.PotencyResult: (
        "ref",
        "cell_selection",
        "graph",
        "measure",
        "smoothing",
        "species",
        "network",
        "genes_matched",
        "genes_used",
        "edges_used",
        "matched_by",
        "differentiation",
        "potency",
        "signaling_entropy",
        "ccat",
    ),
    trajectory.PseudotimeMarkerResult: (
        "ref",
        "table",
        "assay",
        "cell_selection",
        "feature_selection",
        "pseudotime",
        "method",
    ),
    trajectory.PseudotimeAggregationResult: (
        "ref",
        "data",
        "feature_indices",
        "feature_clusters",
        "assay",
        "cell_selection",
        "feature_selection",
        "pseudotime",
        "table",
    ),
    trajectory.LineageMarkerResult: (
        "ref",
        "table",
        "assay",
        "lineages",
        "effective_cells",
        "cell_selection",
        "feature_selection",
        "fate",
        "method",
    ),
    trajectory.LineageDriverResult: (
        "ref",
        "table",
        "assay",
        "lineages",
        "n_cells",
        "cell_selection",
        "driver_cells",
        "feature_selection",
        "fate",
    ),
    trajectory.LineageAggregationResult: (
        "ref",
        "data",
        "feature_indices",
        "feature_clusters",
        "feature_names",
        "feature_ids",
        "lineages",
        "bin_pseudotime",
        "lineage_weight",
        "assay",
        "cell_selection",
        "feature_selection",
        "fate",
        "table",
    ),
    trajectory.CurveProjection: (
        "lineages",
        "progress",
        "pseudotime",
        "distance",
    ),
    trajectory.LineageCurvesResult: (
        "ref",
        "fate",
        "coordinates",
        "cell_selection",
        "lineages",
        "points",
        "curve_pseudotime",
        "progress",
        "distance",
        "weights",
        "valid",
    ),
    trajectory.ClusterTree: (
        "clusters",
        "sizes",
        "means",
        "edges",
        "root",
        "ends",
        "leaves",
        "lineages",
    ),
    trajectory.LineageTreeResult: (
        "ref",
        "labels",
        "coordinates",
        "cell_selection",
        "clusters",
        "sizes",
        "means",
        "edges",
        "root",
        "ends",
        "leaves",
        "lineages",
    ),
    trajectory.LineageMembershipResult: (
        "ref",
        "curves",
        "cell_selection",
        "lineages",
        "labels",
        "members",
        "valid",
        "distance_limits",
        "branch_points",
        "trunk_probabilities",
    ),
    trajectory.TrajectoryStatesResult: (
        "ref",
        "graph",
        "direction",
        "cell_selection",
        "labels_artifact",
        "names",
        "labels",
        "memberships",
        "valid",
        "coarse_transitions",
        "table",
        "eigenvalues",
        "crispness",
    ),
}


def test_result_facades_and_constructor_fields_are_stable():
    assert cytearc.DataStoreSummary is datastore_summary.DataStoreSummary
    assert cytearc.EnrichmentResult is feature_algorithms.EnrichmentResult
    assert cytearc.MappingResult is mapping.MappingResult
    assert tuple(trajectory.__all__) == _EXPECTED_TRAJECTORY_EXPORTS
    assert tuple(regulons.__all__) == _EXPECTED_REGULON_EXPORTS
    for name in (
        "FateMappingResult",
        "PseudotimeAggregationResult",
        "PseudotimeMarkerResult",
        "PseudotimeScoreResult",
    ):
        assert getattr(cytearc, name) is getattr(trajectory, name)

    for result_class, expected_fields in _EXPECTED_RESULT_FIELDS.items():
        assert tuple(field.name for field in fields(result_class)) == expected_fields
        assert tuple(inspect.signature(result_class).parameters) == expected_fields
        assert result_class.__dataclass_params__.frozen

    mapping_parameters = inspect.signature(mapping.MappingResult).parameters
    for name in (
        "indices",
        "distances",
        "uninformative",
    ):
        assert mapping_parameters[name].default is None
    assert mapping_parameters["reference"].default is inspect.Parameter.empty
    for aggregation in (
        trajectory.PseudotimeAggregationResult,
        trajectory.LineageAggregationResult,
    ):
        assert inspect.signature(aggregation).parameters["table"].default is None


def test_result_records_accept_valid_inputs_and_attach_identity_once():
    feature_selection = cytearc.ArtifactRef(
        scope="assay",
        assay="RNA",
        kind="feature_selection",
        artifact_id="f" * 64,
    )
    graph = cytearc.ArtifactRef(
        scope="assay",
        assay="RNA",
        kind="connectivity_map",
        artifact_id="c" * 64,
    )
    enrichment = cytearc.ArtifactRef(
        scope="assay",
        assay="RNA",
        kind="enrichment_scores",
        artifact_id="e" * 64,
    )
    cell_selection = cytearc.ArtifactRef(
        scope="datastore",
        assay=None,
        kind="cell_selection",
        artifact_id="d" * 64,
    )
    pseudotime = cytearc.ArtifactRef(
        scope="assay",
        assay="RNA",
        kind="pseudotime",
        artifact_id="b" * 64,
    )
    sink_labels = cytearc.ArtifactRef(
        scope="assay",
        assay="RNA",
        kind="cluster_labels",
        artifact_id="9" * 64,
    )
    records = (
        feature_algorithms.EnrichmentResult(
            SimpleNamespace(shape=(2, 1)),
            np.array(["set"]),
            np.array([2]),
            np.array([0, 1]),
            enrichment,
            "_artifacts/assays/RNA/enrichment_scores/result",
            "RNA",
            cell_selection,
            feature_selection,
            "waggr",
        ),
        mapping.MappingResult(
            cytearc.ArtifactRef(
                scope="assay",
                assay="RNA",
                kind="projection",
                artifact_id="a" * 64,
            ),
            2,
            "none",
            {},
            SimpleNamespace(),
        ),
        trajectory.FateMappingResult(
            cytearc.ArtifactRef(
                scope="assay",
                assay="RNA",
                kind="fate_map",
                artifact_id="8" * 64,
            ),
            graph,
            pseudotime,
            sink_labels,
            cell_selection,
            ("A", "B"),
            np.array([[0.25, 0.75], [1.0, 0.0]]),
            np.array([True, True]),
        ),
        trajectory.PseudotimeScoreResult(
            pseudotime,
            graph,
            cell_selection,
            np.array([0.0, 1.0]),
            np.array([True, True]),
            np.array([0, 0]),
            (2,),
        ),
        trajectory.PseudotimeMarkerResult(
            cytearc.ArtifactRef(
                scope="assay",
                assay="RNA",
                kind="pseudotime_markers",
                artifact_id="7" * 64,
            ),
            pd.DataFrame(
                {
                    "feature_index": [0],
                    "feature_name": ["gene"],
                    "r_value": [1.0],
                    "p_value": [0.0],
                }
            ),
            "RNA",
            cell_selection,
            feature_selection,
            pseudotime,
        ),
        trajectory.PseudotimeAggregationResult(
            cytearc.ArtifactRef(
                scope="assay",
                assay="RNA",
                kind="pseudotime_aggregation",
                artifact_id="6" * 64,
            ),
            SimpleNamespace(shape=(2, 3)),
            np.array([0, 1]),
            np.array([0, 1]),
            "RNA",
            cell_selection,
            feature_selection,
            pseudotime,
        ),
    )

    # Every record above was accepted; test_result_facades_and_constructor_
    # fields_are_stable pins that their fields are frozen.
    aggregation = records[-1]
    assert isinstance(aggregation, trajectory.PseudotimeAggregationResult)
    assert not hasattr(aggregation, "__dict__")
    aggregation._attach_feature_identity(
        np.array(["g0", "g1"]),
        np.array(["id0", "id1"]),
    )
    with pytest.raises(RuntimeError, match="already attached"):
        aggregation._attach_feature_identity(
            np.array(["g0", "g1"]),
            np.array(["id0", "id1"]),
        )


def test_pseudotime_result_shape_validation_is_stable():
    feature_selection = cytearc.ArtifactRef(
        scope="assay",
        assay="RNA",
        kind="feature_selection",
        artifact_id="f" * 64,
    )
    graph = cytearc.ArtifactRef(
        scope="assay",
        assay="RNA",
        kind="connectivity_map",
        artifact_id="c" * 64,
    )
    cell_selection = cytearc.ArtifactRef(
        scope="datastore",
        assay=None,
        kind="cell_selection",
        artifact_id="d" * 64,
    )
    pseudotime = cytearc.ArtifactRef(
        scope="assay",
        assay="RNA",
        kind="pseudotime",
        artifact_id="b" * 64,
    )
    sink_labels = cytearc.ArtifactRef(
        scope="assay",
        assay="RNA",
        kind="cluster_labels",
        artifact_id="9" * 64,
    )
    with pytest.raises(ValueError, match="rows must align"):
        trajectory.FateMappingResult(
            cytearc.ArtifactRef(
                scope="assay",
                assay="RNA",
                kind="fate_map",
                artifact_id="8" * 64,
            ),
            graph,
            pseudotime,
            sink_labels,
            cell_selection,
            ("A", "B"),
            np.array([[0.25, 0.75], [1.0, 0.0]]),
            np.array([True]),
        )

    with pytest.raises(ValueError, match="same shape"):
        trajectory.PseudotimeScoreResult(
            pseudotime,
            graph,
            cell_selection,
            np.array([0.0, 1.0]),
            np.array([True]),
            np.array([0, 0]),
            (2,),
        )

    with pytest.raises(ValueError, match="missing columns"):
        trajectory.PseudotimeMarkerResult(
            cytearc.ArtifactRef(
                scope="assay",
                assay="RNA",
                kind="pseudotime_markers",
                artifact_id="7" * 64,
            ),
            pd.DataFrame({"feature_index": [0]}),
            "RNA",
            cell_selection,
            feature_selection,
            pseudotime,
        )

    with pytest.raises(ValueError, match="Feature clusters"):
        trajectory.PseudotimeAggregationResult(
            cytearc.ArtifactRef(
                scope="assay",
                assay="RNA",
                kind="pseudotime_aggregation",
                artifact_id="6" * 64,
            ),
            SimpleNamespace(shape=(2, 3)),
            np.array([0, 1]),
            np.array([0]),
            "RNA",
            cell_selection,
            feature_selection,
            pseudotime,
        )


def test_mapping_execution_contract_is_query_owned():
    signature = inspect.signature(MappingAccessor.run)
    assert tuple(signature.parameters) == (
        "self",
        "reference",
        "cell_selection",
        "query_assay",
        "save_k",
        "missing_feature_policy",
        "feature_key",
        "query_batches",
        "invalidate_cache",
    )
    params = signature.parameters
    assert params["query_assay"].default is None
    assert params["save_k"].default == 3
    assert params["missing_feature_policy"].default == "reference_mean"
    assert params["feature_key"].default == "ids"
    assert params["feature_key"].kind is inspect.Parameter.KEYWORD_ONLY
    assert params["query_batches"].default is None
    assert params["invalidate_cache"].default is False
    # pandas 2 stringifies as pandas.core.frame.DataFrame; pandas 3 as pandas.DataFrame.
    assert "DataFrame | None" in str(params["query_batches"].annotation)
    return_annotation = signature.return_annotation
    assert getattr(return_annotation, "__name__", str(return_annotation)).endswith(
        "ArtifactRef"
    )
    with pytest.raises(TypeError, match="unexpected keyword argument 'target_assay'"):
        cytearc.DataStore._mapping_run(
            object(),
            object(),
            "legacy",
            target_assay=object(),
        )


def test_retired_unified_mapping_contract_is_absent():
    for name in (
        "_load_unified_layout_data",
        "load_unified_graph",
        "run_unified_tsne",
        "run_unified_umap",
    ):
        assert not hasattr(cytearc.DataStore, name)
