from dataclasses import fields
from importlib.util import find_spec
from inspect import signature

from cytearc.datastore.namespaces import (
    ClustersAccessor,
    EmbeddingsAccessor,
    IntegrationAccessor,
    TrajectoryAccessor,
)
from cytearc.datastore.datastore import DataStore
from cytearc.embeddings.sgtsne import run_sgtsne
from cytearc.trajectory import (
    build_cluster_tree,
    compute_fate_probabilities,
    compute_pseudotime,
)
from cytearc.trajectory.feature_dynamics import validate_pseudotime_regressor
from cytearc.trajectory.results import (
    FateMappingResult,
    PseudotimeAggregationResult,
    PseudotimeMarkerResult,
    PseudotimeScoreResult,
)
from tests.signature_contracts import signature_digest


def test_embedding_and_trajectory_entry_point_signatures_are_stable() -> None:
    # build_cluster_tree(coordinates, labels, *, root=None, ends=None) and
    # trajectory.curves_in_layout(curves, layout, *, lineages=None, df=None)
    # joined the entry points, then trajectory.lineage_membership(curves, *,
    # band=0.5, distance_score=5.0, n_bins=10, invalidate_cache=False), its
    # loader, and trajectory.branch_cells(membership, lineages, *,
    # window=0.2, invalidate_cache=False), and compute_pseudotime(graph, *, ...)
    # with the keywords and defaults of trajectory.pseudotime, and
    # compute_fate_probabilities(graph, *, pseudotime, sink_labels, sinks,
    # beta=10.0, solver_tol=1e-6, max_iterations=1000).
    methods = {
        "branch_cells": TrajectoryAccessor.branch_cells,
        "build_cluster_tree": build_cluster_tree,
        "compute_fate_probabilities": compute_fate_probabilities,
        "compute_pseudotime": compute_pseudotime,
        "curves_in_layout": TrajectoryAccessor.curves_in_layout,
        "lineage_membership": TrajectoryAccessor.lineage_membership,
        "load_lineage_membership": TrajectoryAccessor.load_lineage_membership,
        "run_sgtsne": run_sgtsne,
        "validate_pseudotime_regressor": validate_pseudotime_regressor,
    }
    assert signature_digest(methods) == (
        "c79d70817b4391fee6ef660b10ef02a6a9cb3f167bb1c2b3217c43115d392d7c"
    )


def test_trajectory_results_describe_artifacts_not_metadata_columns() -> None:
    assert [field.name for field in fields(PseudotimeScoreResult)] == [
        "ref",
        "graph",
        "cell_selection",
        "values",
        "valid",
        "component",
        "component_sizes",
    ]
    assert [field.name for field in fields(FateMappingResult)] == [
        "ref",
        "graph",
        "pseudotime",
        "sink_labels_artifact",
        "cell_selection",
        "sink_labels",
        "values",
        "valid",
        "direction",
    ]
    assert [field.name for field in fields(PseudotimeMarkerResult)] == [
        "ref",
        "table",
        "assay",
        "cell_selection",
        "feature_selection",
        "pseudotime",
        "method",
    ]
    assert [field.name for field in fields(PseudotimeAggregationResult)] == [
        "ref",
        "data",
        "feature_indices",
        "feature_clusters",
        "assay",
        "cell_selection",
        "feature_selection",
        "pseudotime",
        "table",
    ]


def test_artifact_only_producers_drop_metadata_output_arguments() -> None:
    forbidden = {
        "cell_key",
        "output_assay",
        "label",
        "cluster_key",
        "cluster_label",
        "new_col_name",
        "pseudotime_key",
        "sink_key",
    }
    producers = (
        EmbeddingsAccessor.umap,
        EmbeddingsAccessor.tsne,
        ClustersAccessor.leiden,
        ClustersAccessor.paris,
        ClustersAccessor.membership_strength,
        ClustersAccessor.relabel_by_overlap,
        TrajectoryAccessor.pseudotime,
        TrajectoryAccessor.fate,
        TrajectoryAccessor.markers,
        TrajectoryAccessor.aggregation,
    )
    for producer in producers:
        assert forbidden.isdisjoint(signature(producer).parameters)


def test_trajectory_loaders_are_explicit_public_datastore_methods() -> None:
    for method in (
        ClustersAccessor.load_paris,
        TrajectoryAccessor.load_pseudotime,
        TrajectoryAccessor.load_fate,
        TrajectoryAccessor.load_markers,
        TrajectoryAccessor.load_aggregation,
    ):
        parameters = signature(method).parameters
        assert tuple(parameters) == ("self", "ref")


def test_run_consumers_take_explicit_artifacts() -> None:
    silhouette = signature(IntegrationAccessor.compute_graph_silhouette).parameters
    assert tuple(silhouette) == (
        "self",
        "neighbors",
        "clusters",
        "random_seed",
        "sample_size",
    )
    assert "run" in signature(DataStore.to_anndata).parameters


def test_moved_symbols_are_absent_from_old_hybrid_modules() -> None:
    from cytearc.datastore import datastore, graph_datastore
    from cytearc.features import markers

    assert find_spec("cytearc.knn_utils") is None
    retired = {
        markers: {"knn_clustering"},
        datastore: {
            "_scatter_feature_clusters",
            "_validated_pseudotime_regressor",
        },
        graph_datastore: {
            "_make_source_sink_vector",
            "_random_walk_laplacian_transpose",
            "_select_pseudotime_component",
            "_truncated_pba_potential",
            "_validate_source_sink_labels",
            "_validate_source_sink_vector",
        },
    }
    for module, names in retired.items():
        assert names.isdisjoint(vars(module))
