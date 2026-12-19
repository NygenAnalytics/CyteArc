from typing import TYPE_CHECKING

from .._facade import lazy_facade as _lazy_facade

if TYPE_CHECKING:
    from .errors import (
        PseudotimeConvergenceError as PseudotimeConvergenceError,
        SourceSinkLabelsError as SourceSinkLabelsError,
    )
    from .feature_dynamics import (
        aggregate_feature_profiles as aggregate_feature_profiles,
        scatter_feature_clusters as scatter_feature_clusters,
        validate_pseudotime_regressor as validate_pseudotime_regressor,
    )
    from .fate import compute_fate_probabilities as compute_fate_probabilities
    from .lineage_tree import build_cluster_tree as build_cluster_tree
    from .pseudotime import (
        compute_pseudotime as compute_pseudotime,
        make_source_sink_vector as make_source_sink_vector,
        pba_potential as pba_potential,
        random_walk_laplacian_transpose as random_walk_laplacian_transpose,
        select_pseudotime_component as select_pseudotime_component,
        truncated_pba_potential as truncated_pba_potential,
        validate_source_sink_labels as validate_source_sink_labels,
        validate_source_sink_vector as validate_source_sink_vector,
    )
    from .results import (
        ClusterTree as ClusterTree,
        CurveProjection as CurveProjection,
        FateMappingResult as FateMappingResult,
        LineageAggregationResult as LineageAggregationResult,
        LineageCurvesResult as LineageCurvesResult,
        LineageDriverResult as LineageDriverResult,
        LineageMarkerResult as LineageMarkerResult,
        LineageMembershipResult as LineageMembershipResult,
        LineageTreeResult as LineageTreeResult,
        PotencyResult as PotencyResult,
        PseudotimeAggregationResult as PseudotimeAggregationResult,
        PseudotimeMarkerResult as PseudotimeMarkerResult,
        PseudotimeScoreResult as PseudotimeScoreResult,
        TrajectoryStatesResult as TrajectoryStatesResult,
    )

__all__ = [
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
]

__getattr__, __dir__ = _lazy_facade(
    __name__,
    {
        "aggregate_feature_profiles": ".feature_dynamics",
        "build_cluster_tree": ".lineage_tree",
        "compute_fate_probabilities": ".fate",
        "compute_pseudotime": ".pseudotime",
        "make_source_sink_vector": ".pseudotime",
        "pba_potential": ".pseudotime",
        "random_walk_laplacian_transpose": ".pseudotime",
        "select_pseudotime_component": ".pseudotime",
        "scatter_feature_clusters": ".feature_dynamics",
        "truncated_pba_potential": ".pseudotime",
        "validate_source_sink_labels": ".pseudotime",
        "validate_source_sink_vector": ".pseudotime",
        "validate_pseudotime_regressor": ".feature_dynamics",
        "ClusterTree": ".results",
        "CurveProjection": ".results",
        "FateMappingResult": ".results",
        "LineageAggregationResult": ".results",
        "LineageCurvesResult": ".results",
        "LineageDriverResult": ".results",
        "LineageMarkerResult": ".results",
        "LineageMembershipResult": ".results",
        "LineageTreeResult": ".results",
        "PotencyResult": ".results",
        "PseudotimeAggregationResult": ".results",
        "PseudotimeMarkerResult": ".results",
        "PseudotimeScoreResult": ".results",
        "TrajectoryStatesResult": ".results",
        "PseudotimeConvergenceError": ".errors",
        "SourceSinkLabelsError": ".errors",
    },
)
