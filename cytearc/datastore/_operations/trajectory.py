import os
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from functools import partial
from typing import TYPE_CHECKING, Any, Literal, Self, cast

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix, csr_matrix

from ...assay import Assay, RNAassay
from ...assay.hvg_statistics import cell_totals
from ...assay.normalization import (
    feature_value_blocks,
    reject_unknown_normalization_params,
    resolve_normalization_params,
)
from ...features.gene_reference import prefix_species, species_registry
from ...features.values import (
    ResolvedFeature,
    iter_normalized_feature_blocks,
    resolve_feature_batch,
)
from ...graph.feature_projection import (
    NATIVE_COORDINATE_KINDS,
    graph_cell_selection,
    resolve_coordinate_inputs,
    resolve_graph_source_assay,
    resolve_native_graph_inputs,
)
from ...graph.kinds import require_graph_kind
from ...neighbors.graph import GraphLoadMemory
from ...matrix import ChunkedArray
from ...metadata.alignment import (
    align_to_cell_ids,
    cell_id_alignment_bytes,
    keyed_values_remedy,
    require_keyed,
)
from ...metadata.membership import (
    leave_out_unmeasured_features,
    require_measured_features,
)
from ...metadata.rows import (
    fingerprint_stored_rows,
    read_array_rows_chunkwise,
    read_metadata_missing_rows_chunkwise,
    read_metadata_rows_chunkwise,
    text_read_bytes,
    text_width,
)
from ...metadata.arguments import (
    FateMappingArguments,
    LineageAggregationArguments,
    LineageCurveArguments,
    LineageDriverArguments,
    LineageMarkerArguments,
    LineageMembershipArguments,
    LineageTreeArguments,
    PotencyArguments,
    PseudotimeAggregationArguments,
    PseudotimeMarkerArguments,
    PseudotimeScoringArguments,
    TrajectoryStatesArguments,
)
from ...metadata.artifacts import (
    cell_data_write_bytes,
    plan_cell_data_artifact,
    write_cell_data_artifact,
)
from ...metadata.selection import (
    FeatureRef,
    NormalizationSpec,
    cell_selection_indices,
    cell_value_spec,
    resolve_cell_aligned_artifact,
)
from ...storage.diagnostics import DiagnosticRule, warn_diagnostics
from ...storage.validation_scope import validation_scoped
from ...storage.artifact_writer import (
    ArrayRequirement,
    AttributeRequirement,
    artifact_transaction,
    plan_artifact,
    reused_artifact_group,
)
from ...storage.artifacts import (
    ArtifactRef,
    artifact_group,
    callable_identity,
    fingerprint_array,
    is_fingerprint,
    fingerprint_stored_arrays,
    fingerprint_stored_strings,
    inspect_artifact,
    parse_artifact_ref,
)
from ...storage.copy import copy_metadata_array
from ...storage.feature_selection import read_feature_selection_indices
from ...storage.types import as_zarr_array, as_zarr_group
from ...storage.selections import (
    read_stored_selection_indices,
    resolve_metadata_snapshot,
    validate_stored_selection_integrity,
)
from ...storage.arrays import create_zarr_dataset
from ...trajectory.feature_dynamics import (
    nearest_feature_profiles_bytes as _nearest_feature_profiles_bytes_impl,
    scatter_feature_clusters as _scatter_feature_clusters_impl,
    validate_pseudotime_regressor,
)
from ...trajectory.feature_modules import (
    distinct_modules_bytes as _distinct_modules_bytes_impl,
)
from ...trajectory.feature_changes import (
    MIN_PROFILE_BINS,
    require_profile_bins as _require_profile_bins_impl,
)
from ...trajectory.lineage_changes import (
    LineageNoise,
    LineageWeights,
    lineage_noise_bytes as _lineage_noise_bytes_impl,
    lineage_profile_changes as _lineage_profile_changes_impl,
    lineage_weights as _lineage_weights_impl,
    stream_lineage_noise as _stream_lineage_noise_impl,
)
from ...trajectory.parameters import (
    FATE_PARAMETERS as _FATE_PARAMETERS,
    aggregation_module_settings as _aggregation_module_settings,
    pseudotime_parameter_names as _pseudotime_parameter_names,
    require_exact_record_keys as _require_exact_record_keys,
    resolve_aggregation_ann_params,
    resolve_pseudotime_parameters as _resolve_pseudotime_parameters,
    validate_fate_parameters as _validate_fate_parameters,
    validate_pseudotime_parameters as _validate_pseudotime_parameters,
)
from ...trajectory.artifacts import (
    AGGREGATION_INPUTS as _AGGREGATION_INPUTS,
    CHANGE_STATISTICS as _CHANGE_STATISTICS,
    FATE_DIRECTION_INPUTS as _FATE_DIRECTION_INPUTS,
    FATE_INPUTS as _FATE_INPUTS,
    LINEAGE_AGGREGATION_INPUTS as _LINEAGE_AGGREGATION_INPUTS,
    LINEAGE_CURVE_INPUTS as _LINEAGE_CURVE_INPUTS,
    LINEAGE_CURVE_PAYLOAD as _LINEAGE_CURVE_PAYLOAD,
    LINEAGE_DRIVER_INPUTS as _LINEAGE_DRIVER_INPUTS,
    LINEAGE_DRIVER_METHODS as _LINEAGE_DRIVER_METHODS,
    LINEAGE_DRIVER_PAYLOAD as _LINEAGE_DRIVER_PAYLOAD,
    LINEAGE_MARKER_INPUTS as _LINEAGE_MARKER_INPUTS,
    LINEAGE_MARKER_SEARCHES as _LINEAGE_MARKER_SEARCHES,
    LINEAGE_MEMBERSHIP_INPUTS as _LINEAGE_MEMBERSHIP_INPUTS,
    LINEAGE_MEMBERSHIP_PAYLOAD as _LINEAGE_MEMBERSHIP_PAYLOAD,
    LINEAGE_TREE_INPUTS as _LINEAGE_TREE_INPUTS,
    LINEAGE_TREE_PAYLOAD as _LINEAGE_TREE_PAYLOAD,
    MARKER_INPUTS as _MARKER_INPUTS,
    MARKER_SEARCHES as _MARKER_SEARCHES,
    PSEUDOTIME_INPUTS as _PSEUDOTIME_INPUTS,
    STATES_INPUTS as _STATES_INPUTS,
    STATES_LABELS_MISSING as _STATES_LABELS_MISSING,
    STATES_OPTIONAL_INPUTS as _STATES_OPTIONAL_INPUTS,
    STATES_OPTIONAL_PARAMETERS as _STATES_OPTIONAL_PARAMETERS,
    STATES_PARAMETERS as _STATES_PARAMETERS,
    aggregation_check_bytes as _aggregation_check_bytes_impl,
    aggregation_load_bytes as _aggregation_load_bytes_impl,
    aggregation_payload as _aggregation_payload,
    aggregation_payload_is_valid as _aggregation_payload_is_valid,
    aggregation_table_bytes as _aggregation_table_bytes_impl,
    diffusion_payload_is_valid as _diffusion_payload_is_valid,
    diffusion_write_bytes as _diffusion_write_bytes_impl,
    load_diffusion_payload,
    write_diffusion_payload,
    fate_payload_is_valid as _fate_payload_is_valid,
    listed_labels as _listed_labels,
    listed_labels_bytes,
    lineage_aggregation_check_bytes as _lineage_aggregation_check_bytes_impl,
    lineage_aggregation_load_bytes as _lineage_aggregation_load_bytes_impl,
    lineage_aggregation_payload as _lineage_aggregation_payload,
    lineage_aggregation_payload_is_valid as _lineage_aggregation_payload_is_valid,
    lineage_aggregation_table_bytes as _lineage_aggregation_table_bytes_impl,
    lineage_curve_payload_is_valid as _lineage_curve_payload_is_valid,
    lineage_driver_payload_is_valid as _lineage_driver_payload_is_valid,
    lineage_marker_payload_is_valid as _lineage_marker_payload_is_valid,
    lineage_membership_payload_is_valid as _lineage_membership_payload_is_valid,
    lineage_statistics_check_bytes as _lineage_statistics_check_bytes_impl,
    lineage_statistics_load_bytes as _lineage_statistics_load_bytes_impl,
    lineage_tree_payload_is_valid as _lineage_tree_payload_is_valid,
    load_cell_artifact_values as _load_cell_artifact_values,
    marker_check_bytes as _marker_check_bytes_impl,
    marker_load_bytes as _marker_load_bytes_impl,
    marker_payload_is_valid as _marker_payload_is_valid,
    marker_search as _marker_search,
    pseudotime_payload_is_valid as _pseudotime_payload_is_valid,
    recorded_marker_method as _recorded_marker_method,
    selection_size as _selection_size,
    states_payload_is_valid as _states_payload_is_valid,
    stored_states_bytes as _stored_states_bytes_impl,
    stored_profile_sizes as _stored_profile_sizes_impl,
    true_array_indices as _true_array_indices,
    validate_aggregation_parameters as _validate_aggregation_parameters,
    validate_lineage_aggregation_parameters as _validate_lineage_aggregation_parameters,
    validate_lineage_curve_parameters as _validate_lineage_curve_parameters,
    validate_lineage_driver_parameters as _validate_lineage_driver_parameters,
    validate_lineage_marker_parameters as _validate_lineage_marker_parameters,
    validate_lineage_membership_parameters as _validate_lineage_membership_parameters,
    validate_lineage_tree_parameters as _validate_lineage_tree_parameters,
    validate_marker_parameters as _validate_marker_parameters,
    validate_resolved_ann_parameters as _validate_resolved_ann_parameters,
    validate_states_parameters as _validate_states_parameters,
)
from ...trajectory.curves import (
    CURVE_FIT_BINS,
    CURVE_SPLINE_BASIS,
    fit_lineage_curves as _fit_lineage_curves_impl,
    layout_rows as _layout_rows_impl,
    lineage_ranks as _lineage_ranks_impl,
    project_onto_curve as _project_onto_curve_impl,
    projection_scratch_bytes,
    smooth_against_progress as _smooth_against_progress_impl,
)
from ...trajectory.fate import (
    cells_by_score as _cells_by_score_impl,
    choose_mapped_cells as _choose_mapped_cells_impl,
    direction_scores as _direction_scores_impl,
    fate_map_cells as _fate_map_cells_impl,
    fate_mapping_bytes as _fate_mapping_bytes_impl,
    graph_of_components as _graph_of_components_impl,
    mapped_cells_graph as _mapped_cells_graph_impl,
    sink_groups as _sink_groups_impl,
    solve_fates as _solve_fates_impl,
)
from ...trajectory.lineage_tree import (
    cluster_codes as _cluster_codes_impl,
    cluster_distances as _cluster_distances_impl,
    cluster_moments as _cluster_moments_impl,
    labeled_tree as _labeled_tree_impl,
    spanning_tree as _spanning_tree_impl,
    tree_ends as _tree_ends_impl,
)
from ...trajectory.lineages import (
    LINEAGE_OK,
    LINEAGE_SCRATCH_ITEMSIZE,
    adjust_lineage_p_values as _adjust_lineage_p_values_impl,
    bin_operator_bytes as _bin_operator_bytes_impl,
    bin_smoothing_matrix as _bin_smoothing_matrix_impl,
    equal_mass_bin_operator as _equal_mass_bin_operator_impl,
    finalize_lineage_profiles as _finalize_lineage_profiles_impl,
    fisher_z_statistics as _fisher_z_statistics_impl,
    kish_effective_sizes as _kish_effective_sizes_impl,
    kish_p_values as _kish_p_values_impl,
    select_lineages as _select_lineages_impl,
    stream_lineage_profiles as _stream_lineage_profiles_impl,
    stream_weighted_correlations as _stream_weighted_correlations_impl,
)
from ...storage.selections import resolve_generated_selection_artifact
from ..trajectory_plan import TrajectoryPlan
from ...trajectory.membership import (
    branch_points as _branch_points_impl,
    branch_window as _branch_window_impl,
    distance_limits as _distance_limits_impl,
    lineage_members as _lineage_members_impl,
    membership_bytes as _membership_bytes_impl,
    membership_load_bytes as _membership_load_bytes_impl,
    membership_labels as _membership_labels_impl,
    trunk_probabilities as _trunk_probabilities_impl,
)
from ...trajectory.potency import (
    MAX_SMOOTHING as _MAX_SMOOTHING,
    MEASURES as _POTENCY_MEASURES,
    MIN_NETWORK_GENES as _MIN_NETWORK_GENES,
    MatchedNetwork,
    match_network as _match_network_impl,
    network_features as _network_features_impl,
    network_scores as _network_scores_impl,
    read_network as _read_network_impl,
    smooth_on_graph as _smooth_on_graph_impl,
    smoothing_bytes as _smoothing_bytes_impl,
    unit_ranks as _unit_ranks_impl,
)
from ...trajectory.pseudotime import (
    choose_scored_component as _choose_scored_component_impl,
    component_numbering_bytes as _component_numbering_bytes_impl,
    pseudotime_components as _pseudotime_components_impl,
    pseudotime_working_bytes as _pseudotime_working_bytes_impl,
    solve_pseudotime as _solve_pseudotime_impl,
    validate_source_sink_labels as _validate_source_sink_labels_impl,
    validate_source_sink_vector as _validate_source_sink_vector_impl,
)
from ...trajectory.states import (
    TIE_TOLERANCE as _TIE_TOLERANCE,
    boundary_gap as _boundary_gap_impl,
    find_states as _find_states_impl,
    search_bytes as _search_bytes_impl,
    state_labels as _state_labels_impl,
    state_names as _state_names_impl,
    trial_limit as _trial_limit_impl,
)
from ...trajectory.results import (
    STATE_TABLE_COLUMNS,
    FateMappingResult,
    LineageAggregationResult,
    LineageCurvesResult,
    LineageDriverResult,
    LineageMarkerResult,
    LineageMembershipResult,
    LineageTreeResult,
    PotencyResult,
    PseudotimeAggregationResult,
    PseudotimeMarkerResult,
    PseudotimeScoreResult,
    TrajectoryStatesResult,
    change_columns as _change_columns,
    marker_columns as _marker_columns,
)
from ...utils.arguments import (
    bool_argument,
    float_argument,
    integer_argument,
    quoted_examples,
)
from ...utils.arrays import array_digest, sorted_places
from ...utils.logging import logger
from ...utils.memory_budget import MemoryBudgetError, MemoryLedger, fixed_text_bytes
from ...utils.numba import numba_threads
from .enrichment_store import _RowBandWriter

if TYPE_CHECKING:
    from ..mapping_datastore import (
        MappingDatastore as _TrajectoryFeatureOperationsBase,
    )
    from .graph import _GraphOperationsMixin as _TrajectoryOperationsBase
else:
    _TrajectoryFeatureOperationsBase = object
    _TrajectoryOperationsBase = object


#: The rows of a chunk of the cells' positions and distances on lineage curves.
_PLACEMENT_CHUNK_ROWS = 100_000


def _placement_write_bytes(n_cells: int, n_lineages: int, chunk_rows: int) -> int:
    """What placing ``n_cells`` cells on ``n_lineages`` curves holds to write their positions and distances.

    Each of the two float64 arrays is written a whole chunk band of
    ``chunk_rows`` rows at a time through ``_RowBandWriter``, which holds one
    band. While a band is written, Zarr holds what writing a chunk holds, as
    ``cell_data_write_bytes`` states, and for a last band of fewer rows than
    a chunk also the full chunk that it pads them into.
    """
    band = chunk_rows * n_lineages * np.dtype(np.float64).itemsize
    write = cell_data_write_bytes(
        {"band": ((chunk_rows, n_lineages), np.float64)},
        chunk_lengths={"band": chunk_rows},
    )
    padded = band if n_cells % chunk_rows else 0
    return 2 * band + write + padded


def _validate_normalization_identity(
    assay: Assay,
    *,
    normalization_method: dict[str, str],
    size_factor: float | None,
    context: str,
) -> None:
    # The dataset fingerprint is resolved once per public call, so only the
    # live normalization settings can be rechecked while an operation runs.
    try:
        current_method = callable_identity(assay.normMethod)
    except ValueError as exc:
        raise ValueError(
            f"{context} normalization settings changed during computation"
        ) from exc
    raw_size_factor = getattr(assay, "sf", None)
    if raw_size_factor is None:
        current_size_factor = None
    elif (
        isinstance(raw_size_factor, bool | np.bool_)
        or not isinstance(
            raw_size_factor,
            int | float | np.integer | np.floating,
        )
        or not np.isfinite(raw_size_factor)
        or float(raw_size_factor) <= 0.0
    ):
        raise ValueError(f"{context} normalization settings changed during computation")
    else:
        current_size_factor = float(raw_size_factor)
    if current_method != normalization_method or current_size_factor != size_factor:
        raise ValueError(f"{context} normalization settings changed during computation")


def _feature_identity_arrays(assay: Assay) -> tuple[Any, Any]:
    feature_data = as_zarr_group(
        assay.z["featureData"],
        name=f"{assay.name}/featureData",
    )
    names = as_zarr_array(
        feature_data["names"],
        name=f"{assay.name}/featureData/names",
    )
    ids = as_zarr_array(
        feature_data["ids"],
        name=f"{assay.name}/featureData/ids",
    )
    if names.ndim != 1 or ids.ndim != 1 or names.shape != ids.shape:
        raise ValueError("Feature identities do not align with the assay")
    return names, ids


def _feature_names_at(assay: Assay, feature_indices: np.ndarray) -> np.ndarray:
    """Return the names of the selected features, which errors cite."""
    names, _ = _feature_identity_arrays(assay)
    return np.asarray(read_array_rows_chunkwise(names, feature_indices)).astype(str)


def _normalized_feature_blocks(
    assay: Assay,
    cell_indices: np.ndarray,
    feature_indices: np.ndarray,
    batch_size: int | None,
    message: str,
    *,
    resident_bytes: int,
    norm_params: dict[str, Any],
    bytes_per_feature: int = 0,
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Yield blocks of normalized values, cells by features, and their feature indices.

    Beside ``resident_bytes``, each block leaves room in the memory budget for
    another copy of its values, and for ``bytes_per_feature`` that what reads
    it holds of each feature, whatever the number of cells.
    """
    for item in assay.iter_normed_feature_wise(
        cell_indices,
        feature_indices,
        batch_size,
        message,
        False,
        scratch_itemsize=LINEAGE_SCRATCH_ITEMSIZE
        + -(-bytes_per_feature // len(cell_indices)),
        resident_bytes=resident_bytes,
        **norm_params,
    ):
        feature_major, labels = cast(tuple[np.ndarray, np.ndarray], item)
        yield np.asarray(feature_major, dtype=np.float64).T, labels


def _measured_features(
    store: Any,
    assay: Assay,
    feature_selection: ArtifactRef,
    feature_indices: np.ndarray,
    cell_indices: np.ndarray,
    analysis: str,
) -> tuple[ArtifactRef, np.ndarray]:
    """Return the selected features that every source of the cells measured, as a selection and its feature indices.

    The trajectory analyses of features call it after their membership check,
    so the cells are cells that the assay measured.
    """
    selected = np.zeros(assay.feats.N, dtype=bool)
    selected[feature_indices] = True
    narrowed, kept = store._measured_feature_selection(
        assay,
        feature_selection,
        selected,
        cell_indices,
        analysis=analysis,
        remedy=(
            "Analyze the cells of the sources that measured them, or features "
            "that every source measured."
        ),
    )
    return narrowed, np.flatnonzero(kept).astype(np.int64, copy=False)


def _resolve_feature_indices(
    store: Any,
    assay: Assay,
    features: ArtifactRef,
) -> tuple[ArtifactRef, np.ndarray]:
    if not isinstance(features, ArtifactRef):
        raise TypeError("features must be an ArtifactRef")
    feature_selection = store._features_resolve(assay.name, features)
    feature_indices = read_feature_selection_indices(
        store.zw,
        assay.name,
        feature_selection,
    )
    return feature_selection, feature_indices.astype(np.int64, copy=False)


@dataclass(frozen=True, slots=True)
class _FrozenFeatureIdentity:
    """Feature names and IDs captured when a pseudotime feature analysis starts."""

    names: Any
    ids: Any
    names_fingerprint: str
    ids_fingerprint: str

    @classmethod
    def capture(cls, assay: Assay) -> Self:
        names, ids = _feature_identity_arrays(assay)
        return cls(
            names=names,
            ids=ids,
            names_fingerprint=fingerprint_stored_strings(names),
            ids_fingerprint=fingerprint_stored_strings(ids),
        )

    def store(self, group: Any, context: str) -> None:
        """Copy the identities into ``group`` and check that they did not change."""
        stored_names = copy_metadata_array(self.names, group, "feature_names")
        stored_ids = copy_metadata_array(self.ids, group, "feature_ids")
        if (
            fingerprint_stored_strings(stored_names) != self.names_fingerprint
            or fingerprint_stored_strings(stored_ids) != self.ids_fingerprint
        ):
            raise ValueError(f"Feature identities changed during {context}")


@dataclass(frozen=True, slots=True)
class _PseudotimeFeatureCells:
    """Feature and cell axes of one pseudotime feature analysis."""

    feature_selection: ArtifactRef
    feature_indices: np.ndarray
    dataset_fingerprint: str
    pseudotime: PseudotimeScoreResult
    cell_indices: np.ndarray
    ordering: np.ndarray

    @property
    def nbytes(self) -> int:
        """Bytes these axes hold, the pseudotime's values among them."""
        return int(
            sum(
                values.nbytes
                for values in (
                    self.feature_indices,
                    self.pseudotime.values,
                    self.pseudotime.valid,
                    self.pseudotime.component,
                    self.cell_indices,
                    self.ordering,
                )
            )
        )

    def narrowed(
        self, feature_selection: ArtifactRef, feature_indices: np.ndarray
    ) -> "_PseudotimeFeatureCells":
        """Return these axes over another feature selection, such as the features that every source measured."""
        return replace(
            self, feature_selection=feature_selection, feature_indices=feature_indices
        )


#: What a loaded pseudotime holds for each of its cells: its value, whether
#: it is scored, and its component.
_PSEUDOTIME_CELL_BYTES = 17


def _lineage_cells_bytes(n_cells: int, n_lineages: int, n_sinks: int) -> int:
    """The most bytes that a fate map's cells hold as a lineage feature analysis takes them.

    The analysis keeps each cell's store row, place and order, its weight
    for each of ``n_lineages`` lineages, whether it is absorbing and whether
    it is scored, beside the fate map's probabilities of its ``n_sinks``
    sinks; taking them holds two more copies of the probabilities, and the
    direction's scores and components and which sink each cell holds.
    """
    return int(n_cells) * (8 * (int(n_lineages) + 3 * int(n_sinks)) + 44)


def _feature_modules(
    data: np.ndarray,
    valid: np.ndarray,
    changing: np.ndarray | None,
    parameters: Mapping[str, Any],
    *,
    ann_params: Mapping[str, Any],
    nthreads: int,
) -> np.ndarray:
    """Return the module of each valid feature of an aggregation, from the rows of ``data``.

    With ``changing``, which features have a profile that changes, the number
    of modules follows from the profiles. The other features are then left
    out: ``valid`` is cleared and ``data`` zeroed for them in place, as for
    the features that ``min_exp`` leaves out.
    """
    min_exp = parameters["min_exp"]
    n_selected = len(valid)
    retained = int(np.count_nonzero(valid))
    if changing is None:
        n_neighbors = parameters["n_neighbours"]
        n_clusters = parameters["n_clusters"]
        if retained < 2 or n_neighbors >= retained or n_clusters > retained:
            raise ValueError(
                f"Only {retained} of {n_selected} selected "
                f"features have mean expression above min_exp={min_exp} and a "
                "non-constant profile. Clustering needs at least two such "
                f"features, more than n_neighbors={n_neighbors}, and at least "
                f"n_clusters={n_clusters}. Lower min_exp or reduce n_neighbors "
                "or n_clusters."
            )
        from ...trajectory.feature_dynamics import knn_clustering

        return knn_clustering(
            data[valid],
            n_neighbors=n_neighbors,
            n_clusters=n_clusters,
            nthreads=nthreads,
            space=str(ann_params["space"]),
        )
    from ...trajectory.feature_modules import distinct_modules

    kept = int(np.count_nonzero(changing))
    if kept < 2:
        raise ValueError(
            f"Only {retained} of {n_selected} selected features have mean "
            f"expression above min_exp={min_exp} and a non-constant profile, and "
            f"{kept} of them have a profile that varies more than noise. "
            "n_clusters='auto' needs at least two. Select more features, or "
            "pass a number as n_clusters to group features without this test."
        )
    valid &= changing
    data[~valid] = 0.0
    modules = distinct_modules(
        data[valid], parameters["max_module_correlation"], nthreads=nthreads
    )
    logger.info(
        f"Found {modules.max()} modules among {kept} features; left out "
        f"{retained - kept} whose profiles vary no more than noise"
    )
    return modules


def _module_column(group: Any, repeats: int = 1) -> pd.arrays.IntegerArray:
    """Return the module of each selected feature of a saved aggregation, missing without one, ``repeats`` times over."""
    modules = np.asarray(_stored_values(group, "feature_clusters"), dtype=np.int64)
    grouped = np.asarray(_stored_values(group, "valid_features"), dtype=bool)
    return pd.arrays.IntegerArray(np.tile(modules, repeats), np.tile(~grouped, repeats))


def _aggregation_table(group: Any, feature_indices: np.ndarray) -> pd.DataFrame:
    """Return how each selected feature of a saved aggregation changes, with its module."""

    def labels(name: str) -> np.ndarray:
        return read_array_rows_chunkwise(
            as_zarr_array(group[name], name=name), feature_indices
        ).astype(str)

    return pd.DataFrame(
        {
            "feature_index": feature_indices,
            "feature_name": labels("feature_names"),
            "feature_id": labels("feature_ids"),
            **_change_columns(
                {
                    name: np.asarray(_stored_values(group, name), dtype=np.float64)
                    for name in _CHANGE_STATISTICS
                },
                np.asarray(_stored_values(group, "valid_features"), dtype=bool),
            ),
            "module": _module_column(group),
        }
    )


def _saved_table_item(n_features: int) -> str:
    """What a refusal to load a saved feature analysis of ``n_features`` features names."""
    return f"the saved table of {int(n_features)} features and its work"


@dataclass(frozen=True, slots=True)
class _PseudotimeFeatureRecord:
    """Validated lineage of a stored pseudotime feature artifact."""

    group: Any
    parameters: dict[str, Any]
    assay: Assay
    cell_selection: ArtifactRef
    feature_selection: ArtifactRef
    pseudotime: ArtifactRef
    feature_indices: np.ndarray
    ids_fingerprint: str
    names_fingerprint: str
    pseudotime_result: PseudotimeScoreResult


def _default_normalization(
    assay: Assay, norm_params: dict[str, Any], caller: str
) -> dict[str, Any]:
    """Apply the unlogged, whole-library defaults of pseudotime feature analyses.

    A flag that the assay's normalizer cannot apply raises ``ValueError``
    when it is True.
    """
    return resolve_normalization_params(assay, norm_params, caller=caller)


def _normalization_guard(
    assay: Assay,
    validated_parameters: Mapping[str, Any],
    context: str,
) -> Callable[[], None]:
    """Return a check that the normalization settings did not change."""
    return partial(
        _validate_normalization_identity,
        assay,
        normalization_method=validated_parameters["normalization_method"],
        size_factor=validated_parameters["size_factor"],
        context=context,
    )


def _write_feature_vector(group: Any, name: str, values: np.ndarray) -> None:
    output = create_zarr_dataset(
        group,
        name,
        (min(max(len(values), 1), 100_000),),
        values.dtype,
        values.shape,
    )
    output[:] = values


def _write_feature_matrix(
    group: Any,
    name: str,
    feature_indices: np.ndarray,
    values: np.ndarray,
    n_features: int,
) -> None:
    """Write features-by-lineages statistics, missing for unselected features."""
    full = np.full((n_features, values.shape[1]), np.nan, dtype=np.float64)
    full[feature_indices] = values
    output = create_zarr_dataset(
        group,
        name,
        (min(max(n_features, 1), 100_000), values.shape[1]),
        np.float64,
        full.shape,
    )
    output[...] = full


def _stored_values(group: Any, name: str) -> np.ndarray:
    """Read one stored payload array in full."""
    return np.asarray(as_zarr_array(group[name], name=name)[...])


@dataclass(frozen=True, slots=True)
class _FeatureRecordHead:
    """The validated record of an assay feature artifact and its feature identity."""

    path: str
    inputs: dict[str, Any]
    parameters: dict[str, Any]
    assay: Assay
    cell_selection: ArtifactRef
    feature_selection: ArtifactRef
    upstream: ArtifactRef
    feature_indices: np.ndarray
    ids_fingerprint: str
    names_fingerprint: str


@dataclass(frozen=True, slots=True)
class _ScoredGraph:
    """A loaded pseudotime with its graph over the cells it scores.

    ``graph`` is the symmetric graph of the pseudotime's cells: its graph, or
    the subgraph that some of the graph's cells induce. ``places`` gives
    those cells' places among the graph's cells, and is None when the
    pseudotime scores every cell of its graph.
    """

    pseudotime: PseudotimeScoreResult
    graph: csr_matrix
    graph_selection: ArtifactRef
    places: np.ndarray | None


@dataclass(frozen=True, slots=True)
class _FateDirection:
    """What directs a fate map's walk: a pseudotime or a per-cell score.

    ``scores`` holds the pseudotime or direction score of each cell of
    ``cell_selection``, NaN where it has none, so the scored cells make up
    whole connected components of the graph that the walk takes: the
    graph's, or the subgraph of a pseudotime's cells. ``component`` numbers
    each cell's component of that graph and ``component_sizes`` lists their
    cell counts, largest first. ``scored_cells`` names the scored cells in
    refusals.
    """

    graph: ArtifactRef
    cell_selection: ArtifactRef
    scores: np.ndarray
    component: np.ndarray
    component_sizes: tuple[int, ...]
    scored_cells: str

    @classmethod
    def of_pseudotime(cls, pseudotime: PseudotimeScoreResult) -> Self:
        """Return the direction of a validated pseudotime, NaN where unscored."""
        return cls(
            graph=pseudotime.graph,
            cell_selection=pseudotime.cell_selection,
            scores=np.where(pseudotime.valid, pseudotime.values, np.nan),
            component=pseudotime.component,
            component_sizes=pseudotime.component_sizes,
            scored_cells="the cells that the pseudotime scored",
        )


@dataclass(frozen=True, slots=True)
class _FateInputs:
    """A fate map with the direction and sink labels that validated it.

    ``sink_cells`` marks the cells of the fate map's selection that hold one
    of its sink labels.
    """

    fate: FateMappingResult
    direction: _FateDirection
    sink_values: pd.Categorical
    sink_cells: np.ndarray


@dataclass(frozen=True, slots=True)
class _FateMapRecord:
    """A fate map's record: what directs it, its graph, sink labels, cells and sinks."""

    path: str
    directed_by_score: bool
    graph: ArtifactRef
    sink_labels: ArtifactRef
    selection: ArtifactRef
    pseudotime: ArtifactRef | None
    direction: ArtifactRef | None
    sinks: list[Any]


@dataclass(frozen=True, slots=True)
class _LineageCurvesRecord:
    """Lineage curves' record: their parameters, fate map, coordinates and cells."""

    path: str
    parameters: dict[str, Any]
    fate: ArtifactRef
    coordinates: ArtifactRef
    selection: ArtifactRef


def _rows_of_cells(
    values: np.ndarray, missing: np.ndarray | None, places: np.ndarray
) -> tuple[np.ndarray, np.ndarray | None]:
    """Take the rows of a trajectory's cells from values of its graph's cells.

    ``places`` gives the trajectory's cells among the graph's. Callers take
    rows only when the trajectory's cells differ from the graph's, so the
    graph's own selection, which has no places, never reaches here.
    """
    return values[places], None if missing is None else missing[places]


def _cells_argument(cells: Any) -> ArtifactRef | None:
    """Check the ``cells`` of a trajectory call: a cell selection or None."""
    if cells is None:
        return None
    if not isinstance(cells, ArtifactRef):
        raise TypeError("cells must be a cell-selection ArtifactRef or None")
    if cells.kind != "cell_selection":
        raise ValueError(f"cells must be a cell_selection artifact, not {cells.kind!r}")
    return cells


def _coordinates_align(n_rows: int, rows: np.ndarray | None, n_cells: int) -> bool:
    """Whether ``n_rows`` rows of coordinates, read at ``rows``, give ``n_cells`` cells."""
    if rows is None:
        return n_rows == n_cells
    return rows.shape == (n_rows,) and int(np.count_nonzero(rows)) == n_cells


def _refuse_cells_outside_the_graph(places: np.ndarray | None) -> None:
    """Refuse a ``cells`` selection that holds cells outside the graph's."""
    if places is None:
        return
    outside = int(np.count_nonzero(places < 0))
    if outside:
        raise ValueError(
            f"cells holds {outside} of its {len(places)} cells outside the "
            "graph's cells; pass a selection of the graph's cells, such as one "
            "that select_cells makes from labels of the graph's cells"
        )


@dataclass(frozen=True, slots=True)
class _LineageCells:
    """The scored cells of a fate map, their order, and their lineage weights."""

    fate: FateMappingResult
    lineages: tuple[Any, ...]
    selected_cell_indices: np.ndarray
    cell_indices: np.ndarray
    ordering: np.ndarray
    weights: np.ndarray
    absorbing: np.ndarray

    @property
    def nbytes(self) -> int:
        """Bytes these cells hold, including the fate probabilities they keep."""
        return int(
            sum(
                values.nbytes
                for values in (
                    self.selected_cell_indices,
                    self.cell_indices,
                    self.ordering,
                    self.weights,
                    self.absorbing,
                    self.fate.values,
                    self.fate.valid,
                )
            )
        )


@dataclass(frozen=True, slots=True)
class _LineageFeatureRecord:
    """Validated lineage of a stored lineage feature artifact."""

    group: Any
    inputs: dict[str, Any]
    parameters: dict[str, Any]
    assay: Assay
    cell_selection: ArtifactRef
    feature_selection: ArtifactRef
    fate: ArtifactRef
    feature_indices: np.ndarray
    ids_fingerprint: str
    names_fingerprint: str
    axes: _LineageCells


#: The arrays of a ``cell_potency`` artifact, its canonical array first.
_POTENCY_ARRAYS: tuple[str, ...] = (
    "differentiation",
    "potency",
    "signaling_entropy",
    "ccat",
)
#: What potency scoring asks of a caller whose cells' sources measured
#: different genes.
_POTENCY_SOURCES_REMEDY = "Score the cells of the sources that measured them."
_POTENCY_INPUTS = frozenset({"cell_selection"})
_POTENCY_SMOOTHED_INPUTS = frozenset({"cell_selection", "graph"})
_POTENCY_PARAMETERS = frozenset({"measure", "species", "string_network"})
_POTENCY_SMOOTHED_PARAMETERS = frozenset(
    {"measure", "species", "string_network", "smoothing"}
)


#: The warnings that a state search gives from its saved diagnostics, after
#: it computes or reuses its artifact.
_STATES_WARNINGS = (
    DiagnosticRule(
        "cellsLeftOut",
        applies=lambda numbers: numbers["cellsLeftOut"] > 0,
        message=lambda numbers: (
            f"The state search left out {numbers['cellsLeftOut']} cells of the graph "
            "outside the largest connected component of scored cells; they belong "
            "to no state"
        ),
    ),
    DiagnosticRule(
        "terminalStates",
        applies=lambda numbers: numbers["terminalStates"] == 0,
        message=lambda _numbers: (
            "The state search found no terminal state apart from the initial one: "
            "no other state holds a larger share of a long walk's time than of the "
            "cells. Check that the direction rises along the process, or ask for "
            "more states"
        ),
    ),
    DiagnosticRule(
        "statesShortOfCells",
        applies=lambda numbers: numbers["statesShortOfCells"] > 0,
        message=lambda numbers: (
            f"{numbers['statesShortOfCells']} "
            + ("state holds" if numbers["statesShortOfCells"] == 1 else "states hold")
            + " fewer than cells_per_state cells, because a cell that several "
            "states take belongs to the one in which its membership is largest; "
            "their labels mark fewer cells"
        ),
    ),
    DiagnosticRule(
        "boundaryGap",
        applies=lambda numbers: numbers["boundaryGap"] <= _TIE_TOLERANCE,
        message=lambda numbers: (
            "The walk's eigenvalue of the last state ties the next one, apart by "
            f"{numbers['boundaryGap']:.1e} of the next one's distance from one, as "
            "the eigenvalues of identical parts of a walk tie, so the last state "
            "is one mix of their two directions among many. Ask for a number of "
            "states that keeps both eigenvalues or neither"
        ),
    ),
)


def _optimization_warning(n_states: int) -> DiagnosticRule:
    """The warning of a state search whose optimization stopped at its limit of trials before it converged.

    A search of two states has nothing to optimize and always converges, so
    the neighbors that the warning names hold at least two states.
    """
    return DiagnosticRule(
        "crispnessOptimization",
        applies=lambda numbers: numbers["crispnessOptimization"] != "converged",
        message=lambda _numbers: (
            f"The optimization of the memberships of {n_states} states stopped at its "
            f"limit of {_trial_limit_impl(n_states):,} trials before their crispness "
            "converged, so the states depend on where the optimization stopped, and a "
            "small change to the graph can give other terminal states. Compare the "
            f"terminal states with those of n_states={n_states - 1} and "
            f"n_states={n_states + 1}, or check each terminal state with markers"
        ),
    )


def _potency_species(
    feature_ids: np.ndarray, species: str | None, networks: Mapping[str, Any]
) -> tuple[str, Literal["ensembl", "symbol"]]:
    """Return the species whose network scores an assay, and how genes match.

    Without ``species``, the feature IDs name it when they are Ensembl gene IDs
    of one species that has a network. Genes match by Ensembl ID when the IDs
    are those of the species, and by symbol otherwise.
    """
    labels = {key: spec.label for key, spec in species_registry().items()}
    prefixed = {
        labels[key]: count
        for key, count in prefix_species(feature_ids.tolist()).items()
    }
    available = ", ".join(sorted(networks))
    if species is None:
        if not prefixed:
            raise ValueError(
                "The assay's feature IDs are not Ensembl gene IDs, so they do not "
                f"name its species; pass species= ({available}) to match genes by "
                "symbol"
            )
        if len(prefixed) > 1 or next(iter(prefixed)) not in networks:
            raise ValueError(
                "The assay's feature IDs are Ensembl gene IDs of "
                f"{', '.join(sorted(prefixed))}; pass species= to choose the network "
                f"({available})"
            )
        species = next(iter(prefixed))
    elif species not in networks:
        raise ValueError(
            f"No STRING network for species {species!r}. Networks exist for: {available}"
        )
    return species, "ensembl" if prefixed.get(species, 0) else "symbol"


class _TrajectoryOperationsMixin(_TrajectoryOperationsBase):
    @validation_scoped
    def _imputation_diffusion(
        self,
        graph: ArtifactRef,
        *,
        t: int = 2,
        invalidate_cache: bool = False,
    ) -> ArtifactRef:
        """Compute and persist a sparse MAGIC diffusion operator.

        The returned artifact is aligned to the graph's exact stored cell
        selection. Repeating the same graph and diffusion power reuses the
        complete artifact unless ``invalidate_cache`` is true.

        Raises:
            MemoryError: A diffusion step, or loading the finished operator,
                would exceed the datastore memory budget. The check runs
                before anything is persisted.
        """
        invalidate_cache = bool_argument(invalidate_cache, "invalidate_cache")
        from ...neighbors.diffusion import (
            bounded_diffusion_operator,
            transition_bytes as _transition_bytes_impl,
        )

        if not isinstance(graph, ArtifactRef):
            raise TypeError("graph must be an ArtifactRef")
        require_graph_kind(graph)
        power = integer_argument(t, "t", minimum=1)
        graph_ref = graph
        graph_status = inspect_artifact(self.zw, graph_ref)
        if not graph_status.complete:
            raise ValueError("Graph artifact is unavailable or incomplete")
        selection = graph_cell_selection(self.zw, graph_ref)
        validated_selection = validate_stored_selection_integrity(
            self.zw,
            selection,
            kind="cell_selection",
            scope="datastore",
            assay=None,
            table_path="cellData",
        )
        n_cells, _ = self._get_graph_ncells_k(graph_status.path)
        if n_cells != validated_selection.selected_count:
            raise ValueError(
                "Graph cell count does not match its stored cell selection"
            )
        planned = plan_artifact(
            self.zw,
            scope=graph_ref.scope,
            assay=graph_ref.assay,
            kind="diffusion_operator",
            operation="run_diffusion_operator",
            parameters={"t": power},
            inputs={
                "connectivity_map": graph_ref,
                "cell_selection": selection,
            },
            execution_options={"invalidate_cache": invalidate_cache},
            invalidate_cache=invalidate_cache,
            required_arrays=(
                ArrayRequirement("row", shape=(None,), dtype=np.uint64),
                ArrayRequirement("col", shape=(None,), dtype=np.uint64),
                ArrayRequirement("data", shape=(None,), dtype=np.float64),
            ),
            required_attributes=(
                AttributeRequirement(
                    "n_cells",
                    expected_types=(int, np.integer),
                    predicate=lambda value: (
                        not isinstance(value, bool) and int(value) == n_cells
                    ),
                ),
                AttributeRequirement(
                    "payload_fingerprint",
                    expected_types=(str,),
                ),
            ),
            reuse_validator=lambda _ref, group: _diffusion_payload_is_valid(
                group,
                n_cells=n_cells,
            ),
        )
        if planned.reused:
            reused_artifact_group(self.zw, planned)
            return planned.ref
        self._require_writable("run_diffusion_operator")

        # The first step, the row-normalized graph, holds a float64 copy of
        # its entries and the reciprocal degrees beside the graph; each later
        # step checks its own product.
        self._require_graph_load_budget(
            graph_ref,
            symmetric=True,
            upper_only=False,
            held_bytes=0,
            working_bytes=lambda cells, load: _transition_bytes_impl(
                cells, load.maxEntries
            ),
            work="Computing a diffusion operator",
        )
        graph_matrix = self._load_graph_artifact(
            graph_ref,
            symmetric=True,
            upper_only=False,
            use_k=None,
        )
        diff_op = bounded_diffusion_operator(
            graph_matrix,
            power,
            memory_bytes=self.memoryBytes,
        )
        del graph_matrix
        # Persist only an operator that loaders can read under this budget;
        # writing it reads it back to fingerprint and check it beside the
        # operator.
        nnz = int(diff_op.indptr[-1])
        needed = (
            diff_op.data.nbytes
            + diff_op.indices.nbytes
            + diff_op.indptr.nbytes
            + _diffusion_write_bytes_impl(nnz, n_cells)
        )
        if needed > self.memoryBytes:
            raise MemoryBudgetError(
                f"Writing and checking a diffusion operator of {nnz} entries "
                f"needs about {needed} bytes, more than the memory budget of "
                f"{self.memoryBytes} bytes.",
                needed_bytes=needed,
                budget_bytes=int(self.memoryBytes),
                item=f"writing a diffusion operator of {nnz} entries",
                remedy="use a smaller diffusion power t",
            )
        with artifact_transaction(self.zw, planned) as store:
            write_diffusion_payload(store, diff_op)
        return planned.ref

    def _load_diffusion_operator_with_lineage(
        self,
        diffusion: ArtifactRef,
        *,
        imputed_features: int = 0,
    ) -> tuple[coo_matrix, ArtifactRef, ArtifactRef]:
        if not isinstance(diffusion, ArtifactRef):
            raise TypeError("diffusion must be an ArtifactRef")
        if diffusion.kind != "diffusion_operator":
            raise ValueError("diffusion must be a diffusion_operator artifact")
        status = inspect_artifact(self.zw, diffusion)
        if not status.complete:
            raise ValueError("Diffusion-operator artifact is unavailable or incomplete")
        if status.operation != "run_diffusion_operator":
            raise ValueError(
                "Diffusion-operator artifact was not produced by run_diffusion_operator"
            )
        parameters = status.parameters or {}
        if set(parameters) != {"t"}:
            raise ValueError("Diffusion-operator parameters are malformed")
        try:
            integer_argument(parameters["t"], "t", minimum=1)
        except (TypeError, ValueError) as error:
            raise ValueError("Diffusion-operator power is malformed") from error
        inputs = status.inputs or {}
        if set(inputs) != {"connectivity_map", "cell_selection"}:
            raise ValueError("Diffusion-operator lineage inputs are malformed")
        graph = parse_artifact_ref(inputs["connectivity_map"], "Graph input")
        selection = parse_artifact_ref(inputs["cell_selection"], "Cell-selection input")
        if diffusion.scope != graph.scope or diffusion.assay != graph.assay:
            raise ValueError("Diffusion-operator scope does not match its graph input")
        graph_status = inspect_artifact(self.zw, graph)
        if not graph_status.complete:
            raise ValueError("Diffusion-operator graph is unavailable or incomplete")
        graph_selection = graph_cell_selection(self.zw, graph)
        if selection != graph_selection:
            raise ValueError(
                "Diffusion-operator cell selection does not match its graph lineage"
            )
        validated_selection = validate_stored_selection_integrity(
            self.zw,
            selection,
            kind="cell_selection",
            scope="datastore",
            assay=None,
            table_path="cellData",
        )
        graph_n_cells, _ = self._get_graph_ncells_k(graph_status.path)
        if graph_n_cells != validated_selection.selected_count:
            raise ValueError(
                "Diffusion-operator graph count does not match its cell selection"
            )

        group = as_zarr_group(self.zw[status.path], name=status.path)
        operator = load_diffusion_payload(
            group,
            n_cells=graph_n_cells,
            memory_bytes=self.memoryBytes,
            imputed_features=imputed_features,
        )
        return operator, graph, selection

    @validation_scoped
    def _imputation_load_diffusion(self, diffusion: ArtifactRef) -> coo_matrix:
        """Load a validated diffusion-operator artifact as a COO matrix."""
        operator, _graph, _selection = self._load_diffusion_operator_with_lineage(
            diffusion
        )
        return operator

    @validation_scoped
    def _imputation_compute_imputed(
        self,
        feature_name: str
        | FeatureRef
        | Sequence[str | FeatureRef]
        | np.ndarray
        | pd.Series,
        diffusion: ArtifactRef,
        *,
        from_assay: str | None = None,
    ) -> np.ndarray:
        """Impute feature values by diffusing along the KNN graph (MAGIC-style).

        A string that exactly matches a live cell metadata column
        (case-sensitive) diffuses that column's values. Any other string
        names assay features case-insensitively, and a ``FeatureRef`` looks a
        feature up by name, ID, or index, as plots and ``compare.test`` do. A
        name that several features share raises ``ValueError`` naming their
        IDs: impute one of them with ``FeatureRef(value=feature_id,
        by="id")``, or their mean with ``FeatureRef(value=name,
        reduction="mean")``. A metadata column whose linked missing mask flags
        a cell in the operator's cell selection raises ``ValueError``, because
        diffusion would spread its stored placeholder to neighboring cells.

        Args:
            feature_name: One feature name, cell metadata column, or
                ``FeatureRef``, or a sequence, one-dimensional array, or
                Series of them in the desired output order.
            diffusion: Explicit diffusion-operator artifact returned by
                ``imputation.diffusion``.
            from_assay: Assay whose features are imputed. A native graph's
                operator uses the graph's own assay, which a given value must
                match. An integrated graph's operator requires it unless every
                name is a cell metadata column. A ``FeatureRef`` that names an
                assay must name this one.

        Returns:
            A vector for one feature, or a cells-by-features array for several
            features.

        Raises:
            KeyError: If no feature of the assay has a requested name, ID, or
                index.
            ValueError: If a name or ID matches several features without the
                ``reduction`` of a ``FeatureRef``, or a ``FeatureRef`` names
                another assay.
            UnmeasuredCellsError: If the assay did not measure a cell of the operator.
            ValueError: If the source of a merge of a cell of the operator did
                not measure a requested feature, as the assay's
                ``measured_in_<source>`` feature columns record.
        """
        single_feature = isinstance(feature_name, str | FeatureRef)
        keys: list[Any]
        if isinstance(feature_name, str | FeatureRef):
            keys = [feature_name]
        elif isinstance(feature_name, np.ndarray | pd.Series):
            if feature_name.ndim != 1:
                raise ValueError("feature_name arrays must be one-dimensional")
            keys = feature_name.tolist()
        elif isinstance(feature_name, Sequence):
            keys = list(feature_name)
        else:
            raise TypeError(
                "feature_name must be a string, a FeatureRef, or a sequence of them"
            )
        if not keys or any(
            not isinstance(key, FeatureRef) and (not isinstance(key, str) or not key)
            for key in keys
        ):
            raise ValueError(
                "feature_name must contain non-empty strings or FeatureRef values"
            )
        diff_op, graph, selection = self._load_diffusion_operator_with_lineage(
            diffusion, imputed_features=len(keys)
        )
        cell_indices = read_stored_selection_indices(
            self.zw,
            selection,
            kind="cell_selection",
            scope="datastore",
            assay=None,
            table_path="cellData",
        )
        metadata_columns = set(self.cells.columns)
        metadata_slots = [
            i
            for i, key in enumerate(keys)
            if isinstance(key, str) and key in metadata_columns
        ]
        for slot in metadata_slots:
            missing = read_metadata_missing_rows_chunkwise(
                self.cells,
                keys[slot],
                cell_indices,
            )
            if missing is not None and missing.any():
                raise ValueError(
                    f"Cell metadata column {keys[slot]!r} contains missing values "
                    "in the diffusion operator's cell selection. Build the "
                    "diffusion operator over a selection without them, such as "
                    "one from qc.filter, which excludes missing values"
                )
        metadata = set(metadata_slots)
        feature_slots = [i for i in range(len(keys)) if i not in metadata]
        # Metadata columns need no assay; a given from_assay is still checked.
        assay_name = (
            resolve_graph_source_assay(
                self.zw,
                graph,
                from_assay,
                parameter_name="from_assay",
            )
            if feature_slots or from_assay is not None
            else None
        )
        resolved: list[ResolvedFeature] = []
        if feature_slots and assay_name is not None:
            features = [keys[slot] for slot in feature_slots]
            for feature in features:
                if isinstance(feature, FeatureRef) and feature.assay not in (
                    None,
                    assay_name,
                ):
                    raise ValueError(
                        f"FeatureRef {feature.value!r} names assay "
                        f"{feature.assay!r}, but the features are imputed from "
                        f"assay {assay_name!r}, the assay of the diffusion "
                        "operator's graph or from_assay"
                    )
            # Plots and compare.test resolve features alike: a name or ID that
            # several features share needs a reduction.
            resolved = resolve_feature_batch(self, features, from_assay=assay_name)
            # Features read the assay; metadata columns read no assay.
            self._require_measured_cells(
                assay_name, cell_indices, operation="get_imputed", remedy="graph"
            )
            imputed_assay = self._get_assay(assay_name)
            require_measured_features(
                imputed_assay.cells,
                imputed_assay.feats,
                cell_indices,
                {feature.label: feature.indices for feature in resolved},
                assay=assay_name,
                remedy=(
                    "impute it over a diffusion operator of the cells of the "
                    "sources that measured it"
                ),
            )

        sparse = diff_op.tocsc()
        del diff_op
        output_bytes = len(cell_indices) * len(keys) * np.dtype(np.float64).itemsize
        # Reserve the sparse column slice and dense streaming temporaries.
        resident_bytes = 3 * output_bytes + 2 * sum(
            array.nbytes for array in (sparse.data, sparse.indices, sparse.indptr)
        )
        if resident_bytes >= self.memoryBytes:
            raise MemoryBudgetError(
                "Imputed output and diffusion operator exceed the memory budget. "
                f"They need at least {resident_bytes + 1} bytes.",
                needed_bytes=resident_bytes + 1,
                budget_bytes=int(self.memoryBytes),
                item="the imputed output and the diffusion operator",
                remedy="request fewer features per call",
            )
        result = np.zeros((len(cell_indices), len(keys)), dtype=np.float64)
        for slot in metadata_slots:
            values = np.asarray(
                read_metadata_rows_chunkwise(self.cells, keys[slot], cell_indices),
                dtype=np.float64,
            )
            result[:, slot] = sparse.dot(values)
        for slots, start, values in iter_normalized_feature_blocks(
            self, resolved, cell_indices, resident_bytes=resident_bytes
        ):
            imputed = sparse[:, start : start + len(values)].dot(values)
            for column, slot in enumerate(slots):
                result[:, feature_slots[slot]] += imputed[:, column]
        return result[:, 0] if single_feature else result

    def _cells_of_graph(
        self,
        selection: ArtifactRef,
        graph_selection: ArtifactRef,
        graph_indices: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray | None]:
        """Return a trajectory's cells and their places among its graph's cells.

        A trajectory scores the cells of its graph's selection, or of a
        selection of some of them. The first value gives the cells' store
        positions. The places are None for the graph's own selection, and -1
        for a cell outside the graph, which the caller refuses.
        """
        if selection == graph_selection:
            return graph_indices, None
        indices = cell_selection_indices(self.zw, selection)
        return indices, sorted_places(indices, graph_indices)

    def _read_listed_labels(
        self,
        ledger: MemoryLedger,
        labels: ArtifactRef,
        listed: Sequence[Any],
        *,
        cells: ArtifactRef,
        graph_cells: ArtifactRef,
        places: np.ndarray | None,
        refusal: str,
        shape_refusal: str,
        name: str,
    ) -> pd.Categorical:
        """Read cell labels and keep which of the ``listed`` labels each cell holds.

        The labels belong to ``cells``, or to ``graph_cells``, whose rows at
        ``places`` are ``cells``; labels of other cells raise ``refusal``, and
        labels that are not one value a cell raise ``shape_refusal``. The read
        is charged to ``ledger`` beside what it holds, and so is matching the
        labels against ``listed``. The labels go once matched, and their
        codes stay charged; ``name`` names the labels. Stored labels hold one
        type, which groups as its text reads.
        """
        if not isinstance(labels, ArtifactRef):
            raise TypeError("cell data input must be an ArtifactRef")
        before = ledger.held_bytes
        resolved = resolve_cell_aligned_artifact(
            self.zw, labels, ndim=None, ledger=ledger
        )
        values = resolved.values
        missing = resolved.missing_mask
        selection = resolved.source_cell_selection
        del resolved
        if selection not in (cells, graph_cells):
            raise ValueError(refusal)
        if values.ndim != 1:
            raise ValueError(shape_refusal)
        if selection != cells:
            # Labels of the graph's cells, taken at the cells that the call scores.
            assert places is not None
            ledger.peak(
                f"the {name} of the scored cells",
                len(places) * (values.itemsize + (0 if missing is None else 1)),
            )
            values, missing = _rows_of_cells(values, missing, places)
        ledger.peak(
            f"matching the {name}", listed_labels_bytes(len(values), values.dtype)
        )
        compact = _listed_labels(values, missing, listed, name)
        del values, missing
        ledger.release(ledger.held_bytes - before)
        ledger.hold(f"the codes of the {name}", compact.codes.nbytes)
        return compact

    def _trajectory_plan(self) -> TrajectoryPlan:
        """Report what the trajectory calls made in a block would reuse and compute, without running them.

        Use the plan as a context manager around the calls of a trajectory,
        written as they would run::

            with ds.trajectory.plan() as plan:
                pseudotime = ds.trajectory.pseudotime(
                    graph, source_sink=clusters, sources=[1], sinks=[2]
                )
                fate = ds.trajectory.fate(pseudotime, clusters, sinks=[2, 3])
            plan.computed

        Inside the block, ``pseudotime``, ``fate``, ``states``, ``curves``,
        ``lineage_tree``, ``lineage_membership``, ``branch_cells``,
        ``markers``, ``aggregation``, ``lineage_markers``, ``drivers`` and
        ``lineage_aggregation`` look for their results as they do when they
        run, and the plan records each of them. A call whose result the store
        holds, complete and current, returns the result's ref. A call that
        would compute returns its plan, a
        :class:`~cytearc.datastore.trajectory_plan.TrajectoryCallPlan` that
        says why, in place of the ref. A later call that takes that plan is
        reported computed with the reason ``"upstream"``, since its result
        depends on one that does not exist yet, and it does not run, so its
        arguments are not checked until it runs. Pass a reused call's result
        on as its ref, not its plan. After the block, the calls run as they
        always do.

        The planned calls save nothing. Each does the work that it does
        before it looks for its result: it reads its inputs' records and
        small arrays, the metadata it checks, and the graph that it walks, so
        a plan costs about one graph load for each call but ``lineage_tree``,
        and reads no count matrix. A call whose inputs exist raises the errors
        that it raises before it writes, such as a refused memory budget. A
        plan describes the store as it is: a call made twice is planned
        computed twice, though the chain would compute it once, and a
        snapshot that two calls save of the same values is named for both,
        though only the first would save it.

        The plan covers the calls made in the thread that opened it; a call
        sent to another thread, such as a thread pool's, runs as it always
        does. Any other call in the block reuses a saved result as it always
        does, and one that would compute raises ``RuntimeError`` when the
        block ends; pipeline runs and resumes refuse to start inside it. A
        call that changes the store without saving a result, such as
        ``ds.cells.insert``, still writes.

        Returns:
            The plan, whose calls fill as the block runs.

        Raises:
            RuntimeError: If the block opens while another plan is open, makes
                a planned call on another DataStore, or makes a call that the
                plan does not cover and that would compute.
        """
        return TrajectoryPlan(self)

    @validation_scoped
    def _trajectory_pseudotime(
        self,
        graph: ArtifactRef,
        *,
        cells: ArtifactRef | None = None,
        method: Literal["untruncated", "truncated"] = "untruncated",
        n_singular_vals: int | None = None,
        source_sink: ArtifactRef | None = None,
        sources: list[Any] | None = None,
        sinks: list[Any] | None = None,
        ss_vec: pd.Series | None = None,
        min_max_norm_ptime: bool = True,
        random_seed: int | None = None,
        component_policy: Literal["largest", "sources", "error"] = "largest",
        solver_tol: float | None = None,
        max_iterations: int | None = None,
        invalidate_cache: bool = False,
    ) -> ArtifactRef:
        """Calculate pseudotime and return an immutable cell artifact.

        This is a reimplementation of the population balance analysis approach
        from Weinreb et al. 2018, whose potential applies the pseudoinverse of
        the graph's random-walk Laplacian to the source-sink vector. The
        graph's stored cell selection, or ``cells``, defines the output axis.
        Disconnected cells excluded by ``component_policy`` remain represented
        with NaN values and a false ``valid`` entry.

        ``cells`` scores some of the graph's cells without building a graph
        of their own: the pseudotime scores the subgraph that they induce,
        the graph's edges among them, and finds that subgraph's connected
        components, which can be more than the graph's, since cells at the
        edge of the selection lose their edges to the cells left out. The
        subgraph keeps the neighbors that the graph's cells chose, so it
        orders the cells by the variation that the whole graph follows; a
        graph built on the chosen cells' own reduction follows the variation
        within them.

        The default ``method="untruncated"`` solves for that potential over all
        of the Laplacian's modes, by conjugate gradients on the symmetric graph
        Laplacian (``cytearc.trajectory.pba_potential``). ``method="truncated"``
        keeps the ``n_singular_vals - 1`` smallest nonzero singular modes,
        which SciPy's ``svds`` finds with ARPACK's Lanczos solve
        (``cytearc.trajectory.truncated_pba_potential``); releases before
        1.4.0 computed only this potential, so it reproduces their
        pseudotimes to within 1e-4, except on a scored component of at most
        ``n_singular_vals + 1`` cells, where it keeps one mode more, and
        across very weak links, where they could reverse the order. Either
        solve advances a progress bar with its products of the Laplacian and
        logs their count at INFO level every 30 seconds.

        Args:
            graph: Explicit connectivity-map or integrated-graph artifact.
            cells: Cell-selection artifact of some of the graph's cells to
                score, or None for every cell of the graph. It becomes the
                pseudotime's cell selection, which ``fate``, ``curves`` and
                the feature calls follow; the graph's own selection gives
                the pseudotime that None gives.
            method: The potential, ``"untruncated"`` over all modes or
                ``"truncated"`` over the smallest singular modes. It is
                recorded.
            n_singular_vals: Number of smallest singular modes requested,
                including the null mode, for ``method="truncated"`` only,
                which takes 30 when it is None.
            source_sink: Explicit label artifact of the graph's cells, or of
                ``cells``. Required with ``sources`` or ``sinks`` and omitted
                when ``ss_vec`` is supplied.
            sources: A list of group/cluster ids from ``source_sink`` to be treated as sources. Sources are
                     usually progenitor/precursor or other actively dividing cell states.
            sinks: A list of group/cluster ids from ``source_sink`` to be treated as sinks. Sinks are usually
                   more differentiated (or terminally differentiated) cell states.
            ss_vec: Custom source-sink value for each scored cell, of the
                graph or of ``cells``, as a pandas Series indexed by cell ID;
                values of other cells are left out. It must sum to zero, with
                negative values for sources and positive values for sinks.
                Values that do not sum to zero over the scored component of a
                disconnected graph are scored with a warning.
                This is mutually exclusive with label-based arguments.
            min_max_norm_ptime: Whether to perform min-max normalization on the final pseudotime values so that values
                                are in 0 to 1 range. (Default: True)
            random_seed: The seed of the start vector of ``svds``, for
                ``method="truncated"`` only, which takes 4444 when it is None.
            component_policy: How to handle a disconnected selected graph. ``'largest'`` scores the largest connected
                              component and marks other selected cells as unscored. ``'sources'`` scores the
                              component that holds the most source cells, the cells with a source label or a
                              negative ``ss_vec`` value, so a smaller component can be scored. ``'error'`` raises
                              instead. Every source and sink label must have cells in the scored component.
            solver_tol: Tolerance of the solve. None, the default, solves to
                machine precision. With ``method="untruncated"`` the solve stops
                once its residual falls below ``solver_tol`` times its
                solution. A potential that can be off by more than 3% is
                refused, but a set tolerance can hide an error in a weakly
                joined part of the graph that receives little of what the
                sources send. For ``method="truncated"`` it is the
                relative tolerance of the singular values, passed to ``svds``
                as ``tol``; a looser tolerance can end the search before it
                finds the smallest singular values, so the potential can lose
                modes, and a result without the null mode is refused. A set
                tolerance is recorded.
            max_iterations: Bound of the solve: iterations of conjugate
                gradients, one product with the Laplacian each, or for
                ``method="truncated"`` the implicit restarts of ``svds``, passed
                as ``maxiter``. None, the default, allows ten per cell; the
                restarts can run for hours on graphs of several hundred
                thousand cells. A set bound is recorded, so it gives another
                artifact than the default.

        Returns:
            Reference to an artifact containing ``pseudotime`` and ``valid``.

        Raises:
            PseudotimeConvergenceError: If the solve reaches ``max_iterations``
                before it converges.
            SourceSinkLabelsError: If no selected cell, or no cell of the
                scored component, holds a source or sink label.
            TypeError: If ``ss_vec`` is not a pandas Series indexed by cell
                ID, such as an array, whose values would land on cells by
                position.
            ValueError: If ``method`` is neither ``"untruncated"`` nor
                ``"truncated"``, ``n_singular_vals`` or ``random_seed`` is
                set with ``method="untruncated"``, ``cells`` holds cells
                outside the graph's, ``ss_vec`` lacks a scored cell or
                repeats a cell ID, or the solve is not accurate enough, as
                where only links too weak for float64 join parts of the graph.
        """
        if ss_vec is not None:
            require_keyed(
                ss_vec,
                name="trajectory.pseudotime(ss_vec=)",
                remedy=keyed_values_remedy(),
            )
        invalidate_cache = bool_argument(invalidate_cache, "invalidate_cache")
        parameters = _resolve_pseudotime_parameters(
            method=method,
            n_singular_vals=n_singular_vals,
            source_sink=source_sink,
            sources=sources,
            sinks=sinks,
            ss_vec=ss_vec,
            min_max_norm_ptime=min_max_norm_ptime,
            random_seed=random_seed,
            component_policy=component_policy,
            solver_tol=solver_tol,
            max_iterations=max_iterations,
        )
        if not isinstance(graph, ArtifactRef):
            raise TypeError("graph must be an ArtifactRef")
        require_graph_kind(graph)
        cells = _cells_argument(cells)
        method = parameters["method"]
        n_singular_vals = parameters["n_singular_vals"]
        source_labels = list(parameters["sources"])
        sink_labels = list(parameters["sinks"])
        min_max_norm_ptime = parameters["min_max_norm_ptime"]
        random_seed = parameters["random_seed"]
        component_policy = parameters["component_policy"]
        solver_tol = parameters["solver_tol"]
        max_iterations = parameters["max_iterations"]
        graph_ref = graph
        graph_selection = graph_cell_selection(self.zw, graph_ref)
        stored_selection = graph_selection if cells is None else cells
        graph_indices = read_stored_selection_indices(
            self.zw,
            graph_selection,
            kind="cell_selection",
            scope="datastore",
            assay=None,
            table_path="cellData",
        )
        selected_cell_indices, places = self._cells_of_graph(
            stored_selection, graph_selection, graph_indices
        )
        _refuse_cells_outside_the_graph(places)

        n_graph_cells = self._get_graph_ncells_k(self._graph_location(graph_ref))[0]
        if n_graph_cells == 0:
            raise ValueError("No cells were selected for pseudotime scoring")
        n_cells = len(selected_cell_indices)
        held = graph_indices.nbytes + (
            0 if places is None else selected_cell_indices.nbytes + places.nbytes
        )
        ids = self.cells._get_array("ids")
        # Beside the loaded graph, the call numbers its components, takes the
        # scored component's graph, fingerprints the IDs of an ss_vec
        # snapshot, and solves on that graph. The graph's load is checked
        # first, beside what the source/sink input leaves held: the vector,
        # or the codes of the listed labels, and the source cells; reading
        # that input is checked on its own.
        snapshot_bytes = (
            0
            if ss_vec is None
            else text_read_bytes(ids, n_cells)
            + fixed_text_bytes(n_cells, text_width(ids))
        )
        self._require_graph_load_budget(
            graph_ref,
            symmetric=True,
            upper_only=False,
            held_bytes=held + n_cells * ((4 if ss_vec is None else 8) + 1),
            working_bytes=lambda cells, load: _pseudotime_working_bytes_impl(
                n_cells,
                load.heldBytes,
                load.maxEntries,
                subgraph=places is not None,
                method=method,
                n_modes=n_singular_vals,
                snapshot_bytes=snapshot_bytes,
            ),
            work="Calculating a pseudotime",
        )
        # The source/sink input is read and checked before the graph, and
        # only the vector or which listed label each cell holds stays.
        ledger = MemoryLedger(
            self.resources.memoryBytes,
            "Calculating a pseudotime",
            codec_threads=self.nthreads,
        )
        ledger.hold("the cells of the pseudotime and its graph", held)
        cell_values: pd.Series | np.ndarray
        if ss_vec is not None:
            ledger.peak(
                "the cells' IDs and ss_vec keyed by them",
                cell_id_alignment_bytes(ids, n_cells, len(ss_vec)),
            )
            scored_ids = self._cell_ids_at(selected_cell_indices)
            aligned_source_sink = align_to_cell_ids(
                ss_vec,
                scored_ids,
                name="trajectory.pseudotime(ss_vec=)",
                cells=f"the {scored_ids.size} cells that the pseudotime scores",
                remedy=keyed_values_remedy(),
                leave_out_others=True,
            )
            owned_source_sink = np.array(aligned_source_sink.to_numpy(), copy=True)
            # The cells' IDs go before the graph is read.
            del scored_ids, aligned_source_sink
            cell_values = np.array(
                _validate_source_sink_vector_impl(
                    owned_source_sink,
                    n_cells,
                    "ss_vec",
                ),
                dtype=np.float64,
                copy=True,
            )
            del owned_source_sink
            cell_values.setflags(write=False)
            ledger.hold("the source/sink vector", cell_values.nbytes)
        else:
            assert source_sink is not None
            cell_values = pd.Series(
                self._read_listed_labels(
                    ledger,
                    source_sink,
                    [*source_labels, *sink_labels],
                    cells=stored_selection,
                    graph_cells=graph_selection,
                    places=places,
                    refusal="Source/sink labels do not match the graph selection or cells",
                    shape_refusal="Source/sink labels do not align with graph rows",
                    name="source and sink labels",
                )
            )
            _validate_source_sink_labels_impl(
                cell_values,
                source_labels,
                sink_labels,
                "the selected cells",
            )

        logger.info(f"Pseudotime scoring: loading graph {graph_ref.artifact_id}")
        graph_matrix = self._load_graph_artifact(
            graph_ref,
            symmetric=True,
            upper_only=False,
            use_k=None,
        )

        if graph_matrix.shape[0] != len(graph_indices):
            raise ValueError(
                "Graph cell count does not match its stored cell selection"
            )
        if places is not None:
            # The subgraph that the cells induce: the graph's edges among them.
            graph_matrix = graph_matrix[places][:, places].tocsr()

        component = _choose_scored_component_impl(
            graph_matrix,
            cell_values,
            sources=source_labels,
            sinks=sink_labels,
            component_policy=component_policy,
        )
        source_sink_input: ArtifactRef | np.ndarray
        if isinstance(cell_values, pd.Series):
            assert source_sink is not None
            source_sink_input = source_sink
        else:
            selected_row_ids = read_metadata_rows_chunkwise(
                self.cells,
                "ids",
                selected_cell_indices,
            )
            source_sink_input = resolve_metadata_snapshot(
                self.zw,
                values=cell_values,
                row_ids=selected_row_ids,
                operation="snapshot_pseudotime_source_sink",
                parameters={},
                inputs={"cell_selection": stored_selection},
                source_columns=["ss_vec"],
            )
            del selected_row_ids

        arguments = PseudotimeScoringArguments(
            connectivity_map=graph_ref,
            source_sink=source_sink_input,
            cell_selection=stored_selection,
            method=method,
            sources=tuple(source_labels),
            sinks=tuple(sink_labels),
            min_max_norm_ptime=min_max_norm_ptime,
            component_policy=component_policy,
            invalidate_cache=invalidate_cache,
            n_singular_vals=n_singular_vals,
            random_seed=random_seed,
            solver_tol=solver_tol,
            max_iterations=max_iterations,
        )
        record = arguments.to_record()
        artifact_scope = graph_ref.scope
        planned = plan_cell_data_artifact(
            self.zw,
            scope=artifact_scope,
            assay=graph_ref.assay,
            kind=arguments.artifact_kind,
            operation=arguments.operation,
            parameters=record.parameters,
            inputs=record.inputs,
            execution_options=record.execution_options,
            cell_selection=stored_selection,
            arrays={
                "pseudotime": ((graph_matrix.shape[0],), "f"),
                "valid": ((graph_matrix.shape[0],), "b"),
            },
            invalidate_cache=invalidate_cache,
            required_attributes=(
                AttributeRequirement(
                    "payload_fingerprint",
                    expected_types=(str,),
                ),
            ),
            reuse_validator=lambda _ref, group: _pseudotime_payload_is_valid(
                group,
                n_cells=graph_matrix.shape[0],
                min_max_normalized=min_max_norm_ptime,
                expected_valid=component.cells,
            ),
        )
        if planned.reused:
            return planned.ref
        self._require_writable("run_pseudotime_scoring")

        ptime = _solve_pseudotime_impl(
            component,
            method=method,
            n_singular_vals=n_singular_vals,
            random_seed=random_seed,
            solver_tol=solver_tol,
            max_iterations=max_iterations,
            min_max_norm_ptime=min_max_norm_ptime,
        )
        write_cell_data_artifact(
            self.zw,
            planned,
            {
                "pseudotime": ptime,
                "valid": component.cells,
            },
            fingerprint_payload=True,
        )
        logger.info(
            f"Stored pseudotime scores for "
            f"{int(component.cells.sum())}/{len(component.cells)} cells"
        )
        return planned.ref

    @validation_scoped
    def _trajectory_load_pseudotime(
        self,
        ref: ArtifactRef,
    ) -> PseudotimeScoreResult:
        """Load pseudotime values from an explicit completed artifact.

        The result also gives each cell's connected component of the graph,
        numbered by decreasing size, and the components' cell counts, which
        the loader computes from the stored graph without storing them. For
        a pseudotime of some of the graph's cells, these are the components
        of the subgraph that those cells induce.
        """
        return self._load_pseudotime_scoring_with_graph(ref).pseudotime

    def _require_component_numbering_budget(
        self,
        graph: ArtifactRef,
        *,
        held_bytes: int,
        subgraph: bool,
        work: str,
        later_bytes: Callable[[int, GraphLoadMemory], int] | None = None,
        later_item: str | None = None,
    ) -> None:
        """Refuse, before ``graph`` is read, a load to number its components that does not fit.

        The call holds ``held_bytes`` throughout. Loading the graph forms its
        fuzzy union, and numbering the components of the union, or of the
        subgraph that some of its cells induce, copies it.
        ``later_bytes(n_cells, load)`` is what the call needs in a later step,
        which the check names when it is more, so that one refusal names a
        budget that runs the call, for ``later_item`` where the call names
        that step.
        """
        if self._get_graph_ncells_k(self._graph_location(graph))[0] == 0:
            # A graph of no cells holds nothing to load, and the loaders
            # refuse it in their own words.
            return
        self._require_graph_load_budget(
            graph,
            symmetric=True,
            upper_only=False,
            held_bytes=held_bytes,
            working_bytes=lambda cells, load: _component_numbering_bytes_impl(
                cells, load.heldBytes, load.maxEntries, subgraph=subgraph
            ),
            work=work,
            later_bytes=later_bytes,
            later_item=later_item,
        )

    def _load_pseudotime_scoring_with_graph(
        self,
        ref: ArtifactRef,
        *,
        held_bytes: int = 0,
        later_bytes: Callable[[int, GraphLoadMemory], int] | None = None,
        later_item: str | None = None,
        work: str = "Loading a pseudotime",
    ) -> _ScoredGraph:
        """Load pseudotime values and the symmetric graph used to validate them.

        The graph is the subgraph of the pseudotime's cells when it scores
        some of its graph's cells. Validation numbers the graph's connected
        components, which the result returns with the values. The
        pseudotime's source and sink input is read and checked first, beside
        the ``held_bytes`` that the caller holds, and only what numbering the
        components needs of it stays: which listed label each cell holds, or
        the stored vector. The load of the graph is then checked against the
        memory budget before the graph is read, beside them, or against the
        ``later_bytes`` that the caller needs after the load, when more, which
        a refusal names as ``later_item``. ``work`` names the call in
        refusals.
        """
        if not isinstance(ref, ArtifactRef):
            raise TypeError("ref must be an ArtifactRef")
        if ref.kind != "pseudotime":
            raise ValueError("ref must be a pseudotime artifact")
        status = inspect_artifact(self.zw, ref)
        if (
            not status.exists
            or not status.complete
            or status.operation != "run_pseudotime_scoring"
        ):
            raise ValueError("Pseudotime artifact is unavailable or invalid")
        inputs = status.inputs or {}
        parameters = status.parameters or {}
        _require_exact_record_keys(inputs, _PSEUDOTIME_INPUTS, "Pseudotime inputs")
        _require_exact_record_keys(
            parameters,
            _pseudotime_parameter_names(parameters),
            "Pseudotime parameters",
        )
        try:
            validated_parameters = _validate_pseudotime_parameters(parameters)
        except (TypeError, ValueError) as exc:
            raise ValueError("Pseudotime parameters are malformed") from exc
        graph = parse_artifact_ref(
            inputs.get("connectivity_map"), "Pseudotime graph input"
        )
        selection = parse_artifact_ref(
            inputs.get("cell_selection"),
            "Pseudotime cell selection input",
        )
        source_sink = parse_artifact_ref(
            inputs.get("source_sink"),
            "Pseudotime source/sink input",
        )
        graph_selection = graph_cell_selection(self.zw, graph)
        if ref.scope != graph.scope or ref.assay != graph.assay:
            raise ValueError("Pseudotime artifact does not share its graph scope")
        graph_indices = read_stored_selection_indices(
            self.zw,
            graph_selection,
            kind="cell_selection",
            scope="datastore",
            assay=None,
            table_path="cellData",
        )
        # A pseudotime scores its graph's cells, or some of them.
        selected_indices, places = self._cells_of_graph(
            selection, graph_selection, graph_indices
        )
        if places is not None and bool(np.any(places < 0)):
            raise ValueError("Pseudotime graph and cell selection do not match")
        n_cells = len(selected_indices)
        min_max_normalized = validated_parameters["min_max_norm_ptime"]
        component_policy = cast(
            Literal["largest", "sources", "error"],
            validated_parameters["component_policy"],
        )
        raw_sources = list(validated_parameters["sources"])
        raw_sinks = list(validated_parameters["sinks"])
        held = (
            held_bytes
            + graph_indices.nbytes
            + (0 if places is None else selected_indices.nbytes + places.nbytes)
        )
        by_vector = not raw_sources and not raw_sinks
        # The graph's load is checked first, beside what the source/sink
        # input leaves held: the stored vector, or the codes of the listed
        # labels, and the source cells; reading that input is checked on its own.
        self._require_component_numbering_budget(
            graph,
            held_bytes=held + n_cells * ((8 if by_vector else 4) + 1),
            subgraph=places is not None,
            work=work,
            later_bytes=later_bytes,
            later_item=later_item,
        )
        ledger = MemoryLedger(
            self.resources.memoryBytes, work, codec_threads=self.nthreads
        )
        ledger.hold("the cells of the pseudotime and its graph", held)
        source_labels: pd.Series | None = None
        if by_vector:
            source_status = inspect_artifact(self.zw, source_sink)
            source_inputs = source_status.inputs or {}
            source_parameters = source_status.parameters or {}
            if (
                source_sink.kind != "metadata_snapshot"
                or source_sink.scope != "datastore"
                or source_sink.assay is not None
                or source_status.operation != "snapshot_pseudotime_source_sink"
                or set(source_inputs)
                != {
                    "cell_selection",
                    "ordered_row_ids_fingerprint",
                    "values_fingerprint",
                }
                or set(source_parameters) != {"shape"}
                or source_parameters.get("shape") != [n_cells]
                or source_inputs.get("cell_selection") != selection.to_dict()
            ):
                raise ValueError("Pseudotime source/sink snapshot is invalid")
            before = ledger.held_bytes
            resolved = resolve_cell_aligned_artifact(
                self.zw, source_sink, ndim=None, ledger=ledger
            )
            # The record names the pseudotime's cells as the vector's.
            source_values = resolved.values
            source_missing = resolved.missing_mask
            del resolved
            source_vector = np.array(
                _validate_source_sink_vector_impl(
                    source_values,
                    n_cells,
                    "stored source/sink vector",
                ),
                dtype=np.float64,
            )
            del source_values
            ids = self.cells._get_array("ids")
            # The cells' IDs are fingerprinted a stored chunk at a time.
            ledger.peak(
                "the IDs of the pseudotime's cells",
                text_read_bytes(ids, min(n_cells, int(ids.chunks[0]))),
            )
            if (
                source_missing is not None
                or source_inputs.get("ordered_row_ids_fingerprint")
                != fingerprint_stored_rows(ids, selected_indices)
                or source_inputs.get("values_fingerprint")
                != fingerprint_array(source_vector)
            ):
                raise ValueError("Pseudotime source/sink snapshot is invalid")
            del source_missing
            ledger.release(ledger.held_bytes - before)
            ledger.hold("the source/sink vector", source_vector.nbytes)
            source_cells = source_vector < 0
        else:
            source_labels = pd.Series(
                self._read_listed_labels(
                    ledger,
                    source_sink,
                    [*raw_sources, *raw_sinks],
                    cells=selection,
                    graph_cells=graph_selection,
                    places=places,
                    refusal="Pseudotime source/sink input uses a different selection",
                    shape_refusal="Pseudotime source/sink labels must be one-dimensional",
                    name="pseudotime's source and sink labels",
                )
            )
            _validate_source_sink_labels_impl(
                source_labels,
                raw_sources,
                raw_sinks,
                "the stored pseudotime cells",
            )
            source_cells = source_labels.isin(raw_sources).to_numpy(dtype=bool)
        graph_matrix = self._load_graph_artifact(
            graph,
            symmetric=True,
            upper_only=False,
            use_k=None,
        )
        if graph_matrix.shape != (len(graph_indices), len(graph_indices)):
            raise ValueError("Pseudotime graph does not match its stored selection")
        if places is not None:
            graph_matrix = graph_matrix[places][:, places].tocsr()
        component, component_sizes, scored_component = _pseudotime_components_impl(
            graph_matrix,
            selected_indices,
            component_policy,
            source_cells=source_cells if component_policy == "sources" else None,
        )
        expected_valid = component == scored_component
        group = as_zarr_group(self.zw[status.path], name=status.path)
        if not _pseudotime_payload_is_valid(
            group,
            n_cells=n_cells,
            min_max_normalized=min_max_normalized,
            expected_valid=expected_valid,
        ):
            raise ValueError("Pseudotime artifact payload is invalid")
        # The validated payload has no missing masks and uses the recorded selection.
        values, _, _ = _load_cell_artifact_values(
            self.zw,
            ref,
            value_name="pseudotime",
        )
        valid, _, _ = _load_cell_artifact_values(
            self.zw,
            ref,
            value_name="valid",
        )
        if source_labels is not None:
            _validate_source_sink_labels_impl(
                source_labels.iloc[np.flatnonzero(expected_valid)].reset_index(
                    drop=True
                ),
                raw_sources,
                raw_sinks,
                "the stored pseudotime's scored component",
                missing_from="scored component",
                component_sizes=component_sizes,
            )
        result = PseudotimeScoreResult(
            ref=ref,
            graph=graph,
            cell_selection=selection,
            values=np.asarray(values, dtype=np.float64),
            valid=np.asarray(valid, dtype=bool),
            component=component,
            component_sizes=component_sizes,
        )
        return _ScoredGraph(
            pseudotime=result,
            graph=graph_matrix,
            graph_selection=graph_selection,
            places=places,
        )

    def _load_fate_direction(
        self,
        graph: ArtifactRef,
        direction: ArtifactRef | pd.Series,
        *,
        held_bytes: int = 0,
        later_bytes: Callable[[int, GraphLoadMemory], int] | None = None,
        later_item: str | None = None,
        work: str = "Loading a direction score",
        call: str = "trajectory.fate",
    ) -> tuple[_FateDirection, csr_matrix]:
        """Read a direction score of a graph's cells, with the symmetric graph.

        Numbering the graph's components checks that the score covers whole
        components; the fate solve needs the same graph, so it is loaded once.
        The score is read first, beside the ``held_bytes`` that the caller
        holds, and its read is charged; a score keyed by cell ID charges the
        cells' IDs, which go before the graph is read. The load is checked
        against the memory budget before the graph is read, beside the
        scores, or against the ``later_bytes`` that the caller needs after the
        load, when more, which a refusal names as ``later_item``. ``work``
        names the call in refusals, and ``call`` the public call whose
        ``direction`` a refused Series was.
        """
        require_graph_kind(graph)
        selection = graph_cell_selection(self.zw, graph)
        selected_cell_indices = read_stored_selection_indices(
            self.zw,
            selection,
            kind="cell_selection",
            scope="datastore",
            assay=None,
            table_path="cellData",
        )
        n_cells = len(selected_cell_indices)
        # The graph's load is checked first, beside the scores that the call
        # keeps, up to a float64 value and a missing flag a cell; reading
        # them is checked on its own.
        self._require_component_numbering_budget(
            graph,
            held_bytes=held_bytes + selected_cell_indices.nbytes + 9 * n_cells,
            subgraph=False,
            work=work,
            later_bytes=later_bytes,
            later_item=later_item,
        )
        ledger = MemoryLedger(
            self.resources.memoryBytes, work, codec_threads=self.nthreads
        )
        ledger.hold("the cells of the graph", held_bytes + selected_cell_indices.nbytes)
        if isinstance(direction, ArtifactRef):
            if direction.kind == "pseudotime":
                raise ValueError(
                    "A pseudotime directs a fate map as pseudotime, which records "
                    "the graph that it scored; direction takes other per-cell scores"
                )
            if cell_value_spec(direction.kind).categorical:
                raise ValueError(
                    f"direction must hold real values, and {direction.kind} "
                    "artifacts hold labels"
                )
            resolved = resolve_cell_aligned_artifact(
                self.zw, direction, ndim=None, ledger=ledger
            )
            values = resolved.values
            missing = resolved.missing_mask
            direction_selection = resolved.source_cell_selection
            del resolved
            if direction_selection != selection:
                raise ValueError(
                    "Direction scores do not match the graph's cell selection"
                )
        else:
            ledger.peak(
                "the cells' IDs and the direction scores keyed by them",
                cell_id_alignment_bytes(
                    self.cells._get_array("ids"), n_cells, len(direction)
                ),
            )
            graph_ids = self._cell_ids_at(selected_cell_indices)
            aligned = align_to_cell_ids(
                direction,
                graph_ids,
                name=f"{call}(direction=)",
                cells=f"the {graph_ids.size} cells of the graph",
                remedy=keyed_values_remedy(),
                leave_out_others=True,
            )
            # A nullable numeric Series leaves its missing values unscored.
            numeric = pd.api.types.is_numeric_dtype(
                aligned.dtype
            ) and not pd.api.types.is_bool_dtype(aligned.dtype)
            values = (
                aligned.to_numpy(dtype=np.float64, na_value=np.nan)
                if numeric
                else aligned.to_numpy()
            )
            missing = None
            # The cells' IDs go before the graph is read.
            del graph_ids, aligned
        graph_matrix = self._load_graph_artifact(
            graph,
            symmetric=True,
            upper_only=False,
            use_k=None,
        )
        if graph_matrix.shape[0] == 0:
            raise ValueError("No cells were selected for fate mapping")
        if graph_matrix.shape[0] != len(selected_cell_indices):
            raise ValueError(
                "Graph cell count does not match its stored cell selection"
            )
        component, component_sizes, _ = _pseudotime_components_impl(
            graph_matrix,
            selected_cell_indices,
            "largest",
        )
        directed = _FateDirection(
            graph=graph,
            cell_selection=selection,
            scores=_direction_scores_impl(values, missing, component),
            component=component,
            component_sizes=component_sizes,
            scored_cells="the cells with a direction score",
        )
        return directed, graph_matrix

    def _direction_snapshot(
        self,
        ledger: MemoryLedger,
        scores: np.ndarray,
        selection: ArtifactRef,
    ) -> ArtifactRef:
        """Save a direction score given as a Series as a snapshot of the graph's cells.

        ``scores`` holds the score of each cell of ``selection``, NaN where it
        has none. Reading the cells' IDs is charged to ``ledger`` for a
        moment. A fate map and a state search save one snapshot for one
        score, so a Series passed to both directs one walk.
        """
        n_cells = len(scores)
        ids = self.cells._get_array("ids")
        ledger.peak(
            "the cells' IDs of the direction's snapshot",
            text_read_bytes(ids, n_cells) + fixed_text_bytes(n_cells, text_width(ids)),
        )
        selected_row_ids = read_metadata_rows_chunkwise(
            self.cells,
            "ids",
            read_stored_selection_indices(
                self.zw,
                selection,
                kind="cell_selection",
                scope="datastore",
                assay=None,
                table_path="cellData",
            ),
        )
        return resolve_metadata_snapshot(
            self.zw,
            values=scores,
            row_ids=selected_row_ids,
            operation="snapshot_fate_direction",
            parameters={},
            inputs={"cell_selection": selection},
            source_columns=["direction"],
        )

    @validation_scoped
    def _trajectory_fate(
        self,
        pseudotime: ArtifactRef | None = None,
        sink_labels: ArtifactRef | None = None,
        *,
        sinks: list[Any] | None = None,
        graph: ArtifactRef | None = None,
        direction: ArtifactRef | pd.Series | None = None,
        beta: float = 10.0,
        solver_tol: float = 1e-6,
        max_iterations: int = 1000,
        invalidate_cache: bool = False,
    ) -> ArtifactRef:
        """Compute fate probabilities of a walk that a pseudotime or a score directs.

        Each cell's probability of each fate is the probability that a random
        walk on the graph from the cell is absorbed first by that fate's sink
        cells. The walk is directed: an edge to a cell of lower pseudotime
        keeps ``2 / (1 + exp(beta * d))`` of its weight, where ``d`` is the
        drop in pseudotime rescaled to [0, 1].

        A pseudotime directs the walk on the graph that it scored, its graph or
        the subgraph of the cells that it was given as ``cells``, and the map
        covers the cells that it scored. ``direction`` takes any per-cell score
        in its place, higher meaning later, such as a pseudotime that another
        tool computed or the ``cell_potency`` artifact of
        :meth:`~cytearc.datastore.namespaces.ScoresAccessor.potency`, which
        names no source, with the ``graph`` to walk on; the walk is biased by
        the score exactly as by a pseudotime. A direction score scores the cells
        where it holds a finite value. Those cells must make up whole connected
        components of the graph, as a pseudotime's do, and the map covers those
        of them in components that hold a sink. Other components stay out of
        the map, with a warning when the score covers them. A walk stays in
        its component, so a cell's probability is 0 for each sink without a
        cell in the cell's component. A score given as
        an array is saved as a snapshot of the graph's cells, which the fate
        map records as its direction. The lineage analyses of a map that a
        score directs, such as :meth:`curves` and :meth:`lineage_markers`,
        order its cells by the score in place of a pseudotime.

        Args:
            pseudotime: Explicit pseudotime artifact, which directs the walk on
                the graph that it scored. Leave it out with ``direction``.
            sink_labels: Explicit cell-label artifact of the pseudotime's
                cells or of its graph's cells, or with ``direction`` of the
                cells of ``graph``.
            sinks: Ordered sink labels. Every matching selected cell becomes a
                   fate boundary.
            graph: Explicit connectivity-map or integrated-graph artifact to
                walk on, required with ``direction`` and only with it.
            direction: Per-cell score that directs the walk in place of a
                pseudotime, higher meaning later: a cell-aligned artifact of
                real values over the graph's cells, other than a pseudotime,
                or a pandas Series indexed by cell ID, aligned to the graph's
                cells by ID; values of other cells are left out. A missing or
                non-finite value leaves a cell unscored.
            beta: Strength of the penalty applied to backward graph edges.
            solver_tol: The most that a probability may be off, beside the
                rounding of float32.
            max_iterations: The most iterations of GMRES for one sink, and for
                the expected number of steps of the walk, which a map of two
                sinks or more solves first.

        Returns:
            Reference to an artifact containing ``probabilities`` and ``valid``.

        Raises:
            RuntimeError: If the solve cannot show that each probability is
                within ``solver_tol``, as where the walk takes very many steps
                to a sink.
            SourceSinkLabelsError: If no selected cell, or no cell that the
                pseudotime or the direction scores, holds a sink label.
            TypeError: If ``direction`` is neither an artifact reference nor
                a pandas Series indexed by cell ID, such as an array, whose
                values would land on cells by position.
            ValueError: If neither or both of ``pseudotime`` and
                ``direction`` are given, ``graph`` comes without
                ``direction``, the direction scores some cells of a graph
                component and leaves others unscored, or a Series lacks a cell
                of the graph or repeats a cell ID.
        """
        invalidate_cache = bool_argument(invalidate_cache, "invalidate_cache")
        if sinks is None:
            raise ValueError("sinks must be provided")
        if not isinstance(sinks, list):
            raise TypeError("sinks must be a list")
        if not sinks:
            raise ValueError("At least one sink label must be provided")
        validated_parameters = _validate_fate_parameters(
            {
                "sinks": sinks,
                "beta": beta,
                "solver_tol": solver_tol,
                "max_iterations": max_iterations,
            }
        )
        requested_sink_labels = tuple(validated_parameters["sinks"])
        beta = validated_parameters["beta"]
        solver_tol = validated_parameters["solver_tol"]
        max_iterations = validated_parameters["max_iterations"]
        if direction is None:
            if graph is not None:
                raise ValueError(
                    "graph applies only with direction; a pseudotime directs the "
                    "walk on the graph that it scored"
                )
            if pseudotime is None:
                raise ValueError(
                    "Provide a pseudotime, or a direction score with its graph"
                )
            if not isinstance(pseudotime, ArtifactRef):
                raise TypeError("pseudotime must be an ArtifactRef")
        else:
            if pseudotime is not None:
                raise ValueError(
                    "Provide either a pseudotime or a direction score, not both"
                )
            if graph is None:
                raise ValueError("graph is required with direction")
            if not isinstance(graph, ArtifactRef):
                raise TypeError("graph must be an ArtifactRef")
            if not isinstance(direction, ArtifactRef):
                require_keyed(
                    direction,
                    name="trajectory.fate(direction=)",
                    remedy=keyed_values_remedy(),
                )
        if sink_labels is None:
            raise ValueError("sink_labels must be provided")
        if not isinstance(sink_labels, ArtifactRef):
            raise TypeError("sink_labels must be an ArtifactRef")
        # Validating what directs the walk loads its symmetric graph, which is
        # the same graph the fate solve needs, so it is loaded only once. Sink
        # labels may hold the cells that the map covers or the graph's cells,
        # which are the same cells for a direction score.
        # The solve, beside the graph of the mapped cells, is sized from the
        # graph's load and checked with it, so that one refusal names a
        # budget that maps the fates.
        n_sinks = len(requested_sink_labels)

        def solving(cells: int, load: GraphLoadMemory) -> int:
            return _fate_mapping_bytes_impl(
                cells, load.heldBytes, load.maxEntries, n_sinks
            )

        if direction is None:
            assert pseudotime is not None
            scored = self._load_pseudotime_scoring_with_graph(
                pseudotime, later_bytes=solving, work="Mapping fates"
            )
            directed = _FateDirection.of_pseudotime(scored.pseudotime)
            graph_matrix = scored.graph
            graph_selection = scored.graph_selection
            places = scored.places
            del scored
            selection_refusal = (
                "Sink labels do not match the pseudotime cell selection or its graph's"
            )
        else:
            assert graph is not None
            directed, graph_matrix = self._load_fate_direction(
                graph, direction, later_bytes=solving, work="Mapping fates"
            )
            graph_selection = directed.cell_selection
            places = None
            selection_refusal = "Sink labels do not match the graph's cell selection"
        graph_ref = directed.graph
        stored_selection = directed.cell_selection
        scores = directed.scores
        n_cells = len(scores)
        # The sink labels are read beside the graph that the solve needs, and
        # only which sink each cell holds stays.
        ledger = MemoryLedger(
            self.resources.memoryBytes, "Mapping fates", codec_threads=self.nthreads
        )
        ledger.hold(
            "the graph and what directs the walk",
            graph_matrix.data.nbytes
            + graph_matrix.indices.nbytes
            + graph_matrix.indptr.nbytes
            + scores.nbytes
            + directed.component.nbytes
            + (0 if places is None else places.nbytes),
        )
        sink_values = self._read_listed_labels(
            ledger,
            sink_labels,
            list(requested_sink_labels),
            cells=stored_selection,
            graph_cells=graph_selection,
            places=places,
            refusal=selection_refusal,
            shape_refusal="Sink labels must be one-dimensional",
            name="sink labels",
        )
        # The solve runs on the scored cells alone, so each sink needs some.
        groups = _sink_groups_impl(pd.Series(sink_values), requested_sink_labels)
        mapped = _choose_mapped_cells_impl(
            scores,
            directed.component,
            directed.component_sizes,
            groups,
            requested_sink_labels,
            scored_cells=directed.scored_cells,
        )
        sinkless = ~np.isnan(scores) & ~mapped
        if sinkless.any():
            # Only a direction score can cover a component without a sink: a
            # pseudotime scores one component, which holds every sink.
            sizes = np.bincount(directed.component[sinkless])
            logger.warning(
                f"Fate mapping: the direction scores {int(sinkless.sum())} cells in "
                f"graph components without a sink, of sizes "
                f"{sorted(sizes[sizes > 0].tolist(), reverse=True)}, which stay out "
                "of the fate map"
            )
        if direction is not None and not isinstance(direction, ArtifactRef):
            direction = self._direction_snapshot(ledger, scores, stored_selection)

        arguments = FateMappingArguments(
            connectivity_map=graph_ref,
            pseudotime=pseudotime,
            direction=direction,
            sink_labels=sink_labels,
            cell_selection=stored_selection,
            sinks=requested_sink_labels,
            beta=beta,
            solver_tol=solver_tol,
            max_iterations=max_iterations,
            invalidate_cache=invalidate_cache,
        )
        record = arguments.to_record()
        planned = plan_cell_data_artifact(
            self.zw,
            scope=graph_ref.scope,
            assay=graph_ref.assay,
            kind=arguments.artifact_kind,
            operation=arguments.operation,
            parameters=record.parameters,
            inputs=record.inputs,
            execution_options=record.execution_options,
            cell_selection=stored_selection,
            arrays={
                "probabilities": (
                    (n_cells, len(requested_sink_labels)),
                    "f",
                ),
                "valid": ((n_cells,), "b"),
            },
            invalidate_cache=invalidate_cache,
            required_attributes=(
                AttributeRequirement(
                    "payload_fingerprint",
                    expected_types=(str,),
                ),
            ),
            reuse_validator=lambda _ref, group: _fate_payload_is_valid(
                group,
                n_cells=n_cells,
                n_sinks=len(requested_sink_labels),
                expected_valid=mapped,
                sink_values=sink_values,
                sink_labels=requested_sink_labels,
            ),
        )
        if planned.reused:
            return planned.ref
        self._require_writable("run_fate_mapping")
        logger.info(f"Fate mapping: solving on graph {graph_ref.artifact_id}")
        cells = _cells_by_score_impl(scores, mapped)
        retained_graph = _graph_of_components_impl(graph_matrix, cells)
        del graph_matrix
        needed = _fate_mapping_bytes_impl(
            retained_graph.shape[0],
            retained_graph.data.nbytes
            + retained_graph.indices.nbytes
            + retained_graph.indptr.nbytes,
            retained_graph.nnz,
            n_sinks,
        )
        if needed > self.memoryBytes:
            raise MemoryBudgetError(
                f"Fate mapping needs about {needed} bytes of memory with the graph "
                "of its mapped cells, which exceeds the memory budget of "
                f"{self.memoryBytes} bytes.",
                needed_bytes=needed,
                budget_bytes=int(self.memoryBytes),
                item="the fate solver",
                remedy="compute the pseudotime or the direction score on fewer cells",
            )
        # The graph was loaded for this call, so the solve may overwrite it.
        retained_probabilities = _solve_fates_impl(
            retained_graph,
            scores[cells],
            directed.component[cells],
            groups[cells],
            requested_sink_labels,
            beta=beta,
            solver_tol=solver_tol,
            max_iterations=max_iterations,
        )
        probabilities = np.full(
            (n_cells, len(requested_sink_labels)),
            np.nan,
            dtype=retained_probabilities.dtype,
        )
        probabilities[cells] = retained_probabilities
        write_cell_data_artifact(
            self.zw,
            planned,
            {
                "probabilities": probabilities,
                "valid": mapped,
            },
            fingerprint_payload=True,
        )
        logger.info(
            f"Stored fate probabilities for {len(requested_sink_labels)} sinks "
            f"across {int(mapped.sum())}/{len(mapped)} cells"
        )
        return planned.ref

    @validation_scoped
    def _trajectory_load_fate(
        self,
        ref: ArtifactRef,
    ) -> FateMappingResult:
        """Load fate probabilities from an explicit completed artifact."""
        return self._load_fate_inputs(ref).fate

    def _state_label_codes(
        self, labels: ArtifactRef, selection: ArtifactRef
    ) -> tuple[np.ndarray, list[Any]]:
        """Read the labels that name states, as each cell's code and the labels in natural order.

        The labels must hold the cells of ``selection``, the graph's. A cell
        without a label has code -1. Reading and coding them are charged to a
        ledger of the memory budget; only the codes stay.
        """
        if not isinstance(labels, ArtifactRef):
            raise TypeError("labels must be an ArtifactRef or None")
        ledger = MemoryLedger(
            self.resources.memoryBytes,
            "Naming the states by labels",
            codec_threads=self.nthreads,
        )
        resolved = resolve_cell_aligned_artifact(
            self.zw, labels, ndim=None, ledger=ledger
        )
        values = resolved.values
        missing = resolved.missing_mask
        if resolved.source_cell_selection != selection:
            raise ValueError(
                "labels must hold the cells of the graph, the cells that the "
                "state search covers"
            )
        if values.ndim != 1:
            raise ValueError("labels must hold one label per cell")
        if values.dtype.kind in "fc":
            raise ValueError(
                "labels must hold labels, such as clusters, and the "
                f"{labels.kind} artifact holds real values"
            )
        del resolved
        ledger.peak("coding the labels", listed_labels_bytes(len(values), values.dtype))
        present = (
            np.ones(len(values), dtype=bool)
            if missing is None
            else ~np.asarray(missing, dtype=bool)
        )
        if values.dtype.kind in "OSU":
            # A snapshot stores a missing text label as empty text.
            present &= np.asarray(values != values.dtype.type(), dtype=bool)
        codes = np.full(len(values), -1, dtype=np.int64)
        categories: list[Any] = []
        if present.any():
            categories, codes[present] = _cluster_codes_impl(values[present])
        return codes, categories

    @validation_scoped
    def _trajectory_states(
        self,
        graph: ArtifactRef,
        direction: ArtifactRef | pd.Series,
        *,
        n_states: int,
        labels: ArtifactRef | None = None,
        cells_per_state: int = 30,
        beta: float = 10.0,
        max_iterations: int | None = None,
        invalidate_cache: bool = False,
    ) -> ArtifactRef:
        """Find the initial and terminal states of the walk that a per-cell score directs on a graph.

        The walk is the one that :meth:`fate` takes with the same ``graph``,
        ``direction`` and ``beta``: it follows the graph's edges, and an edge
        to a cell of lower score keeps ``2 / (1 + exp(beta * d))`` of its
        weight. The search splits it into ``n_states`` metastable states,
        groups of cells that the walk enters and rarely leaves, by
        generalized robust Perron cluster analysis (Reuter et al. (2018),
        Journal of Chemical Theory and Computation 14:3579-3594,
        doi:10.1021/acs.jctc.8b00079; Reuter, Fackeldey and Weber (2019),
        Journal of Chemical Physics 150:174103, doi:10.1063/1.5064530), as
        CellRank does (Lange et al. (2022), Nature Methods 19:159-170,
        doi:10.1038/s41592-021-01346-6). Each cell gets a membership in each
        state, a cell's memberships summing to one, and the states get the
        walk between them.

        The states are ordered by their mean direction score. The first is
        the initial state. Each other state is terminal when a long walk
        spends a larger share of its time in it than the state's share of
        the cells, an enrichment above one, and intermediate otherwise.
        CellRank instead calls a state terminal when one step of the walk
        stays in it with probability at least 0.96; on the pancreas walk of
        the fate mapping tutorial every state stays with probability 0.97 or
        more, so that rule calls every state terminal. The table keeps each
        state's ``stability`` for comparison. A late intermediate state in
        which the walk slows, such as the Pre-endocrine cells before the
        endocrine fates, can also hold more than its share, so check
        terminal calls with markers. The roles need the walk to have a
        direction: at ``beta=0`` a long walk spends its time in proportion
        to the cells' degrees, so enrichment measures how densely a state's
        cells are joined rather than where the process ends.

        The ``cells_per_state`` most likely cells of each state carry its
        name in the artifact's canonical array, missing for other cells, so
        the artifact gives :meth:`fate` its ``sink_labels``, and any state can
        be a sink::

            found = ds.trajectory.load_states(states)
            fate = ds.trajectory.fate(
                sink_labels=states, graph=graph, direction=score,
                sinks=found.terminal,
            )

        The search covers the largest connected component of the graph's
        scored cells; cells of other components belong to no state, with a
        warning. Choose ``n_states`` a few above the number of populations
        that you expect along the process, and trust the terminal states
        that persist when ``n_states`` changes by one or two. A warning also
        names a last state whose eigenvalue ties the next one's, as those of
        identical parts of a walk tie, since the last state is then one mix
        of their directions among many.

        The memberships are the crispest, those whose states overlap least,
        that Nelder-Mead finds in at most ``200 * (n_states - 1)**2``
        trials, as CellRank runs it. A search of many states can stop at
        that limit before the crispness converges. Its states then depend on
        where the optimization stopped, and a small change to the graph can
        give other terminal states, so the search warns. The artifact's
        diagnostics, which ``ds.artifacts.inspect(states).diagnostics``
        returns, record the ``crispness`` and the ``crispnessOptimization``,
        ``"converged"`` or ``"stopped_at_limit"``.

        Args:
            graph: Explicit connectivity-map or integrated-graph artifact to
                walk on.
            direction: Per-cell score that directs the walk, higher meaning
                later, as :meth:`fate` takes it: a cell-aligned artifact of
                real values over the graph's cells other than a pseudotime,
                such as the ``cell_potency`` artifact of
                :meth:`~cytearc.datastore.namespaces.ScoresAccessor.potency`,
                or a pandas Series indexed by cell ID, which is saved as the
                snapshot that ``fate`` saves of it. A missing or non-finite
                value leaves a cell unscored, and the scored cells must make
                up whole connected components of the graph.
            n_states: Number of states, initial, intermediate and terminal
                together; at least 2.
            labels: Cell labels of the graph's cells, such as clusters. Each
                state takes the name of the label that most of its cells
                hold, with ``_1``, ``_2`` for repeats. Without labels, states
                are named ``1`` to ``n_states`` in the walk's order.
            cells_per_state: How many of each state's most likely cells its
                name marks.
            beta: Strength of the penalty on edges to cells of lower score,
                as in :meth:`fate`.
            max_iterations: Bound on the restarts of the eigen-solve. None
                takes SciPy's bound of ten per cell.
            invalidate_cache: Compute a new search even when one matches.

        Returns:
            Reference to a ``trajectory_states`` artifact, which
            :meth:`load_states` loads and :meth:`fate` takes as
            ``sink_labels``.

        Raises:
            TypeError: If an argument has the wrong type, such as a
                ``direction`` that is neither an artifact reference nor a
                pandas Series indexed by cell ID.
            ValueError: If an argument is out of range, ``direction`` is a
                pseudotime or holds labels, ``labels`` holds values or other
                cells, the searched cells are too few, or ``n_states`` would
                split a pair of complex conjugate eigenvalues.
            RuntimeError: If the eigen-solve does not converge within
                ``max_iterations`` or finds no invariant subspace.
            MemoryBudgetError: If the search does not fit the memory budget;
                the graph is checked before it is read.
            PermissionError: If the search must be computed and the store is
                not opened with ``zarr_mode='r+'``.
        """
        invalidate_cache = bool_argument(invalidate_cache, "invalidate_cache")
        if not isinstance(graph, ArtifactRef):
            raise TypeError("graph must be an ArtifactRef")
        require_graph_kind(graph)
        validated = _validate_states_parameters(
            {
                "n_states": n_states,
                "cells_per_state": cells_per_state,
                "beta": beta,
                **(
                    {} if max_iterations is None else {"max_iterations": max_iterations}
                ),
            }
        )
        n_states = validated["n_states"]
        if isinstance(direction, ArtifactRef):
            if direction.kind == "pseudotime":
                raise ValueError(
                    "A pseudotime cannot direct the state search, since it records "
                    "the graph that it scored; pass its values as a pandas Series "
                    "indexed by cell ID"
                )
        else:
            require_keyed(
                direction,
                name="trajectory.states(direction=)",
                remedy=keyed_values_remedy(),
            )
        if self._get_graph_ncells_k(self._graph_location(graph))[0] == 0:
            raise ValueError("The graph holds no cells, so it has no states to find")
        selection = graph_cell_selection(self.zw, graph)
        codes, categories = (
            (None, None)
            if labels is None
            else self._state_label_codes(labels, selection)
        )
        # A name is a label, or a number, with a suffix when several states
        # share it.
        name_width = len(str(n_states)) + (
            0
            if categories is None
            else 1 + max((len(str(label)) for label in categories), default=0)
        )
        directed, graph_matrix = self._load_fate_direction(
            graph,
            direction,
            held_bytes=0 if codes is None else codes.nbytes,
            # The search, then what writing its names and memberships holds
            # beside them.
            later_bytes=lambda cells, load: (
                _search_bytes_impl(
                    cells, load.heldBytes, load.maxEntries, n_states, name_width
                )
                + cell_data_write_bytes(
                    {
                        "values": ((cells,), np.dtype(f"U{name_width}")),
                        "memberships": ((cells, n_states), np.float32),
                    }
                )
            ),
            later_item="the state search",
            work="Finding states",
            call="trajectory.states",
        )
        scores = directed.scores
        n_cells = len(scores)
        scored = ~np.isnan(scores)
        # Components are numbered by decreasing size, so the lowest number of
        # a scored cell's component is the largest scored component.
        searched = directed.component == int(directed.component[scored].min())
        if not isinstance(direction, ArtifactRef):
            ledger = MemoryLedger(
                self.resources.memoryBytes,
                "Finding states",
                codec_threads=self.nthreads,
            )
            ledger.hold(
                "the graph and the direction",
                graph_matrix.data.nbytes
                + graph_matrix.indices.nbytes
                + graph_matrix.indptr.nbytes
                + scores.nbytes
                + directed.component.nbytes,
            )
            direction = self._direction_snapshot(
                ledger, scores, directed.cell_selection
            )
        arguments = TrajectoryStatesArguments(
            connectivity_map=graph,
            direction=direction,
            cell_selection=directed.cell_selection,
            n_states=n_states,
            cells_per_state=validated["cells_per_state"],
            beta=validated["beta"],
            invalidate_cache=invalidate_cache,
            labels=labels,
            max_iterations=validated.get("max_iterations"),
        )
        planned = arguments.plan(
            self.zw,
            scope=graph.scope,
            assay=graph.assay,
            invalidate_cache=invalidate_cache,
            required_arrays=(
                ArrayRequirement("values", shape=(n_cells,), dtype_kind="U"),
                ArrayRequirement(
                    _STATES_LABELS_MISSING, shape=(n_cells,), dtype_kind="b"
                ),
                ArrayRequirement(
                    "memberships", shape=(n_cells, n_states), dtype_kind="f"
                ),
                ArrayRequirement("valid", shape=(n_cells,), dtype_kind="b"),
                ArrayRequirement("state_names", shape=(n_states,), dtype_kind="U"),
                ArrayRequirement("state_labels", shape=(n_states,), dtype_kind="U"),
                ArrayRequirement("roles", shape=(n_states,), dtype_kind="U"),
                ArrayRequirement(
                    "coarse_transitions", shape=(n_states, n_states), dtype_kind="f"
                ),
                ArrayRequirement("cell_share", shape=(n_states,), dtype_kind="f"),
                ArrayRequirement("walk_share", shape=(n_states,), dtype_kind="f"),
                ArrayRequirement("direction", shape=(n_states,), dtype_kind="f"),
                ArrayRequirement("cells", shape=(n_states,), dtype_kind="i"),
                ArrayRequirement(
                    "eigenvalues", shape=(n_states + 1, 2), dtype_kind="f"
                ),
            ),
            required_attributes=(
                AttributeRequirement("payload_fingerprint", expected_types=(str,)),
            ),
            reuse_validator=lambda _ref, group: _states_payload_is_valid(
                group, n_cells=n_cells, n_states=n_states, expected_valid=searched
            ),
        )
        if not planned.reused:
            self._require_writable(arguments.operation)
            logger.info(
                f"Finding {n_states} states of {int(searched.sum())} cells on graph "
                f"{graph.artifact_id}"
            )
            component_graph = _mapped_cells_graph_impl(graph_matrix, searched)
            del graph_matrix
            found = _find_states_impl(
                component_graph,
                scores[searched],
                n_states,
                beta=validated["beta"],
                cells_per_state=validated["cells_per_state"],
                max_iterations=validated.get("max_iterations"),
                # The graph was loaded for this call, so the search may
                # normalize it in place.
                _copy_graph=False,
            )
            del component_graph
            state_labels = _state_labels_impl(
                found.cells,
                n_states,
                None if codes is None else codes[searched],
                categories,
            )
            names = np.asarray(_state_names_impl(state_labels), dtype=str)
            cell_counts = np.bincount(found.cells[found.cells >= 0], minlength=n_states)
            state_of_cell = np.full(n_cells, -1, dtype=np.int64)
            state_of_cell[searched] = found.cells
            named = state_of_cell >= 0
            values = np.full(n_cells, "", dtype=names.dtype)
            values[named] = names[state_of_cell[named]]
            memberships = np.full((n_cells, n_states), np.nan, dtype=np.float32)
            memberships[searched] = found.memberships
            write_cell_data_artifact(
                self.zw,
                planned,
                {
                    "values": values,
                    _STATES_LABELS_MISSING: ~named,
                    "memberships": memberships,
                    "valid": searched,
                    "state_names": names,
                    "state_labels": np.asarray(state_labels, dtype=names.dtype),
                    "roles": np.asarray(found.roles, dtype=str),
                    "coarse_transitions": found.coarse_transitions,
                    "cell_share": found.cell_share,
                    "walk_share": found.walk_share,
                    "direction": found.direction,
                    "cells": cell_counts.astype(np.int64),
                    "eigenvalues": np.column_stack(
                        (found.eigenvalues.real, found.eigenvalues.imag)
                    ),
                },
                fingerprint_payload=True,
                array_attributes={"values": {"missing_mask": _STATES_LABELS_MISSING}},
                diagnostics={
                    "searchedCells": int(searched.sum()),
                    "cellsLeftOut": int(n_cells - searched.sum()),
                    "terminalStates": int(found.roles.count("terminal")),
                    "statesShortOfCells": int(
                        np.count_nonzero(cell_counts < validated["cells_per_state"])
                    ),
                    "crispness": float(found.crispness),
                    "crispnessOptimization": (
                        "converged"
                        if found.optimization_converged
                        else "stopped_at_limit"
                    ),
                    "boundaryGap": _boundary_gap_impl(found.eigenvalues, n_states),
                },
            )
            logger.info(
                f"Stored {n_states} states: initial {names[0]!r}, terminal "
                f"{[str(name) for name, role in zip(names, found.roles) if role == 'terminal']}"
            )
        warn_diagnostics(
            arguments,
            inspect_artifact(self.zw, planned.ref).diagnostics,
            (*_STATES_WARNINGS, _optimization_warning(n_states)),
        )
        return planned.ref

    @validation_scoped
    def _trajectory_load_states(self, states: ArtifactRef) -> TrajectoryStatesResult:
        """Load the states of a walk from an explicit completed artifact.

        Args:
            states: A ``trajectory_states`` artifact from :meth:`states`.

        Returns:
            Each cell's state and memberships, the walk between the states,
            and the table of each state's role and scores.

        Raises:
            TypeError: If ``states`` is not an ArtifactRef.
            ValueError: If it is not a complete ``trajectory_states`` artifact
                of :meth:`states`, or its record or arrays do not match the
                contract.
        """
        if not isinstance(states, ArtifactRef):
            raise TypeError("states must be an ArtifactRef")
        if states.kind != "trajectory_states":
            raise ValueError("states must be a trajectory_states artifact")
        status = inspect_artifact(self.zw, states)
        if (
            not status.exists
            or not status.complete
            or status.operation != TrajectoryStatesArguments.operation
        ):
            raise ValueError("State-search artifact is unavailable or invalid")
        inputs = status.inputs or {}
        parameters = status.parameters or {}
        _require_exact_record_keys(
            inputs,
            frozenset(_STATES_INPUTS | (_STATES_OPTIONAL_INPUTS & set(inputs))),
            "State-search inputs",
        )
        _require_exact_record_keys(
            parameters,
            frozenset(
                _STATES_PARAMETERS | (_STATES_OPTIONAL_PARAMETERS & set(parameters))
            ),
            "State-search parameters",
        )
        validated = _validate_states_parameters(parameters)
        n_states = validated["n_states"]
        selection = parse_artifact_ref(
            inputs["cell_selection"], "State-search cell selection input"
        )
        n_cells = _selection_size(self.zw, selection)
        group = artifact_group(self.zw, states)
        # What checking and reading the stored search holds is charged before
        # either reads it.
        MemoryLedger(
            self.resources.memoryBytes,
            f"Loading the states of {n_cells} cells",
            codec_threads=self.nthreads,
        ).peak(
            "checking and reading the state search",
            _stored_states_bytes_impl(group, n_cells=n_cells, n_states=n_states),
        )
        if not _states_payload_is_valid(group, n_cells=n_cells, n_states=n_states):
            raise ValueError("State-search arrays do not match their contract")

        def stored(name: str) -> np.ndarray:
            return np.asarray(as_zarr_array(group[name], name=name)[:])

        names = tuple(str(name) for name in stored("state_names"))
        # Each cell's state as a code, without a Python string for each cell.
        labels = _listed_labels(
            stored("values"), stored(_STATES_LABELS_MISSING), names, "State labels"
        )
        coarse = stored("coarse_transitions").astype(np.float64)
        cell_share = stored("cell_share").astype(np.float64)
        walk_share = stored("walk_share").astype(np.float64)
        eigenvalues = stored("eigenvalues").astype(np.float64)
        table = pd.DataFrame(
            {
                # The label that most of a state's cells hold, None without one.
                "label": [str(label) or None for label in stored("state_labels")],
                "role": [str(role) for role in stored("roles")],
                "cells": stored("cells").astype(np.int64),
                "cell_share": cell_share,
                "walk_share": walk_share,
                "enrichment": walk_share / cell_share,
                "stability": np.diag(coarse),
                "direction": stored("direction").astype(np.float64),
            },
            index=pd.Index(names, name="state"),
        )[list(STATE_TABLE_COLUMNS)]
        labels_input = inputs.get("labels")
        return TrajectoryStatesResult(
            ref=states,
            graph=parse_artifact_ref(
                inputs["connectivity_map"], "State-search graph input"
            ),
            direction=parse_artifact_ref(
                inputs["direction"], "State-search direction input"
            ),
            cell_selection=selection,
            labels_artifact=(
                None
                if labels_input is None
                else parse_artifact_ref(labels_input, "State-search labels input")
            ),
            names=names,
            labels=labels,
            memberships=stored("memberships"),
            valid=stored("valid").astype(bool),
            coarse_transitions=coarse,
            table=table,
            eigenvalues=eigenvalues[:, 0] + 1j * eigenvalues[:, 1],
            crispness=float(status.diagnostics["crispness"]),
        )

    def _fate_map_record(self, ref: ArtifactRef) -> _FateMapRecord:
        """Read and check a fate map's record, without loading what it holds."""
        if not isinstance(ref, ArtifactRef):
            raise TypeError("ref must be an ArtifactRef")
        if ref.kind != "fate_map":
            raise ValueError("ref must be a fate_map artifact")
        status = inspect_artifact(self.zw, ref)
        if (
            not status.exists
            or not status.complete
            or status.operation != "run_fate_mapping"
        ):
            raise ValueError("Fate-map artifact is unavailable or invalid")
        inputs = status.inputs or {}
        parameters = status.parameters or {}
        directed_by_score = set(inputs) == _FATE_DIRECTION_INPUTS
        _require_exact_record_keys(
            inputs,
            _FATE_DIRECTION_INPUTS if directed_by_score else _FATE_INPUTS,
            "Fate-map inputs",
        )
        _require_exact_record_keys(parameters, _FATE_PARAMETERS, "Fate-map parameters")
        try:
            validated_parameters = _validate_fate_parameters(parameters)
        except (TypeError, ValueError) as exc:
            raise ValueError("Fate-map parameters are malformed") from exc
        graph = parse_artifact_ref(
            inputs.get("connectivity_map"), "Fate-map graph input"
        )
        sink_labels = parse_artifact_ref(
            inputs.get("sink_labels"),
            "Fate-map sink labels input",
        )
        selection = parse_artifact_ref(
            inputs.get("cell_selection"),
            "Fate-map cell selection input",
        )
        return _FateMapRecord(
            path=status.path,
            directed_by_score=directed_by_score,
            graph=graph,
            sink_labels=sink_labels,
            selection=selection,
            pseudotime=None
            if directed_by_score
            else parse_artifact_ref(
                inputs.get("pseudotime"), "Fate-map pseudotime input"
            ),
            direction=parse_artifact_ref(
                inputs.get("direction"), "Fate-map direction input"
            )
            if directed_by_score
            else None,
            sinks=list(validated_parameters["sinks"]),
        )

    @validation_scoped
    def _load_fate_inputs(
        self,
        ref: ArtifactRef,
        *,
        record: _FateMapRecord | None = None,
        held_bytes: int = 0,
        later_bytes: Callable[[int, GraphLoadMemory], int] | None = None,
        later_item: str | None = None,
        work: str | None = None,
    ) -> _FateInputs:
        """Load a fate map with the direction and sink labels that validate it.

        The direction is the fate map's pseudotime or direction score.
        Lineage operations need both again, so they keep what validation read:
        of the sink labels, which sink each cell holds. Loading the direction
        loads the graph, beside the ``held_bytes`` that the caller holds, and
        the sink labels are read once the graph is let go. ``later_bytes`` and
        ``later_item`` go to the graph's check, and ``work`` names the call in
        refusals, which otherwise name the load that refuses. ``record`` is the fate map's
        record, when the caller has read it.
        """
        if record is None:
            record = self._fate_map_record(ref)
        graph = record.graph
        sink_labels = record.sink_labels
        selection = record.selection
        raw_sinks = record.sinks
        pseudotime = record.pseudotime
        direction = record.direction
        if direction is not None:
            # The graph goes before the sink labels are read.
            directed = self._load_fate_direction(
                graph,
                direction,
                held_bytes=held_bytes,
                later_bytes=later_bytes,
                later_item=later_item,
                work=work or "Loading a direction score",
            )[0]
            if directed.cell_selection != selection:
                raise ValueError("Fate-map graph and cell selection do not match")
            # A map directed by a score covers its graph's cells.
            graph_selection, places = selection, None
        else:
            assert pseudotime is not None
            loaded = self._load_pseudotime_scoring_with_graph(
                pseudotime,
                held_bytes=held_bytes,
                later_bytes=later_bytes,
                later_item=later_item,
                work=work or "Loading a pseudotime",
            )
            pseudotime_result = loaded.pseudotime
            graph_selection, places = loaded.graph_selection, loaded.places
            # The graph goes before the sink labels are read.
            del loaded
            if (
                pseudotime_result.graph != graph
                or pseudotime_result.cell_selection != selection
            ):
                raise ValueError("Fate-map lineage does not match its pseudotime")
            directed = _FateDirection.of_pseudotime(pseudotime_result)
        if ref.scope != graph.scope or ref.assay != graph.assay:
            raise ValueError("Fate-map artifact does not share its graph scope")
        ledger = MemoryLedger(
            self.resources.memoryBytes,
            work or "Loading a fate map",
            codec_threads=self.nthreads,
        )
        ledger.hold(
            "the fate map's direction",
            held_bytes
            + directed.scores.nbytes
            + directed.component.nbytes
            + (0 if places is None else places.nbytes),
        )
        # Labels of the graph's cells are read at the fate map's cells, which
        # the pseudotime's loader found among the graph's.
        masked_sink_values = self._read_listed_labels(
            ledger,
            sink_labels,
            raw_sinks,
            cells=selection,
            graph_cells=graph_selection,
            places=places,
            refusal="Fate-map sink labels use a different cell selection",
            shape_refusal="Fate-map sink labels must be one-dimensional",
            name="fate map's sink labels",
        )
        scored = ~np.isnan(directed.scores)
        sink_cells = np.zeros(scored.shape, dtype=bool)
        for sink in raw_sinks:
            matches = np.asarray(masked_sink_values == sink)
            if (
                matches.ndim != 1
                or matches.dtype.kind != "b"
                or not matches[scored].any()
            ):
                raise ValueError("Fate-map sink labels are malformed")
            sink_cells |= matches
        n_cells = _selection_size(self.zw, selection)
        group = as_zarr_group(self.zw[record.path], name=record.path)
        if not _fate_payload_is_valid(
            group,
            n_cells=n_cells,
            n_sinks=len(raw_sinks),
            expected_valid=_fate_map_cells_impl(
                directed.scores, directed.component, sink_cells
            ),
            sink_values=masked_sink_values,
            sink_labels=raw_sinks,
        ):
            raise ValueError("Fate-map artifact payload is invalid")
        # The validated payload has no missing masks and uses the recorded selection.
        probabilities, _, _ = _load_cell_artifact_values(
            self.zw,
            ref,
            value_name="probabilities",
        )
        valid, _, _ = _load_cell_artifact_values(
            self.zw,
            ref,
            value_name="valid",
        )
        return _FateInputs(
            fate=FateMappingResult(
                ref=ref,
                graph=graph,
                pseudotime=pseudotime,
                sink_labels_artifact=sink_labels,
                cell_selection=selection,
                sink_labels=tuple(raw_sinks),
                values=np.asarray(probabilities),
                valid=np.asarray(valid, dtype=bool),
                direction=direction,
            ),
            direction=directed,
            sink_values=masked_sink_values,
            sink_cells=sink_cells,
        )

    def _lineage_axes(
        self,
        inputs: _FateInputs,
        lineages: list[Any] | tuple[Any, ...] | None,
    ) -> _LineageCells:
        """Return the scored cells, ordering, weights, and sinks of a fate map.

        The cells are ordered by the fate map's pseudotime or direction score.
        The direction and sink labels are those that validated the fate map,
        so nothing is read twice.
        """
        fate_result = inputs.fate
        lineage_labels, columns = _select_lineages_impl(
            fate_result.sink_labels, lineages
        )
        selected_cell_indices = read_stored_selection_indices(
            self.zw,
            fate_result.cell_selection,
            kind="cell_selection",
            scope="datastore",
            assay=None,
            table_path="cellData",
        )
        valid = fate_result.valid
        cell_indices = np.asarray(selected_cell_indices[valid], dtype=np.int64)
        ordering = validate_pseudotime_regressor(
            inputs.direction.scores[valid],
            len(cell_indices),
            "pseudotime artifact",
            "pseudotime validity mask",
            has_validity_column=True,
        )
        return _LineageCells(
            fate=fate_result,
            lineages=lineage_labels,
            selected_cell_indices=np.asarray(selected_cell_indices, dtype=np.int64),
            cell_indices=cell_indices,
            ordering=np.asarray(ordering, dtype=np.float64),
            weights=np.asarray(fate_result.values[valid][:, columns], dtype=np.float64),
            absorbing=inputs.sink_cells[valid],
        )

    def _lineage_coordinates(
        self,
        graph: ArtifactRef,
        coordinates: ArtifactRef | None,
        cell_selection: ArtifactRef,
    ) -> tuple[ArtifactRef, np.ndarray | None]:
        """Return the coordinates of a lineage analysis and the rows of its cells.

        The coordinates default to the graph's and hold the analysis's cells
        or the graph's. The rows mark the analysis's cells among the graph's,
        for an analysis of some of them, and are None when every row is one
        of its cells.
        """
        if coordinates is None and graph.kind == "integrated_graph":
            raise ValueError(
                "An integrated graph has no coordinates of its own; pass "
                "coordinates of the same cells, such as one assay's reduction"
            )
        graph_selection = graph_cell_selection(self.zw, graph)
        if coordinates is None:
            coordinates = resolve_native_graph_inputs(self.zw, graph).coordinates
            coordinate_selection = graph_selection
        else:
            if not isinstance(coordinates, ArtifactRef):
                raise TypeError("coordinates must be an ArtifactRef or None")
            if coordinates.kind not in NATIVE_COORDINATE_KINDS:
                raise ValueError(
                    "coordinates must be a reduction, batch_correction, "
                    "imported_coordinates, or normalized artifact"
                )
            coordinate_selection = resolve_coordinate_inputs(
                self.zw, coordinates
            ).cell_selection
            if coordinate_selection not in (cell_selection, graph_selection):
                raise ValueError(
                    "coordinates must hold the cells of the trajectory or of its graph"
                )
        if coordinate_selection == cell_selection:
            return coordinates, None
        return coordinates, self._rows_of_selection(cell_selection, graph_selection)

    def _rows_of_selection(
        self, selection: ArtifactRef, within: ArtifactRef
    ) -> np.ndarray:
        """Mark the rows of ``within``'s cells that ``selection`` holds.

        Every cell of ``selection`` must be a cell of ``within``.
        """
        places = sorted_places(
            cell_selection_indices(self.zw, selection),
            cell_selection_indices(self.zw, within),
        )
        if bool(np.any(places < 0)):
            raise ValueError(
                f"{int(np.count_nonzero(places < 0))} cells of the trajectory "
                "lie outside the cells of its coordinates"
            )
        rows = np.zeros(_selection_size(self.zw, within), dtype=bool)
        rows[places] = True
        return rows

    def _lineage_coordinate_blocks(
        self,
        data: ChunkedArray,
        *,
        message: str,
        resident_bytes: int,
        scratch_bytes_per_row: int,
        rows: np.ndarray | None = None,
    ) -> Iterator[tuple[int, np.ndarray]]:
        """Yield ``(start, block)`` row blocks of coordinates under the budget.

        ``rows`` marks the rows to read, the trajectory's cells among the
        coordinates of its graph's, and ``start`` counts only those rows.
        """
        start = 0
        for block in data._stream_blocks(
            nthreads=self.nthreads,
            msg=message,
            prefetch=None,
            row_mask=rows,
            resident_bytes=resident_bytes,
            memory_bytes=self.memoryBytes,
            scratch_bytes_per_row=scratch_bytes_per_row,
        ):
            values = np.asarray(block, dtype=np.float64)
            yield start, values
            start += values.shape[0]

    @validation_scoped
    def _trajectory_curves(
        self,
        fate: ArtifactRef,
        *,
        lineages: list[Any] | None = None,
        coordinates: ArtifactRef | None = None,
        n_points: int = 100,
        df: float = 10.0,
        batch_size: int | None = None,
        invalidate_cache: bool = False,
    ) -> ArtifactRef:
        """Fit one fate-weighted curve per lineage and place every cell on them.

        A lineage's curve is the fate-weighted mean of the cells' coordinates
        as a smooth function of their weighted pseudotime rank along the
        lineage: the share of its fate weight carried by cells earlier in
        pseudotime. Cells near a lineage's sink weigh most in its curve, and
        cells of a shared trunk shape every curve, so the curves share the
        trunk and part where the fate probabilities part. Each coordinate is a
        penalized cubic spline of the rank with ``df`` effective degrees of
        freedom (Eilers and Marx 1996), fitted to fine rank bins in one pass
        over the coordinates. These are principal curves (Hastie and Stuetzle
        1989) whose projection index stays at the pseudotime rank; their
        reprojection iterations are not run, because they fold curves into
        loops inside compact start and end clusters.

        Every scored cell is then projected orthogonally onto every curve.
        Its ``progress`` is the rank of the nearest curve point, from zero at
        the start to one at the sink, and its ``distance`` the Euclidean
        distance to it. Draw the curves with
        :meth:`~cytearc.datastore.plot_accessor.DataStorePlotAccessor.lineage_curves`
        and place other cells with
        :meth:`~cytearc.trajectory.LineageCurvesResult.project`.

        Args:
            fate: Explicit fate-map artifact. Its pseudotime, or the score
                that directs it, orders the cells and its probabilities weight
                them.
            lineages: Sink labels to fit, in order. ``None`` fits every sink.
            coordinates: Coordinates of the fate map's cells, or of its
                graph's cells, to fit the curves in. ``None`` uses the
                coordinates its graph was built on; an integrated graph has
                none, so it needs this argument. Only the fate map's cells
                are read.
            n_points: Points on each curve.
            df: Effective degrees of freedom of each coordinate's spline, from
                just above 2, a straight line, to below 32. Larger values
                follow sharper bends and noise.
            batch_size: Rows per coordinate block. ``None`` sizes blocks to
                the memory budget.
            invalidate_cache: Fit new curves even when matching ones exist.

        Returns:
            Reference to an artifact with ``points``, ``curve_pseudotime``,
            and each cell's ``progress``, ``distance``, and ``valid`` entry.
        """
        invalidate_cache = bool_argument(invalidate_cache, "invalidate_cache")
        if not isinstance(fate, ArtifactRef):
            raise TypeError("fate must be an ArtifactRef")
        batch_size = (
            None
            if batch_size is None
            else integer_argument(batch_size, "batch_size", minimum=1)
        )
        if lineages is not None and not isinstance(lineages, list):
            raise TypeError("lineages must be a list of sink labels or None")
        fate_inputs = self._load_fate_inputs(fate)
        fate_result = fate_inputs.fate
        axes = self._lineage_axes(fate_inputs, lineages)
        lineage_labels = axes.lineages
        validated = _validate_lineage_curve_parameters(
            {
                "lineages": list(lineage_labels),
                "n_points": n_points,
                "df": df,
                "fit_bins": CURVE_FIT_BINS,
                "spline_basis": CURVE_SPLINE_BASIS,
            }
        )
        n_points = validated["n_points"]
        degrees_of_freedom = validated["df"]
        selection = fate_result.cell_selection
        coordinates_ref, cell_rows = self._lineage_coordinates(
            fate_result.graph, coordinates, selection
        )
        valid = fate_result.valid
        n_cells = int(valid.shape[0])
        n_lineages = len(lineage_labels)
        data = self._coordinate_data(coordinates_ref, batch_size=batch_size)
        if not _coordinates_align(int(data.shape[0]), cell_rows, n_cells):
            raise ValueError("Coordinates do not align with the fate map's cells")
        n_dims = int(data.shape[1])
        arguments = LineageCurveArguments(
            fate=fate,
            coordinates=coordinates_ref,
            cell_selection=selection,
            lineages=lineage_labels,
            n_points=n_points,
            df=degrees_of_freedom,
            fit_bins=CURVE_FIT_BINS,
            spline_basis=CURVE_SPLINE_BASIS,
            batch_size=batch_size,
            invalidate_cache=invalidate_cache,
        )
        planned = arguments.plan(
            self.zw,
            scope=fate.scope,
            assay=fate.assay,
            invalidate_cache=invalidate_cache,
            required_arrays=(
                ArrayRequirement(
                    "points", shape=(n_lineages, n_points, n_dims), dtype_kind="f"
                ),
                ArrayRequirement(
                    "curve_pseudotime", shape=(n_lineages, n_points), dtype_kind="f"
                ),
                ArrayRequirement(
                    "progress", shape=(n_cells, n_lineages), dtype_kind="f"
                ),
                ArrayRequirement(
                    "distance", shape=(n_cells, n_lineages), dtype_kind="f"
                ),
                ArrayRequirement("valid", shape=(n_cells,), dtype_kind="b"),
            ),
            required_attributes=(
                AttributeRequirement("payload_fingerprint", expected_types=(str,)),
            ),
            reuse_validator=lambda _ref, group: _lineage_curve_payload_is_valid(
                group,
                n_cells=n_cells,
                n_lineages=n_lineages,
                n_points=n_points,
                n_dims=n_dims,
                expected_valid=valid,
            ),
        )
        if planned.reused:
            return planned.ref
        self._require_writable("fit_lineage_curves")
        # Weights, ranks, and positions per cell and lineage; the pseudotime;
        # the rank bins of every lineage; and the rows of the cells among
        # their graph's coordinates.
        resident_bytes = (
            4 * n_cells * n_lineages * 8
            + n_cells * 8
            + n_lineages * CURVE_FIT_BINS * (n_dims + 3) * 8
            + (0 if cell_rows is None else cell_rows.nbytes)
        )
        chunk_rows = min(max(n_cells, 1), _PLACEMENT_CHUNK_ROWS)
        placement_bytes = _placement_write_bytes(n_cells, n_lineages, chunk_rows)
        working_bytes = resident_bytes + placement_bytes
        if working_bytes >= self.memoryBytes:
            raise MemoryBudgetError(
                f"Lineage curves need about {working_bytes} bytes of working "
                f"memory, which exceeds the memory budget of {self.memoryBytes} "
                "bytes.",
                needed_bytes=working_bytes + 1,
                budget_bytes=int(self.memoryBytes),
                item="the lineages' weights, ranks and placement writes",
                remedy="fit fewer lineages",
            )
        # The coordinates hold every cell of the selection; unscored cells
        # carry no weight and no rank.
        ordering = np.zeros(n_cells, dtype=np.float64)
        ordering[valid] = axes.ordering
        weights = np.zeros((n_cells, n_lineages), dtype=np.float64)
        weights[valid] = axes.weights
        ranks = np.full((n_cells, n_lineages), np.nan, dtype=np.float64)
        ranks[valid] = _lineage_ranks_impl(axes.ordering, axes.weights)
        del axes, fate_result, fate_inputs
        logger.info(f"Lineage curves: fitting {n_lineages} curves in {n_dims} dims")
        fit = _fit_lineage_curves_impl(
            self._lineage_coordinate_blocks(
                data,
                message="Fitting lineage curves",
                resident_bytes=resident_bytes,
                scratch_bytes_per_row=n_dims * 8,
                rows=cell_rows,
            ),
            ranks,
            weights,
            ordering,
            n_dims=n_dims,
            n_points=n_points,
            degrees_of_freedom=degrees_of_freedom,
        )
        with artifact_transaction(self.zw, planned) as group:
            for name, values in (
                ("points", fit.points),
                ("curve_pseudotime", fit.ordering),
            ):
                output = create_zarr_dataset(
                    group, name, values.shape, np.float64, values.shape
                )
                output[...] = values
            positions = create_zarr_dataset(
                group,
                "progress",
                (chunk_rows, n_lineages),
                np.float64,
                (n_cells, n_lineages),
            )
            distances = create_zarr_dataset(
                group,
                "distance",
                (chunk_rows, n_lineages),
                np.float64,
                (n_cells, n_lineages),
            )
            # Whole chunk bands are written, so no block rewrites a chunk.
            writers = (_RowBandWriter(positions), _RowBandWriter(distances))
            for start, block in self._lineage_coordinate_blocks(
                data,
                message="Placing cells on lineage curves",
                resident_bytes=working_bytes,
                scratch_bytes_per_row=(
                    n_dims * 8 + 2 * n_lineages * 8 + projection_scratch_bytes(n_points)
                ),
                rows=cell_rows,
            ):
                stop = start + block.shape[0]
                scored = valid[start:stop]
                block_progress = np.full(
                    (block.shape[0], n_lineages), np.nan, dtype=np.float64
                )
                block_distance = np.full_like(block_progress, np.nan)
                if scored.any():
                    rows = block[scored]
                    for lineage in range(n_lineages):
                        position, distance = _project_onto_curve_impl(
                            rows,
                            fit.points[lineage],
                            fit.progress,
                            nthreads=self.nthreads,
                        )
                        block_progress[scored, lineage] = position
                        block_distance[scored, lineage] = distance
                writers[0].add(block_progress)
                writers[1].add(block_distance)
                del block_progress, block_distance
            for writer in writers:
                writer.finish()
            valid_array = create_zarr_dataset(
                group, "valid", (chunk_rows,), np.bool_, (n_cells,)
            )
            valid_array[:] = valid
            group.attrs["payload_fingerprint"] = fingerprint_stored_arrays(
                group,
                _LINEAGE_CURVE_PAYLOAD,
            )
        logger.info(f"Stored {n_lineages} lineage curves for {int(valid.sum())} cells")
        return planned.ref

    @validation_scoped
    def _trajectory_load_curves(
        self,
        ref: ArtifactRef,
    ) -> LineageCurvesResult:
        """Load lineage curves and cell positions from an explicit artifact."""
        return self._load_curves_with_fate_inputs(ref)[0]

    def _lineage_curves_record(self, ref: ArtifactRef) -> _LineageCurvesRecord:
        """Read and check lineage curves' record, without loading what they hold."""
        if not isinstance(ref, ArtifactRef):
            raise TypeError("ref must be an ArtifactRef")
        if ref.kind != "lineage_curves":
            raise ValueError("ref must be a lineage_curves artifact")
        status = inspect_artifact(self.zw, ref)
        if (
            not status.exists
            or not status.complete
            or status.operation != "fit_lineage_curves"
        ):
            raise ValueError("Lineage-curve artifact is unavailable or invalid")
        inputs = status.inputs or {}
        _require_exact_record_keys(
            inputs, _LINEAGE_CURVE_INPUTS, "Lineage-curve inputs"
        )
        try:
            parameters = _validate_lineage_curve_parameters(status.parameters or {})
        except (TypeError, ValueError) as exc:
            raise ValueError("Lineage-curve parameters are malformed") from exc
        return _LineageCurvesRecord(
            path=status.path,
            parameters=parameters,
            fate=parse_artifact_ref(inputs.get("fate"), "Lineage-curve fate input"),
            coordinates=parse_artifact_ref(
                inputs.get("coordinates"), "Lineage-curve coordinates input"
            ),
            selection=parse_artifact_ref(
                inputs.get("cell_selection"), "Lineage-curve cell selection input"
            ),
        )

    def _load_curves_with_fate_inputs(
        self,
        ref: ArtifactRef,
        *,
        record: _LineageCurvesRecord | None = None,
        fate_record: _FateMapRecord | None = None,
        later_bytes: Callable[[int, GraphLoadMemory], int] | None = None,
        later_item: str | None = None,
        work: str | None = None,
    ) -> tuple[LineageCurvesResult, _FateInputs]:
        """Load lineage curves with the fate map, direction and sink labels that validated them.

        The direction is the pseudotime of the curves' cells, or for curves
        of a fate map that a score directs, the score. Lineage membership
        needs them again, so it keeps what validation loaded. ``record`` and
        ``fate_record`` are the records of the curves and their fate map,
        when the caller has read them; ``later_bytes``, ``later_item`` and
        ``work`` go to the fate map's loader.
        """
        if record is None:
            record = self._lineage_curves_record(ref)
        parameters = record.parameters
        fate = record.fate
        coordinates = record.coordinates
        selection = record.selection
        fate_inputs = self._load_fate_inputs(
            fate,
            record=fate_record,
            later_bytes=later_bytes,
            later_item=later_item,
            work=work,
        )
        fate_result = fate_inputs.fate
        if fate_result.cell_selection != selection:
            raise ValueError("Lineage curves do not use their fate map's cells")
        if ref.scope != fate.scope or ref.assay != fate.assay:
            raise ValueError("Lineage-curve artifact does not share its fate scope")
        lineage_labels = tuple(parameters["lineages"])
        try:
            _, columns = _select_lineages_impl(
                fate_result.sink_labels, list(lineage_labels)
            )
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "Lineage-curve lineages are not sinks of the fate map"
            ) from exc
        self._lineage_coordinates(fate_result.graph, coordinates, selection)
        n_cells = int(fate_result.valid.shape[0])
        n_dims = int(
            as_zarr_array(
                artifact_group(self.zw, coordinates)["data"], name="data"
            ).shape[1]
        )
        group = as_zarr_group(self.zw[record.path], name=record.path)
        if not _lineage_curve_payload_is_valid(
            group,
            n_cells=n_cells,
            n_lineages=len(lineage_labels),
            n_points=parameters["n_points"],
            n_dims=n_dims,
            expected_valid=fate_result.valid,
        ):
            raise ValueError("Lineage-curve artifact payload is invalid")
        loaded = LineageCurvesResult(
            ref=ref,
            fate=fate,
            coordinates=coordinates,
            cell_selection=selection,
            lineages=lineage_labels,
            points=np.asarray(_stored_values(group, "points"), dtype=np.float64),
            curve_pseudotime=np.asarray(
                _stored_values(group, "curve_pseudotime"), dtype=np.float64
            ),
            progress=np.asarray(_stored_values(group, "progress"), dtype=np.float64),
            distance=np.asarray(_stored_values(group, "distance"), dtype=np.float64),
            weights=np.asarray(fate_result.values[:, columns], dtype=np.float64),
            valid=np.asarray(_stored_values(group, "valid"), dtype=bool),
        )
        return loaded, fate_inputs

    @validation_scoped
    def _trajectory_curves_in_layout(
        self,
        curves: ArtifactRef,
        layout: ArtifactRef,
        *,
        lineages: Sequence[Any] | None = None,
        df: float | None = None,
    ) -> pd.DataFrame:
        """Draw lineage curves in a two-dimensional layout, such as a UMAP, as a table.

        The curves were fitted in their own coordinates, often many reduced
        dimensions. To draw one in a layout, the layout coordinates of the
        scored cells are averaged with the lineage's fate weights in fine
        bins of the cells' progress along the curve and smoothed with the
        spline that the curves were fitted with, as Slingshot's
        ``embedCurves`` does. ``plots.lineage_curves`` draws these points
        over the layout. The call needs no plotting dependencies and saves
        nothing, so a viewer of its own can draw the curves.

        Args:
            curves: Explicit ``lineage_curves`` artifact.
            layout: A two-dimensional embedding that holds every cell of the
                curves, such as a UMAP of their graph, whichever operation
                made its cell selection. It may hold more cells, such as
                every cell of the graph when the curves follow some of them;
                only the curves' cells are read.
            lineages: Sink labels of the lineages to draw, in order, or None
                for every lineage of the curves.
            df: Effective degrees of freedom of the smoothing, greater than 2
                and less than the size of the curves' spline basis, 32 by
                default, or None for the curves' own.

        Returns:
            One row per point of each curve, lineage by lineage: ``lineage``,
            the lineage's sink label; ``point``, the point's number along the
            curve, from 0 at its start; and ``x`` and ``y``, its layout
            coordinates. Each curve has as many points as the fitted curves,
            evenly spaced in progress from the start to the sink.

        Raises:
            TypeError: If ``curves`` or ``layout`` is not an ArtifactRef, or
                ``df`` is not a real number.
            ValueError: If ``curves`` is not a complete ``lineage_curves``
                artifact, ``df`` is out of range, ``layout`` is not an
                embedding of two finite columns or lacks a cell of the
                curves, or ``lineages`` names a lineage that the curves do
                not hold, repeats one or names none.
        """
        if not isinstance(curves, ArtifactRef):
            raise TypeError("curves must be an ArtifactRef")
        if not isinstance(layout, ArtifactRef):
            raise TypeError("layout must be an ArtifactRef")
        requested_df = np.nan
        if df is not None:
            try:
                requested_df = float_argument(df, "df")
            except ValueError:
                # A value that is not finite lies outside the range below.
                requested_df = np.nan
        loaded = self._trajectory_load_curves(curves)
        parameters = _validate_lineage_curve_parameters(
            inspect_artifact(self.zw, curves).parameters or {}
        )
        spline_basis = parameters["spline_basis"]
        if df is not None and not 2.0 < requested_df < spline_basis:
            raise ValueError(f"df must be greater than 2 and less than {spline_basis}")
        degrees_of_freedom = parameters["df"] if df is None else requested_df
        if layout.kind != "embedding":
            raise ValueError("layout must identify an embedding artifact")
        layout_status = inspect_artifact(self.zw, layout)
        if not layout_status.complete:
            raise ValueError("Embedding artifact is unavailable or incomplete")
        resolved_layout = resolve_cell_aligned_artifact(self.zw, layout, ndim=2)
        # The layout's rows of the curves' cells, in the curves' order.
        rows = _layout_rows_impl(
            resolved_layout.cell_idx,
            cell_selection_indices(self.zw, loaded.cell_selection),
        )
        coordinates = np.asarray(resolved_layout.values)[rows]
        if coordinates.shape[1] != 2:
            raise ValueError(
                "Embedding must have two columns and one row per selected cell"
            )
        if coordinates.dtype.kind not in "iuf":
            raise TypeError("Embedding coordinates must be numeric")
        coordinates = coordinates.astype(np.float64, copy=False)
        if not np.isfinite(coordinates).all():
            raise ValueError("Embedding coordinates must be finite")
        chosen, columns = _select_lineages_impl(
            loaded.lineages, lineages, where="in the result"
        )
        valid = np.asarray(loaded.valid, dtype=bool)
        scored = coordinates[valid]
        n_points = int(loaded.points.shape[1])
        frames = []
        for label, column in zip(chosen, columns.tolist(), strict=True):
            points = _smooth_against_progress_impl(
                scored,
                loaded.progress[valid, column],
                loaded.weights[valid, column],
                n_points=n_points,
                degrees_of_freedom=degrees_of_freedom,
                n_bins=parameters["fit_bins"],
                n_basis=spline_basis,
            )
            frames.append(
                pd.DataFrame(
                    {
                        "lineage": label,
                        "point": np.arange(n_points),
                        "x": points[:, 0],
                        "y": points[:, 1],
                    }
                )
            )
        return pd.concat(frames, ignore_index=True)

    def _lineage_tree_clusters(
        self,
        labels: ArtifactRef,
        selection: ArtifactRef,
        graph_selection: ArtifactRef | None,
    ) -> tuple[list[Any], np.ndarray]:
        """Return the sorted cluster labels of a label artifact and each cell's code.

        The labels hold the tree's cells, ``selection``, or its graph's,
        ``graph_selection``, and are read at the tree's cells. A tree records
        no graph, so its loader passes None and takes labels of any cells
        that include the tree's.
        """
        values, label_selection, missing = _load_cell_artifact_values(self.zw, labels)
        if label_selection != selection:
            if graph_selection is not None and label_selection != graph_selection:
                raise ValueError(
                    "labels must hold the cells of the graph, or the cells "
                    "passed as cells"
                )
            rows = sorted_places(
                cell_selection_indices(self.zw, selection),
                cell_selection_indices(self.zw, label_selection),
            )
            if bool(np.any(rows < 0)):
                raise ValueError("Lineage-tree labels do not hold its cells")
            values, missing = _rows_of_cells(values, missing, rows)
        if missing is not None and np.any(missing):
            raise ValueError(
                "Every cell needs a label; pass as cells a selection of the "
                "labeled cells, or select them before building the graph"
            )
        return _cluster_codes_impl(values)

    @validation_scoped
    def _trajectory_lineage_tree(
        self,
        graph: ArtifactRef,
        labels: ArtifactRef,
        *,
        cells: ArtifactRef | None = None,
        coordinates: ArtifactRef | None = None,
        root: Any = None,
        ends: list[Any] | None = None,
        batch_size: int | None = None,
        invalidate_cache: bool = False,
    ) -> ArtifactRef:
        """Join clusters by a minimum spanning tree and propose lineages.

        This is the lineage step of Slingshot (Street et al. 2018). The
        distance between two clusters is
        ``(m_i - m_j)^T (S_i + S_j)^{-1} (m_i - m_j)`` for their mean
        coordinates ``m`` and covariances ``S``, using the diagonal where
        ``S_i + S_j`` is singular. A minimum spanning tree joins the clusters,
        and the paths from ``root`` to the other leaves propose lineages.
        ``ends`` makes clusters leaves: the tree first spans the others, then
        each end joins its nearest cluster.

        A tree must join every cluster, so similar terminal clusters can be
        chained through one another and the result depends on clustering
        resolution. Treat leaves as candidate sinks to check with markers
        before passing them to :meth:`fate`.

        Args:
            graph: Explicit graph artifact; its cells are the tree's cells,
                unless ``cells`` names some of them.
            labels: Explicit cell-label artifact of the graph's cells, or of
                ``cells``, such as ``cluster_labels``. Every cell of the tree
                needs a label.
            cells: Cell-selection artifact of some of the graph's cells to
                build the tree over, such as the cells of some clusters, or
                None for every cell of the graph. It becomes the tree's cell
                selection, and only these cells' labels and coordinates are
                read.
            coordinates: Coordinates of the graph's cells, or of ``cells``.
                ``None`` uses the coordinates the graph was built on; an
                integrated graph has none, so it needs this argument.
            root: Cluster label that starts the lineages, or ``None`` for an
                unrooted tree without lineages.
            ends: Cluster labels to hold as leaves.
            batch_size: Rows per coordinate block. ``None`` sizes blocks to
                the memory budget.
            invalidate_cache: Build a new tree even when a matching one exists.

        Returns:
            Reference to a ``lineage_tree`` artifact.

        Raises:
            ValueError: If ``cells`` holds cells outside the graph's.
        """
        invalidate_cache = bool_argument(invalidate_cache, "invalidate_cache")
        if not isinstance(graph, ArtifactRef):
            raise TypeError("graph must be an ArtifactRef")
        if not isinstance(labels, ArtifactRef):
            raise TypeError("labels must be an ArtifactRef")
        require_graph_kind(graph)
        cells = _cells_argument(cells)
        batch_size = (
            None
            if batch_size is None
            else integer_argument(batch_size, "batch_size", minimum=1)
        )
        if ends is not None and not isinstance(ends, list):
            raise TypeError("ends must be a list of cluster labels or None")
        validated = _validate_lineage_tree_parameters(
            {"root": root, "ends": [] if ends is None else ends}
        )
        graph_selection = graph_cell_selection(self.zw, graph)
        selection = graph_selection if cells is None else cells
        if cells is not None:
            _, places = self._cells_of_graph(
                selection,
                graph_selection,
                cell_selection_indices(self.zw, graph_selection),
            )
            _refuse_cells_outside_the_graph(places)
        coordinates_ref, cell_rows = self._lineage_coordinates(
            graph, coordinates, selection
        )
        clusters, codes = self._lineage_tree_clusters(
            labels, selection, graph_selection
        )
        if len(clusters) < 2:
            raise ValueError("A lineage tree needs at least two clusters")
        # The ends are recorded in cluster order, so any order reuses one tree.
        root_index, end_indices, ordered_ends = _tree_ends_impl(
            clusters, validated["root"], validated["ends"]
        )
        data = self._coordinate_data(coordinates_ref, batch_size=batch_size)
        if not _coordinates_align(int(data.shape[0]), cell_rows, codes.shape[0]):
            raise ValueError("Coordinates do not align with the graph's cells")
        n_dims = int(data.shape[1])
        n_clusters = len(clusters)
        arguments = LineageTreeArguments(
            labels=labels,
            coordinates=coordinates_ref,
            cell_selection=selection,
            root=validated["root"],
            ends=ordered_ends,
            batch_size=batch_size,
            invalidate_cache=invalidate_cache,
        )
        planned = arguments.plan(
            self.zw,
            scope=graph.scope,
            assay=graph.assay,
            invalidate_cache=invalidate_cache,
            required_arrays=(
                ArrayRequirement("sizes", shape=(n_clusters,), dtype_kind="i"),
                ArrayRequirement("means", shape=(n_clusters, n_dims), dtype_kind="f"),
                ArrayRequirement("edges", shape=(n_clusters - 1, 2), dtype_kind="i"),
                ArrayRequirement("lengths", shape=(n_clusters - 1,), dtype_kind="f"),
            ),
            required_attributes=(
                AttributeRequirement("payload_fingerprint", expected_types=(str,)),
                AttributeRequirement("cluster_labels", expected_types=(list,)),
            ),
            reuse_validator=lambda _ref, group: (
                group.attrs.get("cluster_labels") == list(clusters)
                and _lineage_tree_payload_is_valid(
                    group, n_clusters=n_clusters, n_dims=n_dims
                )
            ),
        )
        if planned.reused:
            return planned.ref
        self._require_writable(
            "build_lineage_tree",
            reason=(
                "it saves the tree as an artifact; "
                "cytearc.trajectory.build_cluster_tree builds the same tree "
                "without saving it"
            ),
        )
        # The codes, the rows of the cells among their graph's coordinates,
        # each cluster's mean and covariance, and for one cluster pair the
        # pooled covariance, the copy its eigenvalues are computed from, and
        # its Cholesky factor.
        resident_bytes = (
            codes.nbytes
            + (0 if cell_rows is None else cell_rows.nbytes)
            + n_clusters * (n_dims + n_dims * n_dims) * 8
            + (3 * n_dims * n_dims + n_dims) * 8
        )
        if resident_bytes >= self.memoryBytes:
            raise MemoryBudgetError(
                f"The lineage tree needs about {resident_bytes} bytes of working "
                f"memory, which exceeds the memory budget of {self.memoryBytes} "
                "bytes.",
                needed_bytes=resident_bytes + 1,
                budget_bytes=int(self.memoryBytes),
                item="the cluster moments of the lineage tree",
                remedy="use coordinates with fewer dimensions",
            )
        counts, means, covariances = _cluster_moments_impl(
            self._lineage_coordinate_blocks(
                data,
                message="Summarizing clusters",
                resident_bytes=resident_bytes,
                scratch_bytes_per_row=2 * n_dims * 8,
                rows=cell_rows,
            ),
            codes,
            n_clusters=n_clusters,
            n_dims=n_dims,
        )
        tree = _spanning_tree_impl(
            _cluster_distances_impl(means, covariances),
            root=root_index,
            ends=end_indices,
            labels=clusters,
        )
        with artifact_transaction(self.zw, planned) as group:
            for name, values in (
                ("sizes", counts.astype(np.int64)),
                ("means", means),
                ("edges", tree.edges),
                ("lengths", tree.lengths),
            ):
                output = create_zarr_dataset(
                    group, name, values.shape, values.dtype, values.shape
                )
                output[...] = values
            group.attrs["cluster_labels"] = list(clusters)
            group.attrs["payload_fingerprint"] = fingerprint_stored_arrays(
                group,
                _LINEAGE_TREE_PAYLOAD,
            )
        logger.info(
            f"Stored a lineage tree over {n_clusters} clusters with "
            f"{len(tree.leaves)} leaves"
        )
        return planned.ref

    @validation_scoped
    def _trajectory_load_lineage_tree(
        self,
        ref: ArtifactRef,
    ) -> LineageTreeResult:
        """Load a cluster tree and its proposed lineages from an explicit artifact."""
        if not isinstance(ref, ArtifactRef):
            raise TypeError("ref must be an ArtifactRef")
        if ref.kind != "lineage_tree":
            raise ValueError("ref must be a lineage_tree artifact")
        status = inspect_artifact(self.zw, ref)
        if (
            not status.exists
            or not status.complete
            or status.operation != "build_lineage_tree"
        ):
            raise ValueError("Lineage-tree artifact is unavailable or invalid")
        inputs = status.inputs or {}
        _require_exact_record_keys(inputs, _LINEAGE_TREE_INPUTS, "Lineage-tree inputs")
        try:
            parameters = _validate_lineage_tree_parameters(status.parameters or {})
        except (TypeError, ValueError) as exc:
            raise ValueError("Lineage-tree parameters are malformed") from exc
        labels = parse_artifact_ref(inputs.get("labels"), "Lineage-tree labels input")
        coordinates = parse_artifact_ref(
            inputs.get("coordinates"), "Lineage-tree coordinates input"
        )
        selection = parse_artifact_ref(
            inputs.get("cell_selection"), "Lineage-tree cell selection input"
        )
        # A tree records no graph: its coordinates and labels hold its cells,
        # or more cells, such as its graph's for a tree of some of them.
        coordinate_selection = resolve_coordinate_inputs(
            self.zw, coordinates
        ).cell_selection
        if coordinate_selection != selection and bool(
            np.any(
                sorted_places(
                    cell_selection_indices(self.zw, selection),
                    cell_selection_indices(self.zw, coordinate_selection),
                )
                < 0
            )
        ):
            raise ValueError("Lineage-tree coordinates do not hold its cells")
        clusters, _codes = self._lineage_tree_clusters(labels, selection, None)
        n_dims = int(
            as_zarr_array(
                artifact_group(self.zw, coordinates)["data"], name="data"
            ).shape[1]
        )
        group = as_zarr_group(self.zw[status.path], name=status.path)
        if group.attrs.get("cluster_labels") != list(
            clusters
        ) or not _lineage_tree_payload_is_valid(
            group, n_clusters=len(clusters), n_dims=n_dims
        ):
            raise ValueError("Lineage-tree artifact payload is invalid")
        root = parameters["root"]
        ends = tuple(parameters["ends"])
        for label in (*([] if root is None else [root]), *ends):
            if not any(bool(cluster == label) for cluster in clusters):
                raise ValueError("Lineage-tree root or ends are not cluster labels")
        # The saved tree is named by its labels as a tree built without a
        # store is, so the two are the same.
        tree = _labeled_tree_impl(
            clusters,
            np.asarray(_stored_values(group, "sizes"), dtype=np.int64),
            np.asarray(_stored_values(group, "means"), dtype=np.float64),
            np.asarray(_stored_values(group, "edges"), dtype=np.int64),
            np.asarray(_stored_values(group, "lengths"), dtype=np.float64),
            root=root,
            ends=ends,
        )
        return LineageTreeResult(
            ref=ref,
            labels=labels,
            coordinates=coordinates,
            cell_selection=selection,
            clusters=tree.clusters,
            sizes=tree.sizes,
            means=tree.means,
            edges=tree.edges,
            root=tree.root,
            ends=tree.ends,
            leaves=tree.leaves,
            lineages=tree.lineages,
        )

    @validation_scoped
    def _trajectory_lineage_membership(
        self,
        curves: ArtifactRef,
        *,
        band: float = 0.5,
        distance_score: float = 5.0,
        n_bins: int = 10,
        invalidate_cache: bool = False,
    ) -> ArtifactRef:
        """Call which lineages each cell follows, and find where each pair of lineages parts.

        Fate probabilities sum to one over the sinks, so a cell on no
        trajectory still splits its probability among them, and a cell that
        has not committed looks like a member of its most likely lineage.
        Progenitors also split their probability unevenly, so the rule
        measures each lineage's probability against that lineage's own
        trunk probability in the cell's graph component: the mean
        probability for the lineage of the earliest tenth, by the pseudotime
        or the score that directs the fate map, of the component's scored
        cells outside the fate map's sinks. A fate map that a pseudotime
        directs covers one component; one that a score directs can cover
        several, each with its own trunk. A scored cell follows each lineage
        whose sink cells share its component and whose probability is still
        at least ``band`` times its trunk probability there, and only when
        the cell lies on the trajectory:
        within some lineage's distance limit at the cell's progress on that
        lineage's curve. A progenitor therefore follows every lineage that
        starts in its trunk, whatever share of the trunk's probability the
        lineage receives, and as a cell commits it leaves the lineages whose
        probability falls rather than joining the one whose probability
        rises. Precisely, each probability is divided by the lineage's trunk
        probability, and a cell follows a lineage whose divided probability
        is positive and at least ``band`` times the smaller of one and its
        largest divided probability over the curves' lineages. When the
        curves follow every sink of the fate map, a component's trunk
        probabilities of the lineages whose sink cells it holds sum to one,
        and that largest is at least one. When they follow some
        of the sinks, a cell that moves toward a sink they leave out can
        have every divided probability below one, and it then follows each
        lineage whose divided probability is at least ``band`` times its
        largest. In each of ``n_bins`` equal bins
        of progress, the lineage's cells weigh by their fate probability for
        it, and their spread is their weighted median distance plus
        ``distance_score`` times their weighted median absolute deviation
        scaled by 1.4826, which estimates the standard deviation of a normal
        spread. A bin's limit is the median spread of three neighboring
        bins, so a state off the trajectory that projects onto one stretch
        of a curve, such as a dead end off it, cannot widen the limit there.
        A cell that follows several lineages is shared by them, and a cell
        that lies on no curve follows none, whatever its probabilities.

        Two lineages part where their shared cells give way to cells that
        follow only one of them. Their branch point is the pseudotime that
        splits the pair's shared cells, before it, from its parted cells,
        after it, with the fewest cells on the wrong side. A pair has no
        branch point, NaN, when it never shares a cell, never parts, or its
        shared cells do not come before its parted cells, so that the best
        split lies before the first cell or after the last.
        :meth:`branch_cells` selects the cells around a branch point. Pass
        them as ``cells`` to :meth:`drivers`, with ``lineages=[first,
        second]`` to keep its table to the pair: the table holds, for each of
        the two fates, each gene's correlation with that fate's probability
        among those cells, by which to rank the genes whose expression rises
        with each fate and compare the two lists.

        Args:
            curves: Explicit ``lineage_curves`` artifact.
            band: Share of a lineage's trunk probability, above 0 and at
                most 1, that a cell's probability for the lineage must keep
                for the cell to follow it. Larger values let a cell leave a
                lineage sooner and call fewer cells shared.
            distance_score: Robust standard deviations beyond the median
                distance of a lineage's cells at which a cell lies off that
                lineage's curve. Smaller values call more cells none; cells
                where a curve cuts the corner of a sharp bend lie farther
                from it than its other cells, so values below 4 can call
                some of them none.
            n_bins: Equal bins of progress along each curve, each with its
                own distance limit.
            invalidate_cache: Compute a new membership even when one matches.

        Returns:
            Reference to a ``lineage_membership`` artifact, whose labels
            ``select_cells`` reads.

        Raises:
            MemoryBudgetError: If loading the graph of the curves' fate map,
                or calling the membership, needs more than ``mem_budget``;
                the graph is checked before it is read.
            ValueError: If a lineage's sink label reads ``"shared"`` or
                ``"none"``, ``band``, ``distance_score`` or ``n_bins`` is
                out of range, or the earliest cells outside the sinks in the
                graph components of a lineage's sink cells give that lineage
                no probability, as when its sink cells fill a component of
                their own.
        """
        invalidate_cache = bool_argument(invalidate_cache, "invalidate_cache")
        if not isinstance(curves, ArtifactRef):
            raise TypeError("curves must be an ArtifactRef")
        validated = _validate_lineage_membership_parameters(
            {"band": band, "distance_score": distance_score, "n_bins": n_bins}
        )
        # What the membership holds once its inputs are loaded is sized from
        # their records, so that the graph's check names the larger budget
        # of the two, which runs the call.
        record = self._lineage_curves_record(curves)
        lineages = tuple(record.parameters["lineages"])
        # A lineage cannot share its name with the labels of shared cells and
        # of cells that follow none.
        _membership_labels_impl(np.zeros((0, len(lineages)), dtype=bool), lineages)
        fate_record = self._fate_map_record(record.fate)
        needed = _membership_bytes_impl(
            _selection_size(self.zw, record.selection), lineages, len(fate_record.sinks)
        )
        loaded, inputs = self._load_curves_with_fate_inputs(
            curves,
            record=record,
            fate_record=fate_record,
            later_bytes=lambda _cells, _load: needed,
            later_item="the lineage membership of every cell",
            work="Calling lineage membership",
        )
        pseudotime = np.asarray(inputs.direction.scores, dtype=np.float64)
        names = [str(lineage) for lineage in lineages]
        n_cells = int(loaded.valid.shape[0])
        n_lineages = len(lineages)
        n_pairs = n_lineages * (n_lineages - 1) // 2
        arguments = LineageMembershipArguments(
            curves=curves,
            cell_selection=loaded.cell_selection,
            band=validated["band"],
            distance_score=validated["distance_score"],
            n_bins=validated["n_bins"],
            invalidate_cache=invalidate_cache,
        )
        planned = arguments.plan(
            self.zw,
            scope=curves.scope,
            assay=curves.assay,
            invalidate_cache=invalidate_cache,
            required_arrays=(
                ArrayRequirement("values", shape=(n_cells,)),
                ArrayRequirement(
                    "members", shape=(n_cells, n_lineages), dtype_kind="b"
                ),
                ArrayRequirement("valid", shape=(n_cells,), dtype_kind="b"),
                ArrayRequirement(
                    "distance_limits",
                    shape=(n_lineages, validated["n_bins"]),
                    dtype_kind="f",
                ),
                ArrayRequirement("branch_pairs", shape=(n_pairs, 2), dtype_kind="i"),
                ArrayRequirement("branch_pseudotime", shape=(n_pairs,), dtype_kind="f"),
                ArrayRequirement("branch_progress", shape=(n_pairs, 2), dtype_kind="f"),
                ArrayRequirement("branch_cells", shape=(n_pairs, 2), dtype_kind="i"),
                ArrayRequirement("trunk_components", shape=(None,), dtype_kind="i"),
                ArrayRequirement(
                    "trunk_probabilities", shape=(None, n_lineages), dtype_kind="f"
                ),
            ),
            required_attributes=(
                AttributeRequirement("payload_fingerprint", expected_types=(str,)),
            ),
            reuse_validator=lambda _ref, group: _lineage_membership_payload_is_valid(
                group,
                n_cells=n_cells,
                lineage_names=names,
                n_bins=validated["n_bins"],
                expected_valid=loaded.valid,
            ),
        )
        if planned.reused:
            return planned.ref
        self._require_writable("call_lineage_membership")
        limits = _distance_limits_impl(
            loaded.distance,
            loaded.progress,
            loaded.weights,
            loaded.valid,
            n_bins=validated["n_bins"],
            score=validated["distance_score"],
        )
        # A lineage's sink cells hold its sink label; the trunk leaves out the
        # cells of every sink of the fate map, also of a sink the curves leave out.
        lineage_sinks = np.column_stack(
            [np.asarray(inputs.sink_values == lineage) for lineage in lineages]
        )
        trunk_components, trunk = _trunk_probabilities_impl(
            loaded.weights,
            pseudotime,
            loaded.valid,
            inputs.sink_cells,
            lineage_sinks,
            inputs.direction.component,
            lineages=lineages,
        )
        members = _lineage_members_impl(
            loaded.weights,
            loaded.distance,
            loaded.progress,
            loaded.valid,
            limits,
            inputs.direction.component,
            lineage_sinks,
            trunk_components,
            trunk,
            band=validated["band"],
        )
        table = _branch_points_impl(
            members, pseudotime, loaded.curve_pseudotime, lineages
        )
        pairs = np.asarray(
            [
                (first, second)
                for first in range(n_lineages)
                for second in range(first + 1, n_lineages)
            ],
            dtype=np.int64,
        ).reshape(n_pairs, 2)
        payload = {
            "values": _membership_labels_impl(members, lineages),
            "members": members,
            "valid": np.asarray(loaded.valid, dtype=bool),
            "distance_limits": limits,
            "branch_pairs": pairs,
            "branch_pseudotime": table["pseudotime"].to_numpy(dtype=np.float64),
            "branch_progress": table[["first_progress", "second_progress"]].to_numpy(
                dtype=np.float64
            ),
            "branch_cells": table[["shared_cells", "parted_cells"]].to_numpy(
                dtype=np.int64
            ),
            "trunk_components": np.asarray(trunk_components, dtype=np.int64),
            "trunk_probabilities": trunk,
        }
        write_cell_data_artifact(
            self.zw,
            planned,
            {name: payload[name] for name in _LINEAGE_MEMBERSHIP_PAYLOAD},
            fingerprint_payload=True,
        )
        counts = members.sum(axis=1)
        logger.info(
            f"Stored lineage membership of {int(loaded.valid.sum())} cells: "
            f"{int((counts == 1).sum())} follow one lineage, "
            f"{int((counts > 1).sum())} are shared, and "
            f"{int((loaded.valid & (counts == 0)).sum())} follow none"
        )
        return planned.ref

    @validation_scoped
    def _trajectory_load_lineage_membership(
        self,
        ref: ArtifactRef,
    ) -> LineageMembershipResult:
        """Load which lineages each cell follows, and the branch points, from an explicit artifact."""
        return self._load_lineage_membership_with_pseudotime(ref)[0]

    def _load_lineage_membership_with_pseudotime(
        self, ref: ArtifactRef, *, work: str = "Loading a lineage membership"
    ) -> tuple[LineageMembershipResult, np.ndarray]:
        """Load a lineage membership with the pseudotime of its cells.

        What checking and reading the stored membership holds beside its
        loaded inputs is sized from their records, so that the check of
        their graph names the larger budget of the two, which loads it;
        ``work`` names the call in refusals.
        """
        if not isinstance(ref, ArtifactRef):
            raise TypeError("ref must be an ArtifactRef")
        if ref.kind != "lineage_membership":
            raise ValueError("ref must be a lineage_membership artifact")
        status = inspect_artifact(self.zw, ref)
        if (
            not status.exists
            or not status.complete
            or status.operation != "call_lineage_membership"
        ):
            raise ValueError("Lineage-membership artifact is unavailable or invalid")
        inputs = status.inputs or {}
        _require_exact_record_keys(
            inputs, _LINEAGE_MEMBERSHIP_INPUTS, "Lineage-membership inputs"
        )
        try:
            parameters = _validate_lineage_membership_parameters(
                status.parameters or {}
            )
        except (TypeError, ValueError) as exc:
            raise ValueError("Lineage-membership parameters are malformed") from exc
        curves = parse_artifact_ref(
            inputs.get("curves"), "Lineage-membership curves input"
        )
        selection = parse_artifact_ref(
            inputs.get("cell_selection"), "Lineage-membership cell selection input"
        )
        record = self._lineage_curves_record(curves)
        fate_record = self._fate_map_record(record.fate)
        needed = _membership_load_bytes_impl(
            _selection_size(self.zw, record.selection),
            tuple(record.parameters["lineages"]),
            len(fate_record.sinks),
        )
        loaded, fate_inputs = self._load_curves_with_fate_inputs(
            curves,
            record=record,
            fate_record=fate_record,
            later_bytes=lambda _cells, _load: needed,
            later_item="the check of the saved lineage membership",
            work=work,
        )
        pseudotime = np.asarray(fate_inputs.direction.scores, dtype=np.float64)
        if loaded.cell_selection != selection:
            raise ValueError("Lineage membership does not use its curves' cells")
        if ref.scope != curves.scope or ref.assay != curves.assay:
            raise ValueError(
                "Lineage-membership artifact does not share its curves' scope"
            )
        lineages = loaded.lineages
        group = as_zarr_group(self.zw[status.path], name=status.path)
        missing = [
            name
            for name in ("trunk_components", "trunk_probabilities")
            if name not in group
        ]
        if missing:
            raise ValueError(
                "This lineage membership was saved by an earlier version of "
                f"CyteArc, without the arrays {', '.join(missing)}; call "
                "ds.trajectory.lineage_membership(curves, "
                f"band={parameters['band']}, "
                f"distance_score={parameters['distance_score']}, "
                f"n_bins={parameters['n_bins']}) again, which saves it anew"
            )
        if not _lineage_membership_payload_is_valid(
            group,
            n_cells=int(loaded.valid.shape[0]),
            lineage_names=[str(lineage) for lineage in lineages],
            n_bins=parameters["n_bins"],
            expected_valid=loaded.valid,
        ):
            raise ValueError("Lineage-membership artifact payload is invalid")
        pairs = np.asarray(_stored_values(group, "branch_pairs"), dtype=np.int64)
        progress = np.asarray(
            _stored_values(group, "branch_progress"), dtype=np.float64
        )
        counted = np.asarray(_stored_values(group, "branch_cells"), dtype=np.int64)
        table = pd.DataFrame(
            {
                "first": [lineages[first] for first in pairs[:, 0]],
                "second": [lineages[second] for second in pairs[:, 1]],
                "pseudotime": np.asarray(
                    _stored_values(group, "branch_pseudotime"), dtype=np.float64
                ),
                "first_progress": progress[:, 0],
                "second_progress": progress[:, 1],
                "shared_cells": counted[:, 0],
                "parted_cells": counted[:, 1],
            }
        )
        trunk = pd.DataFrame(
            np.asarray(_stored_values(group, "trunk_probabilities"), dtype=np.float64),
            index=pd.Index(
                np.asarray(_stored_values(group, "trunk_components"), dtype=np.int64),
                name="component",
            ),
            columns=list(lineages),
        )
        result = LineageMembershipResult(
            ref=ref,
            curves=curves,
            cell_selection=selection,
            lineages=lineages,
            labels=np.asarray(_stored_values(group, "values")).astype(str),
            members=np.asarray(_stored_values(group, "members"), dtype=bool),
            valid=np.asarray(_stored_values(group, "valid"), dtype=bool),
            distance_limits=np.asarray(
                _stored_values(group, "distance_limits"), dtype=np.float64
            ),
            branch_points=table,
            trunk_probabilities=trunk,
        )
        return result, pseudotime

    @validation_scoped
    def _trajectory_branch_cells(
        self,
        membership: ArtifactRef,
        lineages: list[Any],
        *,
        window: float = 0.2,
        invalidate_cache: bool = False,
    ) -> ArtifactRef:
        """Select the cells around the point where two lineages part.

        The selection holds the ``window`` share of the cells that follow
        either lineage, rounded up, whose pseudotime lies closest to the two
        lineages' branch point. Pass it as ``cells`` to :meth:`drivers`, with
        ``lineages`` naming the two to keep its table to the pair: the table
        holds, for each of the two fates, each gene's correlation with that
        fate's probability among the selected cells, by which to rank the
        genes that rise with each fate and compare the two lists.

        Args:
            membership: Explicit ``lineage_membership`` artifact.
            lineages: The sink labels of the two lineages, in either order.
            window: Share of the cells that follow either lineage to select,
                above 0 and at most 1.
            invalidate_cache: Create a fresh selection instead of reusing a
                match.

        Returns:
            A complete datastore-scoped ``cell_selection`` artifact of some
            of the membership's cells.

        Raises:
            MemoryBudgetError: If loading the graph of the membership's fate
                map, or checking the saved membership, needs more than
                ``mem_budget``; the graph is checked before it is read.
            ValueError: If ``lineages`` does not name two lineages of the
                membership, or the two have no branch point: they never share
                a cell, never part, or their shared cells do not come before
                the cells that follow only one of them.
        """
        invalidate_cache = bool_argument(invalidate_cache, "invalidate_cache")
        if not isinstance(membership, ArtifactRef):
            raise TypeError("membership must be an ArtifactRef")
        if not isinstance(lineages, list | tuple):
            raise TypeError("lineages must be a list of two sink labels")
        share = float_argument(window, "window")
        if not 0.0 < share <= 1.0:
            raise ValueError("window must be above 0 and at most 1")
        result, pseudotime = self._load_lineage_membership_with_pseudotime(
            membership, work="Selecting branch cells"
        )
        _, columns = _select_lineages_impl(
            result.lineages, list(lineages), where="a lineage of the membership"
        )
        if len(columns) != 2:
            raise ValueError("lineages must name two lineages of the membership")
        first, second = sorted(int(column) for column in columns)
        table = result.branch_points
        row = int(
            np.flatnonzero(
                (table["first"] == result.lineages[first]).to_numpy()
                & (table["second"] == result.lineages[second]).to_numpy()
            )[0]
        )
        point = float(table["pseudotime"].iloc[row])
        if not np.isfinite(point):
            shared = int(table["shared_cells"].iloc[row])
            parted = int(table["parted_cells"].iloc[row])
            if not shared:
                reason = "they never share a cell"
            elif not parted:
                reason = "every cell that follows one of them follows both"
            else:
                reason = (
                    f"the cells that follow both, {shared} of the pair's "
                    f"{shared + parted}, do not come before the cells that "
                    "follow only one of them"
                )
            raise ValueError(
                f"Lineages {result.lineages[first]!r} and "
                f"{result.lineages[second]!r} have no branch point: {reason}"
            )
        window_cells = _branch_window_impl(
            pseudotime,
            result.members[:, first] | result.members[:, second],
            point,
            share,
        )
        selected = np.zeros(self.cells.N, dtype=bool)
        selected[
            cell_selection_indices(self.zw, result.cell_selection)[window_cells]
        ] = True
        prior = validate_stored_selection_integrity(
            self.zw,
            result.cell_selection,
            kind="cell_selection",
            scope="datastore",
            assay=None,
            table_path="cellData",
        )
        ref, stored = resolve_generated_selection_artifact(
            self.zw,
            scope="datastore",
            kind="cell_selection",
            values=selected,
            row_ids=prior.row_ids,
            row_ids_fingerprint=prior.row_ids_fingerprint,
            operation="select_branch_cells",
            parameters={
                "lineages": [result.lineages[first], result.lineages[second]],
                "window": share,
            },
            inputs={
                "lineage_membership": membership,
                "cell_selection": result.cell_selection,
            },
            source_column="artifact",
            invalidate_cache=invalidate_cache,
        )
        logger.info(
            f"Selected {int(stored.sum())} cells around the branch point of "
            f"lineages {result.lineages[first]!r} and {result.lineages[second]!r}"
        )
        return ref

    @validation_scoped
    def _scores_potency(
        self,
        cell_selection: ArtifactRef,
        *,
        measure: Literal["ccat", "signaling_entropy"] = "ccat",
        graph: ArtifactRef | None = None,
        smoothing: float = 0.9,
        species: str | None = None,
        network: str | os.PathLike[str] | None = None,
        from_assay: str | None = None,
        invalidate_cache: bool = False,
    ) -> ArtifactRef:
        """Score how differentiated each cell is from its expression on a protein network.

        Less differentiated cells score higher potency. The measure ranks the
        cells, and ``differentiation``, one minus that rank, rises along the
        process, so the artifact directs
        :meth:`~cytearc.datastore.namespaces.TrajectoryAccessor.fate` as its
        ``direction`` without naming a source. Both measures are written from
        their papers and computed in one pass over the counts:

        - ``"ccat"``, the default, of Teschendorff et al. (2021),
          Bioinformatics 37:1528-1534, doi:10.1093/bioinformatics/btaa987: the
          Pearson correlation of a cell's expression ``x`` with each gene's
          degree in the network, whether the cell expresses the network's
          hubs.
        - ``"signaling_entropy"``, the signaling entropy rate of Teschendorff
          and Enver (2017), Nature Communications 8:15599,
          doi:10.1038/ncomms15599: how evenly a cell's expression lets a walk
          spread over the network. The expression ``x`` defines the walk
          ``p_ij = A_ij x_j / (Ax)_i``, whose entropy rate,
          ``sum_i pi_i log((Ax)_i / x_i)`` with ``pi_i = x_i (Ax)_i / x'Ax``,
          is divided by the largest of any walk on the network,
          ``log lambda_max(A)``.

        ``x`` is ``log2(10,000 * counts / total + 1.1)`` over the network's
        genes, with each cell's prepared total of all its counts,
        ``<assay>_nCounts``, and the papers' pseudocount, so a network gene
        without counts enters at ``log2(1.1)``. Only the network's genes are
        read, in blocks that fit the memory budget.

        On a store merged from sources that measured different genes, as its
        feature columns ``measured_in_<source>`` record, a gene that some
        source of the selected cells did not measure holds zero counts in
        that source's cells, which are no measurement. Such genes are left
        out, with a warning that names them: the network matches the others
        alone, and each cell's total is its total over them, as a store of
        those genes alone holds it. The artifact then records those genes as
        ``measured_features_fingerprint``.

        The network is STRING v12.5's for the species, its links without
        STRING's ``database`` channel at a recombined score of at least 0.700
        (Szklarczyk et al. (2025), Nucleic Acids Research 53:D730-D737,
        doi:10.1093/nar/gkae1113, CC BY 4.0). The first call downloads it from
        Nygen's public ``Nygen/cytebase`` bucket into
        ``$XDG_CACHE_HOME/cytearc/networks``, and every call checks the file
        against the size and SHA-256 digest that CyteArc records for it.
        Network genes match features by Ensembl gene ID when the feature IDs
        are those of the species, and by symbol otherwise; the scores use the
        largest connected part of the genes matched.

        The scores do not order every process. On fifteen systems of known
        order, compared on the methods page, CCAT ordered 12 better than the
        signaling entropy rate, which left the mouse and human thymus
        unordered (Spearman's rho -0.08 and 0.06) where CCAT ordered them
        (0.37 and 0.26). The signaling entropy rate ordered the mouse small
        intestine better (0.84 against 0.52). Both measures ranked spinous
        keratinocytes above basal ones (rho -0.42 and -0.37), and neither
        ordered the oligodendrocyte lineages. Within a stage, both measures
        follow a cell's sequencing depth, CCAT more closely (mean rho with the
        cell's total counts 0.66 against 0.54), so the cells of one population
        are ranked largely by depth. Compare the orders of the stored ``ccat``
        and ``signaling_entropy`` arrays, which every artifact holds, and check
        where potency peaks against known markers before trusting a direction.

        Args:
            cell_selection: Explicit cells to score; at least two.
            measure: ``"ccat"``, the default, or ``"signaling_entropy"``: the
                measure that ranks the cells.
            graph: Explicit connectivity-map or integrated-graph artifact built
                on the cells of ``cell_selection``. With it, the measure is
                smoothed before it ranks the cells: each step keeps
                ``smoothing`` of the neighbors' values and restarts at the
                cell's own, ``d <- smoothing * P d + (1 - smoothing) * score``
                with ``P`` the row-normalized graph, until it is within 1e-12
                of its fixed point. Without it the measure ranks the cells as
                it is.
            smoothing: The share of each step taken from the neighbors, above
                0 and at most 0.99; used only with ``graph``.
            species: ``"human"`` or ``"mouse"``. None takes the species whose
                Ensembl gene IDs the features carry; an assay whose feature IDs
                are not Ensembl gene IDs needs it.
            network: A local copy of the species' network file, which is
                checked like a downloaded one, for a machine without network
                access.
            from_assay: Name of the RNA assay to score. None uses the default
                assay.
            invalidate_cache: Recompute rather than reuse a saved artifact.

        Returns:
            A ``cell_potency`` artifact. Its canonical array is
            ``differentiation``; ``potency``, ``signaling_entropy`` and
            ``ccat`` sit beside it, and
            :meth:`~cytearc.datastore.namespaces.ScoresAccessor.load_potency`
            loads them with the network's coverage.

        Raises:
            TypeError: If an argument has the wrong type, or the assay is not
                an RNAassay.
            ValueError: If ``measure`` or ``species`` is unknown, ``smoothing``
                is out of range, ``graph`` is built on other cells, the
                selection holds fewer than two cells, a cell has no counts or
                none on the network's genes, or the assay's features match
                fewer than 5,000 of the network's genes.
            FileNotFoundError: If the network is not cached and cannot be
                downloaded; the message names the file and the way to supply
                it.
            UnmeasuredCellsError: If the assay did not measure a selected cell.
            MemoryBudgetError: If the scores or the smoothing do not fit the
                memory budget.
            PermissionError: If the scores must be computed and the store is
                not opened with ``zarr_mode='r+'``. A read-only store returns
                saved scores.
        """
        from ... import datasets

        invalidate_cache = bool_argument(invalidate_cache, "invalidate_cache")
        if not isinstance(cell_selection, ArtifactRef):
            raise TypeError("cell_selection must be an ArtifactRef")
        if not isinstance(measure, str) or measure not in _POTENCY_MEASURES:
            raise ValueError(
                "measure must be "
                + " or ".join(repr(name) for name in _POTENCY_MEASURES)
                + f", got {measure!r}"
            )
        smoothing = float_argument(smoothing, "smoothing")
        if not 0.0 < smoothing <= _MAX_SMOOTHING:
            raise ValueError(
                f"smoothing must be above 0 and at most {_MAX_SMOOTHING}, got "
                f"{smoothing}"
            )
        if graph is not None:
            if not isinstance(graph, ArtifactRef):
                raise TypeError("graph must be an ArtifactRef")
            require_graph_kind(graph)
        if species is not None and not isinstance(species, str):
            raise TypeError(f"species must be text, got {type(species).__name__}")
        if network is not None and not isinstance(network, str | os.PathLike):
            raise TypeError(f"network must be a path, got {type(network).__name__}")
        assay = self._get_assay(
            self._defaultAssay if from_assay is None else from_assay
        )
        if not isinstance(assay, RNAassay):
            raise TypeError(
                f"Potency scoring needs an RNAassay; received {type(assay).__name__}"
            )
        self._require_measured_cells(
            assay.name, cell_selection, operation=PotencyArguments.operation
        )
        if graph is not None and graph_cell_selection(self.zw, graph) != cell_selection:
            raise ValueError(
                "graph must be built on the cells of cell_selection, since the "
                "smoothing walks between them: pass the graph's cell selection as "
                "cell_selection, or leave graph out"
            )
        feature_ids = np.asarray(assay.feats.fetch_all("ids")).astype(str)
        species, key = _potency_species(feature_ids, species, datasets.STRING_NETWORKS)
        entry = datasets.STRING_NETWORKS[species]
        cell_idx = read_stored_selection_indices(
            self.zw,
            cell_selection,
            kind="cell_selection",
            scope="datastore",
            assay=None,
            table_path="cellData",
        ).astype(np.int64, copy=False)
        n_cells = len(cell_idx)
        if n_cells < 2:
            raise ValueError(
                "Potency ranks cells against each other, so cell_selection must "
                f"hold at least two cells; it holds {n_cells}"
            )
        # A gene that some source of the cells did not measure leaves the
        # network and each cell's total.
        measured = leave_out_unmeasured_features(
            assay.cells,
            assay.feats,
            cell_idx,
            assay=assay.name,
            analysis="scores.potency",
            kind="gene",
            of_cells="the selected cells",
            remedy=_POTENCY_SOURCES_REMEDY,
        )
        arguments = PotencyArguments(
            cell_selection=cell_selection,
            measure=measure,
            species=species,
            string_network={
                "source": "STRING",
                "version": entry.string_version,
                "name": entry.name,
                "sha256": entry.sha256,
            },
            invalidate_cache=invalidate_cache,
            graph=graph,
            smoothing=None if graph is None else smoothing,
            measured_features_fingerprint=(
                None if measured is None else fingerprint_array(measured)
            ),
        )
        record = arguments.to_record()
        planned = plan_cell_data_artifact(
            self.zw,
            scope="assay",
            assay=assay.name,
            kind=arguments.artifact_kind,
            operation=arguments.operation,
            parameters=record.parameters,
            inputs=dict(record.inputs),
            execution_options=record.execution_options,
            cell_selection=cell_selection,
            arrays={name: ((n_cells,), "f") for name in _POTENCY_ARRAYS},
            invalidate_cache=invalidate_cache,
        )
        if planned.reused:
            return planned.ref
        self._require_writable(arguments.operation)

        path = datasets.string_network_file(species, network=network)
        feature_keys = (
            feature_ids
            if key == "ensembl"
            else np.asarray(assay.feats.fetch_all("names")).astype(str)
        )
        network_genes = _read_network_impl(path)
        matched = _match_network_impl(
            network_genes, feature_keys, key, measured=measured
        )
        if matched.genes_matched < _MIN_NETWORK_GENES and measured is not None:
            # The genes that some source lacks may be what cut the network.
            on_network = _network_features_impl(network_genes, feature_keys, key)
            left_out = np.flatnonzero(on_network & ~measured)
            if left_out.size and on_network.sum() >= _MIN_NETWORK_GENES:
                examples = quoted_examples(feature_keys[left_out].tolist())
                raise ValueError(
                    f"Only {matched.genes_matched:,} genes of the {entry.label} "
                    f"match the features of assay {assay.name!r} that every "
                    "source of the selected cells measured, and potency scoring "
                    f"needs at least {_MIN_NETWORK_GENES:,}: the scores left out "
                    f"{left_out.size:,} genes of the network that some source did "
                    f"not measure, {examples}. {_POTENCY_SOURCES_REMEDY}"
                )
        if matched.genes_matched < _MIN_NETWORK_GENES:
            how = "Ensembl gene ID" if key == "ensembl" else "symbol"
            raise ValueError(
                f"Only {matched.genes_matched:,} genes of the {entry.label} match "
                f"the features of assay {assay.name!r} by {how}, and potency "
                f"scoring needs at least {_MIN_NETWORK_GENES:,}: both measures "
                "summarize a cell's expression across the network, and a network "
                "cut down this far no longer describes the cell's signaling. Score "
                "an assay that measures the transcriptome, with the species' "
                "Ensembl gene IDs as its feature IDs or the network's symbols as "
                "its feature names"
            )
        logger.info(
            f"Potency scoring: {matched.genes_used:,} network genes and "
            f"{matched.edges_used:,} edges over {n_cells:,} cells"
        )
        # The scores, the cells and the network stay held while the scores
        # are smoothed, which is checked before the counts are read.
        held = matched.nbytes + 3 * np.dtype(np.float64).itemsize * n_cells
        if graph is not None:
            self._require_potency_smoothing_budget(graph, held_bytes=held)
        entropy, correlation = self._potency_measures(
            assay, cell_idx, matched, measured=measured
        )
        raw = entropy if measure == "signaling_entropy" else correlation
        if graph is not None:
            raw = self._smoothed_potency(graph, raw, smoothing)
        potency = _unit_ranks_impl(raw)
        write_cell_data_artifact(
            self.zw,
            planned,
            {
                "differentiation": 1.0 - potency,
                "potency": potency,
                "signaling_entropy": entropy,
                "ccat": correlation,
            },
            diagnostics={
                "networkGenesMatched": matched.genes_matched,
                "networkGenesUsed": matched.genes_used,
                "networkEdgesUsed": matched.edges_used,
                "matchedBy": "ensembl_id" if key == "ensembl" else "symbol",
            },
        )
        return planned.ref

    def _potency_measures(
        self,
        assay: RNAassay,
        cell_idx: np.ndarray,
        matched: MatchedNetwork,
        *,
        measured: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Stream the network genes' counts and return each cell's SR and CCAT.

        Each cell's total is its prepared total, or its total over the
        features of the Boolean mask ``measured``. The scores, the totals and
        the network are held throughout, beside each thread's two vectors
        over the network's genes; the counts arrive in blocks that fit what
        is left of the budget.
        """
        n_cells = len(cell_idx)
        ledger = MemoryLedger(
            self.memoryBytes,
            f"Scoring the potency of {n_cells:,} cells",
            remedy="pass a smaller cell_selection",
            codec_threads=self.nthreads,
        )
        itemsize = np.dtype(np.float64).itemsize
        ledger.hold("the cells' scores and totals", 4 * itemsize * n_cells)
        ledger.hold("the network", matched.nbytes)
        ledger.hold(
            "each thread's values over the network's genes",
            2 * itemsize * matched.genes_used * max(1, int(self.nthreads)),
        )
        totals = cell_totals(assay, cell_idx, measured, held_bytes=ledger.held_bytes)
        empty = np.flatnonzero(totals <= 0)
        if empty.size:
            raise ValueError(
                f"{empty.size:,} of the {n_cells:,} cells have no counts, so they "
                "cannot be scaled: cells "
                + ", ".join(
                    repr(str(cell)) for cell in self._cell_ids_at(cell_idx[empty[:5]])
                )
                + ". Leave them out of cell_selection"
            )
        entropy = np.empty(n_cells, dtype=np.float64)
        correlation = np.empty(n_cells, dtype=np.float64)
        detected = np.empty(n_cells, dtype=np.int64)
        _, blocks = feature_value_blocks(
            assay,
            matched.features,
            cell_idx,
            NormalizationSpec(source="raw"),
            nthreads=self.nthreads,
            resident_bytes=ledger.held_bytes,
            scratch_bytes_per_row=3 * itemsize,
            memory_bytes=ledger.budget,
        )
        start = 0
        with numba_threads(self.nthreads):
            for block in blocks:
                stop = start + block.shape[0]
                (
                    entropy[start:stop],
                    correlation[start:stop],
                    detected[start:stop],
                ) = _network_scores_impl(block, totals[start:stop], matched)
                start = stop
        if start != n_cells:
            raise RuntimeError(
                f"The count blocks held {start} cells rather than {n_cells}"
            )
        silent = np.flatnonzero(detected == 0)
        if silent.size:
            raise ValueError(
                f"{silent.size:,} of the {n_cells:,} cells have no counts on the "
                f"network's {matched.genes_used:,} genes, so their values over the "
                "network do not vary and CCAT, a correlation, is undefined: cells "
                + ", ".join(
                    repr(str(cell)) for cell in self._cell_ids_at(cell_idx[silent[:5]])
                )
                + ". Leave them out of cell_selection"
            )
        return entropy, correlation

    def _require_potency_smoothing_budget(
        self, graph: ArtifactRef, *, held_bytes: int
    ) -> None:
        """Refuse, before ``graph`` is read, smoothing that does not fit beside ``held_bytes``."""
        if self._get_graph_ncells_k(self._graph_location(graph))[0] == 0:
            # A graph of no cells holds nothing to load, and the smoothing
            # refuses it in its own words.
            return
        self._require_graph_load_budget(
            graph,
            symmetric=True,
            upper_only=False,
            held_bytes=held_bytes,
            working_bytes=lambda cells, load: _smoothing_bytes_impl(
                cells, load.maxEntries
            ),
            work="Smoothing potency over the graph",
        )

    def _smoothed_potency(
        self, graph: ArtifactRef, values: np.ndarray, smoothing: float
    ) -> np.ndarray:
        """Smooth the cells' values over their graph.

        The caller checks the graph's load and the smoothing against the
        memory budget before it reads the counts.
        """
        graph_matrix = self._load_graph_artifact(
            graph, symmetric=True, upper_only=False, use_k=None
        )
        n_cells = len(values)
        if graph_matrix.shape != (n_cells, n_cells):
            raise ValueError(
                "Graph cell count does not match its stored cell selection"
            )
        return _smooth_on_graph_impl(values, graph_matrix, smoothing)

    def _scores_load_potency(self, potency: ArtifactRef) -> PotencyResult:
        """Load potency scores from an explicit completed artifact.

        Args:
            potency: A ``cell_potency`` artifact from
                :meth:`~cytearc.datastore.namespaces.ScoresAccessor.potency`.

        Returns:
            The cells' differentiation, potency and raw measures, in the order
            of the artifact's cell selection, with the measure, the network
            and its coverage.

        Raises:
            TypeError: If ``potency`` is not an ArtifactRef.
            ValueError: If it is not a complete ``cell_potency`` artifact of
                ``ds.scores.potency``, or its record does not match the
                contract.
        """
        if not isinstance(potency, ArtifactRef):
            raise TypeError("potency must be an ArtifactRef")
        if potency.kind != "cell_potency":
            raise ValueError("potency must be a cell_potency artifact")
        status = inspect_artifact(self.zw, potency)
        if (
            not status.exists
            or not status.complete
            or status.operation != PotencyArguments.operation
        ):
            raise ValueError("Potency artifact is unavailable or invalid")
        inputs = status.inputs or {}
        parameters = status.parameters or {}
        smoothed = "graph" in inputs
        _require_exact_record_keys(
            inputs,
            _POTENCY_SMOOTHED_INPUTS if smoothed else _POTENCY_INPUTS,
            "Potency inputs",
        )
        # Scores of a merged store's cells whose sources measured different
        # genes record the genes that every source measured.
        recorded = "measured_features_fingerprint" in parameters
        _require_exact_record_keys(
            parameters,
            (_POTENCY_SMOOTHED_PARAMETERS if smoothed else _POTENCY_PARAMETERS)
            | ({"measured_features_fingerprint"} if recorded else set()),
            "Potency parameters",
        )
        if recorded and not is_fingerprint(parameters["measured_features_fingerprint"]):
            raise ValueError("Potency measured_features_fingerprint is malformed")
        selection = parse_artifact_ref(
            inputs.get("cell_selection"), "Potency cell selection input"
        )
        graph = (
            parse_artifact_ref(inputs.get("graph"), "Potency graph input")
            if smoothed
            else None
        )
        diagnostics = status.diagnostics
        group = artifact_group(self.zw, potency)
        arrays = {
            name: np.asarray(as_zarr_array(group[name], name=name)[:], dtype=np.float64)
            for name in _POTENCY_ARRAYS
        }
        n_cells = _selection_size(self.zw, selection)
        if any(len(values) != n_cells for values in arrays.values()):
            raise ValueError("Potency arrays do not match their cell selection")
        return PotencyResult(
            ref=potency,
            cell_selection=selection,
            graph=graph,
            measure=str(parameters["measure"]),
            smoothing=float(parameters["smoothing"]) if smoothed else None,
            species=str(parameters["species"]),
            network={
                str(name): str(value)
                for name, value in dict(parameters["string_network"]).items()
            },
            genes_matched=int(diagnostics["networkGenesMatched"]),
            genes_used=int(diagnostics["networkGenesUsed"]),
            edges_used=int(diagnostics["networkEdgesUsed"]),
            matched_by=str(diagnostics["matchedBy"]),
            **arrays,
        )


class _TrajectoryFeatureOperationsMixin(_TrajectoryFeatureOperationsBase):
    def _reuse_within_budget(
        self,
        *,
        work: str,
        held_bytes: int,
        check_bytes: Callable[[Any], int],
        check: Callable[[Any], bool],
    ) -> Callable[[ArtifactRef, Any], bool]:
        """Return a check of a saved feature analysis to reuse, refused over the memory budget before it reads.

        The call holds ``held_bytes`` while it checks a saved result, and
        ``check_bytes(group)`` is what checking that result holds, which is
        charged before ``check(group)`` reads it; ``work`` names the call in
        refusals. The same check runs on the call's own result before it is
        published, an incomplete group, which is not charged, so a call never
        refuses once it has computed.
        """

        def reusable(_ref: ArtifactRef, group: Any) -> bool:
            if group.attrs.get("complete") is True:
                ledger = MemoryLedger(
                    self.resources.memoryBytes, work, codec_threads=self.nthreads
                )
                ledger.hold("the cells and features of the analysis", held_bytes)
                ledger.peak(
                    "checking a saved result before reusing it", check_bytes(group)
                )
            return check(group)

        return reusable

    def _pseudotime_feature_assay(
        self,
        pseudotime: ArtifactRef,
        features: ArtifactRef,
    ) -> Assay:
        if not isinstance(pseudotime, ArtifactRef):
            raise TypeError("pseudotime must be an ArtifactRef")
        if not isinstance(features, ArtifactRef):
            raise TypeError("features must be an ArtifactRef")
        if features.scope != "assay" or features.assay is None:
            raise ValueError("features must be an assay-scoped feature selection")
        return self._get_assay(features.assay)

    def _pseudotime_feature_cells(
        self,
        assay: Assay,
        pseudotime: ArtifactRef,
        features: ArtifactRef,
    ) -> _PseudotimeFeatureCells:
        feature_selection, feature_indices = _resolve_feature_indices(
            self,
            assay,
            features,
        )
        dataset_fingerprint = self._ensure_dataset_fingerprint(assay.name)
        ptime_result = self._load_pseudotime_scoring_with_graph(
            pseudotime, held_bytes=feature_indices.nbytes
        ).pseudotime
        selected_cell_indices = read_stored_selection_indices(
            self.zw,
            ptime_result.cell_selection,
            kind="cell_selection",
            scope="datastore",
            assay=None,
            table_path="cellData",
        )
        cell_indices = np.asarray(
            selected_cell_indices[ptime_result.valid],
            dtype=np.int64,
        )
        ordering = validate_pseudotime_regressor(
            ptime_result.values[ptime_result.valid],
            len(cell_indices),
            "pseudotime artifact",
            "pseudotime validity mask",
            has_validity_column=True,
        )
        return _PseudotimeFeatureCells(
            feature_selection=feature_selection,
            feature_indices=feature_indices,
            dataset_fingerprint=dataset_fingerprint,
            pseudotime=ptime_result,
            cell_indices=cell_indices,
            ordering=ordering,
        )

    def _feature_record_head(
        self,
        ref: ArtifactRef,
        *,
        kind: str,
        operation: str,
        label: str,
        input_names: frozenset[str],
        validate_parameters: Callable[[Mapping[str, Any]], dict[str, Any]],
        upstream: str,
    ) -> _FeatureRecordHead:
        """Validate the record and feature identity of an assay feature artifact.

        ``upstream`` names the input the features were computed along, such as
        ``"pseudotime"`` or ``"fate"``; the caller loads and checks it.
        """
        if not isinstance(ref, ArtifactRef):
            raise TypeError("ref must be an ArtifactRef")
        if ref.kind != kind or ref.scope != "assay":
            raise ValueError(f"ref must be an assay-scoped {kind} artifact")
        status = inspect_artifact(self.zw, ref)
        if not status.exists or not status.complete or status.operation != operation:
            raise ValueError(f"{label} artifact is unavailable or invalid")
        inputs = status.inputs or {}
        _require_exact_record_keys(inputs, input_names, f"{label} inputs")
        try:
            parameters = validate_parameters(status.parameters or {})
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"{label} parameters do not match the required contract; "
                f"rerun {operation} to recompute it"
            ) from exc
        cell_selection = parse_artifact_ref(
            inputs.get("cell_selection"),
            f"{label} cell selection input",
        )
        feature_selection = parse_artifact_ref(
            inputs.get("feature_selection"),
            f"{label} feature selection input",
        )
        upstream_ref = parse_artifact_ref(
            inputs.get(upstream),
            f"{label} {upstream} input",
        )
        assay = self._get_assay(ref.assay)
        _live_feature_names, live_feature_ids = _feature_identity_arrays(assay)
        ids_fingerprint = inputs.get("ordered_feature_ids_fingerprint")
        names_fingerprint = inputs.get("ordered_feature_names_fingerprint")
        if not isinstance(ids_fingerprint, str) or not isinstance(
            names_fingerprint,
            str,
        ):
            raise ValueError(f"{label} feature identities are malformed")
        if ids_fingerprint != fingerprint_stored_strings(live_feature_ids):
            raise ValueError(f"{label} feature ID identity has changed")
        if inputs.get("dataset_fingerprint") != self._ensure_dataset_fingerprint(
            assay.name
        ):
            raise ValueError(f"{label} dataset identity has changed")
        _, feature_indices = _resolve_feature_indices(
            self,
            assay,
            feature_selection,
        )
        return _FeatureRecordHead(
            path=status.path,
            inputs=inputs,
            parameters=parameters,
            assay=assay,
            cell_selection=cell_selection,
            feature_selection=feature_selection,
            upstream=upstream_ref,
            feature_indices=feature_indices,
            ids_fingerprint=ids_fingerprint,
            names_fingerprint=names_fingerprint,
        )

    def _load_pseudotime_feature_record(
        self,
        ref: ArtifactRef,
        *,
        kind: str,
        operation: str,
        label: str,
        input_names: frozenset[str],
        validate_parameters: Callable[[Mapping[str, Any]], dict[str, Any]],
        work: str,
        load_bytes: Callable[[Any, Mapping[str, Any], int, int], int],
        cell_bytes: int = _PSEUDOTIME_CELL_BYTES,
    ) -> _PseudotimeFeatureRecord:
        """Validate a saved pseudotime feature analysis's record and load its pseudotime.

        ``load_bytes(group, parameters, n_selected, n_cells)`` is what checking
        and loading the saved payload holds, and what the caller does with it,
        once the pseudotime is loaded, beside the positions of the selected
        features and ``cell_bytes`` for each of the ``n_cells`` cells of the
        pseudotime's graph; the check of that graph names it, as the saved
        table, when it is more than the graph's load, so one refusal names a
        budget that loads the analysis. ``work`` names the call in refusals.
        """
        head = self._feature_record_head(
            ref,
            kind=kind,
            operation=operation,
            label=label,
            input_names=input_names,
            validate_parameters=validate_parameters,
            upstream="pseudotime",
        )
        group = as_zarr_group(self.zw[head.path], name=head.path)
        positions = head.feature_indices.nbytes
        ptime_result = self._load_pseudotime_scoring_with_graph(
            head.upstream,
            held_bytes=positions,
            later_bytes=lambda cells, _load: (
                positions
                + cell_bytes * cells
                + load_bytes(group, head.parameters, len(head.feature_indices), cells)
            ),
            later_item=_saved_table_item(len(head.feature_indices)),
            work=work,
        ).pseudotime
        if ptime_result.cell_selection != head.cell_selection:
            raise ValueError(f"{label} cell selection does not match pseudotime")
        return _PseudotimeFeatureRecord(
            group=group,
            parameters=head.parameters,
            assay=head.assay,
            cell_selection=head.cell_selection,
            feature_selection=head.feature_selection,
            pseudotime=head.upstream,
            feature_indices=head.feature_indices,
            ids_fingerprint=head.ids_fingerprint,
            names_fingerprint=head.names_fingerprint,
            pseudotime_result=ptime_result,
        )

    @validation_scoped
    def _trajectory_markers(
        self,
        pseudotime: ArtifactRef,
        *,
        features: ArtifactRef,
        method: Literal["correlation", "any_shape"] = "correlation",
        min_cells: int = 10,
        gene_batch_size: int | None = None,
        invalidate_cache: bool = False,
        **norm_params: Any,
    ) -> ArtifactRef:
        """Store how each feature is associated with an explicit pseudotime artifact.

        ``method="correlation"`` correlates each feature with pseudotime, which
        finds features that rise or fall all along it.

        ``method="any_shape"`` finds features that change along pseudotime in
        any way, such as those that rise and then fall, whose correlation can
        be near zero. It averages each feature in 50 bins of cells along
        pseudotime, after a rolling mean over 200 cells or a tenth of them,
        whichever is fewer, and asks whether this profile varies more than the
        noise of the cells makes it vary. The differences between cells next to
        each other in pseudotime show how noisy a feature is, as
        :meth:`aggregation` describes for ``n_clusters="auto"``. The saved
        table also says by how much each feature changes and where it peaks.

        P-values are adjusted by Benjamini-Hochberg over the tested features.
        They treat cells as independent and are not inference across
        biological replicates.

        Features that some source of a merged store's cells did not measure
        are left out, with a warning, as the DataStore API reference's
        contracts for stores merged from sources of different features say.

        Args:
            pseudotime: Explicit pseudotime artifact defining cells and ordering.
            features: Explicit assay-scoped feature-selection artifact.
            method: How to find features, ``"correlation"`` with pseudotime or
                a change of ``"any_shape"`` along it.
            min_cells: Minimum number of expressing cells required for a feature.
            gene_batch_size: Number of features loaded per batch. When None,
                selected features are grouped into chunk-aligned blocks that
                fit the operation memory budget.
            invalidate_cache: Compute a new result even when one matches.
            **norm_params: Extra keyword arguments forwarded to normalized expression.

        Returns:
            Reference to the immutable pseudotime-marker artifact.

        Raises:
            UnmeasuredCellsError: If the assay did not measure a valid pseudotime cell.
            ValueError: If ``method`` is neither ``"correlation"`` nor
                ``"any_shape"``.
        """
        invalidate_cache = bool_argument(invalidate_cache, "invalidate_cache")
        search = _marker_search(_MARKER_SEARCHES, method)
        from ...features.markers import find_markers_by_regression

        reject_unknown_normalization_params(
            norm_params,
            caller="run_pseudotime_marker_search",
        )
        gene_batch_size = (
            None
            if gene_batch_size is None
            else integer_argument(gene_batch_size, "gene_batch_size", minimum=1)
        )
        assay = self._pseudotime_feature_assay(pseudotime, features)
        identity = _FrozenFeatureIdentity.capture(assay)
        validated_parameters = _validate_marker_parameters(
            {
                "normalization": _default_normalization(
                    assay, norm_params, "run_pseudotime_marker_search"
                ),
                "normalization_method": callable_identity(assay.normMethod),
                "size_factor": getattr(assay, "sf", None),
                "min_cells": min_cells,
                **search.methods,
            }
        )
        resolved_norm_params = validated_parameters["normalization"]
        min_cells = validated_parameters["min_cells"]
        check_normalization = _normalization_guard(
            assay,
            validated_parameters,
            "Pseudotime marker search",
        )
        axes = self._pseudotime_feature_cells(assay, pseudotime, features)
        self._require_measured_cells(
            assay.name,
            axes.cell_indices,
            operation="run_pseudotime_marker_search",
            remedy="graph",
        )
        axes = axes.narrowed(
            *_measured_features(
                self,
                assay,
                axes.feature_selection,
                axes.feature_indices,
                axes.cell_indices,
                "trajectory.markers",
            )
        )
        feature_index = axes.feature_indices
        n_cells = len(axes.cell_indices)
        if method == "any_shape" and n_cells < MIN_PROFILE_BINS:
            raise ValueError(
                f"method='any_shape' needs at least {MIN_PROFILE_BINS} scored cells; "
                f"the pseudotime scores {n_cells}"
            )
        logger.info(
            f"Pseudotime markers: "
            f"{'correlating' if method == 'correlation' else 'testing'} features "
            f"(cells={n_cells}, features={len(feature_index)}, "
            f"batch_size={gene_batch_size if gene_batch_size is not None else 'auto'})"
        )
        arguments = PseudotimeMarkerArguments(
            cell_selection=axes.pseudotime.cell_selection,
            feature_selection=axes.feature_selection,
            pseudotime=pseudotime,
            dataset_fingerprint=axes.dataset_fingerprint,
            ordered_feature_ids_fingerprint=identity.ids_fingerprint,
            ordered_feature_names_fingerprint=identity.names_fingerprint,
            normalization=resolved_norm_params,
            normalization_method=validated_parameters["normalization_method"],
            size_factor=validated_parameters["size_factor"],
            association_method=validated_parameters["association_method"],
            p_value_method=validated_parameters["p_value_method"],
            adjustment_method=validated_parameters["adjustment_method"],
            adjustment_scope=validated_parameters["adjustment_scope"],
            min_cells=min_cells,
            window_size=validated_parameters.get("window_size"),
            window_fraction=validated_parameters.get("window_fraction"),
            n_bins=validated_parameters.get("n_bins"),
            gene_batch_size=gene_batch_size,
            nthreads=int(
                getattr(
                    assay,
                    "nthreads",
                    getattr(self, "nthreads", 1),
                )
            ),
            invalidate_cache=invalidate_cache,
        )
        planned = arguments.plan(
            self.zw,
            scope="assay",
            assay=assay.name,
            invalidate_cache=invalidate_cache,
            required_arrays=(
                *(
                    ArrayRequirement(
                        name,
                        shape=(assay.feats.N,),
                        dtype_kind="f",
                    )
                    for name in search.payload[:-2]
                ),
                ArrayRequirement("feature_names", shape=(assay.feats.N,)),
                ArrayRequirement("feature_ids", shape=(assay.feats.N,)),
            ),
            required_attributes=(
                AttributeRequirement(
                    "payload_fingerprint",
                    expected_types=(str,),
                ),
            ),
            reuse_validator=self._reuse_within_budget(
                work="Pseudotime marker search",
                held_bytes=axes.nbytes,
                check_bytes=lambda group: _marker_check_bytes_impl(
                    group, search.payload, n_selected=len(feature_index)
                ),
                check=lambda group: _marker_payload_is_valid(
                    group,
                    search.payload,
                    n_features=assay.feats.N,
                    selected_features=feature_index,
                    expected_feature_ids_fingerprint=identity.ids_fingerprint,
                    expected_feature_names_fingerprint=identity.names_fingerprint,
                ),
            ),
        )
        if planned.reused:
            return planned.ref
        self._require_writable("run_pseudotime_marker_search")
        check_normalization()
        markers: Mapping[str, Any]
        if method == "correlation":
            correlated = find_markers_by_regression(
                assay=assay,
                cell_idx=axes.cell_indices,
                feat_idx=feature_index,
                regressor=axes.ordering,
                min_cells=min_cells,
                batch_size=gene_batch_size,
                **resolved_norm_params,
            ).reindex(feature_index)
            # A feature the regression did not return is missing after the reindex.
            if correlated["r_value"].isna().any():
                raise ValueError(
                    "Pseudotime marker correlations are missing or not finite for "
                    "some selected features"
                )
            markers = {name: correlated[name].values for name in search.payload[:-2]}
        else:
            window = min(
                validated_parameters["window_size"],
                max(1, int(validated_parameters["window_fraction"] * n_cells)),
            )
            _, _, _, changes = assay._aggregate_ordering_profiles(
                cell_idx=axes.cell_indices,
                cell_ordering=axes.ordering,
                feat_idx=feature_index,
                min_exp=-np.inf,
                min_cells=min_cells,
                effective_window=window,
                effective_bins=min(validated_parameters["n_bins"], n_cells),
                smoothen=True,
                z_scale=False,
                batch_size=gene_batch_size,
                norm_params=resolved_norm_params,
                held_bytes=axes.nbytes,
                test_profiles=True,
            )
            markers = {name: getattr(changes, name) for name in search.payload[:-2]}
        with artifact_transaction(self.zw, planned) as marker_group:
            check_normalization()
            for name, found in markers.items():
                values = np.full(assay.feats.N, np.nan, dtype=np.float64)
                values[feature_index] = np.asarray(found)
                _write_feature_vector(marker_group, name, values)
            identity.store(marker_group, "pseudotime marker computation")
            marker_group.attrs["payload_fingerprint"] = fingerprint_stored_arrays(
                marker_group,
                search.payload,
            )
            check_normalization()
        logger.info(
            f"Stored pseudotime marker scores for {len(feature_index)} features"
        )
        return planned.ref

    @validation_scoped
    def _trajectory_load_markers(
        self,
        ref: ArtifactRef,
    ) -> PseudotimeMarkerResult:
        """Load a pseudotime-marker table from an explicit artifact."""
        record = self._load_pseudotime_feature_record(
            ref,
            kind="pseudotime_markers",
            operation="run_pseudotime_marker_search",
            label="Pseudotime-marker",
            input_names=_MARKER_INPUTS,
            validate_parameters=_validate_marker_parameters,
            work="Loading pseudotime markers",
            load_bytes=lambda group, parameters, n_selected, _n_cells: (
                _marker_load_bytes_impl(
                    group,
                    _MARKER_SEARCHES[
                        _recorded_marker_method(_MARKER_SEARCHES, parameters)
                    ].payload,
                    n_selected=n_selected,
                )
            ),
        )
        group = record.group
        feature_indices = record.feature_indices
        method = _recorded_marker_method(_MARKER_SEARCHES, record.parameters)
        payload = _MARKER_SEARCHES[method].payload
        if not _marker_payload_is_valid(
            group,
            payload,
            n_features=record.assay.feats.N,
            selected_features=feature_indices,
            expected_feature_ids_fingerprint=record.ids_fingerprint,
            expected_feature_names_fingerprint=record.names_fingerprint,
        ):
            raise ValueError("Pseudotime-marker artifact payload is invalid")
        columns = {
            name: read_array_rows_chunkwise(
                as_zarr_array(group[name], name=name),
                feature_indices,
            )
            for name in ("feature_names", "feature_ids", *payload[:-2])
        }
        table = pd.DataFrame(
            {
                "feature_index": feature_indices,
                "feature_name": columns.pop("feature_names").astype(str),
                "feature_id": columns.pop("feature_ids").astype(str),
                **_marker_columns(method, columns),
            }
        )
        return PseudotimeMarkerResult(
            ref=ref,
            table=table,
            assay=record.assay.name,
            cell_selection=record.cell_selection,
            feature_selection=record.feature_selection,
            pseudotime=record.pseudotime,
            method=method,
        )

    @validation_scoped
    def _trajectory_aggregation(
        self,
        pseudotime: ArtifactRef,
        *,
        features: ArtifactRef,
        min_exp: float = 1e-3,
        window_size: int = 200,
        chunk_size: int = 50,
        smoothen: bool = True,
        z_scale: bool = True,
        n_neighbors: int | None = None,
        n_clusters: int | Literal["auto"] = 10,
        max_module_correlation: float | None = None,
        batch_size: int | None = None,
        ann_params: dict | None = None,
        nan_cluster_value: int = -1,
        invalidate_cache: bool = False,
        **norm_params: Any,
    ) -> ArtifactRef:
        """Cluster features by pseudotime and store one immutable artifact.

        Features with similar binned profiles are grouped into
        ``n_clusters`` modules: each retained feature's ``n_neighbors``
        nearest features, found exactly by distances summed over the bins in
        order, form a graph whose Paris hierarchy is cut into the modules.
        Of two equally near features the earlier ranks first, so the same
        profiles give the same modules on every platform. The modules are
        numbered from 1 by the median bin of their features' peaks.

        ``n_clusters="auto"`` finds the number of modules from the profiles,
        in two steps. It first leaves out features that do not change along
        pseudotime. The differences between cells next to each other in
        pseudotime show how noisy a feature is, and the features together
        show which stretches of cells are noisier than others, such as those
        with few counts. A feature is kept when its profile varies more than
        this noise makes it vary, at a false discovery rate of 1%.

        It then groups the kept features by the shape of their profiles. From
        one module, it adds modules one at a time, each where it brings the
        profiles closest to their modules' averages, for as long as one fits:
        no two averages correlate above ``max_module_correlation``, and every
        module holds at least 2% of the kept features, five at least. Of 15
        seeded searches, the one whose modules agree best with those of the
        others is returned, so the same features give the same modules, in any
        order. Gene profiles often change shape gradually, without gaps
        between groups. The modules then divide them into parts whose averages
        differ by at least that much, and their number does not say how many
        separate groups exist.

        Features that some source of a merged store's cells did not measure
        are left out, with a warning, as the DataStore API reference's
        contracts for stores merged from sources of different features say.

        Args:
            pseudotime: Explicit pseudotime artifact defining cells and ordering.
            features: Explicit assay-scoped feature-selection artifact.
            min_exp: Minimum mean normalized expression required for clustering.
            window_size: Rolling window size used to smooth feature values.
            chunk_size: Number of pseudotime bins to create.
            smoothen: Whether to smooth expression along pseudotime.
            z_scale: Whether to standardize each retained feature.
            n_neighbors: Number of neighbors in the feature graph, 11 when
                None. Only valid when ``n_clusters`` is a number.
            n_clusters: Number of feature modules to create, or ``"auto"`` to
                find it from the profiles and leave out features that do not
                change along pseudotime.
            max_module_correlation: Highest Pearson correlation between the
                averages of two modules that ``n_clusters="auto"`` finds,
                between 0 and 1 and 0.85 when None. A lower limit gives
                fewer, broader modules, and any limit at most 50. Only valid
                with ``"auto"``.
            batch_size: Number of features processed per batch. When None,
                selected features are grouped into chunk-aligned blocks that
                fit the operation memory budget.
            ann_params: The distance between profiles, as ``{"space": "l2"}``,
                the squared Euclidean distance and the default; ``"ip"``,
                one minus the inner product; or ``"cosine"``, one minus the
                cosine similarity. Another name, such as a setting of an
                approximate search like ``ef``, raises ``ValueError``. Only
                valid when ``n_clusters`` is a number.
            nan_cluster_value: Value assigned to features excluded from clustering.
            **norm_params: Extra keyword arguments forwarded to normalized expression.

        Returns:
            Reference to the immutable pseudotime-aggregation artifact.

        Raises:
            ValueError: If fewer than two features can be grouped, or a
                setting does not apply to ``n_clusters``.
            UnmeasuredCellsError: If the assay did not measure a valid pseudotime cell.
        """
        smoothen = bool_argument(smoothen, "smoothen")
        z_scale = bool_argument(z_scale, "z_scale")
        invalidate_cache = bool_argument(invalidate_cache, "invalidate_cache")
        reject_unknown_normalization_params(
            norm_params,
            caller="run_pseudotime_aggregation",
        )
        batch_size = (
            None
            if batch_size is None
            else integer_argument(batch_size, "batch_size", minimum=1)
        )
        module_settings = _aggregation_module_settings(
            n_clusters=n_clusters,
            n_neighbors=n_neighbors,
            ann_params=ann_params,
            max_module_correlation=max_module_correlation,
        )
        assay = self._pseudotime_feature_assay(pseudotime, features)
        identity = _FrozenFeatureIdentity.capture(assay)
        validated_parameters = _validate_aggregation_parameters(
            {
                "normalization": _default_normalization(
                    assay, norm_params, "run_pseudotime_aggregation"
                ),
                "normalization_method": callable_identity(assay.normMethod),
                "size_factor": getattr(assay, "sf", None),
                "min_exp": min_exp,
                "window_size": window_size,
                "chunk_size": chunk_size,
                "smoothen": smoothen,
                "z_scale": z_scale,
                **module_settings,
                "nan_cluster_value": nan_cluster_value,
            }
        )
        resolved_norm_params = validated_parameters["normalization"]
        min_exp = validated_parameters["min_exp"]
        smoothen = validated_parameters["smoothen"]
        z_scale = validated_parameters["z_scale"]
        n_neighbors = validated_parameters["n_neighbours"]
        n_clusters = validated_parameters["n_clusters"]
        max_module_correlation = validated_parameters.get("max_module_correlation")
        nan_cluster_value = validated_parameters["nan_cluster_value"]
        check_normalization = _normalization_guard(
            assay,
            validated_parameters,
            "Pseudotime aggregation",
        )
        axes = self._pseudotime_feature_cells(assay, pseudotime, features)
        self._require_measured_cells(
            assay.name,
            axes.cell_indices,
            operation="run_pseudotime_aggregation",
            remedy="graph",
        )
        axes = axes.narrowed(
            *_measured_features(
                self,
                assay,
                axes.feature_selection,
                axes.feature_indices,
                axes.cell_indices,
                "trajectory.aggregation",
            )
        )
        if len(axes.feature_indices) < 2:
            raise ValueError("At least two selected features are required")
        if n_neighbors is not None and n_neighbors >= len(axes.feature_indices):
            raise ValueError(
                "n_neighbors must be smaller than the selected feature count"
            )
        if not isinstance(n_clusters, str) and n_clusters > len(axes.feature_indices):
            raise ValueError("n_clusters cannot exceed the selected feature count")
        (
            cell_ordering,
            cell_indices,
            feature_indices,
            effective_window,
            effective_bins,
            input_fingerprints,
        ) = assay._prepare_aggregated_ordering(
            axes.cell_indices,
            axes.feature_indices,
            axes.ordering,
            window_size=validated_parameters["window_size"],
            chunk_size=validated_parameters["chunk_size"],
        )
        if n_neighbors is None:
            _require_profile_bins_impl(effective_bins)
            resolved_ann_params: dict[str, Any] = {}
        else:
            resolved_ann_params = resolve_aggregation_ann_params(
                validated_parameters["ann_params"],
                dim=effective_bins,
            )
        arguments = PseudotimeAggregationArguments(
            cell_selection=axes.pseudotime.cell_selection,
            feature_selection=axes.feature_selection,
            pseudotime=pseudotime,
            dataset_fingerprint=axes.dataset_fingerprint,
            ordered_feature_ids_fingerprint=identity.ids_fingerprint,
            ordered_feature_names_fingerprint=identity.names_fingerprint,
            normalization=resolved_norm_params,
            normalization_method=validated_parameters["normalization_method"],
            size_factor=validated_parameters["size_factor"],
            min_exp=min_exp,
            window_size=validated_parameters["window_size"],
            chunk_size=validated_parameters["chunk_size"],
            smoothen=smoothen,
            z_scale=z_scale,
            n_neighbours=n_neighbors,
            n_clusters=n_clusters,
            ann_params=resolved_ann_params,
            nan_cluster_value=nan_cluster_value,
            batch_size=batch_size,
            nthreads=self.nthreads,
            invalidate_cache=invalidate_cache,
            max_module_correlation=max_module_correlation,
        )
        planned = arguments.plan(
            self.zw,
            scope="assay",
            assay=assay.name,
            invalidate_cache=invalidate_cache,
            required_arrays=(
                ArrayRequirement(
                    "data",
                    shape=(len(feature_indices), effective_bins),
                    dtype_kind="f",
                ),
                ArrayRequirement(
                    "feature_indices",
                    shape=(len(feature_indices),),
                    dtype_kind="u",
                ),
                ArrayRequirement(
                    "valid_features",
                    shape=(len(feature_indices),),
                    dtype_kind="b",
                ),
                ArrayRequirement(
                    "feature_clusters",
                    shape=(len(feature_indices),),
                    dtype_kind="i",
                ),
                ArrayRequirement(
                    "cluster_values",
                    shape=(assay.feats.N,),
                    dtype_kind="i",
                ),
                ArrayRequirement("feature_names", shape=(assay.feats.N,)),
                ArrayRequirement("feature_ids", shape=(assay.feats.N,)),
                *(
                    ArrayRequirement(
                        name, shape=(len(feature_indices),), dtype_kind="f"
                    )
                    for name in _CHANGE_STATISTICS
                    if name in _aggregation_payload(n_clusters)
                ),
            ),
            required_attributes=(
                AttributeRequirement(
                    "input_fingerprints",
                    expected_types=(list, tuple),
                ),
                AttributeRequirement(
                    "nan_cluster_value",
                    expected_types=(int,),
                ),
                AttributeRequirement("effective_window", expected_types=(int,)),
                AttributeRequirement("effective_bins", expected_types=(int,)),
                AttributeRequirement(
                    "payload_fingerprint",
                    expected_types=(str,),
                ),
            ),
            reuse_validator=self._reuse_within_budget(
                work="Pseudotime aggregation",
                held_bytes=axes.nbytes
                + cell_ordering.nbytes
                + cell_indices.nbytes
                + feature_indices.nbytes,
                check_bytes=lambda group: _aggregation_check_bytes_impl(
                    group,
                    _aggregation_payload(n_clusters),
                    n_selected=len(feature_indices),
                ),
                check=lambda group: _aggregation_payload_is_valid(
                    group,
                    n_features=assay.feats.N,
                    selected_features=feature_indices,
                    n_bins=effective_bins,
                    n_clusters=n_clusters,
                    n_neighbors=n_neighbors,
                    nan_cluster_value=nan_cluster_value,
                    ann_params=resolved_ann_params,
                    expected_input_fingerprints=input_fingerprints,
                    expected_feature_ids_fingerprint=identity.ids_fingerprint,
                    expected_feature_names_fingerprint=identity.names_fingerprint,
                    effective_window=effective_window,
                ),
            ),
        )
        if planned.reused:
            return planned.ref
        self._require_writable("run_pseudotime_aggregation")
        logger.info("Pseudotime modules: aggregating feature profiles")
        check_normalization()
        # Clustering holds a copy of the retained profiles and what grouping
        # them holds beside it.
        n_features = len(feature_indices)
        clustering_bytes = n_features * effective_bins * 8
        if n_neighbors is None:
            clustering_bytes += _distinct_modules_bytes_impl(n_features, effective_bins)
        else:
            clustering_bytes += _nearest_feature_profiles_bytes_impl(
                n_features,
                effective_bins,
                n_neighbors,
                self.nthreads,
                space=str(resolved_ann_params["space"]),
            )
        full_data, stored_feature_indices, valid_features, changes = (
            assay._aggregate_ordering_profiles(
                cell_idx=cell_indices,
                cell_ordering=cell_ordering,
                feat_idx=feature_indices,
                min_exp=min_exp,
                effective_window=effective_window,
                effective_bins=effective_bins,
                smoothen=smoothen,
                z_scale=z_scale,
                batch_size=batch_size,
                norm_params=resolved_norm_params,
                held_bytes=clustering_bytes,
                test_profiles=n_neighbors is None,
            )
        )
        clusts = _feature_modules(
            full_data,
            valid_features,
            None if changes is None else changes.changing,
            validated_parameters,
            ann_params=resolved_ann_params,
            nthreads=self.nthreads,
        )
        valid_feature_indices = stored_feature_indices[valid_features]
        check_normalization()
        with artifact_transaction(self.zw, planned) as aggregation_group:
            assay._write_aggregated_ordering_group(
                aggregation_group,
                data=full_data,
                feature_indices=stored_feature_indices,
                valid=valid_features,
            )
            stored_feature_clusters = np.full(
                len(stored_feature_indices),
                nan_cluster_value,
                dtype=np.int64,
            )
            stored_feature_clusters[valid_features] = clusts
            _write_feature_vector(
                aggregation_group,
                "feature_clusters",
                stored_feature_clusters,
            )
            _write_feature_vector(
                aggregation_group,
                "cluster_values",
                _scatter_feature_clusters_impl(
                    assay.feats.N,
                    valid_feature_indices,
                    clusts,
                    nan_cluster_value,
                ),
            )
            if changes is not None:
                for name in _CHANGE_STATISTICS:
                    _write_feature_vector(
                        aggregation_group, name, getattr(changes, name)
                    )
            identity.store(aggregation_group, "pseudotime aggregation")
            aggregation_group.attrs["input_fingerprints"] = input_fingerprints
            aggregation_group.attrs["nan_cluster_value"] = nan_cluster_value
            aggregation_group.attrs["effective_window"] = effective_window
            aggregation_group.attrs["effective_bins"] = effective_bins
            aggregation_group.attrs["payload_fingerprint"] = fingerprint_stored_arrays(
                aggregation_group,
                _aggregation_payload(n_clusters),
            )
            check_normalization()
        logger.info(f"Stored {np.unique(clusts).size} pseudotime modules")
        return planned.ref

    @validation_scoped
    def _trajectory_load_aggregation(
        self,
        ref: ArtifactRef,
    ) -> PseudotimeAggregationResult:
        """Load a lazy pseudotime aggregation from an explicit artifact."""
        return self._load_aggregation_with_pseudotime(ref)[0]

    @validation_scoped
    def _load_aggregation_with_pseudotime(
        self,
        ref: ArtifactRef,
        *,
        drawing_bytes: Callable[[int, int, int, int], int] | None = None,
        work: str = "Loading a pseudotime aggregation",
    ) -> tuple[PseudotimeAggregationResult, PseudotimeScoreResult]:
        """Load a pseudotime aggregation with the pseudotime that validated it.

        Validating the aggregation loads its pseudotime, and with it the graph,
        so a caller that needs the pseudotime takes it from here rather than
        loading it again. ``drawing_bytes(n_features, n_bins, label_bytes,
        n_cells)`` is what the caller then holds with the loaded aggregation,
        given its features, bins, the bytes of each feature's stored name and
        ID, and its graph's cells, which the check of the graph names when it
        is more than loading the aggregation; ``work`` names the call in
        refusals.
        """

        def load_bytes(
            group: Any, parameters: Mapping[str, Any], n_selected: int, n_cells: int
        ) -> int:
            names = _aggregation_payload(parameters["n_clusters"])
            loading = _aggregation_load_bytes_impl(group, names, n_selected=n_selected)
            if drawing_bytes is None:
                return loading
            n_bins, label_bytes = _stored_profile_sizes_impl(group)
            drawing = drawing_bytes(n_selected, n_bins, label_bytes, n_cells)
            table = _aggregation_table_bytes_impl(group, names, n_selected=n_selected)
            return max(loading, drawing + table)

        record = self._load_pseudotime_feature_record(
            ref,
            kind="pseudotime_aggregation",
            operation="run_pseudotime_aggregation",
            label="Pseudotime-aggregation",
            input_names=_AGGREGATION_INPUTS,
            validate_parameters=_validate_aggregation_parameters,
            work=work,
            load_bytes=load_bytes,
            # Beside the pseudotime, the loader holds each cell's store row,
            # and each scored cell's row and order.
            cell_bytes=_PSEUDOTIME_CELL_BYTES + 24,
        )
        parameters = record.parameters
        ptime_result = record.pseudotime_result
        selected_cell_indices = read_stored_selection_indices(
            self.zw,
            record.cell_selection,
            kind="cell_selection",
            scope="datastore",
            assay=None,
            table_path="cellData",
        )
        cell_indices = np.asarray(
            selected_cell_indices[ptime_result.valid],
            dtype=np.int64,
        )
        cell_ordering = np.asarray(
            ptime_result.values[ptime_result.valid],
            dtype=np.float64,
        )
        effective_window = min(parameters["window_size"], len(cell_indices))
        effective_bins = min(parameters["chunk_size"], len(cell_indices))
        ann_params = parameters["ann_params"]
        if parameters["n_clusters"] != "auto":
            try:
                ann_params = _validate_resolved_ann_parameters(
                    ann_params,
                    dim=effective_bins,
                )
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    "Pseudotime-aggregation ANN parameters are malformed"
                ) from exc
        expected_input_fingerprints = [
            array_digest(values)
            for values in (cell_indices, record.feature_indices, cell_ordering)
        ]
        group = record.group
        tested = parameters["n_clusters"] == "auto"
        if tested and not any(name in group for name in _CHANGE_STATISTICS):
            raise ValueError(
                "This pseudotime aggregation was saved by an earlier version of "
                f"CyteArc, without the arrays {', '.join(_CHANGE_STATISTICS)}; call "
                "ds.trajectory.aggregation with the same arguments again, which "
                "saves it anew"
            )
        if not _aggregation_payload_is_valid(
            group,
            n_features=record.assay.feats.N,
            selected_features=record.feature_indices,
            n_bins=effective_bins,
            n_clusters=parameters["n_clusters"],
            n_neighbors=parameters["n_neighbours"],
            nan_cluster_value=parameters["nan_cluster_value"],
            ann_params=ann_params,
            expected_input_fingerprints=expected_input_fingerprints,
            expected_feature_ids_fingerprint=record.ids_fingerprint,
            expected_feature_names_fingerprint=record.names_fingerprint,
            effective_window=effective_window,
        ):
            raise ValueError("Pseudotime-aggregation artifact payload is invalid")
        full_data = ChunkedArray(
            as_zarr_array(group["data"], name="data"),
            nthreads=self.nthreads,
            resources=self.resources,
        )
        valid_positions = _true_array_indices(group["valid_features"])
        feature_indices = read_array_rows_chunkwise(
            as_zarr_array(group["feature_indices"], name="feature_indices"),
            valid_positions,
        )
        feature_clusters = read_array_rows_chunkwise(
            as_zarr_array(group["feature_clusters"], name="feature_clusters"),
            valid_positions,
        ).astype(np.int64)
        frozen_feature_names = read_array_rows_chunkwise(
            as_zarr_array(group["feature_names"], name="feature_names"),
            feature_indices,
        ).astype(str)
        frozen_feature_ids = read_array_rows_chunkwise(
            as_zarr_array(group["feature_ids"], name="feature_ids"),
            feature_indices,
        ).astype(str)
        result = PseudotimeAggregationResult(
            ref=ref,
            data=full_data[valid_positions],
            feature_indices=feature_indices,
            feature_clusters=feature_clusters,
            assay=record.assay.name,
            cell_selection=record.cell_selection,
            feature_selection=record.feature_selection,
            pseudotime=record.pseudotime,
            table=(
                _aggregation_table(group, record.feature_indices) if tested else None
            ),
        )
        result._attach_feature_identity(
            frozen_feature_names,
            frozen_feature_ids,
        )
        return result, ptime_result

    def _lineage_feature_assay(
        self,
        fate: ArtifactRef,
        features: ArtifactRef,
    ) -> Assay:
        if not isinstance(fate, ArtifactRef):
            raise TypeError("fate must be an ArtifactRef")
        if not isinstance(features, ArtifactRef):
            raise TypeError("features must be an ArtifactRef")
        if features.scope != "assay" or features.assay is None:
            raise ValueError("features must be an assay-scoped feature selection")
        return self._get_assay(features.assay)

    def _lineage_driver_mask(
        self,
        axes: _LineageCells,
        driver_cells: ArtifactRef,
        include_sinks: bool,
    ) -> np.ndarray:
        """Return which scored cells a driver search correlates."""
        if driver_cells == axes.fate.cell_selection:
            in_subset = np.ones(len(axes.cell_indices), dtype=bool)
        else:
            subset = read_stored_selection_indices(
                self.zw,
                driver_cells,
                kind="cell_selection",
                scope="datastore",
                assay=None,
                table_path="cellData",
            )
            if not np.isin(subset, axes.selected_cell_indices).all():
                raise ValueError(
                    "cells must be a subset of the fate map's cell selection"
                )
            in_subset = np.isin(axes.cell_indices, subset)
        return in_subset & (include_sinks | ~axes.absorbing)

    def _lineage_feature_statistics(
        self,
        assay: Assay,
        cell_indices: np.ndarray,
        feature_indices: np.ndarray,
        weights: np.ndarray,
        regressors: np.ndarray,
        *,
        min_mass: float,
        batch_size: int | None,
        norm_params: dict[str, Any],
        message: str,
        held_bytes: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Stream normalized features and correlate them per lineage.

        ``held_bytes`` counts what the caller keeps alive besides ``weights``
        and ``regressors``, such as the fate probabilities.
        """
        # What the caller holds, the weights, the regressors, their centered
        # copy, which the stream makes once before the first block, the
        # feature names, and four result arrays per feature.
        feature_names = _feature_names_at(assay, feature_indices)
        resident_bytes = (
            held_bytes
            + weights.nbytes
            + regressors.nbytes
            + regressors.shape[0] * regressors.shape[1] * 8
            + feature_names.nbytes
            + 4 * len(feature_indices) * weights.shape[1] * 8
        )
        return _stream_weighted_correlations_impl(
            _normalized_feature_blocks(
                assay,
                cell_indices,
                feature_indices,
                batch_size,
                message,
                resident_bytes=resident_bytes,
                norm_params=norm_params,
            ),
            feature_indices,
            weights,
            regressors,
            min_mass=min_mass,
            nthreads=int(getattr(assay, "nthreads", self.nthreads)),
            feature_names=feature_names,
        )

    def _stream_lineage_profiles(
        self,
        assay: Assay,
        axes: _LineageCells,
        feature_indices: np.ndarray,
        *,
        n_bins: int,
        smoothing: float,
        batch_size: int | None,
        norm_params: dict[str, Any],
        later_bytes: int,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Stream normalized features and return their smoothed profiles along each lineage.

        ``later_bytes`` is what the caller then holds of the profiles, them
        included.

        Returns:
            The profiles, features by lineages by bins, each feature's mean
            over the scored cells, each bin's mean pseudotime, and each
            lineage's total fate weight.
        """
        n_lineages = len(axes.lineages)
        # Building the operator holds it alongside the cells' fate weights.
        operator_bytes = axes.nbytes + _bin_operator_bytes_impl(
            len(axes.cell_indices), n_lineages, n_bins
        )
        if operator_bytes >= self.memoryBytes:
            raise MemoryBudgetError(
                f"Binning {len(axes.cell_indices)} cells along {n_lineages} "
                f"lineages needs about {operator_bytes} bytes, which exceeds the "
                f"memory budget of {self.memoryBytes} bytes.",
                needed_bytes=operator_bytes + 1,
                budget_bytes=int(self.memoryBytes),
                item="the bin operator beside the fate weights",
                remedy="profile fewer lineages",
            )
        operator, bin_ordering, lineage_weight = _equal_mass_bin_operator_impl(
            axes.ordering, axes.weights, n_bins
        )
        feature_names = _feature_names_at(assay, feature_indices)
        # The cells' fate weights, the operator, the feature names, and what the
        # caller holds of the profiles.
        resident_bytes = (
            axes.nbytes
            + int(
                operator.data.nbytes + operator.indices.nbytes + operator.indptr.nbytes
            )
            + feature_names.nbytes
            + later_bytes
        )

        profiles, means = _stream_lineage_profiles_impl(
            _normalized_feature_blocks(
                assay,
                axes.cell_indices,
                feature_indices,
                batch_size,
                "Binning features along lineages",
                resident_bytes=resident_bytes,
                norm_params=norm_params,
            ),
            feature_indices,
            operator,
            _bin_smoothing_matrix_impl(n_bins, smoothing),
            n_lineages,
            nthreads=self.nthreads,
            feature_names=feature_names,
        )
        return profiles, means, bin_ordering, lineage_weight

    def _stream_lineage_noise(
        self,
        assay: Assay,
        axes: _LineageCells,
        feature_indices: np.ndarray,
        *,
        n_bins: int,
        smoothing: float,
        batch_size: int | None,
        norm_params: dict[str, Any],
        message: str,
        later_bytes: int = 0,
    ) -> tuple[LineageNoise, LineageWeights]:
        """Stream normalized features and measure how their profiles and cells vary along each lineage.

        Every lineage of the fate map takes part, whichever ``axes`` selects,
        so that what one lineage's cells bring into another's profile is
        known, and a lineage's result does not depend on the others selected.
        ``later_bytes`` is what the caller then holds beside what this returns.
        """
        fate = axes.fate
        _, columns = _select_lineages_impl(fate.sink_labels, axes.lineages)
        nthreads = int(getattr(assay, "nthreads", self.nthreads))
        feature_names = _feature_names_at(assay, feature_indices)
        # What the axes hold, the feature names, the scored cells' weights for
        # every lineage, and what the test holds of the cells and features.
        # Each block adds the bins of its features along every lineage.
        resident_bytes = (
            axes.nbytes
            + feature_names.nbytes
            + 8 * len(axes.cell_indices) * len(fate.sink_labels)
            + _lineage_noise_bytes_impl(
                len(feature_indices),
                len(axes.cell_indices),
                len(fate.sink_labels),
                len(columns),
                n_bins,
            )
            + later_bytes
        )
        if resident_bytes >= self.memoryBytes:
            raise MemoryBudgetError(
                f"Testing {len(feature_indices)} features over "
                f"{len(axes.cell_indices)} cells and {len(columns)} lineages needs "
                f"about {resident_bytes} bytes, which exceeds the memory budget of "
                f"{self.memoryBytes} bytes.",
                needed_bytes=resident_bytes + 1,
                budget_bytes=int(self.memoryBytes),
                item="what the test holds of the features beside the fate weights",
                remedy="test fewer features or lineages",
            )
        weights = _lineage_weights_impl(
            axes.ordering, fate.values[fate.valid], columns, n_bins, smoothing
        )
        noise = _stream_lineage_noise_impl(
            _normalized_feature_blocks(
                assay,
                axes.cell_indices,
                feature_indices,
                batch_size,
                message,
                resident_bytes=resident_bytes,
                bytes_per_feature=8 * len(fate.sink_labels) * n_bins,
                norm_params=norm_params,
            ),
            feature_indices,
            weights,
            nthreads=nthreads,
            feature_names=feature_names,
        )
        return noise, weights

    @validation_scoped
    def _trajectory_lineage_markers(
        self,
        fate: ArtifactRef,
        *,
        features: ArtifactRef,
        method: Literal["correlation", "any_shape"] = "correlation",
        lineages: list[Any] | None = None,
        min_cells: float = 10.0,
        gene_batch_size: int | None = None,
        invalidate_cache: bool = False,
        **norm_params: Any,
    ) -> ArtifactRef:
        """Store each lineage's fate-weighted feature associations with pseudotime.

        :meth:`markers` tests features along one pseudotime over every
        scored cell, so a gene that rises on one branch is diluted by the
        others. Here each lineage weighs every scored cell by its fate
        probability.

        ``method="correlation"`` computes a feature's weighted Pearson
        correlation with pseudotime per lineage, which finds features that
        rise or fall all along it. P-values come from a Student t test on
        Kish's effective number of cells, ``(sum w)^2 / sum w^2``.

        ``method="any_shape"`` finds features that change along a lineage in
        any way, such as those that rise and then fall. It averages each
        feature in 50 bins of cells along each lineage and smooths these
        profiles, as :meth:`lineage_aggregation` does by default. A feature
        changes along a lineage when its profile varies more than the noise
        of the lineage's cells makes it vary. Each cell is compared with the
        cell before it in the lineages that it may belong to, which shows how
        noisy the feature is. A cell that may belong to two lineages also
        brings what it expresses into both profiles, so a strong marker of one
        lineage would seem to change along the other. How much the cells of
        other lineages bring is estimated from the profiles of those lineages,
        and a feature changes only if neither this nor any part of it explains
        its profile. A change before two lineages part is one of both, also if
        few cells reach the end of one. The saved table also says by how much
        each feature changes along each lineage and where it peaks.

        P-values are adjusted by Benjamini-Hochberg within each lineage over
        its tested features. They treat cells as independent and are not
        inference across biological replicates.

        Features that some source of a merged store's cells did not measure
        are left out, with a warning, as the DataStore API reference's
        contracts for stores merged from sources of different features say.

        Args:
            fate: Explicit fate-map artifact. Its pseudotime, or the score
                that directs it, and its probabilities define the cells, their
                order, and their weights.
            features: Explicit assay-scoped feature-selection artifact.
            method: How to find features, by their ``"correlation"`` with
                pseudotime or a change of ``"any_shape"`` along it.
            lineages: Sink labels to analyze, in order. ``None`` analyses
                every sink. The results of a lineage are the same whichever
                others are analyzed.
            min_cells: Smallest fate weight, in cells, that a feature's
                expressing cells must carry in a lineage for it to be tested.
            gene_batch_size: Number of features loaded per batch. ``None``
                sizes batches to the memory budget.
            invalidate_cache: Compute a new result even when one matches.
            **norm_params: Extra keyword arguments forwarded to normalized
                expression.

        Returns:
            Reference to the immutable ``lineage_markers`` artifact.

        Raises:
            UnmeasuredCellsError: If the assay did not measure a scored cell.
            ValueError: If ``method`` is neither ``"correlation"`` nor
                ``"any_shape"``.
        """
        invalidate_cache = bool_argument(invalidate_cache, "invalidate_cache")
        search = _marker_search(_LINEAGE_MARKER_SEARCHES, method)
        reject_unknown_normalization_params(
            norm_params,
            caller="run_lineage_marker_search",
        )
        gene_batch_size = (
            None
            if gene_batch_size is None
            else integer_argument(gene_batch_size, "gene_batch_size", minimum=1)
        )
        if lineages is not None and not isinstance(lineages, list):
            raise TypeError("lineages must be a list of sink labels or None")
        assay = self._lineage_feature_assay(fate, features)
        identity = _FrozenFeatureIdentity.capture(assay)
        feature_selection, feature_indices = _resolve_feature_indices(
            self, assay, features
        )
        dataset_fingerprint = self._ensure_dataset_fingerprint(assay.name)
        axes = self._lineage_axes(
            self._load_fate_inputs(fate, held_bytes=feature_indices.nbytes), lineages
        )
        validated = _validate_lineage_marker_parameters(
            {
                "normalization": _default_normalization(
                    assay, norm_params, "run_lineage_marker_search"
                ),
                "normalization_method": callable_identity(assay.normMethod),
                "size_factor": getattr(assay, "sf", None),
                "lineages": list(axes.lineages),
                "min_cells": min_cells,
                **search.methods,
            }
        )
        check_normalization = _normalization_guard(
            assay, validated, "Lineage marker search"
        )
        self._require_measured_cells(
            assay.name,
            axes.cell_indices,
            operation="run_lineage_marker_search",
            remedy="graph",
        )
        feature_selection, feature_indices = _measured_features(
            self,
            assay,
            feature_selection,
            feature_indices,
            axes.cell_indices,
            "trajectory.lineage_markers",
        )
        n_lineages = len(axes.lineages)
        n_features = assay.feats.N
        arguments = LineageMarkerArguments(
            cell_selection=axes.fate.cell_selection,
            feature_selection=feature_selection,
            fate=fate,
            dataset_fingerprint=dataset_fingerprint,
            ordered_feature_ids_fingerprint=identity.ids_fingerprint,
            ordered_feature_names_fingerprint=identity.names_fingerprint,
            normalization=validated["normalization"],
            normalization_method=validated["normalization_method"],
            size_factor=validated["size_factor"],
            lineages=axes.lineages,
            association_method=validated["association_method"],
            p_value_method=validated["p_value_method"],
            adjustment_method=validated["adjustment_method"],
            adjustment_scope=validated["adjustment_scope"],
            min_cells=validated["min_cells"],
            n_bins=validated.get("n_bins"),
            smoothing=validated.get("smoothing"),
            gene_batch_size=gene_batch_size,
            nthreads=int(getattr(assay, "nthreads", self.nthreads)),
            invalidate_cache=invalidate_cache,
        )
        statistics = search.payload[:-3]
        planned = arguments.plan(
            self.zw,
            scope="assay",
            assay=assay.name,
            invalidate_cache=invalidate_cache,
            required_arrays=(
                *(
                    ArrayRequirement(
                        name, shape=(n_features, n_lineages), dtype_kind="f"
                    )
                    for name in statistics
                ),
                ArrayRequirement(
                    "effective_cells", shape=(n_lineages,), dtype_kind="f"
                ),
                ArrayRequirement("feature_names", shape=(n_features,)),
                ArrayRequirement("feature_ids", shape=(n_features,)),
            ),
            required_attributes=(
                AttributeRequirement("payload_fingerprint", expected_types=(str,)),
            ),
            reuse_validator=self._reuse_within_budget(
                work="Lineage marker search",
                held_bytes=feature_indices.nbytes + axes.nbytes,
                check_bytes=lambda group: _lineage_statistics_check_bytes_impl(
                    group, search.payload, n_selected=len(feature_indices)
                ),
                check=lambda group: _lineage_marker_payload_is_valid(
                    group,
                    search.payload,
                    n_features=n_features,
                    n_lineages=n_lineages,
                    selected_features=feature_indices,
                    expected_feature_ids_fingerprint=identity.ids_fingerprint,
                    expected_feature_names_fingerprint=identity.names_fingerprint,
                ),
            ),
        )
        if planned.reused:
            return planned.ref
        self._require_writable("run_lineage_marker_search")
        check_normalization()
        logger.info(
            f"Lineage markers: "
            f"{'correlating' if method == 'correlation' else 'testing'} "
            f"{len(feature_indices)} features over "
            f"{len(axes.cell_indices)} cells and {n_lineages} lineages"
        )
        effective = _kish_effective_sizes_impl(axes.weights)
        if method == "correlation":
            r_values, status = self._lineage_feature_statistics(
                assay,
                axes.cell_indices,
                feature_indices,
                axes.weights,
                np.repeat(axes.ordering[:, np.newaxis], n_lineages, axis=1),
                min_mass=validated["min_cells"],
                batch_size=gene_batch_size,
                norm_params=validated["normalization"],
                message="Finding lineage markers",
                # The weights are the axes' own; the repeated ordering is new.
                held_bytes=axes.nbytes - axes.weights.nbytes,
            )
            p_values, status = _kish_p_values_impl(r_values, status, effective)
            markers = {
                "r_value": np.where(status == LINEAGE_OK, r_values, np.nan),
                "p_value": p_values,
                "p_value_adjusted": _adjust_lineage_p_values_impl(p_values, status),
            }
        else:
            noise, weights = self._stream_lineage_noise(
                assay,
                axes,
                feature_indices,
                n_bins=validated["n_bins"],
                smoothing=validated["smoothing"],
                batch_size=gene_batch_size,
                norm_params=validated["normalization"],
                message="Finding lineage markers",
            )
            changes = _lineage_profile_changes_impl(
                noise,
                weights,
                tested=noise.expressing >= validated["min_cells"],
                log_transform=validated["normalization"]["log_transform"],
            )
            markers = {name: getattr(changes, name) for name in statistics}
        with artifact_transaction(self.zw, planned) as group:
            check_normalization()
            for name, values in markers.items():
                _write_feature_matrix(group, name, feature_indices, values, n_features)
            _write_feature_vector(group, "effective_cells", effective)
            identity.store(group, "lineage marker search")
            group.attrs["payload_fingerprint"] = fingerprint_stored_arrays(
                group,
                search.payload,
            )
            check_normalization()
        logger.info(f"Stored lineage markers for {n_lineages} lineages")
        return planned.ref

    def _load_lineage_feature_record(
        self,
        ref: ArtifactRef,
        *,
        kind: str,
        operation: str,
        label: str,
        input_names: frozenset[str],
        validate_parameters: Callable[[Mapping[str, Any]], dict[str, Any]],
        work: str,
        load_bytes: Callable[[Any, Mapping[str, Any], int, int], int],
    ) -> _LineageFeatureRecord:
        """Validate a saved lineage feature analysis's record and load its fate map's cells.

        ``load_bytes(group, parameters, n_selected, n_lineages)`` is what checking
        and loading the saved payload holds, which the caller does once the fate
        map is loaded, beside the positions of the selected features and the
        fate map's cells, as ``_lineage_cells_bytes`` counts them for each
        cell of its graph; the check of that graph names it, as the saved
        table, when it is more than the graph's load, so one refusal names a
        budget that loads the analysis. ``work`` names the call in refusals.
        """
        head = self._feature_record_head(
            ref,
            kind=kind,
            operation=operation,
            label=label,
            input_names=input_names,
            validate_parameters=validate_parameters,
            upstream="fate",
        )
        lineages = list(head.parameters["lineages"])
        group = as_zarr_group(self.zw[head.path], name=head.path)
        fate_record = self._fate_map_record(head.upstream)
        positions = head.feature_indices.nbytes
        fate_inputs = self._load_fate_inputs(
            head.upstream,
            record=fate_record,
            held_bytes=positions,
            later_bytes=lambda cells, _load: (
                positions
                + _lineage_cells_bytes(cells, len(lineages), len(fate_record.sinks))
                + load_bytes(
                    group, head.parameters, len(head.feature_indices), len(lineages)
                )
            ),
            later_item=_saved_table_item(len(head.feature_indices)),
            work=work,
        )
        if fate_inputs.fate.cell_selection != head.cell_selection:
            raise ValueError(f"{label} cell selection does not match its fate map")
        try:
            _select_lineages_impl(fate_inputs.fate.sink_labels, lineages)
        except ValueError as exc:
            raise ValueError(f"{label} lineages are not sinks of its fate map") from exc
        return _LineageFeatureRecord(
            group=group,
            inputs=head.inputs,
            parameters=head.parameters,
            assay=head.assay,
            cell_selection=head.cell_selection,
            feature_selection=head.feature_selection,
            fate=head.upstream,
            feature_indices=head.feature_indices,
            ids_fingerprint=head.ids_fingerprint,
            names_fingerprint=head.names_fingerprint,
            axes=self._lineage_axes(fate_inputs, lineages),
        )

    @staticmethod
    def _lineage_feature_table(
        record: _LineageFeatureRecord,
        names: tuple[str, ...],
        *,
        method: str = "correlation",
        rows: np.ndarray | None = None,
    ) -> pd.DataFrame:
        """Return the long table of per-feature, per-lineage statistics.

        ``names`` are the saved arrays of statistics, of which
        ``trajectory.results.marker_columns`` makes the columns that a marker
        search by ``method`` gives. ``rows`` are the rows of the arrays that
        hold the selected features, when these are not the features' indices.
        """
        group = record.group
        indices = record.feature_indices
        identity = {
            name: read_array_rows_chunkwise(
                as_zarr_array(group[name], name=name), indices
            ).astype(str)
            for name in ("feature_names", "feature_ids")
        }
        statistics = {
            name: read_array_rows_chunkwise(
                as_zarr_array(group[name], name=name), indices if rows is None else rows
            )
            for name in names
        }
        frames = []
        for column, lineage in enumerate(record.axes.lineages):
            frame = pd.DataFrame(
                {
                    "feature_index": indices,
                    "feature_name": identity["feature_names"],
                    "feature_id": identity["feature_ids"],
                    "lineage": [lineage] * len(indices),
                }
            )
            along = {
                name: np.asarray(statistics[name][:, column], dtype=np.float64)
                for name in names
            }
            for name, values in _marker_columns(method, along).items():
                frame[name] = values
            frames.append(frame)
        return pd.concat(frames, ignore_index=True)

    @validation_scoped
    def _trajectory_load_lineage_markers(
        self,
        ref: ArtifactRef,
    ) -> LineageMarkerResult:
        """Load a lineage-marker table from an explicit artifact."""
        record = self._load_lineage_feature_record(
            ref,
            kind="lineage_markers",
            operation="run_lineage_marker_search",
            label="Lineage-marker",
            input_names=_LINEAGE_MARKER_INPUTS,
            validate_parameters=_validate_lineage_marker_parameters,
            work="Loading lineage markers",
            load_bytes=lambda group, parameters, n_selected, n_lineages: (
                _lineage_statistics_load_bytes_impl(
                    group,
                    _LINEAGE_MARKER_SEARCHES[
                        _recorded_marker_method(_LINEAGE_MARKER_SEARCHES, parameters)
                    ].payload,
                    n_selected=n_selected,
                    n_lineages=n_lineages,
                )
            ),
        )
        method = _recorded_marker_method(_LINEAGE_MARKER_SEARCHES, record.parameters)
        payload = _LINEAGE_MARKER_SEARCHES[method].payload
        if not _lineage_marker_payload_is_valid(
            record.group,
            payload,
            n_features=record.assay.feats.N,
            n_lineages=len(record.axes.lineages),
            selected_features=record.feature_indices,
            expected_feature_ids_fingerprint=record.ids_fingerprint,
            expected_feature_names_fingerprint=record.names_fingerprint,
        ):
            raise ValueError("Lineage-marker artifact payload is invalid")
        return LineageMarkerResult(
            ref=ref,
            table=self._lineage_feature_table(record, payload[:-3], method=method),
            assay=record.assay.name,
            lineages=record.axes.lineages,
            effective_cells=np.asarray(
                _stored_values(record.group, "effective_cells"), dtype=np.float64
            ),
            cell_selection=record.cell_selection,
            feature_selection=record.feature_selection,
            fate=record.fate,
            method=method,
        )

    @validation_scoped
    def _trajectory_drivers(
        self,
        fate: ArtifactRef,
        *,
        features: ArtifactRef,
        lineages: list[Any] | None = None,
        cells: ArtifactRef | None = None,
        include_sinks: bool = False,
        min_cells: int = 10,
        confidence_level: float = 0.95,
        gene_batch_size: int | None = None,
        invalidate_cache: bool = False,
        **norm_params: Any,
    ) -> ArtifactRef:
        """Store each feature's correlation with every lineage's fate probability.

        As CellRank's lineage drivers (Lange et al. 2022), a feature's Pearson
        correlation with a lineage's fate probability ranks genes whose
        expression rises with the commitment to that lineage. P-values and
        confidence intervals use Fisher's z-transform, and p-values are
        adjusted by Benjamini-Hochberg within each lineage over its tested
        features.

        Cells of the sinks are left out by default: their probabilities are
        fixed at zero or one by the model, so including them mostly recovers
        the markers that defined the sinks. Each correlation concerns one
        lineage's probability on its own, whatever ``lineages`` names. To
        study where two lineages part, pass the cells that
        :meth:`branch_cells` selects as ``cells`` and the two lineages as
        ``lineages``: the table then holds, for each of the two fates, each
        gene's correlation with that fate's probability among those cells,
        by which to rank the genes that rise with each fate and compare the
        two.

        Features that some source of a merged store's cells did not measure
        are left out, with a warning, as the DataStore API reference's
        contracts for stores merged from sources of different features say.

        Args:
            fate: Explicit fate-map artifact.
            features: Explicit assay-scoped feature-selection artifact.
            lineages: Sink labels to analyze, in order. ``None`` analyses
                every sink.
            cells: Cell-selection artifact within the fate map's cells to
                correlate. ``None`` uses every scored cell.
            include_sinks: Also correlate the cells of the sinks.
            min_cells: Fewest expressing cells for a feature to be tested.
            confidence_level: Coverage of the confidence intervals.
            gene_batch_size: Number of features loaded per batch. ``None``
                sizes batches to the memory budget.
            invalidate_cache: Compute a new result even when one matches.
            **norm_params: Extra keyword arguments forwarded to normalized
                expression.

        Returns:
            Reference to the immutable ``lineage_drivers`` artifact.

        Raises:
            UnmeasuredCellsError: If the assay did not measure a correlated cell.
        """
        include_sinks = bool_argument(include_sinks, "include_sinks")
        invalidate_cache = bool_argument(invalidate_cache, "invalidate_cache")
        reject_unknown_normalization_params(
            norm_params,
            caller="run_lineage_driver_search",
        )
        gene_batch_size = (
            None
            if gene_batch_size is None
            else integer_argument(gene_batch_size, "gene_batch_size", minimum=1)
        )
        if lineages is not None and not isinstance(lineages, list):
            raise TypeError("lineages must be a list of sink labels or None")
        if cells is not None and not isinstance(cells, ArtifactRef):
            raise TypeError("cells must be a cell-selection ArtifactRef or None")
        assay = self._lineage_feature_assay(fate, features)
        identity = _FrozenFeatureIdentity.capture(assay)
        feature_selection, feature_indices = _resolve_feature_indices(
            self, assay, features
        )
        dataset_fingerprint = self._ensure_dataset_fingerprint(assay.name)
        axes = self._lineage_axes(
            self._load_fate_inputs(fate, held_bytes=feature_indices.nbytes), lineages
        )
        validated = _validate_lineage_driver_parameters(
            {
                "normalization": _default_normalization(
                    assay, norm_params, "run_lineage_driver_search"
                ),
                "normalization_method": callable_identity(assay.normMethod),
                "size_factor": getattr(assay, "sf", None),
                "lineages": list(axes.lineages),
                "include_sinks": include_sinks,
                "min_cells": min_cells,
                "confidence_level": confidence_level,
                **_LINEAGE_DRIVER_METHODS,
            }
        )
        driver_cells = axes.fate.cell_selection if cells is None else cells
        mask = self._lineage_driver_mask(axes, driver_cells, validated["include_sinks"])
        n_cells = int(mask.sum())
        if n_cells < 4:
            raise ValueError(
                f"Lineage drivers need at least four correlated cells, got {n_cells}"
            )
        check_normalization = _normalization_guard(
            assay, validated, "Lineage driver search"
        )
        driver_indices = axes.cell_indices[mask]
        self._require_measured_cells(
            assay.name,
            driver_indices,
            operation="run_lineage_driver_search",
            remedy="graph",
        )
        feature_selection, feature_indices = _measured_features(
            self,
            assay,
            feature_selection,
            feature_indices,
            driver_indices,
            "trajectory.drivers",
        )
        n_lineages = len(axes.lineages)
        n_features = assay.feats.N
        arguments = LineageDriverArguments(
            cell_selection=axes.fate.cell_selection,
            driver_cells=driver_cells,
            feature_selection=feature_selection,
            fate=fate,
            dataset_fingerprint=dataset_fingerprint,
            ordered_feature_ids_fingerprint=identity.ids_fingerprint,
            ordered_feature_names_fingerprint=identity.names_fingerprint,
            normalization=validated["normalization"],
            normalization_method=validated["normalization_method"],
            size_factor=validated["size_factor"],
            lineages=axes.lineages,
            include_sinks=validated["include_sinks"],
            min_cells=validated["min_cells"],
            confidence_level=validated["confidence_level"],
            association_method=validated["association_method"],
            p_value_method=validated["p_value_method"],
            adjustment_method=validated["adjustment_method"],
            adjustment_scope=validated["adjustment_scope"],
            gene_batch_size=gene_batch_size,
            nthreads=int(getattr(assay, "nthreads", self.nthreads)),
            invalidate_cache=invalidate_cache,
        )
        planned = arguments.plan(
            self.zw,
            scope="assay",
            assay=assay.name,
            invalidate_cache=invalidate_cache,
            required_arrays=(
                *(
                    ArrayRequirement(
                        name, shape=(n_features, n_lineages), dtype_kind="f"
                    )
                    for name in _LINEAGE_DRIVER_PAYLOAD[:5]
                ),
                ArrayRequirement("feature_names", shape=(n_features,)),
                ArrayRequirement("feature_ids", shape=(n_features,)),
            ),
            required_attributes=(
                AttributeRequirement("payload_fingerprint", expected_types=(str,)),
                AttributeRequirement("n_cells", expected_types=(int,)),
            ),
            reuse_validator=self._reuse_within_budget(
                work="Lineage driver search",
                held_bytes=feature_indices.nbytes
                + axes.nbytes
                + mask.nbytes
                + driver_indices.nbytes,
                check_bytes=lambda group: _lineage_statistics_check_bytes_impl(
                    group, _LINEAGE_DRIVER_PAYLOAD, n_selected=len(feature_indices)
                ),
                check=lambda group: _lineage_driver_payload_is_valid(
                    group,
                    n_features=n_features,
                    n_lineages=n_lineages,
                    n_cells=n_cells,
                    selected_features=feature_indices,
                    expected_feature_ids_fingerprint=identity.ids_fingerprint,
                    expected_feature_names_fingerprint=identity.names_fingerprint,
                ),
            ),
        )
        if planned.reused:
            return planned.ref
        self._require_writable("run_lineage_driver_search")
        check_normalization()
        logger.info(
            f"Lineage drivers: correlating {len(feature_indices)} features over "
            f"{n_cells} cells and {n_lineages} lineages"
        )
        probabilities = axes.weights[mask]
        r_values, status = self._lineage_feature_statistics(
            assay,
            driver_indices,
            feature_indices,
            np.ones_like(probabilities),
            probabilities,
            min_mass=float(validated["min_cells"]),
            batch_size=gene_batch_size,
            norm_params=validated["normalization"],
            message="Finding lineage drivers",
            held_bytes=axes.nbytes,
        )
        p_values, low, high, status = _fisher_z_statistics_impl(
            r_values, status, n_cells, validated["confidence_level"]
        )
        adjusted = _adjust_lineage_p_values_impl(p_values, status)
        r_values = np.where(status == LINEAGE_OK, r_values, np.nan)
        with artifact_transaction(self.zw, planned) as group:
            check_normalization()
            for name, values in (
                ("r_value", r_values),
                ("p_value", p_values),
                ("p_value_adjusted", adjusted),
                ("ci_low", low),
                ("ci_high", high),
            ):
                _write_feature_matrix(group, name, feature_indices, values, n_features)
            identity.store(group, "lineage driver search")
            group.attrs["n_cells"] = n_cells
            group.attrs["payload_fingerprint"] = fingerprint_stored_arrays(
                group,
                _LINEAGE_DRIVER_PAYLOAD,
            )
            check_normalization()
        logger.info(f"Stored lineage drivers for {n_lineages} lineages")
        return planned.ref

    @validation_scoped
    def _trajectory_load_drivers(
        self,
        ref: ArtifactRef,
    ) -> LineageDriverResult:
        """Load a lineage-driver table from an explicit artifact."""
        record = self._load_lineage_feature_record(
            ref,
            kind="lineage_drivers",
            operation="run_lineage_driver_search",
            label="Lineage-driver",
            input_names=_LINEAGE_DRIVER_INPUTS,
            validate_parameters=_validate_lineage_driver_parameters,
            work="Loading lineage drivers",
            load_bytes=lambda group, _parameters, n_selected, n_lineages: (
                _lineage_statistics_load_bytes_impl(
                    group,
                    _LINEAGE_DRIVER_PAYLOAD,
                    n_selected=n_selected,
                    n_lineages=n_lineages,
                )
            ),
        )
        driver_cells = parse_artifact_ref(
            record.inputs.get("driver_cells"), "Lineage-driver cells input"
        )
        n_cells = int(
            self._lineage_driver_mask(
                record.axes, driver_cells, record.parameters["include_sinks"]
            ).sum()
        )
        if not _lineage_driver_payload_is_valid(
            record.group,
            n_features=record.assay.feats.N,
            n_lineages=len(record.axes.lineages),
            n_cells=n_cells,
            selected_features=record.feature_indices,
            expected_feature_ids_fingerprint=record.ids_fingerprint,
            expected_feature_names_fingerprint=record.names_fingerprint,
        ):
            raise ValueError("Lineage-driver artifact payload is invalid")
        return LineageDriverResult(
            ref=ref,
            table=self._lineage_feature_table(record, _LINEAGE_DRIVER_PAYLOAD[:5]),
            assay=record.assay.name,
            lineages=record.axes.lineages,
            n_cells=n_cells,
            cell_selection=record.cell_selection,
            driver_cells=driver_cells,
            feature_selection=record.feature_selection,
            fate=record.fate,
        )

    @validation_scoped
    def _trajectory_lineage_aggregation(
        self,
        fate: ArtifactRef,
        *,
        features: ArtifactRef,
        lineages: list[Any] | None = None,
        n_bins: int = 50,
        smoothing: float = 2.0,
        min_exp: float = 1e-3,
        z_scale: bool = True,
        n_neighbors: int | None = None,
        n_clusters: int | Literal["auto"] = 10,
        max_module_correlation: float | None = None,
        batch_size: int | None = None,
        ann_params: dict | None = None,
        nan_cluster_value: int = -1,
        invalidate_cache: bool = False,
        **norm_params: Any,
    ) -> ArtifactRef:
        """Store fate-weighted feature profiles along each lineage, with modules.

        Along the fate map's pseudotime, or the score that directs it, each
        lineage's fate weight is cut into ``n_bins`` bins of equal weight, a
        cell whose weight straddles a cut being shared in proportion. A
        feature's profile is its weighted mean in every bin, smoothed across
        neighboring bins by a Gaussian of ``smoothing`` bins, so every
        lineage runs from the shared start to its sink. With ``z_scale``, each
        feature is scaled by one mean and standard deviation over all
        lineages, which keeps its lineages comparable. Features with similar
        profiles across all lineages are grouped into ``n_clusters`` modules,
        as :meth:`aggregation` groups them along one pseudotime.

        ``n_clusters="auto"`` finds the number of modules from the profiles
        across all lineages, as :meth:`aggregation` finds it along one
        pseudotime. It first leaves out features that change along none of
        the lineages, by the test of :meth:`lineage_markers` with
        ``method="any_shape"``, at a false discovery rate of 1% within each
        lineage. The table of the loaded result then says how each selected
        feature changes along each lineage, with its module.

        Features that some source of a merged store's cells did not measure
        are left out, with a warning, as the DataStore API reference's
        contracts for stores merged from sources of different features say.

        Args:
            fate: Explicit fate-map artifact.
            features: Explicit assay-scoped feature-selection artifact.
            lineages: Sink labels to profile, in order. ``None`` profiles
                every sink.
            n_bins: Bins per lineage. Each lineage needs a total fate weight
                of at least one cell per bin.
            smoothing: Standard deviation, in bins, of the Gaussian that
                smooths each profile; 0 leaves the bin means as they are.
                A lineage with little fate weight holds few cells per bin, so
                its profiles need this smoothing most.
            min_exp: Minimum mean normalized expression required for clustering.
            z_scale: Whether to standardize each retained feature.
            n_neighbors: Number of neighbors in the feature graph, 11 when
                None. Only valid when ``n_clusters`` is a number.
            n_clusters: Number of feature modules to create, or ``"auto"`` to
                find it from the profiles and leave out features that change
                along none of the lineages.
            max_module_correlation: Highest Pearson correlation between the
                averages of two modules that ``n_clusters="auto"`` finds, over
                the bins of all lineages, between 0 and 1 and 0.85 when None.
                Only valid with ``"auto"``.
            batch_size: Number of features processed per batch. ``None``
                sizes batches to the memory budget.
            ann_params: The distance between profiles, as ``{"space": "l2"}``,
                the squared Euclidean distance and the default; ``"ip"``,
                one minus the inner product; or ``"cosine"``, one minus the
                cosine similarity. Another name, such as a setting of an
                approximate search like ``ef``, raises ``ValueError``. Only
                valid when ``n_clusters`` is a number.
            nan_cluster_value: Value assigned to features excluded from clustering.
            invalidate_cache: Compute a new result even when one matches.
            **norm_params: Extra keyword arguments forwarded to normalized
                expression.

        Returns:
            Reference to the immutable ``lineage_aggregation`` artifact.

        Raises:
            ValueError: If fewer than two features can be grouped, or a
                setting does not apply to ``n_clusters``.
            UnmeasuredCellsError: If the assay did not measure a scored cell.
        """
        z_scale = bool_argument(z_scale, "z_scale")
        invalidate_cache = bool_argument(invalidate_cache, "invalidate_cache")
        reject_unknown_normalization_params(
            norm_params,
            caller="run_lineage_aggregation",
        )
        batch_size = (
            None
            if batch_size is None
            else integer_argument(batch_size, "batch_size", minimum=1)
        )
        module_settings = _aggregation_module_settings(
            n_clusters=n_clusters,
            n_neighbors=n_neighbors,
            ann_params=ann_params,
            max_module_correlation=max_module_correlation,
        )
        if lineages is not None and not isinstance(lineages, list):
            raise TypeError("lineages must be a list of sink labels or None")
        assay = self._lineage_feature_assay(fate, features)
        identity = _FrozenFeatureIdentity.capture(assay)
        feature_selection, feature_indices = _resolve_feature_indices(
            self, assay, features
        )
        dataset_fingerprint = self._ensure_dataset_fingerprint(assay.name)
        axes = self._lineage_axes(
            self._load_fate_inputs(fate, held_bytes=feature_indices.nbytes), lineages
        )
        validated = _validate_lineage_aggregation_parameters(
            {
                "normalization": _default_normalization(
                    assay, norm_params, "run_lineage_aggregation"
                ),
                "normalization_method": callable_identity(assay.normMethod),
                "size_factor": getattr(assay, "sf", None),
                "lineages": list(axes.lineages),
                "n_bins": n_bins,
                "smoothing": smoothing,
                "min_exp": min_exp,
                "z_scale": z_scale,
                **module_settings,
                "nan_cluster_value": nan_cluster_value,
            }
        )
        n_bins = validated["n_bins"]
        n_neighbors = validated["n_neighbours"]
        n_clusters = validated["n_clusters"]
        nan_cluster_value = validated["nan_cluster_value"]
        check_normalization = _normalization_guard(
            assay, validated, "Lineage aggregation"
        )
        self._require_measured_cells(
            assay.name,
            axes.cell_indices,
            operation="run_lineage_aggregation",
            remedy="graph",
        )
        feature_selection, feature_indices = _measured_features(
            self,
            assay,
            feature_selection,
            feature_indices,
            axes.cell_indices,
            "trajectory.lineage_aggregation",
        )
        if len(feature_indices) < 2:
            raise ValueError("At least two selected features are required")
        if n_neighbors is not None and n_neighbors >= len(feature_indices):
            raise ValueError(
                "n_neighbors must be smaller than the selected feature count"
            )
        if not isinstance(n_clusters, str) and n_clusters > len(feature_indices):
            raise ValueError("n_clusters cannot exceed the selected feature count")
        n_lineages = len(axes.lineages)
        lineage_totals = axes.weights.sum(axis=0)
        light = np.flatnonzero(lineage_totals < n_bins)
        if light.size:
            raise ValueError(
                f"Lineage {axes.lineages[int(light[0])]!r} carries a total fate "
                f"weight of {float(lineage_totals[light[0]]):.3g}, below "
                f"n_bins={n_bins}; request fewer bins"
            )
        dims = n_lineages * n_bins
        if n_neighbors is None:
            _require_profile_bins_impl(n_bins, "n_bins")
            resolved_ann_params: dict[str, Any] = {}
        else:
            resolved_ann_params = resolve_aggregation_ann_params(
                validated["ann_params"], dim=dims
            )
        input_fingerprints = [
            array_digest(values)
            for values in (
                axes.cell_indices,
                feature_indices,
                axes.ordering,
                axes.weights,
            )
        ]
        n_features = assay.feats.N
        n_selected = len(feature_indices)
        arguments = LineageAggregationArguments(
            cell_selection=axes.fate.cell_selection,
            feature_selection=feature_selection,
            fate=fate,
            dataset_fingerprint=dataset_fingerprint,
            ordered_feature_ids_fingerprint=identity.ids_fingerprint,
            ordered_feature_names_fingerprint=identity.names_fingerprint,
            normalization=validated["normalization"],
            normalization_method=validated["normalization_method"],
            size_factor=validated["size_factor"],
            lineages=axes.lineages,
            n_bins=n_bins,
            smoothing=validated["smoothing"],
            min_exp=validated["min_exp"],
            z_scale=validated["z_scale"],
            n_neighbours=n_neighbors,
            n_clusters=n_clusters,
            ann_params=resolved_ann_params,
            nan_cluster_value=nan_cluster_value,
            batch_size=batch_size,
            nthreads=self.nthreads,
            invalidate_cache=invalidate_cache,
            max_module_correlation=validated.get("max_module_correlation"),
        )
        planned = arguments.plan(
            self.zw,
            scope="assay",
            assay=assay.name,
            invalidate_cache=invalidate_cache,
            required_arrays=(
                ArrayRequirement(
                    "data", shape=(n_selected, n_lineages, n_bins), dtype_kind="f"
                ),
                ArrayRequirement(
                    "feature_indices", shape=(n_selected,), dtype_kind="u"
                ),
                ArrayRequirement("valid_features", shape=(n_selected,), dtype_kind="b"),
                ArrayRequirement(
                    "feature_clusters", shape=(n_selected,), dtype_kind="i"
                ),
                ArrayRequirement("cluster_values", shape=(n_features,), dtype_kind="i"),
                ArrayRequirement(
                    "bin_pseudotime", shape=(n_lineages, n_bins), dtype_kind="f"
                ),
                ArrayRequirement("lineage_weight", shape=(n_lineages,), dtype_kind="f"),
                ArrayRequirement("feature_names", shape=(n_features,)),
                ArrayRequirement("feature_ids", shape=(n_features,)),
                *(
                    ArrayRequirement(
                        name, shape=(n_selected, n_lineages), dtype_kind="f"
                    )
                    for name in _CHANGE_STATISTICS
                    if name in _lineage_aggregation_payload(n_clusters)
                ),
            ),
            required_attributes=(
                AttributeRequirement(
                    "input_fingerprints", expected_types=(list, tuple)
                ),
                AttributeRequirement("payload_fingerprint", expected_types=(str,)),
            ),
            reuse_validator=self._reuse_within_budget(
                work="Lineage aggregation",
                held_bytes=feature_indices.nbytes + axes.nbytes,
                check_bytes=lambda group: _lineage_aggregation_check_bytes_impl(
                    group,
                    _lineage_aggregation_payload(n_clusters),
                    n_selected=len(feature_indices),
                ),
                check=lambda group: _lineage_aggregation_payload_is_valid(
                    group,
                    n_features=n_features,
                    selected_features=feature_indices,
                    n_lineages=n_lineages,
                    n_bins=n_bins,
                    n_clusters=n_clusters,
                    n_neighbors=n_neighbors,
                    nan_cluster_value=nan_cluster_value,
                    expected_input_fingerprints=input_fingerprints,
                    expected_feature_ids_fingerprint=identity.ids_fingerprint,
                    expected_feature_names_fingerprint=identity.names_fingerprint,
                ),
            ),
        )
        if planned.reused:
            return planned.ref
        self._require_writable("run_lineage_aggregation")
        check_normalization()
        logger.info(
            f"Lineage profiles: binning {n_selected} features into {n_bins} bins "
            f"over {n_lineages} lineages"
        )
        # The profiles are held three times, streamed, finalized and grouped,
        # beside what grouping them holds. The test already counts the first.
        profile_bytes = n_selected * dims * 8
        noise = None
        if n_neighbors is None:
            noise, weights = self._stream_lineage_noise(
                assay,
                axes,
                feature_indices,
                n_bins=n_bins,
                smoothing=validated["smoothing"],
                batch_size=batch_size,
                norm_params=validated["normalization"],
                message="Binning features along lineages",
                later_bytes=2 * profile_bytes
                + _distinct_modules_bytes_impl(n_selected, dims),
            )
            profiles = noise.profiles
            means = noise.lowest + noise.values.sum(axis=1) / len(axes.cell_indices)
            bin_ordering, lineage_weight = weights.bin_pseudotime, weights.totals
        else:
            profiles, means, bin_ordering, lineage_weight = (
                self._stream_lineage_profiles(
                    assay,
                    axes,
                    feature_indices,
                    n_bins=n_bins,
                    smoothing=validated["smoothing"],
                    batch_size=batch_size,
                    norm_params=validated["normalization"],
                    later_bytes=3 * profile_bytes
                    + _nearest_feature_profiles_bytes_impl(
                        n_selected,
                        dims,
                        n_neighbors,
                        self.nthreads,
                        space=str(resolved_ann_params["space"]),
                    ),
                )
            )
        data, valid = _finalize_lineage_profiles_impl(
            profiles,
            means,
            min_expression=validated["min_exp"],
            z_scale=validated["z_scale"],
        )
        changes = None
        if noise is not None:
            changes = _lineage_profile_changes_impl(
                noise,
                weights,
                tested=np.broadcast_to(valid[:, np.newaxis], (n_selected, n_lineages)),
                log_transform=validated["normalization"]["log_transform"],
            )
        # A view, in which the features without a module are zeroed.
        clusters = _feature_modules(
            data.reshape(n_selected, dims),
            valid,
            None if changes is None else changes.changing.any(axis=1),
            validated,
            ann_params=resolved_ann_params,
            nthreads=self.nthreads,
        )
        check_normalization()
        feature_clusters = np.full(n_selected, nan_cluster_value, dtype=np.int64)
        feature_clusters[valid] = clusters
        with artifact_transaction(self.zw, planned) as group:
            check_normalization()
            data_array = create_zarr_dataset(
                group,
                "data",
                (
                    max(1, min(n_selected, max(1, 1_000_000 // max(dims, 1)))),
                    n_lineages,
                    n_bins,
                ),
                np.float64,
                (n_selected, n_lineages, n_bins),
            )
            data_array[...] = data
            _write_feature_vector(
                group, "feature_indices", feature_indices.astype(np.uint64)
            )
            _write_feature_vector(group, "valid_features", valid)
            _write_feature_vector(group, "feature_clusters", feature_clusters)
            _write_feature_vector(
                group,
                "cluster_values",
                _scatter_feature_clusters_impl(
                    n_features,
                    feature_indices[valid],
                    clusters,
                    nan_cluster_value,
                ).astype(np.int64),
            )
            for name, values in (
                ("bin_pseudotime", bin_ordering),
                ("lineage_weight", lineage_weight),
            ):
                output = create_zarr_dataset(
                    group, name, values.shape, np.float64, values.shape
                )
                output[...] = values
            if changes is not None:
                rows = np.arange(n_selected)
                for name in _CHANGE_STATISTICS:
                    _write_feature_matrix(
                        group, name, rows, getattr(changes, name), n_selected
                    )
            identity.store(group, "lineage aggregation")
            group.attrs["input_fingerprints"] = input_fingerprints
            group.attrs["payload_fingerprint"] = fingerprint_stored_arrays(
                group,
                _lineage_aggregation_payload(n_clusters),
            )
            check_normalization()
        logger.info(f"Stored {np.unique(clusters).size} lineage modules")
        return planned.ref

    @validation_scoped
    def _trajectory_load_lineage_aggregation(
        self,
        ref: ArtifactRef,
    ) -> LineageAggregationResult:
        """Load fate-weighted lineage profiles from an explicit artifact."""
        return self._load_lineage_aggregation(ref)

    @validation_scoped
    def _load_lineage_aggregation(
        self,
        ref: ArtifactRef,
        *,
        drawing_bytes: Callable[[int, int, int, int], int] | None = None,
        work: str = "Loading a lineage aggregation",
    ) -> LineageAggregationResult:
        """Load fate-weighted lineage profiles, checking what the caller then holds with them against the memory budget first.

        ``drawing_bytes(n_features, n_lineages, n_values, label_bytes)`` is
        what the caller holds with the loaded aggregation, given its features
        and lineages, the values of each feature's profile and the bytes of
        each feature's stored name and ID, which the check of the fate map's
        graph names when it is more than loading the aggregation; ``work``
        names the call in refusals.
        """

        def load_bytes(
            group: Any, parameters: Mapping[str, Any], n_selected: int, n_lineages: int
        ) -> int:
            names = _lineage_aggregation_payload(parameters["n_clusters"])
            loading = _lineage_aggregation_load_bytes_impl(
                group, names, n_selected=n_selected
            )
            if drawing_bytes is None:
                return loading
            n_values, label_bytes = _stored_profile_sizes_impl(group)
            drawing = drawing_bytes(n_selected, n_lineages, n_values, label_bytes)
            table = _lineage_aggregation_table_bytes_impl(
                group, names, n_selected=n_selected
            )
            return max(loading, drawing + table)

        record = self._load_lineage_feature_record(
            ref,
            kind="lineage_aggregation",
            operation="run_lineage_aggregation",
            label="Lineage-aggregation",
            input_names=_LINEAGE_AGGREGATION_INPUTS,
            validate_parameters=_validate_lineage_aggregation_parameters,
            work=work,
            load_bytes=load_bytes,
        )
        parameters = record.parameters
        axes = record.axes
        expected_input_fingerprints = [
            array_digest(values)
            for values in (
                axes.cell_indices,
                record.feature_indices,
                axes.ordering,
                axes.weights,
            )
        ]
        group = record.group
        n_lineages = len(axes.lineages)
        if not _lineage_aggregation_payload_is_valid(
            group,
            n_features=record.assay.feats.N,
            selected_features=record.feature_indices,
            n_lineages=n_lineages,
            n_bins=parameters["n_bins"],
            n_clusters=parameters["n_clusters"],
            n_neighbors=parameters["n_neighbours"],
            nan_cluster_value=parameters["nan_cluster_value"],
            expected_input_fingerprints=expected_input_fingerprints,
            expected_feature_ids_fingerprint=record.ids_fingerprint,
            expected_feature_names_fingerprint=record.names_fingerprint,
        ):
            raise ValueError("Lineage-aggregation artifact payload is invalid")
        valid_positions = _true_array_indices(group["valid_features"])
        feature_indices = read_array_rows_chunkwise(
            as_zarr_array(group["feature_indices"], name="feature_indices"),
            valid_positions,
        ).astype(np.int64)
        table = None
        if parameters["n_clusters"] == "auto":
            table = self._lineage_feature_table(
                record,
                _CHANGE_STATISTICS,
                method="any_shape",
                rows=np.arange(len(record.feature_indices)),
            )
            table["module"] = _module_column(group, n_lineages)
        return LineageAggregationResult(
            ref=ref,
            data=read_array_rows_chunkwise(
                as_zarr_array(group["data"], name="data"), valid_positions
            ).astype(np.float64),
            feature_indices=feature_indices,
            feature_clusters=read_array_rows_chunkwise(
                as_zarr_array(group["feature_clusters"], name="feature_clusters"),
                valid_positions,
            ).astype(np.int64),
            feature_names=read_array_rows_chunkwise(
                as_zarr_array(group["feature_names"], name="feature_names"),
                feature_indices,
            ).astype(str),
            feature_ids=read_array_rows_chunkwise(
                as_zarr_array(group["feature_ids"], name="feature_ids"),
                feature_indices,
            ).astype(str),
            lineages=axes.lineages,
            bin_pseudotime=np.asarray(
                _stored_values(group, "bin_pseudotime"), dtype=np.float64
            ),
            lineage_weight=np.asarray(
                _stored_values(group, "lineage_weight"), dtype=np.float64
            ),
            assay=record.assay.name,
            cell_selection=record.cell_selection,
            feature_selection=record.feature_selection,
            fate=record.fate,
            table=table,
        )
