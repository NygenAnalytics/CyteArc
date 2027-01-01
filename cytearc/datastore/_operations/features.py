import os
import time
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from functools import cache, partial
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import pandas as pd
import zarr
from numpy.typing import NDArray

from ...features.variability import (
    DEFAULT_HVG_BLACKLIST,
    DEFAULT_LOESS_SPAN,
    DEFAULT_PEARSON_THETA,
    _ADAPTIVE_QUANTILE,
    hvg_flavor_options,
    hvg_options,
    resolve_hvg_detection_bounds,
    select_batch_highly_variable_features,
    selected_detection_ratio,
)
from ...assay.feature_summary import (
    ensure_feature_summary,
    feature_summary_selected_count,
    feature_summary_values,
)
from ...storage.validation_scope import validation_scoped
from ...storage.artifact_writer import (
    ArrayRequirement,
    AttributeRequirement,
    artifact_transaction,
    plan_artifact,
)
from ...storage.artifacts import (
    ArtifactRef,
    artifact_group,
    artifact_path,
    callable_identity,
    fingerprint_array,
    inspect_artifact,
)
from ...storage.diagnostics import (
    EXAMPLES,
    DiagnosticRule,
    declare_diagnostics,
    warn_diagnostics,
)
from ...storage.feature_selection import (
    _feature_selection_plan,
    _feature_selection_values,
    _ordered_feature_ids_fingerprint,
    _write_feature_selection,
)
from ...storage.arrays import linked_missing_mask
from ...storage.identity import read_dataset_fingerprint
from ...storage.selections import (
    read_stored_selection_indices,
    snapshot_run_metadata,
    validate_run_metadata_snapshot,
    validate_stored_selection_integrity,
)
from ...storage.types import as_zarr_array, as_zarr_group
from ...assay import Assay, RNAassay
from ...assay.hvg_statistics import cell_totals
from ...assay.normalization import (
    library_size_divisors,
    norm_lib_size,
    reject_unknown_normalization_params,
    resolve_normalization_params,
)
from ...features.enrichment.net import AmbiguousTargets
from ...features.enrichment.results import EnrichmentResult
from ...features.markers.rank import MarkerSortKey, marker_sort_key
from ...features.markers.table import (
    MARKER_ADJUSTMENT_METHOD,
    MARKER_ADJUSTMENT_SCOPE,
    MARKER_ALTERNATIVE,
    MARKER_CONTINUITY_CORRECTION,
    MARKER_FOLD_CHANGE_POLICY,
    MARKER_METHOD,
    MARKER_P_VALUE_POLICY,
    MARKER_REVISION_1_P_VALUE_POLICY,
    MARKER_STAT_COLUMNS,
    MARKER_TIE_CORRECTION,
    MarkerFilter,
    MarkerSlot,
    RankMarkerResult,
    _describe_groups,
    _validate_marker_slot,
    _validate_rank_marker_groups,
    can_name_marker_group,
    rank_marker_tested_groups,
)
from ...features.statistical import (
    CELL_LEVEL_WARNING,
    MANN_WHITNEY_P_VALUE_POLICY,
    GroupComparisonResult,
    StatisticalDesignColumns,
    StatisticalKey,
    StatisticalSelection,
    StatisticalTestResult,
    build_statistical_result,
    choose_statistical_method,
    distinct_label_keys,
    prepare_group_comparison,
    reject_missing_statistical_values,
    require_subjects_across_conditions,
    resolve_statistical_request,
    select_statistical_rows,
    statistical_equal_var,
    study_design_pairs_conditions,
    tested_column_identity,
    tested_feature_identity,
    value_fingerprint,
)
from ...features.values import (
    fetch_normalized_feature_matrix,
    resolve_feature_batch,
    spread_measured_rows,
)
from ...metadata.arguments import (
    AucellArguments,
    ChromvarArguments,
    MarkerTableArguments,
    StatisticalTestingArguments,
    WaggrArguments,
)
from ...metadata.membership import (
    CellsMeasuredFeatures,
    cells_measured_features,
    leave_out_unmeasured,
    leave_out_unmeasured_features,
    measured_mask,
    require_measured_features,
)
from ...metadata.selection import (
    CellField,
    FeatureRef,
    NormalizationSpec,
    StudyDesign,
    grouping_value_name,
    resolve_complete_labels,
    resolve_grouping,
    valid_category_mask,
)
from ...metadata.rows import (
    read_array_rows_chunkwise,
    read_metadata_label_rows,
    read_metadata_missing_rows,
    read_metadata_rows,
)
from ...utils.arguments import (
    RANDOM_STATE_MAX,
    bool_argument,
    float_argument,
    integer_argument,
    quoted_examples,
)
from ...utils.arrays import (
    array_digest,
    has_duplicates,
    regex_match_mask,
    sort_categories,
)
from ...utils.logging import logger
from ...utils.memory_budget import MemoryBudgetError, MemoryLedger
from ...utils.numba import numba_threads
from ...utils.warnings import warn
from .enrichment_store import (
    _ENRICHMENT_LAYOUT,
    _EnrichmentScorer,
    _enrichment_artifact_matches,
    _load_enrichment_result,
    _write_enrichment_slot,
)
from .statistical_store import (
    read_statistical_slot,
    statistical_reuse_validator,
    write_statistical_slot,
)

if TYPE_CHECKING:
    from ...features.aggregation import BulkProfiles
    from ..mapping_datastore import MappingDatastore as _FeatureOperationsBase
else:
    _FeatureOperationsBase = object


def _read_arrays(
    group: zarr.Group, names: tuple[str, ...], *, workers: int
) -> list[np.ndarray]:
    from ...storage.stores import run_concurrently

    def reader(name: str) -> Callable[[], np.ndarray]:
        return lambda: np.asarray(as_zarr_array(group[name], name=name)[:])

    return run_concurrently([reader(name) for name in names], workers=workers)


def _write_compact_marker_stats(
    cluster_group: zarr.Group,
    stats: np.ndarray,
) -> None:
    from ...storage.arrays import create_zarr_dataset

    n_features = int(stats.shape[0])
    n_stats = int(stats.shape[1])
    arr = create_zarr_dataset(
        cluster_group,
        "stats",
        (n_features, n_stats),
        "float64",
        (n_features, n_stats),
    )
    arr[:] = stats


def _validate_marker_group_label(label: str) -> None:
    """Reject a blank group label, which CyteArc's groupings count as missing."""
    if not label.strip():
        raise ValueError(
            f"Marker group label {label!r} is blank, and CyteArc's groupings count "
            "a blank label as missing. Label these cells in a cell metadata "
            "column, or leave them out with select_cells, then freeze the labels "
            "with snapshot_cluster_labels before running markers.search."
        )


def _group_assignment_digest(values: np.ndarray) -> str:
    return array_digest(np.asarray(values).astype(str))


def _matplotlib_available() -> bool:
    """Return whether matplotlib, an optional dependency, can be imported."""
    try:
        import matplotlib  # noqa: F401
    except ImportError:
        return False
    return True


def _hvg_batch_argument(batch: object, columns: Sequence[str]) -> None:
    """Check the ``batch`` of ``features.hvgs`` before anything is written.

    Raises:
        TypeError: If ``batch`` is not None, a column name, or an ArtifactRef.
        KeyError: If the column is not in the cell metadata.
        ValueError: If the artifact holds no categorical cell labels.
    """
    if batch is None:
        return
    if isinstance(batch, str):
        if batch not in columns:
            raise KeyError(f"Batch column {batch!r} is not in the cell metadata")
        return
    if not isinstance(batch, ArtifactRef):
        raise TypeError("batch must be a cell metadata column name or an ArtifactRef")
    grouping_value_name(batch.kind)


def _held_labels(
    values: NDArray[Any] | pd.Categorical, held: NDArray[np.bool_]
) -> list[Any]:
    """Return the distinct labels of the cells that ``held`` marks, sorted.

    A Categorical's labels are the categories that those cells' codes name,
    as Python values, so no cell's label is made.
    """
    if not isinstance(values, pd.Categorical):
        return sorted(set(values[held]))
    named = np.bincount(
        np.asarray(values.codes)[held], minlength=len(values.categories)
    )
    return sorted(values.categories[named > 0].tolist())


#: The diagnostics that an HVG selection saves: how many features it selected;
#: the median detection of the selected features over that of the features it
#: could select (see ``selected_detection_ratio``); and with a batch, how many
#: batches it ranked and how many of them, with up to five examples, held
#: fewer candidates than ``top_n``. A selection warns from them when it is
#: computed and when it is reused.
HVG_DIAGNOSTICS = (
    "selectedFeatures",
    "selectedDetectionRatio",
    "batches",
    "batchesBelowTopN",
    "batchBelowTopNExamples",
)
declare_diagnostics("select_hvgs", HVG_DIAGNOSTICS, call="ds.features.hvgs")


@dataclass(frozen=True, slots=True)
class _HvgSelection:
    """The operation that names an HVG selection's warnings."""

    operation: str = "select_hvgs"


def _hvg_diagnostics(
    selected: np.ndarray,
    *,
    top_n: int,
    detection_ratio: float | None,
    batch_names: Sequence[str] | None = None,
    batch_candidates: np.ndarray | None = None,
) -> dict[str, Any]:
    """The diagnostics of an HVG selection, by batch when ``batch_names`` is given."""
    diagnostics: dict[str, Any] = {
        "selectedFeatures": int(np.count_nonzero(selected)),
        "selectedDetectionRatio": detection_ratio,
        "batches": None,
        "batchesBelowTopN": None,
        "batchBelowTopNExamples": [],
    }
    if batch_names is None:
        return diagnostics
    assert batch_candidates is not None
    # One batch is the whole selection, whose shortfall the selected count reports.
    short = (
        [index for index, count in enumerate(batch_candidates) if count < top_n]
        if len(batch_names) > 1
        else []
    )
    diagnostics.update(
        batches=len(batch_names),
        batchesBelowTopN=len(short),
        batchBelowTopNExamples=[
            f"{batch_names[index]} ({int(batch_candidates[index])})"
            for index in short[:EXAMPLES]
        ],
    )
    return diagnostics


def _hvg_rules(top_n: int) -> tuple[DiagnosticRule, ...]:
    """The warnings of an HVG selection for ``top_n``, from its diagnostics."""

    def short_batches(numbers: Any) -> str:
        examples = list(numbers["batchBelowTopNExamples"])
        others = (
            "" if len(examples) == numbers["batchesBelowTopN"] else ", among others"
        )
        return (
            f"{numbers['batchesBelowTopN']} of {numbers['batches']} batches have "
            f"fewer HVG candidates than top_n={top_n}, so all of their candidates "
            f"count as highly variable in them: {', '.join(examples)}{others}"
        )

    def few_selected(numbers: Any) -> str:
        n_selected = numbers["selectedFeatures"]
        if numbers["batches"] is not None and numbers["batches"] > 1:
            return (
                f"Only {n_selected} features are highly variable in some batch, "
                f"fewer than top_n={top_n}; all of them are selected"
            )
        return (
            f"Only {n_selected} features passed the HVG candidate filters, fewer "
            f"than top_n={top_n}; all of them are selected"
        )

    return (
        DiagnosticRule(
            "batchesBelowTopN",
            applies=lambda numbers: bool(numbers["batchesBelowTopN"]),
            message=short_batches,
        ),
        DiagnosticRule(
            "selectedFeatures",
            applies=lambda numbers: int(numbers["selectedFeatures"]) < top_n,
            message=few_selected,
        ),
    )


def _warn_hvg_selection(root: zarr.Group, ref: ArtifactRef, top_n: int) -> None:
    """Warn from a selection's saved diagnostics, whether computed or reused."""
    warn_diagnostics(
        _HvgSelection(), inspect_artifact(root, ref).diagnostics, _hvg_rules(top_n)
    )


# Why each gene selection flavor that models counts needs them.
_COUNT_MODEL_FLAVORS = {
    "seurat_v3": "it models the variance of each gene's counts",
    "pearson_residuals": "it compares each count with a negative binomial expectation",
}


class _FeatureOperationsMixin(_FeatureOperationsBase):
    @validation_scoped
    def _features_universe(
        self,
        *,
        from_assay: str | None = None,
    ) -> ArtifactRef:
        """Create or reuse the canonical all-true feature universe.

        The universe is an artifact only. It is never mirrored into feature
        metadata or registered under a mutable label. A read-only store
        returns a saved universe and refuses only to create one.
        """
        resolved_assay = self._get_assay(from_assay)
        feature_ids_fingerprint = _ordered_feature_ids_fingerprint(resolved_assay.z)
        values = np.ones(resolved_assay.feats.N, dtype=bool)
        payload_fingerprint = fingerprint_array(values)
        dataset_fingerprint = self._ensure_dataset_fingerprint(resolved_assay.name)
        planned = _feature_selection_plan(
            self.zw,
            assay=resolved_assay.name,
            n_features=resolved_assay.feats.N,
            ordered_feature_ids_fingerprint=feature_ids_fingerprint,
            operation="create_all_features",
            parameters={
                "dataset_fingerprint": str(dataset_fingerprint),
                "ordered_feature_ids_fingerprint": feature_ids_fingerprint,
            },
            inputs={},
            execution_options={},
            expected_payload_fingerprint=payload_fingerprint,
        )
        if not planned.reused:
            self._require_writable("select_all_features")
        _write_feature_selection(
            self.zw,
            planned,
            ordered_feature_ids_fingerprint=feature_ids_fingerprint,
            payload={"values": values},
        )
        return planned.ref

    @validation_scoped
    def _features_snapshot(
        self,
        *,
        from_assay: str | None = None,
        mask: np.ndarray | None = None,
        feature_indexes: Sequence[int] | None = None,
        invalidate_cache: bool = False,
    ) -> ArtifactRef:
        """Persist an explicit feature mask as an immutable artifact.

        A read-only store returns a saved selection of the same mask and
        refuses only to create one.
        """
        invalidate_cache = bool_argument(invalidate_cache, "invalidate_cache")
        assay = self._get_assay(from_assay)
        all_features = self._features_universe(from_assay=assay.name)
        if (mask is None) == (feature_indexes is None):
            raise ValueError("Provide exactly one of mask or feature_indexes")
        if mask is not None:
            if not isinstance(mask, np.ndarray):
                raise TypeError("mask must be a NumPy array")
            if mask.shape != (assay.feats.N,):
                raise ValueError(f"mask must have shape ({assay.feats.N},)")
            if mask.dtype != np.dtype(bool):
                raise TypeError("mask must have boolean dtype")
            values = mask.copy()
        else:
            assert feature_indexes is not None
            indexes = np.asarray(feature_indexes)
            if indexes.ndim != 1:
                raise ValueError("feature_indexes must be one-dimensional")
            if indexes.size and not np.issubdtype(indexes.dtype, np.integer):
                raise TypeError("feature_indexes must contain only integers")
            indexes = indexes.astype(np.int64, copy=False)
            if np.any(indexes < 0) or np.any(indexes >= assay.feats.N):
                raise IndexError("feature_indexes contains an out-of-range index")
            if has_duplicates(indexes):
                raise ValueError("feature_indexes contains duplicate indexes")
            values = np.zeros(assay.feats.N, dtype=bool)
            values[indexes] = True
        if not values.any():
            raise ValueError("Feature selection must contain at least one feature")
        feature_ids_fingerprint = _ordered_feature_ids_fingerprint(assay.z)
        values_fingerprint = fingerprint_array(values)
        planned = _feature_selection_plan(
            self.zw,
            assay=assay.name,
            n_features=assay.feats.N,
            ordered_feature_ids_fingerprint=feature_ids_fingerprint,
            operation="set_feature_selection",
            parameters={"values_fingerprint": values_fingerprint},
            inputs={"all_features": all_features},
            execution_options={"invalidate_cache": invalidate_cache},
            expected_payload_fingerprint=values_fingerprint,
            invalidate_cache=invalidate_cache,
        )
        if not planned.reused:
            self._require_writable("set_feature_selection")
        _write_feature_selection(
            self.zw,
            planned,
            ordered_feature_ids_fingerprint=feature_ids_fingerprint,
            payload={"values": values},
        )
        return planned.ref

    @validation_scoped
    def _features_detected(
        self,
        cell_selection: ArtifactRef,
        *,
        from_assay: str | None = None,
        min_cells: int = 20,
        invalidate_cache: bool = False,
    ) -> ArtifactRef:
        """Select features detected in at least ``min_cells`` selected cells.

        A read-only store returns a saved selection and refuses only to
        compute one, before it reads the counts. On a store merged from
        sources that measured different features, a feature that some source
        of the selected cells did not measure is left out, with a warning,
        and the selection records the features that every such source
        measured as ``measured_features_fingerprint``.

        Raises:
            UnmeasuredCellsError: If the assay did not measure a selected cell.
            PermissionError: If the selection or its feature summary must be
                computed and the store is not opened with ``zarr_mode='r+'``.
            ValueError: If no feature was measured by every source of the
                selected cells.
        """
        invalidate_cache = bool_argument(invalidate_cache, "invalidate_cache")
        if isinstance(min_cells, bool) or not isinstance(min_cells, int):
            raise TypeError("min_cells must be an integer")
        if min_cells < 0:
            raise ValueError("min_cells must be non-negative")
        if not isinstance(cell_selection, ArtifactRef):
            raise TypeError("cell_selection must be an ArtifactRef")
        assay = self._get_assay(from_assay)
        self._require_measured_cells(
            assay.name, cell_selection, operation="select_detected_features"
        )
        # Only a store whose record leaves out a feature reads the selected
        # cells here.
        measured = leave_out_unmeasured_features(
            assay.cells,
            assay.feats,
            partial(
                read_stored_selection_indices,
                self.zw,
                cell_selection,
                kind="cell_selection",
                scope="datastore",
                assay=None,
                table_path="cellData",
            ),
            assay=assay.name,
            analysis="features.detected",
            kind="feature",
            of_cells="the selected cells",
            remedy="Select the detected features of the cells of one source.",
        )
        summary_ref = ensure_feature_summary(
            self.zw,
            assay,
            cell_selection,
            invalidate_cache=invalidate_cache,
        )
        feature_ids_fingerprint = _ordered_feature_ids_fingerprint(assay.z)
        parameters: dict[str, Any] = {"min_cells": min_cells}
        if measured is not None:
            parameters["measured_features_fingerprint"] = fingerprint_array(measured)
        planned = _feature_selection_plan(
            self.zw,
            assay=assay.name,
            n_features=assay.feats.N,
            ordered_feature_ids_fingerprint=feature_ids_fingerprint,
            operation="select_detected_features",
            parameters=parameters,
            inputs={"feature_summary": summary_ref},
            execution_options={"invalidate_cache": invalidate_cache},
            invalidate_cache=invalidate_cache,
        )
        if not planned.reused:
            self._require_writable("select_detected_features")
            n_selected = feature_summary_selected_count(self.zw, cell_selection)
            summary = feature_summary_values(
                self.zw,
                summary_ref,
                n_selected=n_selected,
            )
            detected = summary.get("normed_n")
            if detected is None:
                detected = summary["document_frequency"]
            detected_values = np.asarray(detected >= min_cells, dtype=bool)
            if measured is not None:
                detected_values &= measured
            if not detected_values.any():
                raise ValueError(
                    "Detected-feature selection contains no features; lower min_cells"
                )
            _write_feature_selection(
                self.zw,
                planned,
                ordered_feature_ids_fingerprint=feature_ids_fingerprint,
                payload={"values": detected_values},
            )
        return planned.ref

    def _hvg_batch_codes(
        self,
        batch: str | ArtifactRef,
        cell_selection: ArtifactRef,
        *,
        invalidate_cache: bool,
    ) -> tuple[ArtifactRef, str | None, np.ndarray, list[str]]:
        """Freeze the batch labels of the selected cells and code them.

        A column name is snapshotted, so the selection records the labels it
        read; a label artifact is recorded as it is. Returns the recorded
        input, the column name or None, each selected cell's batch code, and
        the batch names in code order.

        Raises:
            ValueError: If a selected cell has no batch label, or a batch has
                fewer than two selected cells.
        """
        if isinstance(batch, str):
            source = snapshot_run_metadata(
                self.zw,
                table_path="cellData",
                id_column="ids",
                columns=(batch,),
                axis="cell",
                invalidate_cache=invalidate_cache,
            )
            snapshot = validate_run_metadata_snapshot(
                self.zw,
                source,
                axis="cell",
                assay=None,
                table_path="cellData",
                ordered_columns=(batch,),
            )
            values = as_zarr_array(snapshot[batch], name=batch)
            cell_idx = read_stored_selection_indices(
                self.zw,
                cell_selection,
                kind="cell_selection",
                scope="datastore",
                assay=None,
                table_path="cellData",
            )
            labels = np.asarray(read_array_rows_chunkwise(values, cell_idx))
            mask = linked_missing_mask(snapshot, batch, values=values)
            missing = (
                None
                if mask is None
                else np.asarray(read_array_rows_chunkwise(mask, cell_idx), dtype=bool)
            )
            column: str | None = batch
        else:
            source = batch
            resolved = resolve_grouping(
                self.zw, self.cells, batch, cell_selection=cell_selection
            )
            labels, missing, column = resolved.labels, resolved.missing_mask, None
        unlabeled = int((~valid_category_mask(labels, missing_mask=missing)).sum())
        if unlabeled:
            raise ValueError(
                f"The batch labels miss {unlabeled} selected cells; select the "
                "labeled cells with select_cells before selecting highly "
                "variable genes by batch"
            )
        names, codes = np.unique(np.asarray(labels).astype(str), return_inverse=True)
        sizes = np.bincount(codes, minlength=len(names))
        small = [
            f"{str(name)!r} ({size})" for name, size in zip(names, sizes) if size < 2
        ]
        if small:
            raise ValueError(
                "Batch-aware HVG selection scores every batch on its own, so every "
                "batch needs at least two selected cells; these have fewer: "
                + ", ".join(small)
                + ". Leave their cells out with select_cells or merge them into "
                "other batches."
            )
        return source, column, codes.astype(np.int64), [str(name) for name in names]

    def _select_hvgs_artifact(
        self,
        *,
        assay: RNAassay,
        cell_selection: ArtifactRef,
        feature_names: np.ndarray,
        feature_snapshot: ArtifactRef,
        min_cells: int | None = None,
        top_n: int = 1000,
        min_var: float = -np.inf,
        max_var: float = np.inf,
        min_mean: float = -np.inf,
        max_mean: float = np.inf,
        n_bins: int = 200,
        lowess_frac: float = 0.1,
        blacklist: str = DEFAULT_HVG_BLACKLIST,
        keep_bounds: bool = False,
        show_plot: bool = True,
        max_cells: float | None = None,
        bin_strategy: Literal["fixed", "adaptive"] = "adaptive",
        flavor: Literal["cytearc", "seurat_v3", "pearson_residuals"] = "cytearc",
        batch: str | ArtifactRef | None = None,
        span: float = DEFAULT_LOESS_SPAN,
        theta: float = DEFAULT_PEARSON_THETA,
        clip: float | None = None,
        invalidate_cache: bool = False,
        **plot_kwargs: Any,
    ) -> ArtifactRef:
        """Create or reuse an HVG artifact without creating a mutable alias."""
        if flavor in _COUNT_MODEL_FLAVORS:
            assay.require_counts(
                f"flavor={flavor!r}",
                _COUNT_MODEL_FLAVORS[flavor],
                "Use flavor='cytearc', which ranks genes by the variance of their "
                "normalized values",
            )
        # The checked blacklist is the given text, which the record keeps.
        min_cells, top_n, n_bins, lowess_frac, keep_bounds, bin_strategy, _ = (
            hvg_options(
                min_cells=min_cells,
                top_n=top_n,
                n_bins=n_bins,
                lowess_frac=lowess_frac,
                keep_bounds=keep_bounds,
                bin_strategy=bin_strategy,
                blacklist=blacklist,
            )
        )
        options = hvg_flavor_options(
            flavor=flavor,
            max_cells=max_cells,
            min_mean=min_mean,
            max_mean=max_mean,
            min_var=min_var,
            max_var=max_var,
            n_bins=n_bins,
            lowess_frac=lowess_frac,
            bin_strategy=bin_strategy,
            span=span,
            theta=theta,
            clip=clip,
        )
        _hvg_batch_argument(batch, self.cells.columns)
        blacklist_fingerprint = (
            fingerprint_array(regex_match_mask(feature_names, blacklist))
            if blacklist
            else None
        )
        n_selected = feature_summary_selected_count(self.zw, cell_selection)
        min_cells, max_cells_int = resolve_hvg_detection_bounds(
            min_cells,
            max_cells,
            n_selected=n_selected,
            keep_bounds=keep_bounds,
            flavor=options.flavor,
        )
        parameters: dict[str, Any] = {
            **({} if options.flavor == "cytearc" else {"flavor": options.flavor}),
            "min_cells": min_cells,
            "max_cells": max_cells_int,
            "top_n": top_n,
        }
        if options.flavor == "cytearc":
            parameters.update(
                min_var=min_var,
                max_var=max_var,
                min_mean=min_mean,
                max_mean=max_mean,
                n_bins=n_bins,
                lowess_frac=lowess_frac,
            )
        parameters["blacklist"] = blacklist
        if blacklist_fingerprint is not None:
            parameters["blacklist_fingerprint"] = blacklist_fingerprint
        parameters["keep_bounds"] = keep_bounds
        if options.flavor == "cytearc":
            parameters["bin_strategy"] = bin_strategy
            if bin_strategy == "adaptive":
                parameters.update(
                    variance_estimator="regularized_local_quantile",
                    variance_quantile=_ADAPTIVE_QUANTILE,
                )
        elif options.flavor == "seurat_v3":
            parameters["span"] = options.span
        else:
            parameters.update(theta=options.theta, clip=options.clip)
        selected_cells = cache(
            partial(
                read_stored_selection_indices,
                self.zw,
                cell_selection,
                kind="cell_selection",
                scope="datastore",
                assay=None,
                table_path="cellData",
            )
        )
        # Genes that some source of the selected cells did not measure are
        # scored as a store of the others alone scores them, and never
        # selected; the selection then records which genes every source
        # measured. Only a store with such genes reads the selected cells here.
        measured = leave_out_unmeasured_features(
            assay.cells,
            assay.feats,
            selected_cells,
            assay=assay.name,
            analysis="features.hvgs",
            kind="gene",
            of_cells="the selected cells",
            remedy="Select the highly variable genes of the cells of one source.",
            names=feature_names,
        )
        if measured is not None:
            parameters["measured_features_fingerprint"] = fingerprint_array(measured)
        if options.flavor == "cytearc" and (batch is not None or measured is not None):
            # The counts' values then come from the assay's normalizer and
            # size factor, which the feature summary records otherwise.
            parameters["normalization_method"] = callable_identity(assay.normMethod)
            parameters["size_factor"] = assay.sf
        feature_ids_fingerprint = _ordered_feature_ids_fingerprint(assay.z)
        execution_options = {
            "show_plot": show_plot,
            "plot_kwargs": plot_kwargs,
            "nthreads": assay.nthreads,
            "invalidate_cache": invalidate_cache,
        }
        if options.flavor == "cytearc" and batch is None and measured is None:
            return self._select_hvgs_from_summary(
                assay=assay,
                cell_selection=cell_selection,
                feature_names=feature_names,
                feature_snapshot=feature_snapshot,
                parameters=parameters,
                execution_options=execution_options,
                n_selected=n_selected,
                min_var=min_var,
                max_var=max_var,
                min_mean=min_mean,
                max_mean=max_mean,
                show_plot=show_plot,
                invalidate_cache=invalidate_cache,
                plot_kwargs=plot_kwargs,
            )
        inputs: dict[str, Any] = {
            "cell_selection": cell_selection,
            "dataset_fingerprint": read_dataset_fingerprint(assay.z),
            "feature_snapshot": feature_snapshot,
        }
        names = ["all"]
        if batch is not None:
            source, column, codes, names = self._hvg_batch_codes(
                batch, cell_selection, invalidate_cache=invalidate_cache
            )
            inputs["batch"] = source
            if column is not None:
                parameters["batch_column"] = column
        elif n_selected < 2:
            raise ValueError(
                f"flavor={options.flavor!r} needs at least two selected cells"
            )
        payload_names: tuple[str, ...] = (
            "values",
            "corrected_variance",
            "mean_nonzero",
            "detected",
        )
        if batch is not None:
            payload_names += ("batch_count", "median_batch_rank")
        planned = _feature_selection_plan(
            self.zw,
            assay=assay.name,
            n_features=assay.feats.N,
            ordered_feature_ids_fingerprint=feature_ids_fingerprint,
            operation="select_hvgs",
            parameters=parameters,
            inputs=inputs,
            execution_options=execution_options,
            payload_names=payload_names,
            invalidate_cache=invalidate_cache,
        )
        if not planned.reused:
            self._require_writable("select_hvgs")
            cell_idx = np.asarray(selected_cells(), dtype=np.int64)
            if batch is None:
                codes = np.zeros(len(cell_idx), dtype=np.int64)
            scores = assay._batch_hvg_scores(
                cell_idx,
                codes,
                len(names),
                flavor=options.flavor,
                n_bins=n_bins,
                lowess_frac=lowess_frac,
                bin_strategy=bin_strategy,
                span=options.span,
                theta=options.theta,
                clip=options.clip,
                measured=measured,
            )
            ranking = select_batch_highly_variable_features(
                scores.scores,
                scores.mean_nonzero,
                scores.detected,
                feature_names,
                min_cells=min_cells,
                max_cells=max_cells_int,
                top_n=top_n,
                min_var=min_var,
                max_var=max_var,
                min_mean=min_mean,
                max_mean=max_mean,
                blacklist=blacklist,
                keep_bounds=keep_bounds,
                active_features=measured,
            )
            logger.info(f"{int(ranking.selected.sum())} genes marked as HVGs")
            payload = {
                "values": ranking.selected,
                "corrected_variance": scores.scores.mean(axis=0),
                "mean_nonzero": scores.pooled_mean_nonzero,
                "detected": scores.detected,
                "batch_count": ranking.batch_count.astype(np.float64),
                "median_batch_rank": ranking.median_rank,
            }
            _write_feature_selection(
                self.zw,
                planned,
                ordered_feature_ids_fingerprint=feature_ids_fingerprint,
                payload=payload,
                payload_names=payload_names,
                diagnostics=_hvg_diagnostics(
                    ranking.selected,
                    top_n=top_n,
                    detection_ratio=selected_detection_ratio(
                        ranking.selected,
                        scores.detected,
                        feature_names,
                        min_cells=min_cells,
                        max_cells=max_cells_int,
                        keep_bounds=keep_bounds,
                        blacklist=blacklist,
                    ),
                    batch_names=None if batch is None else names,
                    batch_candidates=ranking.batch_candidates,
                ),
            )
        _warn_hvg_selection(self.zw, planned.ref, top_n)
        if show_plot:
            from ...plotting import highly_variable_features

            highly_variable_features(
                mean_nonzero=_feature_selection_values(
                    self.zw, planned.ref, "mean_nonzero"
                ),
                corrected_variance=_feature_selection_values(
                    self.zw, planned.ref, "corrected_variance"
                ),
                n_cells=_feature_selection_values(self.zw, planned.ref, "detected"),
                selected=_feature_selection_values(self.zw, planned.ref),
                show=True,
                **plot_kwargs,
            )
        return planned.ref

    def _select_hvgs_from_summary(
        self,
        *,
        assay: RNAassay,
        cell_selection: ArtifactRef,
        feature_names: np.ndarray,
        feature_snapshot: ArtifactRef,
        parameters: dict[str, Any],
        execution_options: dict[str, Any],
        n_selected: int,
        min_var: float,
        max_var: float,
        min_mean: float,
        max_mean: float,
        show_plot: bool,
        invalidate_cache: bool,
        plot_kwargs: dict[str, Any],
    ) -> ArtifactRef:
        """Select the cytearc flavor's HVGs of all selected cells from their summary."""
        summary_ref = ensure_feature_summary(
            self.zw,
            assay,
            cell_selection,
            invalidate_cache=invalidate_cache,
        )
        feature_ids_fingerprint = _ordered_feature_ids_fingerprint(assay.z)
        planned = _feature_selection_plan(
            self.zw,
            assay=assay.name,
            n_features=assay.feats.N,
            ordered_feature_ids_fingerprint=feature_ids_fingerprint,
            operation="select_hvgs",
            parameters=parameters,
            inputs={
                "feature_summary": summary_ref,
                "feature_snapshot": feature_snapshot,
            },
            execution_options=execution_options,
            payload_names=("values", "corrected_variance"),
            invalidate_cache=invalidate_cache,
        )
        summary: dict[str, np.ndarray] | None = None
        if not planned.reused:
            self._require_writable("select_hvgs")
            summary = feature_summary_values(
                self.zw,
                summary_ref,
                n_selected=n_selected,
            )
            values, corrected_variance = assay._select_hvgs(
                summary,
                n_selected=n_selected,
                min_cells=parameters["min_cells"],
                max_cells=parameters["max_cells"],
                top_n=parameters["top_n"],
                min_var=min_var,
                max_var=max_var,
                min_mean=min_mean,
                max_mean=max_mean,
                n_bins=parameters["n_bins"],
                lowess_frac=parameters["lowess_frac"],
                blacklist=parameters["blacklist"],
                keep_bounds=parameters["keep_bounds"],
                bin_strategy=parameters["bin_strategy"],
                feature_names=feature_names,
            )
            _write_feature_selection(
                self.zw,
                planned,
                ordered_feature_ids_fingerprint=feature_ids_fingerprint,
                payload={
                    "values": np.asarray(values, dtype=bool),
                    "corrected_variance": corrected_variance,
                },
                payload_names=("values", "corrected_variance"),
                diagnostics=_hvg_diagnostics(
                    values,
                    top_n=parameters["top_n"],
                    detection_ratio=selected_detection_ratio(
                        values,
                        summary["normed_n"],
                        feature_names,
                        min_cells=parameters["min_cells"],
                        max_cells=parameters["max_cells"],
                        keep_bounds=parameters["keep_bounds"],
                        blacklist=parameters["blacklist"],
                    ),
                ),
            )
        _warn_hvg_selection(self.zw, planned.ref, parameters["top_n"])
        if show_plot:
            if summary is None:
                summary = feature_summary_values(
                    self.zw,
                    summary_ref,
                    n_selected=n_selected,
                )
            assay._plot_hvgs(
                summary,
                _feature_selection_values(self.zw, planned.ref),
                _feature_selection_values(
                    self.zw,
                    planned.ref,
                    "corrected_variance",
                ),
                **plot_kwargs,
            )
        return planned.ref

    @validation_scoped
    def _features_hvgs(
        self,
        cell_selection: ArtifactRef,
        *,
        from_assay: str | None = None,
        min_cells: int | None = None,
        top_n: int = 1000,
        min_var: float = -np.inf,
        max_var: float = np.inf,
        min_mean: float = -np.inf,
        max_mean: float = np.inf,
        n_bins: int = 200,
        lowess_frac: float = 0.1,
        blacklist: str = DEFAULT_HVG_BLACKLIST,
        keep_bounds: bool = False,
        show_plot: bool = True,
        max_cells: float | None = None,
        bin_strategy: Literal["fixed", "adaptive"] = "adaptive",
        flavor: Literal["cytearc", "seurat_v3", "pearson_residuals"] = "cytearc",
        batch: str | ArtifactRef | None = None,
        span: float = DEFAULT_LOESS_SPAN,
        theta: float = DEFAULT_PEARSON_THETA,
        clip: float | None = None,
        invalidate_cache: bool = False,
        **plot_kwargs: Any,
    ) -> ArtifactRef:
        """Persist highly variable genes as an immutable feature selection.

        Every flavor scores each gene's variability among the selected cells,
        keeps the candidates that pass the filters below, and selects the
        ``top_n`` candidates with the highest scores, ties broken by lower
        feature index, or every candidate when fewer pass. The filters apply
        before the ranking, so they never shrink the selection below
        ``top_n`` while enough candidates pass. ``flavor`` sets the score:

        - ``"cytearc"`` (default): the variance of library-size normalized
          values, ``sf * count / total`` with the assay's size factor
          (1,000 by default) and no logarithm, divided by an
          expression-dependent background, the lower quartile of the
          variances of genes with a similar mean (``fit_lowess``). A
          corrected variance of 1 lies on the background.
        - ``"seurat_v3"``: the variance-stabilizing transformation of Stuart
          et al. (2019) on raw counts, scanpy's ``flavor="seurat_v3"``. A
          local quadratic regression of log10 variance on log10 mean with
          ``span`` gives each gene an expected variance, counts are
          standardized with it and clipped ``sqrt(n)`` standard deviations
          above the mean, and the score is the variance of the standardized
          values.
        - ``"pearson_residuals"``: the variance of analytic Pearson residuals
          of the raw counts with overdispersion ``theta``, clipped at
          ``clip`` or ``sqrt(n)``, Lause, Berens and Kobak (2021), scanpy's
          experimental ``flavor="pearson_residuals"``. The expected count of
          a gene in a cell is the cell's prepared total times the gene's
          share of the counts.

        seurat_v3 and pearson_residuals read the counts and the prepared cell
        totals and ignore the assay's ``normMethod``. Each passes over the
        counts twice, seurat_v3 reading again only genes with a count above
        their clip.

        With ``batch``, every batch is scored on its own, each batch's
        ``top_n`` candidates are highly variable in it, and genes are
        selected by the number of batches in which they are highly variable,
        most first, then by their median rank in those batches. This is the
        order of Seurat's ``SelectIntegrationFeatures`` and of scanpy's
        ``flavor="seurat_v3_paper"``; scanpy's ``flavor="seurat_v3"`` sorts by
        median rank first. The stored ``corrected_variance`` is then the mean
        score over the batches, and the selection also stores each gene's
        ``batch_count`` and ``median_batch_rank`` (NaN for a gene that no
        batch ranks among its ``top_n``). The cytearc flavor scores each
        batch's values under the assay's ``normMethod`` and ``sf``, which the
        selection records as the ``normalization_method`` and ``size_factor``
        of its parameters, so a call under another normalizer or size factor
        computes a selection of its own.

        On a store merged from sources that measured different genes, as its
        feature columns ``measured_in_<source>`` record, a gene that some
        source of the selected cells did not measure is left out, with a
        warning that names such genes, since its zero counts in that source's
        cells are not measurements. Every flavor then scores the other genes
        as a store of them alone scores them, each cell's total taken over
        them, its prepared total less its counts of the other genes, and the
        cytearc flavor reads the counts as batch-aware selections do; the left-out
        genes score 0, hold no statistics and are never selected. The
        selection records the genes that every source of the cells measured,
        as the fingerprint ``measured_features_fingerprint`` of its
        parameters, and a cytearc selection also the ``normalization_method``
        and ``size_factor`` of the values it reads.

        The artifact holds the ``values`` mask and each gene's
        ``corrected_variance`` (the flavor's score). seurat_v3,
        pearson_residuals, and batch-aware selections also store each gene's
        ``mean_nonzero`` and ``detected`` count, which their plot shows.

        The selection saves its diagnostics, which
        ``ds.artifacts.inspect(ref).diagnostics`` returns:
        ``selectedFeatures``, the genes selected; ``selectedDetectionRatio``,
        the median number of selected cells that detect a selected gene over
        the same median for the genes it could select (detected, within the
        detection bounds and outside the blacklist), or None when none is
        detected and for a selection that CyteArc 1.4.0 saved, which did not
        measure it; and with ``batch``,
        ``batches``, ``batchesBelowTopN``, the batches with fewer candidates
        than ``top_n``, and ``batchBelowTopNExamples``, up to five of them with
        their candidate counts. When fewer than ``top_n`` genes are selected,
        or some batch holds fewer candidates than ``top_n``, a
        ``DiagnosticWarning`` says so each time the selection is computed or
        reused.

        Extra keyword arguments are options of
        :func:`cytearc.plotting.highly_variable_features`, used when
        ``show_plot`` is True. Any other keyword raises ``TypeError``, and an
        option value that the plot refuses raises the plot's error, before
        anything is computed or saved; without matplotlib, which looks up the
        plot's colormaps, only the keywords are checked. A read-only store
        returns a saved selection and refuses only to compute one.

        Args:
            cell_selection: The cells whose variability is scored.
            from_assay: The RNA assay; the default assay when None.
            min_cells: Keep genes detected in at least this many selected
                cells. None uses the flavor's default: for cytearc, the cube
                root of the number of selected cells rounded up and at least
                20 (47 at 100,000 cells, 100 at 1,000,000), or for a
                selection of fewer than 381 cells, 5% of them rounded up and
                at least 5; for the other flavors, 0.
            top_n: The number of genes to select, and with ``batch`` the
                number that each batch ranks as highly variable.
            min_var: cytearc only. The log2 of the smallest corrected
                variance to keep: a gene stays only if its corrected variance
                exceeds ``2**min_var``. ``-np.inf`` sets no bound.
            max_var: cytearc only. The log2 of the largest corrected variance
                to keep, ``2**max_var``. ``np.inf`` sets no bound.
            min_mean: cytearc only. The log2 of the smallest mean normalized
                value to keep, where the mean is over the selected cells in
                which the gene is detected, not over all of them: a gene
                stays only if that mean exceeds ``2**min_mean``.
                ``min_mean=0`` keeps genes whose mean over detected cells
                exceeds 1 normalized count. ``-np.inf`` sets no bound.
            max_mean: cytearc only. The log2 of the largest such mean,
                ``2**max_mean``. ``np.inf`` sets no bound.
            n_bins: cytearc only. The number of points at which the adaptive
                background is evaluated, or of bins of the fixed one.
            lowess_frac: cytearc only. The background's window radius as a
                fraction of the log-mean range.
            blacklist: A case-insensitive regular expression; genes whose
                names match it from their start are never selected. The
                default excludes every family of
                ``cytearc.features.gene_families``; ``""`` excludes none.
            keep_bounds: Keep genes equal to a bound, which every bound
                excludes otherwise.
            show_plot: Plot the mean-variance diagnostic. Without matplotlib,
                a warning says so and the selection is returned unplotted.
            max_cells: Keep genes detected in fewer than this many selected
                cells (at most this many with ``keep_bounds``). None uses
                the flavor's default: for cytearc, exclude genes detected in
                more than 99.5% of the selected cells; for the other
                flavors, no bound. ``np.inf`` sets no bound.
            bin_strategy: cytearc only. ``"adaptive"`` local quantile
                regression or ``"fixed"`` LOWESS over the minimum-variance
                gene of each bin.
            flavor: ``"cytearc"``, ``"seurat_v3"``, or
                ``"pearson_residuals"``.
            batch: A cell metadata column, whose current values are
                snapshotted, or a label artifact such as a clustering or HTO
                identities, whose labels are the batches. Every selected cell
                needs a label, and every batch at least two selected cells.
                The detection bounds count the detections over every selected
                cell; the mean and variance bounds apply within each batch.
            span: seurat_v3 only. The fraction of genes in each local fit of
                the trend.
            theta: pearson_residuals only. The negative binomial
                overdispersion.
            clip: pearson_residuals only. The largest absolute residual; None
                clips at the square root of each batch's cell count.
            invalidate_cache: Compute again even when a matching selection
                exists.
            **plot_kwargs: Options of the plot.

        Returns:
            The reference of the ``feature_selection`` artifact. Its
            provenance records the resolved ``min_cells`` and ``max_cells``.

        Raises:
            TypeError: If an option has the wrong type or a keyword is unknown.
            ValueError: If an option is invalid or does not apply to the
                flavor, a batch is missing or too small, or no gene passes
                the filters.
            KeyError: If the plot's ``theme`` names no theme.
            UnmeasuredCellsError: If the assay did not measure a selected cell.
            PermissionError: If the selection, its feature summary, or its
                feature-name snapshot must be saved and the store is not
                opened with ``zarr_mode='r+'``, before any of them is computed.
        """
        keep_bounds = bool_argument(keep_bounds, "keep_bounds")
        show_plot = bool_argument(show_plot, "show_plot")
        invalidate_cache = bool_argument(invalidate_cache, "invalidate_cache")
        if not isinstance(cell_selection, ArtifactRef):
            raise TypeError("cell_selection must be an ArtifactRef")
        # The snapshots below write, so the options are checked first; the
        # artifact method checks them again.
        hvg_options(
            min_cells=min_cells,
            top_n=top_n,
            n_bins=n_bins,
            lowess_frac=lowess_frac,
            keep_bounds=keep_bounds,
            bin_strategy=bin_strategy,
            blacklist=blacklist,
        )
        hvg_flavor_options(
            flavor=flavor,
            max_cells=max_cells,
            min_mean=min_mean,
            max_mean=max_mean,
            min_var=min_var,
            max_var=max_var,
            n_bins=n_bins,
            lowess_frac=lowess_frac,
            bin_strategy=bin_strategy,
            span=span,
            theta=theta,
            clip=clip,
        )
        _hvg_batch_argument(batch, self.cells.columns)
        if show_plot and not _matplotlib_available():
            warn(
                "features.hvgs draws its mean-variance plot with matplotlib, which "
                "is not installed, so it returns the selection without the plot; "
                "install it with pip install 'cytearc[extra]', or pass "
                "show_plot=False"
            )
            show_plot = False
        if plot_kwargs:
            import inspect

            from ...plotting import highly_variable_features

            accepted = {
                name
                for name, parameter in inspect.signature(
                    highly_variable_features
                ).parameters.items()
                if parameter.kind is inspect.Parameter.KEYWORD_ONLY and name != "show"
            }
            unknown = sorted(set(plot_kwargs) - accepted)
            if unknown:
                raise TypeError(
                    "features.hvgs() got unexpected keyword arguments: "
                    + ", ".join(repr(name) for name in unknown)
                )
            if _matplotlib_available():
                from ...plotting.diagnostics import hvg_plot_options

                # The plot's own checks, so that the selection is not saved
                # before the plot refuses a value, and is recorded with the
                # options as the plot draws them, a colormap by its name.
                plot_kwargs = hvg_plot_options(**plot_kwargs)
        assay = self._get_assay(from_assay)
        if not isinstance(assay, RNAassay):
            raise TypeError(
                "HVG selection can only be applied to an RNAassay; "
                f"received {type(assay).__name__}"
            )
        self._require_measured_cells(
            assay.name, cell_selection, operation="select_hvgs"
        )
        # A read-only store reuses the snapshot and the selection when it
        # holds them, and refuses before it computes either.
        feature_snapshot = snapshot_run_metadata(
            self.zw,
            table_path=f"{assay.name}/featureData",
            id_column="ids",
            columns=("names",),
            axis="feature",
            assay=assay.name,
        )
        feature_names = np.asarray(
            as_zarr_array(
                artifact_group(self.zw, feature_snapshot)["names"],
                name="names",
            )[:]
        )
        ref = self._select_hvgs_artifact(
            assay=assay,
            cell_selection=cell_selection,
            feature_names=feature_names,
            feature_snapshot=feature_snapshot,
            min_cells=min_cells,
            top_n=top_n,
            min_var=min_var,
            max_var=max_var,
            min_mean=min_mean,
            max_mean=max_mean,
            n_bins=n_bins,
            lowess_frac=lowess_frac,
            blacklist=blacklist,
            keep_bounds=keep_bounds,
            show_plot=show_plot,
            max_cells=max_cells,
            bin_strategy=bin_strategy,
            flavor=flavor,
            batch=batch,
            span=span,
            theta=theta,
            clip=clip,
            invalidate_cache=invalidate_cache,
            **plot_kwargs,
        )
        return ref

    def _run_enrichment(
        self,
        *,
        assay: Assay,
        invalidate_cache: bool,
        scorer: _EnrichmentScorer,
    ) -> ArtifactRef:
        """Shared artifact plan, reuse, and write path for enrichment."""
        cell_index = scorer.cell_index
        cell_digest = array_digest(cell_index)
        feature_digest = array_digest(scorer.feature_index)
        attrs: dict[str, Any] = {
            "cell_digest": cell_digest,
            "complete": False,
            "feature_digest": feature_digest,
            "layout": _ENRICHMENT_LAYOUT,
            "method": scorer.method,
            **scorer.method_payload,
        }
        required_arrays = (
            ArrayRequirement(
                "scores",
                shape=(len(cell_index), len(scorer.source_names)),
                dtype_kind="f",
            ),
            ArrayRequirement(
                "cell_index",
                shape=(len(cell_index),),
                dtype_kind="i",
            ),
            ArrayRequirement("matched_feature_index", dtype_kind="i"),
            *scorer.extra_required_arrays,
            ArrayRequirement(
                "source_names",
                shape=(len(scorer.source_names),),
            ),
            ArrayRequirement(
                "source_sizes",
                shape=(len(scorer.source_names),),
                dtype_kind="i",
            ),
        )
        planned = scorer.arguments.plan(
            self.zw,
            scope="assay",
            assay=assay.name,
            invalidate_cache=invalidate_cache,
            required_arrays=required_arrays,
            required_attributes=(
                "method",
                "network_digest",
            ),
            reuse_validator=lambda _ref, group: _enrichment_artifact_matches(
                group,
                attrs=attrs,
                cell_index=cell_index,
                matched_feature_index=scorer.matched_feature_index,
                source_names=scorer.source_names,
                source_sizes=scorer.source_sizes,
                rank_feature_index=scorer.rank_feature_index,
            ),
        )
        if planned.reused:
            return planned.ref
        with (
            artifact_transaction(self.zw, planned) as slot,
            scorer.write_context(),
        ):
            _write_enrichment_slot(
                slot,
                attrs=attrs,
                score_batches=scorer.score_batches(),
                n_cells=len(cell_index),
                source_names=scorer.source_names,
                source_sizes=scorer.source_sizes,
                cell_index=cell_index,
                matched_feature_index=scorer.matched_feature_index,
                rank_feature_index=scorer.rank_feature_index,
                resources=self.resources,
                io=self.storageIo,
                allow_missing=scorer.allow_missing,
                extra_dense=scorer.extra_dense,
                extra_arrays=scorer.extra_arrays,
            )
        return planned.ref

    def _prepare_enrichment_assay(
        self,
        *,
        display_name: str,
        operation: str,
        from_assay: str | None,
        cell_selection: ArtifactRef,
        features: ArtifactRef,
        measured_totals: bool = False,
    ) -> tuple[RNAassay, np.ndarray, np.ndarray, ArtifactRef, np.ndarray | None]:
        """Check an enrichment request and read its cell and feature rows.

        The arguments and the assay type are checked first, then the cells
        against the assay's membership, then that the store is writable.
        The selected features that some source of the cells did not measure
        are left out, through a feature selection of the others. With
        ``measured_totals``, the cells' sources are read once for that and
        for the mask of the features that every source of the cells measured,
        which the last item returns, None when it leaves none out or without
        ``measured_totals``.
        """
        if not isinstance(features, ArtifactRef):
            raise TypeError("features must be an ArtifactRef")
        if not isinstance(cell_selection, ArtifactRef):
            raise TypeError("cell_selection must be an ArtifactRef")
        assay = self._get_assay(from_assay)
        if not isinstance(assay, RNAassay):
            raise TypeError(f"{display_name} can only be run on an RNAassay")
        self._require_measured_cells(assay.name, cell_selection, operation=operation)
        self._require_writable(display_name)
        # Scores are streamed from the counts, so their prepared identity must
        # be intact. The feature-selection lineage binds it to the result.
        self._ensure_dataset_fingerprint(assay.name)
        feature_selection = self._features_resolve(assay.name, features)
        feature_values = np.asarray(
            _feature_selection_values(self.zw, feature_selection), dtype=bool
        )
        cell_index = read_stored_selection_indices(
            self.zw,
            cell_selection,
            kind="cell_selection",
            scope="datastore",
            assay=None,
            table_path="cellData",
        ).astype(np.int64, copy=False)
        if len(cell_index) == 0:
            raise ValueError("Cell selection contains no active cells")
        reading = (
            cells_measured_features(
                assay.cells, assay.feats, cell_index, assay=assay.name
            )
            if measured_totals
            else None
        )
        feature_selection, feature_values = self._measured_feature_selection(
            assay,
            feature_selection,
            feature_values,
            cell_index,
            analysis=f"scores.{display_name.lower()}",
            remedy=(
                "Score the cells of the sources that measured them, or features "
                "that every source measured."
            ),
            measured=reading,
        )
        feature_index = np.flatnonzero(feature_values).astype(np.int64, copy=False)
        return (
            assay,
            cell_index,
            feature_index,
            feature_selection,
            measured_mask(reading),
        )

    @validation_scoped
    def _scores_waggr(
        self,
        net: pd.DataFrame,
        cell_selection: ArtifactRef,
        *,
        from_assay: str | None = None,
        features: ArtifactRef,
        mode: Literal["wmean", "wsum"] = "wmean",
        tmin: int = 5,
        log_transform: bool = False,
        ambiguous_targets: AmbiguousTargets = "drop",
        invalidate_cache: bool = False,
    ) -> ArtifactRef:
        """Score weighted gene sets from streamed normalized RNA counts.

        A target matches the active feature of the same name or, when there is
        none, the one whose name differs only in case. Sources with fewer than
        ``tmin`` matched non-zero edges are removed. Results are written to the
        assay's enrichment group and returned lazily. On a store merged from
        sources that measured different genes, as its feature columns
        ``measured_in_<source>`` record, the genes of ``features`` that some source
        of the selected cells did not measure are left out, through a feature
        selection of the others, with a warning that names them, and each cell's
        library size is its total over the genes that every such source
        measured, as a store of those genes alone holds it: its prepared total
        less its counts of the other genes. The scores then record those genes as
        ``measured_features_fingerprint``.

        Args:
            net: Network with ``source`` and ``target`` columns. An optional
                ``weight`` column supplies signed numeric edge weights. Missing
                weights default to one.
            from_assay: RNA assay to score. The default assay is used when omitted.
            cell_selection: Explicit cells to score.
            features: Explicit feature-selection artifact.
            mode: ``"wmean"`` divides each weighted sum by the sum of absolute
                source weights. ``"wsum"`` returns the weighted sum.
            tmin: Minimum number of matched targets required per source.
            log_transform: Apply ``log1p`` after library-size normalization.
            ambiguous_targets: Handling of a target that matches several active
                features, such as a gene symbol shared by two feature ids.
                ``"drop"`` removes its edges before ``tmin`` pruning, logs a
                warning, and records the target in the artifact's
                ``dropped_ambiguous_targets`` attribute. ``"error"`` raises.
        Returns:
            A complete ``enrichment_scores`` artifact.

        Raises:
            PermissionError: If the store is not opened with ``zarr_mode='r+'``.
            UnmeasuredCellsError: If the assay did not measure a selected cell.
            ValueError: If no selected feature was measured by every source of
                the selected cells.

        Note:
            Cache identity covers selections, method parameters, normalization, and
            the prepared network, whose digest hashes only the retained edges. It
            assumes the stored count matrix is immutable.
        """
        tmin = integer_argument(tmin, "tmin", minimum=1)
        log_transform = bool_argument(log_transform, "log_transform")
        invalidate_cache = bool_argument(invalidate_cache, "invalidate_cache")
        from ...features.enrichment.net import prepare_network
        from ...features.enrichment.waggr import (
            build_waggr_model,
            score_waggr_block,
        )

        if mode not in {"wmean", "wsum"}:
            raise ValueError("mode must be 'wmean' or 'wsum'")
        # Each cell's library size leaves out the genes of its own source that
        # another source of the cells did not measure.
        assay, cell_index, feature_index, feature_selection, measured = (
            self._prepare_enrichment_assay(
                display_name="WAGGR",
                operation="run_waggr",
                from_assay=from_assay,
                cell_selection=cell_selection,
                features=features,
                measured_totals=True,
            )
        )
        feature_names = np.asarray(assay.feats.fetch_all("names"))[feature_index]
        network = prepare_network(
            net,
            active_feature_names=feature_names,
            active_feature_index=feature_index,
            tmin=tmin,
            weighted=True,
            ambiguous_targets=ambiguous_targets,
        )
        if assay.normMethod is not norm_lib_size:
            raise ValueError(
                "WAGGR requires the default norm_lib_size RNA normalization"
            )
        try:
            # A missing size factor raises TypeError here.
            size_factor = float(assay.sf)
        except (TypeError, ValueError) as exc:
            raise ValueError("WAGGR requires a finite positive size factor") from exc
        if not np.isfinite(size_factor) or size_factor <= 0:
            raise ValueError("WAGGR requires a finite positive size factor")

        arguments = WaggrArguments(
            cell_selection=cell_selection,
            feature_selection=feature_selection,
            network_digest=network.network_digest,
            mode=mode,
            tmin=tmin,
            log_transform=log_transform,
            normalization_method=callable_identity(norm_lib_size),
            size_factor=size_factor,
            invalidate_cache=invalidate_cache,
            measured_features_fingerprint=(
                None if measured is None else fingerprint_array(measured)
            ),
        )

        def score_batches() -> Iterator[np.ndarray]:
            cell_scalars = library_size_divisors(
                cell_totals(assay, cell_index, measured),
                source=f"{assay.name}_nCounts",
                copy=False,
            )
            model = build_waggr_model(network)
            raw = assay.rawData[:, network.matched_feature_index][cell_index, :]
            # The stream yields every selected cell once, in order.
            offset = 0
            for raw_block in raw.stream_blocks(
                nthreads=self.nthreads,
                msg="Scoring WAGGR",
                prefetch=1,
            ):
                block = np.asarray(raw_block, dtype=np.float64)
                end = offset + block.shape[0]
                values = size_factor * block / cell_scalars[offset:end].reshape(-1, 1)
                if log_transform:
                    values = np.log1p(values)
                yield score_waggr_block(values, model, mode=mode)
                offset = end

        return self._run_enrichment(
            assay=assay,
            invalidate_cache=invalidate_cache,
            scorer=_EnrichmentScorer(
                method="waggr",
                method_payload={
                    "dropped_ambiguous_targets": list(
                        network.dropped_ambiguous_targets
                    ),
                    "log_transform": log_transform,
                    "network_digest": network.network_digest,
                    "normalization": "norm_lib_size",
                    "size_factor": size_factor,
                    "tmin": tmin,
                    "waggr_mode": mode,
                },
                arguments=arguments,
                cell_index=cell_index,
                feature_index=feature_index,
                matched_feature_index=network.matched_feature_index,
                source_names=network.source_names,
                source_sizes=network.source_sizes,
                rank_feature_index=None,
                extra_required_arrays=(),
                score_batches=score_batches,
            ),
        )

    @validation_scoped
    def _scores_aucell(
        self,
        net: pd.DataFrame,
        cell_selection: ArtifactRef,
        *,
        from_assay: str | None = None,
        features: ArtifactRef,
        tmin: int = 5,
        n_up: int | None = None,
        tie_seed: int = 0,
        ambiguous_targets: AmbiguousTargets = "drop",
        invalidate_cache: bool = False,
    ) -> ArtifactRef:
        """Score gene sets by recovery among each cell's top-ranked RNA features.

        AUCell ranks every feature selected by ``features`` from raw counts. Network
        weights are ignored. A target matches the feature of the same name or, when
        there is none, the one whose name differs only in case. Sources with fewer
        than ``tmin`` matched targets are then removed. On a store merged from
        sources that measured different genes, as its feature columns
        ``measured_in_<source>`` record, the genes of ``features`` that some source
        of the selected cells did not measure are left out, through a feature
        selection of the others, with a warning that names them.

        Args:
            net: Network with ``source`` and ``target`` columns.
            from_assay: RNA assay to score. The default assay is used when omitted.
            cell_selection: Explicit cells to score.
            features: Explicit feature-selection artifact.
            tmin: Minimum number of matched targets required per source.
            n_up: Number of top-ranked features used for recovery. When omitted,
                five percent of the ranking universe is used, clipped to its valid
                range.
            tie_seed: Seed for the global feature permutation used to resolve ties.
            ambiguous_targets: Handling of a target that matches several active
                features, such as a gene symbol shared by two feature ids.
                ``"drop"`` removes its edges before ``tmin`` pruning, logs a
                warning, and records the target in the artifact's
                ``dropped_ambiguous_targets`` attribute. ``"error"`` raises.
        Returns:
            A complete ``enrichment_scores`` artifact.

        Raises:
            PermissionError: If the store is not opened with ``zarr_mode='r+'``.
            UnmeasuredCellsError: If the assay did not measure a selected cell.
            ValueError: If no selected feature was measured by every source of
                the selected cells.

        Note:
            Cache identity covers selections, method parameters, and the prepared
            network, whose digest hashes only the retained edges. It assumes the
            stored count matrix is immutable.
        """
        tmin = integer_argument(tmin, "tmin", minimum=1)
        tie_seed = integer_argument(tie_seed, "tie_seed", minimum=0)
        invalidate_cache = bool_argument(invalidate_cache, "invalidate_cache")
        from ...features.enrichment.aucell import (
            build_gene_set_index,
            make_rank_permutation,
            resolve_n_up,
            score_aucell_block,
        )
        from ...features.enrichment.net import prepare_network

        assay, cell_index, feature_index, feature_selection, _ = (
            self._prepare_enrichment_assay(
                display_name="AUCell",
                operation="run_aucell",
                from_assay=from_assay,
                cell_selection=cell_selection,
                features=features,
            )
        )
        resolved_n_up = resolve_n_up(len(feature_index), n_up)
        feature_names = np.asarray(assay.feats.fetch_all("names"))[feature_index]
        network = prepare_network(
            net,
            active_feature_names=feature_names,
            active_feature_index=feature_index,
            tmin=tmin,
            weighted=False,
            ambiguous_targets=ambiguous_targets,
        )
        permutation = make_rank_permutation(len(feature_index), tie_seed)
        rank_feature_index = feature_index[permutation]

        arguments = AucellArguments(
            cell_selection=cell_selection,
            feature_selection=feature_selection,
            network_digest=network.network_digest,
            tmin=tmin,
            n_up=resolved_n_up,
            tie_seed=tie_seed,
            invalidate_cache=invalidate_cache,
        )

        def score_batches() -> Iterator[np.ndarray]:
            # Built only when scoring: a stored result needs no gene-set index.
            sets = build_gene_set_index(network, rank_feature_index)
            raw = assay.rawData[:, feature_index][cell_index, :]
            for raw_block in raw.stream_blocks(
                nthreads=self.nthreads,
                msg="Scoring AUCell",
                prefetch=1,
            ):
                yield score_aucell_block(
                    np.asarray(raw_block),
                    permutation,
                    sets,
                    n_up=resolved_n_up,
                )

        return self._run_enrichment(
            assay=assay,
            invalidate_cache=invalidate_cache,
            scorer=_EnrichmentScorer(
                method="aucell",
                method_payload={
                    "dropped_ambiguous_targets": list(
                        network.dropped_ambiguous_targets
                    ),
                    "n_up": resolved_n_up,
                    "network_digest": network.network_digest,
                    "tie_seed": tie_seed,
                    "tmin": tmin,
                },
                arguments=arguments,
                cell_index=cell_index,
                feature_index=feature_index,
                matched_feature_index=network.matched_feature_index,
                source_names=network.source_names,
                source_sizes=network.source_sizes,
                rank_feature_index=rank_feature_index,
                extra_required_arrays=(
                    ArrayRequirement(
                        "rank_feature_index",
                        shape=(len(rank_feature_index),),
                        dtype_kind="i",
                    ),
                ),
                score_batches=score_batches,
                write_context=partial(numba_threads, self.nthreads),
            ),
        )

    @validation_scoped
    def _scores_chromvar(
        self,
        net: pd.DataFrame,
        cell_selection: ArtifactRef,
        *,
        from_assay: str | None = None,
        features: ArtifactRef,
        gc: np.ndarray | None = None,
        genome: str | os.PathLike[str] | None = None,
        n_backgrounds: int = 50,
        background_seed: int = 0,
        kernel_width: float = 0.1,
        bins: int = 50,
        tmin: int = 1,
        ambiguous_targets: AmbiguousTargets = "drop",
        invalidate_cache: bool = False,
    ) -> ArtifactRef:
        """Score peak-set accessibility deviations of cells with chromVAR.

        For each source of ``net``, such as a motif with its matching peaks
        or a transcription factor with the peaks a CUT&RUN experiment bound,
        a cell's deviation is its fragments in the source's peaks minus the
        fragments expected from the cell's depth and the peaks' share of all
        fragments, relative to that expectation. It is corrected by the same
        deviation of background peak sets matched in GC content and
        accessibility, and the z-score divides it by the background
        deviations' standard deviation, as chromVAR's ``computeDeviations``
        does. A cell expecting fewer than one fragment in a set has no value
        for it (NaN). Raw ATAC counts are read twice: once for the peak
        totals that define expectations and background peaks, once to score.
        On a store merged from sources that called different peaks, as its
        feature columns ``measured_in_<source>`` record, the peaks of
        ``features`` that some source of the selected cells did not measure
        are left out, through a feature selection of the others, with a
        warning that names them, since that source's cells hold no fragments
        in them.

        Args:
            net: Network with ``source`` and ``target`` columns whose targets
                are peak ids (``chrom:start-end``), such as ``match_motifs`` output.
            cell_selection: Explicit cells to score.
            from_assay: ATAC assay to score. The default assay when omitted.
            features: Explicit selection of the peaks that define fragment
                totals, expectations, and backgrounds. Every selected peak
                needs a fragment among the selected cells.
            gc: GC content of every assay feature in feature order. Pass this
                or ``genome``.
            genome: Uncompressed FASTA of the genome the peak coordinates
                (``ids``, ``chrom:start-end``) refer to; GC content is read
                from it.
            n_backgrounds: Background peak sets per source.
            background_seed: Seed of the background peak draws.
            kernel_width: Width of the kernel that matches background peaks,
                in whitened units.
            bins: Grid points per axis of the background model.
            tmin: Minimum number of selected peaks per source.
            ambiguous_targets: Handling of a target that matches several
                selected peaks: ``"drop"`` removes it, ``"error"`` raises.
            invalidate_cache: Recompute even when a matching result exists.

        Returns:
            A complete ``enrichment_scores`` artifact whose scores are z-scores
            and whose ``deviations`` array holds the bias-corrected deviations.

        Raises:
            MemoryError: If the background model does not fit the budget.
            PermissionError: If the store is not opened with ``zarr_mode='r+'``.
            UnmeasuredCellsError: If the assay did not measure a selected cell.
            ValueError: If no selected peak was measured by every source of
                the selected cells.
        """
        tmin = integer_argument(tmin, "tmin", minimum=1)
        invalidate_cache = bool_argument(invalidate_cache, "invalidate_cache")
        from scipy.sparse import csc_matrix

        from ...assay import ATACassay
        from ...features.enrichment.chromvar import (
            background_peaks,
            build_chromvar_model,
            chromvar_model_bytes,
            score_chromvar_block,
        )
        from ...features.enrichment.net import prepare_network
        from ...features.genomic.sequence import IndexedFasta, gc_content
        from ...utils.compute import compute_with_progress

        if not isinstance(features, ArtifactRef):
            raise TypeError("features must be an ArtifactRef")
        if not isinstance(cell_selection, ArtifactRef):
            raise TypeError("cell_selection must be an ArtifactRef")
        if (gc is None) == (genome is None):
            raise ValueError("Pass exactly one of gc or genome")
        n_backgrounds = integer_argument(n_backgrounds, "n_backgrounds", minimum=2)
        bins = integer_argument(bins, "bins", minimum=2)
        background_seed = integer_argument(
            background_seed, "background_seed", minimum=0
        )
        kernel_width = float_argument(kernel_width, "kernel_width")
        if not kernel_width > 0:
            raise ValueError("kernel_width must be positive")
        assay = self._get_assay(from_assay)
        if not isinstance(assay, ATACassay):
            raise TypeError("chromVAR can only be run on an ATACassay")
        self._require_measured_cells(
            assay.name, cell_selection, operation="run_chromvar"
        )
        self._require_writable("chromVAR")
        self._ensure_dataset_fingerprint(assay.name)
        feature_selection = self._features_resolve(assay.name, features)
        cell_index = read_stored_selection_indices(
            self.zw,
            cell_selection,
            kind="cell_selection",
            scope="datastore",
            assay=None,
            table_path="cellData",
        ).astype(np.int64, copy=False)
        if len(cell_index) == 0:
            raise ValueError("Cell selection contains no active cells")
        # The peaks that some source of the cells did not call hold no
        # fragments in that source's cells, so they leave the totals,
        # expectations and backgrounds.
        feature_selection, feature_values = self._measured_feature_selection(
            assay,
            feature_selection,
            np.asarray(_feature_selection_values(self.zw, feature_selection), bool),
            cell_index,
            analysis="scores.chromvar",
            remedy=(
                "Score the cells of the sources that measured them, or peaks that "
                "every source measured."
            ),
            kind="peak",
        )
        feature_index = np.flatnonzero(feature_values).astype(np.int64, copy=False)
        if len(feature_index) < 2:
            raise ValueError("chromVAR needs at least two selected peaks")
        # Peaks are named by their chrom:start-end ids, which also give the GC.
        ids = np.asarray(assay.feats.fetch_all("ids"))[feature_index]
        network = prepare_network(
            net,
            active_feature_names=ids,
            active_feature_index=feature_index,
            tmin=tmin,
            weighted=False,
            ambiguous_targets=ambiguous_targets,
        )
        if gc is not None:
            gc_values = np.asarray(gc, dtype=np.float64)
            if gc_values.shape != (assay.feats.N,):
                raise ValueError(
                    f"gc must hold one value per {assay.name} feature ({assay.feats.N})"
                )
            peak_gc = gc_values[feature_index]
        else:
            with IndexedFasta(genome) as fasta:  # type: ignore[arg-type]
                peak_gc = gc_content(fasta, ids)
        if not np.isfinite(peak_gc).all():
            raise ValueError(
                f"{int((~np.isfinite(peak_gc)).sum())} selected peaks have no GC "
                "content; their sequence holds no A, C, G, or T base"
            )
        arguments = ChromvarArguments(
            cell_selection=cell_selection,
            feature_selection=feature_selection,
            network_digest=network.network_digest,
            gc_digest=array_digest(peak_gc),
            tmin=tmin,
            n_backgrounds=n_backgrounds,
            background_seed=background_seed,
            kernel_width=float(kernel_width),
            bins=bins,
            invalidate_cache=invalidate_cache,
        )
        n_sources = len(network.source_names)
        background_holder: list[np.ndarray] = []

        def score_batches() -> Iterator[tuple[np.ndarray, np.ndarray]]:
            # Checked only when computing: a stored result needs no model.
            needed = chromvar_model_bytes(
                len(network.edge_feature_index), len(feature_index), n_backgrounds
            )
            if needed > self.resources.memoryBytes // 2:
                # The model may take half of the budget, so the budget that
                # holds it is twice the model.
                raise MemoryBudgetError(
                    f"The chromVAR background model needs about {needed} bytes, "
                    f"more than half the memory budget of "
                    f"{self.resources.memoryBytes} bytes.",
                    needed_bytes=2 * needed,
                    budget_bytes=int(self.resources.memoryBytes),
                    item="the chromVAR background model",
                    remedy="score fewer sources or peaks per call",
                )
            counts = assay.rawData[:, feature_index][cell_index, :]
            fragments = np.asarray(
                compute_with_progress(
                    counts.sum(axis=0, dtype=np.float64),
                    f"({assay.name}) Counting fragments per peak",
                    self.nthreads,
                ),
                dtype=np.float64,
            )
            if np.any(fragments <= 0):
                raise ValueError(
                    f"{int((fragments <= 0).sum())} selected peaks have no fragments "
                    "in the selected cells; select peaks with fragments, for "
                    "example with features.detected(cells, min_cells=1)"
                )
            background = background_peaks(
                fragments,
                peak_gc,
                n_iterations=n_backgrounds,
                kernel_width=kernel_width,
                bins=bins,
                seed=background_seed,
            )
            background_holder.append(background)
            positions = np.searchsorted(feature_index, network.edge_feature_index)
            annotation = csc_matrix(
                (
                    np.ones(len(positions), dtype=np.float64),
                    (positions, network.edge_source_index),
                ),
                shape=(len(feature_index), n_sources),
            )
            model = build_chromvar_model(annotation, fragments, background)
            # Blocks shrink to fit beside the model; each row adds its two
            # float64 outputs.
            for raw_block in counts._stream_blocks(
                nthreads=self.nthreads,
                msg="Scoring chromVAR",
                prefetch=1,
                row_mask=None,
                resident_bytes=model.nbytes,
                memory_bytes=self.resources.memoryBytes,
                scratch_bytes_per_row=16 * n_sources,
            ):
                deviations, scores = score_chromvar_block(np.asarray(raw_block), model)
                yield scores, deviations

        def extra_arrays() -> tuple[tuple[str, np.ndarray], ...]:
            (background,) = background_holder
            return (("background_index", feature_index[background]),)

        return self._run_enrichment(
            assay=assay,
            invalidate_cache=invalidate_cache,
            scorer=_EnrichmentScorer(
                method="chromvar",
                method_payload={
                    "background_seed": background_seed,
                    "bins": bins,
                    "dropped_ambiguous_targets": list(
                        network.dropped_ambiguous_targets
                    ),
                    "gc_digest": array_digest(peak_gc),
                    "kernel_width": float(kernel_width),
                    "n_backgrounds": n_backgrounds,
                    "network_digest": network.network_digest,
                    "tmin": tmin,
                },
                arguments=arguments,
                cell_index=cell_index,
                feature_index=feature_index,
                matched_feature_index=network.matched_feature_index,
                source_names=network.source_names,
                source_sizes=network.source_sizes,
                rank_feature_index=None,
                extra_required_arrays=(
                    ArrayRequirement(
                        "deviations",
                        shape=(len(cell_index), n_sources),
                        dtype_kind="f",
                    ),
                    ArrayRequirement(
                        "background_index",
                        shape=(len(feature_index), n_backgrounds),
                        dtype_kind="i",
                    ),
                ),
                score_batches=score_batches,
                write_context=partial(numba_threads, self.nthreads),
                allow_missing=True,
                extra_dense=("deviations",),
                extra_arrays=extra_arrays,
            ),
        )

    @validation_scoped
    def _scores_load(
        self,
        enrichment: ArtifactRef,
        *,
        sources: Sequence[str] | None = None,
    ) -> EnrichmentResult:
        """Load an explicit enrichment artifact without materializing scores.

        Args:
            enrichment: Artifact returned by ``scores.waggr``, ``scores.aucell``,
                or ``scores.chromvar``.
            sources: Optional source names to select and order.

        Returns:
            The stored metadata and a lazy cells-by-sources score matrix.
        """
        if not isinstance(enrichment, ArtifactRef):
            raise TypeError("enrichment must be an ArtifactRef")
        if (
            enrichment.kind != "enrichment_scores"
            or enrichment.scope != "assay"
            or enrichment.assay is None
        ):
            raise ValueError(
                "enrichment must identify an assay enrichment_scores artifact"
            )
        from ...assay import ATACassay

        assay = self._get_assay(enrichment.assay)
        if not isinstance(assay, (RNAassay, ATACassay)):
            raise TypeError(
                "Enrichment results are only available for an RNAassay or ATACassay"
            )
        return _load_enrichment_result(
            assay,
            enrichment=enrichment,
            sources=sources,
            artifact_root=self.zw,
        )

    def _measured_feature_selection(
        self,
        assay: Assay,
        feature_selection: ArtifactRef,
        feature_values: np.ndarray,
        cell_index: np.ndarray,
        *,
        analysis: str,
        remedy: str,
        feature_names: np.ndarray | None = None,
        kind: str = "feature",
        measured: CellsMeasuredFeatures | None = None,
        of_cells: str = "the selected cells",
    ) -> tuple[ArtifactRef, np.ndarray]:
        """Return the selected features that every source of some cells measured, as a selection, and its mask.

        A selection of which every source of the cells at ``cell_index``
        measured every feature is returned as it is. Otherwise the features
        that some source did not measure are left out, with the warning of
        :func:`~cytearc.metadata.membership.leave_out_unmeasured_features`,
        which calls them ``kind`` features of ``of_cells`` and names them by
        ``feature_names`` or the assay's own names, and the others are saved
        as a feature selection, so that the result's lineage records what it
        read. ``measured``, a reading of the cells' sources that the caller
        already holds, saves reading them again.

        Raises:
            ValueError: If no selected feature was measured by every source of
                the cells, ending with ``remedy``.
        """
        kept = leave_out_unmeasured(
            cells_measured_features(
                assay.cells,
                assay.feats,
                cell_index,
                assay=assay.name,
                selected=feature_values,
            )
            if measured is None
            else measured,
            assay.feats,
            analysis=analysis,
            kind=kind,
            of_cells=of_cells,
            remedy=remedy,
            selected=feature_values,
            names=feature_names,
        )
        if kept is None:
            return feature_selection, feature_values
        return self._features_snapshot(from_assay=assay.name, mask=kept), kept

    def _run_marker_search_artifact(
        self,
        *,
        assay: Assay,
        cell_selection: ArtifactRef,
        clusters: ArtifactRef,
        cluster_values: np.ndarray,
        feature_selection: ArtifactRef,
        feature_names: np.ndarray | None = None,
        feature_snapshot: ArtifactRef | None = None,
        nthreads: int | None = None,
        invalidate_cache: bool = False,
        **norm_params: Any,
    ) -> ArtifactRef:
        """Create or reuse one immutable marker-table artifact.

        When the assay records which features each source of a merge
        measured, the search ranks only the selected features that the
        source of every selected cell measured, through a feature selection
        of them, and warns of those that it leaves out.
        """
        from ...features.markers import find_markers_by_rank
        from ...storage.stores import metadata_workers

        resolved_norm_params = resolve_normalization_params(
            assay, norm_params, caller="run_marker_search"
        )
        cell_index = read_stored_selection_indices(
            self.zw,
            cell_selection,
            kind="cell_selection",
            scope="datastore",
            assay=None,
            table_path="cellData",
        ).astype(np.int64, copy=False)
        feature_values = np.asarray(
            _feature_selection_values(self.zw, feature_selection),
            dtype=bool,
        )
        labels = np.asarray(cluster_values)
        if labels.ndim != 1 or len(labels) != len(cell_index):
            raise ValueError("Cluster values must contain one label per selected cell")
        if len(cell_index) == 0:
            raise ValueError("Cell selection contains no active cells")
        if nthreads is None:
            nthreads = self.nthreads
        group_ids, group_sizes = np.unique(labels, return_counts=True)
        n_selected = int(len(labels))
        for group_id in group_ids:
            _validate_marker_group_label(str(group_id))
        tested = _validate_rank_marker_groups(group_ids, group_sizes)
        # The labels are checked, so the features that the cells' sources did
        # not measure are left out of a selection of the others.
        feature_selection, feature_values = self._measured_feature_selection(
            assay,
            feature_selection,
            feature_values,
            cell_index,
            analysis="markers.search",
            remedy=(
                "Search the markers of the cells of the sources that measured "
                "them, or of features that every source measured."
            ),
            feature_names=feature_names,
        )
        feature_index = np.flatnonzero(feature_values).astype(np.int64, copy=False)
        # The distinct values of one array have distinct string forms.
        expected_group_cell_counts = {
            str(group_id): (int(group_size), n_selected - int(group_size))
            for group_id, group_size in zip(
                group_ids[tested], group_sizes[tested], strict=True
            )
        }
        expected_skipped_groups = {
            str(group_id): int(group_size)
            for group_id, group_size in zip(
                group_ids[~tested], group_sizes[~tested], strict=True
            )
        }
        if expected_skipped_groups:
            warn(
                f"markers.search skips {len(expected_skipped_groups)} groups that "
                "have fewer than two cells, or fewer than two other cells, which "
                "a one-versus-rest test cannot compare: "
                + _describe_groups(group_ids[~tested], group_sizes[~tested])
                + ". Their cells stay in the rest of every other group, and "
                "markers.load gives them no rows."
            )
        expected_feature_index = np.flatnonzero(feature_values)
        resolved_feature_names = (
            np.asarray(assay.feats.fetch_all("names"))
            if feature_names is None
            else np.asarray(feature_names)
        )
        resolved_feature_ids = np.asarray(assay.feats.fetch_all("ids"))
        if resolved_feature_names.shape != (assay.feats.N,):
            raise ValueError(
                "Snapshot feature names must align with the assay feature axis"
            )

        io_workers = metadata_workers(self.zw)

        def marker_reuse_is_valid(
            _ref: ArtifactRef,
            candidate: zarr.Group,
        ) -> bool:
            try:
                stored_feature_index, stored_names, stored_ids = _read_arrays(
                    candidate,
                    ("feature_index", "feature_names", "feature_ids"),
                    workers=io_workers,
                )
                if stored_feature_index.dtype.kind not in {
                    "i",
                    "u",
                } or not np.array_equal(
                    stored_feature_index.astype(np.int64, copy=False),
                    expected_feature_index,
                ):
                    return False
                if not np.array_equal(
                    stored_names.astype(str), resolved_feature_names.astype(str)
                ) or not np.array_equal(
                    stored_ids.astype(str), resolved_feature_ids.astype(str)
                ):
                    return False
                _validate_marker_slot(
                    candidate,
                    resolved_feature_names,
                    expected_group_cell_counts=expected_group_cell_counts,
                    expected_skipped_groups=expected_skipped_groups,
                    workers=io_workers,
                )
            except (IndexError, KeyError, TypeError, ValueError):
                return False
            return True

        arguments = MarkerTableArguments(
            cell_selection=cell_selection,
            feature_selection=feature_selection,
            clusters=clusters,
            normalization=resolved_norm_params,
            normalization_method=callable_identity(assay.normMethod),
            size_factor=getattr(assay, "sf", None),
            method=MARKER_METHOD,
            alternative=MARKER_ALTERNATIVE,
            tie_correction=MARKER_TIE_CORRECTION,
            continuity_correction=MARKER_CONTINUITY_CORRECTION,
            adjustment_method=MARKER_ADJUSTMENT_METHOD,
            adjustment_scope=MARKER_ADJUSTMENT_SCOPE,
            nthreads=nthreads,
            invalidate_cache=invalidate_cache,
        )
        record = arguments.to_record()
        inputs = dict(record.inputs)
        if feature_snapshot is not None:
            inputs["feature_snapshot"] = feature_snapshot
        planned = plan_artifact(
            self.zw,
            scope="assay",
            assay=assay.name,
            kind=arguments.artifact_kind,
            operation=arguments.operation,
            parameters=record.parameters,
            inputs=inputs,
            execution_options=record.execution_options,
            invalidate_cache=invalidate_cache,
            required_arrays=(
                ArrayRequirement(
                    "feature_index",
                    shape=(int(feature_values.sum()),),
                    dtype_kind="i",
                ),
                ArrayRequirement(
                    "feature_names",
                    shape=(assay.feats.N,),
                ),
                ArrayRequirement(
                    "feature_ids",
                    shape=(assay.feats.N,),
                ),
            ),
            required_attributes=(
                AttributeRequirement(
                    "stat_columns",
                    expected_types=(list, tuple),
                ),
            ),
            reuse_validator=marker_reuse_is_valid,
        )
        if planned.reused:
            return planned.ref
        self._require_writable("run_marker_search")

        markers = find_markers_by_rank(
            assay=assay,
            groups=labels,
            cell_idx=cell_index,
            feat_idx=feature_index,
            nthreads=nthreads,
            writers=io_workers,
            **resolved_norm_params,
        )
        t_save = time.perf_counter()
        with artifact_transaction(self.zw, planned) as remote_slot:
            self._write_marker_slot(
                remote_slot,
                markers,
                workers=io_workers,
                feature_names=resolved_feature_names,
                feature_ids=resolved_feature_ids,
            )
        logger.info(
            f"Stored marker results for {len(markers.tested_group_ids)} clusters"
        )
        logger.debug(
            f"Saved marker results to {artifact_path(planned.ref)} "
            f"in {time.perf_counter() - t_save:.1f}s"
        )
        return planned.ref

    @validation_scoped
    def _markers_search(
        self,
        clusters: ArtifactRef,
        *,
        from_assay: str | None = None,
        features: ArtifactRef,
        nthreads: int | None = None,
        invalidate_cache: bool = False,
        **norm_params: Any,
    ) -> ArtifactRef:
        """Persist marker tables for an explicit clustering artifact.

        Raw counts of any storage dtype are ranked. Library-size markers
        require finite non-negative counts and cell totals. On a store merged
        from sources that measured different features, the search ranks only
        the selected features that the source of every labeled cell
        measured, as the assay's ``measured_in_<source>`` feature columns
        record, and warns of those that it leaves out.

        Args:
            from_assay: Name of the assay to be used. If no value is provided then the default assay will be used.
            clusters: Complete ``cluster_labels`` or ``cluster_cut`` artifact
                with a label for every cell. Labels that its linked missing
                mask flags raise ``ValueError``, as do blank labels, which
                CyteArc's groupings count as missing. Any other label names a
                group, ``'T/NK'`` and ``'.'`` included. To compare the groups
                of a cell metadata column, or only some cells or clusters,
                freeze the labels over those cells with
                ``snapshot_cluster_labels``.
            features: Explicit feature-selection artifact.
            nthreads: Threads for marker search.
            **norm_params: Extra keyword arguments forwarded to ``normed``.

        Returns:
            A complete immutable marker-table artifact.

        Raises:
            ValueError: If a library-size normalized value of a selected cell
                and feature, or the total of a selected cell (its
                ``<assay>_nCounts`` value, or with ``renormalize_subset=True``
                its sum over the selected features), is negative or not
                finite. Nothing is written.
            PermissionError: If no matching result exists and the store is
                not opened with ``zarr_mode='r+'``. The check runs before
                the search.
            UnmeasuredCellsError: If the assay did not measure a labeled cell.
            ValueError: If no selected feature was measured by the source of
                every labeled cell.
        """
        invalidate_cache = bool_argument(invalidate_cache, "invalidate_cache")
        reject_unknown_normalization_params(
            norm_params,
            caller="run_marker_search",
        )
        if not isinstance(clusters, ArtifactRef):
            raise TypeError("clusters must be an ArtifactRef")
        if not isinstance(features, ArtifactRef):
            raise TypeError("features must be an ArtifactRef")
        assay = self._get_assay(from_assay)
        feature_selection = self._features_resolve(assay.name, features)
        cluster_status = inspect_artifact(self.zw, clusters)
        if (
            clusters.kind not in {"cluster_labels", "cluster_cut"}
            or not cluster_status.exists
            or not cluster_status.complete
        ):
            raise ValueError("clusters must be a complete clustering artifact")
        resolved_clusters = resolve_complete_labels(self.zw, clusters, name="clusters")
        self._require_measured_cells(
            assay.name,
            resolved_clusters.source_cell_selection,
            operation="run_marker_search",
            remedy="labels",
        )
        if nthreads is None:
            nthreads = self.nthreads

        logger.debug(
            f"Running marker search for {assay.name} "
            f"(feature_selection={feature_selection.artifact_id[:12]}, "
            f"nthreads={nthreads})"
        )
        return self._run_marker_search_artifact(
            assay=assay,
            cell_selection=resolved_clusters.source_cell_selection,
            clusters=clusters,
            cluster_values=resolved_clusters.values,
            feature_selection=feature_selection,
            nthreads=nthreads,
            invalidate_cache=invalidate_cache,
            **norm_params,
        )

    @staticmethod
    def _write_marker_slot(
        group: zarr.Group,
        markers: RankMarkerResult,
        *,
        workers: int = 1,
        feature_names: np.ndarray,
        feature_ids: np.ndarray,
    ) -> None:
        """Write the marker table of every tested group, each straight from the result.

        Concurrent writers each finish one group's stored table at a time. Each
        tested group's table is a child group named by its label, and the slot
        records the cell count of each skipped group by label in its
        ``skipped_groups`` attribute. When a label cannot name a child group
        (:func:`~cytearc.features.markers.table.can_name_marker_group`), the
        slot lists every label in its ``group_labels`` attribute instead, names
        each child group by its code, the position of its label there, and
        records the skipped groups by code in ``skipped_group_codes``.
        """
        from ...storage.arrays import create_metadata_column
        from ...storage.stores import run_concurrently

        # The result's feature indices ascend, so the last is the largest.
        last_feature = int(markers.feature_index[-1])
        if last_feature > np.iinfo(np.int32).max:
            raise ValueError("Marker feature indices must fit non-negative int32")
        if last_feature >= len(feature_names):
            raise ValueError("Marker feature indices must index feature_names")
        n_cells = int(markers.group_sizes.sum())
        tested = rank_marker_tested_groups(markers.group_sizes)
        labels = [str(group_id) for group_id in markers.group_ids]
        by_code = not all(can_name_marker_group(label) for label in labels)
        names = [str(code) for code in range(len(labels))] if by_code else labels
        skipped = {
            names[position]: int(markers.group_sizes[position])
            for position in np.flatnonzero(~tested)
        }
        attributes: dict[str, Any] = {
            "stat_columns": list(MARKER_STAT_COLUMNS),
            "method": MARKER_METHOD,
            "alternative": MARKER_ALTERNATIVE,
            "tie_correction": MARKER_TIE_CORRECTION,
            "continuity_correction": MARKER_CONTINUITY_CORRECTION,
            "adjustment_method": MARKER_ADJUSTMENT_METHOD,
            "adjustment_scope": MARKER_ADJUSTMENT_SCOPE,
            "fold_change_policy": MARKER_FOLD_CHANGE_POLICY,
            "p_value_policy": MARKER_P_VALUE_POLICY,
        }
        if by_code:
            attributes.update({"group_labels": labels, "skipped_group_codes": skipped})
        else:
            attributes["skipped_groups"] = skipped
        group.attrs.update(attributes)
        columns: dict[str, tuple[np.ndarray, Any]] = {
            "feature_index": (markers.feature_index, np.int32),
            "feature_names": (np.asarray(feature_names).astype(str), None),
            "feature_ids": (np.asarray(feature_ids).astype(str), None),
        }

        def column_writer(name: str) -> Callable[[], None]:
            def write() -> None:
                data, dtype = columns[name]
                create_metadata_column(
                    group, name, data=data, dtype=dtype, overwrite=True
                )

            return write

        def cluster_writer(position: int) -> Callable[[], None]:
            group_id = markers.group_ids[position]
            n_group = int(markers.group_sizes[position])

            def write() -> None:
                cluster_group = group.create_group(
                    names[position],
                    attributes={"n_group": n_group, "n_reference": n_cells - n_group},
                )
                _write_compact_marker_stats(
                    cluster_group, markers.stored_statistics(group_id)
                )

            return write

        run_concurrently(
            [column_writer(name) for name in columns]
            + [cluster_writer(int(position)) for position in np.flatnonzero(tested)],
            workers=workers,
        )

    def _resolve_marker_group(
        self,
        marker: ArtifactRef,
    ) -> tuple[Assay, zarr.Group]:
        if not isinstance(marker, ArtifactRef):
            raise TypeError("marker must be an ArtifactRef")
        ref = marker
        if ref.kind != "marker_table" or ref.scope != "assay" or ref.assay is None:
            raise ValueError("marker must identify an assay marker_table artifact")
        assay = self._get_assay(ref.assay)
        status = self._artifacts_inspect(ref)
        if not status.exists:
            raise ValueError("Marker artifact does not exist")
        if not status.complete:
            raise ValueError("Marker artifact is incomplete")
        inputs = status.inputs or {}
        stored_selection = inputs.get("cell_selection")
        if not isinstance(stored_selection, dict):
            raise ValueError("Marker artifact cell selection is missing")
        try:
            selection_ref = ArtifactRef.from_dict(stored_selection)
            validate_stored_selection_integrity(
                self.zw,
                selection_ref,
                kind="cell_selection",
                scope="datastore",
                assay=None,
                table_path="cellData",
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("Marker artifact cell selection is invalid") from exc
        stored_features = inputs.get("feature_selection")
        if not isinstance(stored_features, dict):
            raise ValueError("Marker artifact feature selection is missing")
        try:
            stored_feature_ref = ArtifactRef.from_dict(stored_features)
            self._features_resolve(
                assay.name,
                stored_feature_ref,
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("Marker artifact feature selection is invalid") from exc
        stored_clusters = inputs.get("clusters")
        if not isinstance(stored_clusters, dict):
            raise ValueError("Marker artifact cluster input is missing")
        try:
            cluster_ref = ArtifactRef.from_dict(stored_clusters)
            cluster_status = self._artifacts_inspect(cluster_ref)
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("Marker artifact cluster input is invalid") from exc
        if (
            cluster_ref.kind not in {"cluster_labels", "cluster_cut"}
            or not cluster_status.exists
            or not cluster_status.complete
            or (cluster_status.inputs or {}).get("cell_selection")
            != selection_ref.to_dict()
        ):
            raise ValueError("Marker artifact cluster input is invalid")
        group = as_zarr_group(
            self.zw[artifact_path(ref)],
            name=artifact_path(ref),
        )
        if "feature_names" not in group or "feature_ids" not in group:
            raise ValueError("Marker artifact is missing frozen feature identities")
        return assay, group

    @validation_scoped
    def _markers_load(
        self,
        marker: ArtifactRef,
        *,
        group_id: str | int | None = None,
        min_score: float | None = None,
        min_frac_exp: float | None = 0.2,
        min_auc: float | None = 0.6,
        max_p_adj: float | None = 0.05,
        sort_by: MarkerSortKey = "score",
    ) -> pd.DataFrame:
        """Return marker features from `markers.search`.

        When ``group_id`` is ``None`` (default), markers for every group under
        the artifact are returned in one long table with a ``group_id`` column.
        Groups follow the natural order of their labels, as in plots: numeric
        labels come first by value, so ``'2'`` precedes ``'10'``, and other
        labels follow in natural text order. Rows of a group follow
        ``sort_by``.
        Pass a specific ``group_id`` to return markers for that group only.
        For a wide export of marker names only, use ``markers.export_csv``.

        A row is kept when it passes every filter that is not ``None``. By
        default, a marker is expressed in at least 20% of its group's cells,
        has an AUC of at least 0.6 against the rest of the cells, and an
        adjusted p-value of at most 0.05. ``score``, a group's share of the
        summed mean dense ranks, falls as groups multiply and is capped by the
        group's size, so it ranks markers by default but filters none: a
        perfect marker of a small group, or of one group of many, can score
        far below 0.25. Pass ``None`` for every filter to get every tested
        feature of every group. A group that ``markers.search`` skipped
        because it had fewer than two cells gives no rows, with a warning.

        A table of operation revision 1, written before release 1.3.0, records
        neither ``neg_log10_p_value`` nor ``p_value_policy``. It loads, from
        a read-only store too, with the statistics it stored: rounded to five
        decimals, except for the p-values, which come from the tie- and
        continuity-corrected normal approximation, the p-value policy
        ``"asymptotic_tie_and_continuity_corrected"`` that the load logs.
        Its ``neg_log10_p_value`` is derived as ``-log10(p_value)``, +inf
        where ``p_value`` underflowed to 0, and the filters and ``sort_by``
        apply as to any table. ``markers.search`` never reuses such a table:
        on a writable store it recomputes it at revision 2.

        Args:
            marker: Exact marker-table artifact returned by ``markers.search``.
            group_id: One group label, or ``None`` for all groups. An integer
                is matched by its string form.
            min_score: Smallest ``score`` kept, or ``None`` (default) to keep
                every score.
            min_frac_exp: Smallest fraction of the group's cells with a
                nonzero value, ``frac_exp``, kept (default 0.2), or ``None``.
            min_auc: Smallest ``auc`` kept (default 0.6): the probability that
                a cell of the group ranks above a cell of the rest, ties
                counting one half. ``None`` also keeps negative markers, whose
                AUC is below 0.5.
            max_p_adj: Largest ``p_value_adjusted`` kept (default 0.05), or
                ``None``.
            sort_by: Statistic that orders the rows of each group, best
                first: ``"score"`` (default), ``"auc"``, or ``"fold_change"``
                descending, or ``"p_value"`` ascending. Ties fall to the
                p-value (to the AUC for ``"p_value"``), then to the feature
                name and index.

        Returns:
            Pandas dataframe with a string ``group_id`` column, each row's
            ``feature_name``, ``feature_id``, and ``feature_index``, and its
            marker statistics. ``feature_id`` is the ID that the marker table
            froze, which tells apart features that share a name.
            ``fold_change`` may be +inf or NaN, and the
            ``neg_log10_p_value`` of a table of revision 1 may be +inf.

        Raises:
            TypeError: If a filter is neither ``None`` nor a real number.
            ValueError: If ``group_id`` is not a group of the marker artifact,
                a filter is NaN, ``sort_by`` is not one of the orders above,
                the table records no ``fold_change_policy``, or it breaks the
                layout of its revision.
        """
        tables = self._filtered_marker_tables(
            marker,
            group_id=group_id,
            filters=MarkerFilter(
                min_score=min_score,
                min_frac_exp=min_frac_exp,
                min_auc=min_auc,
                max_p_adj=max_p_adj,
            ),
            sort_by=sort_by,
        )
        if not tables:
            raise ValueError("Marker artifact contains no groups")
        return pd.concat(list(tables.values()), ignore_index=True)

    def _filtered_marker_tables(
        self,
        marker: ArtifactRef,
        *,
        group_id: str | int | None,
        filters: MarkerFilter,
        sort_by: MarkerSortKey,
    ) -> dict[str, pd.DataFrame]:
        """Load, sort, and filter each requested marker group in natural label order.

        The slot's metadata, feature index, and frozen feature identities are
        read once for every group, and its groups are known by their labels
        whether it names their child groups by label or by code. Each table
        holds the ID of each row's feature in ``feature_id``, after
        ``feature_name``.
        """
        marker_sort_key(sort_by)
        _assay, g = self._resolve_marker_group(marker)
        feature_names = np.asarray(
            as_zarr_array(g["feature_names"], name="feature_names")[:]
        ).astype(str)
        feature_ids = np.asarray(
            as_zarr_array(g["feature_ids"], name="feature_ids")[:]
        ).astype(str)
        if feature_ids.shape != feature_names.shape:
            raise ValueError(
                "Marker artifact feature IDs do not align with its feature names"
            )
        # The canonical reader rejects statistics that break their contract,
        # tables without the fold-change policy, and layouts of no revision.
        slot = MarkerSlot.read(g, len(feature_names))
        if slot.p_value_policy == MARKER_REVISION_1_P_VALUE_POLICY:
            logger.info(
                f"Marker table {marker.artifact_id} is of operation revision 1: "
                "its statistics keep five decimals, its p-values follow "
                f"p_value_policy {MARKER_REVISION_1_P_VALUE_POLICY!r}, and "
                "neg_log10_p_value is derived from p_value. markers.search "
                "recomputes it at revision 2 on a writable store."
            )
        gids = sort_categories([*slot.groups, *slot.skipped_groups])
        if group_id is not None:
            requested = str(group_id)
            if requested not in gids:
                raise ValueError(
                    f"Marker artifact has no group {requested!r}; "
                    f"available groups: {', '.join(gids)}"
                )
            gids = [requested]
        skipped = [gid for gid in gids if gid in slot.skipped_groups]
        if skipped:
            warn(
                "markers.search skipped groups with fewer than two cells, or "
                "fewer than two other cells, so they have no marker rows: "
                + _describe_groups(
                    np.asarray(skipped),
                    np.asarray([slot.skipped_groups[gid] for gid in skipped]),
                )
            )
        tables: dict[str, pd.DataFrame] = {}
        for gid in gids:
            frame = slot.table(gid, feature_names, sort_by=sort_by)
            frame.insert(
                list(frame.columns).index("feature_name") + 1,
                "feature_id",
                feature_ids[frame["feature_index"].to_numpy()],
            )
            tables[gid] = frame.loc[filters.keep(frame)].reset_index(drop=True)
        return tables

    @validation_scoped
    def _markers_export_csv(
        self,
        marker: ArtifactRef,
        csv_filename: str,
        *,
        min_score: float | None = None,
        min_frac_exp: float | None = 0.2,
        min_auc: float | None = 0.6,
        max_p_adj: float | None = 0.05,
        sort_by: MarkerSortKey = "score",
    ) -> None:
        """Export markers of each cluster/group to a CSV file where each column
        contains the marker names in ``sort_by`` order, best first. Columns
        follow the natural order of the group labels, as in ``markers.load``,
        and a group that ``markers.search`` skipped has an empty column. This
        function does not export the statistics of markers, as
        ``markers.load`` returns them. A table of operation revision 1 exports
        as ``markers.load`` reads it: with its five-decimal statistics, its
        asymptotic p-values, and its derived ``neg_log10_p_value``.

        Args:
            marker: Exact marker-table artifact returned by ``markers.search``.
            csv_filename: Required parameter. Name, with path, of CSV file where the marker table is to be saved.
            min_score: Smallest ``score`` kept, or ``None`` (default) to keep
                every score, as for ``markers.load``.
            min_frac_exp: Smallest ``frac_exp`` kept (default 0.2), or
                ``None``.
            min_auc: Smallest ``auc`` kept (default 0.6), or ``None``.
            max_p_adj: Largest ``p_value_adjusted`` kept (default 0.05), or
                ``None``.
            sort_by: Statistic that orders each column, as for
                ``markers.load``.

        Raises:
            TypeError: If a filter is neither ``None`` nor a real number.
            ValueError: If a filter is NaN, ``sort_by`` is unknown, or the
                marker table records no ``fold_change_policy`` or breaks the
                layout of its revision.
        """
        tables = self._filtered_marker_tables(
            marker,
            group_id=None,
            filters=MarkerFilter(
                min_score=min_score,
                min_frac_exp=min_frac_exp,
                min_auc=min_auc,
                max_p_adj=max_p_adj,
            ),
            sort_by=sort_by,
        )
        markers_table = {
            group_id: table["feature_name"].reset_index(drop=True)
            for group_id, table in tables.items()
        }
        pd.DataFrame(markers_table).fillna("").to_csv(csv_filename, index=False)
        return None

    def add_grouped_assay(
        self,
        groups: ArtifactRef | str,
        *,
        assay_label: str,
        from_assay: str | None = None,
        exclude_values: Sequence[Any] | None = None,
    ) -> None:
        """Add an assay containing the mean signal for explicit feature groups.

        Each new feature holds, for every cell, the mean normalized value of
        one group's features. The source normalization is fitted once over the
        cells that the source measured, for example ATAC document frequency or
        ADT CLR geometric means; the other cells get zero means.
        On a store merged from sources that measured different features, as
        its feature columns ``measured_in_<source>`` record, a feature that
        some source of those cells did not measure is left out of its group,
        with a warning that names such features, since its zero counts in
        that source's cells are not measurements, so each group averages the
        same features in every cell; a group left with no feature is left out
        of the new assay.
        The assay becomes visible only after its counts are complete. If the
        write fails or is interrupted, the partial assay is removed or left
        pending until :meth:`discard_interrupted_assay` removes it.

        Args:
            groups: A ``pseudotime_aggregation`` artifact or an explicit feature
                metadata column name. Artifact inputs use only the features
                that the aggregation clustered, so its ``nan_cluster_value``
                never forms a group.
            assay_label: Name for the new assay.
            from_assay: Source assay. Artifact inputs derive this value and reject
                a conflicting explicit assay.
            exclude_values: Metadata-column group values to omit. Defaults to
                ``[-1]``. Missing values (``NaN``, ``None``, blank labels,
                or values under the column's missing mask) never form a
                group. Artifact inputs reject this argument.

        Returns: None

        Raises:
            PermissionError: If the store is not opened with ``zarr_mode='r+'``.
            ValueError: If no grouped feature was measured by every source of
                the cells.
        """

        from ...metadata.membership import measured_rows, resolve_assay_membership
        from ...storage.identity import CountSummary, finalize_counts
        from ...storage.layout import array_shard_rows
        from ...storage.schema import (
            NORMALIZED_VALUES_ATTR,
            derived_assay_transaction,
            derived_normalized_values,
        )
        from ...storage.sharding import (
            dense_counts_admission,
            fit_count_layout,
            write_dense_from_row_batches,
        )

        self._require_writable("add_grouped_assay")
        provenance: dict[str, Any]
        if isinstance(groups, ArtifactRef):
            if from_assay is not None and from_assay != groups.assay:
                raise ValueError("from_assay conflicts with the groups artifact")
            if exclude_values is not None:
                raise ValueError(
                    "exclude_values applies only to metadata-column groups; "
                    "pseudotime aggregation artifacts group only clustered features"
                )
            # The loader checks the artifact kind, scope, and feature indices.
            aggregation = self._trajectory_load_aggregation(groups)
            assay = self._get_assay(groups.assay)
            feature_indices = np.asarray(aggregation.feature_indices, dtype=np.int64)
            feature_clusters = np.asarray(aggregation.feature_clusters)
            group_set: list[Any] = sorted(set(feature_clusters.tolist()))
            feature_groups = [
                np.sort(feature_indices[feature_clusters == value])
                for value in group_set
            ]
            provenance = {"grouped_group_artifact": groups.to_dict()}
        elif isinstance(groups, str):
            if not groups:
                raise ValueError("groups metadata column must be non-empty")
            assay = self._get_assay(from_assay)
            # Every column of the feature table has one value per feature, and
            # valid_category_mask rejects a column that is not one-dimensional.
            group_values = np.asarray(assay.feats.fetch_all(groups))
            if exclude_values is None:
                exclude_values = [-1]
            present = valid_category_mask(
                group_values,
                missing_mask=read_metadata_missing_rows(
                    assay.feats, groups, np.arange(assay.feats.N, dtype=np.int64)
                ),
            )
            group_set = sorted(
                set(group_values[present].tolist()).difference(exclude_values)
            )
            feature_groups = [
                np.flatnonzero(present & (group_values == value)) for value in group_set
            ]
            provenance = {
                "grouped_group_column": groups,
                "grouped_group_digest": _group_assignment_digest(group_values),
            }
        else:
            raise TypeError("groups must be an ArtifactRef or metadata column name")
        if not group_set:
            raise ValueError("No feature groups remain after applying exclude_values")

        cell_idx = np.arange(assay.cells.N, dtype=np.int64)
        # The source normalization is fitted on the cells that it measured;
        # the others get zero means, and the copied membership marks them.
        measured = measured_rows(assay.cells, assay.name, cell_idx)
        grouped = np.zeros(assay.feats.N, dtype=bool)
        grouped[np.concatenate(feature_groups)] = True
        # A feature that some source of the measured cells did not measure
        # leaves its group, so each group averages the same features in every
        # cell.
        kept = leave_out_unmeasured_features(
            assay.cells,
            assay.feats,
            cell_idx if measured is None else cell_idx[measured],
            assay=assay.name,
            analysis="add_grouped_assay",
            kind="feature",
            of_cells="the cells",
            remedy="Group features that every source measured.",
            selected=grouped,
        )
        if kept is not None:
            narrowed = [group[kept[group]] for group in feature_groups]
            emptied = [
                value
                for value, group in zip(group_set, narrowed, strict=True)
                if not len(group)
            ]
            if emptied:
                warn(
                    (
                        "add_grouped_assay leaves out 1 group that keeps no feature "
                        "that every source measured: "
                        if len(emptied) == 1
                        else f"add_grouped_assay leaves out {len(emptied):,} groups "
                        "that keep no feature that every source measured: "
                    )
                    + quoted_examples([f"group_{value}" for value in emptied])
                    + "."
                )
            group_set = [
                value
                for value, group in zip(group_set, narrowed, strict=True)
                if len(group)
            ]
            feature_groups = [group for group in narrowed if len(group)]
            provenance["grouped_measured_features_fingerprint"] = fingerprint_array(
                kept
            )
        # The distinct values of one column or artifact have distinct strings.
        module_ids = [f"group_{x}" for x in group_set]
        with derived_assay_transaction(
            self.z,
            assay_label,
            self.workspace,
            operation="add_grouped_assay",
            # Group means of a cell that the source did not measure are means
            # of no counts, so the new assay measures the source's cells.
            membership=resolve_assay_membership(assay.cells, assay.name),
        ) as transaction:
            # The writer holds one band of group means from the producer and
            # the band it writes. A layout that does not fit fails here,
            # before the pending assay exists.
            layout = fit_count_layout(
                {assay_label: (len(module_ids), np.float64)},
                nCells=assay.cells.N,
                profile=self.storageProfile,
                memoryBytes=self.resources.memoryBytes,
                transposed=(),
                admitCounts=dense_counts_admission(
                    CountSummary.nbytes_for(assay.cells.N, len(module_ids)),
                    lambda rows: 2 * rows * len(module_ids) * 8,
                ),
                subject="The grouped assay",
            )
            g = transaction.create_counts(
                assay.cells.N,
                module_ids,
                module_ids,
                np.float64,
                profile=self.storageProfile,
                policy=layout,
            )
            # RNA reads one output band per call; other assays stream their
            # normalized blocks, which the writer aligns to output bands.
            band = max(1, array_shard_rows(g))
            if measured is None:
                batches = assay._iter_feature_group_means(
                    cell_idx, feature_groups, block_rows=band
                )
            else:
                means = assay._iter_feature_group_means(
                    cell_idx[measured], feature_groups, block_rows=band
                )
                batches = (
                    piece
                    for _, piece in spread_measured_rows(
                        means, measured, len(module_ids), band, fill=0.0
                    )
                )
            summary = CountSummary(g)
            write_dense_from_row_batches(
                g,
                batches,
                dtype=np.float64,
                msg="Writing grouped assay",
                resources=self.resources,
                residentBytes=summary.nbytes,
                io=self.storageIo,
                countSummary=summary,
            )
            finalize_counts(g, summary=summary)
            transaction.group.attrs.update(
                {
                    "grouped_from_assay": assay.name,
                    **provenance,
                    NORMALIZED_VALUES_ATTR: derived_normalized_values(),
                }
            )
        self._register_derived_assay(assay_label, "Assay")

    def add_melded_assay(
        self,
        from_assay: str | None = None,
        external_bed_fn: str | None = None,
        assay_label: str | None = None,
        peaks_col: str = "ids",
        scalar_coeff: float = 1e5,
        renormalization: bool = True,
        assay_type: str = "Assay",
        cell_key: str = "I",
    ) -> None:
        """This method performs "assay melding" and can be only be used for
        assay's wherein features have genomic coordinates. In the process of
        melding the input genomic coordinates from `external_bed_fn` are
        intersected with the assay's features. Based on this intersection a
        mapping is created wherein each coordinate interval maps to one or more
        feature coordinates from the assay.

        This method has been designed for snATAC-Seq data and can be used to quantify accessibility of specific
        genomic loci such as gene bodies, promoters, enhancers, motifs, etc.
        Features from the BED file are retained even when they do not overlap any peak.
        The new assay holds TF-IDF values, which already divide each cell's counts
        by its total, so an assay of an RNA class, such as ``GeneScores``, passes
        them through rather than normalizing them by library size.

        The new assay becomes visible only after its counts, and RNA ``countsT``,
        are complete. If the write fails or is interrupted, the partial assay is
        removed or left pending until :meth:`discard_interrupted_assay` removes it.

        On a store merged from sources that called different peaks, as its
        feature columns ``measured_in_<source>`` record, a peak that some
        source of the assay's cells did not call holds zero counts in that
        source's cells, which are no measurement. Such peaks are left out of
        every feature, with a warning that names them, and each cell's term
        frequencies divide its counts by its total over the other peaks, as a
        store of those peaks alone does, which changes the scores only
        without ``renormalization``. The new assay then records those peaks
        as its attribute ``measuredFeaturesFingerprint`` when they change its
        scores.

        Args:
            from_assay: Name of assay to be used. If no value is provided then the default assay will be used.
            external_bed_fn: This is mandatory parameter. This file should be a BED format file with at least five
                             columns containing: chromosome, start position, end position, feature id and feature name.
                             Coordinates should be in half open format. That means that actual end position is -1
            assay_label: This is mandatory parameter. A name for the new assay.
            peaks_col: The column in feature metadata table that contains the genomic coordinate information of each
                       feature. The genomic coordinates are represented as strings in this format: chr:start-end
                       (Default value: 'ids')
            scalar_coeff: An arbitrary scalar multiplier. Only used when renormalization is True (Default value: 1e5)
            renormalization: Whether to rescale the sum of feature values for each cell to `scalar_coeff`
                         (Default value: True)
            assay_type: Preset type of the new assay (Default value: 'Assay')
            cell_key: Cells used to learn peak document frequency. Every cell is
                      still scored so the new assay remains row-aligned.

        Returns:
            None

        Raises:
            PermissionError: If the store is not opened with ``zarr_mode='r+'``.
            ValueError: If no peak that overlaps a feature of the BED file was
                called by every source of the cells.
        """
        renormalization = bool_argument(renormalization, "renormalization")

        from ...assay.classification import preset_assay_types, validate_assay_type
        from ...features.genomic.melding import write_melded_counts
        from ...metadata.membership import measured_rows, resolve_assay_membership
        from ...storage.schema import derived_assay_transaction
        from ...storage.stores import zarr_group_root
        from ...writers.counts_t import finalize_writer_counts_t

        self._require_writable("add_melded_assay")
        if assay_label is None:
            raise ValueError(
                "ERROR: Please provide a value for `assay_label`. "
                "It will be used to create a new assay"
            )
        validate_assay_type(assay_type, assay=assay_label)
        if preset_assay_types()[assay_type].requiresCounts:
            raise ValueError(
                f"assay_type {assay_type!r} needs counts, and melded gene scores "
                "are TF-IDF values. Pass a type such as 'GeneScores' or 'Assay'"
            )
        if external_bed_fn is None:
            raise ValueError(
                "ERROR: Please provide a value for `external_bed_fn`. "
                "This should be a BED format file with at least 5 columns."
            )

        assay = self._get_assay(from_assay)
        # A melded cell that the source did not measure holds no counts, so
        # the new assay measures the source's cells.
        membership = resolve_assay_membership(assay.cells, assay.name)
        # The peaks that every source of those cells called. Only a store
        # whose record leaves out some peak reads the cells here.
        every_cell = np.arange(assay.cells.N, dtype=np.int64)

        def measured_cells() -> np.ndarray:
            members = measured_rows(assay.cells, assay.name, every_cell)
            return every_cell if members is None else every_cell[members]

        measured = cells_measured_features(
            assay.cells, assay.feats, measured_cells, assay=assay.name
        )
        idf_cell_idx = assay.cells.active_index(cell_key)
        if len(idf_cell_idx) == 0:
            raise ValueError("Gene-score IDF requires at least one selected cell")
        feature_bed = pd.read_csv(external_bed_fn, header=None, sep="\t").sort_values(
            by=[0, 1]  # type: ignore
        )

        peaks_coords = assay.feats.fetch_all(peaks_col)
        coords_ser = pd.Series(peaks_coords, dtype="object")
        string_mask = coords_ser.map(lambda x: isinstance(x, str))
        colon_counts = coords_ser.str.count(":")
        hyphen_counts = coords_ser.str.split(":").str[-1].str.count("-")
        invalid_mask = (
            ~string_mask
            | colon_counts.ne(1).fillna(True)
            | hyphen_counts.ne(1).fillna(True)
        )
        invalid_coords = invalid_mask.to_numpy(dtype=bool)
        if invalid_coords.any():
            n = int(np.flatnonzero(invalid_coords)[0])
            raise ValueError(
                f"ERROR: Coordinate format check failed for element: {peaks_coords[n]} (position {n}). "
                f"The format should be chr:start-end. Please note the colon and hyphen position"
            )

        root = zarr_group_root(self.z, mode="r+")
        with derived_assay_transaction(
            root,
            assay_label,
            self.workspace,
            operation="add_melded_assay",
            membership=membership,
        ) as transaction:
            write_melded_counts(
                transaction,
                assay,
                feature_bed,
                peaks_col=peaks_col,
                scalar_coeff=scalar_coeff,
                renormalization=renormalization,
                peaks_coords=peaks_coords,
                idf_cell_idx=idf_cell_idx,
                measured=measured,
            )
            # RNA gene scores need countsT before the assay can be prepared.
            finalize_writer_counts_t(
                root,
                assay_label,
                self.workspace,
                assay_type=assay_type,
                resources=self.resources,
            )

        self._register_derived_assay(assay_label, assay_type)

    def discard_interrupted_assay(self, assay_label: str) -> None:
        """Remove a derived assay that an interrupted write left incomplete.

        ``add_grouped_assay`` and ``add_melded_assay`` remove a partial assay
        when an error stops them before publishing it. An interrupted or killed
        write instead leaves a pending assay that scans ignore and that blocks
        reuse of its name. This removes that pending assay so the operation can be
        retried. Complete assays are never removed.

        Args:
            assay_label: Name of the interrupted assay.

        Returns:
            None
        """
        from ...storage.schema import discard_pending_assay

        self._require_writable("discard_interrupted_assay")
        discard_pending_assay(self.z, assay_label, self.workspace)
        # The removal rewrote the workspace's assay types through another handle.
        self._refresh_workspace_group()
        logger.info(f"Removed the interrupted assay {assay_label!r}")

    def _bulk_group_labels(
        self,
        source: ArtifactRef | str,
        expected_selection: ArtifactRef | None,
        live_idx: NDArray[np.int64] | None,
        *,
        ledger: MemoryLedger | None = None,
    ) -> tuple[
        NDArray[Any] | pd.Categorical,
        ArtifactRef | None,
        NDArray[np.int64],
        NDArray[np.bool_],
    ]:
        """Read the cells of a grouping, for ``compare.compute_bulk`` and what reads groups as it does.

        With ``ledger``, the labels are read within it and stay charged.

        Returns:
            The cells' labels, their selection, or None for the cells of the
            live ``I`` column, the cells, and which of them have a label.
        """
        # A metadata grouping without a selection reads the cells of the
        # live I column, live_idx, without a snapshot, so compare.compute_bulk
        # writes nothing. A categorical column is read as its cells' codes,
        # which the bulk columns compare by code.
        if isinstance(source, str):
            grouping: ArtifactRef | CellField = CellField(source)
        elif isinstance(source, ArtifactRef):
            grouping = source
        else:
            raise TypeError("groups must be an ArtifactRef or column name")
        if live_idx is not None and isinstance(source, str):
            labels = read_metadata_label_rows(
                self.cells, source, live_idx, ledger=ledger
            )
            if not isinstance(labels, pd.Categorical):
                labels = np.asarray(labels)
            missing = read_metadata_missing_rows(self.cells, source, live_idx)
            valid = valid_category_mask(labels, missing_mask=missing)
            return labels, None, live_idx, valid
        resolved = resolve_grouping(
            self.zw,
            self.cells,
            grouping,
            cell_selection=expected_selection,
            categorical=True,
            ledger=ledger,
        )
        valid = valid_category_mask(
            resolved.labels,
            missing_mask=resolved.missing_mask,
        )
        if live_idx is not None:
            # An artifact sub-grouping of the live cells is read over its
            # own cells, which must hold them.
            rows = np.searchsorted(resolved.cell_idx, live_idx)
            if bool((rows >= len(resolved.cell_idx)).any()) or not np.array_equal(
                resolved.cell_idx[rows], live_idx
            ):
                raise ValueError(
                    "The cells of the live I column must be a subset of the "
                    "artifact cell selection; pass cell_selection"
                )
            return np.asarray(resolved.labels)[rows], None, live_idx, valid[rows]
        return resolved.labels, resolved.cell_selection, resolved.cell_idx, valid

    @validation_scoped
    def _compare_compute_bulk(
        self,
        groups: ArtifactRef | str,
        *,
        from_assay: str | None = None,
        cell_selection: ArtifactRef | None = None,
        secondary_groups: ArtifactRef | str | None = None,
        aggr_type: Literal["mean", "sum"] = "mean",
        count_detected: bool = False,
        feature_label: Literal["index", "id", "name"] = "index",
        remove_empty_features: bool = True,
        remove_empty_columns: bool = True,
        pseudo_reps: int = 1,
        null_vals: list[Any] | None = None,
        secondary_null_vals: list[Any] | None = None,
        random_seed: int = 4466,
    ) -> "BulkProfiles":
        """Merge data from cells to create a bulk profile.

        With ``aggr_type='mean'``, cells are normalized with the assay's
        normalization fitted once over every selected cell, then averaged
        within each group. RNA library-size normalization is per cell; ATAC
        document frequency and ADT CLR geometric means are therefore shared by
        all groups rather than learned separately for each group.

        On a store merged from sources that measured different features, as
        its feature columns ``measured_in_<source>`` record, the features
        that some source of the cells that it reads did not measure are left
        out of the profiles, ``remove_empty_features`` or not, with a warning
        that names them, since their zero counts in that source's cells are
        not measurements.

        Cells whose group or sub-group label is missing join no group, like
        cells whose value is in ``null_vals``. Missing labels are ``NaN``,
        ``None``, blank text, and values flagged by a linked missing mask.

        Each bulk column is one group, one group and sub-group combination,
        or one pseudo-replicate of either, and is labeled by them: by its
        group label alone, or by a MultiIndex of the levels ``group``,
        ``subgroup``, and ``replicate`` (numbered from 1) that the call uses,
        so labels that hold ``_`` keep their columns apart. A column without
        cells, such as a combination that no cell has or a pseudo-replicate
        of a group with fewer cells than ``pseudo_reps``, is left out, so
        that no empty column passes for a measured profile of zeros. With
        ``remove_empty_columns=False`` such columns are kept and hold NaN.

        Args:
            groups: Explicit clustering artifact or user-owned metadata column
                used to group cells.
            from_assay: Name of assay to be used. If None and ``groups`` is an
                artifact, the artifact's assay is used; otherwise the default
                assay is used.
            cell_selection: Explicit selection. Artifact grouping derives its
                selection from lineage, and this argument may only narrow it.
                For metadata-column grouping, None uses the live ``I``
                column as the selection.
            secondary_groups: Optional clustering artifact or user-owned
                metadata column used to sub-group cells.
            aggr_type: Type of aggregation to be used. Can be either 'mean' or 'sum'. (Default value: 'mean')
            count_detected: Also count, for each feature, the cells of each
                bulk column whose raw count is above zero. (Default value:
                False)
            feature_label: The feature metadata that labels the rows: the
                feature's position (``'index'``, the default), its ``'id'``,
                or its ``'name'``.
            pseudo_reps: Within each group, randomly split cells into this many
                pseudo-replicates, an integer of at least 1. Values greater
                than 1 produce descriptive resamples of the same cells, not
                independent biological replicates. (Default value: 1)
            remove_empty_features: Remove features that are not expressed in any cell. (Default value: True)
            remove_empty_columns: Leave out bulk columns without cells
                (default). With False they are kept and hold NaN.
            null_vals: Primary group values to skip.
            secondary_null_vals: Secondary group values to skip.
                                 These values will be skipped.
            random_seed: Seed used when assigning cells to pseudo-replicates,
                from 0 to 2**32 - 1.

        Returns:
            The bulk profiles as
            :class:`~cytearc.features.aggregation.BulkProfiles`: the
            features-by-columns ``profiles``, the ``columns`` table of each
            bulk column's ``n_cells``, and, with ``count_detected``, the int64
            ``detected`` counts, from which ``detected_fraction`` derives the
            share of each column's cells.

        Raises:
            TypeError: If ``pseudo_reps`` or ``random_seed`` is not an integer.
            ValueError: If ``aggr_type``, ``feature_label``, ``pseudo_reps``,
                or ``random_seed`` is not one of the values above, which is
                checked before anything is read, or if no feature was
                measured by every source of the cells that it reads.
            UnmeasuredCellsError: If the assay did not measure a cell that is read.
        """
        count_detected = bool_argument(count_detected, "count_detected")
        remove_empty_features = bool_argument(
            remove_empty_features, "remove_empty_features"
        )
        remove_empty_columns = bool_argument(
            remove_empty_columns, "remove_empty_columns"
        )

        from ...features.aggregation import (
            aggregate_bulk_profiles,
            bulk_column_rows,
            bulk_profiles,
            bulk_read_cells,
            validate_bulk_options,
        )

        pseudo_reps = validate_bulk_options(
            aggr_type=aggr_type, feature_label=feature_label, pseudo_reps=pseudo_reps
        )
        # NumPy's RandomState draws the pseudo-replicates.
        random_seed = integer_argument(
            random_seed, "random_seed", minimum=0, maximum=RANDOM_STATE_MAX
        )
        if pseudo_reps > 1:
            logger.warning(
                "compare.compute_bulk with pseudo_reps > 1 randomly splits cells within each "
                "group into descriptive resamples. These are not independent "
                "biological replicates and must not be used as such for "
                "differential expression."
            )

        live_idx = (
            self.cells.active_index("I").astype(np.int64, copy=False)
            if isinstance(groups, str) and cell_selection is None
            else None
        )
        group_values, resolved_selection, active_idx, labeled = self._bulk_group_labels(
            groups,
            cell_selection,
            live_idx,
        )
        # Cells with a missing label join no group.
        groups_set = _held_labels(group_values, labeled)
        secondary: tuple[NDArray[Any] | pd.Categorical, list[Any]] | None = None
        if secondary_groups is not None:
            # Sub-groups are read over the cells of the primary groups'
            # selection, in the same order.
            sec_group_values, _selection, _cells, sec_valid = self._bulk_group_labels(
                secondary_groups, resolved_selection, live_idx
            )
            secondary = (sec_group_values, _held_labels(sec_group_values, sec_valid))
            labeled &= sec_valid

        if from_assay is None and isinstance(groups, ArtifactRef):
            from_assay = groups.assay
        assay = self._get_assay(from_assay)
        if aggr_type == "sum":
            assay.require_counts(
                "Pseudobulk sums",
                "summed normalized values are not counts for count-model tests",
                "Use aggr_type='mean'",
            )
        columns, column_rows = bulk_column_rows(
            group_values,
            groups_set,
            labeled,
            active_idx,
            secondary=secondary,
            null_vals=null_vals,
            secondary_null_vals=secondary_null_vals,
            pseudo_reps=pseudo_reps,
            random_seed=random_seed,
        )
        n_cells = np.array([len(rows) for rows in column_rows], dtype=np.int64)
        filled = [rows for rows in column_rows if len(rows)]
        # The cells whose counts aggregation reads.
        read_cells = bulk_read_cells(assay, aggr_type, active_idx, filled)
        self._require_measured_cells(
            assay.name, read_cells, operation="make_bulk", remedy="cell_selection"
        )
        measured = leave_out_unmeasured_features(
            assay.cells,
            assay.feats,
            read_cells,
            assay=assay.name,
            analysis="compare.compute_bulk",
            kind="feature",
            of_cells="the cells that it reads",
            remedy="Bulk the cells of the sources that measured them.",
        )
        profiles, detected = aggregate_bulk_profiles(
            assay,
            filled,
            active_idx,
            aggr_type=aggr_type,
            count_detected=count_detected,
            cells=self.cells,
            resources=self.resources,
            nthreads=self.nthreads,
            column_names=columns[n_cells > 0].tolist(),
        )
        return bulk_profiles(
            profiles,
            detected,
            assay.feats,
            columns=columns,
            n_cells=n_cells,
            remove_empty_features=remove_empty_features,
            remove_empty_columns=remove_empty_columns,
            feature_label=feature_label,
            measured=measured,
        )

    def _statistical_design_columns(
        self,
        cell_idx: np.ndarray,
        *,
        sample_by: str | None,
        pair_by: str | None,
        subset_by: str | None,
    ) -> StatisticalDesignColumns:
        """Read the sample, pair, and subset columns over a grouping's cells.

        The values of every column are read before any missing mask.
        """
        samples = (
            read_metadata_rows(self.cells, sample_by, cell_idx)
            if sample_by is not None
            else None
        )
        pairs = (
            read_metadata_rows(self.cells, pair_by, cell_idx)
            if pair_by is not None
            else None
        )
        subset = (
            read_metadata_rows(self.cells, subset_by, cell_idx)
            if subset_by is not None
            else None
        )
        return StatisticalDesignColumns(
            samples=samples,
            pairs=pairs,
            subset=subset,
            sample_missing=(
                read_metadata_missing_rows(self.cells, sample_by, cell_idx)
                if sample_by is not None
                else None
            ),
            pair_missing=(
                read_metadata_missing_rows(self.cells, pair_by, cell_idx)
                if pair_by is not None
                else None
            ),
            subset_missing=(
                read_metadata_missing_rows(self.cells, subset_by, cell_idx)
                if subset_by is not None
                else None
            ),
            subset_by=subset_by,
        )

    def _resolve_statistical_keys(
        self,
        keys: Sequence[str | CellField | FeatureRef],
        *,
        from_assay: str | None,
        cell_idx: np.ndarray,
    ) -> list[StatisticalKey]:
        """Resolve every key once into its label, identity, and value source.

        Feature identities hash the assay, resolved feature ids, and reduction
        as structured values. Feature keys are resolved in one batch, so each
        assay's feature index is read once. Cell-metadata identities hash the
        column name and fingerprints of its stored values and explicit missing
        mask. Those values are read once and later reused for testing.
        """
        cell_columns = set(self.cells.columns)
        feature_keys: dict[int, str | FeatureRef] = {
            position: key
            for position, key in enumerate(keys)
            if isinstance(key, FeatureRef)
            or (isinstance(key, str) and key not in cell_columns)
        }
        resolved_features = dict(
            zip(
                feature_keys,
                resolve_feature_batch(
                    self,
                    list(feature_keys.values()),
                    from_assay=from_assay,
                ),
                strict=True,
            )
        )
        resolved_keys: list[StatisticalKey] = []
        for position, key in enumerate(keys):
            resolved = resolved_features.get(position)
            if resolved is not None:
                resolved_keys.append(
                    StatisticalKey(
                        label=resolved.label,
                        tested_feature=tested_feature_identity(resolved),
                        source_assay=resolved.assay,
                        feature=resolved,
                    )
                )
                continue
            column = key.key if isinstance(key, CellField) else key
            column_values = read_metadata_rows(self.cells, column, cell_idx)
            missing = read_metadata_missing_rows(self.cells, column, cell_idx)
            resolved_keys.append(
                StatisticalKey(
                    label=(
                        key.label
                        if isinstance(key, CellField) and key.label
                        else column
                    ),
                    tested_feature=tested_column_identity(
                        column, column_values, missing
                    ),
                    source_assay=None,
                    column=column,
                    column_values=column_values,
                    column_missing=missing,
                )
            )
        return resolved_keys

    def _iter_statistical_values(
        self,
        keys: Sequence[StatisticalKey],
        *,
        selection: StatisticalSelection,
        normalization: NormalizationSpec | None,
    ) -> Iterator[np.ndarray]:
        """Yield each key's selected float values in key order.

        Values are realized before sample aggregation. Feature keys are
        fetched in key batches, one blockwise pass per batch, and a batch
        holds at most a quarter of the memory budget.
        """
        feature_cell_idx = selection.effective_cell_idx
        n_cells = len(feature_cell_idx)
        batch_size = max(
            1,
            int(self.memoryBytes) // (4 * np.dtype(np.float64).itemsize * n_cells),
        )
        for start in range(0, len(keys), batch_size):
            batch = keys[start : start + batch_size]
            matrix = fetch_normalized_feature_matrix(
                self,
                [key.feature for key in batch if key.feature is not None],
                feature_cell_idx,
                normalization,
            )
            feature_column = 0
            for key in batch:
                if key.feature is not None:
                    yield np.ascontiguousarray(matrix[:, feature_column])
                    feature_column += 1
                else:
                    yield np.asarray(
                        np.asarray(key.column_values)[selection.selection_mask],
                        dtype=np.float64,
                    )

    @validation_scoped
    def _compare_test(
        self,
        keys: str | CellField | FeatureRef | Sequence[str | CellField | FeatureRef],
        grouping: ArtifactRef | CellField,
        *,
        cell_selection: ArtifactRef | None = None,
        groups: Sequence[Any] | None = None,
        comparisons: Sequence[tuple[Any, Any]] | None = None,
        test: Literal[
            "auto",
            "mann_whitney",
            "kruskal_wallis",
            "wilcoxon",
            "welch",
            "t_test",
            "one_way_anova",
        ] = "auto",
        posthoc: Literal["dunn"] | None = None,
        adjustment: Literal["fdr_bh", "bonferroni", "holm", "none"] = "fdr_bh",
        alternative: Literal["two-sided", "less", "greater"] = "two-sided",
        sample_by: str | None = None,
        study_design: StudyDesign | None = None,
        pair_by: str | None = None,
        sample_stat: Literal["mean", "median", "fraction"] = "mean",
        expression_cutoff: float = 0.0,
        subset_by: str | None = None,
        from_assay: str | None = None,
        normalization: NormalizationSpec | None = None,
        skip_save: bool = False,
        invalidate_cache: bool = False,
    ) -> StatisticalTestResult:
        """Run statistical tests on values grouped by an explicit source.

        This mirrors the inputs of ``distribution`` so results can be compared
        directly against violin or box plots. ``keys`` may be cell-metadata
        columns or feature names. The chosen test follows the single-cell
        conventions for zero-inflated, non-normal values:

        - ``"mann_whitney"``: two independent groups, two-sided. When the
          two groups can be formed in at most 100,000 ways, as in typical
          sample-level designs, p-values come from the exact permutation null
          with ties handled exactly. Larger designs use the tie- and
          continuity-corrected normal approximation of the marker search.
          ``result.p_value_method`` records ``"exact"`` or ``"asymptotic"``.
        - ``"kruskal_wallis"``: three or more groups, with optional
          ``posthoc="dunn"`` for pairwise significance.
        - ``"wilcoxon"``: paired samples on aggregated (pseudobulk) data.
          Requires ``sample_by`` and ``pair_by``.
        - ``"welch"`` (alias ``"t_test"``): cell-level Welch's t-test on raw
          normalized values for exactly two groups, honoring
          ``alternative``. Descriptive only; no sample aggregation.
        - ``"one_way_anova"``: cell-level one-way ANOVA omnibus test on raw
          normalized values. Descriptive only; no post-hoc yet.

        With ``test="auto"`` the test is chosen from the design: paired data
        uses Wilcoxon, two groups use Mann-Whitney, and three or more use
        Kruskal-Wallis. Auto never picks a parametric method. ``groups``
        restricts the group set and fixes its order (which sets the contrast
        direction); ``comparisons`` restricts pairwise rows to the listed
        group pairs. With ``posthoc="dunn"`` both the omnibus Kruskal-Wallis
        and the pairwise Dunn's results are preserved. When multiple keys are
        tested, ``adjustment`` corrects p-values across keys in one pooled
        pass (default ``"fdr_bh"``); post-hoc p-values are corrected
        separately.

        A ``study_design`` with ``subject_by`` (or ``pair_by``) pairs samples
        only for the Wilcoxon test: explicitly, or with ``test="auto"`` when
        two conditions remain. Repeated measures across three or more
        conditions, subjects nested within conditions, and independent tests
        raise an error. For nested subjects, pass the subject column as
        ``sample_by`` instead.

        Without ``sample_by``, the tests treat each cell as an independent
        observation, and a warning says so on every call, whether it computes
        the result or reuses a saved one.

        Results are persisted as immutable artifacts unless ``skip_save`` is
        ``True``. Writing requires ``zarr_mode='r+'``; a matching saved
        result is still reused from a read-only store. Pass
        ``result.artifact`` to ``compare.load_tests`` for exact retrieval.

        Args:
            keys: Feature names or cell-metadata columns to test.
            grouping: Exact categorical artifact or explicit cell metadata field.
            cell_selection: Optional frozen selection for a metadata field, or
                a subset of an artifact grouping's stored selection.
            groups: Keep and order only these grouping categories.
            comparisons: Restrict pairwise comparisons to these group pairs.
            test: Statistical test, or ``"auto"`` to pick from the design.
            posthoc: Pairwise test to run after Kruskal-Wallis (``"dunn"``).
            adjustment: Multiple-testing correction across keys and rows.
            alternative: Direction of the alternative hypothesis. Only the
                Welch t-test honors it; other tests remain two-sided.
            sample_by: Cell metadata column identifying biological samples.
            study_design: Study design supplying ``sample_by`` and, for the
                Wilcoxon test only, the pairing column.
            pair_by: Cell metadata column identifying subjects or donors for
                paired tests.
            sample_stat: Aggregation across cells within a sample.
            expression_cutoff: Detection cutoff for ``sample_stat="fraction"``.
            subset_by: Boolean metadata column keeping only ``True`` cells.
            from_assay: Assay to read feature values from.
            normalization: How feature values are read.
            skip_save: Return results without writing to Zarr.
            invalidate_cache: Recompute even when a matching artifact exists.

        Returns:
            A :class:`~cytearc.features.statistical.StatisticalTestResult`.

        Raises:
            PermissionError: If a result must be written to a store that is
                not opened with ``zarr_mode='r+'``. The check runs before any
                value is computed.
            UnmeasuredCellsError: If a feature's assay did not measure a tested cell.
            ValueError: If the source of a merge of a tested cell did not
                measure a tested feature, as the assay's
                ``measured_in_<source>`` feature columns record.
        """
        skip_save = bool_argument(skip_save, "skip_save")
        invalidate_cache = bool_argument(invalidate_cache, "invalidate_cache")
        resolved_grouping = resolve_grouping(
            self.zw,
            self.cells,
            grouping,
            cell_selection=cell_selection,
        )
        request = resolve_statistical_request(
            keys,
            test=test,
            posthoc=posthoc,
            adjustment=adjustment,
            alternative=alternative,
            sample_stat=sample_stat,
            sample_by=sample_by,
            pair_by=pair_by,
            study_design=study_design,
            groups=groups,
            comparisons=comparisons,
            normalization=normalization,
        )
        sample_by = request.sample_by
        pair_by = request.pair_by
        design_pair_by = request.design_pair_by
        normalization_digest = request.normalization
        if from_assay is None:
            from_assay = (
                grouping.assay
                if isinstance(grouping, ArtifactRef) and grouping.assay is not None
                else self._defaultAssay
            )

        cell_idx = np.asarray(resolved_grouping.cell_idx, dtype=np.int64)
        statistical_keys = self._resolve_statistical_keys(
            request.keys,
            from_assay=from_assay,
            cell_idx=cell_idx,
        )
        labels = [key.label for key in statistical_keys]
        tested_features = [key.tested_feature for key in statistical_keys]
        source_assays = [key.source_assay for key in statistical_keys]
        feature_assays = {assay_name for assay_name in source_assays if assay_name}
        if len(feature_assays) > 1:
            raise ValueError(
                "Statistical testing does not support keys from multiple assays in "
                "one result. Run one assay at a time."
            )
        source_assay = next(iter(feature_assays), None)
        if source_assay is None:
            normalization_digest = {}
        selection = select_statistical_rows(
            resolved_grouping,
            self._statistical_design_columns(
                cell_idx, sample_by=sample_by, pair_by=pair_by, subset_by=subset_by
            ),
            groups=request.groups,
        )
        if study_design_pairs_conditions(design_pair_by, pair_by, selection):
            pair_by = design_pair_by
            selection = select_statistical_rows(
                resolved_grouping,
                self._statistical_design_columns(
                    cell_idx, sample_by=sample_by, pair_by=pair_by, subset_by=subset_by
                ),
                groups=request.groups,
            )
        if source_assay is not None:
            self._require_measured_cells(
                source_assay,
                selection.effective_cell_idx,
                operation="run_statistical_testing",
                remedy="cell_selection",
            )
        require_subjects_across_conditions(design_pair_by, selection)
        n = int(selection.selection_mask.sum())
        present = list(selection.group_order)
        n_groups = len(present)

        # Explicit metadata masks are semantic missing values. Only rows that
        # survive the full design selection are required to be present.
        reject_missing_statistical_values(statistical_keys, selection.selection_mask)
        if source_assay is not None:
            tested_assay = self._get_assay(source_assay)
            require_measured_features(
                tested_assay.cells,
                tested_assay.feats,
                selection.effective_cell_idx,
                {
                    key.label: key.feature.indices
                    for key in statistical_keys
                    if key.feature is not None
                },
                assay=source_assay,
                remedy=(
                    "test the cells of the sources that measured it, with a "
                    "cell_selection or subset_by that leaves the others out"
                ),
            )
        key_labels = [str(key) for key in distinct_label_keys(labels)]
        effective_method = choose_statistical_method(
            test,
            selection,
            groups=request.groups,
            comparisons=request.comparisons,
            posthoc=posthoc,
            alternative=alternative,
            sample_by=sample_by,
            pair_by=pair_by,
            sample_stat=sample_stat,
            expression_cutoff=expression_cutoff,
        )

        fingerprints = selection.fingerprints
        equal_var = statistical_equal_var(effective_method)
        grouping_input = grouping if isinstance(grouping, ArtifactRef) else None
        group_field = grouping if isinstance(grouping, CellField) else None
        cell_selection_input = resolved_grouping.cell_selection
        source_assay_obj = (
            self._get_assay(source_assay) if source_assay is not None else None
        )
        source_dataset_fingerprint: str | None = None
        if source_assay is not None:
            source_dataset_fingerprint = self._ensure_dataset_fingerprint(source_assay)
        uses_assay_normalization = normalization_digest.get("source") == "assay"
        normalization_method_identity = (
            callable_identity(source_assay_obj.normMethod)
            if source_assay_obj is not None and uses_assay_normalization
            else None
        )
        raw_size_factor = (
            getattr(source_assay_obj, "sf", None)
            if source_assay_obj is not None and uses_assay_normalization
            else None
        )
        size_factor_value = (
            float(raw_size_factor) if raw_size_factor is not None else None
        )
        current_value_fingerprints: tuple[str, ...] | None = None

        def resolve_current_value_fingerprints() -> tuple[str, ...]:
            nonlocal current_value_fingerprints
            if current_value_fingerprints is None:
                current_value_fingerprints = tuple(
                    value_fingerprint(values)
                    for values in self._iter_statistical_values(
                        statistical_keys,
                        selection=selection,
                        normalization=normalization,
                    )
                )
            return current_value_fingerprints

        if selection.samples is None:
            # The design alone calls for this warning, so a reused result
            # gives it as a computed one does.
            warn(CELL_LEVEL_WARNING)
        planned: Any = None
        if not skip_save:
            arguments = StatisticalTestingArguments(
                grouping=grouping_input,
                cell_selection=cell_selection_input,
                tested_features=tuple(tested_features),
                source_assays=tuple(source_assays),
                source_dataset_fingerprint=source_dataset_fingerprint,
                cell_selection_fingerprint=fingerprints.cell_selection_fingerprint,
                group_fingerprint=fingerprints.group_fingerprint,
                subset_fingerprint=selection.subset_fingerprint,
                sample_fingerprint=fingerprints.sample_fingerprint,
                pair_fingerprint=fingerprints.pair_fingerprint,
                group_field=group_field.key if group_field is not None else None,
                normalization_method=normalization_method_identity,
                size_factor=size_factor_value,
                method=effective_method,
                p_value_policy=(
                    MANN_WHITNEY_P_VALUE_POLICY
                    if effective_method == "mann_whitney"
                    else None
                ),
                posthoc=posthoc,
                adjustment_method=adjustment,
                sample_stat=sample_stat,
                expression_cutoff=expression_cutoff,
                groups=request.groups,
                comparisons=request.comparisons,
                sample_by=sample_by,
                pair_by=pair_by,
                subset_by=subset_by,
                normalization=normalization_digest,
                alternative=alternative,
                equal_var=equal_var,
                n_groups=n_groups,
                n_cells=n,
                from_assay=source_assay,
                key_labels=tuple(key_labels),
                invalidate_cache=invalidate_cache,
            )

            planned = arguments.plan(
                self.zw,
                scope="datastore" if source_assay is None else "assay",
                assay=source_assay,
                invalidate_cache=invalidate_cache,
                required_arrays=(),
                required_attributes=(
                    AttributeRequirement(
                        "stat_columns",
                        expected_types=(list, tuple),
                    ),
                ),
                reuse_validator=statistical_reuse_validator(
                    arguments,
                    group_order=present,
                    value_fingerprints=resolve_current_value_fingerprints,
                ),
            )

            if planned.reused:
                logger.info(
                    f"Reused statistical test results ({effective_method}) for "
                    f"{len(key_labels)} keys"
                )
                return read_statistical_slot(
                    artifact_group(self.zw, planned.ref),
                    artifact=planned.ref,
                )
            # Fail before computing when the result cannot be written.
            self._require_writable("run_statistical_testing")

        # The design is validated and encoded once, before any value is read,
        # and then compares each key's values; its warning was given above.
        design = prepare_group_comparison(
            selection.groups,
            test=effective_method,
            posthoc=posthoc,
            adjustment="none",
            samples=selection.samples,
            pairs=selection.pairs,
            comparisons=request.comparisons,
            sample_stat=sample_stat,
            expression_cutoff=expression_cutoff,
            group_order=present,
            alternative=alternative,
            _warn_cell_level=False,
        )
        outcomes: dict[str, GroupComparisonResult] = {}
        computed_value_fingerprints: list[str] = []
        for key_label, values in zip(
            key_labels,
            self._iter_statistical_values(
                statistical_keys,
                selection=selection,
                normalization=normalization,
            ),
            strict=True,
        ):
            computed_value_fingerprints.append(value_fingerprint(values))
            outcomes[key_label] = design.compare(values)

        computed_fingerprints = tuple(computed_value_fingerprints)
        if current_value_fingerprints is None:
            current_value_fingerprints = computed_fingerprints
        elif current_value_fingerprints != computed_fingerprints:
            raise RuntimeError(
                "Statistical values changed while the result was being computed"
            )
        result = build_statistical_result(
            outcomes,
            selection=selection,
            method=effective_method,
            posthoc=posthoc,
            adjustment=adjustment,
            grouping=grouping_input,
            group_field=group_field,
            cell_selection=cell_selection_input,
            sample_by=sample_by,
            pair_by=pair_by,
            sample_stat=sample_stat,
            expression_cutoff=expression_cutoff,
            alternative=alternative,
            tested_features=tested_features,
            source_assays=source_assays,
            source_dataset_fingerprint=source_dataset_fingerprint,
            value_fingerprints=computed_fingerprints,
            normalization=normalization_digest,
            normalization_method=normalization_method_identity,
            size_factor=size_factor_value,
            artifact=planned.ref if planned is not None else None,
        )

        if not skip_save:
            assert planned is not None
            with artifact_transaction(self.zw, planned) as remote_slot:
                write_statistical_slot(remote_slot, result, arguments=arguments)
            logger.info(
                f"Stored statistical test results ({effective_method}) for "
                f"{len(key_labels)} keys"
            )
        return result

    @validation_scoped
    def _compare_load_tests(
        self,
        artifact: ArtifactRef,
    ) -> StatisticalTestResult:
        """Return one exact immutable statistical-test result."""
        if not isinstance(artifact, ArtifactRef):
            raise TypeError("artifact must be an ArtifactRef")
        if artifact.kind != "statistical_tests":
            raise ValueError("artifact must reference statistical_tests")
        status = inspect_artifact(self.zw, artifact)
        if not status.exists:
            raise KeyError(f"Statistical test artifact does not exist: {status.path}")
        if not status.complete:
            raise RuntimeError(
                f"Statistical test artifact is incomplete: {status.path}"
            )
        if (status.provenance or {}).get("operation") != "run_statistical_testing":
            raise ValueError("artifact was not produced by run_statistical_testing")
        slot_group = as_zarr_group(self.zw[status.path], name=status.path)
        return read_statistical_slot(slot_group, artifact=artifact)
