import threading
from collections.abc import Callable, Generator, Iterable, Iterator, Mapping, Sequence
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import pandas as pd
import zarr
from scipy.sparse import csr_matrix, vstack

from ..matrix import ChunkedArray
from ..metadata import MetaData
from ..metadata.membership import (
    CellsMeasuredFeatures,
    cells_measured_features,
    measured_features_by_source,
    measured_rows,
    warn_left_out,
)
from ..metadata.rows import read_metadata_rows_chunkwise
from ..storage.artifacts import provenance_hash
from ..storage.budget import ResourceBudget, resolve_budget
from ..storage.types import (
    as_zarr_array,
    as_zarr_group,
    complete_chunks,
    read_fresh_group,
)
from ..storage.virtual_arrays import read_selection
from ..utils.arguments import RANDOM_STATE_MAX, bool_argument, integer_argument
from ..utils.arrays import array_digest, regex_match_mask
from ..utils.compute import controlled_compute
from ..utils.logging import logger
from ..utils.memory_budget import MemoryBudgetError
from ..utils.warnings import warn
from .normalization import (
    PearsonResidualNormalizer,
    require_counts_for,
    NormMethod,
    applicable_normalization_flags,
    check_normalization_flags,
    iter_feature_group_means,
    norm_clr,
    norm_dummy,
    norm_lib_size,
    norm_lib_size_log,
    norm_tf_idf,
    normalize_counts,
    normalizes_per_cell,
    uses_library_size_normalization,
)

if TYPE_CHECKING:
    from ..trajectory.feature_changes import ProfileChanges

type PercentFeatures = dict[str, str]


def raw_csr(
    assay: "Assay",
    cell_idx: np.ndarray,
    feat_idx: np.ndarray | None = None,
) -> csr_matrix:
    """Return the raw counts of selected cells and features as one CSR matrix.

    Rows are converted in bounded blocks and stacked once, because stacking
    per block copies the growing matrix every time. An empty cell selection
    returns a matrix with zero rows.
    """
    counts = assay.rawData if feat_idx is None else assay.rawData[:, feat_idx]
    selected = counts[cell_idx, :]
    blocks = [
        csr_matrix(values)
        for values in selected.stream_blocks(
            nthreads=assay.nthreads,
            msg=f"Converting {assay.name} raw data to CSR",
        )
    ]
    if not blocks:
        return csr_matrix(selected.shape, dtype=assay.rawData.dtype)
    return cast(csr_matrix, vstack(blocks, format="csr"))


def _percentage(part: np.ndarray, total: np.ndarray) -> np.ndarray:
    """Return ``100 * part / total``; a cell without counts has no percentage."""
    part = np.asarray(part, dtype=np.float64)
    total = np.asarray(total, dtype=np.float64)
    percentages = np.full(part.shape, np.nan, dtype=np.float64)
    np.divide(100.0 * part, total, out=percentages, where=total != 0)
    return percentages


def _score_index_sets(
    assay: "Assay",
    feature_sets: Sequence[np.ndarray],
    cell_idx: np.ndarray,
    feature_avg: np.ndarray,
    *,
    ctrl_size: int,
    n_bins: int,
    rand_seed: int,
    log_transform: bool,
    measured: np.ndarray | None = None,
    totals: Callable[[], np.ndarray] | None = None,
) -> list[np.ndarray]:
    """Score feature index sets of ``assay``, as ``_score_feature_sets`` says."""
    from ..features.scoring import binned_sampling
    from .hvg_statistics import cell_totals
    from .rna import RNAassay

    log_transform, _ = check_normalization_flags(
        assay, log_transform=log_transform, renormalize_subset=False
    )
    cell_idx = np.asarray(cell_idx, dtype=np.int64)
    feature_avg = np.asarray(feature_avg, dtype=np.float64)
    if feature_avg.shape != (assay.feats.N,):
        raise ValueError(
            f"feature_avg must have shape ({assay.feats.N},), got {feature_avg.shape}"
        )
    # Controls are drawn among the measured features alone, binned by their
    # means as a store of them alone bins them.
    binned = (
        pd.Series(feature_avg)
        if measured is None
        else pd.Series(feature_avg[measured], index=np.flatnonzero(measured))
    )
    groups: list[tuple[np.ndarray, np.ndarray]] = []
    for feature_idx in feature_sets:
        requested = np.asarray(feature_idx, dtype=np.int64)
        # A repeated feature counts once, at its first position, so a set
        # without repeats keeps its order and its sums.
        _, first = np.unique(requested, return_index=True)
        target = requested[np.sort(first)]
        control = np.asarray(
            binned_sampling(
                binned,
                target.tolist(),
                ctrl_size,
                n_bins,
                rand_seed,
            ),
            dtype=np.int64,
        )
        if len(control) == 0:
            raise ValueError(
                "No control features were sampled. Reduce n_bins or increase ctrl_size."
            )
        groups.append((target, control))
    if isinstance(assay, RNAassay) and uses_library_size_normalization(assay):
        means = assay._mean_normed_feature_groups(
            cell_idx,
            {
                f"{role}{index}": indices
                for index, pair in enumerate(groups)
                for role, indices in zip(("target", "control"), pair, strict=True)
            },
            log_transform=log_transform,
            totals=(
                None
                if measured is None
                else cell_totals(assay, cell_idx, measured)
                if totals is None
                else totals()
            ),
        )
        return [
            np.asarray(means[f"target{index}"] - means[f"control{index}"])
            for index in range(len(groups))
        ]
    if len(cell_idx) == 0:
        # An empty selection has no scores and is not normalized, because
        # CLR would divide by its zero cell count.
        return [np.zeros(0, dtype=np.float64) for _ in groups]
    # The measured features and their values, when a normalizer that reads
    # each cell's total takes it over them; each set then reads them in part.
    measured_values: tuple[np.ndarray, ChunkedArray] | None = None
    if measured is not None and "renormalize_subset" in applicable_normalization_flags(
        assay
    ):
        measured_index = np.flatnonzero(measured)
        measured_values = (
            measured_index,
            assay.normed(
                cell_idx=cell_idx,
                feat_idx=measured_index,
                log_transform=log_transform,
                renormalize_subset=True,
            ),
        )

    def calc_mean(index: np.ndarray) -> np.ndarray:
        if measured_values is None:
            values = assay.normed(
                cell_idx=cell_idx,
                feat_idx=np.sort(index),
                log_transform=log_transform,
            )
        else:
            columns, normed = measured_values
            values = normed[:, np.searchsorted(columns, np.sort(index))]
        return np.asarray(values.mean(axis=1).compute())

    return [
        np.asarray(calc_mean(target) - calc_mean(control)) for target, control in groups
    ]


# How a refusal names the values that an assay held before import.
_IMPORTED_AS = {
    "normalized": "normalized values",
    "log_normalized": "log-normalized values",
    "log2_normalized": "base-2 log-normalized values",
}


class Assay:
    """A generic Assay class that contains methods to calculate feature level
    statistics and stream normalized values for downstream computation.

    Args:
        z (zarr.Group): Zarr hierarchy where raw data is located
        workspace: Workspace name when assays live under ``matrices/`` (None for a root datastore)
        name (str): A label/name for assay.
        cell_data: Metadata class object for the cell attributes.
        nthreads: number of threads to use for parallel computations
        assay_type: Preset type that the store declares for the assay, such as ``HTO``.

    Attributes:
        name: A label for the assay instance
        z: Zarr group that contains the assay
        cells: A Metadata class object for cell attributes
        nthreads: number of threads to use for computations
        rawData: chunked array containing the raw data
        feats: a MetaData class object for feature attributes
        attrs: Zarr attributes for the zarr group of the assay
        normMethod: normalization method to use.
        sf: scaling factor for doing library-size normalization
    """

    def __init__(
        self,
        z: zarr.Group,
        workspace: str | None,
        name: str,  # FIXME change to assay_name
        cell_data: MetaData,
        nthreads: int,
        matrix_root: zarr.Group | None = None,
        resources: ResourceBudget | None = None,
        storageIo: Any | None = None,
        *,
        assay_type: str | None = None,
    ) -> None:
        self._assayType = self._checked_assay_type(name, assay_type)
        self.name = name
        self.cells = cell_data
        self.resources = resources or resolve_budget(workers=nthreads)
        self.nthreads = self.resources.workers
        self.storageIo = storageIo
        matrix_root = z if matrix_root is None else matrix_root
        if workspace is None:
            self._artifact_root = z
            counts_path = f"{name}/counts"
            matrix_group = as_zarr_group(matrix_root[name], name=name)
            self.rawData = ChunkedArray(
                complete_chunks(
                    as_zarr_array(matrix_root[counts_path], name=counts_path)
                ),
                nthreads=self.nthreads,
                resources=self.resources,
            )
            self.rawData._io = self.storageIo
            self.feats = MetaData(z[f"{name}/featureData"])  # type: ignore
            # Without a separate matrix root, the matrix group is the assay group.
            self.z = (
                matrix_group if matrix_root is z else as_zarr_group(z[name], name=name)
            )
        else:
            self._artifact_root = as_zarr_group(z[workspace], name=workspace)
            counts_path = f"matrices/{name}/counts"
            matrix_group = as_zarr_group(
                matrix_root[f"matrices/{name}"],
                name=f"matrices/{name}",
            )
            self.rawData = ChunkedArray(
                complete_chunks(
                    as_zarr_array(matrix_root[counts_path], name=counts_path)
                ),
                nthreads=self.nthreads,
                resources=self.resources,
            )
            self.rawData._io = self.storageIo
            self.feats = MetaData(z[f"{workspace}/{name}/featureData"])  # type: ignore
            self.z = as_zarr_group(z[f"{workspace}/{name}"], name=f"{workspace}/{name}")
        self.matrixGroup = matrix_group
        from ..storage.counts_t_contract import validate_count_matrix

        _, self.rawDataT = validate_count_matrix(
            matrix_group,
            require_transpose=self.requiresCountsT or "countsT" in matrix_group,
        )
        if self.rawDataT is not None:
            # Validated against counts, so reads may take rows from either.
            self.rawData = self.rawData.with_transposed(self.rawDataT)
        self.attrs = self.z.attrs
        from ..storage.schema import read_normalized_values

        self.normalizedValues = read_normalized_values(self.attrs, assay=name)
        if self.requiresCounts and self.normalizedValues is not None:
            raise TypeError(self.normalized_values_refusal(name))
        self.normMethod: NormMethod = self._default_normalizer()
        self.sf: float | None = None
        self.scalar: np.ndarray | None = None
        self.n_term_per_doc: np.ndarray | None = None
        self.n_docs: int | None = None
        self.n_docs_per_term: np.ndarray | None = None
        # Guards the normalization state above while ``normed`` hands it to
        # ``normMethod``.
        self._normalization_lock = threading.Lock()

    def _checked_assay_type(self, name: str, assay_type: str | None) -> str | None:
        """Return ``assay_type`` after checking that it opens as this class."""
        if assay_type is None:
            return None
        from .classification import preset_assay_types, validate_assay_type

        validate_assay_type(assay_type, assay=name)
        presets = preset_assay_types()
        preset_classes = set(presets.values())
        # A subclass of a preset class opens as that preset class.
        own = next(cls for cls in type(self).__mro__ if cls in preset_classes)
        if own is not presets[assay_type]:
            raise ValueError(
                f"Assay {name!r} is declared as {assay_type!r}, which opens as "
                f"{presets[assay_type].__name__}, not {own.__name__}"
            )
        return assay_type

    @property
    def assayType(self) -> str | None:
        """Preset type declared for this assay, such as ``HTO``, or None."""
        return self._assayType

    #: Whether the class needs counts, so that it refuses normalized values.
    requiresCounts = False
    #: Why the class needs counts, for its refusal.
    countsReason = ""

    @staticmethod
    def _default_normalizer() -> NormMethod:
        """Return the normalizer that ``normMethod`` starts as."""
        return norm_dummy

    @classmethod
    def normalized_values_refusal(cls, name: str) -> str:
        """Return the refusal of normalized values for an assay of this class."""
        return (
            f"Assay {name!r} holds normalized values, but {cls.countsReason}. "
            "Import its counts, or declare it as a generic assay of type 'Assay'"
        )

    @property
    def holdsCounts(self) -> bool:
        """Whether the assay stores counts rather than values normalized before import."""
        return self.normalizedValues is None

    def require_counts(self, step: str, reason: str, remedy: str) -> None:
        """Raise unless the assay stores counts.

        Args:
            step: The step that needs counts, such as ``Doublet scoring``.
            reason: Why the step needs counts.
            remedy: What to do instead.

        Raises:
            TypeError: If the assay holds values normalized before import.
        """
        record = self.normalizedValues
        if record is None:
            return
        imported = record["importedAs"]
        source = "" if imported is None else f", imported as {_IMPORTED_AS[imported]}"
        raise TypeError(
            f"{step} needs counts: {reason}. Assay {self.name!r} holds normalized "
            f"values{source}. {remedy}"
        )

    def _percent_features(self) -> PercentFeatures:
        raw = self.attrs.get("percentFeatures", {})
        if not isinstance(raw, dict):
            return {}
        return {str(k): str(v) for k, v in raw.items()}

    @property
    def _totals_name(self) -> str:
        """Name of the cell-metadata column of the prepared cell totals."""
        return f"{self.name}_nCounts"

    def _cell_count_totals(self, cell_idx: np.ndarray) -> np.ndarray:
        """Read the prepared totals of the cells at ``cell_idx`` as a new float64 array.

        Only the chunks of the totals column that hold those cells are read,
        one at a time, so the read holds one chunk beside the totals it
        returns. The positions may come in any order and repeat.
        """
        rows = np.asarray(cell_idx, dtype=np.int64)
        if rows.size == 0:
            return np.empty(0, dtype=np.float64)
        if rows.size > 1 and not np.all(rows[1:] > rows[:-1]):
            distinct, positions = np.unique(rows, return_inverse=True)
            totals: np.ndarray = self._cell_count_totals(distinct)[positions]
            return totals
        return np.asarray(
            read_metadata_rows_chunkwise(self.cells, self._totals_name, rows),
            dtype=np.float64,
        )

    @normalizes_per_cell(norm_dummy)
    def normed(
        self,
        cell_idx: np.ndarray | None = None,
        feat_idx: np.ndarray | None = None,
        renormalize_subset: bool = False,
        log_transform: bool = False,
    ) -> ChunkedArray:
        """This function normalizes the raw and returns a delayed chunked array of
        the normalized data.

        Args:
            cell_idx: Indices of cells to be included in the normalized matrix
                      (Default value: All those marked True in 'I' column of cell
                      attribute table)
            feat_idx: Indices of features to be included in the normalized matrix.
                      Defaults to the complete physical feature axis.
            renormalize_subset: Must be False.
            log_transform: Return ``log1p`` of the normalized values.

        Returns: A chunked array (delayed matrix) containing normalized data.

        Raises:
            ValueError: If the configured normalizer cannot apply a requested flag.
        """
        renormalize_subset = bool_argument(renormalize_subset, "renormalize_subset")
        log_transform = bool_argument(log_transform, "log_transform")
        from ..storage.identity import read_dataset_fingerprint

        log_transform, _ = check_normalization_flags(
            self,
            log_transform=log_transform,
            renormalize_subset=renormalize_subset,
        )
        read_dataset_fingerprint(self.z)
        if cell_idx is None:
            cell_idx = self.cells.active_index("I")
        if feat_idx is None:
            feat_idx = np.arange(self.feats.N, dtype=np.int64)
        require_counts_for(self, self.normMethod)
        counts = self.rawData[:, feat_idx][cell_idx, :]
        return normalize_counts(self, counts, log_transform=log_transform)

    def _normalization_flags(self) -> frozenset[str]:
        """Return the normalization flags that ``normed`` applies.

        ``normed`` hands the configured normalizer the selected counts and no
        totals, so ``renormalize_subset`` never applies. It can take ``log1p``
        of the values of ``norm_dummy`` and of custom normalizers. CLR values
        are already log ratios, and the library-size, Pearson residual, and
        TF-IDF normalizers need totals or fitted state that this class does
        not hand them.
        """
        method = self.normMethod
        if isinstance(method, PearsonResidualNormalizer) or any(
            method is builtin
            for builtin in (norm_clr, norm_lib_size, norm_lib_size_log, norm_tf_idf)
        ):
            return frozenset()
        return frozenset({"log_transform"})

    requiresCountsT = False

    def prepare(self, percent_patterns: dict[str, str | None]) -> None:
        from ..storage.identity import (
            clear_column,
            load_count_summaries,
            publish_preparation,
            validate_preparation,
        )

        self.z = read_fresh_group(self.z)
        self.attrs = self.z.attrs
        state = self.attrs.get("prepared")
        cells = self.cells.locations["primary"]
        if state is True:
            validate_preparation(
                self.z,
                cells,
                self.matrixGroup,
                require_transpose=self.requiresCountsT,
            )
            measured = self._percent_sources(percent_patterns)
            for name, pattern in percent_patterns.items():
                if (
                    pattern
                    and self._plan_percent_feature(pattern, name, measured) is not None
                ):
                    raise ValueError(
                        f"Percentage {name!r} was not computed when assay "
                        f"{self.name!r} was first prepared, and a prepared assay "
                        "cannot add percentage columns. To use pattern "
                        f"{pattern!r}, import the data into a fresh store and "
                        "pass the pattern when that store is first opened, or "
                        "compute a separate quality-metric artifact with "
                        "qc.feature_percentage and an explicit feature selection."
                    )
            return
        # Only unprepared assays of writable stores get here: DataStore
        # rejects other states when it opens a store, and repack_store
        # prepares the assays it has just marked unprepared in a new store.
        # First preparation derives every percentage from the counts, so any
        # imported column with a percentage name is replaced, never trusted.
        for name in sorted(set(percent_patterns) | set(self._percent_features())):
            if name in cells:
                logger.warning(
                    f"Discarding existing cell column {name!r}: the first "
                    f"preparation of assay {self.name!r} derives percentage "
                    "columns from its counts with the configured patterns."
                )
            clear_column(cells, name)
        self.attrs["percentFeatures"] = {}
        measured = self._percent_sources(percent_patterns)
        planned = {
            name: result
            for name, pattern in percent_patterns.items()
            if pattern
            and (
                result := self._plan_percent_feature(
                    pattern, name, measured, announce=True
                )
            )
            is not None
        }
        n_counts, n_features, n_cells = load_count_summaries(
            self.matrixGroup, as_zarr_array(self.matrixGroup["counts"], name="counts")
        )
        totals = self._feature_totals(
            {name: result[0] for name, result in planned.items()}
        )
        self.cells._insert_in_store_order(
            f"{self.name}_nCounts", n_counts, overwrite=True
        )
        self.cells._insert_in_store_order(
            f"{self.name}_nFeatures", n_features.astype(np.float64), overwrite=True
        )
        self.feats.insert("nCells", n_cells, overwrite=True)
        self.feats.insert("dropOuts", self.cells.N - n_cells, overwrite=True)
        for name, (_, fingerprint) in planned.items():
            pattern = percent_patterns[name]
            assert pattern is not None
            self._write_percent_feature(
                name,
                totals[name],
                feat_pattern=pattern,
                feature_fingerprint=fingerprint,
                n_counts=n_counts,
            )
        publish_preparation(
            self.z,
            cells,
            self.matrixGroup,
            require_transpose=self.requiresCountsT,
        )
        self.z = read_fresh_group(self.z)
        self.attrs = self.z.attrs

    def _feature_totals(self, indices: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        """Sum each feature set per cell, reading only the selected features.

        Sums saved while ``countsT`` was written are reused when they cover
        exactly the same features of the same counts. Other sums are read from
        ``countsT``: only RNA assays define percentages, and they always have
        ``countsT``.
        """
        from ..storage.execution import WorkShape, plan_operation
        from ..storage.identity import load_feature_sums
        from ..storage.parallel import stream_shards

        counts = as_zarr_array(self.matrixGroup["counts"], name="counts")
        saved = {
            name: load_feature_sums(self.matrixGroup, counts, np.unique(values))
            for name, values in indices.items()
        }
        found = {name: sums for name, sums in saved.items() if sums is not None}
        indices = {
            name: values for name, values in indices.items() if name not in found
        }
        if not indices:
            return found
        wanted = np.unique(np.concatenate(list(indices.values())))
        positions = {
            name: np.searchsorted(wanted, values) for name, values in indices.items()
        }
        totals = {name: np.zeros(self.cells.N, dtype=np.float64) for name in indices}
        source = self.rawDataT
        assert source is not None
        cell_chunk = max(1, int(source.chunks[1]))
        column_bytes = 2 * len(wanted) * np.dtype(np.float64).itemsize
        target = min(64 * 1024**2, self.resources.memoryBytes // 4)
        band = max(
            1,
            min(
                self.cells.N,
                cell_chunk * max(1, target // (cell_chunk * column_bytes)),
            ),
        )
        bands = [
            (start, min(start + band, self.cells.N))
            for start in range(0, self.cells.N, band)
        ]
        operation = plan_operation(
            self.resources,
            WorkShape(nUnits=len(bands), unitBytes=band * column_bytes),
            policy=self.storageIo,
        )

        def add(bounds: tuple[int, int]) -> None:
            start, stop = bounds
            values = np.asarray(
                read_selection(source, wanted, slice(start, stop)),
                dtype=np.float64,
            )
            for name, position in positions.items():
                totals[name][start:stop] = values[position].sum(axis=0)

        for _ in stream_shards(
            bands,
            add,
            workers=operation.computeWorkers,
            io_concurrency=operation.ioConcurrency,
        ):
            pass
        return {**found, **totals}

    def _percent_sources(
        self, patterns: Mapping[str, str | None]
    ) -> CellsMeasuredFeatures | None:
        """Read, once for every pattern, which genes every source of the assay's cells measured.

        On a store merged from sources that measured different genes, as its
        feature columns ``measured_in_<source>`` record, a gene that some
        source did not measure holds zero counts in that source's cells,
        which are no measurement, so a percentage leaves it out
        (:meth:`_plan_percent_feature`). The sources of the cells that the
        assay measured are read only when some source did not measure a gene
        that some pattern matches, and nothing is read without a pattern.
        """
        # An open without patterns, as a prepared store's usually is, reads
        # nothing here.
        if not any(patterns.values()):
            return None
        names = self.feats.fetch_all("names")
        matches = np.zeros(self.feats.N, dtype=bool)
        for pattern in patterns.values():
            if pattern:
                matches |= regex_match_mask(names, pattern)

        def rows() -> np.ndarray:
            members = measured_rows(self.cells, self.name, np.arange(self.cells.N))
            return (
                np.arange(self.cells.N, dtype=np.int64)
                if members is None
                else np.flatnonzero(members)
            )

        return cells_measured_features(
            self.cells, self.feats, rows, assay=self.name, selected=matches
        )

    def _plan_percent_feature(
        self,
        feat_pattern: str,
        name: str,
        measured: CellsMeasuredFeatures | None,
        *,
        announce: bool = False,
    ) -> tuple[np.ndarray, str] | None:
        """Return the features of percentage ``name`` and their fingerprint, or None when it needs no computing.

        The features are those whose names match ``feat_pattern`` and that
        every source of the assay's cells measured, as ``measured``, a reading
        of :meth:`_percent_sources`, gives them. The column divides by each
        cell's own total, as ``qc.feature_percentage`` does. ``announce``, as
        a first preparation passes it, warns about the others, and when it
        leaves none, records the column in the assay's attribute
        ``percentFeaturesLeftOut``, which cell filtering warns about.
        """
        names = np.asarray(self.feats.fetch_all("names")).astype(str)
        matches = regex_match_mask(names, feat_pattern)
        kept = matches if measured is None else matches & measured.measured
        feat_idx = np.flatnonzero(kept)
        fingerprint = provenance_hash(
            {
                "pattern": feat_pattern,
                "feature_indices": feat_idx.tolist(),
                "feature_ids": self.feats.fetch_all("ids")[feat_idx].tolist(),
            }
        )
        percent_features = self._percent_features()
        has_column = name in self.cells.columns
        if has_column:
            if (
                percent_features.get(name) == feat_pattern
                and self.cells._get_array(name).attrs.get(
                    "feature_selection_fingerprint"
                )
                == fingerprint
            ):
                return None
            raise ValueError(
                f"Cannot apply pattern {feat_pattern!r} to existing {name}: "
                "its recorded pattern or matched-feature provenance differs or "
                "is missing. Omit the pattern to preserve the stored values. "
                "Use qc.feature_percentage with an explicit feature selection "
                "to compute a separate quality-metric artifact"
                + (
                    "."
                    if measured_features_by_source(self.feats) is None
                    else ", or merge the sources again to prepare the column "
                    "over the genes that every source measured."
                )
            )
        unmeasured = np.flatnonzero(matches & ~kept)
        if announce and unmeasured.size:
            assert measured is not None
            lacking = measured.lacking(unmeasured, names)
            if feat_idx.size:
                warn_left_out(name, "gene", "the cells", unmeasured.size, lacking)
            else:
                warn(
                    f"{name} is unavailable: no gene that matches pattern "
                    f"{feat_pattern} was measured by every source of the cells. "
                    f"{lacking} Filter each source's cells on qc.feature_percentage "
                    "of those genes instead."
                )
                self.attrs["percentFeaturesLeftOut"] = {
                    **self._percent_features_left_out(),
                    name: feat_pattern,
                }
        if len(feat_idx) == 0:
            if not matches.any():
                logger.warning(
                    f"No matches found for pattern {feat_pattern}. "
                    f"Percentage feature {name} is unavailable"
                )
            return None
        return feat_idx, fingerprint

    def _percent_features_left_out(self) -> PercentFeatures:
        """Return the percentage columns that preparation left unavailable, since no gene of their pattern was measured by every source, with their patterns."""
        left_out = cast(
            Mapping[str, object], self.attrs.get("percentFeaturesLeftOut", {})
        )
        return {str(name): str(pattern) for name, pattern in left_out.items()}

    def _warn_unavailable_percentages(self, names: Iterable[str], step: str) -> None:
        """Warn that ``step`` leaves out each of ``names`` that preparation left unavailable, since no gene of its pattern was measured by every source."""
        left_out = self._percent_features_left_out()
        for name in names:
            if name in left_out:
                warn(
                    f"{step} leaves out {name}, which preparation left unavailable: "
                    f"no gene that matches pattern {left_out[name]} was measured "
                    "by every source of the cells. Filter each source's cells on "
                    "qc.feature_percentage of those genes instead."
                )

    def _write_percent_feature(
        self,
        name: str,
        total: np.ndarray,
        *,
        feat_pattern: str,
        feature_fingerprint: str,
        n_counts: np.ndarray,
    ) -> None:
        self.cells._insert_in_store_order(
            name, _percentage(total, n_counts), overwrite=False
        )
        self.cells._get_array(name).attrs["feature_selection_fingerprint"] = (
            feature_fingerprint
        )
        self.attrs["percentFeatures"] = {
            **self._percent_features(),
            name: feat_pattern,
        }

    def _compute_feature_percentage(
        self,
        cell_index: np.ndarray,
        feature_index: np.ndarray,
    ) -> np.ndarray:
        """Compute selected-feature count percentages in bounded row blocks.

        Only the selected features are read, feature-major from ``countsT``
        when that touches fewer chunk bytes. The denominator is each cell's
        prepared total, ``<assay>_nCounts``, the float64 sum of all its counts
        that preparation recorded, so the full matrix is never read. Sums are
        float64 for every count dtype.
        """
        from ..metadata.selection import NormalizationSpec
        from .normalization import feature_value_blocks

        totals = self._cell_count_totals(cell_index)
        values = np.empty(len(cell_index), dtype=np.float64)
        _, blocks = feature_value_blocks(
            self,
            feature_index,
            cell_index,
            NormalizationSpec(source="raw"),
            nthreads=self.nthreads,
            resident_bytes=values.nbytes + totals.nbytes,
            scratch_bytes_per_row=np.dtype(np.float64).itemsize,
        )
        offset = 0
        for block in blocks:
            counts = np.asarray(block)
            stop = offset + len(counts)
            values[offset:stop] = _percentage(
                counts.sum(axis=1, dtype=np.float64), totals[offset:stop]
            )
            offset = stop
        return values

    def _get_cell_idx(self, cell_key: str) -> np.ndarray:
        """Validate and return the physical indices selected by ``cell_key``."""
        if cell_key not in self.cells.columns or self.cells.get_dtype(cell_key) != bool:  # noqa: E721
            raise ValueError(
                f"ERROR: Either {cell_key} does not exist or is not bool type"
            )
        return self.cells.active_index(cell_key)

    def _iter_feature_group_means(
        self,
        cell_idx: np.ndarray,
        feature_groups: Sequence[np.ndarray],
        *,
        block_rows: int | None = None,
    ) -> Iterator[np.ndarray]:
        """Yield per-cell group means, as ``iter_feature_group_means`` does.

        ``block_rows`` is the preferred row band of assays that read counts
        directly. Normalized blocks here keep their budgeted size, because
        their values do not depend on it.
        """
        yield from iter_feature_group_means(self, cell_idx, feature_groups)

    def _payload_indices(
        self,
        cell_idx: np.ndarray,
        feat_idx: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return the ordered cell and feature indices of a payload as int64.

        ``run_normalization`` passes the positions of validated selections.
        """
        return (
            np.asarray(cell_idx, dtype=np.int64),
            np.asarray(feat_idx, dtype=np.int64),
        )

    def _write_normalized_payload(
        self,
        cell_idx: np.ndarray,
        feat_idx: np.ndarray,
        location: str,
        *,
        log_transform: bool,
        renormalize_subset: bool,
        mirror: zarr.Array | None = None,
    ) -> None:
        """Write one normalization payload into its started artifact group.

        Normalized values can be graph coordinates, so the payload is written
        with a checked writer: a value that is NaN or infinite once rounded to
        float32, such as one from a custom normalizer, raises
        :class:`~cytearc.storage.finite_values.NonFiniteArtifactError` naming
        ``run_normalization`` before the artifact is complete.
        """
        cell_idx, feat_idx = self._payload_indices(cell_idx, feat_idx)
        self._write_normalized_values(
            self.normed(
                cell_idx,
                feat_idx,
                log_transform=log_transform,
                renormalize_subset=renormalize_subset,
            ),
            location,
            mirror=mirror,
        )

    def _write_normalized_values(
        self, values: ChunkedArray, location: str, *, mirror: zarr.Array | None
    ) -> None:
        """Write normalized values into a started artifact group with the checked writer."""
        from ..storage.materialize import chunked_to_zarr

        chunked_to_zarr(
            values,
            self.z,
            location + "/data",
            self.nthreads,
            mirror=mirror,
            resources=self.resources,
            stats_group=as_zarr_group(self.z[location], name=location),
            requireFinite=True,
            operation="run_normalization",
        )

    def iter_normed_feature_wise(
        self,
        cell_idx: np.ndarray,
        feat_idx: np.ndarray,
        batch_size: int | None,
        msg: str | None,
        as_dataframe: bool = True,
        scratch_itemsize: int = 0,
        resident_bytes: int = 0,
        **norm_params: Any,
    ) -> Generator[pd.DataFrame | tuple[np.ndarray, np.ndarray], None, None]:
        """Iterate over explicitly selected normalized features in batches.

        Args:
            cell_idx: Ordered physical cell indices to include.
            feat_idx: Ordered physical feature indices to include.
            batch_size: Number of genes loaded at a time. When None, selected
                features are grouped into chunk-aligned blocks that fit the
                operation memory budget.
            msg: Message to be displayed in the progress bar
            as_dataframe: If true (default) then the yielded matrices are pandas dataframe
            scratch_itemsize: Bytes of working memory the caller needs per
                yielded value while it processes one batch. Batches are sized
                so that this scratch also fits the memory budget.
            resident_bytes: Bytes the caller keeps allocated for the whole
                iteration, such as an output buffer.
            **norm_params: Extra keyword arguments forwarded to ``normed``.

        Returns:
            Generator yielding DataFrames or (matrix, feature index) tuples.
        """
        as_dataframe = bool_argument(as_dataframe, "as_dataframe")
        from ..storage.feature_stream import plan_feature_stream
        from ..utils.progress import iter_progress

        cell_idx = np.asarray(cell_idx, dtype=np.int64)
        feat_idx = np.asarray(feat_idx, dtype=np.int64)
        if cell_idx.ndim != 1 or feat_idx.ndim != 1:
            raise ValueError("cell_idx and feat_idx must be one-dimensional")
        scratch_itemsize = integer_argument(
            scratch_itemsize, "scratch_itemsize", minimum=0
        )
        resident_bytes = integer_argument(resident_bytes, "resident_bytes", minimum=0)
        if msg is None:
            msg = ""
        data: ChunkedArray = self.normed(
            cell_idx=cell_idx,
            feat_idx=feat_idx,
            **norm_params,
        )
        backing = cast(zarr.Array, self.rawData._backing)
        raw_itemsize = max(1, int(np.dtype(backing.dtype).itemsize))
        out_itemsize = max(1, int(np.dtype(data.dtype).itemsize))
        n_cells = len(cell_idx)
        plan = plan_feature_stream(
            backing,
            featureAxis=1,
            cellAxis=0,
            featureIndices=feat_idx,
            cellIndices=cell_idx,
            resources=self.resources,
            blockBytes=lambda width: max(
                1,
                n_cells * width * (raw_itemsize + 2 * out_itemsize + scratch_itemsize),
            ),
            residentBytes=resident_bytes,
            requestedBatchSize=batch_size,
        )
        logger.debug(
            f"Will iterate over data of shape {data.shape} "
            f"in {len(plan.blocks)} feature blocks"
        )
        for block in iter_progress(plan.blocks, desc=msg, total=len(plan.blocks)):
            chunk = block.destinations
            if as_dataframe:
                yield pd.DataFrame(
                    controlled_compute(data[:, chunk], self.nthreads),
                    columns=block.indices,
                )
            else:
                yield (
                    controlled_compute(data[:, chunk], self.nthreads).T,
                    block.indices,
                )

    def _prepare_aggregated_ordering(
        self,
        cell_idx: np.ndarray,
        feat_idx: np.ndarray,
        cell_ordering: np.ndarray,
        *,
        window_size: int,
        chunk_size: int,
    ) -> tuple[
        np.ndarray,
        np.ndarray,
        np.ndarray,
        int,
        int,
        list[str],
    ]:
        """Cap the window and bin count at the cell count and hash the inputs.

        ``run_pseudotime_aggregation`` passes the unique, in-range indices of
        stored selections, a validated ordering aligned with the cells, and
        positive integer sizes.
        """
        cell_idx = np.asarray(cell_idx, dtype=np.int64)
        feat_idx = np.asarray(feat_idx, dtype=np.int64)
        cell_ordering = np.asarray(cell_ordering, dtype=float)
        n_cells = cell_ordering.shape[0]
        effective_window = min(window_size, n_cells)
        effective_bins = min(chunk_size, n_cells)
        if effective_window != window_size:
            logger.warning(
                f"Reducing window_size from {window_size} to {effective_window} "
                "for the selected cell count"
            )
        if effective_bins != chunk_size:
            logger.warning(
                f"Reducing chunk_size from {chunk_size} to {effective_bins} "
                "for the selected cell count"
            )
        hashes = [array_digest(x) for x in (cell_idx, feat_idx, cell_ordering)]
        return (
            cell_ordering,
            cell_idx,
            feat_idx,
            effective_window,
            effective_bins,
            hashes,
        )

    def _aggregate_ordering_profiles(
        self,
        *,
        cell_idx: np.ndarray,
        cell_ordering: np.ndarray,
        feat_idx: np.ndarray,
        min_exp: float,
        effective_window: int,
        effective_bins: int,
        smoothen: bool,
        z_scale: bool,
        batch_size: int | None,
        norm_params: dict[str, Any],
        held_bytes: int = 0,
        test_profiles: bool = False,
        min_cells: int = 0,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, "ProfileChanges | None"]:
        """Aggregate normalized features along a cell ordering in memory.

        Returns the features-by-bins profiles, the streamed feature indices,
        the mask of features that pass the expression and variability filter
        and that at least ``min_cells`` cells express, and with
        ``test_profiles`` how the profiles of the features change, for which
        those that pass the filter are tested. Nothing is written,
        so a caller can validate the result before it starts an artifact.
        ``held_bytes`` is what the caller holds beside the profiles, such as
        what clustering them takes, which the memory budget must also fit.
        """
        from ..trajectory.feature_dynamics import (
            AGGREGATION_SCRATCH_ITEMSIZE,
            aggregate_feature_profiles,
        )

        n_features = int(feat_idx.shape[0])
        data = np.empty((n_features, int(effective_bins)), dtype=np.float64)
        feature_indices = np.empty(n_features, dtype=np.uint64)
        valid = np.empty(n_features, dtype=bool)
        ordering_idx = np.argsort(cell_ordering, kind="stable")
        weights = None
        noise = np.empty((0, 0), dtype=np.float64)
        mean_expression = np.empty(0, dtype=np.float64)
        resident_bytes = (
            data.nbytes
            + feature_indices.nbytes
            + valid.nbytes
            + ordering_idx.nbytes
            + max(0, int(held_bytes))
        )
        scratch_itemsize = AGGREGATION_SCRATCH_ITEMSIZE
        if test_profiles:
            from ..trajectory.feature_changes import (
                profile_changes,
                profile_noise,
                profile_noise_bytes,
                profile_weights,
            )

            window = effective_window if smoothen else 1
            resident_bytes += profile_noise_bytes(
                n_features, len(ordering_idx), window, effective_bins, self.nthreads
            )
            if resident_bytes >= self.resources.memoryBytes:
                raise MemoryBudgetError(
                    f"Testing {n_features} features over {len(ordering_idx)} cells "
                    f"needs about {resident_bytes} bytes, which exceeds the memory "
                    f"budget of {self.resources.memoryBytes} bytes.",
                    needed_bytes=resident_bytes + 1,
                    budget_bytes=int(self.resources.memoryBytes),
                    item="what the test holds of the features and cells",
                    remedy="test fewer features",
                )
            # A block also holds the profile of each feature and what the test
            # needs of it, whatever the number of cells.
            scratch_itemsize += -(-8 * (3 * effective_bins + 6) // len(ordering_idx))
            weights = profile_weights(ordering_idx, window, effective_bins)
            noise = np.empty((n_features, 2 * effective_bins + 6), dtype=np.float64)
            mean_expression = np.empty(n_features, dtype=np.float64)
        offset = 0
        tested = 0
        for item in self.iter_normed_feature_wise(
            cell_idx,
            feat_idx,
            batch_size,
            "Binning over cell-ordering",
            False,
            scratch_itemsize=scratch_itemsize,
            resident_bytes=resident_bytes,
            **norm_params,
        ):
            values, labels = cast(tuple[np.ndarray, np.ndarray], item)
            del item
            batch_noise = batch_means = None
            if weights is not None:
                batch_noise = profile_noise(values, weights, self.nthreads)
                batch_means = values.mean(axis=1)
            aggregated, batch_valid = aggregate_feature_profiles(
                values.T,
                ordering_idx,
                labels,
                min_expression=min_exp,
                window_size=effective_window,
                n_bins=effective_bins,
                smooth=smoothen,
                z_scale=z_scale,
                nthreads=self.nthreads,
            )
            if min_cells:
                batch_valid &= np.count_nonzero(values > 0.0, axis=1) >= min_cells
            del values
            stop = offset + aggregated.shape[0]
            data[offset:stop] = aggregated
            feature_indices[offset:stop] = labels
            valid[offset:stop] = batch_valid
            if batch_noise is not None:
                kept = batch_noise[batch_valid]
                noise[tested : tested + len(kept)] = kept
                tested += len(kept)
                mean_expression[offset:stop] = batch_means
            offset = stop
        changes = None
        if weights is not None:
            sizes = np.diff(weights.edges)
            bin_ordering = (
                np.add.reduceat(cell_ordering[ordering_idx], weights.edges[:-1]) / sizes
            )
            changes = profile_changes(
                noise[:tested],
                weights,
                tested=valid,
                mean_expression=mean_expression,
                peak_pseudotime=bin_ordering[data.argmax(axis=1)],
                log_transform=bool(norm_params["log_transform"]),
            )
        return data, feature_indices, valid, changes

    def _write_aggregated_ordering_group(
        self,
        group: zarr.Group,
        *,
        data: np.ndarray,
        feature_indices: np.ndarray,
        valid: np.ndarray,
    ) -> None:
        """Write aggregated profiles into a started artifact group."""
        from ..storage.arrays import create_numeric_array, create_zarr_dataset
        from ..storage.layout import row_sharded_array_spec
        from ..storage.profiles import resolve_storage_profile

        aggregated_shape = (int(data.shape[0]), int(data.shape[1]))
        data_array = create_numeric_array(
            group,
            "data",
            row_sharded_array_spec(
                aggregated_shape,
                "float64",
                profile=resolve_storage_profile(group.store),
                band_rows=max(1, aggregated_shape[0]),
            ),
        )
        data_array[:] = data
        feature_array = create_zarr_dataset(
            group,
            "feature_indices",
            (min(max(len(feature_indices), 1), 100_000),),
            "uint64",
            (len(feature_indices),),
        )
        feature_array[:] = feature_indices
        valid_array = create_zarr_dataset(
            group,
            "valid_features",
            (min(max(len(valid), 1), 100_000),),
            "bool",
            (len(valid),),
        )
        valid_array[:] = valid

    def score_features(
        self,
        feature_names: list[str],
        cell_key: str,
        ctrl_size: int,
        n_bins: int,
        rand_seed: int,
        *,
        log_transform: bool = False,
    ) -> np.ndarray:
        """Calculates the scores (mean values) of selection of features over a
        randomly sampled selected feature set in given cells (as marked by
        cell_key)

        Names match features without case, and a name matches every feature
        with that name. A feature matched more than once, by a repeated name
        or by names that differ only in case, counts once in the score.
        Controls are drawn by expression bin as ``binned_sampling`` describes.

        Args:
            feature_names: Names (as in 'names' column of the feature attribute table) of features to
                           be used for scoring
            cell_key: Name of the key (column) from cell attribute table.
            ctrl_size: Number of reference features to be sampled from each bin.
            n_bins: Number of bins for sampling.
            rand_seed: The seed of NumPy's ``RandomState`` that draws the
                controls, from 0 to 2**32 - 1.
            log_transform: Score ``log1p`` of the normalized values.

        Returns: Numpy array of the calculated scores

        Raises:
            TypeError: If ``rand_seed`` is not an integer.
            ValueError: If ``rand_seed`` is outside 0 to 2**32 - 1, or
                ``log_transform`` is True and the normalizer cannot apply it.
        """
        log_transform = bool_argument(log_transform, "log_transform")
        rand_seed = integer_argument(
            rand_seed, "rand_seed", minimum=0, maximum=RANDOM_STATE_MAX
        )

        from .rna import RNAassay

        log_transform, _ = check_normalization_flags(
            self, log_transform=log_transform, renormalize_subset=False
        )
        feature_idx = self.feats.get_index_by(feature_names, "names", None)
        if len(feature_idx) == 0:
            raise ValueError(
                f"ERROR: No feature ids found for any of the provided {len(feature_names)} features"
            )
        cell_idx = self._get_cell_idx(cell_key)
        if isinstance(self, RNAassay) and uses_library_size_normalization(self):
            summary = self._compute_feature_summary(
                cell_idx,
                np.arange(self.feats.N, dtype=np.int64),
                log_transform=log_transform,
            )
            totals = np.asarray(summary["normed_tot"], dtype=np.float64)
            obs_avg = (
                totals / len(cell_idx)
                if len(cell_idx) > 0
                else np.zeros(self.feats.N, dtype=np.float64)
            )
        elif len(cell_idx) > 0:
            values = self.normed(
                cell_idx=cell_idx,
                feat_idx=np.arange(self.feats.N, dtype=np.int64),
                log_transform=log_transform,
            )
            obs_avg = np.asarray(values.mean(axis=0).compute(), dtype=np.float64)
        else:
            obs_avg = np.zeros(self.feats.N, dtype=np.float64)
        return self._score_feature_indices(
            np.asarray(feature_idx, dtype=np.int64),
            cell_idx,
            obs_avg,
            ctrl_size=ctrl_size,
            n_bins=n_bins,
            rand_seed=rand_seed,
            log_transform=log_transform,
        )

    def _score_feature_indices(
        self,
        feature_idx: np.ndarray,
        cell_idx: np.ndarray,
        feature_avg: np.ndarray,
        *,
        ctrl_size: int,
        n_bins: int,
        rand_seed: int,
        log_transform: bool = False,
    ) -> np.ndarray:
        """Score feature indexes against controls using supplied feature means.

        ``log_transform`` scores ``log1p`` of the normalized values, as
        ``normed(log_transform=True)`` returns them. A feature repeated in
        ``feature_idx`` counts once (see ``_score_feature_sets``).
        """
        (scores,) = _score_index_sets(
            self,
            [feature_idx],
            cell_idx,
            feature_avg,
            ctrl_size=ctrl_size,
            n_bins=n_bins,
            rand_seed=rand_seed,
            log_transform=log_transform,
        )
        return scores

    def _score_feature_sets(
        self,
        feature_sets: Sequence[np.ndarray],
        cell_idx: np.ndarray,
        feature_avg: np.ndarray,
        *,
        ctrl_size: int,
        n_bins: int,
        rand_seed: int,
        log_transform: bool = False,
        measured: np.ndarray | None = None,
        totals: Callable[[], np.ndarray] | None = None,
    ) -> list[np.ndarray]:
        """Score each set of feature indexes against its own controls.

        A feature repeated within a set counts once, at its first position,
        so an index listed twice does not weigh twice. Each set draws its
        controls from the supplied feature means with ``binned_sampling`` and
        its own ``RandomState(rand_seed)``, as separate calls do. Library-size
        normalized RNA reads the features of every set and its controls in one
        pass over their union; other normalizations read each set apart.

        ``measured``, the mask of the features that every source of a merged
        store's cells measured, which holds every feature of the sets, scores
        as a store of those features alone scores: controls are binned and
        drawn among them, and each cell's total, which library-size values
        divide by, is its total over them, which ``totals`` gives when the
        caller holds them, or one more pass over the counts
        (``hvg_statistics.cell_totals``).

        Returns:
            The scores of each set, in the order of ``feature_sets``.
        """
        return _score_index_sets(
            self,
            feature_sets,
            cell_idx,
            feature_avg,
            ctrl_size=ctrl_size,
            n_bins=n_bins,
            rand_seed=rand_seed,
            log_transform=log_transform,
            measured=measured,
            totals=totals,
        )

    def __repr__(self) -> str:
        assay_name = str(self.__class__).split(".")[-1][:-2]
        return f"{assay_name} {self.name} with {self.feats.N} features"
