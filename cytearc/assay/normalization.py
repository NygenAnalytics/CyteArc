"""Normalization of stored counts.

Library-size, CLR, and TF-IDF values are computed in float64 from the counts
and float64 totals for bool, integer, and floating-point counts alike, so the
count storage dtype never changes the arithmetic. A value that is persisted,
or that marker search ranks under ``norm_lib_size``, is the single float32
rounding of that float64 value; marker search ranks the values of every other
normalization unrounded. Totals accumulate in float64. Sums over cells, such
as the CLR log means, combine the partial sums of stored row blocks, so their
last float64 bits follow the count layout, which byte targets make differ
between dtypes of different widths.

Every normalized path applies the assay's configured ``normMethod``. Paths
that compute library-size values from the counts themselves, such as the
subset writer and the RNA feature streams, run only when
:func:`uses_library_size_normalization` holds. The flag ``log_transform``
means one thing everywhere: ``log1p`` of the configured normalizer's own
output, in float64. ``renormalize_subset`` hands the normalizer each cell's
total over the selected features instead of over the whole library.
:func:`applicable_normalization_flags` says which flags a normalizer takes,
and a request for any other flag raises ``ValueError``.
:func:`default_normalization_flags` says which of them an operation's default
turns on: only those of the RNA library-size normalizers, whose scale CyteArc
knows. Every other flag defaults to False.
"""

from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING, Any, ClassVar, cast

import numpy as np
import zarr
from numpy.typing import ArrayLike, DTypeLike, NDArray
from scipy.sparse import csr_matrix, issparse

from ..matrix import ChunkedArray
from ..storage.arrays import create_numeric_array
from ..storage.layout import normed_array_spec
from ..storage.profiles import resolve_storage_profile
from ..storage.sharding import (
    plan_dense_write,
    write_dense_from_row_batches,
    write_dense_in_shard_rows,
)
from ..storage.budget import ResourceBudget
from ..storage.io_policy import StorageIoPolicy
from ..storage.layout import array_shard_rows
from ..storage.materialize import (
    _feature_summary,
    _merge_feature_summaries,
    _write_feature_summaries,
    feature_summary_bytes,
)
from ..utils.arguments import bool_argument, optional_bool_argument
from ..utils.arrays import clean_array
from ..utils.compute import controlled_compute
from ..utils.memory_budget import MemoryBudgetError, refusal_words
from ..utils.moments import ColumnMoments
from ..utils.numba import njit
from ..storage.artifacts import (
    ArtifactRef,
    artifact_group,
    callable_identity,
    require_complete_artifact,
)
from ..storage.errors import ArtifactResolutionError
from ..storage.feature_selection import validate_feature_selection
from ..storage.identity import read_dataset_fingerprint
from ..storage.selections import (
    ValidatedStoredSelection,
    validate_stored_selection_integrity,
)
from ..storage.types import as_zarr_array, as_zarr_group

if TYPE_CHECKING:
    from ..metadata.selection import NormalizationSpec
    from .base import Assay

type NormMethod = Callable[["Assay", ChunkedArray], ChunkedArray]

NORMALIZATION_PARAM_NAMES = frozenset({"log_transform", "renormalize_subset"})


@dataclass(frozen=True, slots=True)
class NormalizationSelections:
    cells: ValidatedStoredSelection
    features: ArtifactRef
    featureMask: np.ndarray


def load_normalization_selections(
    root: zarr.Group, assay: str, cells: ArtifactRef, features: ArtifactRef
) -> NormalizationSelections:
    read_dataset_fingerprint(as_zarr_group(root[assay], name=assay))
    validated_cells = validate_stored_selection_integrity(
        root,
        cells,
        kind="cell_selection",
        scope="datastore",
        assay=None,
        table_path="cellData",
    )
    validated_features = validate_feature_selection(root, assay, features)
    mask = validated_features.mask
    if validated_cells.selected_count < 1:
        raise ValueError("Normalization requires selected cells and features")
    return NormalizationSelections(validated_cells, features, mask)


def load_normalized_inputs(
    root: zarr.Group, normalized: ArtifactRef
) -> tuple[zarr.Group, NormalizationSelections]:
    """Return a normalized artifact's group and its validated selections.

    Callers have already resolved ``normalized`` as an assay-scoped
    ``normalized`` artifact.
    """
    assert normalized.assay is not None
    status = require_complete_artifact(root, normalized)
    inputs = status.inputs or {}
    current = read_dataset_fingerprint(
        as_zarr_group(root[normalized.assay], name=normalized.assay)
    )
    if inputs.get("dataset_fingerprint") != current:
        raise ValueError("Normalized data does not match the current prepared dataset")
    selections = load_normalization_selections(
        root,
        normalized.assay,
        ArtifactRef.from_dict(inputs["cell_selection"]),
        ArtifactRef.from_dict(inputs["feature_selection"]),
    )
    group = artifact_group(root, normalized)
    data = as_zarr_array(group["data"], name="data")
    shape = (selections.cells.selected_count, int(selections.featureMask.sum()))
    if data.shape != shape or data.dtype != np.dtype(np.float32):
        raise ArtifactResolutionError(
            f"Normalized {'rows' if data.shape[0] != shape[0] else 'columns'} do not match its selections",
            code="row_mismatch" if data.shape[0] != shape[0] else "column_mismatch",
            context={"assay": normalized.assay, "artifact_id": normalized.artifact_id},
        )
    return group, selections


def reject_unknown_normalization_params(
    params: dict[str, Any],
    *,
    caller: str,
) -> None:
    """Reject execution and other unknown keywords before they enter provenance."""
    for name in params:
        if name not in NORMALIZATION_PARAM_NAMES:
            raise TypeError(f"{caller}() got an unexpected keyword argument {name!r}")


def library_size_divisors(
    totals: ArrayLike,
    *,
    source: str,
    copy: bool = True,
) -> NDArray[np.float64]:
    """Return the library-size divisor of each cell from its total.

    Args:
        totals: Library total of each cell.
        source: Name of the totals, used in the error message.
        copy: Whether to copy ``totals``; False updates a float64 ``totals`` in place.

    Returns:
        A float64 array of the totals with zeros replaced by 1.

    Raises:
        ValueError: If a total is negative or not finite.
    """
    divisors = np.array(totals, dtype=np.float64, copy=copy)
    # One reduction at a time keeps a single boolean mask alive.
    if not (np.isfinite(divisors).all() and (divisors >= 0).all()):
        raise ValueError(
            f"{source} holds negative or non-finite totals of selected cells; "
            "library-size normalization requires finite non-negative counts"
        )
    divisors[divisors == 0] = 1
    return divisors


def library_size_values(
    counts: ArrayLike,
    totals: ArrayLike,
    size_factor: float,
    *,
    dtype: DTypeLike,
    log_transform: bool = False,
) -> NDArray[Any]:
    """Scale each row of counts to ``size_factor`` over its library total.

    Every step runs in ``dtype``: ``size_factor * counts / totals``, then
    ``log1p`` when ``log_transform`` is true. The result is one new array.

    Args:
        counts: Counts with one row per cell.
        totals: Nonzero library total of each row.
        size_factor: Library size that each row is scaled to.
        dtype: Floating-point dtype of the arithmetic and the result.
        log_transform: Whether to return ``log1p`` of the scaled values.

    Returns:
        Normalized values with the shape of ``counts``.
    """
    values: NDArray[Any] = np.multiply(counts, size_factor, dtype=dtype)
    values /= np.asarray(totals, dtype=dtype).reshape(-1, 1)
    if log_transform:
        np.log1p(values, out=values)
    return values


def clr_values[T: (np.ndarray, ChunkedArray)](counts: T) -> T:
    """Return the centered log-ratio of each feature over the cells.

    Each column is divided by the exponential of its mean ``log1p`` value and
    then ``log1p`` transformed, so ``counts`` must hold every cell of the
    normalization. Every step runs in float64. A ``ChunkedArray`` is reduced
    once and returned lazily.

    Args:
        counts: Counts with cells as rows and features as columns.

    Returns:
        Float64 CLR values with the shape of ``counts``.
    """
    return cast(T, ClrFit.fit(counts).apply(counts))


def term_frequencies[T: (np.ndarray, ChunkedArray)](
    counts: T,
    term_totals: ArrayLike,
) -> T:
    """Return TF-IDF term frequencies: each row of counts over its total.

    Args:
        counts: Counts with documents (cells) as rows.
        term_totals: Nonzero term-frequency denominator of each row.

    Returns:
        Float64 term frequencies with the shape of ``counts``.
    """
    frequencies: Any = counts / np.asarray(term_totals, dtype=np.float64).reshape(-1, 1)
    return cast(T, frequencies)


def inverse_document_frequency(
    n_docs: int,
    document_frequency: ArrayLike,
) -> NDArray[np.float64]:
    """Return the TF-IDF weight ``log2(1 + n_docs / (df + 1))`` of each feature.

    Args:
        n_docs: Number of documents (cells) the frequencies were counted over.
        document_frequency: Number of those documents in which each feature
            occurs.

    Returns:
        The float64 inverse document frequency of each feature.
    """
    frequency = np.asarray(document_frequency, dtype=np.float64)
    return np.log2(1 + (n_docs / (frequency + 1)))


def tfidf_values[T: (np.ndarray, ChunkedArray)](
    counts: T,
    term_totals: ArrayLike,
    idf: ArrayLike,
) -> T:
    """Return TF-IDF values: term frequencies weighted by feature IDF.

    Args:
        counts: Counts with documents (cells) as rows and features as columns.
        term_totals: Nonzero term-frequency denominator of each row.
        idf: Inverse document frequency of each column, as returned by
            ``inverse_document_frequency``.

    Returns:
        TF-IDF values with the shape of ``counts``.
    """
    weights = np.asarray(idf).reshape(1, -1)
    values: Any = term_frequencies(counts, term_totals) * weights
    return cast(T, values)


# Each fit below holds what a built-in normalizer takes from the cells it
# normalizes, and its ``apply`` normalizes rows of counts with it: lazily for
# a ChunkedArray, at once for an array. ``normed`` fits and applies them, and
# doublet scoring and mapping apply them to rows that are not stored cells,
# through ``normalize_rows``. ``held_values`` counts the float64 arrays of a
# block's shape that normalizing a block holds at once, and ``columns`` gives
# the fit of a subset of its features, for rows that hold only those.


@dataclass(frozen=True, slots=True)
class LibrarySizeFit:
    """How ``norm_lib_size`` and ``norm_lib_size_log`` normalize rows of counts.

    Nothing is fitted from the cells: each row is scaled to ``size_factor``
    over its nonzero total, and ``log`` takes ``log1p`` of the result.
    """

    size_factor: float
    log: bool
    held_values: ClassVar[int] = 1

    def columns(self, indices: NDArray[np.integer]) -> "LibrarySizeFit":
        return self

    def apply(self, counts: Any, totals: ArrayLike) -> Any:
        scale = partial(
            library_size_values,
            size_factor=self.size_factor,
            dtype=np.float64,
            log_transform=self.log,
        )
        if isinstance(counts, ChunkedArray):
            return counts._binary(scale, np.reshape(totals, (-1, 1)), "left")
        return scale(counts, totals)

    def denominators(self, totals: NDArray[np.float64], source: str) -> Any:
        return library_size_divisors(totals, source=source)


@dataclass(frozen=True, slots=True, eq=False)
class ClrFit:
    """The scale that ``norm_clr`` fits for each feature over its cells.

    The scale is the exponential of the feature's mean ``log1p`` count, and a
    row's values are the ``log1p`` of its counts over the scales.
    """

    scales: NDArray[np.float64]
    held_values: ClassVar[int] = 3
    # The array in which a mapping reference saves the scales.
    array_name: ClassVar[str] = "clr_feature_scales"

    def columns(self, indices: NDArray[np.integer]) -> "ClrFit":
        return ClrFit(self.scales[indices])

    @classmethod
    def fit(cls, counts: Any) -> "ClrFit":
        """Return the scales of ``counts``, which hold every normalized cell."""
        scale = np.exp(np.log1p(counts, dtype=np.float64).sum(axis=0) / len(counts))
        return cls(np.asarray(scale, dtype=np.float64))

    def apply(self, counts: Any, totals: ArrayLike | None = None) -> Any:
        # A ufunc of a ChunkedArray stays lazy, though NumPy types it as an array.
        return np.log1p(counts / self.scales.reshape(1, -1))

    def denominators(self, totals: NDArray[np.float64], source: str) -> Any:
        return totals


@dataclass(frozen=True, slots=True, eq=False)
class TfIdfFit:
    """The inverse document frequency that ``norm_tf_idf`` fits for each feature.

    A row's values are its counts over its nonzero term total, times the IDF.
    Sparse rows stay sparse.
    """

    idf: NDArray[np.float64]
    held_values: ClassVar[int] = 2

    def columns(self, indices: NDArray[np.integer]) -> "TfIdfFit":
        return TfIdfFit(self.idf[indices])

    def apply(self, counts: Any, totals: ArrayLike) -> Any:
        if issparse(counts):
            values = csr_matrix(counts, dtype=np.float64, copy=True)
            values.data /= np.repeat(
                np.asarray(totals, dtype=np.float64).ravel(), np.diff(values.indptr)
            )
            values.data *= self.idf[values.indices]
            return values
        return tfidf_values(counts, totals, self.idf)

    def denominators(self, totals: NDArray[np.float64], source: str) -> Any:
        divisors = np.array(totals, dtype=np.float64)
        divisors[divisors == 0] = 1
        return divisors


@dataclass(frozen=True, slots=True)
class PassthroughFit:
    """How ``norm_dummy`` normalizes rows: their values, with ``log1p`` with ``log``."""

    log: bool
    held_values: ClassVar[int] = 1

    def columns(self, indices: NDArray[np.integer]) -> "PassthroughFit":
        return self

    def apply(self, counts: Any, totals: ArrayLike | None = None) -> Any:
        return np.log1p(counts, dtype=np.float64) if self.log else counts

    def denominators(self, totals: NDArray[np.float64], source: str) -> Any:
        return totals


def feature_scaling_statistics(
    data_group: zarr.Group,
    normalized_data: ChunkedArray,
    *,
    nthreads: int,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return the mean and scale by which PCA standardizes each normalized feature.

    The scale is the population standard deviation, 1 where it is 0 or not
    finite, and a mean that is not finite is 0. A normalized artifact stores
    each feature's sum and its sum of squared deviations from the mean
    (``feature_sum`` and ``feature_m2``), which give both without reading
    the data. If ``feature_m2`` is absent, statistics are streamed from the
    normalized data. A variance computed from ``feature_squared_sum`` loses
    precision.
    """
    if "feature_sum" in data_group and "feature_m2" in data_group:
        moments = ColumnMoments(
            int(normalized_data.shape[0]),
            np.asarray(
                as_zarr_array(data_group["feature_sum"], name="feature_sum")[:],
                dtype=np.float64,
            ),
            np.asarray(
                as_zarr_array(data_group["feature_m2"], name="feature_m2")[:],
                dtype=np.float64,
            ),
        )
        mean, deviation = moments.mean, np.sqrt(moments.variance())
    else:
        mean, deviation = normalized_data.mean_and_std(
            nthreads=nthreads,
            msg="Calculating normalization statistics",
        )
    return clean_array(mean), clean_array(deviation, 1)


def stream_document_frequency(
    counts: ChunkedArray,
    *,
    memory_bytes: int,
    nthreads: int,
    msg: str,
    operation: str,
    resident_bytes: int = 0,
    row_mask: np.ndarray | None = None,
    term_totals: np.ndarray | None = None,
) -> tuple[NDArray[np.int64], NDArray[np.float64] | None]:
    """Count the rows in which each column of ``counts`` is nonzero.

    This is the TF-IDF document frequency, counted in one pass over row
    blocks. ``row_mask`` counts only the rows it selects. With
    ``term_totals``, one denominator per counted row, the pass also sums each
    column's term frequencies. Blocks hold at most the rows of one block of
    ``counts`` and fewer when the pass would exceed ``memory_bytes`` beside
    the ``resident_bytes`` that the caller keeps.

    Args:
        counts: Counts with documents (cells) as rows, at least one of them.
        memory_bytes: Memory limit of the operation.
        nthreads: Threads that read row blocks.
        msg: Progress message.
        operation: Name of the operation in errors.
        resident_bytes: Bytes that the caller keeps during the pass.
        row_mask: Optional boolean mask of the rows to count.
        term_totals: Optional term-frequency denominators of the counted rows.

    Returns:
        The document frequency of each column and, with ``term_totals``, the
        summed term frequency of each column.

    Raises:
        MemoryError: If retained arrays and the smallest one-row block, including
            read and reduction buffers, exceed the budget, or an allocation fails.
    """
    _, n_columns = counts.shape
    document_frequency = np.zeros(n_columns, dtype=np.int64)
    term_frequency_sum = (
        None if term_totals is None else np.zeros(n_columns, dtype=np.float64)
    )
    column_bytes = n_columns * np.dtype(np.float64).itemsize
    # The running counts and one column reduction per block stay resident.
    static_bytes = int(resident_bytes) + document_frequency.nbytes + column_bytes
    # count_nonzero holds a boolean copy while reducing non-boolean counts.
    reduction_bytes_per_row = n_columns * np.dtype(np.bool_).itemsize
    scratch_bytes_per_row = 0
    if row_mask is not None:
        static_bytes += row_mask.nbytes
        # Each block's selected rows are copied.
        scratch_bytes_per_row += n_columns * counts.dtype.itemsize
    if term_totals is not None and term_frequency_sum is not None:
        static_bytes += term_totals.nbytes + term_frequency_sum.nbytes + column_bytes
        # Each block's term frequencies are computed in float64.
        reduction_bytes_per_row = max(reduction_bytes_per_row, column_bytes)
    scratch_bytes_per_row += reduction_bytes_per_row
    row_offset = 0
    try:
        for block in counts._stream_blocks(
            nthreads=nthreads,
            msg=msg,
            prefetch=1,
            row_mask=row_mask,
            resident_bytes=static_bytes,
            memory_bytes=memory_bytes,
            scratch_bytes_per_row=scratch_bytes_per_row,
        ):
            row_stop = row_offset + block.shape[0]
            document_frequency += np.count_nonzero(block, axis=0)
            if term_totals is not None and term_frequency_sum is not None:
                term_frequency_sum += term_frequencies(
                    block, term_totals[row_offset:row_stop]
                ).sum(axis=0)
            row_offset = row_stop
            # Release the block before the stream reads the next one.
            del block
    except MemoryBudgetError as exc:
        raise MemoryBudgetError(
            f"{operation} could not allocate the required memory. Its budget must "
            "cover retained arrays and the smallest one-row block, including "
            f"read and reduction buffers. It needs at least {exc.needed_bytes} "
            "bytes.",
            needed_bytes=exc.needed_bytes,
            budget_bytes=exc.budget_bytes,
            item=exc.item,
        ) from exc
    return document_frequency, term_frequency_sum


def _library_size_scaled(
    assay: "Assay", counts: ChunkedArray, *, log_transform: bool = False
) -> ChunkedArray:
    """Scale each cell's counts by the size factor over its total in float64.

    With ``log_transform``, the same operation then takes ``log1p`` of the
    scaled values in place.

    Raises:
        ValueError: If ``assay`` hands no size factor or no cell totals, as
            every assay but an RNA assay does. The message names the assay's
            own default normalizer.
    """
    size_factor = getattr(assay, "sf", None)
    cell_totals = getattr(assay, "scalar", None)
    if size_factor is None or cell_totals is None:
        default = assay._default_normalizer().__name__
        others = " or ".join(
            name for name in ("norm_clr", "norm_dummy") if name != default
        )
        raise ValueError(
            "norm_lib_size and norm_lib_size_log need each cell's total and a "
            "size factor, which only an RNA assay provides, but "
            f"{type(assay).__name__} {getattr(assay, 'name', '')!r} did not "
            f"provide them; normalize it with {default}, its default, or with "
            f"{others}"
        )
    fit = LibrarySizeFit(size_factor, log_transform)
    return cast(ChunkedArray, fit.apply(counts, cell_totals.reshape(-1, 1)))


def norm_dummy(_: "Assay", counts: ChunkedArray) -> ChunkedArray:
    """A dummy normalizer. Doesn't perform any normalization. This is useful
    when the 'raw data' is already normalized.

    Args:
        _:
        counts: A chunked array with 'raw' counts data

    Returns: A chunked array
    """
    return counts


def norm_lib_size(assay: "Assay", counts: ChunkedArray) -> ChunkedArray:
    """Performs library size normalization on the data. This is the default
    method for RNA assays.

    Args:
        assay: An instance of the assay object
        counts: A chunked array with raw counts data

    Returns:  A chunked array (delayed matrix) containing normalized data.
    """
    return _library_size_scaled(assay, counts)


def normalize_counts(
    assay: "Assay", counts: ChunkedArray, *, log_transform: bool
) -> ChunkedArray:
    """Return ``assay.normMethod`` of ``counts``, and its ``log1p`` with ``log_transform``.

    The logarithm is taken in float64 for every value dtype, since NumPy logs
    uint8 in float16 and uint16 in float32. Library-size scaling takes it in
    place inside its own operation, so a block of its values holds one float64
    array instead of two and gets the same values.
    """
    if log_transform and assay.normMethod is norm_lib_size:
        return _library_size_scaled(assay, counts, log_transform=True)
    values = assay.normMethod(assay, counts)
    if log_transform:
        values = cast(ChunkedArray, np.log1p(values, dtype=np.float64))
    return values


def uses_library_size_normalization(assay: "Assay") -> bool:
    """Return whether ``assay`` normalizes with ``norm_lib_size`` and a size factor.

    Args:
        assay: Assay to check.

    Returns:
        True if it does, otherwise False.
    """
    return assay.normMethod is norm_lib_size and getattr(assay, "sf", None) is not None


def lib_size_feature_stream_eligible(
    assay: "Assay",
    *,
    renormalize_subset: bool = False,
) -> bool:
    """True when column-wise lib-size streaming matches ``normed`` semantics."""
    return uses_library_size_normalization(assay) and not renormalize_subset


def norm_lib_size_log(assay: "Assay", counts: ChunkedArray) -> ChunkedArray:
    """Performs library size normalization and then transforms the values into
    log scale.

    Args:
        assay: An instance of the assay object
        counts: A chunked array with raw counts data

    Returns: A chunked array (delayed matrix) containing normalized data.
    """
    return cast(ChunkedArray, np.log1p(_library_size_scaled(assay, counts)))


def norm_clr(_: "Assay", counts: ChunkedArray) -> ChunkedArray:
    """Performs centered log-ratio normalization (ADT). This is the default
    method for ADT assays.

    Args:
        _:
        counts: A chunked array with raw counts data

    Returns: A chunked array (delayed matrix) containing normalized data.
    """
    return clr_values(counts)


norm_clr.artifact_identity = "cytearc.assay.norm_clr:feature-axis"  # type: ignore[attr-defined]


def norm_tf_idf(assay: "Assay", counts: ChunkedArray) -> ChunkedArray:
    """Performs TF-IDF normalization This is the default method for ATAC
    assays.

    Args:
        assay: An instance of the assay object
        counts: A chunked array with raw counts data

    Returns: A chunked array (delayed matrix) containing normalized data.
    """
    assert (
        assay.n_term_per_doc is not None
        and assay.n_docs is not None
        and assay.n_docs_per_term is not None
    )
    fit = TfIdfFit(inverse_document_frequency(assay.n_docs, assay.n_docs_per_term))
    return cast(ChunkedArray, fit.apply(counts, assay.n_term_per_doc))


norm_tf_idf.artifact_identity = (  # type: ignore[attr-defined]
    "cytearc.assay.norm_tf_idf:selected-cell-df:total-count-tf"
)


@njit(cache=True, nogil=True, error_model="numpy")
def _write_pearson_residuals(
    counts: np.ndarray,
    totals: np.ndarray,
    fractions: np.ndarray,
    theta: float,
    clip: float,
    out: np.ndarray,
) -> None:
    """Write the clipped Pearson residuals of counts of any dtype into ``out``.

    Each residual is computed alone in float64, so a block holds no array of
    its expected counts beside ``out``. An expected count of 0, of a cell or a
    feature without counts, gives 0.
    """
    for row in range(counts.shape[0]):
        for column in range(counts.shape[1]):
            expected = totals[row] * fractions[column]
            residual = 0.0
            if expected > 0.0:
                residual = (np.float64(counts[row, column]) - expected) / np.sqrt(
                    expected + expected * expected / theta
                )
                residual = min(max(residual, -clip), clip)
            out[row, column] = residual


def _pearson_residual_block(
    counts: np.ndarray,
    totals: np.ndarray,
    fractions: np.ndarray,
    *,
    theta: float,
    clip: float,
) -> NDArray[np.float64]:
    """Return the clipped Pearson residuals of one block of cells in float64."""
    n_cells, n_features = counts.shape
    residuals: NDArray[np.float64] = np.empty(counts.shape, dtype=np.float64)
    _write_pearson_residuals(
        counts,
        # The kernel checks no bounds. Reshaping refuses totals or fractions of
        # other cells or features than the block's.
        np.asarray(totals, dtype=np.float64).reshape(n_cells),
        fractions.reshape(n_features),
        theta,
        clip,
        residuals,
    )
    return residuals


@dataclass(frozen=True, slots=True, eq=False)
class PearsonResidualFit:
    """What a ``PearsonResidualNormalizer`` fits over the cells it normalizes.

    ``fractions`` holds each feature's share of their counts, its sum over
    the cells divided by the sum of their totals; ``clip`` is the largest
    absolute residual. A row's residuals take its true total, so a row
    without counts expects none and its residuals are 0.
    """

    fractions: NDArray[np.float64]
    theta: float
    clip: float
    held_values: ClassVar[int] = 1
    # The array in which a mapping reference saves the fractions.
    array_name: ClassVar[str] = "pearson_feature_fractions"

    def columns(self, indices: NDArray[np.integer]) -> "PearsonResidualFit":
        return PearsonResidualFit(self.fractions[indices], self.theta, self.clip)

    def apply(self, counts: Any, totals: ArrayLike) -> Any:
        residuals = partial(_pearson_residual_block, theta=self.theta, clip=self.clip)
        if isinstance(counts, ChunkedArray):
            return counts._with_row_and_column_values(residuals, totals, self.fractions)
        return residuals(np.asarray(counts), np.asarray(totals), self.fractions)

    def denominators(self, totals: NDArray[np.float64], source: str) -> Any:
        # The check refuses negative and non-finite totals; zeros stay.
        library_size_divisors(totals, source=source)
        return totals


class PearsonResidualNormalizer:
    """Analytic Pearson residuals of RNA counts, a normalizer for ``normMethod``.

    The residuals are those of Lause, Berens and Kobak (2021), Genome Biology
    22:258, which scanpy's ``normalize_pearson_residuals`` computes. The
    expected count of a feature in a cell is ``mu = n_c * p_g``: the cell's
    total, which ``normed`` hands the normalizer in ``assay.scalar``, times
    the feature's share of the counts of the normalized cells, its sum over
    them divided by the sum of their totals. The residual
    ``(x - mu) / sqrt(mu + mu**2 / theta)`` is clipped to ``[-clip, clip]``,
    ``sqrt(n)`` over ``n`` normalized cells by default, and is 0 where
    ``mu`` is 0. By default the totals are over every feature, so the
    residuals of selected features are those of the full matrix;
    ``renormalize_subset=True`` takes the totals over the selected features,
    as scanpy's ``recipe_pearson_residuals`` does after subsetting to highly
    variable genes. Residuals are already standardized, so they are never
    log transformed, and PCA should not rescale them
    (``reduction.pca(normalized, feat_scaling=False)``).

    Use ``cytearc.assay.norm_pearson_residuals`` for ``theta=100`` and the
    default clip, or construct one with other values.

    Args:
        theta: The negative binomial overdispersion, greater than 0.
        clip: The largest absolute residual, at least 0, or None for the
            square root of the number of normalized cells.
    """

    def __init__(self, theta: float = 100.0, clip: float | None = None) -> None:
        from ..utils.arguments import float_argument

        self.theta = float_argument(theta, "theta")
        if self.theta <= 0:
            raise ValueError("theta must be greater than 0")
        self.clip = None if clip is None else float_argument(clip, "clip")
        if self.clip is not None and self.clip < 0:
            raise ValueError("clip must be at least 0")
        clip_identity = "sqrt-n" if self.clip is None else repr(self.clip)
        self.artifact_identity = (
            f"cytearc.assay.pearson_residuals:theta={self.theta!r}:clip={clip_identity}"
        )

    def __repr__(self) -> str:
        return f"PearsonResidualNormalizer(theta={self.theta!r}, clip={self.clip!r})"

    @classmethod
    def from_identity(cls, identity: str) -> "PearsonResidualNormalizer | None":
        """Return the normalizer that provenance records as ``identity``, or None."""
        prefix = "cytearc.assay.pearson_residuals:theta="
        theta, found, clip = identity.removeprefix(prefix).partition(":clip=")
        if not identity.startswith(prefix) or not found:
            return None
        try:
            normalizer = cls(float(theta), None if clip == "sqrt-n" else float(clip))
        except ValueError:
            return None
        return normalizer if normalizer.artifact_identity == identity else None

    def fit(
        self,
        counts: Any,
        totals: ArrayLike,
        *,
        nthreads: int | None = None,
        name: str = "",
    ) -> PearsonResidualFit:
        """Fit each feature's share of the counts of ``counts``, every normalized cell.

        ``totals`` holds each cell's total.
        """
        cell_totals = np.asarray(totals, dtype=np.float64)
        n_cells = len(counts)
        if isinstance(counts, ChunkedArray):
            feature_totals = np.asarray(
                counts.sum(axis=0, dtype=np.float64).compute(
                    nthreads=nthreads,
                    msg=f"({name}) Summing features for Pearson residuals",
                ),
                dtype=np.float64,
            )
        else:
            feature_totals = np.asarray(counts, dtype=np.float64).sum(axis=0)
        grand_total = float(cell_totals.sum())
        fractions = (
            feature_totals / grand_total
            if grand_total > 0
            else np.zeros_like(feature_totals)
        )
        return PearsonResidualFit(
            fractions,
            self.theta,
            float(np.sqrt(n_cells)) if self.clip is None else self.clip,
        )

    def __call__(self, assay: "Assay", counts: ChunkedArray) -> ChunkedArray:
        totals = getattr(assay, "scalar", None)
        if totals is None:
            raise ValueError(
                "Pearson residuals need each cell's total, which only an RNA "
                "assay's normed provides"
            )
        cell_totals = np.asarray(totals, dtype=np.float64)
        fit = self.fit(
            counts,
            cell_totals,
            nthreads=getattr(assay, "nthreads", None),
            name=getattr(assay, "name", ""),
        )
        return cast(ChunkedArray, fit.apply(counts, cell_totals))


norm_pearson_residuals = PearsonResidualNormalizer()
"""Analytic Pearson residuals with ``theta=100``, clipped at ``sqrt(n)``."""


type NormalizationFit = (
    LibrarySizeFit | PearsonResidualFit | ClrFit | TfIdfFit | PassthroughFit
)


def builtin_normalizer(identity: Mapping[str, Any]) -> NormMethod | None:
    """Return the built-in normalizer that provenance records as ``identity``.

    Each built-in normalizer gives itself, and a ``PearsonResidualNormalizer``
    with other options is built again from its identity. Custom normalizers
    give None.
    """
    recorded = {key: value for key, value in identity.items() if key != "external_hook"}
    builtins = (
        norm_lib_size,
        norm_lib_size_log,
        norm_pearson_residuals,
        norm_clr,
        norm_tf_idf,
        norm_dummy,
    )
    for normalizer in builtins:
        if recorded == callable_identity(normalizer):
            return normalizer
    text = recorded.get("identity")
    if set(recorded) == {"identity"} and isinstance(text, str):
        return PearsonResidualNormalizer.from_identity(text)
    return None


def fit_normalization(
    normalizer: NormMethod,
    counts: Any,
    totals: NDArray[np.float64],
    *,
    nthreads: int | None = None,
    name: str = "",
    source: str = "Cell totals",
) -> PearsonResidualFit | ClrFit | None:
    """Fit what an RNA normalizer takes from the counts of the cells it normalizes.

    Pearson residuals fit each feature's share of the counts, of the cells'
    ``totals``, which ``source`` names in errors, and CLR each feature's
    scale. Every other normalizer fits nothing from the counts and gives
    None: library size takes its recorded size factor, and TF-IDF takes
    document frequencies that an ATAC assay counts.

    Raises:
        ValueError: If Pearson residuals get a negative or non-finite total.
    """
    if normalizer is norm_clr:
        return ClrFit.fit(counts)
    if isinstance(normalizer, PearsonResidualNormalizer):
        library_size_divisors(totals, source=source)
        return normalizer.fit(counts, totals, nthreads=nthreads, name=name)
    return None


def normalize_rows(
    fit: NormalizationFit,
    counts: Any,
    totals: ArrayLike | None,
    *,
    source: str,
) -> Any:
    """Normalize rows of counts that are not stored cells as ``fit``'s cells were.

    Args:
        fit: The fit of the cells' normalizer.
        counts: Dense or CSR counts of the selected features, one row each.
        totals: Each row's total over every feature, or None for its total
            over the columns of ``counts``, as ``renormalize_subset`` takes.
        source: Name of the totals, used in errors.

    Returns:
        The normalized rows: float64, or CSR rows for TF-IDF of CSR counts.

    Raises:
        ValueError: If ``totals`` does not hold one value per row, or holds a
            negative or non-finite total that library size or Pearson
            residuals would read.
    """
    if totals is None:
        totals = np.asarray(counts.sum(axis=1, dtype=np.float64)).ravel()
    elif np.shape(totals) != (counts.shape[0],):
        raise ValueError("Normalization totals must hold one value per row of counts")
    return fit.apply(
        counts, fit.denominators(np.asarray(totals, dtype=np.float64), source)
    )


_LOG_TRANSFORM = "log_transform"
_RENORMALIZE_SUBSET = "renormalize_subset"


def require_counts_for(assay: "Assay", method: NormMethod) -> None:
    """Refuse a normalizer that needs counts for an assay of normalized values.

    Library-size, TF-IDF, and pass-through normalizers divide each cell by its
    own total or pass the values through, so they give the counts' values for
    values scaled per cell. CLR and Pearson residuals do not.

    Raises:
        TypeError: If ``method`` is CLR or Pearson residuals and ``assay``
            holds values normalized before import.
    """
    if method is norm_clr:
        assay.require_counts(
            "CLR normalization",
            "it divides each feature by its geometric mean across cells",
            "Normalize with norm_lib_size",
        )
    elif isinstance(method, PearsonResidualNormalizer):
        assay.require_counts(
            "Pearson residuals",
            "they compare each count with a negative binomial expectation",
            "Normalize with norm_lib_size",
        )


def applicable_normalization_flags(assay: "Assay") -> frozenset[str]:
    """Return the normalization flags that ``assay.normed`` can apply.

    Args:
        assay: Assay whose configured ``normMethod`` is checked.

    Returns:
        The applicable names out of ``log_transform`` and ``renormalize_subset``.
    """
    return assay._normalization_flags()


def default_normalization_flags(assay: "Assay") -> frozenset[str]:
    """Return the flags that an operation's default turns on for ``assay``.

    Args:
        assay: Assay whose configured ``normMethod`` is checked.

    Returns:
        The applicable flags for library-size normalizers, otherwise an empty set.
    """
    method = assay.normMethod
    if method is norm_lib_size or method is norm_lib_size_log:
        return applicable_normalization_flags(assay)
    return frozenset()


def _inapplicable_flag_message(assay: "Assay", name: str) -> str:
    method = assay.normMethod
    method_name = getattr(method, "__name__", type(method).__name__)
    if name == _LOG_TRANSFORM:
        reason = (
            "log_transform takes log1p of values that are not logarithms, those "
            "of norm_lib_size, norm_dummy, and custom normalizers, and ATAC "
            "values are never log transformed"
        )
    else:
        reason = (
            "renormalize_subset hands totals over the selected features only to "
            "RNA library-size and custom normalizers and to ATAC TF-IDF and "
            "custom normalizers"
        )
    return (
        f"{type(assay).__name__} {getattr(assay, 'name', '')!r} normalizes with "
        f"{method_name}, which does not support {name}=True: {reason}. "
        f"Pass {name}=False."
    )


def check_normalization_flags(
    assay: "Assay",
    *,
    log_transform: object,
    renormalize_subset: object,
) -> tuple[bool, bool]:
    """Validate the flags requested for ``assay.normed`` and return them as bools."""
    flags = {
        _LOG_TRANSFORM: bool_argument(log_transform, _LOG_TRANSFORM),
        _RENORMALIZE_SUBSET: bool_argument(renormalize_subset, _RENORMALIZE_SUBSET),
    }
    requested = [name for name, value in flags.items() if value]
    if requested:
        applicable = applicable_normalization_flags(assay)
        for name in requested:
            if name not in applicable:
                raise ValueError(_inapplicable_flag_message(assay, name))
    return flags[_LOG_TRANSFORM], flags[_RENORMALIZE_SUBSET]


def normalization_settings(
    *, log_transform: object, renormalize_subset: object
) -> tuple[bool | None, bool | None]:
    """Check the flags of ``features.normalize``, each a boolean or None.

    ``features.normalize`` and the normalization stage of a pipeline recipe
    check their settings with this function, so a recipe refuses a setting
    before its run starts, with the message that ``features.normalize``
    gives. None leaves a flag to the normalizer's default; whether the
    normalizer applies a flag is checked when the values are normalized.

    Raises:
        TypeError: If a flag is neither a boolean nor None.
    """
    return (
        optional_bool_argument(log_transform, "log_transform"),
        optional_bool_argument(renormalize_subset, "renormalize_subset"),
    )


def resolve_normalization_params(
    assay: "Assay",
    params: Mapping[str, Any],
    *,
    caller: str,
    default: bool = False,
) -> dict[str, bool]:
    """Return the validated ``log_transform`` and ``renormalize_subset`` flags.

    An omitted or None flag is ``default`` if it is in
    ``default_normalization_flags(assay)``, and False otherwise.
    """
    reject_unknown_normalization_params(dict(params), caller=caller)
    requested = {
        name: (
            default and name in default_normalization_flags(assay)
            if params.get(name) is None
            else params[name]
        )
        for name in (_LOG_TRANSFORM, _RENORMALIZE_SUBSET)
    }
    log_transform, renormalize_subset = check_normalization_flags(
        assay,
        log_transform=requested[_LOG_TRANSFORM],
        renormalize_subset=requested[_RENORMALIZE_SUBSET],
    )
    return {
        _LOG_TRANSFORM: log_transform,
        _RENORMALIZE_SUBSET: renormalize_subset,
    }


# The built-in ``normed`` functions and the normalizers each applies per cell.
_PER_CELL_NORMED: dict[Callable[..., Any], tuple[NormMethod, ...]] = {}


def normalizes_per_cell[F: Callable[..., Any]](
    *normalizers: NormMethod,
) -> Callable[[F], F]:
    """Mark a built-in ``normed`` that applies ``normalizers`` to each cell alone.

    With those normalizers, the values of a cell do not depend on the other
    selected cells. Only the marked function is listed: an override of
    ``normed`` is another function, and nothing is assumed about its values.
    """

    def mark(normed: F) -> F:
        _PER_CELL_NORMED[normed] = normalizers
        return normed

    return mark


def normalization_is_cell_local(
    assay: "Assay", normalization: "NormalizationSpec"
) -> bool:
    """Return whether each cell's values depend on that cell's counts alone.

    Raw counts always do. Normalized values do when the assay's ``normed`` is
    a built-in one marked with ``normalizes_per_cell`` for the configured
    normalizer: ``norm_dummy``, and for RNA the library-size normalizers,
    which scale each cell by its own prepared total. Then reading fewer cells
    gives the values that ``normed`` gives them among all the cells. A
    ``normed`` that a subclass or an instance replaces is never cell-local
    here.

    Args:
        assay: Assay whose configured normalizer and ``normed`` are checked.
        normalization: Requested value source and transform.

    Returns:
        True if the values of a cell do not depend on the other selected cells.

    Raises:
        ValueError: If ``normed`` would reject the requested ``log1p``, or a
            library-size normalizer has no size factor.
    """
    if normalization.source == "raw":
        return True
    normed = getattr(assay.normed, "__func__", None)
    normalizers = () if normed is None else _PER_CELL_NORMED.get(normed, ())
    method = getattr(assay, "normMethod", None)
    if not any(method is normalizer for normalizer in normalizers):
        return False
    # The same checks that ``normed`` makes before it reads any value.
    check_normalization_flags(
        assay,
        log_transform=normalization.transform == "log1p",
        renormalize_subset=False,
    )
    if method is not norm_dummy and getattr(assay, "sf", None) is None:
        raise ValueError(
            "RNA library-size normalization requires a size factor (sf), got None"
        )
    return True


def feature_values(
    assay: Any,
    physical_indices: np.ndarray,
    cell_idx: np.ndarray,
    normalization: "NormalizationSpec",
) -> Any:
    """Return the lazy raw or normalized values of features over cells.

    The result is the chunked array that :func:`feature_value_blocks`
    streams, cells x features in the order of ``cell_idx`` and
    ``physical_indices``; nothing is read until it is streamed.
    """
    if normalization.source == "raw":
        return assay.rawData[:, physical_indices][cell_idx, :]
    # ``normed`` applies log1p under the normalizer's rule, so values that are
    # already logarithms, such as CLR, are never logged twice.
    return assay.normed(
        cell_idx=cell_idx,
        feat_idx=physical_indices,
        log_transform=normalization.transform == "log1p",
    )


def streamed_block_rows(values: Any) -> int:
    """Return the most rows that one streamed block of ``values`` holds.

    Args:
        values: A chunked array, or an in-memory matrix streamed as one block.

    Returns:
        The rows of one block, at least 1.
    """
    chunks = getattr(values, "chunksize", None)
    if chunks is not None:
        return max(1, int(chunks[0]))
    return max(1, len(values))


def _value_blocks(
    values: Any,
    nthreads: int,
    resident_bytes: int,
    scratch_bytes_per_row: int,
    memory_bytes: int | None = None,
) -> Iterable[Any]:
    """Stream ``values`` in row blocks, or yield an in-memory matrix whole.

    The rows of the counts beneath ``values`` may come from their stored
    transpose, ``countsT``, when that touches fewer chunk bytes. With
    ``memory_bytes``, the blocks shrink to fit that budget.
    """
    if isinstance(values, np.ndarray):
        return (values,)
    blocks: Iterable[Any] = values._stream_blocks(
        nthreads=nthreads,
        msg=None,
        prefetch=None,
        row_mask=None,
        resident_bytes=resident_bytes,
        memory_bytes=memory_bytes,
        scratch_bytes_per_row=scratch_bytes_per_row,
        allow_transposed=True,
    )
    return blocks


def feature_value_blocks(
    assay: Any,
    physical_indices: np.ndarray,
    cell_idx: np.ndarray,
    normalization: "NormalizationSpec",
    *,
    nthreads: int,
    resident_bytes: int,
    scratch_bytes_per_row: int,
    memory_bytes: int | None = None,
) -> tuple[int, Iterable[np.ndarray]]:
    """Stream the raw or normalized values of features over cells in row blocks.

    The counts of sorted unique cells are read feature-major from ``countsT``
    when that touches fewer chunk bytes and fits the budget, and otherwise
    from ``counts``. The assay's ``normed`` transforms either in the same row
    blocks, so both give the same values.

    Args:
        assay: Assay that holds the features.
        physical_indices: Physical feature indices, in output column order.
        cell_idx: Cell indices, in output row order.
        normalization: Requested value source and transform.
        nthreads: Workers that the reads may use.
        resident_bytes: Bytes the caller holds while the blocks stream.
        scratch_bytes_per_row: Bytes per row the caller creates from a block.
        memory_bytes: A memory budget that the blocks shrink to fit beside
            ``resident_bytes``, for a caller whose results do not depend on
            the blocks; ``stream_bytes`` of :func:`feature_values` gives the
            bytes of whole blocks of the stored chunk rows. None keeps whole
            blocks.

    Returns:
        The most rows of one block, and the blocks in cell order.
    """
    values = feature_values(
        assay, np.asarray(physical_indices), np.asarray(cell_idx), normalization
    )
    return streamed_block_rows(values), _value_blocks(
        values, nthreads, resident_bytes, scratch_bytes_per_row, memory_bytes
    )


def _feature_group_positions(
    feature_groups: Sequence[np.ndarray],
) -> tuple[np.ndarray, list[np.ndarray]]:
    """Return the sorted union of the groups and each group's union positions."""
    groups = [np.asarray(group, dtype=np.int64) for group in feature_groups]
    if not groups or any(group.ndim != 1 or group.size == 0 for group in groups):
        raise ValueError("Feature groups must be non-empty one-dimensional indices")
    union = np.unique(np.concatenate(groups))
    return union, [np.searchsorted(union, group) for group in groups]


def iter_feature_group_means(
    assay: "Assay",
    cell_idx: np.ndarray,
    feature_groups: Sequence[np.ndarray],
    *,
    block_rows: int | None = None,
) -> Iterator[np.ndarray]:
    """Yield the per-cell mean normalized value of each feature group.

    The assay normalization is fitted once over all of ``cell_idx``, for
    example ATAC document frequency or ADT CLR geometric means, and is then
    applied to row blocks. Values therefore do not depend on the block size.
    Each block reads the union of the group features once.

    Args:
        assay: Assay whose ``normed`` defines the normalization.
        cell_idx: Ordered cells to normalize and summarize.
        feature_groups: Feature indices of each group.
        block_rows: Optional rows per block. Defaults to the block size of the
            assay's normalized matrix.

    Yields:
        Arrays with one row per cell, in ``cell_idx`` order, and one column
        per feature group.
    """
    union, positions = _feature_group_positions(feature_groups)
    cell_idx = np.asarray(cell_idx, dtype=np.int64)
    if cell_idx.size == 0:
        return
    normalized = assay.normed(cell_idx=cell_idx, feat_idx=union)
    if block_rows is not None:
        normalized = normalized._with_block_size(max(1, int(block_rows)))
    for block in normalized.stream_blocks(
        nthreads=assay.nthreads,
        msg=f"({assay.name}) Averaging feature groups",
    ):
        values = np.asarray(block, dtype=np.float64)
        means = np.column_stack(
            [values[:, position].mean(axis=1) for position in positions]
        )
        # The generator is suspended while its consumer writes, so release the
        # blocks before yielding.
        del block, values
        yield means


def _feature_subset_source(assay: "Assay") -> str:
    """Name the totals of a subset renormalization in errors."""
    return f"The feature subset of {assay.name}"


@njit(cache=True, nogil=True)
def _normalize_rows(
    block: np.ndarray,
    row_sum: np.ndarray,
    scale: float,
    log_transform: bool,
    out: np.ndarray,
) -> None:
    """Write library-size normalized counts of any dtype into ``out``.

    Each value is computed in float64, as ``library_size_values`` computes
    it, and rounded once to the dtype of ``out``. Zero counts stay zero, so
    the transform runs only on detected values.
    """
    for row in range(block.shape[0]):
        total = np.float64(row_sum[row])
        for column in range(block.shape[1]):
            count = block[row, column]
            if count == 0:
                out[row, column] = 0.0
            else:
                value = (scale * np.float64(count)) / total
                out[row, column] = np.log1p(value) if log_transform else value


def _normalize_count_block(
    block: np.ndarray,
    *,
    scaleFactor: float,
    logTransform: bool,
    source: str,
) -> np.ndarray:
    """Return float32 library-size values of ``block`` over its own row totals.

    ``source`` names the totals in the error that ``library_size_divisors``
    raises for a negative or non-finite row total.
    """
    row_sum = library_size_divisors(
        block.sum(axis=1, dtype=np.float64), source=source, copy=False
    )
    normalized = np.empty(block.shape, dtype=np.float32)
    _normalize_rows(block, row_sum, float(scaleFactor), bool(logTransform), normalized)
    return normalized


def _counts_t_renormalized_batches(
    assay: "Assay",
    cellIdx: np.ndarray,
    featIdx: np.ndarray,
    *,
    scaleFactor: float,
    logTransform: bool,
    resources: ResourceBudget | None = None,
) -> Iterator[np.ndarray]:
    from ..storage.feature_major_rows import CellBandAssembler
    from ..storage.feature_stream import map_feature_cell_bands

    counts_t = assay.rawDataT
    if counts_t is None:
        raise ValueError("Feature-major normalization requires countsT")
    selected_cells = np.asarray(cellIdx, dtype=np.int64)
    selected_features = np.asarray(featIdx, dtype=np.int64)
    if selected_cells.size > 1 and np.any(np.diff(selected_cells) <= 0):
        raise ValueError("Feature-major normalization requires sorted unique cells")

    n_features = int(selected_features.shape[0])
    feature_destinations = np.full(int(counts_t.shape[0]), -1, dtype=np.int64)
    feature_destinations[selected_features] = np.arange(n_features, dtype=np.int64)
    cell_chunk = max(1, int(counts_t.chunks[1]))
    raw_band_bytes = (
        cell_chunk * n_features * max(1, int(np.dtype(counts_t.dtype).itemsize))
    )
    normalized_band_bytes = cell_chunk * n_features * np.dtype(np.float32).itemsize
    scratch_bytes = (
        2 * raw_band_bytes
        + normalized_band_bytes
        # Float64 row totals and their zero mask.
        + cell_chunk * (np.dtype(np.float64).itemsize + 1)
        + feature_destinations.nbytes
        + selected_cells.nbytes
        + selected_features.nbytes
    )

    metrics: dict[str, Any] = {}
    fill_band = CellBandAssembler(
        feature_destinations, n_features, counts_t.dtype, metrics
    )

    next_row = 0
    for raw_values in map_feature_cell_bands(
        counts_t,
        fill_band,
        cell_idx=selected_cells,
        feat_idx=selected_features,
        resources=resources or assay.resources,
        io=assay.storageIo,
        metrics=metrics,
        scratchBytes=scratch_bytes,
        orderedCompute=True,
        cellMajorOrder=True,
    ):
        if raw_values is None:
            continue
        normalized = _normalize_count_block(
            raw_values,
            scaleFactor=scaleFactor,
            logTransform=logTransform,
            source=_feature_subset_source(assay),
        )
        next_row += int(normalized.shape[0])
        yield normalized
    if fill_band.pending or next_row != int(selected_cells.shape[0]):
        raise RuntimeError("countsT reads did not cover every requested cell")


def _budget_beside_writer(
    writer_reserve: Callable[[int], int], budget: int, producer_bytes: int
) -> int:
    """The least budget from ``budget`` up that leaves ``producer_bytes`` beside a writer.

    The writer reserves ``writer_reserve(b)`` of a budget ``b``, which grows
    with the budget, so the budget is raised to the producer's bytes beside
    the writer's reserve until the reserve stops growing.
    """
    while budget - writer_reserve(budget) < producer_bytes:
        budget = producer_bytes + writer_reserve(budget)
    return budget


def write_renorm_subset_to_zarr(
    assay: "Assay",
    cell_idx: np.ndarray,
    feat_idx: np.ndarray,
    root: zarr.Group,
    loc: str,
    nthreads: int,
    log_transform: bool = False,
    msg: str | None = None,
    mirror: zarr.Array | None = None,
    stats_group: zarr.Group | None = None,
    *,
    requireFinite: bool = False,
    operation: str | None = None,
) -> None:
    """Write library-size values of ``assay`` renormalized over ``feat_idx``.

    Args:
        assay: Assay that normalizes with ``norm_lib_size`` and a size factor.
        cell_idx: Sorted, unique indices of the cells to write.
        feat_idx: Indices of the features to write; each cell's total is over them.
        root: Zarr group to write into.
        loc: Path of the new array within ``root``.
        nthreads: Maximum number of threads.
        log_transform: Whether to write ``log1p`` of the values.
        msg: Progress message. Defaults to one that names ``loc``.
        mirror: Optional second array that receives the same values.
        stats_group: Optional group that receives each feature's sum and ``m2``.
        requireFinite: Whether to raise on a value that is not finite in float32.
        operation: Name of the producing operation, required with ``requireFinite``.

    Raises:
        ValueError: If ``assay`` does not normalize with ``norm_lib_size`` and a
            size factor, or a cell's subset total is negative or not finite.
        NonFiniteArtifactError: With ``requireFinite``, if a value is not finite.
    """
    if requireFinite and not operation:
        raise ValueError("requireFinite needs the operation that produced the values")
    if not uses_library_size_normalization(assay):
        method = assay.normMethod
        method_name = getattr(method, "__name__", type(method).__name__)
        raise ValueError(
            "write_renorm_subset_to_zarr writes library-size values, but "
            f"{type(assay).__name__} {getattr(assay, 'name', '')!r} normalizes "
            f"with {method_name}"
            + ("" if method is not norm_lib_size else " without a size factor")
            + "; save its values with ds.features.normalize"
        )
    scale_factor = assay.sf
    assert scale_factor is not None
    read_dataset_fingerprint(assay.z)
    resources = ResourceBudget(
        assay.resources.memoryBytes, min(max(1, nthreads), assay.resources.workers)
    )
    counts = assay.rawData[:, feat_idx][cell_idx, :]
    if msg is None:
        msg = f"Writing data to {loc}"
    spec = normed_array_spec(
        counts.shape[0],
        counts.shape[1],
        profile=resolve_storage_profile(root.store),
    )
    output = create_numeric_array(root, loc, spec)

    if assay.rawDataT is not None and mirror is None:
        summary: ColumnMoments | None = None
        summary_bytes = feature_summary_bytes(len(feat_idx))
        writer_resident = summary_bytes if stats_group is not None else 0
        single_writer = plan_dense_write(
            output,
            resources,
            1,
            io=StorageIoPolicy(readWorkers=1, computeWorkers=1, writeWorkers=1),
            residentBytes=writer_resident,
        )
        n_bands = -(-int(output.shape[0]) // array_shard_rows(output))

        def writer_reserve(budget: int) -> int:
            # The producer holds only a few in-flight bands. Give the writer up
            # to a quarter of the budget, never less than one writer, so output
            # chunks encode and upload in parallel instead of stalling the
            # ordered stream.
            writer_memory = min(budget, max(single_writer.reservedBytes, budget // 4))
            return plan_dense_write(
                output,
                ResourceBudget(writer_memory, resources.workers),
                n_bands,
                io=assay.storageIo,
                residentBytes=writer_resident,
            ).reservedBytes

        def whole_budget(producer_bytes: int) -> int:
            return _budget_beside_writer(
                writer_reserve, int(resources.memoryBytes), producer_bytes
            )

        producer_memory = resources.memoryBytes - writer_reserve(resources.memoryBytes)
        if producer_memory < 1:
            needed = whole_budget(1)
            raise MemoryBudgetError(
                "Normalization needs memory for both its producer and writer. It "
                f"needs at least {needed} bytes.",
                needed_bytes=needed,
                budget_bytes=int(resources.memoryBytes),
                item="the producer of normalized values beside its writer",
            )
        producer_resources = ResourceBudget(
            producer_memory, max(1, resources.workers - 1)
        )

        def normalized_batches() -> Iterator[np.ndarray]:
            nonlocal summary
            try:
                for block in _counts_t_renormalized_batches(
                    assay,
                    cell_idx,
                    feat_idx,
                    scaleFactor=float(scale_factor),
                    logTransform=log_transform,
                    resources=producer_resources,
                ):
                    if stats_group is not None:
                        current = _feature_summary(block)
                        summary = (
                            current
                            if summary is None
                            else _merge_feature_summaries(summary, current)
                        )
                    yield block
            except MemoryBudgetError as error:
                # The producer plans within what the writer leaves it.
                needed = whole_budget(error.needed_bytes)
                raise MemoryBudgetError(
                    f"{refusal_words(error)} Beside the writer of the normalized "
                    f"values, the normalization needs at least {needed} bytes.",
                    needed_bytes=needed,
                    budget_bytes=int(resources.memoryBytes),
                    item=error.item,
                ) from error

        write_dense_from_row_batches(
            output,
            normalized_batches(),
            resources=resources,
            producerReserveBytes=producer_memory,
            residentBytes=summary_bytes if stats_group is not None else 0,
            io=assay.storageIo,
            msg=msg,
            requireFinite=requireFinite,
            operation=operation,
        )
        _write_feature_summaries(stats_group, summary)
        return

    def normalize_block(block: Any) -> np.ndarray:
        return _normalize_count_block(
            np.asarray(block),
            scaleFactor=float(scale_factor),
            logTransform=log_transform,
            source=_feature_subset_source(assay),
        )

    summary = write_dense_in_shard_rows(
        output,
        lambda start, end: normalize_block(
            controlled_compute(counts[start:end, :], nthreads)
        ),
        msg=msg,
        also_write_to=mirror,
        resources=resources,
        residentBytes=counts._resident_bytes(),
        producerBytes=(
            counts._with_block_size(array_shard_rows(output))._block_task_bytes()
            # Float64 row totals and their zero mask.
            + array_shard_rows(output) * (np.dtype(np.float64).itemsize + 1)
        ),
        resultBytes=(
            feature_summary_bytes(len(feat_idx)) if stats_group is not None else 0
        ),
        summarize=_feature_summary if stats_group is not None else None,
        merge_summary=(_merge_feature_summaries if stats_group is not None else None),
        io=assay.storageIo,
        requireFinite=requireFinite,
        operation=operation,
    )
    _write_feature_summaries(stats_group, summary)
