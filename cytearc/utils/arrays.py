import hashlib
import math
import re
from collections.abc import Iterable, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import DTypeLike, NDArray

from .arguments import float_argument
from .memory_budget import python_text_bytes

if TYPE_CHECKING:
    import pandas as pd


def regex_match_mask(values: Sequence[str] | np.ndarray, pattern: str) -> np.ndarray:
    expression = re.compile(pattern, re.IGNORECASE)
    return np.fromiter(
        (expression.match(str(value)) is not None for value in values),
        dtype=bool,
        count=len(values),
    )


def has_duplicates(values: Any) -> bool:
    """Return whether a one-dimensional array repeats a value.

    Sorting and comparing neighbors stays fast where ``np.unique`` is slow on
    many distinct integers; increasing values skip the sort.
    """
    array = np.asarray(values)
    if array.size < 2:
        return False
    ordered = array if np.all(array[1:] > array[:-1]) else np.sort(array)
    return bool(np.any(ordered[1:] == ordered[:-1]))


def _integer_vector(values: Any, name: str) -> np.ndarray:
    array = np.asarray(values)
    if array.ndim != 1 or array.dtype.kind not in "biu":
        raise TypeError(f"{name} needs a one-dimensional array of integers")
    return array


def sorted_unique(values: Any) -> np.ndarray:
    """Return the distinct values of a one-dimensional integer array, ascending.

    It equals ``np.unique(values)``, by sorting and comparing neighbors, which
    stays fast where ``np.unique`` hashes many distinct integers slowly.
    """
    array = _integer_vector(values, "sorted_unique")
    ordered = np.sort(array)
    if len(ordered) < 2:
        return ordered
    keep = np.empty(len(ordered), dtype=bool)
    keep[0] = True
    np.not_equal(ordered[1:], ordered[:-1], out=keep[1:])
    return ordered[keep]


def _union_kernel(held: np.ndarray, new: np.ndarray, out: np.ndarray) -> int:
    """Merge ascending ``held`` and ``new`` into ``out`` without repeats.

    ``held`` holds distinct values and ``new`` may repeat them. With an empty
    ``out``, the distinct values are counted and nothing is written.
    """
    n_held = len(held)
    n_new = len(new)
    write = len(out) > 0
    i = 0
    j = 0
    k = 0
    if n_held == 0 and n_new == 0:
        return 0
    last = new[0] if n_held == 0 else held[0]
    while i < n_held or j < n_new:
        if j == n_new or (i < n_held and held[i] <= new[j]):
            value = held[i]
            i += 1
        else:
            value = new[j]
            j += 1
        if k == 0 or value != last:
            if write:
                out[k] = value
            last = value
            k += 1
    return k


_unionImpl: Any = None


def union_sorted(held: Any, values: Any) -> np.ndarray:
    """Return the distinct values of ``held`` and ``values``, ascending.

    ``held`` must be ascending and distinct, as this returns its values.
    Beside ``held`` and ``values``, it holds the result, which it sizes
    exactly, and a sorted copy of ``values``, so merging a chunk of values
    into many held ones holds the held ones twice, where sorting them with
    the chunk holds them about four times.

    Raises:
        TypeError: If either is not a one-dimensional array of integers, or
            their dtypes differ.
    """
    global _unionImpl
    known = _integer_vector(held, "union_sorted")
    added = _integer_vector(values, "union_sorted")
    if added.dtype != known.dtype:
        raise TypeError(
            f"union_sorted needs values of one dtype, not {known.dtype} and "
            f"{added.dtype}"
        )
    if not len(added):
        return known
    if _unionImpl is None:
        from .numba import njit

        _unionImpl = njit(cache=True)(_union_kernel)
    ordered = np.sort(added)
    out = np.empty(int(_unionImpl(known, ordered, known[:0])), dtype=known.dtype)
    _unionImpl(known, ordered, out)
    return out


def sorted_places(values: Any, among: Any) -> np.ndarray:
    """Return where each value lies in another ascending array, or -1 where it lacks it.

    Both arrays hold distinct integers in ascending order, such as the store
    positions of two cell selections' cells, so ``among[places]`` gives
    ``values`` back wherever no place is -1.

    Raises:
        TypeError: If either is not a one-dimensional array of integers.
    """
    found_values = _integer_vector(values, "sorted_places").astype(np.int64)
    sorted_among = _integer_vector(among, "sorted_places").astype(np.int64)
    places = np.searchsorted(sorted_among, found_values).astype(np.int64, copy=False)
    found = places < sorted_among.size
    found[found] = sorted_among[places[found]] == found_values[found]
    places[~found] = -1
    return places


def unique_inverse(values: Any) -> tuple[np.ndarray, np.ndarray]:
    """Return the distinct values of an integer array and each value's position.

    It equals ``np.unique(values, return_inverse=True)``, with the positions as
    int64, by one argsort.
    """
    array = _integer_vector(values, "unique_inverse")
    inverse = np.empty(len(array), dtype=np.int64)
    if not len(array):
        return array.copy(), inverse
    order = np.argsort(array)
    ordered = array[order]
    starts = np.empty(len(ordered), dtype=bool)
    starts[0] = True
    np.not_equal(ordered[1:], ordered[:-1], out=starts[1:])
    inverse[order] = np.cumsum(starts) - 1
    return ordered[starts], inverse


def code_ranks(codes: Any, n_codes: int) -> tuple[np.ndarray, np.ndarray]:
    """Return the codes that some values hold, and each value's rank among them.

    The codes are ranked without sorting the values: a flag for each code
    marks those held, and a running count of the flags ranks them.

    Args:
        codes: Integer codes from 0 to ``n_codes - 1``, -1 for none, of any
            shape.
        n_codes: The number of codes.

    Returns:
        Each value's position among the codes held, -1 for none, in the shape
        of ``codes``, and the codes held, ascending.
    """
    codes = np.asarray(codes)
    known = codes >= 0
    held = np.zeros(int(n_codes), dtype=bool)
    held[codes[known]] = True
    rank = np.cumsum(held, dtype=np.int64) - 1
    ranks = np.full(codes.shape, -1, dtype=np.int64)
    ranks[known] = rank[codes[known]]
    return ranks, np.flatnonzero(held)


def unique_rows(rows: Any) -> tuple[np.ndarray, np.ndarray]:
    """Return the distinct rows of an integer matrix and each row's position.

    It equals ``np.unique(rows, axis=0, return_inverse=True)``: the rows in
    lexicographic order, and the inverse as int64. The columns are combined
    one at a time into one-dimensional codes, which avoids the slow sort of
    rows as structured values.
    """
    matrix = np.asarray(rows)
    if matrix.ndim != 2 or matrix.dtype.kind not in "iu":
        raise TypeError("unique_rows needs a two-dimensional array of integers")
    n_rows, n_columns = matrix.shape
    if not n_rows or not n_columns:
        return np.unique(matrix, axis=0), np.zeros(n_rows, dtype=np.int64)
    codes = np.zeros(n_rows, dtype=np.int64)
    n_codes = 1
    for column in range(n_columns):
        values = matrix[:, column]
        low = values.min()
        width = int(values.max()) - int(low) + 1
        if n_codes * width < 2**62:
            offsets = (values - low).astype(np.int64)
        else:
            # Wide columns are made dense first, so the codes never overflow.
            _distinct, offsets = unique_inverse(values)
            width = int(offsets.max()) + 1
        _distinct, codes = unique_inverse(codes * width + offsets)
        n_codes = int(codes.max()) + 1
    # Every row of a code holds the same values, so any of them serves.
    representative = np.empty(n_codes, dtype=np.int64)
    representative[codes] = np.arange(n_rows)
    return matrix[representative], codes


def read_only_copy(values: Any, dtype: DTypeLike | None = None) -> np.ndarray:
    """Return a C-ordered copy of ``values`` that cannot be made writable.

    The copy is a view of a read-only owner, so setting its ``writeable`` flag
    raises instead of exposing the data to changes.
    """
    owner = np.array(values, dtype=dtype, order="C", copy=True)
    owner.setflags(write=False)
    return owner.view()


def within_bounds(
    values: np.ndarray,
    lower: Any,
    upper: Any,
    *,
    keep_bounds: bool,
) -> np.ndarray:
    """Return where values lie between two bounds.

    ``keep_bounds`` retains values equal to a bound. ``None`` leaves a side
    open. Numeric values are compared with infinite open sides, so NaN never
    lies within bounds. Text values are compared lexically with text bounds.
    """
    resolved = np.asarray(values)
    if resolved.dtype.kind in "biufc":
        lower = -np.inf if lower is None else lower
        upper = np.inf if upper is None else upper
    keep = np.ones(resolved.shape, dtype=bool)
    if lower is not None:
        keep &= resolved >= lower if keep_bounds else resolved > lower
    if upper is not None:
        keep &= resolved <= upper if keep_bounds else resolved < upper
    return keep


# Only plain decimal notation is a numeric label, so "1_2" and "inf" are text.
_NUMERIC_LABEL = re.compile(r"[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?")


def _category_sort_key(value: Any) -> tuple[Any, ...]:
    """Sort key: numbers in numeric order, then natural text, then missing.

    Every token of a text label records whether it is a digit run, so digit
    runs never compare with text and precede it where two labels differ in
    kind. The exact text breaks ties between labels that differ only in case,
    so the order never depends on input order.
    """
    import pandas as pd

    if value is None or (isinstance(value, float) and math.isnan(value)):
        return (2, (), "")
    try:
        if pd.isna(value):
            return (2, (), "")
    except (TypeError, ValueError):
        pass

    if isinstance(value, (bool, np.bool_)):
        text = str(bool(value))
    elif isinstance(value, (int, np.integer, float, np.floating)):
        return (0, (float(value),), str(value))
    else:
        text = str(value)
    if _NUMERIC_LABEL.fullmatch(text):
        return (0, (float(text),), text)
    # Splitting on a captured pattern puts the digit runs at odd positions.
    tokens = tuple(
        (0, int(part)) if position % 2 else (1, part.casefold())
        for position, part in enumerate(re.split(r"(\d+)", text))
        if part
    )
    return (1, tokens, text)


def sort_categories(values: Iterable[Any]) -> list[Any]:
    """Order categories naturally, as plots and marker tables show them.

    Numbers and decimal labels come first by value, so ``"2"`` precedes
    ``"10"``. Other labels follow in natural text order (``"A2"`` before
    ``"A10"``, ``"2_T"`` before ``"B"``), and missing values come last.
    """
    return sorted(values, key=_category_sort_key)


# The tokens of a label's natural order: runs of digits and of other characters.
_LABEL_TOKENS = re.compile(r"\d+|\D+")
#: Sorting labels naturally holds, for each label, its sort key, a tuple of
#: its kind, its tokens and its text, and the tuple of its tokens, beside the
#: lists of labels, of their keys and of the result: about 128 bytes; and for
#: each token, a run of digits or of other characters, its tuple of its kind
#: and its value, its slot in the tokens' tuple and its number: about 100
#: bytes.
_SORT_BYTES_PER_LABEL = 128
_SORT_BYTES_PER_TOKEN = 100


def sort_categories_bytes(texts: Sequence[str]) -> int:
    """Return the bytes that :func:`sort_categories` holds to order the labels ``texts``.

    Each label's sort key holds its tokens, the runs of digits and of other
    characters that its natural order compares, and a casefolded copy of its
    text, at the kind of its widest character, as
    :func:`~cytearc.utils.memory_budget.python_text_bytes` counts it.
    """
    characters = 0
    widest = 0x7F
    tokens = 0
    for text in texts:
        characters += len(text)
        if not text.isascii():
            widest = max(widest, max(map(ord, text)))
        tokens += len(_LABEL_TOKENS.findall(text))
    return (
        _SORT_BYTES_PER_LABEL * len(texts)
        + _SORT_BYTES_PER_TOKEN * tokens
        + python_text_bytes(len(texts), characters, widest=widest)
    )


def checked_sparse_cast(values: np.ndarray, dtype: Any) -> np.ndarray:
    destination_dtype = np.dtype(dtype)
    if destination_dtype.kind in "biu" and values.size:
        if values.dtype.kind == "c":
            raise OverflowError(
                "Complex sparse values cannot use an integer destination dtype"
            )
        if values.dtype.kind == "f":
            if (
                not np.isfinite(values).all()
                or not np.equal(values, np.trunc(values)).all()
            ):
                raise OverflowError(
                    "Sparse values cannot be represented by the destination dtype"
                )
        if destination_dtype.kind == "b":
            lower, upper = 0, 1
        else:
            limits = np.iinfo(destination_dtype)
            lower, upper = limits.min, limits.max
        if values.min() < lower or values.max() > upper:
            raise OverflowError("Sparse values exceed the destination dtype")
    return values.astype(destination_dtype, copy=False)


def _canonical_64bit_integer_sparse(coo: Any) -> Any:
    from scipy.sparse import coo_matrix

    row = np.asarray(coo.row)
    column = np.asarray(coo.col)
    data = np.asarray(coo.data)
    if data.size == 0:
        canonical = coo_matrix(coo.shape, dtype=data.dtype)
        canonical.has_canonical_format = True
        return canonical
    order = np.lexsort((column, row))
    row = row[order]
    column = column[order]
    data = data[order]
    starts = np.flatnonzero(
        np.concatenate(
            (
                np.array([True]),
                (row[1:] != row[:-1]) | (column[1:] != column[:-1]),
            )
        )
    )
    ends = np.append(starts[1:], data.size)
    if starts.size == data.size:
        summed = data
    else:
        limits = np.iinfo(data.dtype)
        summed = np.empty(starts.size, dtype=data.dtype)
        for index, (start, end) in enumerate(zip(starts, ends, strict=True)):
            total = sum(int(value) for value in data[start:end])
            if total < limits.min or total > limits.max:
                raise OverflowError(
                    "Duplicate sparse values exceed supported integer dtypes"
                )
            summed[index] = total
    canonical = coo_matrix(
        (summed, (row[starts], column[starts])),
        shape=coo.shape,
    )
    canonical.has_canonical_format = True
    return canonical


def canonicalize_sparse(coo: Any, dtype: Any | None = None) -> Any:
    from scipy.sparse import coo_matrix, csr_matrix

    if bool(getattr(coo, "has_canonical_format", False)):
        if dtype is not None:
            coo.data = checked_sparse_cast(np.asarray(coo.data), dtype)
        return coo
    data = np.asarray(coo.data)
    if data.dtype.kind in "biu" and data.dtype.itemsize >= 8:
        canonical = _canonical_64bit_integer_sparse(coo)
    else:
        if data.dtype.kind in "biu":
            data = data.astype(np.uint64 if data.dtype.kind in "bu" else np.int64)
        # The CSR conversion sorts and sums in C++, far faster than the COO
        # lexsort. Integer sums do not depend on the order, and neither does a
        # matrix without duplicates. Other duplicates keep the COO sum, which
        # adds them in source order.
        canonical = csr_matrix((data, (coo.row, coo.col)), shape=coo.shape)
        if data.dtype.kind not in "biu" and canonical.nnz != data.size:
            canonical = coo_matrix((data, (coo.row, coo.col)), shape=coo.shape)
            canonical.sum_duplicates()
        else:
            # A canonical CSR converts to a COO in canonical order, but SciPy
            # marks that COO canonical only from 1.17.
            canonical = canonical.tocoo()
            canonical.has_canonical_format = True
    if dtype is not None:
        canonical.data = checked_sparse_cast(canonical.data, dtype)
    return canonical


def csr_to_coo(matrix: Any) -> Any:
    """Return CSR rows as COO, marked canonical when every row is.

    Rows whose indices are sorted without repeats convert to a COO in
    canonical order, which SciPy marks canonical only from 1.17. A marked COO
    is not sorted or summed again by :func:`canonicalize_sparse`.

    Raises:
        TypeError: If ``matrix`` is not a CSR matrix or array.
    """
    if getattr(matrix, "format", None) != "csr":
        raise TypeError(f"csr_to_coo takes a CSR matrix, not {type(matrix).__name__}")
    coo = matrix.tocoo(copy=False)
    coo.has_canonical_format = bool(matrix.has_canonical_format)
    return coo


def _fill_csr_kernel(
    values: np.ndarray, indptr: np.ndarray, indices: np.ndarray, data: np.ndarray
) -> None:
    """Write the nonzero values of dense rows, and their columns, in CSR order.

    ``indices`` and ``data`` hold one slot more than the nonzero values. Each
    value is written to the next free slot, which moves on only past a
    nonzero value, so the pass takes no branch on the values.
    """
    n_rows, n_cols = values.shape
    at = 0
    for row in range(n_rows):
        for column in range(n_cols):
            value = values[row, column]
            indices[at] = column
            data[at] = value
            at += value != 0
        indptr[row + 1] = at


_fillCsrImpl: Any = None


def csr_from_dense(values: np.ndarray) -> Any:
    """Return two-dimensional dense values as the CSR matrix that ``csr_matrix(values)`` makes.

    One compiled pass writes the nonzero values into arrays sized from a count
    of them. It runs about five times as fast as SciPy's conversion, which
    also holds about 20 bytes a value beside its result; this holds one spare
    value and index. As in SciPy, a negative zero is left out and NaN kept.
    """
    global _fillCsrImpl
    from scipy.sparse import csr_matrix

    rows = np.asarray(values)
    nnz = int(np.count_nonzero(rows))
    index_dtype = (
        np.int32 if max(nnz, rows.shape[1]) <= np.iinfo(np.int32).max else np.int64
    )
    indptr = np.zeros(rows.shape[0] + 1, dtype=index_dtype)
    indices = np.empty(nnz + 1, dtype=index_dtype)
    data = np.empty(nnz + 1, dtype=rows.dtype)
    if _fillCsrImpl is None:
        from .numba import njit

        _fillCsrImpl = njit(cache=True, nogil=True)(_fill_csr_kernel)
    _fillCsrImpl(rows, indptr, indices, data)
    return csr_matrix((data[:nnz], indices[:nnz], indptr), shape=rows.shape)


def _fill_dense_kernel(
    indptr: np.ndarray,
    indices: np.ndarray,
    data: np.ndarray,
    start: int,
    out: np.ndarray,
    column: int,
) -> None:
    """Write CSR rows from row ``start`` on into the rows of ``out``, each value ``column`` columns to the right."""
    for row in range(out.shape[0]):
        for at in range(indptr[start + row], indptr[start + row + 1]):
            out[row, column + indices[at]] = data[at]


_fillDenseImpl: Any = None


def fill_dense_from_csr(
    matrix: Any, start: int, out: np.ndarray, column: int = 0
) -> None:
    """Write rows ``start`` to ``start + len(out)`` of a CSR matrix into dense ``out``.

    Each value goes ``column`` columns to the right of its own column, and
    the other values of ``out`` stay as they are. Unlike
    ``matrix[start:stop].toarray()``, this copies no rows of ``matrix``.

    Raises:
        ValueError: If the rows or the shifted columns lie outside ``out`` or
            ``matrix``.
    """
    global _fillDenseImpl
    n_rows, n_columns = (int(size) for size in matrix.shape)
    if (
        start < 0
        or start + out.shape[0] > n_rows
        or column < 0
        or column + n_columns > out.shape[1]
    ):
        raise ValueError(
            f"Rows {start} to {start + out.shape[0]} of a CSR matrix of shape "
            f"{matrix.shape} at column {column} do not fit dense rows of shape "
            f"{out.shape}"
        )
    if _fillDenseImpl is None:
        from .numba import njit

        _fillDenseImpl = njit(cache=True, nogil=True)(_fill_dense_kernel)
    _fillDenseImpl(matrix.indptr, matrix.indices, matrix.data, start, out, column)


def sparse_matrix_bytes(*matrices: Any) -> int:
    """Return the bytes of the arrays held by SciPy sparse matrices.

    An array shared by several matrices, or a matrix passed more than once, is
    counted once.
    """
    arrays = (
        getattr(matrix, name, None)
        for matrix in matrices
        for name in ("data", "row", "col", "indices", "indptr")
    )
    unique = {id(array): array for array in arrays if isinstance(array, np.ndarray)}
    return int(sum(array.nbytes for array in unique.values()))


def cumulative_nnz(row_nnz: np.ndarray) -> np.ndarray:
    """Return row-count prefix sums with a leading zero."""
    counts = np.asarray(row_nnz)
    cumulative = np.empty(counts.size + 1, dtype=np.int64)
    cumulative[0] = 0
    np.cumsum(counts, dtype=np.int64, out=cumulative[1:])
    return cumulative


def max_window_nnz(cumulative: np.ndarray, window_rows: int) -> int:
    """Return the largest stored-value count of any contiguous row window.

    Args:
        cumulative: Row-count prefix sums, such as a CSR ``indptr`` or the
            result of :func:`cumulative_nnz`.
        window_rows: Rows per window; windows are clipped to the row count.
    """
    if window_rows <= 0:
        raise ValueError("window_rows must be positive")
    width = min(int(window_rows), cumulative.size - 1)
    if width <= 0:
        return 0
    return int(np.max(cumulative[width:] - cumulative[:-width]))


def assay_feature_ranges(
    assay_feats: "pd.DataFrame",
) -> dict[str, tuple[tuple[int, int], ...]]:
    """Return the source feature ranges of each assay in first-seen order.

    Args:
        assay_feats: Assay table with one column per contiguous feature-type
            span and ``start`` and ``end`` rows, as readers expose it in
            ``assayFeats``. Spans that share an assay name belong to the same
            assay.

    Returns:
        Half-open ``(start, end)`` feature index ranges keyed by assay name.
    """
    ranges: dict[str, list[tuple[int, int]]] = {}
    for name, start, end in zip(
        assay_feats.columns,
        assay_feats.loc["start"],
        assay_feats.loc["end"],
        strict=True,
    ):
        ranges.setdefault(str(name), []).append((int(start), int(end)))
    return {name: tuple(spans) for name, spans in ranges.items()}


def rescale_array(a: np.ndarray, frac: float = 0.9) -> np.ndarray:
    """Trim extreme values using a fitted normal distribution."""
    from scipy.stats import norm

    frac = float_argument(frac, "frac")
    if not 0.5 < frac <= 1.0:
        raise ValueError("frac must be greater than 0.5 and at most 1")
    location = (np.median(a) + np.median(a[::-1])) / 2
    distribution = norm(location, np.std(a))
    minimum, maximum = distribution.ppf(1 - frac), distribution.ppf(frac)
    a[a < minimum] = minimum
    a[a > maximum] = maximum
    return a


def clean_array(
    x: NDArray[Any] | list[Any],
    fill_val: int | float = 0,
) -> NDArray[Any]:
    """Replace non-finite and zero values in a numeric array."""
    array = np.asarray(x, dtype=np.float64)
    array = np.nan_to_num(
        array, copy=True, nan=fill_val, posinf=fill_val, neginf=fill_val
    )
    array[array == 0] = fill_val
    return array


def array_digest(values: np.ndarray) -> str:
    """Return a deterministic digest for a non-object NumPy array."""
    array = np.ascontiguousarray(values)
    if array.dtype.hasobject:
        raise TypeError("Cannot create a deterministic digest for object arrays")
    digest = hashlib.blake2b(digest_size=16)
    digest.update(array.dtype.str.encode())
    digest.update(np.asarray(array.shape, dtype=np.int64).tobytes())
    digest.update(array.view(np.uint8).tobytes())
    return digest.hexdigest()


def permute_into_chunks(
    size: int,
    chunk_size: int,
    seed: int = 42,
) -> list[np.ndarray]:
    """Split sequential indices into independently permuted chunks."""
    rng = np.random.default_rng(seed=seed)
    array = np.arange(size)
    end = len(array) - len(array) % chunk_size
    chunks = [array[index : index + chunk_size] for index in range(0, end, chunk_size)]
    permuted = [rng.permutation(chunk) for chunk in chunks]
    if end < len(array):
        permuted.append(rng.permutation(array[end:]))
    return permuted


def _rolling_window_kernel(a: np.ndarray, w: int) -> np.ndarray:
    if a.ndim != 2:
        raise ValueError("a must be a two-dimensional array")
    if w <= 0:
        raise ValueError("w must be greater than zero")

    n, m = a.shape
    if n == 0:
        raise ValueError("a must contain at least one row")
    w = min(w, n)
    left = (w - 1) // 2
    right = w // 2
    result = np.empty((n, m), dtype=np.float64)

    for column in range(m):
        cumulative = np.empty(n + 1, dtype=np.float64)
        cumulative[0] = 0.0
        for row in range(n):
            cumulative[row + 1] = cumulative[row] + a[row, column]
        for row in range(n):
            start = max(0, row - left)
            stop = min(n, row + right + 1)
            result[row, column] = (cumulative[stop] - cumulative[start]) / (
                stop - start
            )
    return result


_rollingWindowImpl: Any = None


def rolling_window(a: np.ndarray, w: int) -> np.ndarray:
    """Apply a centered rolling mean along the first axis."""
    global _rollingWindowImpl
    if _rollingWindowImpl is None:
        from .numba import njit

        _rollingWindowImpl = njit(cache=True, nogil=True)(_rolling_window_kernel)
    return np.asarray(_rollingWindowImpl(a, w))
