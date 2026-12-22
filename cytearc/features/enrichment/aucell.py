from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from numba import prange
from numpy.typing import NDArray

from ...utils.arguments import integer_argument
from ...utils.arrays import read_only_copy
from ...utils.count_values import is_real_count_dtype
from ...utils.numba import njit, numba_threads
from .net import AmbiguousTargets, PreparedNetwork, prepare_network

__all__ = [
    "GeneSetIndex",
    "build_gene_set_index",
    "compute_aucell",
    "make_rank_permutation",
    "resolve_n_up",
    "score_aucell_block",
]


@dataclass(frozen=True, slots=True)
class GeneSetIndex:
    connections: np.ndarray
    starts: np.ndarray
    offsets: np.ndarray

    def __post_init__(self) -> None:
        if (
            self.connections.ndim != 1
            or self.starts.ndim != 1
            or self.offsets.ndim != 1
        ):
            raise ValueError("Gene-set index arrays must be one-dimensional")
        if len(self.starts) == 0 or len(self.starts) != len(self.offsets):
            raise ValueError(
                "Gene-set starts and offsets must be non-empty and aligned"
            )
        if any(
            not np.issubdtype(values.dtype, np.integer)
            for values in (self.connections, self.starts, self.offsets)
        ):
            raise ValueError("Gene-set index arrays must have integer dtypes")
        if np.any(self.offsets <= 0):
            raise ValueError("Gene-set offsets must be positive")
        if np.any(self.connections < 0) or np.any(self.starts < 0):
            raise ValueError("Gene-set indices must be non-negative")
        if int(self.offsets.sum()) != len(self.connections):
            raise ValueError("Gene-set connections do not match offsets")
        expected_starts = np.zeros(len(self.offsets), dtype=np.int64)
        expected_starts[1:] = np.cumsum(self.offsets[:-1])
        if not np.array_equal(self.starts, expected_starts):
            raise ValueError("Gene-set starts are invalid")
        for start, size in zip(self.starts, self.offsets, strict=True):
            values = self.connections[start : start + size]
            if np.unique(values).size != len(values):
                raise ValueError("Gene sets must not contain duplicate connections")


def resolve_n_up(n_features: int, n_up: int | None) -> int:
    """Resolve the number of top-ranked features used for AUCell."""
    n_features = integer_argument(n_features, "n_features")
    if n_features < 2:
        raise ValueError("AUCell requires at least two ranking features")
    if n_up is None:
        return int(np.clip(np.ceil(0.05 * n_features), 2, n_features))
    n_up = integer_argument(n_up, "n_up")
    if not 1 < n_up <= n_features:
        raise ValueError(
            f"n_up must be greater than 1 and at most {n_features}, got {n_up}"
        )
    return n_up


def make_rank_permutation(n_features: int, tie_seed: int) -> np.ndarray:
    """Create the one global feature permutation used to break rank ties."""
    n_features = integer_argument(n_features, "n_features")
    if n_features < 2:
        raise ValueError("AUCell requires at least two ranking features")
    tie_seed = integer_argument(tie_seed, "tie_seed", minimum=0)
    permutation = np.random.default_rng(tie_seed).permutation(n_features)
    return read_only_copy(permutation, np.int64)


def build_gene_set_index(
    network: PreparedNetwork,
    rank_feature_index: np.ndarray,
) -> GeneSetIndex:
    """Index source targets by position in the permuted ranking universe."""
    rank_index = np.asarray(rank_feature_index)
    if rank_index.ndim != 1 or len(rank_index) < 2:
        raise ValueError("rank_feature_index must contain at least two features")
    if not np.issubdtype(rank_index.dtype, np.integer):
        raise ValueError("rank_feature_index must have an integer dtype")
    rank_index = np.asarray(rank_index, dtype=np.int64)
    if np.any(rank_index < 0):
        raise ValueError("rank_feature_index must be non-negative")
    if np.unique(rank_index).size != len(rank_index):
        raise ValueError("rank_feature_index must contain unique feature indices")
    positions = {int(feature): pos for pos, feature in enumerate(rank_index)}
    per_source: list[list[int]] = [[] for _ in network.source_names]
    for source, feature in zip(
        network.edge_source_index,
        network.edge_feature_index,
        strict=True,
    ):
        try:
            position = positions[int(feature)]
        except KeyError as exc:
            raise ValueError(
                "Network target is absent from the AUCell ranking universe"
            ) from exc
        per_source[int(source)].append(position)

    offsets = np.asarray([len(values) for values in per_source], dtype=np.int64)
    if not np.array_equal(offsets, network.source_sizes):
        raise ValueError("Gene-set sizes do not align with prepared network sources")
    starts = np.zeros(len(offsets), dtype=np.int64)
    starts[1:] = np.cumsum(offsets[:-1])
    connections = np.concatenate(
        [np.asarray(sorted(values), dtype=np.int64) for values in per_source]
    )
    return GeneSetIndex(
        connections=read_only_copy(connections, np.int64),
        starts=read_only_copy(starts, np.int64),
        offsets=read_only_copy(offsets, np.int64),
    )


@njit(cache=True)
def _score_ranked_row(
    ranks: np.ndarray,
    connections: np.ndarray,
    starts: np.ndarray,
    offsets: np.ndarray,
    n_up: int,
) -> np.ndarray:
    n_sources = starts.size
    scores = np.zeros(n_sources, dtype=np.float64)
    for source in range(n_sources):
        start = starts[source]
        size = offsets[source]

        max_auc = 0.0
        threshold_count = min(size, n_up - 1)
        for threshold in range(1, threshold_count + 1):
            next_threshold = threshold + 1
            if threshold == threshold_count:
                next_threshold = n_up
            max_auc += (next_threshold - threshold) * threshold

        selected = np.empty(size, dtype=np.int64)
        selected_count = 0
        for offset in range(size):
            rank = ranks[connections[start + offset]]
            if rank <= n_up:
                selected[selected_count] = rank
                selected_count += 1
        if selected_count == 0:
            continue
        selected_values = np.sort(selected[:selected_count])
        area = 0.0
        for index in range(selected_count):
            left = selected_values[index]
            right = n_up
            if index + 1 < selected_count:
                right = selected_values[index + 1]
            area += (right - left) * (index + 1)
        scores[source] = area / max_auc
    return scores


@njit(cache=True, parallel=True)
def _score_ranked_block(
    matrix: np.ndarray,
    permutation: np.ndarray,
    connections: np.ndarray,
    starts: np.ndarray,
    offsets: np.ndarray,
    n_up: int,
) -> np.ndarray:
    """Rank and score every row of one block in one parallel region.

    Each row is permuted, ranked by decreasing value with a stable merge sort
    so ties keep their permuted order, and scored serially. Rows without a
    non-zero value score zero.
    """
    n_rows, n_features = matrix.shape
    scores = np.zeros((n_rows, starts.size), dtype=np.float64)
    for row_index in prange(n_rows):
        row = matrix[row_index]
        nonzero_count = 0
        positive_count = 0
        for feature in range(n_features):
            if row[feature] != 0:
                nonzero_count += 1
                if row[feature] > 0:
                    positive_count += 1
        if nonzero_count == 0:
            continue
        negated = np.empty(nonzero_count, dtype=np.float64)
        positions = np.empty(nonzero_count, dtype=np.int64)
        ranks = np.empty(n_features, dtype=np.int64)
        nonzero_position = 0
        zero_rank = positive_count + 1
        for position in range(n_features):
            value = row[permutation[position]]
            if value == 0:
                ranks[position] = zero_rank
                zero_rank += 1
            else:
                negated[nonzero_position] = -np.float64(value)
                positions[nonzero_position] = position
                nonzero_position += 1
        order = np.argsort(negated, kind="mergesort")
        zero_count = n_features - nonzero_count
        for position in range(nonzero_count):
            rank = position + 1
            if position >= positive_count:
                rank += zero_count
            ranks[positions[order[position]]] = rank
        scores[row_index] = _score_ranked_row(
            ranks,
            connections,
            starts,
            offsets,
            n_up,
        )
    return scores


def score_aucell_block(
    values: np.ndarray,
    permutation: np.ndarray,
    sets: GeneSetIndex,
    *,
    n_up: int,
) -> np.ndarray:
    """Score one raw count block using AUCell recovery curves."""
    matrix = np.asarray(values)
    if matrix.ndim != 2:
        raise ValueError("AUCell values must be two-dimensional")
    if not is_real_count_dtype(matrix.dtype) or not np.isfinite(matrix).all():
        raise ValueError("AUCell values must be finite and numeric")
    permutation_array = np.asarray(permutation)
    if permutation_array.ndim != 1 or len(permutation_array) != matrix.shape[1]:
        raise ValueError("AUCell permutation must align with matrix features")
    if not np.issubdtype(permutation_array.dtype, np.integer):
        raise ValueError("AUCell permutation must have an integer dtype")
    permutation_array = np.asarray(permutation_array, dtype=np.int64)
    if not np.array_equal(
        np.sort(permutation_array), np.arange(matrix.shape[1], dtype=np.int64)
    ):
        raise ValueError("AUCell permutation must contain every feature position once")
    resolved_n_up = resolve_n_up(matrix.shape[1], n_up)
    if np.any(sets.connections < 0) or np.any(sets.connections >= matrix.shape[1]):
        raise ValueError("Gene-set connections are outside the ranking universe")

    if matrix.dtype == np.float16:
        # Numba kernels take float32; the widening is exact.
        matrix = matrix.astype(np.float32)
    elif matrix.dtype == np.bool_:
        # The ranks of 0 and 1 are those of False and True; a view copies
        # nothing.
        matrix = matrix.view(np.uint8)
    scores: NDArray[np.float64] = _score_ranked_block(
        np.ascontiguousarray(matrix),
        np.ascontiguousarray(permutation_array),
        np.ascontiguousarray(sets.connections, dtype=np.int64),
        np.ascontiguousarray(sets.starts, dtype=np.int64),
        np.ascontiguousarray(sets.offsets, dtype=np.int64),
        resolved_n_up,
    )

    tolerance = 1e-12
    if np.any(scores < -tolerance) or np.any(scores > 1.0 + tolerance):
        raise ValueError("AUCell produced scores outside the expected [0, 1] range")
    return np.clip(scores, 0.0, 1.0)


def compute_aucell(
    counts: np.ndarray | Iterable[np.ndarray],
    *,
    gene_names: Sequence[str],
    net: pd.DataFrame,
    tmin: int = 5,
    n_up: int | None = None,
    tie_seed: int = 0,
    ambiguous_targets: AmbiguousTargets = "drop",
    nthreads: int = 1,
) -> pd.DataFrame:
    """Score how highly each cell ranks the genes of each set, without a store.

    The scores are those of ``ds.scores.aucell``, which computes them with the
    same code. A cell's genes are ranked by decreasing count, and its score for
    a set is the area under the curve that counts the set's genes along the
    ranks up to ``n_up``, as a share of the largest possible area: 1 when the
    set's genes rank first and 0 when none of them ranks above ``n_up``. A cell
    without counts scores 0 for every set. Scaling a cell's counts changes no
    score, so raw and depth-normalized counts give the same ones. The cells are scored
    independently of each other, so a data set can be scored in parts.

    Args:
        counts: Array of cells by genes, or an iterable of such arrays, such as
            a generator that reads a file in parts, of which one is held at a
            time. Every gene takes part in the ranking, so pass all genes and
            not only those of the sets.
        gene_names: Name of each column of ``counts``.
        net: Gene sets, one row for each gene of each set, with the set in
            ``source`` and the gene in ``target``. A target matches the gene
            of the same name or, when there is none, the one whose name
            differs only in case, with a warning. A ``weight`` column is
            ignored.
        tmin: Sets with fewer matched genes than this are left out.
        n_up: The rank from which on a gene adds nothing, so that a cell's
            ``n_up - 1`` highest ranked genes count; 5% of the genes when None.
        tie_seed: Seed of the order in which genes of equal count are ranked,
            which is the same in every cell.
        ambiguous_targets: What to do with a target that several genes match:
            ``"drop"`` leaves it out with a warning, ``"error"`` raises.
        nthreads: The most threads to score with. The scores do not depend on
            it.

    Returns:
        The score of each cell for each set as float32, with a row for each
        cell in the order of ``counts`` and a column for each set, in sorted
        order.

    Raises:
        TypeError: If an argument has the wrong type, such as sparse counts.
        ValueError: If no set has ``tmin`` matched genes, or another argument
            cannot be scored, such as counts that are not finite.
    """
    from scipy.sparse import issparse

    nthreads = integer_argument(nthreads, "nthreads", minimum=1)
    names = np.asarray(gene_names)
    if names.ndim != 1:
        raise ValueError("gene_names must hold one name for each column of counts")
    n_genes = len(names)
    n_up = resolve_n_up(n_genes, n_up)
    network = prepare_network(
        net,
        active_feature_names=names,
        active_feature_index=np.arange(n_genes),
        tmin=tmin,
        weighted=False,
        ambiguous_targets=ambiguous_targets,
    )
    permutation = make_rank_permutation(n_genes, tie_seed)
    sets = build_gene_set_index(network, permutation)
    scores = []
    if issparse(counts):
        raise TypeError(
            f"counts must be dense, not a sparse {type(counts).__name__}: with "
            "rows = counts.tocsr(), pass its cells in dense blocks, such as "
            "(rows[start:start + 1000].toarray() for start in range(0, "
            "rows.shape[0], 1000))"
        )
    for block in (counts,) if isinstance(counts, np.ndarray) else counts:
        if not isinstance(block, np.ndarray):
            raise TypeError(
                "counts must be a NumPy array of cells by genes, or an iterable of "
                f"them, not of a {type(block).__name__}"
            )
        if block.shape[1:] != (n_genes,):
            raise ValueError(
                f"counts must hold a column for each of the {n_genes} gene_names, "
                f"but it holds an array of shape {block.shape}"
            )
        with numba_threads(nthreads):
            block_scores = score_aucell_block(block, permutation, sets, n_up=n_up)
        scores.append(block_scores.astype(np.float32))
        # Let go of the block before the next one is read.
        del block
    if not sum(map(len, scores)):
        raise ValueError("counts holds no cells")
    return pd.DataFrame(np.concatenate(scores), columns=network.source_names)
