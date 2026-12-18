import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import pandas as pd
from scipy.linalg import eigvalsh_tridiagonal
from scipy.sparse import csr_matrix, issparse, sparray, spmatrix
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import (
    ArpackNoConvergence,
    LinearOperator,
    aslinearoperator,
    svds,
)

from ..neighbors.diffusion import inverse_degree_diagonal
from ..neighbors.graph import csr_symmetry_error, validate_graph_weights
from ..utils.arguments import (
    float_argument,
    integer_argument,
    label_array,
    require_labels_match_their_text,
)
from ..utils.compute import process_thread_limit
from ..utils.logging import logger
from ..utils.progress import tqdmbar
from .errors import (
    PseudotimeConvergenceError,
    SourceSinkLabelsError,
    _check_missing_from,
    describe_component_sizes,
)
from .parameters import resolve_pseudotime_parameters

_COMPONENT_POLICIES = ("largest", "sources", "error")
# The seconds between the INFO records that report a running solve.
_PROGRESS_INTERVAL_SECONDS = 30.0
# The seconds between updates of the solve's progress bar. A progress
# observer receives every update, so the bar is not updated per product.
_BAR_INTERVAL_SECONDS = 0.5
# The products that pba_potential takes to check that its graph is symmetric.
_SYMMETRY_CHECK_PRODUCTS = 2
# The largest relative error, as pba_potential bounds it, of a solution that it
# accepts. On 68,000 random graphs whose weights spanned less than 1e16, no score of
# an accepted potential was off by more than 3%. Weights that span more than float64
# can hold let wrong ones pass, 1 or 2 in 1,000 graphs.
#
# The weakest link that a solve can follow grows with the graph. Neighbor graphs of
# 400 to 60,000 cells, in 2 to 10 parts that single links join, are refused below
# about 1e-13 of the other weights for each cell, and no accepted score was off by
# more than 0.2%.
_MOST_SOLUTION_ERROR = 0.03


def validate_source_sink_labels(
    labels: pd.Series,
    sources: list[Any],
    sinks: list[Any],
    context: str,
    *,
    missing_from: Literal["labels", "scored component"] = "labels",
    component_sizes: Sequence[int] | None = None,
) -> None:
    """Check that ``labels`` hold every source and sink label.

    ``context`` names the labeled cells in the message. A label that no cell
    holds raises :class:`SourceSinkLabelsError`, which carries
    ``missing_from`` and, for ``"scored component"``, ``component_sizes``,
    the cell counts of the graph's components, largest first.

    Raises:
        ValueError: If a label is both a source and a sink, or ``labels``
            hold values that would form one label but print differently, such
            as ``1``, ``1.0`` and ``True``, or values that print alike but
            would form separate labels, such as ``1`` and ``"1"``.
        SourceSinkLabelsError: If no cell holds a source or sink label.
    """
    _check_missing_from(missing_from, component_sizes)
    require_labels_match_their_text(labels, name="labels")
    overlap = sorted(set(sources) & set(sinks))
    if overlap:
        raise ValueError(f"Source and sink labels overlap in {context}: {overlap}")

    present = pd.Series(pd.unique(labels))
    missing_sources = _labels_without_a_cell(present, sources)
    missing_sinks = _labels_without_a_cell(present, sinks)
    if missing_sources or missing_sinks:
        message = (
            f"Source/sink labels were not found in {context}. "
            f"Missing sources: {missing_sources}; missing sinks: {missing_sinks}; "
            "name only labels that these cells hold"
        )
        if component_sizes is not None:
            message += (
                ". The graph's connected components have sizes "
                f"{describe_component_sizes(component_sizes)}"
            )
        raise SourceSinkLabelsError(
            message,
            missing_sources=missing_sources,
            missing_sinks=missing_sinks,
            missing_from=missing_from,
            component_sizes=component_sizes,
        )


def _labels_without_a_cell(present: pd.Series, named: list[Any]) -> list[Any]:
    """Return the ``named`` labels that match none of the distinct ``present`` ones.

    The match is the one that :func:`make_source_sink_vector` marks the cells with.
    Python's equality can find a label that it does not, such as True among
    categories 0 and 1.
    """
    marked = present[present.isin(named)]
    # Each label matches one distinct label at most, so as many of both match all.
    if len(marked) == len(named):
        return []
    return [label for label in named if not marked.isin([label]).any()]


def make_source_sink_vector(
    labels: pd.Series,
    sources: list[Any],
    sinks: list[Any],
) -> np.ndarray:
    """Mark sink cells 1 and source cells -1, and balance the vector over the other cells.

    Raises:
        ValueError: If every cell is a source or a sink and their numbers
            differ, or ``labels`` hold values that would form one label but
            print differently, such as ``1``, ``1.0`` and ``True``, or values
            that print alike but would form separate labels, such as ``1`` and
            ``"1"``.
    """
    require_labels_match_their_text(labels, name="labels")
    sink_mask = labels.isin(sinks).to_numpy(dtype=bool)
    source_mask = labels.isin(sources).to_numpy(dtype=bool)
    unlabeled = ~(sink_mask | source_mask)

    vector = np.zeros(labels.shape[0], dtype=float)
    vector[sink_mask] = 1.0
    vector[source_mask] = -1.0
    if unlabeled.any():
        vector[unlabeled] = -vector.sum() / int(unlabeled.sum())
    elif vector.sum() != 0.0:
        raise ValueError(
            "All selected cells are labeled as sources or sinks (sources: "
            f"{source_mask.sum()}, sinks: {sink_mask.sum()}), so no unlabeled cell is "
            "left to balance the source/sink vector; leave some cells unlabeled, or "
            "label as many sources as sinks"
        )
    return vector


def _sums_to_zero(vector: np.ndarray) -> bool:
    """Return whether a source-sink vector balances, up to the rounding of its sum."""
    tolerance = 1e-10 * max(1.0, float(np.abs(vector).sum()))
    return bool(np.isclose(vector.sum(), 0.0, atol=tolerance, rtol=0.0))


def validate_source_sink_vector(
    values: np.ndarray,
    n_cells: int,
    context: str,
) -> np.ndarray:
    try:
        vector = np.asarray(values, dtype=float)
    except (TypeError, ValueError) as exc:
        raise TypeError(f"{context} must contain numeric values") from exc

    if vector.ndim == 2 and vector.shape == (n_cells, 1):
        vector = vector[:, 0]
    elif vector.ndim != 1:
        raise ValueError(
            f"{context} must be one-dimensional or have shape ({n_cells}, 1)"
        )

    if vector.shape[0] != n_cells:
        raise ValueError(
            f"Size mismatch between {context} ({vector.shape[0]}) and graph ({n_cells})"
        )
    if not np.isfinite(vector).all():
        raise ValueError(f"{context} must contain only finite values")

    if not _sums_to_zero(vector):
        raise ValueError(f"The values in {context} must sum to zero")
    return vector


def pseudotime_components(
    graph: csr_matrix,
    selected_cell_indices: np.ndarray | None,
    component_policy: Literal["largest", "sources", "error"],
    *,
    source_cells: np.ndarray | None = None,
) -> tuple[np.ndarray, tuple[int, ...], int]:
    """Number a graph's connected components and choose the one to score.

    Components are numbered by decreasing size. Components of equal size are
    numbered in the order of the smallest selected cell index that each
    holds, or of its first row when the indices are None, then of SciPy's
    component labels, so component 0 is the one that ``"largest"`` scores.
    ``"sources"`` scores the component that holds the most of
    ``source_cells``, a boolean mask that it requires, and a tie goes to the
    lower number. ``"error"`` refuses a graph of more than one component.

    Returns:
        Each cell's component number, the components' cell counts in number
        order, and the number of the scored component.
    """
    if component_policy not in _COMPONENT_POLICIES:
        raise ValueError("component_policy must be 'largest', 'sources' or 'error'")
    n_cells = graph.shape[0]
    if graph.shape[1] != n_cells or (
        selected_cell_indices is not None and len(selected_cell_indices) != n_cells
    ):
        raise ValueError(
            "The graph must be square with one row per selected cell index"
        )
    if component_policy == "sources":
        if source_cells is None:
            raise ValueError("component_policy='sources' needs the source cells")
        source_cells = np.asarray(source_cells)
        if source_cells.dtype != np.bool_ or source_cells.shape != (graph.shape[0],):
            raise ValueError(
                "source_cells must be a boolean mask with one entry per graph row"
            )
        if not source_cells.any():
            raise ValueError(
                "component_policy='sources' needs at least one source cell: a "
                "source label or a negative ss_vec value"
            )
    elif source_cells is not None:
        raise ValueError("source_cells applies only to component_policy='sources'")

    n_components, labels = connected_components(
        graph,
        directed=False,
        return_labels=True,
    )
    sizes = np.bincount(labels, minlength=n_components)
    if selected_cell_indices is None:
        selected_cell_indices = np.arange(n_cells)
    smallest_index = np.full(n_components, np.iinfo(np.int64).max, dtype=np.int64)
    np.minimum.at(
        smallest_index,
        labels,
        np.asarray(selected_cell_indices, dtype=np.int64),
    )
    # Sort by decreasing size, then smallest selected index, then label.
    order = np.lexsort((np.arange(n_components), smallest_index, -sizes))
    numbers = np.empty(n_components, dtype=np.int64)
    numbers[order] = np.arange(n_components, dtype=np.int64)
    component = numbers[labels]
    component_sizes = tuple(int(size) for size in sizes[order])
    if n_components > 1 and component_policy == "error":
        raise ValueError(
            f"The selected graph has {n_components} connected components with "
            f"sizes {describe_component_sizes(component_sizes)}"
        )
    scored = 0
    if component_policy == "sources":
        source_counts = np.bincount(component[source_cells], minlength=n_components)
        scored = int(np.argmax(source_counts))
    return component, component_sizes, scored


def component_numbering_bytes(
    n_cells: int, graph_bytes: int, n_entries: int, *, subgraph: bool = False
) -> int:
    """Return the most bytes that numbering a graph's components holds beside the graph.

    The graph is a SciPy CSR matrix of ``n_cells`` cells, with at most
    ``n_entries`` stored entries of float32 or float64 weights, that takes
    ``graph_bytes``. :func:`pseudotime_components` passes it to SciPy's
    ``connected_components``. SciPy 1.16, the oldest release that CyteArc
    supports, casts float32 weights to float64, copies the cast graph's
    transpose and its index arrays, and labels each cell with an int32: three
    copies of the graph and 4 bytes more for each entry. Later releases copy
    less. The numbering then keeps an int64 for each cell. ``subgraph``
    numbers the components of the subgraph that some of the graph's cells
    induce, which is taken from the graph in two steps, its rows and then
    their columns, each a copy of at most the graph, with up to 24 bytes for
    each cell beside them.
    """
    numbering = 3 * graph_bytes + 4 * n_entries + 12 * n_cells
    return numbering + 12 * n_cells if subgraph else numbering


def pseudotime_solve_bytes(
    n_cells: int, n_entries: int, *, method: str, n_modes: int
) -> int:
    """Return the most bytes that solving for a pseudotime holds beside its graph.

    The graph has ``n_cells`` cells and at most ``n_entries`` stored entries.
    :func:`pba_potential`, ``method="untruncated"``, copies the graph with
    float64 weights, as a graph stored with float32 weights needs, numbers
    its components, which SciPy 1.16 does on a copy of its transpose and its
    index arrays, and then holds the right-hand side and the vectors of the
    solve, 21 a cell. ``method="truncated"`` builds the transposed random-walk Laplacian,
    a float64 copy of the graph and its difference from the identity, and
    ARPACK's Lanczos basis of ``max(2 * n_modes + 1, 20)`` vectors, at most
    one a cell, beside its own vectors, then the ``n_modes`` singular vectors
    on each side, which the potential copies once more.
    """
    cells, entries = int(n_cells), int(n_entries)
    weights = 12 * entries + 4 * (cells + 1)
    if method == "untruncated":
        return weights + max(weights + 4 * entries + 20 * cells, 21 * 8 * cells)
    if method != "truncated":
        raise ValueError("method must be 'untruncated' or 'truncated'")
    basis = min(cells, max(2 * int(n_modes) + 1, 20))
    laplacian = 2 * weights + 12 * cells
    return laplacian + 8 * cells * (basis + 8) + 4 * 8 * cells * int(n_modes)


def pseudotime_working_bytes(
    n_cells: int,
    graph_bytes: int,
    n_entries: int,
    *,
    subgraph: bool,
    method: str,
    n_modes: int,
    snapshot_bytes: int,
) -> int:
    """Return the most bytes that scoring a pseudotime holds beside its loaded graph.

    The graph takes ``graph_bytes`` for ``n_cells`` cells and at most
    ``n_entries`` entries. Scoring numbers the components of the graph, or of
    the subgraph of some of its cells, as :func:`component_numbering_bytes`
    states, and keeps each cell's component and whether it is scored, 9
    bytes a cell. It takes the scored component's graph in two steps, each a
    copy of at most the graph, and keeps it beside the graph while it
    resolves the ``snapshot_bytes`` of an ``ss_vec`` snapshot and while it
    solves, as :func:`pseudotime_solve_bytes` states.
    """
    numbering = component_numbering_bytes(
        n_cells, graph_bytes, n_entries, subgraph=subgraph
    )
    solve = pseudotime_solve_bytes(n_cells, n_entries, method=method, n_modes=n_modes)
    return 9 * int(n_cells) + max(
        numbering,
        2 * int(graph_bytes),
        int(graph_bytes) + max(int(snapshot_bytes), solve),
    )


def select_pseudotime_component(
    graph: csr_matrix,
    selected_cell_indices: np.ndarray,
    component_policy: Literal["largest", "sources", "error"],
    *,
    source_cells: np.ndarray | None = None,
) -> tuple[np.ndarray, list[int]]:
    """Return the cells of the component to score and every component's size.

    :func:`pseudotime_components` chooses the component. The sizes are listed
    largest first.
    """
    component, component_sizes, scored = pseudotime_components(
        graph,
        selected_cell_indices,
        component_policy,
        source_cells=source_cells,
    )
    return np.asarray(component == scored, dtype=bool), list(component_sizes)


def random_walk_laplacian_transpose(graph: csr_matrix) -> csr_matrix:
    # Degrees summed in float32 round by enough to lift the null mode off zero, and
    # with it the modes of weakly joined parts.
    degree = np.asarray(graph.astype(np.float64).sum(axis=1)).ravel()
    if np.any(degree <= 0):
        raise ValueError("graph contains isolated cells")
    n_cells = graph.shape[0]
    inverse_degree = inverse_degree_diagonal(degree)
    identity = csr_matrix(
        (np.ones(n_cells), (range(n_cells), range(n_cells))),
        shape=(n_cells, n_cells),
    )
    return identity - graph.dot(inverse_degree)


def _solver_bounds(
    solver_tol: float | None,
    max_iterations: int | None,
) -> tuple[float | None, int | None]:
    """Check a potential solve's tolerance and iteration bound, either None."""
    if solver_tol is not None:
        solver_tol = float_argument(solver_tol, "solver_tol")
        if not 0.0 < solver_tol < 1.0:
            raise ValueError("solver_tol must be greater than 0 and less than 1")
    if max_iterations is not None:
        max_iterations = integer_argument(max_iterations, "max_iterations", minimum=1)
    return solver_tol, max_iterations


def _product_bound(n_cells: int, n_modes: int, max_iterations: int) -> int:
    """Return the most Laplacian products of a solve within ``max_iterations``.

    ARPACK builds its first Lanczos basis of SciPy's default size,
    ``min(n_cells, max(2 * n_modes + 1, 20))``, with one product of ``L Lᵀ``
    more than the basis holds, and each restart adds at most
    ``basis - n_modes`` products; fewer once some modes converge. Each
    product of ``L Lᵀ`` takes two of the Laplacian.
    """
    basis = min(n_cells, max(2 * n_modes + 1, 20))
    return 2 * (1 + basis + max_iterations * (basis - n_modes))


class _SolveProgress:
    """Count the operator products of an iterative solve and report them.

    ``limit`` holds the solve's ``max_iterations`` and the most products
    they allow, or is None for an unbounded solve. A progress bar counts the
    products against that most, or without a total when the solve is
    unbounded, and an INFO record reports them every
    ``_PROGRESS_INTERVAL_SECONDS``. ``solving`` names what the solve finds,
    such as ``"for 30 singular modes"``. ``title`` heads the bar, ``call``
    heads the records, ``unit`` names what is counted, and ``bound`` names
    the argument that ``limit`` holds, or None to leave it out of the
    records; the defaults are those of a pseudotime solve.
    """

    def __init__(
        self,
        n_cells: int,
        solving: str,
        limit: tuple[int, int] | None,
        *,
        title: str = "Pseudotime solve",
        call: str = "Pseudotime scoring",
        unit: str = "operator products",
        bound: str | None = "max_iterations",
    ) -> None:
        self.products = 0
        self._n_cells = n_cells
        self._solving = solving
        self._limit = limit
        self._call = call
        self._unit = unit
        self._bound = bound
        if limit is None:
            # Without a total, the bar shows the count and its rate.
            self._bar = tqdmbar(
                desc=title,
                bar_format=f"{{desc}}: {{n_fmt}} {unit} [{{elapsed}}, {{rate_fmt}}]",
            )
        else:
            self._bar = tqdmbar(total=limit[1], desc=title)
        self._started = self._recorded = self._shown = time.monotonic()
        self._shown_products = 0

    def add_product(self) -> None:
        self.products += 1
        now = time.monotonic()
        if now - self._shown >= _BAR_INTERVAL_SECONDS:
            self._show(now)
        if now - self._recorded >= _PROGRESS_INTERVAL_SECONDS:
            self._recorded = now
            self._record(now)

    def _show(self, now: float) -> None:
        self._bar.update(self.products - self._shown_products)
        self._shown_products = self.products
        self._shown = now

    def _record(self, now: float) -> None:
        if self._limit is None:
            count = f"{self.products} {self._unit}"
            bound = "; set max_iterations to bound the solve"
        else:
            max_iterations, most = self._limit
            count = f"{self.products} of at most {most} {self._unit}"
            bound = "" if self._bound is None else f" ({self._bound}={max_iterations})"
        logger.info(
            f"{self._call}: {count} after {now - self._started:.0f} s, "
            f"solving {self._solving} of {self._n_cells} cells{bound}"
        )

    def close(self, converged: bool) -> None:
        """Show the last count, or a full bar when a bounded solve converged."""
        try:
            if converged and self._limit is not None:
                self._bar.update(max(0, self._limit[1] - self._shown_products))
            else:
                self._show(time.monotonic())
        finally:
            self._bar.close()


def _counted_operator(
    laplacian_transpose: csr_matrix,
    progress: _SolveProgress,
) -> LinearOperator:
    """Wrap the Laplacian so that each product with a vector is counted.

    The products are those of SciPy's own operator for the matrix, so the
    solve computes exactly what it computes on the matrix.
    """
    operator = aslinearoperator(laplacian_transpose)

    def matvec(values: np.ndarray) -> np.ndarray:
        progress.add_product()
        return np.asarray(operator.matvec(values))

    def rmatvec(values: np.ndarray) -> np.ndarray:
        progress.add_product()
        return np.asarray(operator.rmatvec(values))

    return LinearOperator(
        shape=operator.shape,
        matvec=matvec,
        rmatvec=rmatvec,
        matmat=operator.matmat,
        rmatmat=operator.rmatmat,
        dtype=operator.dtype,
    )


def truncated_pba_potential(
    laplacian_transpose: csr_matrix,
    n_singular_vals: int,
    random_seed: int,
    source_sink: np.ndarray,
    *,
    solver_tol: float | None = None,
    max_iterations: int | None = None,
) -> np.ndarray:
    """Return the population balance potential of the smallest singular modes.

    The potential keeps the ``n_singular_vals - 1`` smallest nonzero singular
    modes of the pseudoinverse that ``pba_potential`` applies in full; it
    is the potential of ``method="truncated"``. SciPy's ``svds`` finds the
    ``n_singular_vals`` smallest singular values of the transposed
    random-walk Laplacian, the null mode included, with ARPACK's Lanczos
    solve. ``solver_tol`` is their relative tolerance,
    machine precision when None, and ``max_iterations`` bounds the solve's
    implicit restarts, ten per cell when None; both defaults are SciPy's. A
    looser tolerance can end the search before it finds the smallest singular
    values, so the potential can lose modes; a result without the null mode
    is refused. The solve advances a progress bar with its products of the
    Laplacian and its transpose, and logs their count at INFO level every 30
    seconds.

    Raises:
        PseudotimeConvergenceError: If the solve reaches ``max_iterations``
            before every mode converges.
    """
    solver_tol, max_iterations = _solver_bounds(solver_tol, max_iterations)
    random_state = np.random.RandomState(random_seed)
    initial_vector = random_state.rand(laplacian_transpose.shape[0])
    logger.debug(
        f"Pseudotime scoring: calculating SVD "
        f"(shape={laplacian_transpose.shape}, nnz={laplacian_transpose.nnz}, "
        f"k={n_singular_vals})"
    )
    n_cells = int(laplacian_transpose.shape[0])
    progress = _SolveProgress(
        n_cells,
        f"for {n_singular_vals} singular modes",
        None
        if max_iterations is None
        else (
            max_iterations,
            _product_bound(n_cells, n_singular_vals, max_iterations),
        ),
    )
    converged = False
    try:
        left_vectors, singular_values, right_vectors_t = svds(
            _counted_operator(laplacian_transpose, progress),
            k=n_singular_vals,
            which="SM",
            v0=initial_vector,
            # SciPy's defaults are 0, machine precision, and ten restarts per cell.
            tol=0.0 if solver_tol is None else solver_tol,
            maxiter=max_iterations,
        )
        converged = True
    except ArpackNoConvergence as exc:
        # ARPACK stops only once its restarts reach the bound.
        bound = 10 * n_cells if max_iterations is None else max_iterations
        raise PseudotimeConvergenceError(
            method="truncated",
            n_cells=n_cells,
            n_modes=n_singular_vals,
            converged_modes=len(exc.eigenvalues),
            restarts=bound,
            operator_products=progress.products,
            max_iterations=bound,
            solver_tol=solver_tol,
        ) from exc
    finally:
        progress.close(converged)

    order = np.argsort(singular_values)
    singular_values = singular_values[order]
    left_vectors = left_vectors[:, order]
    right_vectors = right_vectors_t[order, :].T

    rank_tolerance = (
        max(laplacian_transpose.shape)
        * np.finfo(singular_values.dtype).eps
        * max(1.0, float(singular_values.max()))
    )
    if singular_values[0] > max(1e-8, rank_tolerance):
        message = (
            "The truncated solve did not find the null mode of the graph's Laplacian, "
            "which it can miss for some start vectors; set another random_seed"
        )
        if solver_tol is not None:
            # A loose tolerance lets the unshifted search stop before it
            # finds the smallest singular values.
            message += f", or lower solver_tol={solver_tol} or leave it unset"
        raise ValueError(message)
    if np.any(singular_values[1:] <= rank_tolerance):
        raise ValueError(
            "The graph Laplacian contains additional near-zero singular modes"
        )

    inverse_singular_values = 1.0 / singular_values[1:]
    left_vectors = left_vectors[:, 1:]
    right_vectors = right_vectors[:, 1:]
    return np.asarray(
        left_vectors
        @ (inverse_singular_values * (right_vectors.T @ source_sink).ravel())
    )


def _conjugate_gradients(
    matrix: Callable[[np.ndarray], np.ndarray],
    right_hand_side: np.ndarray,
    tolerance: float,
    max_iterations: int,
) -> tuple[np.ndarray, float, bool]:
    """Solve ``A x = b`` for a symmetric positive definite ``A`` by conjugate gradients.

    Each step shrinks the energy ``e.(A e)`` of the error ``e`` of ``x``. A
    potential that is wrong across a weak link stands out there, and hardly in
    the residual ``b - A x``.

    The solve ends once the residual is at most ``tolerance`` times ``x``, by
    their Euclidean norms. It also ends once the eigenvalue of ``A`` along ``x``,
    ``b.x / x.x``, is so small that rounding alone leaves ``x`` more uncertain
    than ``_MOST_SOLUTION_ERROR``.

    Returns:
        ``x``; the smallest eigenvalue of the tridiagonal matrix that the steps
        build, which comes down to the smallest one of ``A`` along ``b``; and
        whether the solve ended before ``max_iterations`` did.
    """
    least_eigenvalue = float(np.finfo(np.float64).eps) / _MOST_SOLUTION_ERROR
    solution = np.zeros_like(right_hand_side)
    residual = right_hand_side.copy()
    direction = right_hand_side.copy()
    left = float(residual @ residual)
    along_solution = 0.0
    steps: list[float] = []
    ratios: list[float] = []
    ended = False
    for _ in range(max_iterations):
        image = matrix(direction)
        curvature = float(direction @ image)
        if not curvature > 0.0:
            # Rounding leaves nothing of the matrix along this direction.
            return solution, 0.0, True
        step = left / curvature
        solution += step * direction
        residual -= step * image
        along_solution += step * left
        previous, left = left, float(residual @ residual)
        steps.append(step)
        ratios.append(left / previous)
        size = float(solution @ solution)
        if (
            left <= tolerance * tolerance * size
            or along_solution <= least_eigenvalue * size
        ):
            ended = True
            break
        direction *= ratios[-1]
        direction += residual
    step_sizes, shares = np.array(steps), np.array(ratios[:-1])
    diagonal = 1.0 / step_sizes
    diagonal[1:] += shares / step_sizes[:-1]
    smallest = eigvalsh_tridiagonal(
        diagonal, np.sqrt(shares) / step_sizes[:-1], select="i", select_range=(0, 0)
    )
    return solution, float(smallest[0]), ended


def pba_potential(
    graph: spmatrix | sparray,
    source_sink: np.ndarray,
    *,
    solver_tol: float | None = None,
    max_iterations: int | None = None,
) -> np.ndarray:
    """Return the population balance potential of a graph over all of its modes.

    The potential is ``pinv(L) R``, the minimum-norm least-squares solution
    of ``L V = R`` for the random-walk Laplacian ``L = I - D^-1 W`` of the
    symmetric graph ``W`` with degrees ``D``, and the source-sink vector
    ``R``. Population balance analysis defines the potential as
    ``1/2 pinv(L) R`` (Weinreb et al. 2018). The range of ``L`` is orthogonal
    to the degree vector, so ``R`` first loses its component along it, as the
    pseudoinverse drops it. ``L V = R`` is then ``L_sym (D^1/2 V) = D^1/2 R``
    for the symmetric Laplacian ``L_sym = I - D^-1/2 W D^-1/2``. Its null mode
    takes the eigenvalue 1, which leaves the solution as it is and makes the
    matrix positive definite, so conjugate gradients solves it. The potential is
    centered at zero, as the pseudoinverse centers it.

    The solve stops once its residual falls below ``solver_tol`` times its
    solution. None, the default, solves to machine precision.
    ``max_iterations`` bounds the iterations, one product with ``L_sym`` each,
    ten per cell when None. The solve advances a progress bar with its products
    and logs their count at INFO level every 30 seconds.

    The relative error of a solution ``x`` is at most ``|r| / (w |x|)``, with its
    residual ``r`` and the smallest eigenvalue ``w`` that the solve meets. A
    potential whose bound is above 3% is refused. That happens where parts of a
    graph are joined only by links too weak for float64 arithmetic: about 1e-13
    of the other weights for each cell of the graph, such as 4e-11 among 400
    cells and 6e-9 among 60,000.

    The bound misses an error that the solve does not meet: with a set
    ``solver_tol``, in a weakly joined part that receives less than about 100
    times ``solver_tol`` of what the sources send. Weights that span more than
    1e16 are beyond float64, and can let a wrong potential pass.

    Raises:
        TypeError: If the graph is not a SciPy sparse matrix.
        ValueError: If the graph is not square, symmetric or connected, or
            holds isolated cells, ``source_sink`` does not hold one finite
            value per cell, or the solution is not accurate enough.
        PseudotimeConvergenceError: If the solve reaches ``max_iterations``
            before it meets ``solver_tol``.
    """
    solver_tol, max_iterations = _solver_bounds(solver_tol, max_iterations)
    if not issparse(graph):
        raise TypeError("graph must be a SciPy sparse matrix")
    if graph.shape[0] != graph.shape[1]:
        raise ValueError("graph must be square")
    n_cells = int(graph.shape[0])
    values = np.asarray(source_sink, dtype=np.float64)
    if values.shape != (n_cells,) or not np.isfinite(values).all():
        raise ValueError(
            f"source_sink must hold one finite value for each of the {n_cells} "
            "cells of the graph"
        )
    weights = graph.tocsr()
    if weights.dtype != np.float64:
        weights = weights.astype(np.float64)
    degree = np.asarray(weights.sum(axis=1), dtype=np.float64).ravel()
    if np.any(degree <= 0):
        raise ValueError("graph contains isolated cells")
    n_components = connected_components(weights, directed=False, return_labels=False)
    if n_components > 1:
        # Each component adds a null mode to L, so the pseudoinverse would
        # leave the potentials of the components unrelated.
        raise ValueError(
            f"graph must be connected, but it has {n_components} connected "
            "components; score one component at a time"
        )
    magnitude = float(np.abs(values).max(initial=0.0))
    if magnitude == 0.0:
        return np.zeros(n_cells)
    # The potential is linear in R, so the solve takes R scaled to a largest
    # magnitude of 1, which none of its products can overflow.
    unit = values / magnitude
    projected = unit - degree * float(degree @ unit) / float(degree @ degree)
    if np.abs(projected).max() <= n_cells * np.finfo(np.float64).eps:
        # R lies along the degrees, and only rounding is left of it.
        return np.zeros(n_cells)
    sqrt_degree = np.sqrt(degree)
    inverse_sqrt_degree = 1.0 / sqrt_degree
    right_hand_side = sqrt_degree * projected

    volume = float(degree.sum())

    def laplacian(vector: np.ndarray) -> np.ndarray:
        # The null mode, along sqrt_degree, gets the eigenvalue 1 in place of 0. The
        # right-hand side has no part along it, so the solution is the same.
        return np.asarray(
            vector
            - inverse_sqrt_degree * weights.dot(inverse_sqrt_degree * vector)
            + sqrt_degree * (float(sqrt_degree @ vector) / volume)
        )

    progress = _SolveProgress(
        n_cells,
        "for the untruncated potential",
        None
        if max_iterations is None
        else (max_iterations, max_iterations + _SYMMETRY_CHECK_PRODUCTS),
    )

    def counted(vector: np.ndarray) -> np.ndarray:
        progress.add_product()
        return laplacian(vector)

    logger.debug(
        f"Pseudotime scoring: solving for the untruncated potential "
        f"(cells={n_cells}, nnz={weights.nnz})"
    )
    rounding = float(np.finfo(np.float64).eps)
    most = 10 * n_cells if max_iterations is None else max_iterations
    converged = False
    try:
        # A symmetric A has (A b).(A b) = b.(A (A b)). The margin lets differences
        # from rounding pass, such as those of weights in float32.
        image = counted(right_hand_side)
        square = float(image @ image)
        mirrored = float(right_hand_side @ counted(image))
        if abs(square - mirrored) > rounding ** (1 / 3) * square:
            raise ValueError(
                "graph must be symmetric, with the same weight on each edge in "
                "both directions"
            )
        solution, eigenvalue, converged = _conjugate_gradients(
            counted, right_hand_side, max(solver_tol or 0.0, rounding), most
        )
    finally:
        progress.close(converged)
    residual = float(np.linalg.norm(right_hand_side - laplacian(solution)))
    if not converged:
        raise PseudotimeConvergenceError(
            method="untruncated",
            n_cells=n_cells,
            operator_products=progress.products,
            max_iterations=most,
            solver_tol=solver_tol,
            relative_residual=residual / float(np.linalg.norm(right_hand_side)),
        )
    size = float(np.linalg.norm(solution))
    error = residual / (eigenvalue * size) if eigenvalue * size > 0.0 else np.inf
    if error > _MOST_SOLUTION_ERROR:
        tolerance = "" if solver_tol is None else f" at solver_tol={solver_tol:g}"
        raise ValueError(
            f"The bound on the potential's relative error is {error:.2g}{tolerance}, "
            f"above the {_MOST_SOLUTION_ERROR} that pseudotime scoring accepts. "
            + ("Lower solver_tol or leave it unset. " if tolerance else "")
            + "One possible cause is that only links too weak for float64 arithmetic "
            "join parts of the graph; then select the cells of one part and score them "
            "on their own"
        )
    potential = solution * inverse_sqrt_degree
    potential -= potential.mean()
    return np.asarray(potential * magnitude)


@dataclass(frozen=True, slots=True, eq=False)
class ScoredComponent:
    """The connected component that a pseudotime scores, and its source-sink vector.

    ``cells`` marks the component's cells among the graph's. ``graph`` is the
    graph of those cells alone, and ``source_sink_vector`` holds a value for
    each of them.
    """

    cells: np.ndarray
    graph: csr_matrix
    source_sink_vector: np.ndarray


def choose_scored_component(
    graph: csr_matrix,
    source_sink: pd.Series | np.ndarray,
    *,
    sources: list[Any],
    sinks: list[Any],
    component_policy: Literal["largest", "sources", "error"],
) -> ScoredComponent:
    """Choose the component that a pseudotime scores, and its source-sink vector.

    ``source_sink`` is a Series of the cells' labels, of which ``sources`` and
    ``sinks`` name some, or an array of the cells' source-sink values. The
    caller has checked it over all of the graph's cells with
    :func:`validate_source_sink_labels` or :func:`validate_source_sink_vector`.
    Labels are balanced over the component's cells. Values that do not sum to
    zero there are kept, with a warning: the potential leaves out the part that
    cannot be balanced, as the pseudoinverse does.

    Raises:
        ValueError: If the component holds fewer than 4 cells, or its
            source-sink values are all the same.
        SourceSinkLabelsError: If no cell of the component holds a source or
            sink label.
    """
    source_cells = None
    if component_policy == "sources":
        source_cells = (
            source_sink.isin(sources).to_numpy(dtype=bool)
            if isinstance(source_sink, pd.Series)
            else source_sink < 0
        )
    component, component_sizes, scored = pseudotime_components(
        graph, None, component_policy, source_cells=source_cells
    )
    cells = component == scored
    scored_graph = (graph if cells.all() else graph[cells][:, cells]).tocsr()
    n_cells = int(scored_graph.shape[0])
    if len(component_sizes) > 1:
        chosen = (
            "the component that holds the most source cells,"
            if component_policy == "sources"
            else "the largest component"
        )
        logger.warning(
            f"The graph has {len(component_sizes)} connected components, with sizes "
            f"{describe_component_sizes(component_sizes)}. Scoring {chosen} with "
            f"{n_cells} cells; the other {len(cells) - n_cells} cells get NaN"
        )
    if n_cells < 4:
        raise ValueError(
            "Pseudotime scoring needs at least 4 connected cells, but the scored "
            f"component has {n_cells}"
        )
    if isinstance(source_sink, pd.Series):
        labels = source_sink.iloc[np.flatnonzero(cells)].reset_index(drop=True)
        validate_source_sink_labels(
            labels,
            sources,
            sinks,
            "the scored component",
            missing_from="scored component",
            component_sizes=component_sizes,
        )
        vector = validate_source_sink_vector(
            make_source_sink_vector(labels, sources, sinks),
            n_cells,
            "generated source/sink vector",
        )
    else:
        vector = source_sink[cells]
        if vector.min() == vector.max():
            raise ValueError(
                f"ss_vec has the same value, {vector[0]:g}, for each of the {n_cells} "
                "scored cells, so it marks no source and no sink among them"
            )
        if not _sums_to_zero(vector):
            logger.warning(
                f"The values in ss_vec sum to {vector.sum():.6g} over the {n_cells} "
                "scored cells, not to zero. They are scored without the part that "
                "cannot be balanced there"
            )
    return ScoredComponent(cells, scored_graph, vector)


def solve_pseudotime(
    component: ScoredComponent,
    *,
    method: Literal["untruncated", "truncated"],
    n_singular_vals: int | None,
    random_seed: int | None,
    solver_tol: float | None,
    max_iterations: int | None,
    min_max_norm_ptime: bool,
) -> np.ndarray:
    """Return the pseudotime of a graph's cells, NaN outside its scored component.

    Raises:
        ValueError: If the potential is constant or not finite.
        PseudotimeConvergenceError: If the solve reaches ``max_iterations``
            before it converges.
    """
    # A sparse solve's vector operations gain little from more BLAS threads, can take
    # several times as long on many, and round differently on each count.
    with process_thread_limit(1, user_api="blas"):
        if method == "untruncated":
            potential = pba_potential(
                component.graph,
                component.source_sink_vector,
                solver_tol=solver_tol,
                max_iterations=max_iterations,
            )
        else:
            assert n_singular_vals is not None and random_seed is not None
            n_cells = int(component.graph.shape[0])
            n_modes = min(n_singular_vals, n_cells - 1)
            if n_modes != n_singular_vals:
                logger.warning(
                    f"Reducing n_singular_vals from {n_singular_vals} to {n_modes}, "
                    "because it must be smaller than the number of scored cells "
                    f"({n_cells})"
                )
            logger.debug("Pseudotime scoring: constructing Laplacian")
            potential = truncated_pba_potential(
                random_walk_laplacian_transpose(component.graph),
                n_modes,
                random_seed,
                component.source_sink_vector,
                solver_tol=solver_tol,
                max_iterations=max_iterations,
            )
    if not np.isfinite(potential).all():
        raise ValueError("Pseudotime calculation produced non-finite values")
    value_range = float(np.ptp(potential))
    # The potential spans at least the part of the vector that it balances, so a range
    # this far below the vector is the rounding of a potential that is zero.
    if value_range <= 1e-10 * float(np.abs(component.source_sink_vector).max()):
        raise ValueError("Pseudotime calculation produced a constant potential")
    if min_max_norm_ptime:
        potential = np.clip((potential - potential.min()) / value_range, 0.0, 1.0)
        if not np.isfinite(potential).all():
            raise ValueError("Pseudotime normalization produced non-finite values")
    pseudotime = np.full(component.cells.shape[0], np.nan, dtype=float)
    pseudotime[component.cells] = potential
    return pseudotime


def _own_graph(graph: csr_matrix) -> csr_matrix:
    """Return a float64 copy of a symmetric graph in canonical format, or refuse it.

    Duplicate entries are summed and stored zeros dropped: SciPy's component
    search follows a stored zero as an edge, and the walk does not. The
    caller's matrix is only read, since SciPy trims the arrays of a matrix
    whose format it checks, which another thread that shares it would see. The
    copy is checked before its entries are summed, which SciPy's own cast to
    float64 would do first.
    """
    if isinstance(graph, csr_matrix) and graph.data.dtype.kind in "buif":
        weights = graph.data.astype(np.float64)
        try:
            graph = csr_matrix(
                (weights, graph.indices.copy(), graph.indptr.copy()), shape=graph.shape
            )
        except ValueError as exc:
            raise ValueError("graph has invalid CSR structure") from exc
    validate_graph_weights(graph)
    if graph.shape[0] != graph.shape[1]:
        raise ValueError(
            "graph must be square, with a row and a column for each cell, but its "
            f"shape is {graph.shape}"
        )
    graph.sum_duplicates()
    graph.eliminate_zeros()
    if csr_symmetry_error(graph.indptr, graph.indices, graph.data, True):
        raise ValueError(
            "graph must be symmetric, with the same weight on each edge in both "
            "directions; (graph + graph.T) / 2 removes differences due to rounding"
        )
    return graph


def compute_pseudotime(
    graph: csr_matrix,
    *,
    method: Literal["untruncated", "truncated"] = "untruncated",
    n_singular_vals: int | None = None,
    source_sink: Any = None,
    sources: list[Any] | None = None,
    sinks: list[Any] | None = None,
    ss_vec: Any = None,
    min_max_norm_ptime: bool = True,
    random_seed: int | None = None,
    component_policy: Literal["largest", "sources", "error"] = "largest",
    solver_tol: float | None = None,
    max_iterations: int | None = None,
) -> np.ndarray:
    """Order a graph's cells from their sources to their sinks, without a store.

    The pseudotime is that of ``ds.trajectory.pseudotime``, which computes it
    with the same code: the potential of population balance analysis (Weinreb
    et al. 2018) on one connected component of the graph. Pass either
    ``source_sink`` with ``sources``, ``sinks`` or both, or ``ss_vec``. The
    graph's rows are the cells, so both are read by position.

    Args:
        graph: Symmetric neighbor graph of the cells, with finite, non-negative
            weights. Duplicate entries are summed, and a cell's edge to itself
            counts as a weight of the walk.
        method: The potential, ``"untruncated"`` over all modes of the graph's
            Laplacian or ``"truncated"`` over the smallest ones.
        n_singular_vals: Number of smallest singular modes, including the null
            mode, for ``method="truncated"`` only, which takes 30 when it is
            None. A component of at most ``n_singular_vals`` cells takes one
            fewer than its cells, with a warning.
        source_sink: Label of each cell, such as its cluster.
        sources: Labels of the cells where the trajectory starts.
        sinks: Labels of the cells where it ends. The unlabeled cells balance
            the source and sink cells.
        ss_vec: Value of each cell, negative for sources and positive for
            sinks, which sum to zero. Values that do not sum to zero over the
            scored component alone are scored with a warning.
        min_max_norm_ptime: Whether to scale the scored cells' values to
            between 0 and 1.
        random_seed: Seed of the truncated solve's start vector, for
            ``method="truncated"`` only, which takes 4444 when it is None.
        component_policy: The component to score in a disconnected graph:
            ``"largest"``, the first of equal ones by row, ``"sources"``, the
            one with the most source cells, or ``"error"`` to refuse the graph.
        solver_tol: Tolerance of the solve, machine precision when None. An
            untruncated potential that can be off by more than 3% is refused,
            but a set tolerance can hide an error in a weakly joined part that
            receives little of what the sources send.
        max_iterations: Bound of the solve, ten iterations, or ten restarts of
            the truncated solve, per cell when None.

    Returns:
        The pseudotime of each cell, NaN outside the scored component.

    Raises:
        TypeError: If ``graph`` is not a ``scipy.sparse.csr_matrix`` of real
            numbers, or another argument has the wrong type.
        ValueError: If the graph or another argument cannot be scored; the
            message names it.
        SourceSinkLabelsError: If no cell, or no cell of the scored component,
            holds a source or sink label.
        PseudotimeConvergenceError: If the solve reaches ``max_iterations``
            before it converges.
    """
    parameters = resolve_pseudotime_parameters(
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
    source_labels = list(parameters["sources"])
    sink_labels = list(parameters["sinks"])
    graph = _own_graph(graph)
    n_cells = int(graph.shape[0])
    cell_values: pd.Series | np.ndarray
    if ss_vec is None:
        if np.shape(source_sink) != (n_cells,):
            raise ValueError(
                f"source_sink must hold one label for each of the graph's {n_cells} "
                f"cells, but its shape is {np.shape(source_sink)}"
            )
        cell_values = pd.Series(label_array(source_sink))
        validate_source_sink_labels(
            cell_values, source_labels, sink_labels, "the selected cells"
        )
    else:
        cell_values = validate_source_sink_vector(ss_vec, n_cells, "ss_vec")
    component = choose_scored_component(
        graph,
        cell_values,
        sources=source_labels,
        sinks=sink_labels,
        component_policy=parameters["component_policy"],
    )
    return solve_pseudotime(
        component,
        method=parameters["method"],
        n_singular_vals=parameters["n_singular_vals"],
        random_seed=parameters["random_seed"],
        solver_tol=parameters["solver_tol"],
        max_iterations=parameters["max_iterations"],
        min_max_norm_ptime=parameters["min_max_norm_ptime"],
    )
