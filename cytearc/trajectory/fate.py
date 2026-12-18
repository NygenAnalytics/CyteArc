import math
from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, diags
from scipy.sparse.linalg import LinearOperator, gmres, splu

from ..neighbors.graph import _sparse_index_bytes, canonical_graph_copy
from ..utils.arguments import label_array, require_labels_match_their_text
from ..utils.compute import process_thread_limit
from ..utils.logging import logger
from ..utils.numba import njit
from .errors import SourceSinkLabelsError, describe_component_sizes
from .parameters import validate_fate_parameters
from .pseudotime import pseudotime_components

_GMRES_RESTART = 20
# The most pieces of cells that the coarse system of a walk holds, so that its
# factorization stays small.
_MOST_PIECES = 4096
# A link joins two cells into one piece when it carries at least this share of the
# largest link of each of them.
_STRONG_LINK = 0.25
# A solve gives up once this many restarts of GMRES together do not halve its residual.
_STALLED_RESTARTS = 5
# What holds the scores, in the errors of a map that does not say it.
_SCORES = "The scores that direct a fate map"


@njit(cache=True, inline="always")
def _log_biased_weight(
    weight: float,
    pseudotime_difference: float,
    beta: float,
) -> float:
    value = math.log(weight)
    if pseudotime_difference > 0.0 and beta > 0.0:
        exponent = beta * pseudotime_difference
        value += math.log(2.0) - exponent - math.log1p(math.exp(-exponent))
    return value


@njit(cache=True)
def _bias_and_normalize_rows(
    data: np.ndarray,
    indices: np.ndarray,
    indptr: np.ndarray,
    pseudotime: np.ndarray,
    absorbing: np.ndarray,
    beta: float,
) -> int:
    """Bias backward edges and normalize CSR rows in place."""
    isolated_transient_count = 0
    tiny = np.finfo(np.float64).tiny
    for row in range(pseudotime.shape[0]):
        maximum_log_weight = -math.inf
        for offset in range(indptr[row], indptr[row + 1]):
            col = indices[offset]
            if col == row:
                data[offset] = 0.0
                continue
            log_weight = _log_biased_weight(
                data[offset],
                pseudotime[row] - pseudotime[col],
                beta,
            )
            maximum_log_weight = max(maximum_log_weight, log_weight)

        if maximum_log_weight == -math.inf:
            if not absorbing[row]:
                isolated_transient_count += 1
            continue

        row_sum = 0.0
        for offset in range(indptr[row], indptr[row + 1]):
            col = indices[offset]
            if col == row:
                continue
            log_weight = _log_biased_weight(
                data[offset],
                pseudotime[row] - pseudotime[col],
                beta,
            )
            scaled_weight = math.exp(log_weight - maximum_log_weight)
            if scaled_weight == 0.0:
                scaled_weight = tiny
            data[offset] = scaled_weight
            row_sum += scaled_weight

        inverse_sum = 1.0 / row_sum
        for offset in range(indptr[row], indptr[row + 1]):
            data[offset] *= inverse_sum
    return isolated_transient_count


def sink_groups(labels: pd.Series, sinks: Sequence[Any]) -> np.ndarray:
    """Return the place of each cell's label among ``sinks``, or -1 for a cell of none.

    Labels match as those of a pseudotime's sources and sinks do.

    Raises:
        SourceSinkLabelsError: If no cell holds one of the sinks.
    """
    groups = np.full(len(labels), -1, dtype=np.int32)
    missing = []
    for place, sink in enumerate(sinks):
        matches = labels.isin([sink]).to_numpy(dtype=bool)
        groups[matches] = place
        if not matches.any():
            missing.append(sink)
    if missing:
        raise SourceSinkLabelsError(
            f"Sink labels were not found in the selected cells: {missing}",
            missing_sources=(),
            missing_sinks=missing,
            missing_from="labels",
        )
    return groups


def _scaled_range(values: np.ndarray) -> tuple[float, float, float]:
    """Return the scale of finite values, their scaled minimum and scaled range.

    Values above one in magnitude are divided by the largest magnitude, so the
    range of large values is compared with machine precision as a fraction.
    """
    minimum = float(values.min())
    maximum = float(values.max())
    scale = max(1.0, abs(minimum), abs(maximum))
    scaled_minimum = minimum / scale
    return scale, scaled_minimum, (maximum / scale) - scaled_minimum


def _normalize_pseudotime(values: np.ndarray) -> np.ndarray:
    try:
        pseudotime = np.asarray(values, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise TypeError("Pseudotime values must be numeric") from exc
    if pseudotime.ndim != 1:
        raise ValueError("Pseudotime values must be one-dimensional")
    if not np.isfinite(pseudotime).all():
        raise ValueError("Pseudotime values must be finite")
    scale, scaled_minimum, value_range = _scaled_range(pseudotime)
    if value_range <= np.finfo(np.float64).eps:
        raise ValueError("Pseudotime values must contain at least two distinct values")
    normalized = pseudotime / scale
    normalized -= scaled_minimum
    normalized /= value_range
    np.clip(normalized, 0.0, 1.0, out=normalized)
    return normalized


def direction_scores(
    values: Any,
    missing: np.ndarray | None,
    component: np.ndarray,
    *,
    name: str = "direction",
) -> np.ndarray:
    """Return a direction score of a graph's cells as float64, NaN where it scores none.

    A direction score orders the cells of a fate map's walk, higher meaning
    later, as a pseudotime does. It scores the cells whose value is
    present and finite. Those cells must make up whole connected components
    of the graph, as a pseudotime's scored cells do: each component's cells
    all hold a score, or none of them does.

    Args:
        values: One real value per cell of the graph.
        missing: True for each cell whose value is missing, or None.
        component: Each cell's connected component of the graph, a
            non-negative integer.
        name: The argument that holds the values, for the errors.

    Raises:
        TypeError: If the values are not real numbers.
        ValueError: If there is not one value per cell, no cell holds a
            finite value, or a component holds cells with a score and cells
            without one.
    """
    array = np.asarray(values)
    if array.dtype.kind not in "iuf":
        raise TypeError(
            f"{name} must hold real numbers, not values of dtype {array.dtype}"
        )
    n_cells = component.shape[0]
    if array.shape != (n_cells,):
        raise ValueError(
            f"{name} must hold one value for each of the graph's {n_cells} cells, "
            f"but its shape is {array.shape}"
        )
    scores = np.array(array, dtype=np.float64)
    unscored = ~np.isfinite(scores)
    if missing is not None:
        unscored |= np.asarray(missing, dtype=bool)
    if unscored.all():
        raise ValueError(f"{name} holds no finite value")
    scores[unscored] = np.nan
    n_components = int(component.max()) + 1
    unscored_cells = np.bincount(component[unscored], minlength=n_components)
    sizes = np.bincount(component, minlength=n_components)
    split = (unscored_cells > 0) & (unscored_cells < sizes)
    if split.any():
        raise ValueError(
            f"{name} holds no finite value for {int(unscored_cells[split].sum())} "
            f"of the {int(sizes[split].sum())} cells of graph components whose other "
            "cells have one. Give each cell of a component a finite value, or none "
            "of them"
        )
    return scores


def fate_map_cells(
    scores: np.ndarray,
    component: np.ndarray,
    sink_cells: np.ndarray,
    *,
    name: str = _SCORES,
) -> np.ndarray:
    """Return the cells that a fate map covers: the scored cells of components with a sink.

    ``scores`` holds each cell's pseudotime or direction score, NaN where it
    scores none, so that the scored cells make up whole connected components
    of the graph. A walk in a component without a sink cell is never
    absorbed, so its cells stay out of the map. The bias of the walk rescales
    the scores of the covered cells to [0, 1], so they need two distinct
    values.

    Args:
        scores: Each cell's score, NaN where it has none.
        component: Each cell's connected component of the graph.
        sink_cells: True for each cell that holds a sink label.
        name: What holds the scores, for the errors.

    Raises:
        ValueError: If no scored cell holds a sink label, or the scores of the
            covered cells are all equal.
    """
    scored = ~np.isnan(scores)
    holds_sink = np.zeros(int(component.max()) + 1, dtype=bool)
    holds_sink[component[scored & sink_cells]] = True
    covered = np.asarray(scored & holds_sink[component], dtype=bool)
    if not covered.any():
        raise ValueError("No scored cell holds a sink label")
    if _scaled_range(scores[covered])[2] <= np.finfo(np.float64).eps:
        raise ValueError(
            f"{name} must hold at least two distinct values in the graph "
            "components that hold a sink"
        )
    return covered


def choose_mapped_cells(
    scores: np.ndarray,
    component: np.ndarray,
    component_sizes: Sequence[int],
    groups: np.ndarray,
    sinks: Sequence[Any],
    *,
    scored_cells: str,
    name: str = _SCORES,
) -> np.ndarray:
    """Return the cells that :func:`fate_map_cells` covers, once each sink has a scored one.

    ``groups`` holds each cell's place among ``sinks``. ``scored_cells`` and
    ``name`` say in the errors which cells have a score and what holds it.

    Raises:
        SourceSinkLabelsError: If no scored cell holds one of the sinks.
        ValueError: If the scores of the covered cells are all equal.
    """
    scored_groups = set(np.unique(groups[~np.isnan(scores)]).tolist())
    unscored = [sink for place, sink in enumerate(sinks) if place not in scored_groups]
    if unscored:
        raise SourceSinkLabelsError(
            f"Sink labels were not found in {scored_cells}: {unscored}. The graph's "
            "connected components have sizes "
            f"{describe_component_sizes(component_sizes)}",
            missing_sources=(),
            missing_sinks=unscored,
            missing_from="scored component",
            component_sizes=component_sizes,
        )
    return fate_map_cells(scores, component, groups >= 0, name=name)


def cells_by_score(scores: np.ndarray, mapped: np.ndarray) -> np.ndarray:
    """Return the ``mapped`` cells by rising score, the order that a fate map solves in.

    The sweeps of the solve follow the pseudotime. In this order they run straight
    through memory, where neighbors of similar pseudotime lie close together, which
    takes half the time of an arbitrary order.
    """
    cells = np.flatnonzero(mapped)
    return np.asarray(cells[np.argsort(scores[cells], kind="stable")])


def graph_of_components(graph: csr_matrix, cells: np.ndarray) -> csr_matrix:
    """Return the graph of ``cells``, which make up whole components, in their order.

    No edge leaves a component, so renumbering the columns of the cells' rows
    takes no other copy of the weights.
    """
    rows = graph[cells]
    places = np.zeros(graph.shape[0], dtype=rows.indices.dtype)
    places[cells] = np.arange(cells.size, dtype=places.dtype)
    shape = (cells.size, cells.size)
    return csr_matrix((rows.data, places[rows.indices], rows.indptr), shape=shape)


def mapped_cells_graph(graph: csr_matrix, mapped: np.ndarray) -> csr_matrix:
    """Return the graph of the ``mapped`` cells, the graph itself when it maps them all.

    Taking the graph of some cells holds at most two copies of it and, for int32
    indices, 24 bytes a cell.
    """
    return (graph if mapped.all() else graph[mapped][:, mapped]).tocsr()


def _make_transition(
    graph: csr_matrix,
    pseudotime: np.ndarray,
    absorbing: np.ndarray,
    beta: float,
) -> csr_matrix:
    transition = graph
    transition.sum_duplicates()
    transition.eliminate_zeros()
    if transition.dtype != np.float64:
        with np.errstate(over="ignore", invalid="ignore"):
            transition.data = transition.data.astype(np.float64)
    if not np.isfinite(transition.data).all():
        raise ValueError("Graph weights must remain finite when converted to float64")
    if np.any(transition.data <= 0.0):
        raise ValueError("Graph weights must remain positive when converted to float64")
    transition.sort_indices()
    isolated_transient_count = _bias_and_normalize_rows(
        transition.data,
        transition.indices,
        transition.indptr,
        pseudotime,
        absorbing,
        beta,
    )
    transition.eliminate_zeros()
    if isolated_transient_count:
        raise ValueError(
            "The directed graph contains "
            f"{isolated_transient_count} isolated transient cells"
        )
    return transition


@njit(cache=True)
def _link_weights(
    data: np.ndarray,
    indices: np.ndarray,
    indptr: np.ndarray,
) -> np.ndarray:
    """Return the weight of each cell's links to other cells, over the graph's largest."""
    largest = 0.0
    for value in data:
        largest = max(largest, float(value))
    weights = np.zeros(indptr.shape[0] - 1)
    for row in range(weights.shape[0]):
        for offset in range(indptr[row], indptr[row + 1]):
            if indices[offset] != row:
                weights[row] += data[offset] / largest
    return weights


@njit(cache=True)
def _step_differences(
    data: np.ndarray,
    indices: np.ndarray,
    indptr: np.ndarray,
    absorbing: np.ndarray,
    values: np.ndarray,
    out: np.ndarray,
) -> None:
    """Write how far each transient cell's value lies above the mean after one step.

    The mean is taken over differences between cells. A group of cells that the
    walk rarely leaves holds nearly one value, whose small differences one minus
    the sum of a row would lose to rounding. Absorbing cells get 0.
    """
    for row in range(absorbing.shape[0]):
        total = 0.0
        if not absorbing[row]:
            for offset in range(indptr[row], indptr[row + 1]):
                total += data[offset] * (values[row] - values[indices[offset]])
        out[row] = total


@njit(cache=True, inline="always")
def _exact_sum(first: float, second: float) -> tuple[float, float]:
    """Return the sum of two floats and what it rounds away."""
    total = first + second
    added = total - first
    return total, (first - (total - added)) + (second - added)


@njit(cache=True, inline="always")
def _exact_product(first: float, second: float) -> tuple[float, float]:
    """Return the product of two floats and what it rounds away.

    Each float is split into halves of 26 bits, whose products are exact.
    """
    product = first * second
    shifted = 134217729.0 * first
    high = shifted - (shifted - first)
    low = first - high
    shifted = 134217729.0 * second
    other_high = shifted - (shifted - second)
    other_low = second - other_high
    rounded = ((high * other_high - product) + high * other_low) + low * other_high
    return product, rounded + low * other_low


@njit(cache=True)
def _exact_step_differences(
    data: np.ndarray,
    indices: np.ndarray,
    indptr: np.ndarray,
    absorbing: np.ndarray,
    values: np.ndarray,
    remainders: np.ndarray,
    out: np.ndarray,
) -> None:
    """Write what :func:`_step_differences` does, in twice the precision of a float.

    Each value has a remainder, what it lost to rounding. On a walk of 1e12 steps,
    an error of 1e-6 in the values shows as one of 1e-18 in these differences, which
    is less than the rounding of a single term.
    """
    for row in range(absorbing.shape[0]):
        total = lost = 0.0
        if not absorbing[row]:
            for offset in range(indptr[row], indptr[row + 1]):
                col = indices[offset]
                difference, rest = _exact_sum(values[row], -values[col])
                rest += remainders[row] - remainders[col]
                term, rounded = _exact_product(data[offset], difference)
                total, carried = _exact_sum(total, term)
                lost += carried + rounded + data[offset] * rest
        out[row] = total + lost


@njit(cache=True)
def _add_correction(
    absorbing: np.ndarray,
    values: np.ndarray,
    remainders: np.ndarray,
    correction: np.ndarray,
) -> None:
    """Add a correction to the values of the transient cells and to their remainders.

    The remainders go back into the values as far as these hold them. Corrections
    that are far too large and then taken back would otherwise leave large values
    and remainders that cancel, with the differences between cells lost to rounding.
    """
    for cell in range(absorbing.shape[0]):
        if not absorbing[cell]:
            total, lost = _exact_sum(values[cell], correction[cell])
            values[cell], remainders[cell] = _exact_sum(total, remainders[cell] + lost)


@njit(cache=True)
def _ordered_sweep(
    data: np.ndarray,
    indices: np.ndarray,
    indptr: np.ndarray,
    absorbing: np.ndarray,
    residual: np.ndarray,
    out: np.ndarray,
    descending: bool,
) -> None:
    """Apply one Gauss-Seidel sweep to the equations of a walk.

    Transient cells are visited from the last to the first, or from the first,
    and use values already updated earlier in the sweep. Absorbing cells keep
    their residual.
    """
    n_cells = absorbing.shape[0]
    for row in range(n_cells):
        if absorbing[row]:
            out[row] = residual[row]
    for step in range(n_cells):
        row = n_cells - 1 - step if descending else step
        if absorbing[row]:
            continue
        value = residual[row]
        for offset in range(indptr[row], indptr[row + 1]):
            col = indices[offset]
            if absorbing[col] or (col > row if descending else col < row):
                value += data[offset] * out[col]
        out[row] = value


@njit(cache=True)
def _grow_pieces(
    data: np.ndarray,
    indices: np.ndarray,
    indptr: np.ndarray,
    absorbing: np.ndarray,
    weights: np.ndarray,
    most_cells: int,
    strong: float,
) -> tuple[np.ndarray, int]:
    """Number the pieces that transient cells form over their strong links.

    Each piece grows from the last free cell, over links that carry at least
    ``strong`` of the largest link of both cells, the last of them first, up to
    ``most_cells``. What is left between full pieces joins the neighbor on its
    strongest link. A group of cells that hangs on the others by weak links thus
    keeps pieces of its own. Absorbing cells get -1.
    """
    n_cells = absorbing.shape[0]
    largest = np.zeros(n_cells)
    for row in range(n_cells):
        for offset in range(indptr[row], indptr[row + 1]):
            largest[row] = max(largest[row], weights[row] * data[offset])
    pieces = np.full(n_cells, -1, dtype=np.int64)
    sizes = np.zeros(n_cells, dtype=np.int64)
    queue = np.empty(most_cells, dtype=np.int64)
    count = 0
    for start in range(n_cells - 1, -1, -1):
        if absorbing[start] or pieces[start] >= 0:
            continue
        pieces[start] = count
        queue[0] = start
        head, tail = 0, 1
        while head < tail and tail < most_cells:
            row = queue[head]
            head += 1
            for offset in range(indptr[row + 1] - 1, indptr[row] - 1, -1):
                col = indices[offset]
                if (
                    tail < most_cells
                    and not absorbing[col]
                    and pieces[col] < 0
                    and weights[row] * data[offset]
                    >= strong * max(largest[row], largest[col])
                ):
                    pieces[col] = count
                    queue[tail] = col
                    tail += 1
        sizes[count] = tail
        count += 1

    joined = np.arange(count)
    for row in range(n_cells - 1, -1, -1):
        piece = pieces[row]
        if piece < 0 or joined[piece] != piece or sizes[piece] > most_cells // 8:
            continue
        strongest, neighbor = 0.0, piece
        for offset in range(indptr[row], indptr[row + 1]):
            col = indices[offset]
            link = weights[row] * data[offset]
            if (
                not absorbing[col]
                and link > strongest
                and link >= strong * max(largest[row], largest[col])
            ):
                # A strong link out of a piece that is not full leads to an earlier
                # one, so that joining them never closes a circle.
                if pieces[col] != piece:
                    strongest, neighbor = link, pieces[col]
        joined[piece] = neighbor
        sizes[neighbor] += sizes[piece]
    numbers = np.full(count, -1, dtype=np.int64)
    kept = 0
    for row in range(n_cells):
        if pieces[row] < 0:
            continue
        piece = pieces[row]
        while joined[piece] != piece:
            piece = joined[piece]
        if numbers[piece] < 0:
            numbers[piece] = kept
            kept += 1
        pieces[row] = numbers[piece]
    return pieces, kept


class _AbsorbedWalk:
    """The equations of a walk that absorbing cells end, and their solver.

    The equation of a transient cell states how far its value lies above the mean
    value after one step of the walk: by 0 for the chance to end at one of the
    absorbing cells, and by 1 for the expected number of steps. GMRES solves the
    equations with two levels of preconditioning. Two Gauss-Seidel sweeps, from the
    last cell to the first and back, settle neighbors. A coarse system of pieces of
    cells settles what varies slowly, along a trajectory or between groups that few
    links join. Each cell counts in its piece by the weight of its links, in
    proportion to which a walk visits the cells of a group.
    """

    def __init__(
        self,
        transition: csr_matrix,
        weights: np.ndarray,
        absorbing: np.ndarray,
    ) -> None:
        n_cells = transition.shape[0]
        self._transition = transition
        self._absorbing = absorbing
        self._transient = np.flatnonzero(~absorbing)
        pieces, n_pieces = self._pieces(weights)
        self._piece = pieces[self._transient]
        self._n_pieces = n_pieces
        self._weights = weights[self._transient]
        self._coarse = self._coarse_factor()
        shape = (n_cells, n_cells)
        self._operator = LinearOperator(shape, matvec=self._apply, dtype=np.float64)
        self._preconditioner = LinearOperator(
            shape, matvec=self._precondition, dtype=np.float64
        )

    def _pieces(self, weights: np.ndarray) -> tuple[np.ndarray, int]:
        """Number the pieces of cells, at most ``_MOST_PIECES`` where the links allow it."""
        walk = self._transition
        n_transient = self._transient.size
        for strong in (_STRONG_LINK, 0.0):
            most_cells = max(2, math.ceil(n_transient / _MOST_PIECES))
            while True:
                pieces, n_pieces = _grow_pieces(
                    walk.data,
                    walk.indices,
                    walk.indptr,
                    self._absorbing,
                    weights,
                    most_cells,
                    strong,
                )
                if n_pieces <= _MOST_PIECES:
                    return pieces, n_pieces
                if most_cells >= n_transient:
                    break
                most_cells *= 2
        return pieces, n_pieces

    def _coarse_factor(self) -> Any:
        """Factor the equations of the pieces, or return None where they are singular.

        Each diagonal entry is the sum of what leaves the piece, not one minus
        what stays, which would round a small chance to leave away.
        """
        n_cells = self._absorbing.size
        members = csr_matrix(
            (np.ones(self._transient.size), (self._transient, self._piece)),
            shape=(n_cells, self._n_pieces),
        )
        gathered = csr_matrix(
            (self._weights, (self._piece, self._transient)),
            shape=(self._n_pieces, n_cells),
        )
        equations = gathered @ (self._transition @ members)
        equations = equations - diags(equations.diagonal())
        absorbed = self._transition @ self._absorbing.astype(np.float64)
        leaving = np.ravel(equations.sum(axis=1)) + self._totals(absorbed)
        equations = diags(leaving) - equations
        try:
            # Links between pieces go both ways, so an ordering for symmetric
            # matrices fills the factor the least.
            return splu(
                equations.tocsc(),
                permc_spec="MMD_AT_PLUS_A",
                options={"SymmetricMode": True},
            )
        except RuntimeError:
            # A numerically singular coarse system only weakens the
            # preconditioner, so the smoothing sweeps are used alone.
            return None

    def _totals(self, values: np.ndarray) -> np.ndarray:
        """Add up the values of the cells of each piece, by the cells' weights."""
        return np.bincount(
            self._piece,
            weights=self._weights * values[self._transient],
            minlength=self._n_pieces,
        )

    def _apply(self, values: np.ndarray) -> np.ndarray:
        """Return the left-hand sides of the equations, and absorbing cells as they are."""
        values = np.asarray(values, dtype=np.float64).ravel()
        walk = self._transition
        out = np.empty_like(values)
        _step_differences(
            walk.data, walk.indices, walk.indptr, self._absorbing, values, out
        )
        out[self._absorbing] = values[self._absorbing]
        return out

    def _sweep(self, residual: np.ndarray, *, descending: bool) -> np.ndarray:
        walk = self._transition
        out = np.empty_like(residual)
        _ordered_sweep(
            walk.data,
            walk.indices,
            walk.indptr,
            self._absorbing,
            residual,
            out,
            descending,
        )
        return out

    def _precondition(self, residual: np.ndarray) -> np.ndarray:
        residual = np.asarray(residual, dtype=np.float64).ravel()
        correction = self._sweep(residual, descending=True)
        if self._coarse is not None:
            remainder = residual - self._apply(correction)
            coarse = self._coarse.solve(self._totals(remainder))
            if np.isfinite(coarse).all():
                correction[self._transient] += coarse[self._piece]
        remainder = residual - self._apply(correction)
        correction += self._sweep(remainder, descending=False)
        return correction

    def solve(
        self,
        values: np.ndarray,
        above: float,
        limit: np.ndarray | float,
        max_iterations: int,
    ) -> tuple[np.ndarray, float, int]:
        """Solve for the values that lie ``above`` the mean after one step.

        ``values`` holds those of the absorbing cells, which stay, and takes the
        others. Each restart of GMRES solves for what the last one left, until no
        equation is off by more than its ``limit``. The sum of the corrections keeps
        what it rounds away, and what is left is computed in twice the precision of a
        float, so that an equation still tells its error where the walk takes very
        many steps.

        Returns:
            The values, the largest residual over its limit, at most 1 for a
            solve that succeeded, and the iterations that it took.
        """
        walk = self._transition
        remainders, residual = np.zeros_like(values), np.empty_like(values)
        iterations = 0
        excesses: list[float] = []

        def count(_residual: float) -> None:
            nonlocal iterations
            iterations += 1

        while True:
            _exact_step_differences(
                walk.data,
                walk.indices,
                walk.indptr,
                self._absorbing,
                values,
                remainders,
                residual,
            )
            residual[self._transient] = above - residual[self._transient]
            excess = float(np.max(np.abs(residual) / limit))
            if excess <= 1.0 or iterations >= max_iterations:
                return values, excess, iterations
            # What the first restart leaves is the first to compare with, as it can
            # raise the residual of a long walk. Restarts count also when GMRES makes
            # no iteration, as for a residual whose norm underflows.
            excesses.append(excess)
            if len(excesses) > 1 + _STALLED_RESTARTS and not (
                excess < excesses[-1 - _STALLED_RESTARTS] / 2
            ):
                return values, excess, iterations
            correction, _ = gmres(
                self._operator,
                residual,
                rtol=0.0,
                atol=float(np.min(limit)),
                restart=_GMRES_RESTART,
                maxiter=min(_GMRES_RESTART, max_iterations - iterations),
                M=self._preconditioner,
                callback=count,
                # This mode makes maxiter count inner iterations, not restart cycles.
                callback_type="legacy",
            )
            _add_correction(self._absorbing, values, remainders, correction)


def fate_solver_bytes(n_cells: int, n_entries: int, n_sinks: int) -> int:
    """Return the most bytes that :func:`solve_fates` holds beside its graph.

    The call holds the walk's weights as float64 and the probabilities throughout,
    and the larger of its two steps. Building the equations of the pieces holds the
    walk's chances to step into each piece and those equations, each of at most one
    entry per entry of the graph, beside 92 bytes a cell: the pseudotime, pieces
    and weights of the cells, and the cells' places in the pieces as sparse
    matrices. A solve holds the basis of GMRES and 22 more vectors of 8 bytes a
    cell. The factor of the equations is left out, since the pieces stay at most
    ``_MOST_PIECES`` for any number of cells.
    """
    n_cells, n_entries = int(n_cells), int(n_entries)
    index_bytes = _sparse_index_bytes(n_cells, n_entries)
    building = 2 * (8 + index_bytes) * n_entries + 92 * n_cells
    solving = (_GMRES_RESTART + 1 + 22) * 8 * n_cells
    return 8 * n_entries + 4 * int(n_sinks) * n_cells + max(building, solving)


def fate_mapping_bytes(
    n_cells: int, graph_bytes: int, n_entries: int, n_sinks: int
) -> int:
    """Return the most bytes that mapping fates holds, in the larger of its two steps.

    The call holds a graph of at most ``graph_bytes`` throughout, beside 64
    bytes a cell: the cells' scores, components, sink labels' codes and
    groups, whether each is mapped, and the mapped cells' order, scores,
    components and groups. Taking the mapped cells' graph holds the graph, its
    mapped rows, at most a copy of it, their renumbered columns, and for each cell
    SciPy's int64 position of a mapped cell and four values of the graph's index
    type, 24 bytes a cell for int32 indices. The graph then goes, and the solve
    holds the mapped cells' graph, at most the graph, beside what
    :func:`fate_solver_bytes` states. The two steps never hold their work
    together.
    """
    n_cells, n_entries = int(n_cells), int(n_entries)
    graph_bytes = int(graph_bytes)
    index_bytes = _sparse_index_bytes(n_cells, n_entries)
    taking = graph_bytes + index_bytes * n_entries + (8 + 4 * index_bytes) * n_cells
    solving = fate_solver_bytes(n_cells, n_entries, n_sinks)
    return graph_bytes + 64 * n_cells + max(taking, solving)


def solve_fates(
    graph: csr_matrix,
    scores: np.ndarray,
    component: np.ndarray,
    groups: np.ndarray,
    sinks: Sequence[Any],
    *,
    beta: float,
    solver_tol: float,
    max_iterations: int,
) -> np.ndarray:
    """Return the probability that a directed walk from each cell ends at each sink.

    The cells are those that a fate map covers, as :func:`cells_by_score` orders
    them: each lies in a connected component that holds a sink cell. ``graph`` is
    their graph, whose arrays the walk overwrites. ``scores`` holds what directs the
    walk, ``component`` numbers the cells' components, and ``groups`` holds each
    cell's place among ``sinks``, or -1. Another order of the cells gives the same
    probabilities more slowly.

    Every column but the last is solved, and the last one is what they leave of 1.
    A solve first finds the expected number of steps ``T`` from each cell to a
    sink, to within a factor of 3. A step lowers ``T`` by 1 in the mean, so it
    lowers ``log(1 + T)``, which is concave, by at least ``1 / (1 + T)``. A column
    whose equations are off by at most ``e / (1 + T)`` is therefore off by at most
    ``e log(1 + T)``, and is solved until that is within ``solver_tol``.

    Returns:
        The probabilities as float32, one column per sink, whose rows sum to 1.

    Raises:
        RuntimeError: If a solve cannot bring the probabilities within
            ``solver_tol``.
    """
    n_cells, n_solved = graph.shape[0], len(sinks) - 1
    if n_solved == 0:
        return np.ones((n_cells, 1), dtype=np.float32)
    absorbing = groups >= 0
    if absorbing.all():
        return np.asarray(np.eye(n_solved + 1, dtype=np.float32)[groups])
    pseudotime = _normalize_pseudotime(scores)
    weights = _link_weights(graph.data, graph.indices, graph.indptr)
    transition = _make_transition(graph, pseudotime, absorbing, beta)
    probabilities = np.zeros((n_cells, n_solved + 1), dtype=np.float32)
    last = np.ones(n_cells, dtype=np.float64)
    with process_thread_limit(1, user_api="blas"):
        walk = _AbsorbedWalk(transition, weights, absorbing)
        # The equations hold to within 1/2, so twice these steps is no fewer than the
        # walk takes.
        steps, excess, iterations = walk.solve(
            np.zeros(n_cells), 1.0, 0.5, max_iterations
        )
        if not excess <= 1.0:
            raise RuntimeError(
                _unconfirmed(
                    "the expected number of steps of the walk was not solved after "
                    f"{iterations} iterations",
                    beta,
                    solver_tol,
                    out_of_iterations=iterations >= max_iterations,
                    bounded=False,
                )
            )
        steps *= 2.0
        most_steps = float(np.max(steps))
        logger.debug(
            f"Fate mapping: steps of the walk solved in {iterations} iterations"
        )
        limit = solver_tol / n_solved / math.log1p(most_steps) / (1.0 + steps)
        for place, sink in enumerate(sinks[:n_solved]):
            solution, excess, iterations = walk.solve(
                np.asarray(groups == place, dtype=np.float64),
                0.0,
                limit,
                max_iterations,
            )
            if not excess <= 1.0:
                raise RuntimeError(
                    _unconfirmed(
                        f"those of sink {sink!r} can still be off by "
                        f"{min(1.0, excess * solver_tol / n_solved):.3g} after "
                        f"{iterations} iterations. From some cells, the walk takes about "
                        f"{most_steps:.0e} steps to a sink",
                        beta,
                        solver_tol,
                        out_of_iterations=iterations >= max_iterations,
                        bounded=True,
                    )
                )
            logger.debug(
                f"Fate mapping: sink {place + 1} of {n_solved + 1} solved in "
                f"{iterations} iterations"
            )
            probabilities[:, place] = solution
            last -= solution
    probabilities[:, -1] = last
    # A walk stays in its component, so a cell reaches no sink without a cell there.
    # The last column holds the rounding of the others in such a component.
    reachable = np.zeros((int(component.max()) + 1, n_solved + 1), dtype=bool)
    reachable[component[absorbing], groups[absorbing]] = True
    for place in range(n_solved + 1):
        probabilities[~reachable[component, place], place] = 0.0
    np.clip(probabilities, 0.0, 1.0, out=probabilities)
    probabilities /= probabilities.sum(axis=1, dtype=np.float64)[:, None]
    return probabilities


def _unconfirmed(
    what: str,
    beta: float,
    solver_tol: float,
    *,
    out_of_iterations: bool,
    bounded: bool,
) -> str:
    """Return the message of a solve that cannot confirm its probabilities.

    More iterations help only a solve that used up its own, and a larger tolerance
    only one that has a bound.
    """
    remedies = [
        *(["raise max_iterations"] if out_of_iterations else []),
        "lower beta",
        "leave out such links",
        *(["raise solver_tol"] if bounded else []),
    ]
    return (
        f"Fate mapping cannot confirm its probabilities to solver_tol={solver_tol:g}: "
        f"{what}. A strong bias against earlier cells (beta={beta:g}) makes a walk "
        "long, and so do links far weaker than the others where they alone join parts "
        f"of the graph. To confirm them, {', '.join(remedies[:-1])} or {remedies[-1]}"
    )


def compute_fate_probabilities(
    graph: csr_matrix,
    *,
    pseudotime: Any,
    sink_labels: Any,
    sinks: list[Any],
    beta: float = 10.0,
    solver_tol: float = 1e-6,
    max_iterations: int = 1000,
) -> np.ndarray:
    """Return each cell's probability to reach each sink, without a store.

    The probabilities are those of ``ds.trajectory.fate``, which computes them with
    the same code: a random walk on the graph from a cell ends at the first sink
    cell that it meets. The walk is directed: an edge to a cell of lower pseudotime
    keeps ``2 / (1 + exp(beta * d))`` of its weight, where ``d`` is the drop in
    pseudotime, rescaled to between 0 and 1. The graph's rows are the cells, so
    ``pseudotime`` and ``sink_labels`` are read by position.

    Args:
        graph: Symmetric neighbor graph of the cells, with finite, non-negative
            weights. Duplicate entries are summed, and a cell's edge to itself is
            left out of the walk.
        pseudotime: Pseudotime of each cell, such as that of
            :func:`cytearc.trajectory.compute_pseudotime`, or any score that rises
            along the process. NaN marks a cell without one. The cells of a
            connected component of the graph all have one, or none of them does.
        sink_labels: Label of each cell, such as its cluster.
        sinks: Labels of the cells where the walk ends, one or more.
        beta: Strength of the bias against edges to earlier cells. At 0, the walk
            follows the weights alone.
        solver_tol: The most that a probability may be off, beside the rounding of
            float32.
        max_iterations: The most iterations of the solve for one sink, and of the
            one for the expected number of steps of the walk, which comes first
            with two sinks or more.

    Returns:
        The probabilities as float32, one row per cell and one column per sink in
        the order of ``sinks``. The probabilities of a cell sum to 1. Cells
        without a pseudotime, and those of components without a sink, hold NaN,
        with a warning of their numbers.

    Raises:
        TypeError: If ``graph`` is not a ``scipy.sparse.csr_matrix`` of real
            numbers, or another argument has the wrong type.
        ValueError: If the graph or another argument cannot be used; the message
            names it.
        SourceSinkLabelsError: If no cell, or no cell with a pseudotime, holds one
            of the sinks.
        RuntimeError: If the solve cannot show that each probability is within
            ``solver_tol``, as where the walk takes very many steps to a sink.
    """
    if not isinstance(sinks, list):
        raise TypeError("sinks must be a list")
    parameters = validate_fate_parameters(
        {
            "sinks": sinks,
            "beta": beta,
            "solver_tol": solver_tol,
            "max_iterations": max_iterations,
        }
    )
    graph = canonical_graph_copy(graph)
    n_cells = int(graph.shape[0])
    if n_cells == 0:
        raise ValueError("graph holds no cells")
    if np.shape(sink_labels) != (n_cells,):
        raise ValueError(
            f"sink_labels must hold one label for each of the graph's {n_cells} "
            f"cells, but its shape is {np.shape(sink_labels)}"
        )
    labels = pd.Series(label_array(sink_labels))
    require_labels_match_their_text(labels, name="sink_labels")
    groups = sink_groups(labels, parameters["sinks"])
    component, component_sizes, _ = pseudotime_components(graph, None, "largest")
    missing = np.ma.getmask(pseudotime) if np.ma.is_masked(pseudotime) else None
    scores = direction_scores(pseudotime, missing, component, name="pseudotime")
    mapped = choose_mapped_cells(
        scores,
        component,
        component_sizes,
        groups,
        parameters["sinks"],
        scored_cells="the cells with a pseudotime",
        name="pseudotime",
    )
    if not mapped.all():
        n_mapped, unscored = int(mapped.sum()), int(np.isnan(scores).sum())
        left_out = (
            (unscored, "without a pseudotime"),
            (n_cells - n_mapped - unscored, "in graph components without a sink"),
        )
        logger.warning(
            f"Fate mapping covers {n_mapped} of {n_cells} cells. The others get NaN: "
            + " and ".join(f"{count} {where}" for count, where in left_out if count)
        )
    cells = cells_by_score(scores, mapped)
    graph = graph_of_components(graph, cells)
    probabilities = np.full((n_cells, len(parameters["sinks"])), np.nan, np.float32)
    probabilities[cells] = solve_fates(
        graph,
        scores[cells],
        component[cells],
        groups[cells],
        parameters["sinks"],
        beta=parameters["beta"],
        solver_tol=parameters["solver_tol"],
        max_iterations=parameters["max_iterations"],
    )
    return probabilities
