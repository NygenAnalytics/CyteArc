import math
from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, diags
from scipy.sparse.linalg import LinearOperator, gmres

from ..neighbors.graph import _sparse_index_bytes, canonical_graph_copy
from ..utils.arguments import label_array, require_labels_match_their_text
from ..utils.compute import process_thread_limit
from ..utils.logging import logger
from ..utils.numba import njit
from .errors import SourceSinkLabelsError, describe_component_sizes
from .parameters import validate_fate_parameters
from .pseudotime import pseudotime_components

_GMRES_RESTART = 20
# A walk of at most this many transient cells is solved by elimination.
_MOST_ELIMINATED = 500
# The most cells that grow into one piece, which is a cell of the next smaller walk.
_PIECE_CELLS = 8
# A link joins two cells into one piece when each of them takes it more often than this
# share of its likeliest step.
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
            "cells have one. Select only the cells that have one, or give every cell "
            "of these components a finite value"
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

    The sweeps of a solve run through the cells in their order. In this one, neighbors
    of similar pseudotime lie close together in memory, which saves about a quarter of
    the time that an arbitrary order takes.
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
def _step_differences(
    data: np.ndarray,
    indices: np.ndarray,
    indptr: np.ndarray,
    absorbing: np.ndarray,
    values: np.ndarray,
) -> np.ndarray:
    """Return how far each transient cell's value lies above the mean after one step.

    The mean is taken over differences between cells. A group of cells that the
    walk rarely leaves holds nearly one value, whose small differences one minus
    the sum of a row would lose to rounding. Absorbing cells get 0.
    """
    differences = np.zeros(absorbing.shape[0])
    for row in range(absorbing.shape[0]):
        if not absorbing[row]:
            total = 0.0
            for offset in range(indptr[row], indptr[row + 1]):
                total += data[offset] * (values[row] - values[indices[offset]])
            differences[row] = total
    return differences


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
) -> np.ndarray:
    """Return what :func:`_step_differences` does, in twice the precision of a float.

    Each value has a remainder, what it lost to rounding. On a walk of 1e12 steps,
    an error of 1e-6 in the values shows as one of 1e-18 in these differences, which
    is less than the rounding of a single term.
    """
    differences = np.zeros(absorbing.shape[0])
    for row in range(absorbing.shape[0]):
        if not absorbing[row]:
            total = lost = 0.0
            for offset in range(indptr[row], indptr[row + 1]):
                col = indices[offset]
                difference, rest = _exact_sum(values[row], -values[col])
                rest += remainders[row] - remainders[col]
                term, rounded = _exact_product(data[offset], difference)
                total, carried = _exact_sum(total, term)
                lost += carried + rounded + data[offset] * rest
            differences[row] = total + lost
    return differences


@njit(cache=True)
def _add_correction(
    transient: np.ndarray,
    values: np.ndarray,
    remainders: np.ndarray,
    correction: np.ndarray,
) -> None:
    """Add a correction to the values of the transient cells and to their remainders.

    The remainders go back into the values as far as these hold them. Corrections
    that are far too large and then taken back would otherwise leave large values
    and remainders that cancel, with the differences between cells lost to rounding.
    """
    for cell in range(transient.shape[0]):
        if transient[cell]:
            total, lost = _exact_sum(values[cell], correction[cell])
            values[cell], remainders[cell] = _exact_sum(total, remainders[cell] + lost)


@njit(cache=True)
def _sweep(
    data: np.ndarray,
    indices: np.ndarray,
    indptr: np.ndarray,
    absorbing: np.ndarray,
    residual: np.ndarray,
    values: np.ndarray,
) -> None:
    """Give one transient cell after the other the value that its equation asks for.

    This is a Gauss-Seidel sweep: a cell takes its ``residual`` and the mean of the
    newest values that its steps lead to.
    """
    for row in range(absorbing.shape[0]):
        if not absorbing[row]:
            value = residual[row]
            for offset in range(indptr[row], indptr[row + 1]):
                value += data[offset] * values[indices[offset]]
            values[row] = value


@njit(cache=True)
def _eliminate(chances: np.ndarray) -> None:
    """Take the cells out of a small walk one after the other, in place.

    ``chances`` holds a row per transient cell, and a column for each of them and for
    the end of the walk. What led to a cell that is taken out leads on to where the walk
    goes from there. The chance to leave a cell is the sum of the chances that lead away
    from it, not one minus the chance to stay. Nothing is subtracted, so the walk may
    take any number of steps. A cell that it cannot leave gets its residual alone.
    """
    for cell in range(chances.shape[0]):
        leaving = chances[cell, cell + 1 :].sum()
        chances[cell, cell] = 1.0 / leaving if leaving > 0.0 else 1.0
        chances[cell, cell + 1 :] *= chances[cell, cell]
        for row in range(cell + 1, chances.shape[0]):
            chances[row, cell + 1 :] += chances[row, cell] * chances[cell, cell + 1 :]


@njit(cache=True)
def _substitute(chances: np.ndarray, values: np.ndarray) -> None:
    """Turn the residuals of a walk into its values, in place, after :func:`_eliminate`."""
    n_cells = values.shape[0]
    for cell in range(n_cells):
        values[cell] += chances[cell, :cell] @ values[:cell]
        values[cell] *= chances[cell, cell]
    for cell in range(n_cells - 1, -1, -1):
        values[cell] += chances[cell, cell + 1 : n_cells] @ values[cell + 1 :]


@njit(cache=True, inline="always")
def _chance(
    data: np.ndarray,
    indices: np.ndarray,
    indptr: np.ndarray,
    row: int,
    col: int,
) -> float:
    """Return the chance of a step from one cell to another, 0 where no link leads there."""
    first, end = indptr[row], indptr[row + 1]
    offset = first + np.searchsorted(indices[first:end], col)
    return data[offset] if offset < end and indices[offset] == col else 0.0


@njit(cache=True)
def _grow_pieces(
    data: np.ndarray,
    indices: np.ndarray,
    indptr: np.ndarray,
    absorbing: np.ndarray,
    most_cells: int,
    strong: float,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Return each cell's piece and its visits there, and the number of pieces.

    A piece grows from the last free cell, up to ``most_cells``, over links that both
    cells take more often than ``strong`` of their likeliest step. A group of cells
    that hangs on the others by weak links thus keeps pieces of its own. A cell that
    stays alone joins the cell that its likeliest step leads to, so that each piece has
    two cells or more. Absorbing cells stay outside, in piece -1, as do the lone cells
    whose likeliest step ends the walk.

    The visits tell how often a walk that stays in the piece for long comes to each of
    its cells. It takes a link about as often in either direction, so where a step to a
    neighbor is twice as likely as the step back, it visits the neighbor twice as often.
    """
    n_cells = absorbing.shape[0]
    # An absorbing cell takes no link often enough for a piece.
    likeliest = np.where(absorbing, np.inf, 0.0)
    nearest = np.full(n_cells, -1, dtype=np.int64)
    for row in range(n_cells):
        for offset in range(indptr[row], indptr[row + 1]):
            if data[offset] > likeliest[row]:
                col = indices[offset]
                likeliest[row] = data[offset]
                nearest[row] = -1 if absorbing[col] else col
    pieces = np.full(n_cells, -1, dtype=np.int64)
    visits = np.zeros(n_cells)
    queue = np.empty(most_cells, dtype=np.int64)
    count = 0
    for start in range(n_cells - 1, -1, -1):
        if pieces[start] >= 0:
            continue
        pieces[start], visits[start] = count, 1.0
        queue[0] = start
        head, tail = 0, 1
        while head < tail and tail < most_cells:
            row = queue[head]
            head += 1
            for offset in range(indptr[row + 1] - 1, indptr[row] - 1, -1):
                col = indices[offset]
                if (
                    tail < most_cells
                    and pieces[col] < 0
                    and data[offset] > strong * likeliest[row]
                ):
                    back = _chance(data, indices, indptr, col, row)
                    if back > strong * likeliest[col]:
                        pieces[col] = count
                        visits[col] = visits[row] * data[offset] / back
                        queue[tail] = col
                        tail += 1
        if tail > 1:
            count += 1
        else:
            pieces[start], visits[start] = -1, 0.0
    for row in range(n_cells - 1, -1, -1):
        near = nearest[row]
        if pieces[row] < 0 and near >= 0:
            if pieces[near] < 0:
                pieces[near], visits[near] = count, 1.0
                count += 1
            pieces[row] = pieces[near]
            there = _chance(data, indices, indptr, near, row)
            visits[row] = visits[near] * there / likeliest[row]
    return pieces, visits, count


class _AbsorbedWalk:
    """The equations of a walk that absorbing cells end, and their solver.

    The equation of a transient cell states how far its value lies above the mean
    value after one step of the walk: by 0 for the chance to end at one of the
    absorbing cells, and by 1 for the expected number of steps. GMRES solves the
    equations with a preconditioner of several levels. What varies slowly, along a
    trajectory or between groups that few links join, has nearly one value within a
    small piece of cells. The flows between the pieces make up a smaller walk, which is
    solved in the same way, piece by piece, until few cells are left, which are taken
    out of the walk one by one. A sweep over the cells then settles neighbors.
    """

    def __init__(self, transition: csr_matrix, absorbing: np.ndarray) -> None:
        self._steps = (
            transition.data,
            transition.indices,
            transition.indptr,
            absorbing,
        )
        self._transient = ~absorbing
        self._between: _AbsorbedWalk | None = None
        if np.count_nonzero(self._transient) <= _MOST_ELIMINATED:
            steps = transition[self._transient]
            self._chances = np.column_stack(
                [steps[:, self._transient].toarray(), steps @ absorbing]
            )
            _eliminate(self._chances)
            return
        grown, visits, count = _grow_pieces(*self._steps, _PIECE_CELLS, _STRONG_LINK)
        # The pieces take the order of their last cells. The cells outside of them make
        # up the last cell of the next walk, which is its absorbing one.
        self._piece: np.ndarray = count - 1 - grown
        cells, shape = np.arange(absorbing.size), (count + 1, absorbing.size)
        self._gathered = csr_matrix((visits, (self._piece, cells)), shape)
        pieces = csr_matrix((np.ones(cells.size), (cells, self._piece)), shape[::-1])
        flows = self._gathered @ (transition @ pieces)
        flows = csr_matrix(flows - diags(flows.diagonal()))
        flows.sort_indices()
        leaving = np.ravel(flows.sum(axis=1))
        # A piece that the walk cannot leave gets its residual alone.
        leaving[leaving == 0.0] = 1.0
        for matrix in (flows, self._gathered):
            matrix.data /= np.repeat(leaving, np.diff(matrix.indptr))
        self._between = _AbsorbedWalk(flows, np.arange(count + 1) == count)

    def _apply(self, values: np.ndarray) -> np.ndarray:
        """Return the left-hand sides of the equations, 0 for absorbing cells."""
        return np.asarray(_step_differences(*self._steps, values))

    def _precondition(self, residual: np.ndarray) -> np.ndarray:
        """Return about the values whose equations have this ``residual``.

        Absorbing cells have neither a residual nor a value here. The walk between the
        pieces takes two rounds of its own preconditioner. With one, the errors of all
        levels add up, and GMRES takes about twice as many iterations.
        """
        if self._between is None:
            values = np.zeros_like(residual)
            found = residual[self._transient]
            _substitute(self._chances, found)
            values[self._transient] = found
            return values
        between, totals = self._between, self._gathered @ residual
        values = between._precondition(totals)
        values += between._precondition(totals - between._apply(values))
        values = np.asarray(values[self._piece])
        _sweep(*self._steps, residual, values)
        return values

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
        shape = (values.size, values.size)
        # Kept on the walk, these would form a reference cycle with it, which holds
        # its arrays until Python's cyclic collector runs.
        operator = LinearOperator(shape, matvec=self._apply, dtype=np.float64)
        preconditioner = LinearOperator(
            shape, matvec=self._precondition, dtype=np.float64
        )
        remainders = np.zeros_like(values)
        iterations = 0
        excesses: list[float] = []

        def count(_residual: float) -> None:
            nonlocal iterations
            iterations += 1

        while True:
            differences = _exact_step_differences(*self._steps, values, remainders)
            residual = np.where(self._transient, above - differences, 0.0)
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
                operator,
                residual,
                rtol=0.0,
                atol=float(np.min(limit)),
                restart=_GMRES_RESTART,
                maxiter=min(_GMRES_RESTART, max_iterations - iterations),
                M=preconditioner,
                callback=count,
                # This mode makes maxiter count inner iterations, not restart cycles.
                callback_type="legacy",
            )
            _add_correction(self._transient, values, remainders, correction)


def fate_solver_bytes(n_cells: int, n_entries: int, n_sinks: int) -> int:
    """Return the most bytes that :func:`solve_fates` holds beside its graph.

    The call holds the walk's weights as float64, the probabilities and, for the last
    walk, the chance of a step from each cell to each in full. Beside them, it holds the
    larger of its two steps.

    Building the walk between the pieces holds the chances to step into each piece and
    the flows between the pieces, each of at most one entry per entry of the graph, and
    92 bytes a cell: the pseudotime, pieces and visits of the cells, and the cells'
    places in the pieces as sparse matrices. The chances of the last walk are held a
    second time while they are gathered.

    A solve holds the walks between pieces, which on a graph of neighbors take fewer
    entries together than the graph. The pieces of a walk take 26 bytes a cell, and each
    walk has at most half the cells of the one before, so all pieces take at most 52
    bytes a cell of the graph. Beside them are the basis of GMRES and 17 more vectors of
    8 bytes a cell.
    """
    n_cells, n_entries = int(n_cells), int(n_entries)
    entry_bytes = 8 + _sparse_index_bytes(n_cells, n_entries)
    last = 8 * min(n_cells, _MOST_ELIMINATED) ** 2
    building = 2 * entry_bytes * n_entries + 92 * n_cells + last
    solving = entry_bytes * n_entries + (52 + 8 * (_GMRES_RESTART + 1 + 17)) * n_cells
    held = 8 * n_entries + 4 * int(n_sinks) * n_cells + last
    return held + max(building, solving)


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
    transition = _make_transition(graph, pseudotime, absorbing, beta)
    probabilities = np.zeros((n_cells, n_solved + 1), dtype=np.float32)
    last = np.ones(n_cells, dtype=np.float64)
    # The norms of GMRES can overflow on a walk that is too long. The excess of each
    # solve judges what comes out.
    with process_thread_limit(1, user_api="blas"), np.errstate(all="ignore"):
        walk = _AbsorbedWalk(transition, absorbing)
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
