"""Stochastic gradient boosting of regression trees, as GRNBoost2 fits one target.

``fit_boosted_trees`` boosts trees of depth 3 on one target with squared error,
as arboreto's GRNBoost2 does with scikit-learn's ``GradientBoostingRegressor``:
each stage fits a tree to the residuals of a random share of the cells, each
split tries a random share of the factors, and the fit stops once the error of
the cells out of the bag stops falling. One compiled kernel fits a target
without holding the GIL, so threads fit targets in parallel on one copy of the
factors.

A split's gain comes from sums over the factor's cells in the order of their
values, sorted once for all fits, so no node is sorted. The choice of a split
does not depend on the order of the sums: residuals are rounded to a grid on
which their sums are exact, and gains that differ by no more than rounding
tie, so the factor drawn first wins. The random draws are those of
scikit-learn 1.9.1 (BSD-3-Clause, see THIRD_PARTY_NOTICES.md).

Links differ from scikit-learn's mostly where splits tie, as factors detected
in the same cells split a node alike: scikit-learn lets the rounding of the
gains choose between them.
"""

import math

import numpy as np

from ..utils.numba import njit

__all__ = ["fit_boosted_trees", "sort_factor_cells"]

# scikit-learn's FEATURE_THRESHOLD: values that differ by at most this are one.
_SAME_VALUE = np.float32(1e-7)
# Gains that differ by at most this share of them tie. A gain computed from
# exact sums is within 2**-51 of its value, relative to it.
_SAME_GAIN = 2.0**-50
# The nodes of a tree of depth 3 in the depth-first order in which
# scikit-learn draws their factors. The children of a node are 2 * node and
# 2 * node + 1, so 8 to 15 are always leaves.
_BUILD_ORDER = (1, 2, 4, 8, 9, 5, 10, 11, 3, 6, 12, 13, 7, 14, 15)


@njit(cache=True)
def sort_factor_cells(factors: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return each factor's lowest value and, by factor, its cells above it.

    The cells of factor ``f`` are ``cells[starts[f]:starts[f + 1]]``, from its
    highest value down. Counts are lowest, at zero, in most cells, which the
    fits read as the rest of a node.
    """
    n_factors = factors.shape[0]
    lowest = np.empty(n_factors, dtype=np.float32)
    starts = np.zeros(n_factors + 1, dtype=np.int64)
    for factor in range(n_factors):
        lowest[factor] = factors[factor].min()
        starts[factor + 1] = starts[factor] + np.sum(factors[factor] > lowest[factor])
    cells = np.empty(starts[-1], dtype=np.uint32)
    for factor in range(n_factors):
        above = np.flatnonzero(factors[factor] > lowest[factor])
        order = np.argsort(-factors[factor][above])
        cells[starts[factor] : starts[factor + 1]] = above[order].astype(np.uint32)
    return lowest, starts, cells


@njit(nogil=True, cache=True)
def _on_grid(value: float, unit: float) -> float:
    """Return ``value`` rounded to a multiple of ``unit``, a power of two."""
    return float(np.rint(value / unit) * unit)


@njit(nogil=True, cache=True)
def _with_split(
    gain: float,
    threshold: float,
    total: float,
    right: float,
    n_right: int,
    size: int,
    below: float,
    above: float,
) -> tuple[float, float]:
    """Return a factor's best split after trying one between two of its values.

    Splits are tried from the highest threshold down, and the lowest of those
    that tie wins, as in scikit-learn, which tries them from the lowest up.
    """
    left = total - right
    tried = left * left / (size - n_right) + right * right / n_right
    if tried >= gain * (1 - _SAME_GAIN):
        return max(gain, tried), below / 2.0 + above / 2.0
    return gain, threshold


@njit(nogil=True, cache=True)
def _best_split(
    factors: np.ndarray,
    sorted_cells: tuple[np.ndarray, np.ndarray, np.ndarray],
    own: int,
    residual: np.ndarray,
    node_of: np.ndarray,
    node: int,
    size: int,
    total: float,
    order: np.ndarray,
    constant: np.ndarray,
    known: int,
    n_draws: int,
    state: np.ndarray,
) -> tuple[int, float, int]:
    """Find a node's best split among factors drawn as scikit-learn draws them.

    A split sends the cells whose value is at most its threshold, midway
    between two neighboring values, to the left. Its gain is, summed over both
    sides, the squared sum of their residuals divided by their cells, and the
    factor drawn first wins a tie.

    ``order`` and ``constant`` are scikit-learn's arrays of the factors and of
    those found constant, whose first ``known`` the node's ancestors found
    constant. Returns the factor, or -1 if none splits the node, the
    threshold, and the number of factors known constant in the children.
    """
    lowest, starts, cells = sorted_cells
    n_constant = known
    remaining = len(order)
    drawn_constants = found = visited = 0
    best_gain, best_factor, best_threshold = -np.inf, -1, 0.0
    while remaining > n_constant and (
        visited < n_draws or visited <= found + drawn_constants
    ):
        visited += 1
        # scikit-learn's XorShift draw.
        draw = state[0] if state[0] else 1
        draw ^= (draw << 13) & 0xFFFFFFFF
        draw ^= draw >> 17
        draw ^= (draw << 5) & 0xFFFFFFFF
        state[0] = draw
        drawn = drawn_constants + draw % 2**31 % (remaining - found - drawn_constants)
        if drawn < known:
            order[drawn_constants], order[drawn] = order[drawn], order[drawn_constants]
            drawn_constants += 1
            continue
        drawn += found
        factor = order[drawn]
        # The factor's row among all factors, which hold the target's own.
        column = factor + (0 <= own <= factor)
        row = factors[column]
        n_right, right = 0, 0.0
        gain, threshold = -np.inf, 0.0
        highest = above = lowest[column]
        for cell in cells[starts[column] : starts[column + 1]]:
            if node_of[cell] != node:
                continue
            value = row[cell]
            if n_right == 0:
                highest = value
            elif above > value + _SAME_VALUE:
                gain, threshold = _with_split(
                    gain, threshold, total, right, n_right, size, value, above
                )
            right += residual[cell]
            n_right += 1
            above = value
        if n_right < size:
            # The node's other cells are at the factor's lowest value.
            value = lowest[column]
            if n_right > 0 and above > value + _SAME_VALUE:
                gain, threshold = _with_split(
                    gain, threshold, total, right, n_right, size, value, above
                )
            above = value
        if highest <= above + _SAME_VALUE:
            order[drawn], order[n_constant] = order[n_constant], order[drawn]
            found += 1
            n_constant += 1
            continue
        remaining -= 1
        order[remaining], order[drawn] = order[drawn], order[remaining]
        if gain > best_gain * (1 + _SAME_GAIN):
            best_gain, best_factor, best_threshold = gain, factor, threshold
    # The nodes after this one keep the order of the factors that its ancestors
    # found constant, and its children also know those that it found constant.
    order[:known] = constant[:known]
    constant[known:n_constant] = order[known:n_constant]
    return best_factor, best_threshold, n_constant


@njit(nogil=True, cache=True)
def fit_boosted_trees(
    factors: np.ndarray,
    sorted_cells: tuple[np.ndarray, np.ndarray, np.ndarray],
    own: int,
    target: np.ndarray,
    mean: float,
    learning_rate: float,
    max_stages: int,
    max_features: float,
    subsample: float,
    window: int,
    stage_rule: bool,
    seed: int,
    cancel: np.ndarray,
) -> tuple[np.ndarray, int]:
    """Boost trees of depth 3 on one target, as GRNBoost2 does with scikit-learn.

    Args:
        factors: Values of the factors, factors by cells, as float32.
        sorted_cells: ``sort_factor_cells(factors)``.
        own: Row of the target among the factors, which leaves it out, or -1.
        target: The target's value in each cell, as float64.
        mean: The mean of ``target``, the first prediction.
        learning_rate: Shrinkage of each stage.
        max_stages: The most stages.
        max_features: Share of the factors drawn at each split.
        subsample: Share of the cells drawn for each stage, below 1.
        window: Stages whose mean out-of-bag improvement stops the fit.
        stage_rule: Whether a stage's improvement is measured on its own
            out-of-bag cells alone; otherwise on those of the stage before.
        seed: scikit-learn's random state.
        cancel: One boolean, which another thread sets to stop the fit at the
            start of its next stage.

    Returns:
        How much the splits on each factor but the target's own lower the
        squared error of the cells in the bag, and the stages.
    """
    n_cells = len(target)
    n_factors = len(factors) - (own >= 0)
    n_draws = max(1, int(max_features * n_factors))
    n_in_bag = max(1, int(subsample * n_cells))
    n_out = n_cells - n_in_bag
    importance = np.zeros(n_factors)
    residual = np.empty(n_cells)
    prediction = np.full(n_cells, mean)
    # The node of each cell in the bag, and zero for the others.
    node_of = np.empty(n_cells, dtype=np.uint8)
    bag = np.empty(n_in_bag, dtype=np.uint32)
    order = np.empty(n_factors, dtype=np.int32)
    constant = np.empty(n_factors, dtype=np.int32)
    improvement = np.empty(max_stages)
    state = np.empty(1, dtype=np.int64)
    first = np.zeros(16, dtype=np.int64)
    last = np.zeros(16, dtype=np.int64)
    known = np.zeros(16, dtype=np.int64)
    value = np.zeros(16)
    threshold = np.zeros(16)
    split_by = np.empty(16, dtype=np.int64)
    # Values are rounded to a grid whose unit is a power of two, 2**-44 to 2**-43
    # of the bag's cells times the widest first residual. float64 then holds a
    # sum of the bag's residuals exactly, unless residuals outgrow the first
    # ones 256-fold. Up to 500,000 cells, the unit is finer than float32 holds
    # the values. It is coarse enough that rounding a prediction to it parts
    # two splits that would tie by far more than the rounding of a gain, so
    # that the gains of such splits do not come within _SAME_GAIN.
    spread = 0.0
    for cell in range(n_cells):
        spread = max(spread, abs(target[cell] - mean))
    unit = math.ldexp(1.0, math.frexp(n_in_bag * spread)[1] - 44)
    after = 0.0
    # Numba's generator, one for each thread, draws as NumPy's RandomState.
    np.random.seed(seed)
    for stage in range(max_stages):
        if cancel[0]:
            return importance, stage
        drawn = 0
        before, previous = 0.0, after
        for cell in range(n_cells):
            residual[cell] = _on_grid(target[cell], unit)
            residual[cell] -= _on_grid(prediction[cell], unit)
            # scikit-learn's draw of the cells in the bag, exactly n_in_bag.
            if np.random.random() * (n_cells - cell) < n_in_bag - drawn:
                node_of[cell] = 1
                bag[drawn] = cell
                drawn += 1
            else:
                node_of[cell] = 0
                before += residual[cell] * residual[cell]
        state[0] = np.random.randint(0, 2**31 - 1)
        for factor in range(n_factors):
            order[factor] = factor
        split_by[:] = -1
        first[:] = 0
        last[:] = 0
        last[1] = n_in_bag
        for node in _BUILD_ORDER:
            start, stop = first[node], last[node]
            size = stop - start
            # The node does not exist when its parent is a leaf.
            if size == 0:
                continue
            total, low, high = 0.0, np.inf, -np.inf
            for cell in bag[start:stop]:
                total += residual[cell]
                low, high = min(low, residual[cell]), max(high, residual[cell])
            value[node] = total / size
            # Cells that share one residual make a leaf.
            if node >= 8 or low == high:
                continue
            factor, cut, n_constant = _best_split(
                factors,
                sorted_cells,
                own,
                residual,
                node_of,
                node,
                size,
                total,
                order,
                constant,
                known[node],
                n_draws,
                state,
            )
            if factor < 0:
                continue
            row = factors[factor + (0 <= own <= factor)]
            middle, left = start, 0.0
            for index in range(start, stop):
                cell = bag[index]
                if row[cell] <= cut:
                    node_of[cell] = 2 * node
                    left += residual[cell]
                    bag[index], bag[middle] = bag[middle], cell
                    middle += 1
                else:
                    node_of[cell] = 2 * node + 1
            n_left, n_right = middle - start, stop - middle
            split_by[node], threshold[node] = factor, cut
            importance[factor] += (
                n_left
                * n_right
                / size
                * (left / n_left - (total - left) / n_right) ** 2
            )
            first[2 * node], last[2 * node] = start, middle
            first[2 * node + 1], last[2 * node + 1] = middle, stop
            known[2 * node] = known[2 * node + 1] = n_constant
        after = 0.0
        for cell in range(n_cells):
            # A cell in the bag is in its leaf, and the others go down the tree.
            leaf = int(node_of[cell])
            if leaf == 0:
                leaf = 1
                while split_by[leaf] >= 0:
                    factor = split_by[leaf]
                    cell_value = factors[factor + (0 <= own <= factor), cell]
                    leaf = 2 * leaf + int(cell_value > threshold[leaf])
            prediction[cell] += learning_rate * value[leaf]
            if node_of[cell] == 0:
                error = _on_grid(target[cell], unit) - _on_grid(prediction[cell], unit)
                after += error * error
        after /= n_out
        # The error before the stage is that of its own out-of-bag cells or,
        # as scikit-learn measures it since 1.3, that of the stage before on
        # its out-of-bag cells.
        if stage_rule or stage == 0:
            improvement[stage] = before / n_out - after
        else:
            improvement[stage] = previous - after
        if stage + 1 >= window:
            if np.mean(improvement[stage + 1 - window : stage + 1]) < 0:
                return importance, stage + 1
    return importance, max_stages
