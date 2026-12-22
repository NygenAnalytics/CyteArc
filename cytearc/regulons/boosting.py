"""Stochastic gradient boosting of regression trees, as GRNBoost2 fits one target.

``fit_boosted_trees`` boosts trees of depth 3 on one target with squared error,
as arboreto's GRNBoost2 does with scikit-learn's ``GradientBoostingRegressor``:
each stage fits a tree to the residuals of a random share of the cells, each
split tries a random share of the factors, and the fit stops once the error of
the cells out of the bag stops falling. One compiled kernel fits a target
without holding the GIL, so threads fit targets in parallel on one copy of the
factors.

A split's gain, the squared error that it removes, comes from sums over the
factor's cells in the order of their values, sorted once for all fits, so no
node is sorted. Gains that differ by no more than the rounding of these sums
tie, and the factor drawn first wins. The random draws are those of
scikit-learn 1.9.1 (BSD-3-Clause, see THIRD_PARTY_NOTICES.md).

Links differ from scikit-learn's mostly where splits tie, as factors detected
in the same cells split a node alike: scikit-learn lets the rounding of the
gains choose between them.
"""

import numpy as np

from ..utils.numba import njit

__all__ = ["fit_boosted_trees", "sort_factor_cells"]

# scikit-learn's FEATURE_THRESHOLD: values that differ by at most this are one.
_SAME_VALUE = np.float32(1e-7)
# scikit-learn's EPSILON: a node whose variance is at most this is a leaf.
_NO_VARIANCE = np.finfo(np.float64).eps
# Gains that differ by less than this share of a node's squared error tie, and a
# smaller gain makes no link: rounding alone gives sums in another order as much.
_ROUNDING = 1e-10
# The nodes of a tree of depth 3 in the depth-first order in which
# scikit-learn draws their factors. The children of a node are 2 * node and
# 2 * node + 1, so 8 to 15 are always leaves.
_BUILD_ORDER = (1, 2, 4, 8, 9, 5, 10, 11, 3, 6, 12, 13, 7, 14, 15)


def sort_factor_cells(factors: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return each factor's lowest value and, by factor, its cells above it.

    The cells of factor ``f`` are ``cells[starts[f]:starts[f + 1]]``, from its
    highest value down. Counts are lowest, at zero, in most cells, which the
    fits read as the rest of a node.
    """
    lowest = factors.min(axis=1)
    above = [np.count_nonzero(row > low) for row, low in zip(factors, lowest)]
    starts = np.concatenate([[0], np.cumsum(above)])
    cells = np.empty(starts[-1], dtype=np.uint32)
    for factor, row in enumerate(factors):
        found = np.flatnonzero(row > lowest[factor])
        # A stable sort orders equal values alike on every processor, and with
        # them the sums of the fits, to the last bit.
        order = np.argsort(-row[found], kind="stable")
        cells[starts[factor] : starts[factor + 1]] = found[order]
    return lowest, starts, cells


@njit(nogil=True, cache=True)
def _with_split(
    gain: float,
    threshold: float,
    right: float,
    n_right: int,
    size: int,
    below: float,
    above: float,
    rounding: float,
) -> tuple[float, float]:
    """Return a factor's best split after trying one between two of its values.

    Splits are tried from the highest threshold down, and the lowest of those
    that tie wins, as in scikit-learn, which tries them from the lowest up.
    """
    tried = right * right * size / (n_right * (size - n_right))
    if tried >= gain - rounding:
        return max(gain, tried), below / 2.0 + above / 2.0
    return gain, threshold


@njit(nogil=True, cache=True)
def _best_split(
    factors: np.ndarray,
    sorted_cells: tuple[np.ndarray, np.ndarray, np.ndarray],
    residual: np.ndarray,
    node_of: np.ndarray,
    node: int,
    size: int,
    rounding: float,
    order: np.ndarray,
    constant: np.ndarray,
    known: int,
    n_draws: int,
    state: np.ndarray,
) -> tuple[int, float, float, int]:
    """Find a node's best split among factors drawn as scikit-learn draws them.

    A split sends the cells whose value is at most its threshold, midway
    between two neighboring values, to the left. The node's residuals sum to
    zero, so the sum on the right gives the gain. The factor drawn first wins
    a tie, of gains that differ by at most ``rounding``.

    ``order`` and ``constant`` are scikit-learn's arrays of the factors and of
    those found constant, whose first ``known`` the node's ancestors found
    constant. Returns the factor, or -1 if none splits the node, the
    threshold, the gain, and the number of factors known constant in the
    children.
    """
    lowest, starts, cells = sorted_cells
    remaining = len(order)
    drawn_constants = found = visited = 0
    best_gain, best_factor, best_threshold = -np.inf, -1, 0.0
    # One after another, `order` holds the known constants drawn here, the other
    # known constants, the factors found constant here, those not drawn yet and
    # those tried. A draw takes a place of the second or the fourth stretch.
    # n_draws factors are drawn, and more until one of them is not constant.
    while remaining > known + found and (visited < n_draws or remaining == len(order)):
        visited += 1
        # scikit-learn's XorShift draw.
        state[0] ^= (state[0] << 13) & 0xFFFFFFFF
        state[0] ^= state[0] >> 17
        state[0] ^= (state[0] << 5) & 0xFFFFFFFF
        places = remaining - found - drawn_constants
        drawn = drawn_constants + state[0] % 2**31 % places
        if drawn < known:
            order[drawn_constants], order[drawn] = order[drawn], order[drawn_constants]
            drawn_constants += 1
            continue
        drawn += found
        factor = order[drawn]
        row = factors[factor]
        n_right, right = 0, 0.0
        gain, threshold = -np.inf, 0.0
        highest = above = lowest[factor]
        for cell in cells[starts[factor] : starts[factor + 1]]:
            if node_of[cell] != node:
                continue
            value = row[cell]
            if n_right == 0:
                highest = value
            elif above > value + _SAME_VALUE:
                gain, threshold = _with_split(
                    gain, threshold, right, n_right, size, value, above, rounding
                )
            right += residual[cell]
            n_right += 1
            above = value
        if n_right < size:
            # The node's other cells are at the factor's lowest value.
            value = lowest[factor]
            if n_right > 0 and above > value + _SAME_VALUE:
                gain, threshold = _with_split(
                    gain, threshold, right, n_right, size, value, above, rounding
                )
            above = value
        if highest <= above + _SAME_VALUE:
            order[drawn], order[known + found] = order[known + found], order[drawn]
            found += 1
            continue
        remaining -= 1
        order[remaining], order[drawn] = order[drawn], order[remaining]
        if gain > best_gain + rounding:
            best_gain, best_factor, best_threshold = gain, factor, threshold
    # The nodes after this one keep the order of the factors that its ancestors
    # found constant, and its children also know those that it found constant.
    order[:known] = constant[:known]
    constant[known : known + found] = order[known : known + found]
    return best_factor, best_threshold, best_gain, known + found


@njit(nogil=True, cache=True)
def fit_boosted_trees(
    factors: np.ndarray,
    sorted_cells: tuple[np.ndarray, np.ndarray, np.ndarray],
    candidates: np.ndarray,
    target: np.ndarray,
    learning_rate: float,
    max_stages: int,
    max_features: float,
    subsample: float,
    window: int,
    stage_rule: bool,
    random: np.random.Generator,
    cancel: np.ndarray,
) -> tuple[np.ndarray, int]:
    """Boost trees of depth 3 on one target, as GRNBoost2 does with scikit-learn.

    Args:
        factors: Values of the factors, factors by cells, as float32.
        sorted_cells: ``sort_factor_cells(factors)``.
        candidates: Rows of the factors to split on, all but the target's own.
        target: The target's value in each cell, as float64.
        learning_rate: Shrinkage of each stage.
        max_stages: The most stages.
        max_features: Share of the factors drawn at each split.
        subsample: Share of the cells drawn for each stage, below 1.
        window: Stages whose mean out-of-bag improvement stops the fit.
        stage_rule: Whether a stage's improvement is measured on its own
            out-of-bag cells alone; otherwise on those of the stage before.
        random: Draws as NumPy's ``RandomState``, and so as scikit-learn's.
        cancel: One boolean, which another thread sets to stop the fit at the
            start of its next stage.

    Returns:
        How much the splits on each factor lower the squared error of the
        cells in the bag, and the stages.
    """
    n_cells = len(target)
    n_draws = max(1, int(max_features * len(candidates)))
    n_in_bag = max(1, int(subsample * n_cells))
    importance = np.zeros(len(factors))
    residual = np.empty(n_cells)
    mean = target.mean()
    prediction = np.full(n_cells, mean)
    # The node of each cell in the bag, and zero for the others.
    node_of = np.empty(n_cells, dtype=np.uint8)
    bag = np.empty(n_in_bag, dtype=np.uint32)
    order = candidates.copy()
    constant = candidates.copy()
    improvement = np.zeros(window)
    state = np.empty(1, dtype=np.int64)
    first = np.zeros(16, dtype=np.int64)
    last = np.zeros(16, dtype=np.int64)
    known = np.zeros(16, dtype=np.int64)
    value = np.zeros(16)
    threshold = np.zeros(16)
    split_by = np.empty(16, dtype=np.int64)
    after = 0.0
    for stage in range(max_stages):
        if cancel[0]:
            return importance, stage
        drawn = 0
        before, previous = 0.0, after
        for cell in range(n_cells):
            residual[cell] = target[cell] - prediction[cell]
            # scikit-learn's draw of the cells in the bag, exactly n_in_bag.
            if random.random() * (n_cells - cell) < n_in_bag - drawn:
                node_of[cell] = 1
                bag[drawn] = cell
                drawn += 1
            else:
                node_of[cell] = 0
                before += residual[cell] * residual[cell]
        # RandomState.randint(2**31 - 1): 31 bits, drawn again at the bound.
        # scikit-learn starts from 1 where the draw is 0.
        state[0] = 2**31 - 1
        while state[0] == 2**31 - 1:
            state[0] = np.int64(random.integers(0, 2**32, dtype=np.uint32)) & (
                2**31 - 1
            )
        state[0] = max(1, state[0])
        order[:] = candidates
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
            total, error = 0.0, 0.0
            for cell in bag[start:stop]:
                total += residual[cell]
            # Residuals are kept as differences from the node's mean.
            value[node] = value[node // 2] + total / size
            for cell in bag[start:stop]:
                residual[cell] -= total / size
                error += residual[cell] ** 2
            if node >= 8 or error <= size * _NO_VARIANCE:
                continue
            factor, cut, gain, n_constant = _best_split(
                factors,
                sorted_cells,
                residual,
                node_of,
                node,
                size,
                _ROUNDING * error,
                order,
                constant,
                known[node],
                n_draws,
                state,
            )
            if factor < 0:
                continue
            row = factors[factor]
            middle = start
            for index in range(start, stop):
                cell = bag[index]
                if row[cell] <= cut:
                    node_of[cell] = 2 * node
                    bag[index], bag[middle] = bag[middle], cell
                    middle += 1
                else:
                    node_of[cell] = 2 * node + 1
            split_by[node], threshold[node] = factor, cut
            if gain > _ROUNDING * error:
                importance[factor] += gain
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
                    cell_value = factors[split_by[leaf], cell]
                    leaf = 2 * leaf + int(cell_value > threshold[leaf])
            prediction[cell] += learning_rate * value[leaf]
            if node_of[cell] == 0:
                after += (target[cell] - prediction[cell]) ** 2
        # The error before the stage is that of its own out-of-bag cells or,
        # as scikit-learn measures it since 1.3, that of the stage before on
        # its out-of-bag cells.
        if not stage_rule and stage > 0:
            before = previous
        improvement[stage % window] = before - after
        if stage + 1 >= window and improvement.sum() < 0:
            return importance, stage + 1
    return importance, max_stages
