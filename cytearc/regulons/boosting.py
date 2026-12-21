"""Stochastic gradient boosting of regression trees, as GRNBoost2 fits one target.

``fit_boosted_trees`` fits what scikit-learn's ``GradientBoostingRegressor``
fits with squared error and trees of depth 3, where each split draws a share
of the factors and each stage a share of the cells, until the out-of-bag
improvement stops. One compiled kernel fits a target without holding the GIL,
so threads fit targets in parallel on one copy of the factors.

The kernel follows scikit-learn 1.9.1 (BSD-3-Clause, see
THIRD_PARTY_NOTICES.md): its random draws, its order of the cells after each
sort and its order of every sum. Splits that tie, as factors detected in the
same cells do, therefore go to the same factor, and the trees are
scikit-learn's, and so are the importances, to the last bit.
"""

import numpy as np

from ..utils.numba import njit

__all__ = ["factor_cells", "fit_boosted_trees"]

# scikit-learn's FEATURE_THRESHOLD: values that differ by at most this are one.
_SAME_VALUE = np.float32(1e-7)
# scikit-learn's EPSILON: a node whose impurity is at most this is a leaf.
_PURE = float(np.finfo(np.float64).eps)
# The nodes of a tree of depth 3 in the depth-first order in which scikit-learn
# builds them, numbered so that the children of a node are 2 * node and
# 2 * node + 1, which makes 8 to 15 the leaves.
_BUILD_ORDER = (1, 2, 4, 8, 9, 5, 10, 11, 3, 6, 12, 13, 7, 14, 15)
# The position of the one set bit of a word is the top six bits of its product
# with a de Bruijn sequence, looked up in this table.
_DE_BRUIJN = np.uint64(0x03F79D71B4CB0A89)
_BIT_OF = np.zeros(64, dtype=np.int64)
_BIT_OF[[((1 << bit) * 0x03F79D71B4CB0A89 % 2**64) >> 58 for bit in range(64)]] = (
    np.arange(64)
)
# The position of a cell that is out of the bag.
_OUT_OF_BAG = np.uint32(2**32 - 1)


@njit(cache=True)
def factor_cells(factors: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return each factor's lowest value and, by factor, the cells above it.

    The cells of factor ``f`` are ``cells[starts[f]:starts[f + 1]]``, in
    increasing order. Counts are lowest, at zero, in most cells, so a node's
    cells sort faster from the few cells above the lowest value.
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
        cells[starts[factor] : starts[factor + 1]] = above.astype(np.uint32)
    return lowest, starts, cells


@njit(nogil=True, cache=True)
def _sift_down(row: np.ndarray, cells: np.ndarray, root: int, end: int) -> None:
    """Move ``cells[root]`` down the heap that ``cells[:end]`` makes by value."""
    while True:
        largest = root
        for child in (2 * root + 1, 2 * root + 2):
            if child < end and row[cells[largest]] < row[cells[child]]:
                largest = child
        if largest == root:
            return
        cells[root], cells[largest] = cells[largest], cells[root]
        root = largest


@njit(nogil=True, cache=True)
def _sort_cells(row: np.ndarray, cells: np.ndarray) -> None:
    """Sort cells by their value in ``row`` as scikit-learn's introsort does.

    The order of cells of equal value decides the order of later sums, so it
    is scikit-learn's: three-way partitions around the median of the first,
    middle and last values, a heap sort of a part left after twice the
    base-2 logarithm of the cells of them, and an insertion sort of at most
    15 cells.
    """
    if len(cells) > 1:
        _introsort(row, cells, 2 * int(np.log2(len(cells))))


@njit(nogil=True, cache=True)
def _introsort(row: np.ndarray, cells: np.ndarray, depth: int) -> None:
    """Sort as ``_sort_cells`` does, with ``depth`` partitions left."""
    while len(cells) > 15:
        n = len(cells)
        if depth == 0:
            for root in range((n - 2) // 2, -1, -1):
                _sift_down(row, cells, root, n)
            for end in range(n - 1, 0, -1):
                cells[0], cells[end] = cells[end], cells[0]
                _sift_down(row, cells, 0, end)
            return
        depth -= 1
        first, middle, last = row[cells[0]], row[cells[n // 2]], row[cells[n - 1]]
        pivot = max(min(first, middle), min(max(first, middle), last))
        position = low = 0
        high = n
        while position < high:
            cell = cells[position]
            value = row[cell]
            if value == pivot:
                position += 1
            elif value > pivot:
                high -= 1
                cells[position] = cells[high]
                cells[high] = cell
            else:
                cells[position] = cells[low]
                cells[low] = cell
                position += 1
                low += 1
        _introsort(row, cells[:low], depth)
        cells = cells[high:]
    for position in range(1, len(cells)):
        cell = cells[position]
        value = row[cell]
        while position > 0 and row[cells[position - 1]] > value:
            cells[position] = cells[position - 1]
            position -= 1
        cells[position] = cell


@njit(nogil=True, cache=True)
def _sort_few_above_lowest(
    row: np.ndarray,
    lowest: float,
    above: np.ndarray,
    cells: np.ndarray,
    where: np.ndarray,
    offset: int,
    marks: np.ndarray,
) -> int:
    """Sort as ``_sort_cells`` does when its first pivot is the lowest value.

    That partition moves each cell above ``lowest``, scanned from the left,
    to the end, in exchange for the last cell not yet moved. Only those cells
    are visited: their positions in ``cells``, kept in ``where`` from
    ``offset``, are marked in ``marks`` and read back in order. ``where`` is
    updated, and the position of the first cell above ``lowest`` returned.
    """
    size = len(cells)
    found = 0
    for cell in above:
        position = np.int64(where[cell]) - offset
        if 0 <= position < size:
            found += 1
            marks[position >> 6] |= np.uint64(1) << np.uint64(position & 63)
    high = size
    if found == 0:
        return high
    for block in range((size + 63) >> 6):
        word = marks[block]
        marks[block] = 0
        while word:
            rest = word & (word - np.uint64(1))
            position = 64 * block + _BIT_OF[((word ^ rest) * _DE_BRUIJN) >> 58]
            word = rest
            while position < high and row[cells[position]] > lowest:
                high -= 1
                cells[position], cells[high] = cells[high], cells[position]
            if position < high:
                where[cells[position]] = offset + position
    _introsort(row, cells[high:], 2 * int(np.log2(size)) - 1)
    for index in range(high, size):
        where[cells[index]] = offset + index
    return high


@njit(nogil=True, cache=True)
def _left_sum(
    residual: np.ndarray,
    cells: np.ndarray,
    position: int,
    split: int,
    left: float,
    total: float,
) -> float:
    """Return the residuals of ``cells[:split]`` from ``left``, theirs to ``position``.

    As scikit-learn's criterion, it adds the cells from ``position`` or
    subtracts those from the end of the node from ``total``, whichever are
    fewer.
    """
    if split - position <= len(cells) - split:
        for cell in cells[position:split]:
            left += residual[cell]
        return left
    left = total
    for index in range(len(cells) - 1, split - 1, -1):
        left -= residual[cells[index]]
    return left


@njit(nogil=True, cache=True)
def _best_split(
    factors: np.ndarray,
    detected: tuple[np.ndarray, np.ndarray, np.ndarray],
    own: int,
    residual: np.ndarray,
    cells: np.ndarray,
    where: np.ndarray,
    offset: int,
    marks: np.ndarray,
    order: np.ndarray,
    constant: np.ndarray,
    known: int,
    total: float,
    n_draws: int,
    state: np.ndarray,
) -> tuple[int, int, float, int]:
    """Find a node's best split among factors drawn as scikit-learn draws them.

    ``order`` and ``constant`` are scikit-learn's arrays of features and of
    those found constant, whose first ``known`` the node's ancestors found
    constant. The node's draws swap those known factors among themselves, and
    a child's known factors are more, so the order of the node's known
    factors is restored for the nodes after it, as scikit-learn restores it.
    Returns the factor, the number of cells on the left, the threshold, and
    the number of factors known constant in the children; a split of all
    cells means that no factor splits the node.
    """
    lowest, starts, above = detected
    size = len(cells)
    n_constant = known
    remaining = len(order)
    drawn_constants = found = visited = 0
    best_gain = -np.inf
    best_factor, best_position, best_threshold = -1, size, 0.0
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
        first_above = 1
        raised = above[starts[column] : starts[column + 1]]
        if size > 15 and 4 * len(raised) < size:
            # The first partition's pivot, the median of three values, is the
            # lowest value unless two of them are above it.
            samples = np.int64(row[cells[0]] > lowest[column])
            samples += row[cells[size // 2]] > lowest[column]
            samples += row[cells[size - 1]] > lowest[column]
            if samples < 2:
                first_above = _sort_few_above_lowest(
                    row, lowest[column], raised, cells, where, offset, marks
                )
        if first_above == 1:
            _sort_cells(row, cells)
            for position in range(size):
                where[cells[position]] = offset + position
        if row[cells[size - 1]] <= row[cells[0]] + _SAME_VALUE:
            order[drawn], order[n_constant] = order[n_constant], order[drawn]
            found += 1
            n_constant += 1
            continue
        remaining -= 1
        order[remaining], order[drawn] = order[drawn], order[remaining]
        left, position = 0.0, 0
        previous = row[cells[first_above - 1]]
        for split in range(first_above, size):
            value = row[cells[split]]
            if value > previous + _SAME_VALUE:
                left = _left_sum(residual, cells, position, split, left, total)
                position = split
                right = total - left
                gain = left * left / split + right * right / (size - split)
                if gain > best_gain:
                    best_gain, best_factor, best_position = gain, factor, split
                    # scikit-learn halves each float32 value as a double.
                    best_threshold = float(previous) / 2.0 + float(value) / 2.0
            previous = value
    # The order of the known constant factors goes to the nodes after this one.
    order[:known] = constant[:known]
    constant[known:n_constant] = order[known:n_constant]
    return best_factor, best_position, best_threshold, n_constant


@njit(nogil=True, cache=True)
def fit_boosted_trees(
    factors: np.ndarray,
    detected: tuple[np.ndarray, np.ndarray, np.ndarray],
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
) -> tuple[np.ndarray, int, int]:
    """Boost trees on one target as ``GradientBoostingRegressor`` boosts them.

    Args:
        factors: Values of the factors, factors by cells, as float32.
        detected: ``factor_cells(factors)``.
        own: Row of the target among the factors, which leaves it out, or -1.
        target: The target's value in each cell, as float64.
        mean: NumPy's mean of ``target``, scikit-learn's first prediction.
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
        The sum over the trees with a split of each tree's impurity importance
        of each factor but the target, how many such trees there are, and the
        stages.
    """
    n_cells = len(target)
    n_factors = len(factors) - (own >= 0)
    n_draws = max(1, int(max_features * n_factors))
    n_in_bag = max(1, int(subsample * n_cells))
    importance = np.zeros(n_factors)
    tree_importance = np.zeros(n_factors)
    split_trees = 0
    residual = np.empty(n_cells)
    prediction = np.full(n_cells, mean)
    in_bag = np.empty(n_cells, dtype=np.bool_)
    bag = np.empty(n_in_bag, dtype=np.uint32)
    where = np.empty(n_cells, dtype=np.uint32)
    marks = np.zeros((n_in_bag + 63) >> 6, dtype=np.uint64)
    order = np.empty(n_factors, dtype=np.int64)
    constant = np.empty(n_factors, dtype=np.int64)
    improvement = np.empty(max_stages)
    state = np.empty(1, dtype=np.int64)
    first = np.zeros(16, dtype=np.int64)
    last = np.zeros(16, dtype=np.int64)
    known = np.zeros(16, dtype=np.int64)
    impurity = np.zeros(16)
    value = np.zeros(16)
    threshold = np.zeros(16)
    split_by = np.empty(16, dtype=np.int64)
    after = 0.0
    # Numba's generator, one for each thread, draws as NumPy's RandomState.
    np.random.seed(seed)
    stages = max_stages
    for stage in range(max_stages):
        if cancel[0]:
            return importance, split_trees, stage
        # scikit-learn's draw of the cells in the bag, exactly n_in_bag.
        bagged = 0
        previous = after
        before = 0.0
        for cell in range(n_cells):
            in_bag[cell] = np.random.random() * (n_cells - cell) < n_in_bag - bagged
            residual[cell] = target[cell] - prediction[cell]
            if in_bag[cell]:
                bag[bagged] = cell
                where[cell] = bagged
                bagged += 1
            else:
                where[cell] = _OUT_OF_BAG
                before += residual[cell] * residual[cell]
        state[0] = np.random.randint(0, 2**31 - 1)
        for factor in range(n_factors):
            order[factor] = factor
        split_by[:] = -1
        first[:] = 0
        last[:] = 0
        last[1] = bagged
        for node in _BUILD_ORDER:
            start, stop = first[node], last[node]
            size = stop - start
            # The node does not exist when its parent is a leaf.
            if size == 0:
                continue
            cells = bag[start:stop]
            total = squares = 0.0
            for cell in cells:
                total += residual[cell]
                squares += residual[cell] * residual[cell]
            value[node] = total / size
            if node == 1:
                impurity[1] = squares / size - (total / size) * (total / size)
            if node >= 8 or size < 2 or impurity[node] <= _PURE:
                continue
            factor, middle, cut, n_constant = _best_split(
                factors,
                detected,
                own,
                residual,
                cells,
                where,
                start,
                marks,
                order,
                constant,
                known[node],
                total,
                n_draws,
                state,
            )
            if middle == size:
                continue
            row = factors[factor + (0 <= own <= factor)]
            low, high = 0, size
            while low < high:
                if row[cells[low]] <= cut:
                    low += 1
                else:
                    high -= 1
                    cells[low], cells[high] = cells[high], cells[low]
            for position in range(size):
                where[cells[position]] = start + position
            left = _left_sum(residual, cells, 0, middle, 0.0, total)
            right = total - left
            left_squares = 0.0
            for cell in cells[:middle]:
                left_squares += residual[cell] * residual[cell]
            n_left, n_right = float(middle), float(size - middle)
            left_impurity = left_squares / n_left - (left / n_left) * (left / n_left)
            right_impurity = (squares - left_squares) / n_right - (right / n_right) * (
                right / n_right
            )
            gain = impurity[node] - n_right / size * right_impurity
            gain -= n_left / size * left_impurity
            if size / bagged * gain + _PURE < 0:
                continue
            split_by[node], threshold[node] = factor, cut
            tree_importance[factor] += (
                size * impurity[node]
                - n_left * left_impurity
                - n_right * right_impurity
            )
            for child, begin, end, spread in (
                (2 * node, start, start + middle, left_impurity),
                (2 * node + 1, start + middle, stop, right_impurity),
            ):
                first[child], last[child] = begin, end
                impurity[child], known[child] = spread, n_constant
        # scikit-learn's importances of the tree, its gains over the cells in
        # the bag, which add to the sums of the trees before.
        if split_by[1] >= 0:
            split_trees += 1
            for node in _BUILD_ORDER:
                factor = split_by[node]
                if factor >= 0 and tree_importance[factor] != 0:
                    importance[factor] += tree_importance[factor] / bagged
                    tree_importance[factor] = 0.0
        after = 0.0
        for cell in range(n_cells):
            node = 1
            while split_by[node] >= 0:
                factor = split_by[node]
                cell_value = factors[factor + (0 <= own <= factor), cell]
                node = 2 * node + (cell_value > threshold[node])
            prediction[cell] += learning_rate * value[node]
            if not in_bag[cell]:
                difference = target[cell] - prediction[cell]
                after += difference * difference
        n_out = n_cells - bagged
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
                stages = stage + 1
                break
    return importance, split_trees, stages
