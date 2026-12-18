"""The steps of a fate map: matching sinks, biasing the walk, and solving its equations."""

import math
from fractions import Fraction
from typing import Any

import numpy as np
import pandas as pd
import pytest
from scipy.linalg import solve_triangular
from scipy.sparse import csr_matrix

from cytearc.trajectory import SourceSinkLabelsError, fate as fate_module
from cytearc.trajectory.fate import (
    _AbsorbedWalk,
    _add_correction,
    _exact_product,
    _exact_step_differences,
    _exact_sum,
    _grow_pieces,
    _link_weights,
    _make_transition,
    _normalize_pseudotime,
    _step_differences,
    sink_groups,
)


def test_each_cell_gets_the_place_of_its_label_among_the_sinks():
    labels = pd.Series(["B", "A", None, "C", "B"], dtype=object)

    np.testing.assert_array_equal(sink_groups(labels, ["A", "B"]), [1, 0, -1, -1, 1])
    np.testing.assert_array_equal(sink_groups(labels, ["B", "A"]), [0, 1, -1, -1, 0])


def test_missing_sinks_raise_a_typed_error_with_their_labels():
    with pytest.raises(SourceSinkLabelsError) as raised:
        sink_groups(pd.Series(["A", "B", "A", "C"]), ["Z", "A", "Y"])

    error = raised.value
    assert str(error) == "Sink labels were not found in the selected cells: ['Z', 'Y']"
    assert (error.missing_sources, error.missing_sinks) == ((), ("Z", "Y"))
    assert (error.missing_from, error.component_sizes) == ("labels", None)


def test_normalize_pseudotime_edges():
    np.testing.assert_allclose(
        _normalize_pseudotime(np.array([2.0, 4.0, 6.0])),
        [0.0, 0.5, 1.0],
    )
    with pytest.raises(TypeError, match="numeric"):
        _normalize_pseudotime(np.array(["a", "b"]))
    with pytest.raises(ValueError, match="one-dimensional"):
        _normalize_pseudotime(np.array([[1.0, 2.0]]))
    with pytest.raises(ValueError, match="at least two distinct"):
        _normalize_pseudotime(np.array([1.0, 1.0, 1.0]))


@pytest.mark.parametrize("invalid_value", [np.nan, np.inf, -np.inf])
def test_normalize_pseudotime_rejects_nonfinite_values(invalid_value):
    with pytest.raises(ValueError, match="finite"):
        _normalize_pseudotime(np.array([0.0, invalid_value]))


def test_transition_rejects_isolated_transient_cells():
    graph = csr_matrix(np.eye(2))

    with pytest.raises(ValueError, match="1 isolated transient cells"):
        _make_transition(
            graph,
            np.array([0.0, 1.0]),
            np.array([True, False]),
            beta=1.0,
        )


def test_a_link_that_underflows_beside_another_stays_a_link():
    # Both links of cell 0 lead back, over drops of 0.1 and 1. At a bias of 2,000 they
    # keep shares of e^-200 and e^-2000, whose ratio is below the least float.
    graph = csr_matrix(np.array([[0.0, 1.0, 1.0], [1.0, 0.0, 0.0], [1.0, 0.0, 0.0]]))

    transition = _make_transition(
        graph, np.array([1.0, 0.9, 0.0]), np.zeros(3, dtype=bool), beta=2000.0
    )

    assert transition[0, 1] == 1.0
    assert 0.0 < transition[0, 2] < 1e-300


def test_transition_rejects_weights_that_overflow_during_float_conversion():
    if np.finfo(np.longdouble).max <= np.finfo(np.float64).max:
        pytest.skip("long double does not exceed float64 on this platform")
    graph = csr_matrix(np.array([[0, 1], [1, 0]], dtype=np.longdouble))
    graph.data[:] = np.finfo(np.longdouble).max

    with pytest.raises(ValueError, match="remain finite"):
        _make_transition(graph, np.array([0.0, 1.0]), np.array([False, True]), beta=1.0)


def test_transition_rejects_weights_that_underflow_during_float_conversion():
    longdouble_min = np.nextafter(np.longdouble(0), np.longdouble(1))
    float64_min = np.nextafter(np.float64(0), np.float64(1))
    if longdouble_min >= np.longdouble(float64_min):
        pytest.skip(
            "Platform longdouble has no wider exponent range than float64, so "
            "an underflowing weight cannot be constructed here"
        )
    tiny = longdouble_min
    graph = csr_matrix(
        (
            np.array([tiny, tiny], dtype=np.longdouble),
            (np.array([0, 1]), np.array([1, 0])),
        ),
        shape=(2, 2),
    )

    with pytest.raises(ValueError, match="remain positive"):
        _make_transition(
            graph,
            np.array([0.0, 1.0]),
            np.array([False, True]),
            beta=1.0,
        )


# The equations of a walk and their solver


def _linked(n_cells: int, links: dict[tuple[int, int], float]) -> csr_matrix:
    """Return the symmetric graph of ``links``, each listed once with its weight."""
    weights = np.zeros((n_cells, n_cells))
    for (first, second), weight in links.items():
        weights[first, second] = weights[second, first] = weight
    return csr_matrix(weights)


def _absorbed(graph: csr_matrix, absorbing: Any) -> _AbsorbedWalk:
    """Return the walk on ``graph``, without a bias, that the cells in ``absorbing`` end."""
    ends = np.isin(np.arange(graph.shape[0]), absorbing)
    weights = _link_weights(graph.data, graph.indices, graph.indptr)
    walk = _make_transition(graph.copy(), np.linspace(0.0, 1.0, len(ends)), ends, 0.0)
    return _AbsorbedWalk(walk, weights, ends)


def _pieces(
    graph: csr_matrix, absorbing: Any, most_cells: int, strong: float
) -> list[list[int]]:
    """Return the cells of each piece that grows over the links of ``graph``."""
    weights = _link_weights(graph.data, graph.indices, graph.indptr)
    walk = graph.multiply(1.0 / graph.sum(axis=1)).tocsr()
    ends = np.isin(np.arange(graph.shape[0]), absorbing)
    pieces = _grow_pieces(
        walk.data, walk.indices, walk.indptr, ends, weights, most_cells, strong
    )
    np.testing.assert_array_equal(pieces < 0, ends)
    return sorted(
        np.flatnonzero(pieces == piece).tolist() for piece in np.unique(pieces[~ends])
    )


def test_link_weights_are_relative_and_leave_out_links_of_a_cell_to_itself():
    largest = np.finfo(np.float64).max
    graph = _linked(4, {(0, 1): largest, (1, 2): largest / 4, (2, 2): largest})

    weights = _link_weights(graph.data, graph.indices, graph.indptr)

    # The sums of the weights themselves would overflow. Cell 3 has no link.
    np.testing.assert_allclose(weights, [1.0, 1.25, 0.25, 0.0], rtol=1e-15)


# Two triangles of cells with links of 1, joined by a link of 0.2 between cells 3
# and 4, and sinks 0 and 7 that hang on them.
_TRIANGLES = _linked(
    8,
    {
        (0, 1): 0.1,
        **{(1, 2): 1.0, (1, 3): 1.0, (2, 3): 1.0},
        (3, 4): 0.2,
        **{(4, 5): 1.0, (4, 6): 1.0, (5, 6): 1.0},
        (6, 7): 0.1,
    },
)


@pytest.mark.parametrize(
    ("most_cells", "strong", "expected"),
    [
        # The link of 0.2 carries less than a quarter of what the others do.
        (6, 0.25, [[1, 2, 3], [4, 5, 6]]),
        (6, 0.15, [[1, 2, 3, 4, 5, 6]]),
        (6, 0.0, [[1, 2, 3, 4, 5, 6]]),
        # Cell 6 takes the last cell that it is linked to, which leaves cell 4 over,
        # and cell 3 leaves cell 1.
        (2, 0.25, [[1], [2, 3], [4], [5, 6]]),
    ],
)
def test_pieces_grow_over_strong_links_up_to_their_size(most_cells, strong, expected):
    assert _pieces(_TRIANGLES, [0, 7], most_cells, strong) == expected


def test_a_link_is_strong_only_when_it_is_for_both_of_its_cells():
    # The links of cells 4 to 6 weigh a tenth of those of cells 1 to 3, and so does
    # the link between the two groups, which is as strong as any for cell 4 alone.
    links = {(0, 1): 0.1, (1, 2): 1.0, (2, 3): 1.0, (1, 3): 1.0}
    links |= {(3, 4): 0.1, (4, 5): 0.1, (5, 6): 0.1, (4, 6): 0.1, (6, 7): 0.1}

    assert _pieces(_linked(8, links), [0, 7], 6, 0.25) == [[1, 2, 3], [4, 5, 6]]


def test_what_is_left_between_full_pieces_joins_the_strongest_neighbor():
    # A path of 17 cells takes two pieces of 8, and leaves cell 1 over, whose one
    # strong link leads to cell 2. The sinks are cells 0 and 18.
    path = _linked(19, {(cell, cell + 1): 1.0 for cell in range(18)})

    assert _pieces(path, [0, 18], 8, 0.25) == [list(range(1, 10)), list(range(10, 18))]
    # With a weak link, it stays a piece of its own.
    path[1, 2] = path[2, 1] = 0.2
    assert _pieces(path, [0, 18], 8, 0.25) == [
        [1],
        list(range(2, 10)),
        list(range(10, 18)),
    ]


def test_what_is_left_over_follows_its_neighbor_into_a_full_piece():
    # Cells 2 to 9 fill a piece. Cell 1 is left over and goes to it. A walk steps from
    # cell 0 to cell 1 alone, and hardly ever back, so cell 0 goes where cell 1 went.
    steps = np.diag(np.ones(9), 1) + np.diag(np.ones(9), -1)
    steps[0, 1], steps[1, 0] = 1.0, 0.01
    walk = csr_matrix(steps)

    pieces = _grow_pieces(
        walk.data, walk.indices, walk.indptr, np.zeros(10, bool), np.ones(10), 8, 0.25
    )

    assert (pieces == pieces[9]).all()


@pytest.mark.parametrize("first", [1.0, 0.9])
def test_what_is_left_over_goes_where_its_strongest_link_leads(first):
    # Cells 16 to 9 and 8 to 1 fill two pieces, each along a path. Cell 0 is linked to
    # the last cell of both, which leaves it over.
    links = {(cell, cell + 1): 1.0 for cell in (*range(1, 8), *range(9, 16))}
    links |= {(0, 1): first, (0, 9): 1.9 - first}

    pieces = _pieces(_linked(17, links), [], 8, 0.25)

    paths = [list(range(1, 9)), list(range(9, 17))]
    paths[0 if first == 1.0 else 1].insert(0, 0)
    assert pieces == sorted(paths)


def test_a_piece_that_lost_its_cells_is_not_counted(monkeypatch):
    # Pieces may take 10 of the 20 cells here. Cells 19 to 11 are a path, and cells 10
    # and 9 hang on its end. The first piece takes cell 10 and leaves cell 9 over,
    # which starts the second. Cells 8 to 0, another path, are the third.
    links = {(cell, cell + 1): 1.0 for cell in (*range(8), *range(11, 19))}
    links |= {(9, 11): 1.0, (10, 11): 1.0, (8, 20): 1.0, (19, 21): 1.0}
    monkeypatch.setattr(fate_module, "_MOST_PIECES", 2)

    walk = _absorbed(_linked(22, links), [20, 21])

    assert walk._n_pieces == 2 and walk._coarse is not None
    np.testing.assert_array_equal(walk._piece, np.repeat([1, 0], [9, 11]))


def test_what_is_left_over_goes_to_a_full_piece_and_not_to_other_cells_left_over():
    # Cells 2 to 9 fill a piece. A walk hardly steps out of cell 1 but to itself, so
    # cell 1 stays alone. Cell 0 steps to it the most, and to cell 2 nearly as often.
    steps = np.diag(np.ones(9), 1) + np.diag(np.ones(9), -1)
    steps[0, 1], steps[0, 2] = 1.0, 0.9
    steps[1, [0, 1, 2]] = 0.01, 1.0, 0.01
    walk = csr_matrix(steps)

    pieces = _grow_pieces(
        walk.data, walk.indices, walk.indptr, np.zeros(10, bool), np.ones(10), 8, 0.25
    )

    assert (pieces[[0, *range(2, 10)]] == pieces[9]).all() and pieces[1] != pieces[9]


def test_parts_that_no_link_joins_stay_pieces_of_their_own(monkeypatch):
    # Five pairs of cells, each beside a sink of its own.
    links = {
        (3 * part + cell, 3 * part + cell + 1): 1.0
        for part in range(5)
        for cell in (0, 1)
    }
    monkeypatch.setattr(fate_module, "_MOST_PIECES", 3)

    walk = _absorbed(_linked(15, links), range(0, 15, 3))

    assert walk._n_pieces == 5
    np.testing.assert_array_equal(np.sort(walk._piece), np.repeat(range(5), 2))
    np.testing.assert_array_equal(walk._piece[::2], walk._piece[1::2])


def test_pieces_stay_within_their_number_where_the_links_allow_it(monkeypatch):
    # Links between the 40 pairs of cells are weak, so strong links make 40 pieces.
    links = {(cell, cell + 1): 1.0 if cell % 2 else 0.01 for cell in range(81)}
    path = _linked(82, links)
    assert _absorbed(path, [0, 81])._n_pieces == 40

    monkeypatch.setattr(fate_module, "_MOST_PIECES", 12)
    walk = _absorbed(path, [0, 81])

    assert walk._n_pieces <= 12
    ends = np.arange(82) == 81
    values, excess, _ = walk.solve(ends.astype(float), 0.0, 1e-9, 1000)
    # Resistances in series: 100 for each weak link and 1 for each strong one.
    passed = np.cumsum([0.0] + [1.0 / links[cell, cell + 1] for cell in range(81)])
    assert excess <= 1.0
    np.testing.assert_allclose(values, passed / passed[-1], rtol=0.0, atol=1e-6)


def test_pieces_grow_no_larger_than_their_number_needs(monkeypatch):
    # On a 12 by 12 grid, pieces of up to 7 cells make 23 with those left between
    # them, one too many here, and pieces of up to 14 make 11.
    cell = np.arange(144).reshape(12, 12)
    links = np.vstack(
        [
            np.column_stack((cell[1:].ravel(), cell[:-1].ravel())),
            np.column_stack((cell[:, 1:].ravel(), cell[:, :-1].ravel())),
        ]
    )
    grid = _linked(144, {(int(a), int(b)): 1.0 for a, b in links})
    monkeypatch.setattr(fate_module, "_MOST_PIECES", 22)
    assert math.ceil(142 / 22) == 7 and len(_pieces(grid, [0, 143], 7, 0.25)) > 22

    n_pieces = _absorbed(grid, [0, 143])._n_pieces

    assert n_pieces == len(_pieces(grid, [0, 143], 14, 0.25)) <= 22


def _coarse_equations(monkeypatch: pytest.MonkeyPatch, *walk: Any) -> np.ndarray:
    factored = []
    splu = fate_module.splu

    def watched(matrix: Any, **settings: Any) -> Any:
        factored.append(matrix.toarray())
        return splu(matrix, **settings)

    monkeypatch.setattr(fate_module, "splu", watched)
    _absorbed(*walk)
    return np.asarray(factored[0])


def test_the_equations_of_the_pieces_are_those_of_their_links(monkeypatch):
    # On a path with the links 1, 8, 2, 4 and 3, pieces take cells 1 and 2 and
    # cells 3 and 4. Without a bias, a walk crosses each link by its weight: 2
    # between the pieces, 1 to the first sink and 3 to the second, over 8. The piece of
    # the last cells comes first.
    links = dict(
        zip([(0, 1), (1, 2), (2, 3), (3, 4), (4, 5)], [1.0, 8.0, 2.0, 4.0, 3.0])
    )

    equations = _coarse_equations(monkeypatch, _linked(6, links), [0, 5])

    np.testing.assert_allclose(
        equations, np.array([[5.0, -2.0], [-2.0, 3.0]]) / 8.0, rtol=1e-14
    )


def test_a_chance_to_leave_a_piece_of_1e_20_is_not_rounded_away(monkeypatch):
    # Two pairs of cells, each linked to one sink alone. One minus the chance to stay
    # in a pair would be 0.
    links = {(0, 1): 1e-20, (1, 2): 1.0, (3, 4): 1.0, (4, 5): 3e-20}

    equations = _coarse_equations(monkeypatch, _linked(6, links), [0, 5])

    np.testing.assert_allclose(np.diag(equations), [3e-20, 1e-20], rtol=1e-14)
    assert np.count_nonzero(equations) == 2


# Arithmetic that keeps what it rounds away


def _floats(seed: int, n_values: int, span: float) -> np.ndarray:
    """Return floats of either sign whose sizes span ``2 * span`` powers of ten."""
    rng = np.random.default_rng(seed)
    return rng.choice([-1.0, 1.0], n_values) * 10.0 ** rng.uniform(
        -span, span, n_values
    )


@pytest.mark.parametrize("span", [0.1, 10.0, 100.0])
def test_sums_and_products_keep_exactly_what_they_round_away(span):
    for first, second in zip(_floats(1, 500, span), _floats(2, 500, span)):
        total, lost = _exact_sum(first, second)
        assert Fraction(total) + Fraction(lost) == Fraction(first) + Fraction(second)
        assert abs(lost) <= 2.0**-53 * abs(total)
        product, lost = _exact_product(first, second)
        assert Fraction(product) + Fraction(lost) == Fraction(first) * Fraction(second)
        assert abs(lost) <= 2.0**-53 * abs(product)


def test_steps_between_cells_are_summed_in_twice_the_precision():
    # 200 links of one cell whose steps nearly cancel: about 1e-20 is left of terms
    # up to 1, which a plain sum loses.
    rng = np.random.default_rng(3)
    n_links = 200
    chances = rng.dirichlet(np.ones(n_links))
    # Numbers of many sizes, whose differences round. Those of rng.random() do not.
    values = np.append(0.5, 10.0 ** rng.uniform(-6.0, 0.0, n_links))
    remainders = np.append(0.0, _floats(4, n_links, 1.0) * 1e-20)
    row = [Fraction(chance) for chance in chances]
    others = [Fraction(v) + Fraction(r) for v, r in zip(values[1:], remainders[1:])]
    # The value of the cell that leaves 1e-20, as a float and its remainder.
    value = sum(p * x for p, x in zip(row, others)) / sum(row) + Fraction(1, 10**20)
    values[0] = float(value)
    remainders[0] = float(value - Fraction(values[0]))
    exact = float(
        sum(
            p * (Fraction(values[0]) + Fraction(remainders[0]) - x)
            for p, x in zip(row, others)
        )
    )
    assert abs(exact - 1e-20) < 1e-24
    arrays = (
        chances,
        np.arange(1, n_links + 1),
        np.append([0], np.full(n_links + 1, n_links)),
        np.append(False, np.ones(n_links, dtype=bool)),
        values,
    )
    plain, twice = np.full((2, n_links + 1), np.nan)

    _step_differences(*arrays, plain)
    _exact_step_differences(*arrays, remainders, twice)

    assert abs(twice[0] - exact) < 1e-9 * abs(exact)
    assert abs(plain[0] - exact) > 1e-19
    # The other cells end the walk.
    np.testing.assert_array_equal((plain[1:], twice[1:]), 0.0)


def test_both_kernels_take_the_mean_over_the_links_of_each_cell():
    graph = _linked(4, {(0, 1): 1.0, (1, 2): 3.0, (2, 3): 1.0})
    walk = graph.multiply(1.0 / graph.sum(axis=1)).tocsr()
    ends = np.array([True, False, False, True])
    arrays = (
        walk.data,
        walk.indices,
        walk.indptr,
        ends,
        np.array([0.25, 0.5, 1.5, 9.0]),
    )
    plain, twice = np.empty((2, 4))

    _step_differences(*arrays, plain)
    _exact_step_differences(*arrays, np.array([0.0, 0.0, 4.0, 0.0]), twice)

    # Cells 1 and 2 step to a sink with 1/4, and to each other with 3/4. The second
    # kernel takes cell 2 at 1.5 + 4.
    np.testing.assert_allclose(plain, [0.0, 0.0625 - 0.75, 0.75 - 7.5 / 4, 0.0])
    np.testing.assert_allclose(twice, [0.0, 0.0625 - 3.75, 3.75 - 3.5 / 4, 0.0])


def test_a_correction_goes_into_values_and_what_they_round_away():
    ends = np.array([False, False, False, True])
    values = np.array([0.5, 1.0, -3e20, 1.0])
    remainders = np.array([1e-20, 0.0, 123.0, 0.0])
    correction = np.array([1e-25, 1e-30, 3e20, 7.0])

    _add_correction(ends, values, remainders, correction)

    # What is left when a far too large value is taken back moves from the remainder
    # into the value. A cell that ends the walk keeps its value.
    np.testing.assert_array_equal(values, [0.5, 1.0, 123.0, 1.0])
    np.testing.assert_allclose(remainders, [1.00001e-20, 1e-30, 0.0, 0.0], rtol=1e-12)


def _two_sweeps(transition: csr_matrix, residual: np.ndarray) -> np.ndarray:
    """Return two Gauss-Seidel sweeps on cells 1 and 2 between sinks 0 and 3.

    The first goes from the later cell to the earlier one, and the second back.
    Triangular solves give them. No walk goes on from a sink.
    """
    system = np.eye(4) - transition.toarray()
    system[[0, 3]] = np.eye(4)[[0, 3]]
    correction = np.zeros(4)
    for permutation in (np.array([0, 3, 2, 1]), np.array([0, 3, 1, 2])):
        remainder = residual - system @ correction
        correction[permutation] += solve_triangular(
            system[np.ix_(permutation, permutation)],
            remainder[permutation],
            lower=True,
        )
    return correction


def test_pieces_that_nothing_leaves_are_left_to_the_sweeps():
    # Cells 1 and 2 are linked to each other alone, so the equation of their piece
    # is singular.
    graph = _linked(4, {(1, 2): 1.0})
    walk = _absorbed(graph, [0, 3])
    residual = np.array([1.0, 2.0, 3.0, 4.0])
    assert walk._n_pieces == 1 and walk._coarse is None

    corrected = walk._precondition(residual)

    np.testing.assert_allclose(corrected, _two_sweeps(graph, residual), rtol=1e-14)
    np.testing.assert_array_equal(corrected[[0, 3]], residual[[0, 3]])


def test_a_coarse_correction_that_is_not_finite_is_left_to_the_sweeps(monkeypatch):
    # Cells 1 and 2 step to a sink with a chance of 1/4, so the correction of their
    # piece changes the result. A factor that solves it to NaN, as that of a nearly
    # singular system can overflow, leaves the two sweeps alone.
    graph = _linked(4, {(0, 1): 1.0, (1, 2): 3.0, (2, 3): 1.0})
    residual = np.array([1.0, 2.0, 3.0, 4.0])
    walk = _absorbed(graph, [0, 3])
    sweeps = _two_sweeps(walk._transition, residual)
    assert not np.allclose(walk._precondition(residual), sweeps, rtol=1e-3)

    class Overflowing:
        def solve(self, totals: np.ndarray) -> np.ndarray:
            return np.full_like(totals, np.nan)

    monkeypatch.setattr(walk, "_coarse", Overflowing())

    np.testing.assert_allclose(walk._precondition(residual), sweeps, rtol=1e-14)


def test_the_sweeps_and_the_pieces_solve_a_walk_of_one_piece_of_equal_cells():
    # All the cells of a piece have one value here, the coarse system's only freedom,
    # so one application of the preconditioner solves the equations.
    graph = _linked(4, {(0, 1): 1e-9, (1, 2): 1.0, (2, 3): 1e-9})
    walk = _absorbed(graph, [0, 3])
    ends = np.array([0.0, 0.0, 0.0, 1.0])

    values, excess, _ = walk.solve(ends, 0.0, 1e-18, 1000)

    assert excess <= 1.0
    # Resistances of 1e9, 1 and 1e9 in series.
    total = 2e9 + 1.0
    np.testing.assert_allclose(
        values, [0.0, 1e9 / total, (1e9 + 1.0) / total, 1.0], rtol=1e-9
    )
