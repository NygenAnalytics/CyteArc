"""The steps of a fate map: matching sinks, biasing the walk, and solving its equations."""

import warnings
from fractions import Fraction
from typing import Any

import numpy as np
import pandas as pd
import pytest
from scipy.sparse import csr_matrix

from cytearc.trajectory import SourceSinkLabelsError, fate as fate_module
from cytearc.trajectory.fate import (
    _AbsorbedWalk,
    _add_correction,
    _chance,
    _eliminate,
    _exact_product,
    _exact_step_differences,
    _exact_sum,
    _grow_pieces,
    _make_transition,
    _normalize_pseudotime,
    _step_differences,
    _substitute,
    sink_groups,
)
from tests.perturbation_helpers import python_kernel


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


# The pieces that cells grow into


def _linked(n_cells: int, links: dict[tuple[int, int], float]) -> csr_matrix:
    """Return the symmetric graph of ``links``, each listed once with its weight."""
    weights = np.zeros((n_cells, n_cells))
    for (first, second), weight in links.items():
        weights[first, second] = weights[second, first] = weight
    return csr_matrix(weights)


def _rows(steps: csr_matrix, absorbing: Any) -> tuple[np.ndarray, ...]:
    """Return a walk as the kernels take it, which the cells in ``absorbing`` end."""
    ends = np.isin(np.arange(steps.shape[0]), absorbing)
    return steps.data, steps.indices, steps.indptr, ends


def _unbiased(graph: csr_matrix) -> csr_matrix:
    """Return the steps of a walk that takes each link by its weight."""
    return csr_matrix(graph.multiply(1.0 / graph.sum(axis=1)))


def _pieces(
    steps: csr_matrix, absorbing: Any, most_cells: int = 8, strong: float = 0.25
) -> tuple[list[list[int]], np.ndarray]:
    """Return the cells of each piece, in the order of the pieces, and all visits."""
    walk = _rows(steps, absorbing)
    pieces, visits, count = _grow_pieces(*walk, most_cells, strong)
    # Each piece has two cells or more. The cells outside count for nothing.
    assert (np.bincount(pieces[pieces >= 0], minlength=count) >= 2).all()
    assert (pieces[walk[3]] == -1).all()
    np.testing.assert_array_equal(visits > 0.0, pieces >= 0)
    return [np.flatnonzero(pieces == piece).tolist() for piece in range(count)], visits


@pytest.mark.parametrize(
    ("strong", "expected"),
    # The link of 0.2 carries less than a quarter of what the others do.
    [(0.25, [[4, 5, 6], [1, 2, 3]]), (0.15, [[1, 2, 3, 4, 5, 6]])],
)
def test_pieces_grow_over_the_links_that_are_strong(strong, expected):
    # Two triangles with links of 1, joined by a link of 0.2 between cells 3 and 4,
    # and sinks 0 and 7 that hang on them.
    links = {(1, 2): 1.0, (1, 3): 1.0, (2, 3): 1.0, (3, 4): 0.2}
    links |= {(4, 5): 1.0, (4, 6): 1.0, (5, 6): 1.0, (0, 1): 0.1, (6, 7): 0.1}

    assert _pieces(_unbiased(_linked(8, links)), [0, 7], 6, strong)[0] == expected


def test_a_link_is_strong_only_when_it_is_for_both_of_its_cells():
    # The links of cells 4 to 6 weigh a tenth of those of cells 1 to 3, and so does
    # the link between the two groups, which is as strong as any for cell 4 alone.
    links = {(0, 1): 0.1, (1, 2): 1.0, (2, 3): 1.0, (1, 3): 1.0}
    links |= {(3, 4): 0.1, (4, 5): 0.1, (5, 6): 0.1, (4, 6): 0.1, (6, 7): 0.1}

    grown, _ = _pieces(_unbiased(_linked(8, links)), [0, 7], 6)

    assert grown == [[4, 5, 6], [1, 2, 3]]
    # Whichever of the two groups comes first.
    turned = {(7 - first, 7 - second): link for (first, second), link in links.items()}
    grown, _ = _pieces(_unbiased(_linked(8, turned)), [0, 7], 6)
    assert grown == [[4, 5, 6], [1, 2, 3]]


def test_pieces_grow_from_the_last_cell_up_to_their_size():
    # A path of cells 1 to 11 with sinks at both ends.
    path = _unbiased(_linked(13, {(cell, cell + 1): 1.0 for cell in range(12)}))

    assert _pieces(path, [0, 12], 4)[0] == [
        [8, 9, 10, 11],
        [4, 5, 6, 7],
        [1, 2, 3],
    ]
    # Pieces of two leave cell 1 over, whose likeliest step leads to cell 2.
    path[1, 0] = 0.4
    assert _pieces(path, [0, 12], 2)[0] == [
        [10, 11],
        [8, 9],
        [6, 7],
        [4, 5],
        [1, 2, 3],
    ]


@pytest.mark.parametrize("near", [1, 9])
def test_a_lone_cell_joins_the_piece_that_its_likeliest_step_leads_to(near):
    # Cells 16 to 9 and 8 to 1 fill two pieces, each along a path. Cell 0 is linked to
    # the last cell of both, which leaves it over.
    links = {(cell, cell + 1): 1.0 for cell in (*range(1, 8), *range(9, 16))}
    links |= {(0, 1): 0.9, (0, 9): 0.9} | {(0, near): 1.0}

    grown, _ = _pieces(_unbiased(_linked(17, links)), [])

    expected = [list(range(9, 17)), list(range(1, 9))]
    expected[0 if near == 9 else 1].insert(0, 0)
    assert grown == expected


def test_two_lone_cells_make_a_piece_of_their_own():
    # The weights fall by a factor of 5 from cell to cell, so only the link of cells 0
    # and 1 is strong for both of its cells. Cell 2 goes to them. Cells 3 and 4 and
    # cells 5 and 6 pair up, each with the one that its heavier link leads to.
    falling = _linked(8, {(cell, cell + 1): 5.0**-cell for cell in range(7)})

    grown, _ = _pieces(_unbiased(falling), [7])

    assert grown == [[0, 1, 2], [5, 6], [3, 4]]


def test_a_lone_cell_whose_likeliest_step_ends_the_walk_stays_outside():
    # Cells 0 to 2 are a group whose only way out leads over cell 3, which hardly ever
    # steps back to it, but to the sink, cell 4. As a cell of the group, it would let
    # the whole group out at once. Cell 5 has no link but to the sink.
    links = {(0, 1): 1.0, (0, 2): 1.0, (1, 2): 1.0}
    links |= {(2, 3): 1e-6, (3, 4): 1.0, (4, 5): 1.0}

    grown, visits = _pieces(_unbiased(_linked(6, links)), [4])

    assert grown == [[0, 1, 2]]
    np.testing.assert_array_equal(visits[3:], 0.0)


def test_the_visits_of_a_walk_without_a_bias_are_the_weights_of_the_links():
    # Without a bias, a walk visits a cell in proportion to the weight of its links.
    rng = np.random.default_rng(2)
    links = np.triu(rng.random((80, 80)) < 0.06, 1) * 10.0 ** rng.uniform(-2, 2)
    links *= 10.0 ** rng.uniform(-1.0, 1.0, links.shape)
    links[np.arange(79), np.arange(1, 80)] = 1.0
    graph = csr_matrix(links + links.T)

    grown, visits = _pieces(_unbiased(graph), [0, 40])

    assert len(grown) > 8 and sum(map(len, grown)) >= 76
    weights = np.ravel(graph.sum(axis=1))
    for cells in grown:
        np.testing.assert_allclose(
            visits[cells] / visits[cells[0]],
            weights[cells] / weights[cells[0]],
            rtol=1e-13,
        )


def test_the_visits_of_a_biased_walk_rise_to_where_it_goes():
    # Between the sinks of a path, a step forward is twice as likely as one back, so a
    # walk that stays visits each cell twice as often as the one before.
    steps = np.diag(np.full(6, 2 / 3), 1) + np.diag(np.full(6, 1 / 3), -1)

    grown, visits = _pieces(csr_matrix(steps), [0, 6])

    assert grown == [[1, 2, 3, 4, 5]]
    np.testing.assert_allclose(visits[1:6], 2.0 ** np.arange(-4.0, 1.0), rtol=1e-15)


def test_a_cell_that_no_step_leads_to_counts_for_nothing():
    # A strong bias can round one direction of a link to 0. Cell 2 steps to cell 0
    # alone, which never steps back to it, but to cell 1 and to the sink, cell 3.
    steps = csr_matrix(
        [[0.0, 0.6, 0.0, 0.4], [1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0], [0.0] * 4]
    )

    pieces, visits, count = _grow_pieces(*_rows(steps, [3]), 8, 0.25)

    assert count == 1
    np.testing.assert_array_equal(pieces, [0, 0, 0, -1])
    np.testing.assert_allclose(visits, [1.0 / 0.6, 1.0, 0.0, 0.0], rtol=1e-15)


# The equations of a walk and their solver


def _absorbed(graph: csr_matrix, absorbing: Any) -> _AbsorbedWalk:
    """Return the walk on ``graph``, without a bias, that the cells in ``absorbing`` end."""
    ends = np.isin(np.arange(graph.shape[0]), absorbing)
    walk = _make_transition(graph.copy(), np.linspace(0.0, 1.0, len(ends)), ends, 0.0)
    return _AbsorbedWalk(walk, ends)


def _levels(walk: _AbsorbedWalk) -> list[_AbsorbedWalk]:
    """Return a walk and the ever smaller ones between its pieces."""
    below = walk._between
    return [walk] + ([] if below is None else _levels(below))


@pytest.fixture
def in_levels(monkeypatch: pytest.MonkeyPatch) -> None:
    """Solve walks of few cells piece by piece too, down to a single cell."""
    monkeypatch.setattr(fate_module, "_MOST_ELIMINATED", 1)


def _between_pieces(walk: _AbsorbedWalk) -> np.ndarray:
    assert walk._between is not None
    data, indices, indptr, ends = walk._between._steps
    np.testing.assert_array_equal(np.flatnonzero(ends), [len(ends) - 1])
    return csr_matrix((data, indices, indptr), (len(ends), len(ends))).toarray()


def test_the_walk_between_pieces_takes_their_links_by_weight(in_levels):
    # On a path with the links 1, 9, 2, 4 and 3, pieces take cells 1 and 2 and
    # cells 3 and 4. Without a bias, a walk crosses each link by its weight: 2
    # between the pieces, 1 to the first sink and 3 to the second.
    weights = [1.0, 9.0, 2.0, 4.0, 3.0]
    links = {(cell, cell + 1): weight for cell, weight in enumerate(weights)}

    walk = _absorbed(_linked(6, links), [0, 5])

    np.testing.assert_array_equal(walk._piece, [2, 0, 0, 1, 1, 2])
    np.testing.assert_allclose(
        _between_pieces(walk),
        [[0.0, 2 / 3, 1 / 3], [2 / 5, 0.0, 3 / 5], [0.0, 0.0, 0.0]],
        rtol=1e-14,
    )


def test_steps_to_a_cell_outside_of_the_pieces_end_the_walk_between_them(in_levels):
    # Cells 1 and 2 make up the one piece. Cell 3 steps to the sink, cell 4, with 9/10.
    links = {(1, 2): 1.0, (0, 1): 1.0, (2, 3): 0.1, (3, 4): 0.9}

    walk = _absorbed(_linked(5, links), [0, 4])

    np.testing.assert_array_equal(walk._piece, [1, 0, 0, 1, 1])
    np.testing.assert_allclose(_between_pieces(walk), [[0.0, 1.0], [0.0, 0.0]])


def test_a_chance_to_leave_a_piece_of_1e_20_is_not_rounded_away(in_levels):
    # Two pairs of cells, each linked to one sink alone. One minus the chance to stay
    # in a pair would be 0.
    links = {(0, 1): 1e-20, (1, 2): 1.0, (3, 4): 1.0, (4, 5): 4e-20}

    walk = _absorbed(_linked(6, links), [0, 5])
    steps = walk._precondition(np.array([0.0, 1.0, 1.0, 1.0, 1.0, 0.0]))

    # A walk leaves the first pair once in 2e20 steps, two for each way between its
    # cells, and the second one four times as often.
    np.testing.assert_allclose(steps, [0, 2e20, 2e20, 5e19, 5e19, 0], rtol=1e-14)


def _graph_with_weights(kind: str, n_cells: int) -> csr_matrix:
    """Return a star, or a path whose weights rise, fall or jump, with other links."""
    rng = np.random.default_rng(8)
    before = np.arange(n_cells - 1)
    if kind == "star":
        return _linked(n_cells, {(0, cell): 1.0 for cell in range(1, n_cells)})
    if kind in ("rising", "falling"):
        # By a factor of 5 from cell to cell, over 400 cells at a time.
        powers = before % 400 if kind == "rising" else -(before % 400)
        weights = 5.0**powers
        return _linked(n_cells, dict(zip(zip(before, before + 1), weights)))
    linked = np.triu(rng.random((n_cells, n_cells)) < 4.0 / n_cells, 1)
    linked[before, before + 1] = True
    weights = np.where(linked, 10.0 ** rng.uniform(-8.0, 8.0, linked.shape), 0.0)
    return csr_matrix(weights + weights.T)


@pytest.mark.parametrize("kind", ["star", "rising", "falling", "any weights"])
def test_each_walk_between_pieces_has_at_most_half_the_cells(in_levels, kind):
    walk = _absorbed(_graph_with_weights(kind, 1200), [1, 700])

    sizes = [int(level._transient.sum()) for level in _levels(walk)]

    assert sizes[0] == 1198 and sizes[-1] <= 1
    assert all(2 * below <= above for above, below in zip(sizes, sizes[1:]))


@pytest.mark.parametrize("on_a_path", [0, 4])
def test_cells_that_link_to_sinks_alone_need_no_pieces(in_levels, on_a_path):
    # 600 cells hang on the sink cell 600, beside a path of some cells that leads to it.
    links = {(cell, 600): 1.0 + cell for cell in range(600)}
    links |= {(cell, cell + 1): 1.0 for cell in range(600, 600 + on_a_path)}
    n_cells = 601 + on_a_path

    walk = _absorbed(_linked(n_cells, links), [600])

    pieces = 1 if on_a_path else 0
    sizes = [int(level._transient.sum()) for level in _levels(walk)]
    assert sizes == [n_cells - 1, pieces]
    values, excess, _ = walk.solve(np.zeros(n_cells), 1.0, 1e-12, 100)
    assert excess <= 1.0
    # One step ends a walk from the others. Those on the path take 7, 12, 15 and 16.
    np.testing.assert_allclose(values[:600], 1.0, rtol=1e-12)
    np.testing.assert_allclose(values[601:], [7, 12, 15, 16][:on_a_path], rtol=1e-12)


@pytest.mark.parametrize("most_eliminated", [500, 1])
def test_a_group_that_the_walk_never_leaves_is_not_solved(monkeypatch, most_eliminated):
    # Cells 1 and 2 are linked to each other alone, and cells 3 to 5 lead to the sink.
    monkeypatch.setattr(fate_module, "_MOST_ELIMINATED", most_eliminated)
    links = {(1, 2): 1.0, (3, 4): 1.0, (4, 5): 1.0, (5, 6): 1.0}
    walk = _absorbed(_linked(7, links), [0, 6])

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        values, excess, iterations = walk.solve(np.zeros(7), 1.0, 0.5, 1000)

    # Any value leaves their equations off by 1, twice the limit. The solve gives up.
    assert excess >= 2.0 and iterations < 200
    assert np.isfinite(values).all()


def _small_walk(seed: int, n_cells: int) -> np.ndarray:
    """Return the chances of a walk's steps, whose last column is its end.

    Those between cells span ten powers of ten, and it ends once in 1e20 steps.
    """
    rng = np.random.default_rng(seed)
    chances = 10.0 ** rng.uniform(-10.0, 0.0, (n_cells, n_cells + 1))
    chances[np.arange(n_cells), np.arange(n_cells)] = 0.0
    chances[:, -1] *= 1e-20
    return np.asarray(chances / chances.sum(axis=1, keepdims=True))


@pytest.mark.parametrize("seed", range(4))
def test_elimination_is_right_to_the_last_digits_for_a_walk_of_any_length(seed):
    chances = _small_walk(seed, 7)
    residual = np.random.default_rng(seed).random(7)
    # Gauss-Jordan elimination in fractions, where nothing rounds.
    rows = [[-Fraction(chance) for chance in row[:7]] for row in chances]
    for cell, row in enumerate(rows):
        row[cell] = sum(map(Fraction, chances[cell]))
        row.append(Fraction(residual[cell]))
    for cell in range(7):
        rows[cell] = [value / rows[cell][cell] for value in rows[cell]]
        for other in {*range(7)} - {cell}:
            factor = rows[other][cell]
            rows[other] = [a - factor * b for a, b in zip(rows[other], rows[cell])]
    exact = [float(row[-1]) for row in rows]
    values = residual.copy()

    _eliminate(chances)
    _substitute(chances, values)

    np.testing.assert_allclose(values, exact, rtol=1e-14)
    # One minus the chance to stay would keep no digit of these.
    assert min(exact) > 1e17


def test_a_walk_between_few_pieces_is_solved_at_once(monkeypatch):
    # Within each group of cells, the chances to end at the last sink differ by 1e-9.
    # Between the groups, they differ by 0.2.
    monkeypatch.setattr(fate_module, "_MOST_ELIMINATED", 2)
    links = {(0, 1): 1e-9, (4, 5): 2e-9, (8, 9): 1e-9}
    for cells in (range(1, 5), range(5, 9)):
        links |= {(a, b): 1.0 for a in cells for b in cells if a < b}
    walk = _absorbed(_linked(10, links), [0, 9])
    to_the_last = np.array([0.0] * 8 + [1e-9 / (3 + 1e-9), 0.0])

    values = walk._precondition(to_the_last)

    # Resistances of 1e9, 5e8 and 1e9 in series, beside the groups' of about 1.
    np.testing.assert_allclose(values[1:5], 0.4, rtol=1e-8)
    np.testing.assert_allclose(values[5:9], 0.6, rtol=1e-8)


# Arithmetic that keeps what it rounds away


# Each kernel as numba compiles it and as Python, whose lines coverage sees.
_KERNELS = pytest.mark.parametrize(
    "source", [lambda kernel: kernel, python_kernel], ids=["jit", "python"]
)


@_KERNELS
def test_a_step_that_no_link_leads_to_has_no_chance(source):
    # Cell 0 steps to the cells 1 and 3, cell 1 nowhere and cell 2 to cell 0.
    links = csr_matrix(
        (np.array([0.25, 0.75, 1.0]), np.array([1, 3, 0]), np.array([0, 2, 2, 3])),
        shape=(3, 5),
    )

    chances = [
        [
            source(_chance)(links.data, links.indices, links.indptr, row, col)
            for col in range(5)
        ]
        for row in range(3)
    ]

    # The cell 4 lies past the last link of cell 0, the cell 2 between its links.
    np.testing.assert_array_equal(
        chances, [[0, 0.25, 0, 0.75, 0], [0, 0, 0, 0, 0], [1, 0, 0, 0, 0]]
    )


def _floats(seed: int, n_values: int, span: float) -> np.ndarray:
    """Return floats of either sign whose sizes span ``2 * span`` powers of ten."""
    rng = np.random.default_rng(seed)
    return rng.choice([-1.0, 1.0], n_values) * 10.0 ** rng.uniform(
        -span, span, n_values
    )


@_KERNELS
@pytest.mark.parametrize("span", [0.1, 10.0, 100.0])
def test_sums_and_products_keep_exactly_what_they_round_away(source, span):
    exact_sum, exact_product = source(_exact_sum), source(_exact_product)
    for first, second in zip(_floats(1, 500, span), _floats(2, 500, span)):
        total, lost = exact_sum(first, second)
        assert Fraction(total) + Fraction(lost) == Fraction(first) + Fraction(second)
        assert abs(lost) <= 2.0**-53 * abs(total)
        product, lost = exact_product(first, second)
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

    plain = _step_differences(*arrays)
    twice = _exact_step_differences(*arrays, remainders)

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

    plain = _step_differences(*arrays)
    twice = _exact_step_differences(*arrays, np.array([0.0, 0.0, 4.0, 0.0]))

    # Cells 1 and 2 step to a sink with 1/4, and to each other with 3/4. The second
    # kernel takes cell 2 at 1.5 + 4.
    np.testing.assert_allclose(plain, [0.0, 0.0625 - 0.75, 0.75 - 7.5 / 4, 0.0])
    np.testing.assert_allclose(twice, [0.0, 0.0625 - 3.75, 3.75 - 3.5 / 4, 0.0])


@_KERNELS
def test_a_correction_goes_into_values_and_what_they_round_away(source):
    transient = np.array([True, True, True, False])
    values = np.array([0.5, 1.0, -3e20, 1.0])
    remainders = np.array([1e-20, 0.0, 123.0, 0.0])
    correction = np.array([1e-25, 1e-30, 3e20, 7.0])

    source(_add_correction)(transient, values, remainders, correction)

    # What is left when a far too large value is taken back moves from the remainder
    # into the value. A cell that ends the walk keeps its value.
    np.testing.assert_array_equal(values, [0.5, 1.0, 123.0, 1.0])
    np.testing.assert_allclose(remainders, [1.00001e-20, 1e-30, 0.0, 0.0], rtol=1e-12)
