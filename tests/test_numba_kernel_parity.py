import numpy as np
import pytest
from scipy.linalg import solve_triangular
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from cytearc.clustering import _paris_core as paris_core
from cytearc.clustering import _paris_modularity as paris_modularity
from cytearc.embeddings.harmony import kernels as harmony_kernels
from cytearc.features.enrichment import aucell
from cytearc.features.genomic import intervals
from cytearc.metrics import connectivity
from cytearc.neighbors import diffusion
from cytearc.neighbors import graph as neighbor_graph
from cytearc.trajectory import fate


@pytest.mark.parametrize(
    "kernel",
    [
        neighbor_graph._count_shared_neighbors,
        neighbor_graph._count_shared_neighbors.py_func,
    ],
    ids=["jit", "python"],
)
def test_shared_neighbor_counts_include_zero_and_partial_overlap(kernel) -> None:
    indices = np.array([[1, 2], [0, 2], [0, 3], [0, 1]], dtype=np.int64)
    counts = np.full(indices.shape, -1, dtype=np.int64)

    kernel(indices, counts)

    np.testing.assert_array_equal(counts, [[1, 0], [1, 1], [0, 1], [1, 1]])


def test_paris_python_nearest_neighbor_kernel_matches_compiled_kernel() -> None:
    graph = csr_matrix(
        np.array(
            [
                [9.0, 2.0, 2.0, 0.0],
                [2.0, 0.0, 0.0, 0.0],
                [-1.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0],
            ]
        )
    )
    volumes = np.ones(4, dtype=np.float64)
    logical_ids = np.array([9, 5, 3, 1], dtype=np.int64)

    expected = paris_core._nearest_neighbors(
        graph.indptr,
        graph.indices,
        graph.data,
        volumes,
        logical_ids,
        2,
    )
    actual = paris_core._nearest_neighbors.py_func(
        graph.indptr,
        graph.indices,
        graph.data,
        volumes,
        logical_ids,
        2,
    )

    np.testing.assert_array_equal(actual[0], expected[0])
    np.testing.assert_array_equal(actual[1], expected[1])
    np.testing.assert_array_equal(actual[0], [2, 0, -1, -1])


@pytest.mark.parametrize(
    "kernel",
    [paris_core._nearest_neighbors, paris_core._nearest_neighbors.py_func],
    ids=["jit", "python"],
)
def test_paris_nearest_neighbor_is_the_most_similar_with_ties_to_the_smaller_id(
    kernel,
) -> None:
    # Row 0's first neighbor is more similar than its second; row 1's two
    # neighbors tie, and the later one has the smaller logical id; row 2's
    # tie keeps the earlier one, whose logical id is smaller.
    graph = csr_matrix(
        np.array(
            [
                [0.0, 4.0, 1.0, 0.0],
                [2.0, 0.0, 2.0, 0.0],
                [2.0, 0.0, 0.0, 2.0],
                [0.0, 0.0, 1.0, 0.0],
            ]
        )
    )
    logical_ids = np.array([5, 7, 3, 9], dtype=np.int64)

    nearest, between = kernel(
        graph.indptr, graph.indices, graph.data, np.ones(4), logical_ids, 2
    )

    np.testing.assert_array_equal(nearest, [1, 2, 0, 2])
    np.testing.assert_array_equal(between, [4.0, 2.0, 2.0, 1.0])


def test_paris_python_contraction_kernels_match_sparse_aggregation() -> None:
    dense = np.zeros((6, 6), dtype=np.float64)
    for left, right, weight in (
        (0, 1, 5.0),
        (0, 2, 1.0),
        (1, 2, 2.0),
        (0, 3, 4.0),
        (1, 3, 8.0),
        (2, 4, 16.0),
        (3, 4, 7.0),
    ):
        dense[left, right] = dense[right, left] = weight
    graph = csr_matrix(dense)
    mapping = np.array([0, 0, 1, 2, 2, 3], dtype=graph.indices.dtype)

    member_offsets, members, workspace_offsets = paris_core._contraction_layout.py_func(
        graph.indptr, mapping, 4
    )
    workspace_indices, workspace_data, unique_counts = (
        paris_core._aggregate_contracted_rows.py_func(
            graph.indptr,
            graph.indices,
            graph.data,
            mapping,
            member_offsets,
            members,
            workspace_offsets,
            4,
            2,
            np.full((2, 4), np.nan, dtype=np.float64),
        )
    )
    indptr, indices_out, data_out = paris_core._compact_contracted_rows.py_func(
        workspace_offsets,
        workspace_indices,
        workspace_data,
        unique_counts,
    )
    actual = csr_matrix((data_out, indices_out, indptr), shape=(4, 4))

    expected = np.array(
        [
            [0.0, 3.0, 12.0, 0.0],
            [3.0, 0.0, 16.0, 0.0],
            [12.0, 16.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
        ]
    )
    np.testing.assert_array_equal(actual.toarray(), expected)
    np.testing.assert_array_equal(unique_counts, [2, 2, 2, 0])


def test_paris_python_contraction_group_kernel_covers_merged_and_free_nodes() -> None:
    mapping = np.empty(5, dtype=np.int32)
    logical_ids, volumes, sizes = paris_core._prepare_contraction_groups.py_func(
        np.array([10, 11, 12, 13, 14], dtype=np.int64),
        np.array([1.0, 2.0, 3.0, 4.0, 5.0]),
        np.array([1, 1, 2, 3, 4], dtype=np.int64),
        np.array([0, 3], dtype=np.int64),
        np.array([1, 4], dtype=np.int64),
        np.array([20, 21], dtype=np.int64),
        mapping,
    )

    np.testing.assert_array_equal(mapping, [1, 1, 0, 2, 2])
    np.testing.assert_array_equal(logical_ids, [12, 20, 21])
    np.testing.assert_array_equal(volumes, [3.0, 3.0, 9.0])
    np.testing.assert_array_equal(sizes, [2, 2, 7])


def test_paris_python_contraction_group_kernel_rejects_overlapping_pair() -> None:
    with np.testing.assert_raises_regex(RuntimeError, "assembly failed"):
        paris_core._prepare_contraction_groups.py_func(
            np.array([0, 1, 2], dtype=np.int64),
            np.ones(3),
            np.ones(3, dtype=np.int64),
            np.array([0], dtype=np.int64),
            np.array([0], dtype=np.int64),
            np.array([3], dtype=np.int64),
            np.empty(3, dtype=np.int32),
        )


def test_paris_height_kernel_raises_merges_to_their_child_heights() -> None:
    # Merge 1 joins leaf 2 and merge 0 (node 4); merge 2 joins leaf 3 and
    # merge 1 (node 5), so raised heights propagate up the chain.
    children = np.array([[0, 1], [2, 4], [3, 5]], dtype=np.int64)

    for kernel in (
        paris_core._raise_to_child_heights,
        paris_core._raise_to_child_heights.py_func,
    ):
        heights = np.array([0.5, 0.4, 0.45])
        kernel(children, heights, 4)
        np.testing.assert_array_equal(heights, [0.5, 0.5, 0.5])

        monotone = np.array([0.1, 0.2, 0.3])
        kernel(children, monotone, 4)
        np.testing.assert_array_equal(monotone, [0.1, 0.2, 0.3])


def test_csr_symmetry_kernel_reports_each_failure_mode() -> None:
    valid = csr_matrix(np.array([[0.0, 1.0], [1.0, 0.0]]))
    self_loop = csr_matrix(np.array([[1.0, 0.0], [0.0, 0.0]]))
    directed = csr_matrix(np.array([[0.0, 1.0], [0.0, 0.0]]))
    unequal = csr_matrix(np.array([[0.0, 1.0], [2.0, 0.0]]))
    kernel = neighbor_graph.csr_symmetry_error

    def check(graph: csr_matrix, allow_self_loops: bool, compare_values: bool) -> int:
        arguments = (
            graph.indptr,
            graph.indices,
            graph.data if compare_values else None,
            allow_self_loops,
        )
        python = kernel.py_func(*arguments)
        assert kernel(*arguments) == python
        return int(python)

    assert check(valid, False, True) == 0
    assert check(self_loop, False, True) == 1
    assert check(self_loop, True, True) == 0
    assert check(directed, False, True) == 2
    assert check(directed, True, False) == 2
    assert check(unequal, False, True) == 3
    assert check(unequal, True, False) == 0


def test_paris_python_union_find_kernels_cover_compression_and_rank_cases() -> None:
    parents = np.array([1, 2, 2], dtype=np.int64)
    assert paris_modularity._union_find_root.py_func(parents, 0) == 2
    np.testing.assert_array_equal(parents, [2, 2, 2])

    parents = np.array([0, 0], dtype=np.int64)
    ranks = np.zeros(2, dtype=np.uint8)
    assert paris_modularity._union_sets.py_func(parents, ranks, 0, 1) == 0

    parents = np.arange(2, dtype=np.int64)
    ranks = np.array([0, 1], dtype=np.uint8)
    assert paris_modularity._union_sets.py_func(parents, ranks, 0, 1) == 1
    np.testing.assert_array_equal(parents, [1, 1])

    parents = np.arange(2, dtype=np.int64)
    ranks = np.zeros(2, dtype=np.uint8)
    assert paris_modularity._union_sets.py_func(parents, ranks, 0, 1) == 0
    np.testing.assert_array_equal(parents, [0, 0])
    np.testing.assert_array_equal(ranks, [1, 0])

    # A first root of the higher rank takes the second without growing.
    parents = np.arange(2, dtype=np.int64)
    ranks = np.array([1, 0], dtype=np.uint8)
    assert paris_modularity._union_sets.py_func(parents, ranks, 0, 1) == 0
    np.testing.assert_array_equal(parents, [0, 0])
    np.testing.assert_array_equal(ranks, [1, 0])


def test_paris_python_offline_lca_kernel_counts_edges() -> None:
    children = np.array([[0, 1], [2, 3], [4, 5]], dtype=np.int64)
    graph = csr_matrix(
        np.array(
            [
                [0, 1, 0, 1],
                [1, 0, 1, 0],
                [0, 1, 0, 1],
                [1, 0, 1, 0],
            ],
            dtype=np.float64,
        )
    )

    counts, component_counts, error = paris_modularity._offline_lca_edge_counts.py_func(
        graph.indptr,
        graph.indices,
        children,
        np.array([6], dtype=np.int64),
        np.zeros(4, dtype=np.int32),
    )

    np.testing.assert_array_equal(counts, [1, 1, 2])
    np.testing.assert_array_equal(component_counts, [4])
    assert error == 0


def test_paris_python_offline_lca_kernel_reports_invalid_component_and_lca() -> None:
    children = np.array([[0, 1], [2, 3], [4, 5]], dtype=np.int64)
    cross_component = csr_matrix(
        np.array(
            [
                [0, 1, 1, 0],
                [1, 0, 0, 0],
                [1, 0, 0, 1],
                [0, 0, 1, 0],
            ],
            dtype=np.float64,
        )
    )
    _, _, error = paris_modularity._offline_lca_edge_counts.py_func(
        cross_component.indptr,
        cross_component.indices,
        children,
        np.array([4, 5], dtype=np.int64),
        np.array([0, 0, 1, 1], dtype=np.int32),
    )
    assert error == 1

    self_loop = csr_matrix(np.array([[1.0, 0.0], [0.0, 0.0]]))
    _, _, error = paris_modularity._offline_lca_edge_counts.py_func(
        self_loop.indptr,
        self_loop.indices,
        np.array([[0, 1]], dtype=np.int64),
        np.array([2], dtype=np.int64),
        np.zeros(2, dtype=np.int32),
    )
    assert error == 2


@pytest.mark.parametrize(
    ("difference", "beta", "expected"),
    [
        # Edges that do not move backward in pseudotime keep their weight.
        (-1.0, 10.0, np.log(2.0)),
        (0.0, 10.0, np.log(2.0)),
        (0.5, 0.0, np.log(2.0)),
        # Backward edges are scaled by 2 / (1 + exp(beta * difference)).
        (0.5, 10.0, np.log(2.0 * 2.0 / (1.0 + np.exp(5.0)))),
        (100.0, 10.0, np.log(2.0 * 2.0) - 1000.0),
    ],
)
def test_fate_python_weight_kernel_matches_compiled_kernel(
    difference, beta, expected
) -> None:
    python = fate._log_biased_weight.py_func(2.0, difference, beta)

    assert python == fate._log_biased_weight(2.0, difference, beta)
    assert python == pytest.approx(expected, rel=1e-12)


def test_fate_python_row_bias_kernel_handles_self_loops_underflow_and_isolates() -> (
    None
):
    graph = csr_matrix(
        np.array(
            [
                [4.0, 1.0, 1.0, 0.0],
                [0.0, 3.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0, 0.0],
            ]
        )
    )
    pseudotime = np.array([1.0, 0.0, 1.0, 0.5])
    absorbing = np.array([False, False, True, False])

    python_data = graph.data.copy()
    compiled_data = graph.data.copy()
    python_count = fate._bias_and_normalize_rows.py_func(
        python_data,
        graph.indices,
        graph.indptr,
        pseudotime,
        absorbing,
        1000.0,
    )
    compiled_count = fate._bias_and_normalize_rows(
        compiled_data,
        graph.indices,
        graph.indptr,
        pseudotime,
        absorbing,
        1000.0,
    )

    assert python_count == compiled_count == 1
    np.testing.assert_array_equal(python_data, compiled_data)
    row_zero = python_data[graph.indptr[0] : graph.indptr[1]]
    assert row_zero[0] == 0.0
    assert 0.0 < row_zero[1] < np.finfo(np.float64).eps
    assert row_zero[1:].sum() == 1.0


def test_fate_support_check_accepts_self_loops_and_rejects_directed() -> None:
    symmetric = csr_matrix(np.array([[2, 1, 0], [1, 0, 1], [0, 1, 0]]))
    directed = csr_matrix(np.array([[0, 1, 0], [0, 0, 1], [0, 0, 0]]))
    kernel = neighbor_graph.csr_symmetry_error

    for check in (kernel, kernel.py_func):
        assert check(symmetric.indptr, symmetric.indices, None, True) == 0
        assert check(directed.indptr, directed.indices, None, True) == 2


def test_fate_sweep_matches_triangular_solve() -> None:
    transition = np.array(
        [
            [0, 0.2, 0.3, 0.1, 0.4, 0],
            [0.3, 0, 0.2, 0.1, 0, 0.4],
            [0, 0, 0, 0, 0, 0],
            [0.1, 0.2, 0, 0, 0.3, 0.4],
            [0.2, 0.3, 0.1, 0.4, 0, 0],
            [0, 0, 0, 0, 0, 0],
        ],
        dtype=np.float64,
    )
    graph = csr_matrix(transition)
    absorbing = np.array([False, False, True, False, False, True])
    residual = np.array([2.0, -1.0, 0.5, 3.0, -2.0, 1.5])
    start = np.array([0.5, 4.0, -1.0, 2.0, 1.0, 3.0])
    inner = np.flatnonzero(~absorbing)
    system = (np.eye(6) - transition)[inner]
    # Each cell takes the new values of the cells before it, and the old ones of the
    # cells after it and of those that end the walk, which stay.
    old = residual[inner] - system[:, absorbing] @ start[absorbing]
    old -= np.triu(system[:, inner], 1) @ start[inner]
    expected = start.copy()
    expected[inner] = solve_triangular(np.tril(system[:, inner]), old, lower=True)

    for kernel in (fate._sweep, fate._sweep.py_func):
        actual = start.copy()
        kernel(graph.data, graph.indices, graph.indptr, absorbing, residual, actual)
        np.testing.assert_allclose(actual, expected, rtol=1e-14, atol=1e-14)


@pytest.mark.parametrize("strong", [0.1, 0.25, 0.6])
def test_fate_pieces_match_connected_components_over_strong_links(strong):
    rng = np.random.default_rng(7)
    links = np.triu(rng.uniform(0.05, 1.0, (60, 60)) * (rng.random((60, 60)) < 0.05), 1)
    links += links.T
    absorbing = np.arange(60) % 10 == 3
    largest = links.max(axis=1)
    kept = (links > 0) & (links > strong * np.maximum.outer(largest, largest))
    kept[absorbing] = kept[:, absorbing] = False
    count, expected = connected_components(csr_matrix(kept), directed=False)
    sizes = np.bincount(expected)
    weights = links.sum(axis=1)
    walk = csr_matrix(links / np.where(weights > 0, weights, 1.0)[:, None])

    # Pieces may hold every cell here, so each takes its whole component. Cells alone
    # in theirs join another piece or none.
    for kernel in (fate._grow_pieces, fate._grow_pieces.py_func):
        pieces, _, found = kernel(
            walk.data, walk.indices, walk.indptr, absorbing, 60, strong
        )
        assert (pieces[absorbing] == -1).all()
        grown = sizes[expected] > 1
        assert grown.sum() > 20 and (pieces[grown] >= 0).all()
        np.testing.assert_array_equal(
            pieces[grown][:, None] == pieces[grown],
            expected[grown][:, None] == expected[grown],
        )
        assert found == pieces.max() + 1 >= np.count_nonzero(sizes > 1)


@pytest.mark.parametrize("n_cells", [0, 1, 5])
def test_fate_elimination_matches_a_dense_solve(n_cells):
    rng = np.random.default_rng(3)
    chances = rng.dirichlet(np.ones(n_cells + 1), n_cells).reshape(n_cells, n_cells + 1)
    residual = rng.normal(size=n_cells)
    expected = np.linalg.solve(np.eye(n_cells) - chances[:, :-1], residual)

    for eliminate, substitute in (
        (fate._eliminate, fate._substitute),
        (fate._eliminate.py_func, fate._substitute.py_func),
    ):
        taken, values = chances.copy(), residual.copy()
        eliminate(taken)
        substitute(taken, values)
        np.testing.assert_allclose(values, expected, rtol=1e-13)


@pytest.mark.parametrize("seed", range(3))
def test_fate_step_differences_match_a_matrix_product(seed):
    rng = np.random.default_rng(seed)
    chances = rng.dirichlet(np.ones(9), 9) * (rng.random((9, 9)) < 0.5)
    walk, absorbing = csr_matrix(chances), rng.random(9) < 0.3
    values, remainders = rng.normal(size=9), 1e-18 * rng.normal(size=9)
    expected = chances.sum(axis=1) * values - chances @ values
    expected[absorbing] = 0.0
    arguments = (walk.data, walk.indices, walk.indptr, absorbing, values)

    for plain, exact in (
        (fate._step_differences, fate._exact_step_differences),
        (fate._step_differences.py_func, fate._exact_step_differences.py_func),
    ):
        np.testing.assert_allclose(plain(*arguments), expected, rtol=0, atol=1e-15)
        np.testing.assert_allclose(
            exact(*arguments, remainders), expected, rtol=0, atol=1e-15
        )


@pytest.mark.parametrize("seed", [0, 1, 5])
def test_diffusion_product_counts_match_sparse_multiplication(seed):
    rng = np.random.default_rng(seed)
    left_values = (rng.random((7, 5)) < 0.35).astype(np.float64)
    right_values = (rng.random((5, 9)) < 0.35).astype(np.float64)
    left_values[0] = 1
    left_values[-1] = 0
    right_values[1] = right_values[0]
    right_values[:, -1] = 0
    left, right = csr_matrix(left_values), csr_matrix(right_values)
    expected = (left @ right).nnz

    for kernel in (diffusion._product_nnz, diffusion._product_nnz.py_func):
        assert (
            kernel(left.indptr, left.indices, right.indptr, right.indices, 9)
            == expected
        )
    bounds = [
        kernel(left.indptr, left.indices, np.diff(right.indptr), 9)
        for kernel in (
            diffusion._product_nnz_bound,
            diffusion._product_nnz_bound.py_func,
        )
    ]
    assert bounds[0] == bounds[1]
    assert expected < bounds[0] <= 7 * 9


def test_interval_python_kernel_matches_compiled_overlap_search() -> None:
    ranges = np.array([[0, 5], [10, 15], [20, 25], [21, 30]], dtype=np.int64)
    queries = np.array([[1, 2], [5, 10], [12, 22], [40, 45], [0, 100]], dtype=np.int64)

    expected = intervals.binary_search(ranges, queries)
    actual = intervals.binary_search.py_func(ranges, queries)

    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(
        actual,
        [[0, 1], [-1, -1], [1, 4], [-1, -1], [0, 4]],
    )


def test_aucell_python_scoring_kernel_matches_compiled_kernel() -> None:
    ranks = np.array([1, 4, 2, 6, 3, 5], dtype=np.int64)
    connections = np.array([0, 2, 4, 1, 3, 0], dtype=np.int64)
    starts = np.array([0, 3, 5], dtype=np.int64)
    offsets = np.array([3, 2, 1], dtype=np.int64)

    expected = aucell._score_ranked_row(ranks, connections, starts, offsets, 3)
    actual = aucell._score_ranked_row.py_func(ranks, connections, starts, offsets, 3)

    np.testing.assert_allclose(actual, expected)
    np.testing.assert_allclose(actual, [1.0, 0.0, 1.0])


def test_aucell_python_block_kernel_matches_compiled_kernel() -> None:
    matrix = np.array(
        [[3, 0, 3, 1, 0, 2], [0, 0, 0, 0, 0, 0], [1, 1, 1, 1, 1, 1]],
        dtype=np.uint32,
    )
    permutation = np.array([2, 0, 5, 1, 4, 3], dtype=np.int64)
    connections = np.array([0, 2, 4, 1, 3, 0], dtype=np.int64)
    starts = np.array([0, 3, 5], dtype=np.int64)
    offsets = np.array([3, 2, 1], dtype=np.int64)

    expected = aucell._score_ranked_block(
        matrix, permutation, connections, starts, offsets, 3
    )
    actual = aucell._score_ranked_block.py_func(
        matrix, permutation, connections, starts, offsets, 3
    )

    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(actual[1], [0.0, 0.0, 0.0])

    def recovery_auc(row: np.ndarray, n_up: int = 3) -> list[float]:
        """Area under each set's recovery curve over the top ``n_up`` ranks.

        Ranks follow decreasing permuted values, ties in permuted order, and
        the area is divided by that of a set holding the top-ranked features.
        """
        ranks = np.empty(len(row), dtype=np.int64)
        ranks[np.argsort(-row[permutation].astype(float), kind="stable")] = (
            np.arange(len(row)) + 1
        )
        scores = []
        for start, size in zip(starts, offsets, strict=True):
            members = ranks[connections[start : start + size]]
            found = sum(int(np.sum(members <= top)) for top in range(1, n_up))
            best = sum(min(top, size) for top in range(1, n_up))
            scores.append(found / best)
        return scores

    np.testing.assert_allclose(actual[0], recovery_auc(matrix[0]), rtol=1e-15)
    np.testing.assert_allclose(actual[2], recovery_auc(matrix[2]), rtol=1e-15)


def test_connectivity_python_union_find_kernels_cover_all_edge_cases() -> None:
    parents = np.array([1, 2, 2], dtype=np.int64)
    assert connectivity._find_root.py_func(parents, 0) == 2
    np.testing.assert_array_equal(parents, [2, 2, 2])

    parents = np.arange(4, dtype=np.int64)
    component_sizes = np.array([1, 3, 1, 1], dtype=np.int64)
    connectivity._union_same_label_edges.py_func(
        np.array([[0, 3], [0, 1], [0, 1], [2, 0]], dtype=np.int64),
        np.array([0, 0, 0, 1], dtype=np.int64),
        parents,
        component_sizes,
    )
    np.testing.assert_array_equal(parents, [1, 1, 1, 3])
    assert component_sizes[1] == 5

    # A source component at least as large as the target's keeps its root.
    parents = np.arange(4, dtype=np.int64)
    component_sizes = np.array([3, 1, 2, 1], dtype=np.int64)
    connectivity._union_same_label_edges.py_func(
        np.array([[0, 1], [2, 3]], dtype=np.int64),
        np.zeros(4, dtype=np.int64),
        parents,
        component_sizes,
    )
    np.testing.assert_array_equal(parents, [0, 0, 2, 2])
    np.testing.assert_array_equal(component_sizes[[0, 2]], [4, 3])

    parents = np.array([1, 2, 2, 3], dtype=np.int64)
    connectivity._compress_paths.py_func(parents)
    np.testing.assert_array_equal(parents, [2, 2, 2, 3])


def test_transpose_kernel_fills_ragged_tiles_of_a_strided_target() -> None:
    from cytearc.utils.strided import transpose_into

    source = np.random.default_rng(3).integers(0, 50, (70, 45), dtype=np.uint16)
    compiled = np.zeros((60, 90), dtype=np.uint16)
    python = np.zeros_like(compiled)
    transpose_into(source, compiled[5:50, 10:80])
    transpose_into.py_func(source, python[5:50, 10:80])

    np.testing.assert_array_equal(compiled[5:50, 10:80], source.T)
    np.testing.assert_array_equal(python, compiled)
    compiled[5:50, 10:80] = 0
    assert not compiled.any()


def test_row_summary_python_kernel_matches_compiled_kernel(monkeypatch) -> None:
    from cytearc.utils import digest

    values = np.array([[0, 3, 0, 1], [0, 0, 0, 0], [2, -1, 0, 5]], dtype=np.int32)

    def run(kernel):
        outputs = (
            np.zeros((3, 2), dtype=np.uint64),
            np.zeros(3),
            np.zeros(3, dtype=np.int64),
            np.zeros(3, dtype=np.int64),
            np.zeros(4, dtype=np.int64),
        )
        kernel(values, values.view(np.uint32), *outputs)
        return outputs

    compiled = run(digest.summarize_rows)
    # Called from Python, the compiled mixer would type small ints as int64.
    monkeypatch.setattr(digest, "mix64", digest.mix64.py_func)
    with np.errstate(over="ignore"):
        python = run(digest.summarize_rows.py_func)

    for expected, actual in zip(compiled, python, strict=True):
        np.testing.assert_array_equal(actual, expected)
    digests, row_sums, row_positive, row_nonzero, column_positive = compiled
    np.testing.assert_array_equal(row_sums, [4, 0, 6])
    np.testing.assert_array_equal(row_positive, [2, 0, 2])
    # The negative value is nonzero but not positive.
    np.testing.assert_array_equal(row_nonzero, [2, 0, 3])
    np.testing.assert_array_equal(column_positive, [1, 1, 0, 2])
    assert len({tuple(row) for row in digests.tolist()}) == 3


def test_column_copy_kernel_matches_fancy_assignment() -> None:
    from cytearc.utils.strided import copy_columns

    source = np.random.default_rng(4).integers(0, 50, (6, 9), dtype=np.uint16)
    columns = np.array([0, 2, 3, 7], dtype=np.int64)
    positions = np.array([5, 1, 2, 9], dtype=np.int64)
    expected = np.zeros((6, 12), dtype=np.uint16)
    expected[:, positions] = source[:, columns]
    for kernel in (copy_columns, copy_columns.py_func):
        target = np.zeros_like(expected)
        kernel(source, columns, target, positions)
        np.testing.assert_array_equal(target, expected)


def test_radix_argsort_matches_stable_argsort_for_positive_values() -> None:
    from cytearc.features.markers.rank import _argsort_positive

    rng = np.random.default_rng(5)
    values = np.concatenate(
        [
            rng.random(300).astype(np.float32) * 20 + 1e-3,
            np.full(40, 2.5, dtype=np.float32),
            np.float32([1e-30, 3e38, 7.0, 7.0]),
        ]
    )
    rng.shuffle(values)
    expected = np.argsort(values, kind="stable")
    for kernel in (_argsort_positive, _argsort_positive.py_func):
        order = np.full(values.size + 3, -1, dtype=np.int64)
        kernel(
            values,
            values.size,
            order,
            np.empty_like(order),
            np.empty(2048, dtype=np.int64),
        )
        np.testing.assert_array_equal(order[: values.size], expected)


def _harmony_inputs() -> dict[str, np.ndarray]:
    rng = np.random.default_rng(11)
    n_cells, n_clusters, n_levels = 9, 4, 5
    inverse_norms = rng.uniform(0.5, 2.0, n_cells)
    # A cell at the origin has inverse norm 0 and similarity 0 to every centroid.
    inverse_norms[6] = 0.0
    return {
        "cells": np.array([6, 0, 4, 8, 2], dtype=np.int64),
        "similarity": rng.normal(size=(5, n_clusters)),
        "inverse_norms": inverse_norms,
        "two_over_sigma": 2.0 / rng.uniform(0.05, 0.2, n_clusters),
        "penalty": rng.normal(size=(n_levels, n_clusters)),
        # Two batch columns, each cell holding one global level per column.
        "level_codes": np.array(
            [[0, 1, 2, 0, 1, 2, 0, 1, 2], [3, 3, 4, 4, 3, 3, 4, 4, 3]], dtype=np.int32
        ),
        "assignments": rng.dirichlet(np.ones(n_clusters), size=n_cells),
    }


def test_harmony_python_assignment_kernel_matches_compiled_kernel() -> None:
    inputs = _harmony_inputs()
    cells = inputs["cells"]
    logits = (
        inputs["similarity"] * inputs["inverse_norms"][cells, None] - 1.0
    ) * inputs["two_over_sigma"] + inputs["penalty"][
        inputs["level_codes"][:, cells]
    ].sum(axis=0)
    expected = np.exp(logits - logits.max(axis=1, keepdims=True))
    expected /= expected.sum(axis=1, keepdims=True)
    results = []
    for kernel in (harmony_kernels.assign_cells, harmony_kernels.assign_cells.py_func):
        assignments = np.full((9, 4), -1.0)
        entropies = np.empty(cells.size)
        kernel(
            inputs["similarity"].copy(),
            cells,
            inputs["inverse_norms"],
            inputs["two_over_sigma"],
            inputs["penalty"],
            inputs["level_codes"],
            assignments,
            entropies,
        )
        np.testing.assert_allclose(assignments[cells], expected, rtol=1e-12)
        np.testing.assert_allclose(
            entropies, np.sum(expected * np.log(expected), axis=1), rtol=1e-12
        )
        # Rows outside the chunk are left untouched.
        untouched = np.setdiff1d(np.arange(9), cells)
        np.testing.assert_array_equal(assignments[untouched], -1.0)
        results.append((assignments, entropies))

    np.testing.assert_allclose(results[1][0], results[0][0], rtol=1e-14)
    np.testing.assert_allclose(results[1][1], results[0][1], rtol=1e-14)


def test_harmony_python_accumulation_kernel_matches_compiled_kernel() -> None:
    inputs = _harmony_inputs()
    cells = inputs["cells"]
    assignments = inputs["assignments"]
    expected_mass = np.zeros((5, 4))
    for column in inputs["level_codes"]:
        np.add.at(expected_mass, column[cells], assignments[cells])
    for kernel in (
        harmony_kernels.accumulate_cells,
        harmony_kernels.accumulate_cells.py_func,
    ):
        level_mass = np.zeros((5, 4))
        totals = np.zeros(4)
        kernel(assignments, cells, inputs["level_codes"], level_mass, totals, 1.0)
        np.testing.assert_allclose(level_mass, expected_mass, rtol=1e-14)
        np.testing.assert_allclose(totals, assignments[cells].sum(axis=0), rtol=1e-14)

        # Removing the same cells in the same order returns the tables to zero.
        kernel(assignments, cells, inputs["level_codes"], level_mass, totals, -1.0)
        np.testing.assert_allclose(level_mass, 0.0, atol=1e-15)
        np.testing.assert_allclose(totals, 0.0, atol=1e-15)
