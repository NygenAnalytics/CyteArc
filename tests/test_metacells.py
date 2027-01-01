"""Tests of metacells: groups of similar cells of about a given size."""

import shutil
import warnings

import numpy as np
import pytest
from scipy.sparse import block_diag, csr_array, csr_matrix

from cytearc import DataStore, DiagnosticWarning
from cytearc.clustering import leiden_membership, metacells
from cytearc.clustering.metacells import find_metacells


def _cell_graph(n_cells: int, seed: int = 0, k: int = 10) -> csr_matrix:
    """Nearest neighbors of cells in twelve clusters of unequal size."""
    from sklearn.neighbors import NearestNeighbors

    rng = np.random.default_rng(seed)
    cluster = rng.choice(12, n_cells, p=rng.dirichlet(np.ones(12)))
    cells = rng.normal(size=(12, 8))[cluster] * 3 + rng.normal(size=(n_cells, 8))
    near = NearestNeighbors(n_neighbors=k + 1).fit(cells).kneighbors(cells)[1][:, 1:]
    weights = rng.uniform(0.5, 1.0, size=n_cells * k)
    return csr_matrix(
        (weights, (np.repeat(np.arange(n_cells), k), near.ravel())),
        shape=(n_cells, n_cells),
    )


def _cliques(count: int, size: int) -> csr_array:
    """Parts of a graph that no link joins, each of cells that are all linked."""
    clique = csr_array(np.ones((size, size)) - np.eye(size))
    return csr_array(block_diag([clique] * count, format="csr"))


def _find(graph, size, limit=10_000, seed=4444, nthreads=2):
    return find_metacells(
        graph,
        cells_per_metacell=size,
        max_metacells=limit,
        random_seed=seed,
        nthreads=nthreads,
    )


@pytest.fixture
def clusterings(monkeypatch) -> list[float]:
    """The resolutions at which the search clusters the graph."""
    resolutions: list[float] = []

    def counted(graph, resolution, seed, *, nthreads):
        resolutions.append(resolution)
        return leiden_membership(graph, resolution, seed, nthreads=nthreads)

    monkeypatch.setattr(metacells, "leiden_membership", counted)
    return resolutions


@pytest.mark.parametrize(
    ("n_cells", "size"), [(1500, 8), (1500, 30), (4000, 8), (4000, 30), (4000, 100)]
)
def test_groups_have_the_median_size_asked_for(clusterings, n_cells, size):
    graph = _cell_graph(n_cells)

    found = _find(graph, size)

    sizes = np.bincount(found.labels)[1:]
    assert found.labels.shape == (n_cells,)
    assert sizes.min() >= 1
    assert found.sizes.tolist() == sizes.tolist()
    assert found.medianCells == np.median(sizes)
    assert size / 1.05 <= np.median(sizes) <= size * 1.05
    # The groups are the Leiden clusters of the resolution found.
    expected = leiden_membership(graph, found.resolution, 4444)
    np.testing.assert_array_equal(found.labels, expected)
    assert clusterings[-1] == found.resolution
    assert len(clusterings) <= 6


def test_the_resolution_follows_the_number_of_cells():
    # A fixed resolution gives groups that grow with the data.
    small, large = _cell_graph(600), _cell_graph(4000)
    assert _find(large, 30).resolution > 3 * _find(small, 30).resolution
    fixed = [
        float(np.median(np.bincount(leiden_membership(graph, 5.0, 0))[1:]))
        for graph in (small, large)
    ]
    assert fixed[1] > 2 * fixed[0]


@pytest.mark.parametrize("limit", [20, 45, 90])
def test_groups_grow_until_their_number_is_below_the_limit(limit):
    graph = _cell_graph(4000)
    free = _find(graph, 30)
    assert len(free.sizes) > 110

    found = _find(graph, 30, limit)

    assert 0.9 * limit <= len(found.sizes) <= limit
    assert found.medianCells > free.medianCells


def test_a_limit_that_the_size_does_not_reach_changes_nothing():
    graph = _cell_graph(600)
    free = _find(graph, 30)

    limited = _find(graph, 30, 2 * len(free.sizes))

    np.testing.assert_array_equal(limited.labels, free.labels)


def test_groups_do_not_depend_on_the_threads_and_follow_the_seed():
    graph = _cell_graph(1500)
    found = _find(graph, 30, nthreads=1)

    np.testing.assert_array_equal(_find(graph, 30, nthreads=4).labels, found.labels)
    other = _find(graph, 30, seed=7)
    assert not np.array_equal(other.labels, found.labels)
    assert abs(other.medianCells - 30) <= 1.5


def test_parts_that_no_link_joins_stay_apart(clusterings):
    graph = _cliques(60, 5)

    found = _find(graph, 30)

    assert found.sizes.tolist() == [5] * 60
    # A lower resolution gave the same parts, so the search stopped.
    assert len(clusterings) == 2
    assert clusterings[1] < clusterings[0]
    with pytest.raises(
        ValueError,
        match="^The coarsest clustering of the graph has 60 groups, more than "
        "max_metacells=40; pass at least 60. Cells that no path of links joins are "
        "never in one group$",
    ):
        _find(graph, 30, 40)


@pytest.mark.parametrize(
    ("size", "limit", "groups"), [(8, 15, 15), (8, 9, 9), (8, 2, 2), (64, 100, 2)]
)
def test_clusters_that_hardly_join_are_joined_to_meet_the_limit_or_size(
    size, limit, groups
):
    # Sixteen cliques in a row stay whole over a wide range of resolutions.
    graph = _cliques(16, 8).tolil()
    for clique in range(15):
        graph[8 * clique, 8 * clique + 8] = 0.01 * (clique + 1)

    found = _find(csr_array(graph), size, limit)

    assert 0.7 * groups <= len(found.sizes) <= groups


def test_a_graph_without_steps_gives_its_nearest_groups(clusterings):
    # Cells that are all linked alike stay together or come all apart.
    found = _find(_cliques(1, 90), 30)

    assert found.sizes.tolist() == [90]
    assert len(clusterings) == 12
    assert found.resolution < 1 < max(clusterings)


def test_too_coarse_groups_are_split_further(clusterings):
    # Cliques of twelve stay whole over a range of resolutions.
    found = _find(_cliques(20, 12), 2)

    assert len(clusterings) > 2
    assert found.medianCells < 12


def test_a_near_miss_gives_the_nearest_groups(clusterings):
    # A few large groups, whose median size changes in steps.
    graph = _cell_graph(600)

    found = _find(graph, 30)

    medians = [
        float(np.median(np.bincount(leiden_membership(graph, resolution, 4444))[1:]))
        for resolution in clusterings
    ]
    assert found.medianCells == min(medians, key=lambda m: abs(np.log(m / 30)))
    assert 24 <= found.medianCells <= 36


def test_groups_need_twice_their_size_in_cells():
    graph = _cliques(2, 30)
    assert _find(graph, 30).sizes.tolist() == [30, 30]
    with pytest.raises(
        ValueError, match="^cells_per_metacell must be at most half of the 60 cells"
    ):
        _find(graph, 31)


def _labels(store: DataStore, ref) -> np.ndarray:
    return store.artifacts.load_values(ref).values


def _metacells(store: DataStore, graph, **settings):
    ref = store.clusters.metacells(graph, **settings)
    return ref, _labels(store, ref), store.artifacts.inspect(ref)


def test_metacells_are_saved_with_what_the_search_found(datastore, connectivity_graph):
    ref, labels, status = _metacells(datastore, connectivity_graph)

    sizes = np.bincount(labels)[1:]
    assert ref.kind == "cluster_labels"
    assert status.operation == "find_metacells"
    assert status.parameters == {
        "cells_per_metacell": 30,
        "max_metacells": 6000,
        "random_seed": 4444,
    }
    assert status.diagnostics == {
        "resolution": status.diagnostics["resolution"],
        "metacells": len(sizes),
        "medianCells": float(np.median(sizes)),
    }
    assert 28 <= np.median(sizes) <= 32
    # Leiden gives the same groups at the resolution found.
    leiden = datastore.clusters.leiden(
        connectivity_graph, resolution=status.diagnostics["resolution"]
    )
    np.testing.assert_array_equal(_labels(datastore, leiden), labels)
    assert datastore.clusters.metacells(connectivity_graph) == ref


@pytest.mark.parametrize(
    ("found", "limit", "warns"),
    [
        # Cells of each of eight groups, which the search asked for 30 may give.
        (38, 100, True),
        (37, 100, False),
        (24, 100, False),
        (23, 100, True),
        # At the limit, groups may be as large as it takes.
        (100, 8, False),
        (100, 11, True),
    ],
)
def test_metacells_far_from_what_was_asked_for_warn_when_computed_and_when_reused(
    datastore, connectivity_graph, monkeypatch, found, limit, warns
):
    n_cells = datastore.graph.load(connectivity_graph).shape[0]
    sizes = np.full(8, found)
    sizes[0] += n_cells - sizes.sum()
    monkeypatch.setattr(
        metacells,
        "find_metacells",
        lambda *args, **settings: metacells.Metacells(
            labels=np.repeat(np.arange(1, 9), sizes), resolution=1.5, sizes=sizes
        ),
    )
    message = (
        f"No Leiden clustering of the graph came near 30 cells per metacell within "
        f"{limit} metacells; the nearest has 8 metacells with a median of {found} cells"
    )
    # Settings that no other test passes, so the first call computes.
    settings = {"max_metacells": limit, "random_seed": 1000 * limit + found}
    for reused in (False, True):
        saved = datastore.artifacts.list(kind="cluster_labels")
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            datastore.clusters.metacells(connectivity_graph, **settings)
        assert (datastore.artifacts.list(kind="cluster_labels") == saved) is reused
        raised = [w.message for w in caught if w.category is DiagnosticWarning]
        assert [str(warning) for warning in raised] == [message] * warns
        assert {warning.operation for warning in raised} <= {"find_metacells"}
        assert {warning.diagnostic for warning in raised} <= {"medianCells"}


def test_metacells_of_other_settings_are_other_artifacts(datastore, connectivity_graph):
    ref, labels, _ = _metacells(datastore, connectivity_graph)
    larger, _, status = _metacells(
        datastore, connectivity_graph, cells_per_metacell=np.int64(60)
    )
    limited, _, limited_status = _metacells(
        datastore, connectivity_graph, max_metacells=10
    )
    other_seed, _, _ = _metacells(datastore, connectivity_graph, random_seed=1)

    assert len({ref, larger, limited, other_seed}) == 4
    assert status.parameters["cells_per_metacell"] == 60
    assert 57 <= status.diagnostics["medianCells"] <= 63
    assert limited_status.diagnostics["metacells"] <= 10
    again = datastore.clusters.metacells(connectivity_graph, invalidate_cache=True)
    assert again != ref
    np.testing.assert_array_equal(_labels(datastore, again), labels)


def test_metacells_group_cells_for_profiles(datastore, connectivity_graph):
    ref, labels, _ = _metacells(datastore, connectivity_graph)

    profiles = datastore.regulons.profiles(ref)

    assert profiles.index.tolist() == list(range(1, labels.max() + 1))


def test_metacells_do_not_answer_for_a_clustering(datastore, connectivity_graph):
    clusters = datastore.clusters.leiden(connectivity_graph, resolution=0.77)
    datastore.clusters.metacells(connectivity_graph)

    assert (
        datastore.artifacts.find("clusters", graph=connectivity_graph, resolution=0.77)
        == clusters
    )


@pytest.mark.parametrize(
    ("settings", "error", "message"),
    [
        ({"cells_per_metacell": 1}, ValueError, "cells_per_metacell"),
        ({"cells_per_metacell": 30.0}, TypeError, "cells_per_metacell"),
        ({"cells_per_metacell": 10**6}, ValueError, "at most half"),
        ({"max_metacells": 1}, ValueError, "max_metacells"),
        ({"max_metacells": None}, TypeError, "max_metacells"),
        ({"random_seed": None}, TypeError, "random_seed"),
        ({"invalidate_cache": 1}, TypeError, "invalidate_cache"),
    ],
)
def test_metacells_refuse_invalid_settings(
    datastore, connectivity_graph, settings, error, message
):
    before = datastore.artifacts.list(kind="cluster_labels")
    with pytest.raises(error, match=message):
        datastore.clusters.metacells(connectivity_graph, **settings)
    assert datastore.artifacts.list(kind="cluster_labels") == before


def test_metacells_need_a_graph(datastore, leiden_clustering):
    with pytest.raises(TypeError, match="graph must be an ArtifactRef"):
        datastore.clusters.metacells("graph")
    with pytest.raises(ValueError):
        datastore.clusters.metacells(leiden_clustering)


def test_a_read_only_store_gives_saved_metacells(
    datastore, connectivity_graph, tmp_path
):
    ref = datastore.clusters.metacells(connectivity_graph)
    target = tmp_path / "read_only.zarr"
    shutil.copytree(datastore.zarr_loc, target)
    store = DataStore(str(target), default_assay="RNA", zarr_mode="r")

    assert store.clusters.metacells(connectivity_graph) == ref
    with pytest.raises(PermissionError, match="^find_metacells requires a DataStore"):
        store.clusters.metacells(connectivity_graph, cells_per_metacell=45)
