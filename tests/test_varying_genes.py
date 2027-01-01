"""Tests of the test for genes that vary between groups of cells more than noise explains."""

import tracemalloc

import numpy as np
import pandas as pd
import pytest
from scipy.stats import f_oneway, false_discovery_control

from cytearc import DataStore
from cytearc.features import group_variation
from cytearc.storage.budget import ResourceBudget
from cytearc.storage.count_matrix import CountMatrixPolicy
from cytearc.utils.memory_budget import MemoryBudgetError
from tests.memory_helpers import climb_refusals, held_within_charge, traced_reruns
from tests.storage_helpers import by_cell_id, write_count_store

N_GROUPS = 24
N_CELLS = N_GROUPS * 30
N_NULL = 700


def _open(path, **options) -> DataStore:
    settings = {"default_assay": "RNA", "min_features_per_cell": -1, "nthreads": 2}
    return DataStore(str(path), **{**settings, **options})


def _label(store: DataStore, codes, name: str = "group") -> str:
    store.cells.insert(name, by_cell_id(store.cells, np.asarray(codes)), overwrite=True)
    return name


def _simulated() -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    """Counts of groups that differ sixfold in depth, their groups, and the genes of each kind."""
    rng = np.random.default_rng(11)
    groups = rng.permutation(np.repeat(np.arange(N_GROUPS), 30))
    depth = rng.uniform(1, 6, N_GROUPS)[groups] * rng.gamma(10, 0.1, N_CELLS)
    rates = np.exp(rng.uniform(np.log(0.01), np.log(3), 2 * N_NULL))
    expected = depth[:, None] * rates
    bursts = rng.gamma(1 / 1.5, 1.5, size=(N_CELLS, N_NULL))
    expected[:, N_NULL:] *= bursts
    marker = depth[:, None] * 0.3 * np.where(groups[:, None] == np.arange(20), 5, 1)
    graded = depth[:, None] * rng.gamma(4, 0.25, size=(N_GROUPS, 20))[groups]
    counts = rng.poisson(np.hstack([expected, marker, graded]))
    lone = np.zeros((N_CELLS, 3), dtype=counts.dtype)
    # A gene with many counts in one cell of the twenty that hold it, one in
    # seven cells, and a silent one.
    lone[rng.choice(N_CELLS, 20, replace=False), 0] = 1
    lone[np.flatnonzero(lone[:, 0])[0], 0] = 900
    lone[:7, 1] = 1
    kinds = {
        "counted": np.arange(N_NULL),
        "bursty": np.arange(N_NULL, 2 * N_NULL),
        "marker": np.arange(2 * N_NULL, 2 * N_NULL + 20),
        "graded": np.arange(2 * N_NULL + 20, 2 * N_NULL + 40),
        "outlier": np.array([2 * N_NULL + 40]),
        "rare": np.array([2 * N_NULL + 41]),
        "silent": np.array([2 * N_NULL + 42]),
    }
    return np.hstack([counts, lone]), groups, kinds


@pytest.fixture(scope="module")
def simulated(tmp_path_factory):
    counts, groups, kinds = _simulated()
    path = tmp_path_factory.mktemp("varying") / "store.zarr"
    write_count_store(str(path), {"RNA": counts, "ADT": counts[:, :4]}, "uint16")
    _label(_open(path), groups)
    return path, counts, groups, kinds


@pytest.fixture(scope="module")
def table(simulated) -> pd.DataFrame:
    return _open(simulated[0]).regulons.varying_genes("group")


@pytest.mark.parametrize("kind", ["counted", "bursty"])
def test_genes_without_a_pattern_give_even_p_values(simulated, table, kind):
    genes = simulated[3][kind]
    p_values = table["p_value"].to_numpy()[genes]
    tested = np.isfinite(p_values)
    assert tested.sum() > 600

    for level in (0.5, 0.05, 0.01):
        share = float((p_values[tested] <= level).mean())
        # Three standard errors of a binomial share.
        assert abs(share - level) <= 3 * np.sqrt(level * (1 - level) / tested.sum())
    # Beside the 40 genes that differ, 1% of the kept genes may be false.
    assert table["varies"].to_numpy()[genes].sum() <= 1


def test_a_plain_analysis_of_variance_takes_shallow_groups_for_a_pattern(
    simulated, table
):
    _, counts, groups, kinds = simulated
    genes = kinds["counted"][table["p_value"].notna().to_numpy()[kinds["counted"]]]
    rates = counts[:, genes] / counts.sum(axis=1, keepdims=True)

    plain = f_oneway(*(rates[groups == group] for group in range(N_GROUPS))).pvalue

    assert (plain <= 0.01).mean() > 0.025
    assert (table["p_value"][genes] <= 0.01).mean() < 0.015


@pytest.mark.parametrize("kind", ["marker", "graded"])
def test_genes_that_differ_between_groups_are_kept(table, simulated, kind):
    kept = table.iloc[simulated[3][kind]]
    assert kept["varies"].all()
    assert kept["adjusted_p_value"].max() < 1e-4


def test_one_cell_with_many_counts_does_not_make_a_gene_vary(table, simulated):
    (gene,) = simulated[3]["outlier"]
    assert table["p_value"][gene] > 0.02
    assert table["adjusted_p_value"][gene] > 0.2


def test_cells_shuffled_between_groups_give_no_varying_genes(simulated):
    path, _, groups, _ = simulated
    store = _open(path)
    shuffled = np.random.default_rng(5).permutation(groups)

    table = store.regulons.varying_genes(_label(store, shuffled, "shuffled"))

    assert not table["varies"].any()
    assert table["p_value"].median() == pytest.approx(0.5, abs=0.05)


def _counted_depths(totals):
    """The depth that each cell counts for: its total, and no more than three times the median."""
    return np.minimum(totals, 3 * np.median(totals))


def _moments(counts, groups, totals):
    """The moments that the test computes from the sums that it keeps."""
    n_groups = groups.max() + 1
    depths = _counted_depths(totals)
    scales = depths / totals
    sums = np.zeros((counts.shape[1], n_groups, 3))
    detected = np.zeros(counts.shape[1], dtype=np.int64)
    by_gene = np.ascontiguousarray(counts.T)
    cells = np.arange(len(counts))
    group_variation._add_counts(by_gene, cells, groups, scales, depths, sums, detected)
    np.testing.assert_array_equal(detected, (counts > 0).sum(axis=0))
    noise = depths * scales
    of_cells = [
        depths,
        depths**2,
        noise,
        noise * depths,
        depths**3,
        noise**2,
        noise * depths**2,
        depths**4,
    ]
    table = np.array([np.bincount(groups, v, n_groups) for v in of_cells]).T
    return group_variation._variation_moments(sums, table)


def _pair_statistic(counts, groups, totals):
    """The statistic of each gene from its definition, over every pair of cells of a group."""
    depths = _counted_depths(totals)
    scales = depths / totals
    same = (groups[:, None] == groups) & ~np.eye(len(groups), dtype=bool)
    statistics = []
    for gene in (counts * scales[:, None]).T:
        rate = gene.sum() / depths.sum()
        excess = gene - rate * depths
        noise = (excess**2).sum()
        # The variance of a count is in proportion to the total, and its square
        # root to the scale.
        counting = scales**2 * totals
        bursts = max(0.0, noise - rate * counting.sum()) / (depths**2).sum()
        variance = min(rate, noise / counting.sum()) * counting + bursts * depths**2
        group_variance = np.bincount(groups, variance)[groups]
        # The mean product of two cells, since the rate comes from the cells.
        shared = np.outer(variance, depths) / depths.sum()
        rate_variance = variance.sum() / depths.sum() ** 2
        mean = rate_variance * np.outer(depths, depths) - shared - shared.T
        statistics.append(
            (same * (np.outer(excess, excess) - mean) / group_variance).sum()
        )
    return np.array(statistics)


@pytest.fixture(scope="module")
def alike_cells(tmp_path_factory):
    """Cells of equal expected depth in groups of unequal size, which can be shuffled."""
    rng = np.random.default_rng(3)
    groups = np.repeat(np.arange(9), [4, 9, 15, 20, 30, 35, 40, 62, 85])
    strength = np.r_[np.zeros(40), np.linspace(0.02, 0.45, 60)]
    shifts = np.exp(strength * rng.normal(size=(9, 100)))[groups]
    bursts = rng.gamma(1, 1, size=(300, 100)) ** (np.arange(100) % 2)
    counts = rng.poisson(rng.uniform(0.1, 2, 100) * shifts * bursts)
    # Counts of other genes, so that the totals vary little.
    counts = np.hstack([counts, rng.poisson(20, size=(300, 40))])
    path = tmp_path_factory.mktemp("alike") / "store.zarr"
    write_count_store(str(path), {"RNA": counts}, "uint16")
    _label(_open(path), groups)
    return path, counts, groups


def test_p_values_agree_with_shuffled_cells(alike_cells):
    path, counts, groups = alike_cells
    p_values = _open(path).regulons.varying_genes("group")["p_value"].to_numpy()
    totals = counts.sum(axis=1).astype(float)
    observed = _pair_statistic(counts, groups, totals)

    # The statistic of shuffled cells, with the same noise for every shuffle.
    rng = np.random.default_rng(8)
    rate = counts.sum(axis=0) / totals.sum()
    excess = counts - totals[:, None] * rate
    sizes = np.bincount(groups)
    weight = (len(groups) / (excess**2).sum(axis=0))[:, None] / sizes
    shuffles = 4000
    reached = np.zeros(counts.shape[1])
    actual = np.array([excess[groups == group].sum(axis=0) for group in range(9)]).T
    squares = np.array(
        [(excess[groups == group] ** 2).sum(axis=0) for group in range(9)]
    ).T
    first = (weight * (actual**2 - squares)).sum(axis=1)
    for _ in range(shuffles):
        order = rng.permutation(len(groups))
        starts = np.r_[0, np.cumsum(sizes)[:-1]]
        sums = np.add.reduceat(excess[order], starts, axis=0).T
        squares = np.add.reduceat(excess[order] ** 2, starts, axis=0).T
        reached += (weight * (sums**2 - squares)).sum(axis=1) >= first
    shuffled = (reached + 1) / (shuffles + 1)

    clear = (shuffled > 0.01) & (shuffled < 0.9)
    assert clear.sum() > 60
    ratio = np.log(p_values[clear] / shuffled[clear])
    assert abs(np.median(ratio)) < 0.1
    assert np.abs(ratio).max() < 0.8
    # Genes out of reach of the shuffles are far out by either count.
    assert (p_values[shuffled < 1 / shuffles] < 3e-3).all()
    assert (
        np.corrcoef(
            np.argsort(np.argsort(observed)), np.argsort(np.argsort(-p_values))
        )[0, 1]
        > 0.9
    )


def _droplets_beside_plates(rng, n_genes, burstiness, level_of_plates=1.0):
    """Counts in 20 groups of shallow cells and four of cells about a hundred times as deep."""
    totals = np.r_[rng.lognormal(9, 0.4, 600), rng.lognormal(13.5, 0.8, 120)]
    rates = 10 ** rng.uniform(-5, -3.3, n_genes) * np.ones((720, 1))
    rates[600:] *= level_of_plates
    bursts = rng.gamma(1 / burstiness, burstiness, size=(720, n_genes))
    counts = rng.poisson(totals[:, None] * rates * bursts)
    return counts.astype(float), np.arange(720) // 30, totals


def _write_with_totals(path, counts, totals, groups):
    """A store of these genes, with one more gene whose counts make up the totals."""
    rest = np.maximum(0, totals - counts.sum(axis=1)).round()[:, None]
    write_count_store(str(path), {"RNA": np.hstack([counts, rest])}, "uint32")
    store = _open(path)
    _label(store, groups)
    return store


@pytest.mark.parametrize("design", ["alike", "uneven"])
def test_the_statistic_leaves_out_each_cells_own_square(alike_cells, design):
    if design == "alike":
        _, counts, groups = alike_cells
        totals = counts.sum(axis=1).astype(float)
    else:
        rng = np.random.default_rng(4)
        counts, groups, totals = _droplets_beside_plates(rng, 40, 1.5)

    statistic, variance, _, _ = _moments(counts, groups, totals).T

    np.testing.assert_allclose(
        statistic, _pair_statistic(counts, groups, totals), rtol=1e-7, atol=1e-7
    )
    # The degrees of freedom are one below the number of groups, less what small
    # groups lack.
    freedom = 8 if design == "alike" else 23
    assert np.all((variance > 1.5 * freedom) & (variance < 2.3 * freedom))


@pytest.mark.parametrize("burstiness", [0.01, 1.5])
def test_the_moments_are_those_of_counts_without_a_pattern(burstiness):
    rng = np.random.default_rng(12)
    counts, groups, totals = _droplets_beside_plates(rng, 3000, burstiness)

    statistic, variance, normal, whole = _moments(counts, groups, totals).T

    standard = statistic / np.sqrt(variance)
    assert abs(standard.mean()) < 0.08
    assert standard.var() == pytest.approx(1, abs=0.1)
    # Groups of few counts are skewed, more so than normal noise makes them.
    expected = (whole / variance**1.5).mean()
    assert 8 / np.sqrt(8 * 23) < (normal / variance**1.5).mean() < expected
    assert (standard**3).mean() == pytest.approx(expected, abs=0.35)


@pytest.mark.parametrize("burstiness", [0.01, 0.5, 2])
def test_cells_of_very_different_depth_give_no_pattern(tmp_path, burstiness):
    rng = np.random.default_rng(9)
    counts, groups, totals = _droplets_beside_plates(rng, 1500, burstiness)
    store = _write_with_totals(tmp_path / "depths.zarr", counts, totals, groups)

    table = store.regulons.varying_genes("group").iloc[:1500]

    tested = table["p_value"].dropna()
    assert len(tested) > 1000
    assert (tested <= 0.05).mean() < 0.075
    assert (tested <= 0.01).mean() < 0.025
    assert table["varies"].sum() <= 2


def test_genes_of_the_deep_cells_alone_vary_only_where_these_have_groups(tmp_path):
    rng = np.random.default_rng(10)
    level = rng.choice([0.15, 6], 600)
    counts, groups, totals = _droplets_beside_plates(rng, 600, 1, level)
    store = _write_with_totals(tmp_path / "levels.zarr", counts, totals, groups)

    apart = store.regulons.varying_genes("group").iloc[:600]
    _label(store, rng.permutation(groups), "shuffled")
    shuffled = store.regulons.varying_genes("shuffled").iloc[:600]

    assert apart["varies"].sum() > 300
    assert (shuffled["p_value"] <= 0.01).mean() < 0.03
    # A single gene passes in about one of 40 such sets.
    assert shuffled["varies"].sum() <= 1


def test_single_cells_with_many_counts_give_no_pattern_at_any_depth(tmp_path):
    rng = np.random.default_rng(14)
    groups = np.arange(900) // 30
    depth = rng.lognormal(0, 1, 30)[groups] * rng.lognormal(0, 0.3, 900)
    counts = rng.poisson(depth[:, None] * rng.uniform(0.02, 0.3, 400))
    counts[rng.integers(0, 900, 400), np.arange(400)] += rng.integers(20, 2000, 400)
    store = _write_with_totals(tmp_path / "lone.zarr", counts, 3000 * depth, groups)

    table = store.regulons.varying_genes("group").iloc[:400]

    assert (table["p_value"] <= 0.05).mean() < 0.02
    assert not table["varies"].any()


def test_cells_in_groups_of_their_own_change_little(tmp_path):
    # A group of one cell holds no pair of cells, so it says nothing about what
    # the cells of a group share.
    rng = np.random.default_rng(17)
    groups = np.r_[np.arange(1200) // 30, 40 + np.arange(400)]
    fold = np.ones((440, 1000))
    for gene in range(200):
        fold[rng.choice(40, 4, replace=False), gene] = 4
    rates = np.exp(rng.normal(np.log(0.08), 1, 1000)) * fold[groups]
    depth = rng.lognormal(0, 0.4, 1600)[:, None]
    counts = rng.poisson(depth * rates * rng.gamma(2, 0.5, size=(1600, 1000)))
    path = tmp_path / "single.zarr"
    write_count_store(str(path), {"RNA": counts}, "uint16")
    store = _open(path)

    both = store.regulons.varying_genes(_label(store, groups))["varies"]
    names = np.where(groups < 40, groups.astype(str), "")
    large = store.regulons.varying_genes(_label(store, names, "large"))["varies"]

    assert large[:200].sum() > 100
    assert both[:200].sum() > 0.9 * large[:200].sum()
    assert both[200:].sum() <= 4 and large[200:].sum() <= 4


@pytest.mark.parametrize("empty", [20, 40])
def test_one_group_with_counts_leaves_nothing_to_compare(tmp_path, empty):
    counts = np.random.default_rng(1).poisson(2, size=(40, 30))
    counts[40 - empty :] = 0
    path = tmp_path / "half.zarr"
    write_count_store(str(path), {"RNA": counts}, "uint16")
    store = _open(path)
    _label(store, np.arange(40) // 20)

    table = store.regulons.varying_genes("group", min_cell_fraction=0)

    assert table["p_value"].tolist() == [1] * 30


def test_order_names_threads_and_blocks_change_nothing(simulated, table, tmp_path):
    path, counts, groups, _ = simulated
    order = np.random.default_rng(2).permutation(N_CELLS)
    other = tmp_path / "other.zarr"
    # Small chunks, so that each range of genes comes in many blocks of cells.
    write_count_store(
        str(other),
        {"RNA": counts[order]},
        "uint16",
        policy=CountMatrixPolicy(unitBytes=65_536, chunkBytes=4_096),
    )
    store = _open(other, nthreads=4)
    assert store.RNA.rawDataT.chunks[1] < N_CELLS / 4
    assert store.RNA.rawDataT.chunks[0] < counts.shape[1] / 4
    names = np.array([f"cells of group {23 - code}" for code in groups[order]])

    shuffled = store.regulons.varying_genes(_label(store, names))

    pd.testing.assert_frame_equal(shuffled, table, rtol=1e-9)
    alone = _open(path, nthreads=1).regulons.varying_genes("group")
    pd.testing.assert_frame_equal(alone, table, check_exact=True)


def test_hardly_a_gene_of_one_population_varies_between_groups_of_its_own_counts(
    tmp_path,
):
    # The groups follow the noise of the counts that are then tested.
    rng = np.random.default_rng(21)
    depth = rng.gamma(8, 1 / 8, 600)[:, None]
    rates = np.exp(rng.uniform(np.log(0.01), np.log(2), 3000))
    counts = rng.poisson(depth * rates * rng.gamma(2, 0.5, size=(600, 3000)))
    path = tmp_path / "one.zarr"
    write_count_store(str(path), {"RNA": counts}, "uint16")
    store = _open(path)
    cells = store.snapshot_cell_selection()
    normalized = store.features.normalize(cells, store.features.universe())
    pca = store.reduction.pca(normalized, dims=10)
    graph = store.graph.connectivity(
        store.graph.neighbors(store.graph.ann_index(pca), k=11)
    )
    metacells = store.clusters.metacells(graph, cells_per_metacell=20)

    table = store.regulons.varying_genes(metacells)

    assert store.artifacts.inspect(metacells).diagnostics["metacells"] > 20
    assert table["p_value"].notna().sum() > 2700
    assert table["varies"].sum() <= 15


def test_the_table_lists_every_gene_in_order(simulated, table):
    path, counts, _, kinds = simulated
    assert table.columns.tolist() == [
        "gene",
        "cell_fraction",
        "p_value",
        "adjusted_p_value",
        "varies",
    ]
    assert table["gene"].tolist() == [f"RNA{i}" for i in range(counts.shape[1])]
    np.testing.assert_array_equal(table["cell_fraction"], (counts > 0).mean(axis=0))
    tested = table["cell_fraction"] >= 0.01
    assert tested.sum() < len(table)
    np.testing.assert_array_equal(table["p_value"].notna(), tested)
    np.testing.assert_allclose(
        table["adjusted_p_value"][tested],
        false_discovery_control(table["p_value"][tested]),
    )
    np.testing.assert_array_equal(table["varies"], table["adjusted_p_value"] <= 0.01)
    for kind in ("rare", "silent"):
        assert not table["varies"][kinds[kind]].any()
    # The kept genes are columns of the profiles of the same groups.
    genes = table.loc[table["varies"], "gene"]
    profiles = _open(path).regulons.profiles("group")
    assert profiles[genes].shape == (N_GROUPS, len(genes))


def test_the_false_discovery_rate_and_the_least_share_of_cells_choose_the_genes(
    simulated, table
):
    store = _open(simulated[0])
    (rare,) = simulated[3]["rare"]
    strict = store.regulons.varying_genes("group", fdr=1e-40)
    np.testing.assert_array_equal(strict["p_value"], table["p_value"])
    assert 0 < strict["varies"].sum() < table["varies"].sum()

    # Seven of the cells hold the rare gene.
    at_share = store.regulons.varying_genes("group", min_cell_fraction=7 / N_CELLS)
    above = store.regulons.varying_genes("group", min_cell_fraction=7.01 / N_CELLS)
    assert np.isfinite(at_share["p_value"][rare])
    assert np.isnan(above["p_value"][rare])
    everything = store.regulons.varying_genes("group", min_cell_fraction=0)
    assert everything["p_value"].notna().all()
    # A gene without counts does not vary.
    assert everything["p_value"].iloc[-1] == 1


def test_cells_without_a_label_or_outside_the_selection_are_not_read(
    simulated, tmp_path
):
    path, counts, groups, _ = simulated
    store = _open(path)
    some = groups < 10
    names = np.where(some, np.char.add("g", groups.astype(str)), "")

    unlabeled = store.regulons.varying_genes(_label(store, names, "named"))

    alone = tmp_path / "some.zarr"
    write_count_store(str(alone), {"RNA": counts[some]}, "uint16")
    expected = _open(alone).regulons.varying_genes(
        _label(_open(alone), groups[some], "group")
    )
    pd.testing.assert_frame_equal(unlabeled, expected, check_exact=True)
    _label(store, some, "some")
    selected = store.regulons.varying_genes(
        "group", cell_selection=store.snapshot_cell_selection("some")
    )
    pd.testing.assert_frame_equal(selected, expected, check_exact=True)


def test_genes_that_share_a_name_are_left_out(simulated, tmp_path):
    _, counts, groups, _ = simulated
    names = [f"G{i}" for i in range(counts.shape[1])]
    names[3] = names[1400]
    path = tmp_path / "named.zarr"
    write_count_store(
        str(path), {"RNA": counts}, "uint16", feature_names={"RNA": names}
    )
    store = _open(path)

    table = store.regulons.varying_genes(_label(store, groups))

    assert table["gene"].tolist() == [n for n in names if n != names[3]]
    assert table.index.tolist() == list(range(len(names) - 2))
    assert table["gene"].tolist() == store.regulons.profiles("group").columns.tolist()
    # Nor do the two genes count among those that the p-values are adjusted for.
    assert (counts[:, [3, 1400]] > 0).mean(axis=0).min() > 0.01
    tested = table["p_value"].notna()
    np.testing.assert_allclose(
        table["adjusted_p_value"][tested],
        false_discovery_control(table["p_value"][tested]),
    )


def test_cells_without_counts_change_nothing(simulated, table, tmp_path):
    _, counts, groups, _ = simulated
    path = tmp_path / "empty.zarr"
    empty = np.zeros((8, counts.shape[1]), dtype=counts.dtype)
    write_count_store(str(path), {"RNA": np.vstack([counts, empty])}, "uint16")
    store = _open(path)
    # Five of them join a group, and three make one of their own.
    codes = np.r_[groups, np.zeros(5, dtype=int), np.full(3, N_GROUPS)]

    found = store.regulons.varying_genes(
        _label(store, codes), min_cell_fraction=0.01 * N_CELLS / len(codes)
    )

    np.testing.assert_allclose(found["p_value"], table["p_value"], rtol=1e-9)


def test_genes_in_proportion_to_the_totals_do_not_vary(tmp_path):
    # What is left of their differences is rounding, which is not noise. Few of
    # many genes would show it.
    rng = np.random.default_rng(3)
    shares = rng.integers(1, 60, 150)
    counts = np.r_[rng.integers(1, 40, 396), 150, 230, 310, 410][:, None] * shares
    path = tmp_path / "even.zarr"
    write_count_store(str(path), {"RNA": counts}, "uint16")
    store = _open(path)

    table = store.regulons.varying_genes(_label(store, np.arange(400) % 20))

    assert table["p_value"].tolist() == [1] * 150


@pytest.mark.parametrize(
    ("settings", "error", "message"),
    [
        ({"fdr": 0}, ValueError, "fdr must be greater than 0 and at most 1"),
        ({"fdr": 1.5}, ValueError, "fdr must be greater than 0 and at most 1"),
        ({"fdr": "1%"}, TypeError, "fdr"),
        ({"min_cell_fraction": -0.1}, ValueError, "min_cell_fraction must be from 0"),
        ({"min_cell_fraction": 1.1}, ValueError, "min_cell_fraction must be from 0"),
        ({"min_cell_fraction": None}, TypeError, "min_cell_fraction"),
        ({"from_assay": "ADT"}, TypeError, "can only be run on an RNAassay"),
    ],
)
def test_unusable_settings_are_refused(simulated, settings, error, message):
    with pytest.raises(error, match=message):
        _open(simulated[0]).regulons.varying_genes("group", **settings)


@pytest.mark.parametrize(
    ("codes", "groups"), [(np.zeros(N_CELLS), 1), (np.arange(N_CELLS), N_CELLS)]
)
def test_groups_that_cannot_be_compared_are_refused(simulated, codes, groups):
    store = _open(simulated[0])
    with pytest.raises(
        ValueError,
        match=f"{N_CELLS} labeled cells in {groups} groups cannot be tested",
    ):
        store.regulons.varying_genes(_label(store, codes.astype(int), "unusable"))


def test_a_read_only_store_is_tested_without_writing(simulated, table):
    store = _open(simulated[0], zarr_mode="r")
    pd.testing.assert_frame_equal(
        store.regulons.varying_genes("group"), table, check_exact=True
    )


def test_a_small_memory_budget_is_refused_and_named(simulated, table):
    path, _, groups, _ = simulated
    store = _open(path)
    counts_t = store.RNA.rawDataT
    totals = simulated[1].sum(axis=1).astype(float)

    def run(budget: int):
        return group_variation.group_variation(
            counts_t,
            np.arange(N_CELLS),
            groups,
            N_GROUPS,
            totals,
            resources=ResourceBudget(budget, 1),
        )

    refusals, (_, p_values) = climb_refusals(run)

    assert refusals and all(isinstance(e, MemoryBudgetError) for e in refusals)
    tested = table["p_value"].notna().to_numpy()
    np.testing.assert_allclose(p_values[tested], table["p_value"][tested], rtol=1e-9)


@pytest.mark.parametrize("kind", ["text", "category", "number"])
def test_the_labels_of_the_cells_count_toward_the_memory_budget(tmp_path, kind):
    n_cells = 60_000
    rng = np.random.default_rng(0)
    counts = rng.poisson(0.5, size=(n_cells, 6)).astype(np.uint16)
    path = tmp_path / "cells.zarr"
    policy = CountMatrixPolicy(unitBytes=200_000, chunkBytes=50_000)
    write_count_store(str(path), {"RNA": counts}, "uint16", policy=policy)
    groups = rng.integers(0, 20, n_cells)
    names = np.array([f"donor {g} of a study with long names of cells" for g in groups])
    labels = {"text": names, "category": pd.Categorical(names), "number": groups}
    store = _open(path)
    store.cells.insert("group", by_cell_id(store.cells, labels[kind]), overwrite=True)

    budgets = []

    def run(budget: int) -> pd.DataFrame:
        budgets.append(budget)
        limited = _open(path, mem_budget=budget, nthreads=1)
        return limited.regulons.varying_genes("group")

    def held() -> int:
        before, _ = tracemalloc.get_traced_memory()
        run(budgets[-1])
        return tracemalloc.get_traced_memory()[1] - before

    _, table = climb_refusals(run, start=1024**2)

    assert len(budgets) > 1
    assert held_within_charge(min(traced_reruns(held)), budgets[-1])
    pd.testing.assert_frame_equal(table, store.regulons.varying_genes("group"))
