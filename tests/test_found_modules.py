"""Modules whose number is found, and the table of how each gene changes, on cells whose genes are known."""

import numpy as np
import pandas as pd
import pytest
from scipy.stats import false_discovery_control
from sklearn.metrics import adjusted_rand_score

from cytearc.trajectory.results import LineageAggregationResult
from tests.simulated_lineages import KINDS, LINEAGES


@pytest.fixture(scope="module")
def found(simulated_lineages):
    """The modules of every simulated gene along the pseudotime of all cells."""
    cells = simulated_lineages
    return cells.store.trajectory.aggregation(
        cells.pseudotime,
        features=cells.genes,
        n_clusters="auto",
        min_exp=0.01,
        window_size=200,
        chunk_size=50,
    )


def test_the_table_says_which_genes_change_by_how_much_and_where(
    simulated_lineages, found
):
    cells = simulated_lineages
    table = cells.store.trajectory.load_aggregation(found).table

    status = cells.by_kind(table["status"])
    for kind in KINDS.keys() - {"steady", "rare"}:
        assert (status[kind] == "changes").mean() >= 0.9, kind
    assert (status["steady"] == "changes").mean() <= 0.02
    assert set(status["rare"]) == {"not tested"}

    # Genes that change alike in both ends keep their size when the ends are
    # not told apart. Those of one end lose part of it to the other's cells.
    sizes = cells.by_kind(table["log2_fold_change"])
    assert np.median(sizes["trunk"]) == pytest.approx(3.0, abs=0.4)
    assert np.median(sizes["wave"]) == pytest.approx(np.log2(10.0), abs=0.4)
    assert 0.5 < np.median(sizes["b_rise"]) < 3.0
    assert np.median(sizes["steady"]) < 0.2
    peaks = cells.by_kind(table["peak_pseudotime"])
    assert np.median(peaks["trunk"]) == pytest.approx(
        cells.pseudotime_at(0.0, "root"), abs=0.1
    )
    assert np.median(peaks["a_rise"]) == pytest.approx(
        cells.pseudotime_at(1.0, "A end"), abs=0.1
    )


def test_genes_that_change_in_different_ways_are_in_different_modules(
    simulated_lineages, found
):
    cells = simulated_lineages
    modules = cells.by_kind(
        cells.store.trajectory.load_aggregation(found).table["module"]
    )

    def main(kind: str) -> int:
        """The module of most genes of a kind that change."""
        sizes = pd.Series(modules[kind]).dropna().value_counts()
        assert sizes.iloc[0] >= 0.8 * sizes.sum(), kind
        return int(sizes.index[0])

    assert len({main(kind) for kind in ("trunk", "wave", "a_rise", "b_rise")}) == 4


# Modules over the lineages of a fate map


@pytest.fixture(scope="module")
def over_lineages(simulated_lineages) -> LineageAggregationResult:
    """The modules of every simulated gene along both lineages together."""
    cells = simulated_lineages
    trajectory = cells.store.trajectory
    return trajectory.load_lineage_aggregation(
        trajectory.lineage_aggregation(
            cells.fate, features=cells.genes, n_clusters="auto", min_exp=0.01
        )
    )


def _along(result: LineageAggregationResult, lineage: str) -> pd.DataFrame:
    """The rows of the table along one lineage, which are in the order of the genes."""
    table = result.table
    return table[table["lineage"] == lineage].reset_index(drop=True)


def test_genes_of_different_ends_are_in_different_modules(
    simulated_lineages, over_lineages
):
    modules = simulated_lineages.by_kind(_along(over_lineages, "A end")["module"])

    # Each kind of gene that changes has a module of its own, also the two
    # kinds that change along the same end only.
    main = {}
    for kind in KINDS.keys() - {"steady", "rare"}:
        sizes = pd.Series(modules[kind]).value_counts(dropna=False)
        assert sizes.iloc[0] >= 0.9 * KINDS[kind], kind
        main[kind] = sizes.index[0]
    assert len(set(main.values())) == len(main) == over_lineages.feature_clusters.max()
    # Few of the genes that do not change have a module.
    assert pd.isna(modules["steady"]).mean() >= 0.98
    assert pd.isna(modules["rare"]).all()


def test_the_table_has_each_gene_along_each_lineage_with_its_module(
    simulated_lineages, over_lineages
):
    cells = simulated_lineages
    table = over_lineages.table
    n_genes = len(cells.kinds)
    assert table["lineage"].tolist() == np.repeat(LINEAGES, n_genes).tolist()
    assert table["feature_index"].tolist() == 2 * list(range(n_genes))

    # A gene is tested along every lineage unless its mean over all cells is
    # too low, and its p-values are adjusted within the lineage.
    tested = cells.normalized.mean(axis=0) > 0.01
    assert set(cells.kinds[~tested]) == {"rare"}
    changing = np.zeros(n_genes, dtype=bool)
    for lineage in LINEAGES:
        along = _along(over_lineages, lineage)
        assert (along["status"] != "not tested").tolist() == tested.tolist()
        np.testing.assert_allclose(
            along["p_value_adjusted"][tested],
            false_discovery_control(along["p_value"][tested]),
            rtol=1e-9,
        )
        changes = along["status"] == "changes"
        assert changes.tolist() == (along["p_value_adjusted"] <= 0.01).tolist()
        changing |= changes.to_numpy()

    # The module is that of the profiles along both lineages together, so a
    # gene that changes along one of them has it in both rows.
    first, second = (_along(over_lineages, lineage) for lineage in LINEAGES)
    pd.testing.assert_series_equal(first["module"], second["module"])
    assert first["module"].notna().tolist() == changing.tolist()
    np.testing.assert_array_equal(
        over_lineages.feature_indices, np.flatnonzero(changing)
    )
    np.testing.assert_array_equal(
        over_lineages.feature_clusters, first["module"][changing].astype(int)
    )


@pytest.mark.parametrize("log_transform", [False, True])
def test_changes_over_lineages_are_those_that_a_marker_search_finds(
    simulated_lineages, log_transform
):
    cells = simulated_lineages
    trajectory = cells.store.trajectory
    settings = {"features": cells.genes, "log_transform": log_transform}
    markers = trajectory.load_lineage_markers(
        trajectory.lineage_markers(cells.fate, method="any_shape", **settings)
    ).table
    found = trajectory.load_lineage_aggregation(
        trajectory.lineage_aggregation(
            cells.fate, n_clusters="auto", min_exp=0.005, **settings
        )
    ).table

    # The searches leave out other genes, so only what each gene shows by
    # itself is the same.
    both = (found["status"] != "not tested") & (markers["status"] != "not tested")
    assert both.sum() == 2 * (~np.isin(cells.kinds, ["rare"])).sum()
    columns = ["mean_expression", "p_value", "log2_fold_change", "peak_pseudotime"]
    pd.testing.assert_frame_equal(
        found.loc[both, columns], markers.loc[both, columns], rtol=1e-9
    )


@pytest.mark.parametrize(
    "settings",
    [{}, {"n_bins": 20, "smoothing": 0.5, "z_scale": False}],
    ids=["default", "other bins"],
)
def test_peaks_and_profiles_are_those_of_a_number_of_modules(
    simulated_lineages, settings
):
    cells = simulated_lineages
    trajectory = cells.store.trajectory
    found, fixed = (
        trajectory.load_lineage_aggregation(
            trajectory.lineage_aggregation(
                cells.fate,
                features=cells.genes,
                n_clusters=n_clusters,
                min_exp=0.01,
                **settings,
            )
        )
        for n_clusters in ("auto", 5)
    )

    assert fixed.table is None
    np.testing.assert_allclose(found.bin_pseudotime, fixed.bin_pseudotime)
    np.testing.assert_allclose(found.lineage_weight, fixed.lineage_weight)
    # A number of modules also groups the genes that do not change.
    place = np.searchsorted(fixed.feature_indices, found.feature_indices)
    assert len(fixed.feature_indices) > len(found.feature_indices)
    np.testing.assert_array_equal(fixed.feature_indices[place], found.feature_indices)
    np.testing.assert_allclose(found.data, fixed.data[place], rtol=1e-9, atol=1e-9)
    for row, lineage in enumerate(LINEAGES):
        peaks = _along(found, lineage)["peak_pseudotime"]
        np.testing.assert_allclose(
            peaks[found.feature_indices],
            fixed.bin_pseudotime[row, fixed.data[place, row].argmax(axis=1)],
        )


def test_the_table_of_some_genes_names_each_by_its_own_index(
    simulated_lineages, over_lineages
):
    cells = simulated_lineages
    trajectory = cells.store.trajectory
    some = np.flatnonzero(cells.kinds != "steady")[10:]
    table = trajectory.load_lineage_aggregation(
        trajectory.lineage_aggregation(
            cells.fate,
            features=cells.store.features.snapshot(
                from_assay="RNA", feature_indexes=some
            ),
            n_clusters="auto",
            min_exp=0.01,
        )
    ).table

    # The genes share their noise levels with others here, but their means and
    # the places of their peaks are their own.
    assert table["feature_index"].tolist() == np.tile(some, 2).tolist()
    keys = ["lineage", "feature_index", "feature_name", "feature_id"]
    columns = ["mean_expression", "peak_pseudotime"]
    pd.testing.assert_frame_equal(
        table[keys + columns],
        over_lineages.table.merge(table[keys], on=keys)[keys + columns],
    )


def test_genes_are_tested_by_their_mean_over_all_cells(simulated_lineages):
    # Genes of one end have a higher mean along its lineage than over all
    # cells, and a lower one along the other.
    cells = simulated_lineages
    means = cells.normalized.mean(axis=0)
    limit = float(np.median(means[np.isin(cells.kinds, ["a_rise", "b_rise"])]))
    found = cells.store.trajectory.load_lineage_aggregation(
        cells.store.trajectory.lineage_aggregation(
            cells.fate, features=cells.genes, n_clusters="auto", min_exp=limit
        )
    )

    for lineage in LINEAGES:
        np.testing.assert_array_equal(
            _along(found, lineage)["status"] != "not tested", means > limit
        )


@pytest.mark.parametrize("n_clusters", ["auto", 2])
def test_the_lowest_mean_counts_every_value_of_a_gene(simulated_lineages, n_clusters):
    # One gene is seen in every cell. Its mean passes, where the mean of what
    # it has above its lowest value would not.
    cells = simulated_lineages
    values = cells.normalized[:, cells.kinds == "filler"][:, 0]
    assert values.min() > 0.0
    settings = {"n_neighbors": 1} if n_clusters == 2 else {}

    with pytest.raises(ValueError, match="Only 1 of 521 selected features have mean"):
        cells.store.trajectory.lineage_aggregation(
            cells.fate,
            features=cells.genes,
            n_clusters=n_clusters,
            min_exp=values.mean() - 0.5 * values.min(),
            **settings,
        )


def test_along_one_lineage_the_modules_are_those_of_its_pseudotime(simulated_lineages):
    # Every cell belongs to the only lineage, which is then the order of all
    # cells. The profiles still differ a little, by how they are smoothed.
    cells = simulated_lineages
    store, trajectory = cells.store, cells.store.trajectory
    labels = store.snapshot_cluster_labels(
        "stage", cell_selection=store.snapshot_cell_selection()
    )
    fate = trajectory.fate(cells.pseudotime, labels, sinks=["A end"])
    settings = {"features": cells.genes, "n_clusters": "auto", "min_exp": 0.01}
    lineage = trajectory.load_lineage_aggregation(
        trajectory.lineage_aggregation(fate, **settings)
    ).table
    order = trajectory.load_aggregation(
        trajectory.aggregation(cells.pseudotime, **settings)
    ).table

    assert (lineage["status"] == order["status"]).mean() >= 0.99
    grouped = lineage["module"].notna() & order["module"].notna()
    assert grouped.sum() >= 150
    assert (
        adjusted_rand_score(lineage["module"][grouped], order["module"][grouped]) > 0.95
    )
    tested = lineage["p_value"].notna()
    np.testing.assert_allclose(
        lineage["log2_fold_change"][tested], order["log2_fold_change"][tested], atol=0.5
    )


def test_a_lower_limit_gives_fewer_modules_and_a_result_of_its_own(simulated_lineages):
    cells = simulated_lineages
    aggregate = cells.store.trajectory.lineage_aggregation
    settings = {"features": cells.genes, "n_clusters": "auto", "min_exp": 0.01}
    default = aggregate(cells.fate, **settings)

    assert aggregate(cells.fate, max_module_correlation=0.85, **settings) == default
    lower = aggregate(cells.fate, max_module_correlation=0.3, **settings)
    assert lower != default
    load = cells.store.trajectory.load_lineage_aggregation
    assert load(lower).feature_clusters.max() < load(default).feature_clusters.max()


def test_genes_that_change_along_no_lineage_have_no_modules(simulated_lineages):
    cells = simulated_lineages
    steady = cells.store.features.snapshot(
        from_assay="RNA", feature_indexes=np.flatnonzero(cells.kinds == "steady")[:100]
    )
    saved = cells.store.artifacts.list(from_assay="RNA")

    with pytest.raises(
        ValueError, match=r"Only 100 of 100 selected .* and [01] of them have a profile"
    ):
        cells.store.trajectory.lineage_aggregation(
            cells.fate, features=steady, n_clusters="auto"
        )
    assert cells.store.artifacts.list(from_assay="RNA") == saved


@pytest.mark.parametrize(
    ("settings", "message"),
    [
        ({"n_clusters": "auto", "n_neighbors": 11}, "n_neighbors is only valid when"),
        (
            {"n_clusters": "auto", "ann_params": {"space": "l2"}},
            "ann_params is only valid when",
        ),
        ({"n_clusters": "best"}, "must be an integer or 'auto', not 'best'"),
        ({"max_module_correlation": 0.8}, "only valid when n_clusters='auto'"),
        (
            {"n_clusters": "auto", "max_module_correlation": 1.0},
            "max_module_correlation must be less than",
        ),
        ({"n_clusters": "auto", "n_bins": 2}, "at least 3 bins; n_bins gives 2"),
        (
            {"n_clusters": "auto", "nan_cluster_value": 1},
            "nan_cluster_value must be below 1",
        ),
    ],
)
def test_settings_of_the_other_way_to_group_genes_are_refused(
    simulated_lineages, settings, message
):
    cells = simulated_lineages
    with pytest.raises(ValueError, match=message):
        cells.store.trajectory.lineage_aggregation(
            cells.fate, features=cells.genes, **settings
        )
