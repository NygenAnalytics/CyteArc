"""Markers that change in any shape along pseudotime and along the lineages of a fate map.

The searches run on simulated cells whose trunk parts into two ends, with
genes planted that change along one end, along both or nowhere. What they save
is compared with what the counts of the cells give.
"""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from cytearc.storage.artifacts import artifact_group
from cytearc.storage.budget import ResourceBudget
from cytearc.trajectory.feature_changes import ProfileChanges, profile_noise_bytes
from cytearc.trajectory.lineage_changes import (
    lineage_noise_bytes,
    lineage_profile_changes,
    lineage_weights,
    stream_lineage_noise,
)
from tests.memory_helpers import climb_refusals, held_within_charge, traced_charge
from tests.simulated_lineages import (
    KINDS,
    LINEAGES,
    SimulatedLineages,
    simulate_lineages,
)

_STATISTICS = [
    "mean_expression",
    "p_value",
    "p_value_adjusted",
    "log2_fold_change",
    "peak_pseudotime",
]


@pytest.fixture(scope="module")
def any_shape(simulated_lineages) -> pd.DataFrame:
    """How every gene changes along each lineage."""
    cells = simulated_lineages
    trajectory = cells.store.trajectory
    return trajectory.load_lineage_markers(
        trajectory.lineage_markers(cells.fate, features=cells.genes, method="any_shape")
    ).table


@pytest.fixture(scope="module")
def along_pseudotime(simulated_lineages) -> pd.DataFrame:
    """How every gene changes along the pseudotime of all cells."""
    cells = simulated_lineages
    trajectory = cells.store.trajectory
    return trajectory.load_markers(
        trajectory.markers(cells.pseudotime, features=cells.genes, method="any_shape")
    ).table


# The kinds of genes that change along each lineage.
_CHANGING = {
    "A end": {"trunk", "wave", "a_rise", "a_wave"},
    "B end": {"trunk", "wave", "b_rise"},
}


def _changes_of_dense_values(
    cells: SimulatedLineages,
    lineages: list[int],
    *,
    min_cells: float = 10.0,
    log_transform: bool = False,
) -> ProfileChanges:
    """Test the normalized counts, all held at once, along columns of the fate map."""
    trajectory = cells.store.trajectory
    values = cells.normalized
    if log_transform:
        values = np.log1p(values)
    weights = lineage_weights(
        trajectory.load_pseudotime(cells.pseudotime).values,
        np.asarray(trajectory.load_fate(cells.fate).values, dtype=np.float64),
        np.array(lineages),
        50,
        2.0,
    )
    order = np.arange(values.shape[1])
    noise = stream_lineage_noise([(values, order)], order, weights)
    return lineage_profile_changes(
        noise,
        weights,
        tested=noise.expressing >= min_cells,
        log_transform=log_transform,
    )


# What the searches find


def test_each_gene_is_found_along_the_lineages_that_it_changes_along(
    simulated_lineages, any_shape
):
    cells = simulated_lineages
    assert list(any_shape["lineage"].unique()) == list(LINEAGES)
    for lineage, kinds in _CHANGING.items():
        rows = any_shape[any_shape["lineage"] == lineage]
        status = cells.by_kind(rows["status"])
        for kind in kinds:
            assert (status[kind] == "changes").mean() >= 0.9, (lineage, kind)
        # What the other end's genes and the steady ones are called.
        for kind in KINDS.keys() - kinds - {"rare"}:
            assert (status[kind] == "changes").mean() <= 0.02, (lineage, kind)
            assert "not tested" not in status[kind]
        # A gene with a count in four cells is not tested.
        assert set(status["rare"]) == {"not tested"}


def test_the_correlation_misses_waves_and_calls_genes_of_the_other_end(
    simulated_lineages, any_shape
):
    cells = simulated_lineages
    trajectory = cells.store.trajectory
    correlated = trajectory.load_lineage_markers(
        trajectory.lineage_markers(cells.fate, features=cells.genes)
    )
    assert correlated.method == "correlation"

    # Genes that rise and then fall along both lineages are found by their
    # shape. Those of end A's middle seem to change along B by correlation,
    # because cells on their way to A may still belong to B.
    for method, table in (("shape", any_shape), ("correlation", correlated.table)):
        called = {
            lineage: cells.by_kind(rows["p_value_adjusted"] <= 0.01)
            for lineage, rows in table.groupby("lineage")
        }
        waves = np.mean([called[lineage]["wave"].mean() for lineage in LINEAGES])
        elsewhere = called["B end"]["a_wave"].mean()
        if method == "shape":
            assert waves >= 0.95 and elsewhere <= 0.02
        else:
            assert waves <= 0.5 and elsewhere >= 0.2


def test_sizes_and_peaks_are_those_of_the_planted_changes(
    simulated_lineages, any_shape
):
    cells = simulated_lineages
    end_a = any_shape[any_shape["lineage"] == "A end"]
    end_b = any_shape[any_shape["lineage"] == "B end"]
    sizes = {
        lineage: cells.by_kind(rows["log2_fold_change"])
        for lineage, rows in (("A", end_a), ("B", end_b))
    }
    peaks = {
        lineage: cells.by_kind(rows["peak_pseudotime"])
        for lineage, rows in (("A", end_a), ("B", end_b))
    }

    start, tenfold = cells.pseudotime_at(0.0, "root"), np.log2(10.0)
    for lineage, kind, size, peak in (
        ("A", "trunk", 3.0, start),
        ("B", "trunk", 3.0, start),
        ("A", "a_rise", tenfold, cells.pseudotime_at(1.0, "A end")),
        ("B", "b_rise", tenfold, cells.pseudotime_at(1.0, "B end")),
        ("A", "a_wave", tenfold, cells.pseudotime_at(0.7, "A")),
        ("A", "wave", tenfold, cells.pseudotime_at(0.5, "A")),
        ("B", "wave", tenfold, cells.pseudotime_at(0.5, "B")),
    ):
        assert np.median(sizes[lineage][kind]) == pytest.approx(size, abs=0.4), kind
        assert np.median(peaks[lineage][kind]) == pytest.approx(peak, abs=0.1), kind
    # What is left of a steady gene's change after noise is taken from it.
    for lineage in ("A", "B"):
        assert np.median(sizes[lineage]["steady"]) < 0.2


# What the searches save


def test_lineage_changes_are_those_of_the_normalized_counts(
    simulated_lineages, any_shape
):
    cells = simulated_lineages
    fates = np.asarray(
        cells.store.trajectory.load_fate(cells.fate).values, dtype=np.float64
    )
    expected = _changes_of_dense_values(cells, [0, 1])

    for column, lineage in enumerate(LINEAGES):
        rows = any_shape[any_shape["lineage"] == lineage]
        np.testing.assert_array_equal(rows["feature_index"], np.arange(len(rows)))
        np.testing.assert_allclose(
            rows["mean_expression"],
            np.average(cells.normalized, axis=0, weights=fates[:, column]),
            rtol=1e-6,
        )
        # A gene is tested when its cells carry the weight of ten.
        tested = (fates[:, column, None] * (cells.counts > 0)).sum(axis=0) >= 10.0
        assert 0 < tested.sum() < len(tested)
        np.testing.assert_array_equal(rows["status"] != "not tested", tested)
        for name in _STATISTICS:
            np.testing.assert_allclose(
                rows[name],
                getattr(expected, name)[:, column],
                rtol=1e-3 if name.startswith("p_value") else 1e-6,
                atol=1e-6 if name == "log2_fold_change" else 0.0,
                err_msg=name,
            )
        changes = rows["p_value_adjusted"].to_numpy() <= 0.01
        np.testing.assert_array_equal(rows["status"] == "changes", changes)


def test_peaks_are_those_of_the_profiles_that_an_aggregation_returns(
    simulated_lineages, any_shape
):
    cells = simulated_lineages
    trajectory = cells.store.trajectory
    aggregation = trajectory.load_lineage_aggregation(
        trajectory.lineage_aggregation(cells.fate, features=cells.genes, n_clusters=4)
    )
    profiles = np.asarray(aggregation.data)
    assert profiles.shape[1:] == (len(LINEAGES), 50)

    for column, lineage in enumerate(LINEAGES):
        rows = any_shape[any_shape["lineage"] == lineage].set_index("feature_index")
        rows = rows.loc[aggregation.feature_indices]
        along = profiles[:, column]
        tested = (rows["status"] != "not tested").to_numpy()
        assert tested.sum() > 400
        np.testing.assert_allclose(
            rows["peak_pseudotime"][tested],
            aggregation.bin_pseudotime[column][along.argmax(axis=1)][tested],
            rtol=1e-9,
        )


def test_a_lineage_has_the_same_result_whichever_others_are_requested(
    simulated_lineages, any_shape
):
    cells = simulated_lineages
    trajectory = cells.store.trajectory
    for lineages, batch in ((["B end"], 37), (["B end", "A end"], None)):
        result = trajectory.load_lineage_markers(
            trajectory.lineage_markers(
                cells.fate,
                features=cells.genes,
                method="any_shape",
                lineages=lineages,
                gene_batch_size=batch,
            )
        )
        assert result.lineages == tuple(lineages)
        for lineage in lineages:
            pd.testing.assert_frame_equal(
                result.table[result.table["lineage"] == lineage].reset_index(drop=True),
                any_shape[any_shape["lineage"] == lineage].reset_index(drop=True),
                rtol=1e-9,
            )


def test_the_settings_of_a_lineage_search_reach_its_test(simulated_lineages):
    cells = simulated_lineages
    trajectory = cells.store.trajectory
    result = trajectory.load_lineage_markers(
        trajectory.lineage_markers(
            cells.fate,
            features=cells.genes,
            method="any_shape",
            lineages=["A end"],
            min_cells=400,
            log_transform=True,
        )
    )
    expected = _changes_of_dense_values(cells, [0], min_cells=400, log_transform=True)

    assert 100 < (result.table["status"] == "not tested").sum() < 400
    for name in _STATISTICS:
        np.testing.assert_allclose(
            result.table[name],
            getattr(expected, name)[:, 0],
            rtol=1e-3 if name.startswith("p_value") else 1e-5,
            atol=1e-5 if name == "log2_fold_change" else 0.0,
            err_msg=name,
        )


# One order of cells


def test_genes_that_change_along_pseudotime_are_those_an_aggregation_finds(
    simulated_lineages, along_pseudotime
):
    cells = simulated_lineages
    trajectory = cells.store.trajectory
    # The search tests the genes of at least ten cells.
    tested = (cells.counts > 0).sum(axis=0) >= 10
    assert 0 < tested.sum() < len(tested)
    np.testing.assert_array_equal(along_pseudotime["status"] != "not tested", tested)
    assert along_pseudotime.loc[~tested, _STATISTICS[1:]].isna().all(axis=None)
    np.testing.assert_allclose(
        along_pseudotime["mean_expression"], cells.normalized.mean(axis=0), rtol=1e-6
    )

    # An aggregation of these genes tests them all, and says the same of them
    # with a window of a tenth of the 1,500 cells.
    found = trajectory.load_aggregation(
        trajectory.aggregation(
            cells.pseudotime,
            features=cells.store.features.snapshot(
                from_assay="RNA", feature_indexes=np.flatnonzero(tested)
            ),
            n_clusters="auto",
            window_size=150,
            chunk_size=50,
            min_exp=0.0,
        )
    ).table
    searched = along_pseudotime[tested].reset_index(drop=True)
    pd.testing.assert_frame_equal(searched, found[searched.columns], rtol=1e-9)
    status = cells.by_kind(along_pseudotime["status"])
    for kind in KINDS.keys() - {"steady", "rare"}:
        assert (status[kind] == "changes").mean() >= 0.9, kind
    assert (status["steady"] == "changes").mean() <= 0.02
    assert set(status["rare"]) == {"not tested"}


def test_genes_that_peak_midway_are_found_among_few_cells(tmp_path):
    # A mean over 200 of the 250 cells would level their peaks.
    cells = simulate_lineages(tmp_path, n_cells=250)
    trajectory = cells.store.trajectory

    found = trajectory.load_markers(
        trajectory.markers(cells.pseudotime, features=cells.genes, method="any_shape")
    ).table

    status = cells.by_kind(found["status"])
    assert (status["wave"] == "changes").mean() >= 0.9
    assert (status["steady"] == "changes").mean() <= 0.02


def test_a_gene_seen_in_exactly_the_fewest_cells_is_tested(simulated_lineages):
    cells = simulated_lineages
    seen = (cells.counts > 0).sum(axis=0)
    fewest = int(np.sort(seen)[len(seen) // 2])

    markers = cells.store.trajectory.load_markers(
        cells.store.trajectory.markers(
            cells.pseudotime,
            features=cells.genes,
            method="any_shape",
            min_cells=fewest,
        )
    ).table

    np.testing.assert_array_equal(markers["status"] != "not tested", seen >= fewest)


@pytest.mark.parametrize("lineages", [False, True], ids=["one order", "lineages"])
def test_each_method_keeps_its_own_result(simulated_lineages, lineages):
    cells = simulated_lineages
    trajectory = cells.store.trajectory
    search, load, source = (
        (trajectory.lineage_markers, trajectory.load_lineage_markers, cells.fate)
        if lineages
        else (trajectory.markers, trajectory.load_markers, cells.pseudotime)
    )
    shape = search(source, features=cells.genes, method="any_shape")
    correlation = search(source, features=cells.genes)

    assert shape != correlation
    # The correlation is the default, whose record says nothing of the
    # settings of the other test, as before there was one.
    assert search(source, features=cells.genes, method="correlation") == correlation
    assert search(source, features=cells.genes, method="any_shape") == shape
    recorded = cells.store.artifacts.inspect(correlation).parameters
    assert not {"n_bins", "window_size", "smoothing"} & recorded.keys()
    assert load(shape).method == "any_shape"
    assert load(correlation).method == "correlation"
    assert "r_value" in load(correlation).table and "r_value" not in load(shape).table
    assert "r_value" not in artifact_group(cells.store.zw, shape)

    fresh = search(
        source, features=cells.genes, method="any_shape", invalidate_cache=True
    )
    assert fresh != shape
    pd.testing.assert_frame_equal(load(fresh).table, load(shape).table)


# What the searches refuse


@pytest.mark.slow
@pytest.mark.parametrize(
    "search", ["pseudotime", "every lineage", "one lineage", "auto", "ten modules"]
)
def test_a_search_runs_within_the_budget_that_its_refusals_name(
    request, monkeypatch, search
):
    # No gene changes clearly enough among the few cells of many ends for
    # modules of its own.
    cells = request.getfixturevalue(
        "simulated_lineages" if search == "auto" else "many_ends"
    )
    store = cells.store
    settings = {"features": cells.genes, "invalidate_cache": True}

    def run(budget: int):
        resources = ResourceBudget(budget, 1)
        monkeypatch.setattr(store, "memoryBytes", budget)
        monkeypatch.setattr(store, "resources", resources)
        monkeypatch.setattr(store.RNA, "resources", resources)
        if search == "pseudotime":
            return store.trajectory.markers(
                cells.pseudotime, method="any_shape", **settings
            )
        if search == "auto":
            return store.trajectory.lineage_aggregation(
                cells.fate, n_clusters="auto", **settings
            )
        if search == "ten modules":
            return store.trajectory.lineage_aggregation(
                cells.fate, n_clusters=10, n_bins=10, **settings
            )
        lineages = ["end 1"] if search == "one lineage" else None
        return store.trajectory.lineage_markers(
            cells.fate, lineages=lineages, method="any_shape", **settings
        )

    # Each refusal names a budget that runs the search, or at which a later
    # step refuses and names more, before the search saves anything.
    saved = len(store.artifacts.list(from_assay="RNA"))
    refusals, _ = climb_refusals(run, at_needs=True)
    assert len(store.artifacts.list(from_assay="RNA")) == saved + 1
    if search != "ten modules":
        assert any(
            refusal.item.startswith("what the test holds") for refusal in refusals
        )

    # At the least budget the genes are read one by one. More memory is filled
    # with more genes at once, which have to fit with what the test holds of
    # each.
    for share in (1.1, 1.25, 1.5):
        budget = int(refusals[-1].needed_bytes * share)
        held = traced_charge(lambda _ledger, budget=budget: run(budget)).held
        assert held_within_charge(held, budget), (share, held, budget)


def test_the_searches_reserve_every_array_that_stays_beside_the_genes_read(
    simulated_lineages, monkeypatch
):
    cells = simulated_lineages
    trajectory = cells.store.trajectory
    assay_type = type(cells.store.RNA)
    read = assay_type.iter_normed_feature_wise
    reserved: list[int] = []

    def recorded(self, *args, **options):
        reserved.append(options["resident_bytes"])
        return read(self, *args, **options)

    monkeypatch.setattr(assay_type, "iter_normed_feature_wise", recorded)
    settings = {
        "features": cells.genes,
        "method": "any_shape",
        "invalidate_cache": True,
    }
    trajectory.markers(cells.pseudotime, **settings)
    trajectory.lineage_markers(cells.fate, lineages=[LINEAGES[0]], **settings)
    one_order, one_lineage = reserved

    n_cells, n_genes = cells.counts.shape
    n_ends = len(LINEAGES)
    scored = trajectory.load_pseudotime(cells.pseudotime)
    fate = trajectory.load_fate(cells.fate)
    names = np.asarray(cells.store.RNA.feats.fetch_all("names")).astype(str)
    # Along one order: the gene's positions, the loaded pseudotime, the cells
    # and their pseudotime and order, each profile with its gene, and what
    # the test holds.
    assert one_order >= (
        8 * n_genes
        + (scored.values.nbytes + scored.valid.nbytes + scored.component.nbytes)
        + 3 * 8 * n_cells
        + n_genes * (8 * 50 + 8 + 1)
        + profile_noise_bytes(
            n_genes, n_cells, min(200, n_cells // 10), 50, cells.store.nthreads
        )
    )
    # Along one lineage: the loaded fate map, the cells and their pseudotime,
    # their probability of the lineage and of every one, the genes' names,
    # and what the test holds.
    assert one_lineage >= (
        fate.values.nbytes
        + fate.valid.nbytes
        + 8 * n_cells * (2 + 1 + n_ends)
        + names.nbytes
        + lineage_noise_bytes(n_genes, n_cells, n_ends, 1, 50)
    )


@pytest.mark.parametrize("method", ["any", "Correlation", None])
def test_an_unknown_method_is_refused_before_anything_is_read(
    simulated_lineages, method
):
    trajectory = simulated_lineages.store.trajectory
    message = "method must be 'correlation' or 'any_shape', got "
    with pytest.raises(ValueError, match=message):
        trajectory.markers("pseudotime", features="genes", method=method)
    with pytest.raises(ValueError, match=message):
        trajectory.lineage_markers("fate", features="genes", method=method)


def test_cells_too_few_for_a_profile_are_refused(simulated_lineages, monkeypatch):
    cells = simulated_lineages
    store = cells.store
    scored = type(store)._pseudotime_feature_cells

    def first(n_cells: int) -> None:
        def narrowed(self, *args, **options):
            axes = scored(self, *args, **options)
            return replace(
                axes,
                cell_indices=axes.cell_indices[:n_cells],
                ordering=axes.ordering[:n_cells],
            )

        monkeypatch.setattr(type(store), "_pseudotime_feature_cells", narrowed)

    settings = {"features": cells.genes, "method": "any_shape", "min_cells": 1}
    first(2)
    with pytest.raises(
        ValueError,
        match="method='any_shape' needs at least 3 scored cells; the pseudotime "
        "scores 2",
    ):
        store.trajectory.markers(cells.pseudotime, **settings)
    first(3)
    markers = store.trajectory.markers(cells.pseudotime, **settings)
    assert store.trajectory.load_markers(markers).method == "any_shape"
