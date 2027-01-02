"""Genes read in blocks hold the Pearson residuals of the whole selection.

A gene's residuals take its share of the counts, so a block of genes needs the
shares of its own genes, in its own order. Each test reads genes in one block
and in several, through ``iter_normed_feature_wise`` or through a search or an
aggregation that calls it, and compares the results with the formula of Lause,
Berens and Kobak (2021) applied to the dense counts, or with the residuals that
scanpy computes. The memory tests trace what computing residuals holds.
"""

import json
import tracemalloc
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
import pandas as pd
import pytest
from scipy.stats import linregress, mannwhitneyu

from cytearc import ArtifactRef, DataStore
from cytearc.assay import RNAassay, norm_pearson_residuals
from cytearc.assay.normalization import PearsonResidualFit, normalize_rows
from cytearc.features.markers import find_markers_by_rank, find_markers_by_regression
from cytearc.storage.budget import ResourceBudget
from cytearc.storage.count_matrix import CountMatrixPolicy
from cytearc.storage.feature_selection import read_feature_selection_indices
from cytearc.storage.selections import read_stored_selection_indices
from cytearc.trajectory.artifacts import CHANGE_STATISTICS
from cytearc.trajectory.lineages import equal_mass_bin_operator
from tests.memory_helpers import held_within_charge, traced_reruns
from tests.storage_helpers import copy_store, open_store, write_count_store

_SCANPY_RESIDUALS = Path(__file__).with_name(
    "scanpy_pearson_residuals_1_12_4_golden.json"
)
_SILENT_CELL, _SILENT_GENE, _CLIPPED_GENE = 11, 7, 150
_CELLS = np.flatnonzero(np.arange(300) % 7 != 3)
_GENES = {
    "every": np.arange(400),
    "selected": np.array([2, 7, 40, 99, 100, 150, 151, 238, 300, 399]),
    "reordered": np.array([300, 7, 399, 2, 150, 238, 100, 40, 151, 99]),
}


def _published_residuals(
    counts: np.ndarray, genes: np.ndarray, *, renormalize_subset: bool = False
) -> np.ndarray:
    """Return the residuals of ``genes`` in the cells of ``counts``, for a theta of 100.

    A cell is expected to hold as many counts of a gene as the product of
    their totals over the total of all counts. The totals are over every gene,
    or with ``renormalize_subset`` over ``genes``.
    """
    picked = counts[:, genes]
    pool = picked if renormalize_subset else counts
    expected = np.outer(pool.sum(axis=1), picked.sum(axis=0)) / pool.sum()
    with np.errstate(divide="ignore", invalid="ignore"):
        residuals = (picked - expected) / np.sqrt(expected + expected**2 / 100)
    residuals[expected == 0] = 0
    limit = np.sqrt(len(counts))
    return np.clip(residuals, -limit, limit)


@pytest.fixture(scope="module")
def counts() -> np.ndarray:
    """Counts with a cell and a gene without any, and a gene whose residuals are clipped."""
    rng = np.random.default_rng(0)
    values = rng.poisson(rng.gamma(1.0, 1.0, size=400), size=(300, 400))
    values[:, _CLIPPED_GENE] = 0
    values[20, _CLIPPED_GENE] = 500
    values[_SILENT_CELL] = 0
    values[:, _SILENT_GENE] = 0
    return values


@pytest.fixture(scope="module")
def saved_counts(counts, tmp_path_factory) -> Path:
    """A store whose genes span four chunks, which one block reads together."""
    location = tmp_path_factory.mktemp("residual_blocks") / "counts.zarr"
    write_count_store(
        str(location),
        {"RNA": counts},
        "uint16",
        policy=CountMatrixPolicy(unitBytes=16384, chunkBytes=4096),
    )
    return location


@pytest.fixture
def rna(saved_counts) -> RNAassay:
    assay = open_store(saved_counts).RNA
    assert assay.rawData._backing.chunks[1] == 100
    assay.normMethod = norm_pearson_residuals
    return assay


@pytest.fixture
def block_widths(monkeypatch) -> list[int]:
    """The number of genes in each block that RNA assays have read."""
    widths: list[int] = []
    read = RNAassay.iter_normed_feature_wise

    def recorded(self, *args, **kwargs):
        for block in read(self, *args, **kwargs):
            labels = block.columns if isinstance(block, pd.DataFrame) else block[1]
            widths.append(len(labels))
            yield block

    monkeypatch.setattr(RNAassay, "iter_normed_feature_wise", recorded)
    return widths


@pytest.mark.parametrize("renormalize_subset", [False, True])
@pytest.mark.parametrize(
    ("genes", "batch_size", "blocks"),
    [
        ("every", None, 1),
        ("every", 150, 3),
        ("every", 30, 14),
        ("selected", None, 1),
        ("selected", 4, 3),
        ("selected", 1, 10),
        ("reordered", None, 1),
        ("reordered", 4, 3),
        ("reordered", 1, 10),
    ],
)
def test_every_block_holds_the_residuals_of_its_own_genes(
    rna, counts, block_widths, genes, batch_size, blocks, renormalize_subset
) -> None:
    selected = _GENES[genes]
    frames = list(
        rna.iter_normed_feature_wise(
            _CELLS, selected, batch_size, None, renormalize_subset=renormalize_subset
        )
    )
    assert len(block_widths) == blocks
    values = pd.concat(frames, axis=1)
    assert sorted(values.columns) == sorted(selected)
    expected = _published_residuals(
        counts[_CELLS], selected, renormalize_subset=renormalize_subset
    )
    np.testing.assert_allclose(values[selected], expected, rtol=1e-10, atol=1e-12)
    # The counts reach the two special cases of the formula.
    assert np.abs(expected).max() == np.sqrt(len(_CELLS))
    assert (values[_SILENT_GENE] == 0).all()
    assert (values.to_numpy()[_CELLS == _SILENT_CELL] == 0).all()


@pytest.mark.parametrize("renormalize_subset", [False, True])
def test_a_memory_budget_that_splits_the_genes_keeps_their_residuals(
    rna, counts, block_widths, monkeypatch, renormalize_subset
) -> None:
    monkeypatch.setattr(rna, "resources", ResourceBudget(700_000, 1))
    values = pd.concat(
        rna.iter_normed_feature_wise(
            _CELLS, _GENES["every"], None, None, renormalize_subset=renormalize_subset
        ),
        axis=1,
    )
    assert len(block_widths) > 2
    expected = _published_residuals(
        counts[_CELLS], _GENES["every"], renormalize_subset=renormalize_subset
    )
    np.testing.assert_allclose(
        values[_GENES["every"]], expected, rtol=1e-10, atol=1e-12
    )


def test_selections_of_normalized_genes_and_cells_keep_their_residuals(
    rna, counts
) -> None:
    genes = _GENES["reordered"]
    normalized = rna.normed(_CELLS, genes)
    expected = _published_residuals(counts[_CELLS], genes)
    for columns in (slice(None, None, -1), [6, 0, 4], [3], []):
        for rows in (slice(None), slice(40, 41), [200, 8, 30]):
            np.testing.assert_allclose(
                normalized[rows][:, columns].compute(),
                expected[rows][:, columns],
                rtol=1e-10,
                atol=1e-12,
            )
    # Scores of cells average some of the normalized genes.
    for columns in ([6, 0, 4], [3]):
        np.testing.assert_allclose(
            normalized[:, columns].mean(axis=1).compute(),
            expected[:, columns].mean(axis=1),
            rtol=1e-10,
            atol=1e-12,
        )


def test_the_residuals_of_one_cell_are_zero_in_every_block(rna) -> None:
    # One cell holds all the counts of its genes, which is what it is expected
    # to hold.
    for batch_size in (None, 4):
        for block in rna.iter_normed_feature_wise(
            np.array([20]), _GENES["selected"], batch_size, None
        ):
            np.testing.assert_allclose(block, np.zeros(block.shape), atol=1e-12)


def _most_held(call: Callable[[], object]) -> int:
    """Return the bytes that ``call`` held at its peak."""

    def held() -> int:
        before, _ = tracemalloc.get_traced_memory()
        call()
        _, peak = tracemalloc.get_traced_memory()
        return peak - before

    return min(traced_reruns(held, runs=2))


def test_blocks_of_residuals_hold_no_more_than_the_budget_that_splits_the_genes(
    tmp_path, block_widths
) -> None:
    rng = np.random.default_rng(4)
    counts = rng.poisson(rng.gamma(1.0, 1.0, size=800), size=(500, 800))
    # A stored chunk holds every cell, so the residuals of a block of genes
    # are computed at once.
    write_count_store(
        str(tmp_path / "counts.zarr"),
        {"RNA": counts},
        "uint16",
        policy=CountMatrixPolicy(unitBytes=800_000, chunkBytes=100_000),
    )
    assay = open_store(tmp_path / "counts.zarr").RNA
    assert assay.rawData._backing.chunks == (500, 100)
    assay.normMethod = norm_pearson_residuals
    budget = 4 * 1024**2
    assay.resources = ResourceBudget(budget, 1)

    def read_every_block() -> None:
        block_widths.clear()
        for block, _ in assay.iter_normed_feature_wise(
            np.arange(500), np.arange(800), None, None, as_dataframe=False
        ):
            del block

    held = _most_held(read_every_block)

    assert len(block_widths) > 1
    assert held_within_charge(held, budget)


def test_residuals_of_dense_rows_hold_what_mapping_and_doublet_scoring_charge() -> None:
    counts = np.random.default_rng(5).poisson(1.0, size=(400, 500)).astype(np.uint16)
    totals = counts.sum(axis=1, dtype=np.float64)
    fit = norm_pearson_residuals.fit(counts, totals)

    held = _most_held(lambda: normalize_rows(fit, counts, totals, source="The test"))

    assert held >= counts.size * 8
    assert held_within_charge(held, fit.held_values * counts.size * 8)


@pytest.mark.parametrize("shape", [(3, 5), (3, 3), (4, 4), (2, 4)])
def test_residuals_refuse_shares_or_totals_of_other_genes_or_cells(shape) -> None:
    fit = PearsonResidualFit(np.full(4, 0.25), theta=100.0, clip=2.0)
    with pytest.raises(ValueError, match="cannot reshape array of size"):
        fit.apply(np.ones(shape, dtype=np.uint16), np.full(3, 4.0))


@pytest.mark.parametrize("renormalize_subset", [False, True])
def test_rank_markers_from_several_blocks_rank_the_residuals(
    rna, counts, block_widths, monkeypatch, renormalize_subset
) -> None:
    groups = np.arange(len(_CELLS)) % 3
    genes = np.random.default_rng(1).permutation(400)
    found = [
        find_markers_by_rank(
            rna, groups, _CELLS, genes, renormalize_subset=renormalize_subset
        )
    ]
    assert block_widths == [400]
    monkeypatch.setattr(rna, "resources", ResourceBudget(1_200_000, 1))
    found.append(
        find_markers_by_rank(
            rna, groups, _CELLS, genes, renormalize_subset=renormalize_subset
        )
    )
    assert len(block_widths) > 3

    residuals = _published_residuals(
        counts[_CELLS], np.arange(400), renormalize_subset=renormalize_subset
    )
    names = np.array([f"RNA{gene}" for gene in range(400)])
    for group in range(3):
        inside, outside = residuals[groups == group], residuals[groups != group]
        expected = mannwhitneyu(inside, outside, method="asymptotic")
        # SciPy has no p-value for a gene without counts, which is tied in
        # every cell, so nothing tells the groups apart.
        p_values = np.nan_to_num(expected.pvalue, nan=1.0)
        for result in found:
            table = result.table(group, names).set_index("feature_index")
            table = table.loc[np.arange(400)]
            np.testing.assert_allclose(table["p_value"], p_values, rtol=1e-8)
            np.testing.assert_allclose(
                table["auc"], expected.statistic / (len(inside) * len(outside))
            )
            np.testing.assert_allclose(
                table["mean"], inside.mean(axis=0), rtol=1e-9, atol=1e-12
            )
            np.testing.assert_allclose(
                table["mean_rest"], outside.mean(axis=0), rtol=1e-9, atol=1e-12
            )


@pytest.mark.parametrize("renormalize_subset", [False, True])
@pytest.mark.parametrize("genes", ["selected", "reordered"])
def test_regression_markers_from_several_blocks_correlate_the_residuals(
    rna, counts, genes, renormalize_subset
) -> None:
    selected = _GENES[genes]
    regressor = np.random.default_rng(2).normal(size=len(_CELLS))
    residuals = _published_residuals(
        counts[_CELLS], selected, renormalize_subset=renormalize_subset
    )
    tested = selected != _SILENT_GENE
    expected = [linregress(regressor, values) for values in residuals.T[tested]]
    for batch_size in (None, 4, 1):
        table = find_markers_by_regression(
            rna,
            _CELLS,
            selected,
            regressor,
            min_cells=1,
            batch_size=batch_size,
            renormalize_subset=renormalize_subset,
        ).loc[selected[tested]]
        np.testing.assert_allclose(
            table["r_value"], [result.rvalue for result in expected], rtol=1e-9
        )
        np.testing.assert_allclose(
            table["p_value"], [result.pvalue for result in expected], rtol=1e-8
        )


@pytest.mark.parametrize("renormalize_subset", [False, True])
@pytest.mark.parametrize("batch_size", [None, 33])
def test_blocks_of_genes_match_scanpy(
    datastore_zarr_root, block_widths, batch_size, renormalize_subset
) -> None:
    golden = json.loads(_SCANPY_RESIDUALS.read_text())
    assay = open_store(datastore_zarr_root, zarr_mode="r").RNA
    assay.normMethod = norm_pearson_residuals
    cells = np.flatnonzero(assay.cells.fetch_all("I"))
    assert len(cells) == golden["provenance"]["nCells"]
    genes = np.random.default_rng(3).permutation(golden["genes"])
    values = pd.concat(
        assay.iter_normed_feature_wise(
            cells, genes, batch_size, None, renormalize_subset=renormalize_subset
        ),
        axis=1,
    )
    assert len(block_widths) == (1 if batch_size is None else 7)
    # scanpy over every gene, or over the selected genes alone, to the 9
    # significant digits that the file keeps.
    expected = golden["selection" if renormalize_subset else "everyGene"]
    np.testing.assert_allclose(
        values[golden["genes"]].to_numpy()[golden["cells"]],
        expected,
        rtol=1e-8,
        atol=1e-7,
    )


class _Lineages(NamedTuple):
    """PBMCs normalized to Pearson residuals, with trajectories through them.

    The arrays describe the cells that have a pseudotime and fates.
    """

    store: DataStore
    features: ArtifactRef
    genes: np.ndarray
    pseudotime: ArtifactRef
    fate: ArtifactRef
    counts: np.ndarray
    ordering: np.ndarray
    weights: np.ndarray
    in_sink: np.ndarray

    def saved(self, call: Callable[[int | None], ArtifactRef]) -> Iterator[Any]:
        """Yield what ``call`` saves from one block of genes and from several."""
        for genes_per_block in (None, 37, 11):
            yield self.store.artifacts.load(call(genes_per_block))


@pytest.fixture(scope="module")
def lineages(clustered_store, tmp_path_factory) -> _Lineages:
    location, refs = clustered_store
    store = copy_store(location, tmp_path_factory.mktemp("residual_lineages"))
    sinks = [2, 3, 4]
    pseudotime = store.trajectory.pseudotime(
        refs["graph"], source_sink=refs["leiden"], sources=[1], sinks=[2]
    )
    fate = store.trajectory.fate(pseudotime, refs["leiden"], sinks=sinks)
    store.RNA.normMethod = norm_pearson_residuals
    fates = store.trajectory.load_fate(fate)
    cells = read_stored_selection_indices(
        store.zw,
        fates.cell_selection,
        kind="cell_selection",
        scope="datastore",
        assay=None,
        table_path="cellData",
    )
    clusters = np.asarray(store.artifacts.load_values(refs["leiden"]).values)
    return _Lineages(
        store=store,
        features=refs["hvgs"],
        genes=read_feature_selection_indices(store.zw, "RNA", refs["hvgs"]),
        pseudotime=pseudotime,
        fate=fate,
        counts=np.asarray(store.RNA.rawData[cells[fates.valid]].compute()),
        ordering=store.trajectory.load_pseudotime(pseudotime).values[fates.valid],
        weights=np.asarray(fates.values[fates.valid], dtype=np.float64),
        in_sink=np.isin(clusters[fates.valid], sinks),
    )


def _correlations(
    values: np.ndarray, regressors: np.ndarray, weights: np.ndarray
) -> np.ndarray:
    """Correlate each gene with each regressor, by the regressor's weights.

    A gene whose positive values carry less than one cell of weight is not
    tested.
    """
    found = np.empty((values.shape[1], regressors.shape[1]))
    for column, (regressor, weight) in enumerate(
        zip(regressors.T, weights.T, strict=True)
    ):
        covariance = np.cov(values.T, regressor, aweights=weight)
        deviations = np.sqrt(np.diag(covariance))
        found[:, column] = (covariance[-1] / (deviations * deviations[-1]))[:-1]
    found[(values > 0).T @ weights < 1] = np.nan
    return found


@pytest.mark.slow
@pytest.mark.parametrize("renormalize_subset", [False, True])
def test_trajectory_searches_correlate_the_residuals_of_every_block(
    lineages, renormalize_subset
) -> None:
    trajectory, genes = lineages.store.trajectory, lineages.genes
    options: dict[str, Any] = {
        "features": lineages.features,
        "min_cells": 1,
        "invalidate_cache": True,
        "renormalize_subset": renormalize_subset,
    }
    residuals = _published_residuals(
        lineages.counts, genes, renormalize_subset=renormalize_subset
    )
    ordering = lineages.ordering[:, np.newaxis]

    expected = _correlations(residuals, ordering, np.ones_like(ordering))
    for saved in lineages.saved(
        lambda size: trajectory.markers(
            lineages.pseudotime, gene_batch_size=size, **options
        )
    ):
        np.testing.assert_allclose(saved["r_value"][:][genes], expected[:, 0], 1e-8)

    expected = _correlations(
        residuals, np.repeat(ordering, 3, axis=1), lineages.weights
    )
    for saved in lineages.saved(
        lambda size: trajectory.lineage_markers(
            lineages.fate, gene_batch_size=size, **options
        )
    ):
        np.testing.assert_allclose(saved["r_value"][:][genes], expected, 1e-8)

    # The driver search reads, and so normalizes, only the cells outside the
    # sinks.
    outside = ~lineages.in_sink
    assert 0 < outside.sum() < len(outside)
    fates = lineages.weights[outside]
    expected = _correlations(
        _published_residuals(
            lineages.counts[outside], genes, renormalize_subset=renormalize_subset
        ),
        fates,
        np.ones_like(fates),
    )
    for saved in lineages.saved(
        lambda size: trajectory.drivers(lineages.fate, gene_batch_size=size, **options)
    ):
        np.testing.assert_allclose(saved["r_value"][:][genes], expected, 1e-8)


@pytest.mark.slow
@pytest.mark.parametrize("renormalize_subset", [False, True])
def test_changes_of_any_shape_are_the_same_from_every_block(
    lineages, renormalize_subset
) -> None:
    trajectory, genes = lineages.store.trajectory, lineages.genes
    options: dict[str, Any] = {
        "features": lineages.features,
        "method": "any_shape",
        "invalidate_cache": True,
        "renormalize_subset": renormalize_subset,
    }
    residuals = _published_residuals(
        lineages.counts, genes, renormalize_subset=renormalize_subset
    )
    fates = lineages.weights

    along_pseudotime = lineages.saved(
        lambda size: trajectory.markers(
            lineages.pseudotime, gene_batch_size=size, **options
        )
    )
    along_lineages = lineages.saved(
        lambda size: trajectory.lineage_markers(
            lineages.fate, gene_batch_size=size, **options
        )
    )
    for searches, means in (
        (along_pseudotime, residuals.mean(axis=0)),
        (along_lineages, residuals.T @ fates / fates.sum(axis=0)),
    ):
        one_block, *several = [
            {name: saved[name][:][genes] for name in CHANGE_STATISTICS}
            for saved in searches
        ]
        np.testing.assert_allclose(one_block["mean_expression"], means, 1e-8, 1e-12)
        assert np.isfinite(one_block["p_value"]).sum() > 20
        for found in several:
            for name, values in one_block.items():
                np.testing.assert_allclose(
                    found[name], values, 1e-8, 1e-12, err_msg=name
                )


@pytest.mark.slow
@pytest.mark.parametrize("renormalize_subset", [False, True])
def test_trajectory_profiles_average_the_residuals_of_every_block(
    lineages, renormalize_subset
) -> None:
    trajectory, genes = lineages.store.trajectory, lineages.genes
    options: dict[str, Any] = {
        "features": lineages.features,
        "min_exp": 0.0,
        "z_scale": False,
        "n_neighbors": 5,
        "n_clusters": 4,
        "invalidate_cache": True,
        "renormalize_subset": renormalize_subset,
    }
    residuals = _published_residuals(
        lineages.counts, genes, renormalize_subset=renormalize_subset
    )

    bins = np.array_split(np.argsort(lineages.ordering, kind="stable"), 10)
    expected = np.stack([residuals[cells].mean(axis=0) for cells in bins], axis=1)
    for saved in lineages.saved(
        lambda size: trajectory.aggregation(
            lineages.pseudotime,
            smoothen=False,
            chunk_size=10,
            batch_size=size,
            **options,
        )
    ):
        kept = saved["valid_features"][:]
        assert kept.sum() > 20
        np.testing.assert_allclose(saved["data"][:][kept], expected[kept], 1e-8, 1e-12)

    operator, _, _ = equal_mass_bin_operator(lineages.ordering, lineages.weights, 8)
    expected = (operator @ residuals).reshape(3, 8, -1).transpose(2, 0, 1)
    for saved in lineages.saved(
        lambda size: trajectory.lineage_aggregation(
            lineages.fate, n_bins=8, smoothing=0.0, batch_size=size, **options
        )
    ):
        kept = saved["valid_features"][:]
        assert kept.sum() > 20
        np.testing.assert_allclose(saved["data"][:][kept], expected[kept], 1e-8, 1e-12)
