"""Modules whose number is found, and the table of how each gene changes, on cells whose genes are known."""

import numpy as np
import pandas as pd
import pytest

from tests.simulated_lineages import KINDS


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
