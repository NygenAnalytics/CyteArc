"""Clone summaries of clones given as labels, without a store.

Clone sizes whose diversity iNEXT 3.0.2 computed, pairs of groups whose
overlap ``overlap_reference`` computes set by set, and expansion counted by
hand check the summaries; the synthetic truth checks that each equals the
store's summary of the same clonotypes.
"""

import warnings

import numpy as np
import pandas as pd
import pytest

from cytearc import DiagnosticWarning
from cytearc.clones import (
    compute_diversity,
    compute_expansion,
    compute_overlap,
    compute_rarefaction,
)
from cytearc.readers import read_receptors
from cytearc.repertoire import compute_clonotypes
from tests.clone_helpers import every_cell, overlap_reference, write_truth_store
from tests.clone_truth import (
    SAMPLES,
    clone_truth,
    receptor_truth,
    write_cellranger_contigs,
)

# Clone sizes whose diversity iNEXT 3.0.2 computed, as tests/test_clones_diversity.py
# records.
A = [10, 5, 5, 3, 2, 2, 1, 1, 1, 1, 1, 1]
B = [50, 20, 4, 2, 2, 1, 1, 1, 1]


def _labels(
    sizes: dict[str, list[int]], shared: bool = False
) -> tuple[pd.Series, pd.Series]:
    """Each cell's clone and group, for clones of these sizes in each group.

    Clones of different groups are different clones unless ``shared``, which
    names the k-th clone of every group alike. Two cells without a clone
    follow.
    """
    cells, clones, groups = [], [], []
    for group, group_sizes in sizes.items():
        for rank, size in enumerate(group_sizes):
            clone = f"clone_{rank}" if shared else f"{group}_clone_{rank}"
            for cell in range(size):
                cells.append(f"{group}_{rank}_{cell}")
                clones.append(clone)
                groups.append(group)
    cells += ["none_0", "none_1"]
    clones += [None, None]
    groups += ["a", "b"]
    index = pd.Index(cells, name="ids")
    return pd.Series(clones, index=index, name="clone"), pd.Series(
        groups, index=index, name="sample"
    )


def test_diversity_matches_inext_for_each_group() -> None:
    clones, groups = _labels({"a": A, "b": B})
    diversity = compute_diversity(clones, groups)
    assert diversity.size == 66
    assert diversity.coverage == pytest.approx(0.909807035796235, rel=1e-11, abs=0)
    assert diversity.indices[["n_cells", "n_clones"]].values.tolist() == [
        [33, 12],
        [82, 9],
    ]
    a, b = diversity.hill.iloc[:3], diversity.hill.iloc[3:]
    np.testing.assert_allclose(
        a["observed"], [12, 8.39095516943926, 6.29479768786127], rtol=1e-12
    )
    np.testing.assert_allclose(
        b["estimated"],
        [12.9512195121951, 3.56798065100181, 2.33380182712578],
        rtol=1e-10,
    )
    np.testing.assert_allclose(
        a["at_size"], [16.3078174812882, 10.030943287946, 6.86254430878299], rtol=1e-11
    )
    assert diversity.group_keys.to_dict("index") == {
        "a": {"sample": "a"},
        "b": {"sample": "b"},
    }
    assert diversity.diagnostics == {
        "cellsWithoutClone": 2,
        "cellsWithoutGroup": 0,
        "groups": 2,
    }
    assert diversity.clones is None and diversity.group_by == ("sample",)
    standardized = compute_diversity(clones, groups, size=23, coverage=0.9).hill
    np.testing.assert_allclose(
        standardized.iloc[:3]["at_coverage"],
        [15.8272727272727, 9.85088615975206, 6.81211855586043],
        rtol=1e-10,
    )


def test_rarefaction_reaches_the_observed_hill_numbers_at_each_groups_size() -> None:
    clones, groups = _labels({"a": A, "b": B})
    curves = compute_rarefaction(clones, groups, sizes=[33, 82]).curves
    observed = curves[curves["method"] == "observed"]
    # Each group's observed point is its own size, iNEXT's observed numbers.
    assert observed[["group", "size"]].values.tolist() == [
        ["a", 33],
        ["a", 33],
        ["a", 33],
        ["b", 82],
        ["b", 82],
        ["b", 82],
    ]
    np.testing.assert_allclose(
        observed.loc[observed["group"] == "a", "diversity"],
        [12, 8.39095516943926, 6.29479768786127],
        rtol=1e-12,
    )
    one = compute_rarefaction(clones, orders=[0], knots=4)
    assert one.orders == (0,)
    assert one.group_keys.index.tolist() == ["all cells"]


def test_overlap_matches_the_set_by_set_indices() -> None:
    # Groups a and b share their first two clones, c none of them.
    clones, groups = _labels({"a": [4, 3, 1], "b": [2, 5], "c": [1]}, shared=True)
    clones.loc[clones.index.str.startswith("c_")] = "clone_c"
    overlap = compute_overlap(clones, groups)
    counts = {
        group: clones[groups == group].dropna().value_counts().to_dict()
        for group in ("a", "b", "c")
    }
    assert overlap.group_sizes[["group", "n_cells", "n_clones"]].values.tolist() == [
        ["a", 8, 3],
        ["b", 7, 2],
        ["c", 1, 1],
    ]
    for _row, pair in overlap.pairs.iterrows():
        expected = overlap_reference(counts[pair["group_1"]], counts[pair["group_2"]])
        for name, value in expected.items():
            assert pair[name] == pytest.approx(value, rel=1e-12), name
    assert overlap.pairs[["group_1", "group_2"]].values.tolist() == [
        ["a", "b"],
        ["a", "c"],
        ["b", "c"],
    ]


def test_strata_keep_groups_apart() -> None:
    clones, groups = _labels({"a": [4, 3], "b": [2, 5], "c": [1]}, shared=True)
    kinds = pd.Series(
        np.where(groups == "c", "BCR", "TCR"), index=groups.index, name="receptor_type"
    )
    labels = pd.concat([groups, kinds], axis=1)
    overlap = compute_overlap(clones, labels, strata="receptor_type")
    # Only a and b are of one stratum.
    assert overlap.pairs[["group_1", "group_2"]].values.tolist() == [
        ["a, TCR", "b, TCR"]
    ]
    with pytest.raises(ValueError, match="No two groups share their labels in"):
        compute_overlap(clones, labels, strata=["sample"])
    with pytest.raises(ValueError, match="strata names \\['donor'\\]"):
        compute_overlap(clones, labels, strata="donor")
    with pytest.raises(TypeError, match="strata must be"):
        compute_overlap(clones, labels, strata=3)


def test_expansion_places_each_cell_by_its_clones_size_in_its_group() -> None:
    clones = pd.Series(
        ["X", "X", "X", "Y", "X", "X", *["Z"] * 6, None],
        index=[f"c{k}" for k in range(13)],
        name="clone",
    )
    samples = pd.Series(["s1"] * 4 + ["s2"] * 9, index=clones.index, name="sample")
    expansion = compute_expansion(clones, samples)
    # X holds 3 cells in s1 and 2 in s2, Y one in s1 and Z six in s2.
    assert expansion.cells["group_clone_size"].tolist() == [
        3,
        3,
        3,
        1,
        2,
        2,
        *[6] * 6,
        0,
    ]
    assert expansion.cells["category"].astype(object).tolist()[:6] == [
        "3 to 5 cells",
        "3 to 5 cells",
        "3 to 5 cells",
        "1 cell",
        "2 cells",
        "2 cells",
    ]
    assert pd.isna(expansion.cells.loc["c12", "category"])
    categories = expansion.categories.set_index(["group", "category"])
    assert categories.loc[("s1", "3 to 5 cells"), "n_cells"] == 3
    assert categories.loc[("s1", "3 to 5 cells"), "n_clones"] == 1
    assert categories.loc[("s2", "6 to 20 cells"), "n_cells"] == 6
    assert categories.loc[("s2", "6 to 20 cells"), "fraction"] == pytest.approx(6 / 8)
    # Every clone of a group ranks among its ten largest.
    windows = expansion.rank_windows.set_index(["group", "window"])["n_cells"]
    assert windows.groupby(level="group").first().tolist() == [4, 8]
    assert windows.groupby(level="group").sum().tolist() == [4, 8]
    every = compute_expansion(clones, breakpoints=(1, 5)).cells
    assert every["group_clone_size"].tolist()[:6] == [5, 5, 5, 1, 5, 5]
    frequencies = compute_expansion(
        clones, samples, frequency_breakpoints=(0.5, 1)
    ).cells
    assert frequencies["category"].astype(object).tolist()[:4] == [
        "0.5 to 1",
        "0.5 to 1",
        "0.5 to 1",
        "0 to 0.5",
    ]


def test_clones_and_groups_are_checked() -> None:
    clones, groups = _labels({"a": [2, 1]})
    with pytest.raises(TypeError, match="clones must be a pandas Series"):
        compute_diversity(clones.to_numpy())
    with pytest.raises(ValueError, match="index of clones repeats a cell"):
        compute_diversity(pd.concat([clones, clones]))
    with pytest.raises(ValueError, match="groups needs a name"):
        compute_diversity(clones, groups.rename(None))
    with pytest.raises(ValueError, match="No cell has both a clone and a group"):
        compute_diversity(clones, groups.where(groups != "a"))
    with pytest.raises(ValueError, match="No cell has both a clone and a group"):
        compute_expansion(clones.where(clones.isna()))
    with pytest.raises(ValueError, match="at least two groups"):
        compute_overlap(clones, groups)
    with pytest.raises(ValueError, match="No cell has both a clone and a group"):
        compute_overlap(clones, groups.where(groups == "c"))
    with pytest.raises(TypeError, match="columns of groups must be named by text"):
        compute_diversity(clones, pd.DataFrame({0: groups}))
    with pytest.raises(ValueError, match="groups names a column twice"):
        compute_diversity(clones, pd.concat([groups, groups], axis=1))
    with pytest.raises(TypeError, match="groups must be a pandas Series"):
        compute_overlap(clones, None)
    with pytest.raises(ValueError, match="Pass breakpoints or frequency_breakpoints"):
        compute_expansion(clones, breakpoints=(1, 2), frequency_breakpoints=(0.5, 1))
    with pytest.raises(ValueError, match="size must be a positive integer"):
        compute_diversity(clones, size=0)
    with pytest.raises(ValueError, match="orders must hold distinct orders"):
        compute_rarefaction(clones, orders=[3])
    with pytest.raises(TypeError, match="sizes must be a sequence"):
        compute_rarefaction(clones, sizes=5)


def test_figures_refuse_summaries_computed_without_a_store(tmp_path) -> None:
    pytest.importorskip("matplotlib")
    from cytearc import plotting

    clones, groups = _labels({"a": A, "b": B})
    with pytest.raises(ValueError, match="computed without a store"):
        plotting.clonal_diversity(None, compute_diversity(clones, groups))
    with pytest.raises(ValueError, match="computed without a store"):
        plotting.clone_overlap(None, compute_overlap(clones, groups))


@pytest.fixture(scope="module")
def truth_clonotypes(tmp_path_factory):
    folder = tmp_path_factory.mktemp("summary_truth")
    truth = clone_truth()
    store = write_truth_store(folder / "store.zarr", truth)
    receptors = receptor_truth(truth, somatic_mutations=True)
    paths = [
        write_cellranger_contigs(
            receptors, folder / f"{sample}_{kind}.csv", sample=sample, receptor=kind
        )
        for sample in SAMPLES
        for kind in ("TCR", "BCR")
    ]
    prefixes = [f"{path.name.split('_')[0]}__" for path in paths]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DiagnosticWarning)
        ref = store.repertoire.import_receptors(
            paths, cell_selection=every_cell(store), barcode_prefix=prefixes
        )
        read = read_receptors(paths, list(truth.cell_ids), barcode_prefix=prefixes)
    clonotypes_ref = store.repertoire.clonotypes(ref, sequence="aa")
    clones = compute_clonotypes(read, sequence="aa").cells["clonotype"]
    # The store's summaries keep receptor types apart, as the last key column.
    labels = pd.concat(
        [
            pd.Series(truth.samples, index=truth.cell_ids, name="sample"),
            read.cells["receptor_type"].rename("receptor_type"),
        ],
        axis=1,
    )
    return store, clonotypes_ref, clones, labels


def _same(found, expected, names) -> None:
    for name in names:
        left, right = getattr(found, name), getattr(expected, name)
        if isinstance(left, pd.DataFrame):
            pd.testing.assert_frame_equal(left, right, obj=name)
        else:
            assert left == right, name


@pytest.mark.parametrize("grouped", [False, True])
def test_summaries_equal_the_stores_summaries_of_clonotypes(
    truth_clonotypes, grouped
) -> None:
    store, clonotypes_ref, clones, labels = truth_clonotypes
    group_by = "sample" if grouped else None
    groups = labels if grouped else labels[["receptor_type"]]
    _same(
        compute_expansion(clones, groups),
        store.clones.load_expansion(
            store.clones.expansion(clonotypes_ref, group_by=group_by)
        ),
        ("cells", "categories", "rank_windows", "group_keys", "labels", "diagnostics"),
    )
    _same(
        compute_diversity(clones, groups),
        store.clones.diversity(clonotypes_ref, group_by=group_by),
        ("indices", "hill", "group_keys", "size", "coverage", "diagnostics"),
    )
    _same(
        compute_rarefaction(clones, groups, knots=8),
        store.clones.rarefaction(clonotypes_ref, group_by=group_by, knots=8),
        ("curves", "group_keys", "orders", "diagnostics"),
    )
    if grouped:
        _same(
            compute_overlap(clones, groups, strata="receptor_type"),
            store.clones.overlap(clonotypes_ref, group_by=group_by),
            ("group_sizes", "pairs", "group_keys", "diagnostics"),
        )
