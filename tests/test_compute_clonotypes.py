"""Clonotypes of receptors given as a table, without a store.

The hand-written clonal rows of ``tests/clone_helpers.py`` pin the clonotypes
that their chains give; the synthetic truth, whose clones share their chains,
checks the partition, also of B cell clones whose later cells carry somatic
mutations; and tables of other encodings, orders and value sets check that
the codes of the slot columns never change the clonotypes.
"""

import warnings

import numpy as np
import pandas as pd
import pytest

from cytearc import DiagnosticWarning
from cytearc.readers import read_receptors
from cytearc.utils.memory_budget import MemoryBudgetError
from cytearc.repertoire import SLOTS, Clonotypes, compute_clonotypes
from cytearc.repertoire.receptors import slot_codes
from tests.clone_helpers import (
    CELLRANGER_HEADER,
    CLONAL_ROWS,
    N_RECEPTOR_CELLS,
    every_cell,
    write_lines,
    write_truth_store,
)
from tests.memory_helpers import climb_refusals, headroom_budget
from tests.clone_truth import (
    SAMPLES,
    clone_truth,
    receptor_truth,
    write_cellranger_contigs,
)

CELL_IDS = [f"cell{index}" for index in range(N_RECEPTOR_CELLS)]
TRUTH = clone_truth()


@pytest.fixture
def clonal(tmp_path) -> pd.DataFrame:
    """The table of cells of the clonal rows."""
    path = write_lines(tmp_path, "clonal.csv", CELLRANGER_HEADER, CLONAL_ROWS)
    return read_receptors(path, CELL_IDS).cells


def _members(clonotypes: Clonotypes) -> dict[str, list[str]]:
    cells = clonotypes.cells.dropna(subset=["clonotype"])
    return {
        str(name): sorted(group.index.tolist())
        for name, group in cells.groupby("clonotype", observed=True)
    }


def _partition(clonotypes: Clonotypes) -> set[frozenset[str]]:
    return {frozenset(cells) for cells in _members(clonotypes).values()}


def test_clonotypes_follow_identical_chains(clonal) -> None:
    clonotypes = compute_clonotypes(clonal)
    assert _members(clonotypes) == {
        "clonotype_1": ["cell0", "cell1", "cell4"],
        "clonotype_2": ["cell5", "cell6"],
        # Ties follow the sorted chains: cell3 lacks an alpha chain, which
        # sorts first.
        "clonotype_3": ["cell3"],
        "clonotype_4": ["cell2"],
    }
    assert clonotypes.receptors is None and clonotypes.within == ()
    assert clonotypes.cells.index.tolist() == CELL_IDS
    assert clonotypes.cells["clone_size"].tolist() == [3, 3, 1, 1, 3, 2, 2, 0]
    table = clonotypes.clonotypes
    assert table["n_cells"].tolist() == [3, 2, 1, 1]
    np.testing.assert_allclose(table["fraction"], [3 / 7, 2 / 7, 1 / 7, 1 / 7])
    # cell0 and cell1 share a configuration that cell4's second alpha chain
    # changes.
    assert table["n_configurations"].tolist() == [2, 1, 1, 1]
    assert table["receptor_type"].tolist() == ["TCR", "BCR", "TCR", "TCR"]
    assert table["group"].tolist() == ["all cells"] * 4
    first = table.iloc[0]
    assert first["VJ_1_junction_aa"] == "CAVA"
    assert first["VDJ_1_junction"] == "TGTGCCAGCAGCGCC"
    assert first["VDJ_1_v_call"] == "TRBV1"
    assert pd.isna(first["VJ_2_junction_aa"])
    assert pd.isna(table.iloc[2]["VJ_1_junction_aa"])
    assert clonotypes.group_keys.index.tolist() == ["all cells"]


@pytest.mark.parametrize(
    ("options", "expected"),
    [
        (
            {"sequence": "aa"},
            [["cell0", "cell1", "cell2", "cell4"], ["cell5", "cell6"], ["cell3"]],
        ),
        (
            {"dual_ir": "all"},
            [["cell0", "cell1"], ["cell5", "cell6"], ["cell2"], ["cell3"], ["cell4"]],
        ),
        (
            {"receptor_arms": "VDJ"},
            [["cell0", "cell1", "cell2", "cell3", "cell4"], ["cell5", "cell6"]],
        ),
        (
            {"sequence": "aa", "same_v_gene": True},
            [["cell0", "cell1", "cell4"], ["cell5", "cell6"], ["cell2"], ["cell3"]],
        ),
    ],
)
def test_clonotype_options_change_the_links(clonal, options, expected) -> None:
    assert sorted(_members(compute_clonotypes(clonal, **options)).values()) == sorted(
        expected
    )


def test_within_labels_keep_donors_apart(clonal) -> None:
    donors = pd.Series(
        ["d1", "d2", "d1", "d1", "d1", "d1", "d1", "d1"], index=CELL_IDS, name="donor"
    )
    # The labels are matched to the cells by their index, in any order.
    clonotypes = compute_clonotypes(clonal, within=donors.iloc[::-1])
    assert clonotypes.within == ("donor",)
    first = clonotypes.cells.loc["cell0", "clonotype"]
    assert _members(clonotypes)[first] == ["cell0", "cell4"]
    assert clonotypes.cells.loc["cell1", "clonotype"] != first
    assert clonotypes.group_keys.to_dict("index") == {
        "d1": {"donor": "d1"},
        "d2": {"donor": "d2"},
    }
    labeled = clonotypes.clonotypes.join(clonotypes.group_keys, on="group")
    assert labeled.set_index("clonotype").loc[first, "donor"] == "d1"


def test_within_labels_are_needed_for_every_cell_with_a_receptor(clonal) -> None:
    donors = pd.Series(["d1"] * 7 + [None], index=CELL_IDS, name="donor")
    # cell7 has no receptor, so it needs no label.
    assert compute_clonotypes(clonal, within=donors).within == ("donor",)
    with pytest.raises(ValueError, match="within has no label for 1 cells"):
        compute_clonotypes(clonal, within=donors.iloc[1:])
    with pytest.raises(ValueError, match="within needs a name"):
        compute_clonotypes(clonal, within=donors.rename(None))
    with pytest.raises(ValueError, match="index of within repeats a cell"):
        compute_clonotypes(clonal, within=pd.concat([donors, donors]))
    with pytest.raises(TypeError, match="within must be a pandas Series"):
        compute_clonotypes(clonal, within=["d1"] * 8)


def _encodings(cells: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """The table of cells with its slot text coded in other ways."""
    text = [column for column in cells.columns if column.startswith(SLOTS)]
    text = [
        column
        for column in text
        if isinstance(cells[column].dtype, pd.CategoricalDtype)
    ]
    shuffled = cells.iloc[np.random.default_rng(3).permutation(len(cells))]
    reversed_codes = cells.copy()
    separate = cells.copy()
    strings = cells.copy()
    unused = cells.copy()
    for column in text:
        categories = cells[column].cat.categories
        reversed_codes[column] = cells[column].cat.reorder_categories(categories[::-1])
        separate[column] = cells[column].cat.remove_unused_categories()
        strings[column] = cells[column].astype("string")
        # A first category that no cell holds moves every code by one.
        unused[column] = cells[column].cat.set_categories(["AAAA", *categories])
    strings["receptor_type"] = cells["receptor_type"].astype(object)
    return {
        "shuffled rows": shuffled,
        "categories in reverse order": reversed_codes,
        "each slot its own categories": separate,
        "text": strings,
        "a category that no cell holds": unused,
    }


def test_the_codes_of_each_slot_decode_to_its_own_text() -> None:
    # Each slot column is coded alone: categories out of order, a category that
    # no cell holds, categories that the other slots lack, and plain text.
    cells = pd.DataFrame(
        {
            "VJ_1_junction_aa": pd.Categorical(
                ["CAVG", "CAVF", None, "CAVF"], categories=["CAVG", "CAVF"]
            ),
            "VJ_2_junction_aa": pd.Categorical(
                [None, "CAVH", None, None], categories=["CAVH", "AAAA"]
            ),
            "VDJ_1_junction_aa": pd.Categorical(
                ["CASSF", "CASSG", "CASSK", None],
                categories=["CASSK", "CASSG", "CASSF"],
            ),
            "VDJ_2_junction_aa": ["CAVF", None, None, "CASSZ"],
        },
        index=["a", "b", "c", "d"],
    )
    codes, values = slot_codes(cells, "junction_aa")
    assert list(values) == sorted(set(values))
    for position, slot in enumerate(SLOTS):
        decoded = [None if code < 0 else values[code] for code in codes[:, position]]
        held = [
            None if pd.isna(value) else value for value in cells[f"{slot}_junction_aa"]
        ]
        assert decoded == held, slot


@pytest.mark.parametrize(
    "options",
    [
        {},
        # cell2 and cell4 are clonotypes of one cell each, ordered by their
        # alpha junctions, which codes in another order would swap.
        {"dual_ir": "all"},
        {"sequence": "aa"},
        {"sequence": "aa", "same_v_gene": True, "same_j_gene": True},
        {"sequence": "aa", "metric": "hamming", "max_distance": 1},
        {"receptor_arms": "any", "metric": "levenshtein", "max_distance": 2},
    ],
)
def test_the_codes_of_the_slot_columns_never_change_the_clonotypes(
    clonal, options
) -> None:
    expected = compute_clonotypes(clonal, **options)
    compared = "junction" if options.get("sequence", "nt") == "nt" else "junction_aa"
    for name, table in _encodings(clonal).items():
        found = compute_clonotypes(table, **options)
        pd.testing.assert_frame_equal(
            found.cells.loc[clonal.index], expected.cells, obj=name
        )
        # A clonotype's representative is the first cell of its most frequent
        # chains in cell order, so rows in another order may give another
        # cell of the same compared chains.
        columns = [
            column
            for column in expected.clonotypes.columns
            if name != "shuffled rows"
            or not column.startswith(SLOTS)
            or column.endswith(f"_{compared}")
        ]
        pd.testing.assert_frame_equal(
            found.clonotypes[columns], expected.clonotypes[columns], obj=name
        )


def test_the_receptors_table_is_checked(clonal) -> None:
    with pytest.raises(ValueError, match="has no column 'VJ_1_junction'"):
        compute_clonotypes(clonal.drop(columns="VJ_1_junction"))
    with pytest.raises(ValueError, match="'VJ_1_v_call'"):
        compute_clonotypes(clonal.drop(columns="VJ_1_v_call"), same_v_gene=True)
    with pytest.raises(ValueError, match="no receptor_type column"):
        compute_clonotypes(clonal.drop(columns="receptor_type"))
    missing = clonal.copy()
    missing["receptor_type"] = missing["receptor_type"].astype(object)
    missing.loc["cell7", "receptor_type"] = None
    with pytest.raises(ValueError, match="receptor_type is missing for 1 cells"):
        compute_clonotypes(missing)
    numbered = clonal.copy()
    numbered["VDJ_1_junction"] = np.arange(len(numbered))
    with pytest.raises(TypeError, match="VDJ_1_junction must hold text"):
        compute_clonotypes(numbered)
    with pytest.raises(TypeError, match="ImmuneReceptors record or its table"):
        compute_clonotypes(clonal.to_numpy())


@pytest.mark.parametrize(
    ("options", "error", "message"),
    [
        ({"sequence": "dna"}, ValueError, "sequence must be one of"),
        ({"receptor_arms": "both"}, ValueError, "receptor_arms must be one of"),
        ({"dual_ir": "some"}, ValueError, "dual_ir must be one of"),
        ({"metric": "cosine"}, ValueError, "metric must be one of"),
        ({"same_v_gene": "yes"}, TypeError, "same_v_gene must be a boolean"),
        ({"metric": "hamming"}, ValueError, "needs a max_distance"),
        ({"max_distance": 1}, ValueError, "takes no max_distance"),
        ({"metric": "hamming", "max_distance": -1}, ValueError, "max_distance"),
        (
            {"metric": "normalized_hamming", "max_distance": 101},
            ValueError,
            "at most 100",
        ),
    ],
)
def test_clonotype_options_are_checked(clonal, options, error, message) -> None:
    with pytest.raises(error, match=message):
        compute_clonotypes(clonal, **options)


def _truth_cells(folder, receptors) -> pd.DataFrame:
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
        return read_receptors(
            paths, list(TRUTH.cell_ids), barcode_prefix=prefixes
        ).cells


def test_cells_that_share_an_arm_of_their_clone_share_a_clonotype(tmp_path) -> None:
    receptors = receptor_truth(TRUTH)
    cells = _truth_cells(tmp_path, receptors)
    types = receptors.expected.loc[TRUTH.cell_ids, "receptor_type"].to_numpy()
    # Cells of one clone share their clone's chains: orphan cells one arm,
    # and multichain and ambiguous cells are receptor types of their own.
    expected = TRUTH.partition(types != "no IR", split_by=types)
    found = compute_clonotypes(cells, receptor_arms="any")
    assert _partition(found) == expected
    assert found.clonotypes["n_cells"].tolist() == sorted(
        (len(clone) for clone in expected), reverse=True
    )


def test_one_substitution_keeps_a_mutated_b_cell_clone_whole(tmp_path) -> None:
    receptors = receptor_truth(TRUTH, somatic_mutations=True)
    cells = _truth_cells(tmp_path, receptors)
    types = receptors.expected.loc[TRUTH.cell_ids, "receptor_type"].to_numpy()
    expected = TRUTH.partition(types != "no IR", split_by=types)
    identical = compute_clonotypes(cells, sequence="aa", receptor_arms="any")
    # Identical junctions split each mutated B cell clone.
    assert _partition(identical) != expected
    near = compute_clonotypes(
        cells, sequence="aa", receptor_arms="any", metric="hamming", max_distance=1
    )
    assert _partition(near) == expected
    # A first category that no cell holds moves every code by one; only the
    # junctions that the cells hold are compared.
    shifted = cells.copy()
    for column in (f"{slot}_junction_aa" for slot in SLOTS):
        categories = cells[column].cat.categories
        shifted[column] = cells[column].cat.set_categories(["AAAA", *categories])
    moved = compute_clonotypes(
        shifted, sequence="aa", receptor_arms="any", metric="hamming", max_distance=1
    )
    assert _partition(moved) == expected


@pytest.fixture(scope="module")
def truth_receptors(tmp_path_factory):
    folder = tmp_path_factory.mktemp("clonotype_truth")
    store = write_truth_store(folder / "store.zarr", TRUTH)
    receptors = receptor_truth(TRUTH, somatic_mutations=True)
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
        read = read_receptors(paths, list(TRUTH.cell_ids), barcode_prefix=prefixes)
    samples = pd.Series(TRUTH.samples, index=TRUTH.cell_ids, name="sample")
    return store, ref, read, samples


@pytest.mark.parametrize(
    "options",
    [
        {},
        {"sequence": "aa", "dual_ir": "all"},
        {"receptor_arms": "any", "same_j_gene": True},
        {"receptor_arms": "VJ", "dual_ir": "primary_only"},
        {"sequence": "aa", "metric": "hamming", "max_distance": 1},
        {"sequence": "aa", "metric": "normalized_hamming", "max_distance": 15},
        {"receptor_arms": "any", "metric": "levenshtein", "max_distance": 2},
    ],
)
@pytest.mark.parametrize("within", [False, True])
def test_clonotypes_equal_those_that_the_store_defines(
    truth_receptors, options, within
) -> None:
    store, ref, read, samples = truth_receptors
    expected = store.repertoire.load_clonotypes(
        store.repertoire.clonotypes(ref, within="sample" if within else None, **options)
    )
    found = compute_clonotypes(read, within=samples if within else None, **options)
    pd.testing.assert_frame_equal(found.cells, expected.cells)
    pd.testing.assert_frame_equal(found.clonotypes, expected.clonotypes)
    pd.testing.assert_frame_equal(found.group_keys, expected.group_keys)
    for name in (
        "sequence",
        "receptor_arms",
        "dual_ir",
        "within",
        "metric",
        "max_distance",
    ):
        assert getattr(found, name) == getattr(expected, name)


def test_both_paths_refuse_the_budgets_that_clusters_need(
    truth_receptors, monkeypatch
) -> None:
    store, ref, read, _samples = truth_receptors
    # A loose rule, whose pairs of chains and links the budget must hold.
    options = {
        "sequence": "aa",
        "receptor_arms": "any",
        "metric": "levenshtein",
        "max_distance": 2,
    }

    def plain(budget: int) -> Clonotypes:
        monkeypatch.setenv("CYTEARC_MEM_BUDGET", str(budget))
        return compute_clonotypes(read, **options)

    def stored(budget: int) -> object:
        monkeypatch.setattr(store, "memoryBytes", budget)
        return store.repertoire.clonotypes(ref, invalidate_cache=True, **options)

    refusals, _found = climb_refusals(plain, start=1024**2, at_needs=True)
    items = [refusal.item for refusal in refusals]
    assert items[0] == "the search for near junctions"
    assert len(items) > 1, items
    assert all("Raise CYTEARC_MEM_BUDGET to at least" in str(r) for r in refusals)
    # The store holds what the plain path holds and its reads beside, so it
    # refuses each budget that the plain path refuses.
    for refusal in refusals:
        with pytest.raises(MemoryBudgetError):
            stored(refusal.budget_bytes)
    # And the plain path runs at the budget at which the store runs.
    store_refusals, _ref = climb_refusals(stored, start=1024**2)
    plain(headroom_budget(store_refusals[-1]))


def test_the_search_for_near_junctions_refuses_in_the_same_terms(
    truth_receptors, monkeypatch
) -> None:
    from cytearc.repertoire import clonotypes as module

    _store, _ref, read, _samples = truth_receptors
    # The search holds its junctions beside a reservation, here of 64 bytes,
    # so a small budget refuses the search itself.
    monkeypatch.setattr(module, "CLUSTER_SEARCH_BYTES", 64)

    def plain(budget: int) -> Clonotypes:
        monkeypatch.setenv("CYTEARC_MEM_BUDGET", f"{-(-budget // 1024)}K")
        return compute_clonotypes(
            read,
            sequence="aa",
            receptor_arms="any",
            metric="levenshtein",
            max_distance=2,
        )

    refusals, _found = climb_refusals(plain, start=1024, at_needs=True)
    assert [refusal.item for refusal in refusals] == [
        "the chains and clonotypes of each cell",
        "the encoded texts",
    ]
    assert all("Raise CYTEARC_MEM_BUDGET to at least" in str(r) for r in refusals)
