"""Gene usage and junction lengths of receptors given as a table, without a store.

The hand-written rows of eight cells give counts derived by hand, and the
synthetic truth checks that the tables equal those that the store's summaries
give.
"""

import warnings

import numpy as np
import pandas as pd
import pytest

from cytearc import DiagnosticWarning
from cytearc.readers import read_receptors
from cytearc.repertoire import (
    compute_clonotypes,
    compute_gene_usage,
    compute_spectratype,
)
from tests.clone_helpers import (
    CELLRANGER_HEADER,
    CLONAL_ROWS,
    N_RECEPTOR_CELLS,
    airr_file,
    bcr_file,
    every_cell,
    tcr_file,
    write_lines,
    write_truth_store,
)
from tests.clone_truth import (
    SAMPLES,
    clone_truth,
    receptor_truth,
    write_cellranger_contigs,
)

CELL_IDS = [f"cell{index}" for index in range(N_RECEPTOR_CELLS)]


@pytest.fixture
def receptors(tmp_path):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DiagnosticWarning)
        return read_receptors(
            [tcr_file(tmp_path), bcr_file(tmp_path), airr_file(tmp_path)], CELL_IDS
        )


def _rows(table: pd.DataFrame, *columns: str) -> list[tuple]:
    return [tuple(row) for row in table[list(columns)].itertuples(index=False)]


def test_each_cell_counts_its_primary_chains_genes(receptors) -> None:
    usage = compute_gene_usage(receptors)
    # Each cell's VJ_1 and VDJ_1 V genes, from the rows: cell0 and cell1
    # alpha and beta chains, cell2 and cell3 a beta chain, cell4 and cell6 B
    # cells; by locus, most first, then by gene.
    assert _rows(usage.table, "group", "locus", "v_call", "n_cells") == [
        ("all cells", "IGH", "IGHV1", 1),
        ("all cells", "IGH", "IGHV3-30", 1),
        ("all cells", "IGK", "IGKV1", 1),
        ("all cells", "IGL", "IGLV1-40", 1),
        ("all cells", "TRA", "TRAV1", 1),
        ("all cells", "TRA", "TRAV2", 1),
        ("all cells", "TRB", "TRBV1", 1),
        ("all cells", "TRB", "TRBV2", 1),
        ("all cells", "TRB", "TRBV3", 1),
        ("all cells", "TRB", "TRBV4", 1),
    ]
    np.testing.assert_allclose(
        usage.table["fraction"], [0.5, 0.5, 1, 1, 0.5, 0.5, 0.25, 0.25, 0.25, 0.25]
    )
    assert usage.n_cells == 6
    assert usage.diagnostics == {
        "cellsWithoutClone": 2,  # cell5 and cell7 hold no chain
        "cellsWithoutGroup": 0,
        "groups": 1,
        "chainsWithoutValue": 0,
    }
    assert usage.source is None and usage.groups is None and usage.group_by == ()
    families = compute_gene_usage(receptors.cells, level="family").table
    assert families.loc[families["locus"] == "IGH", "v_call"].tolist() == [
        "IGHV1",
        "IGHV3",
    ]


def test_two_chains_of_an_arm_count_a_cell_once_per_value(receptors) -> None:
    usage = compute_gene_usage(receptors, slots=("VDJ_1", "VDJ_2")).table
    # cell3's two beta chains have two genes, and cell0's heavy chain joins
    # the B cells' heavy chains.
    assert _rows(usage[usage["locus"] == "TRB"], "v_call", "n_cells") == [
        ("TRBV1", 1),
        ("TRBV2", 1),
        ("TRBV3", 1),
        ("TRBV4", 1),
        ("TRBV5", 1),
    ]
    assert usage.loc[usage["locus"] == "IGH", "n_cells"].sum() == 3
    lengths = compute_spectratype(receptors, slots=("VDJ_1", "VDJ_2")).table
    # cell3's beta junctions are both five residues long, which it counts once.
    assert _rows(lengths, "locus", "length", "n_cells") == [
        ("IGH", 4, 3),
        ("TRB", 5, 4),
    ]


def test_junction_lengths_count_by_locus_and_length(receptors) -> None:
    spectratype = compute_spectratype(receptors)
    assert _rows(spectratype.table, "locus", "length", "n_cells", "fraction") == [
        ("IGH", 4, 2, 1.0),
        ("IGK", 4, 1, 1.0),
        ("IGL", 4, 1, 1.0),
        ("TRA", 4, 2, 1.0),
        ("TRB", 5, 4, 1.0),
    ]
    assert spectratype.table["length"].dtype == np.int64
    nucleotides = compute_spectratype(receptors, sequence="nt").table
    assert nucleotides.loc[nucleotides["locus"] == "TRB", "length"].tolist() == [15]


def test_groups_split_the_counts(receptors) -> None:
    donors = pd.Series(
        ["d1", "d2", "d1", "d1", "d2", "d1", "d2", "d1"], index=CELL_IDS, name="donor"
    )
    usage = compute_gene_usage(receptors, donors.iloc[::-1], genes=("v_call", "j_call"))
    assert usage.group_keys.to_dict("index") == {
        "d1": {"donor": "d1"},
        "d2": {"donor": "d2"},
    }
    assert usage.group_by == ("donor",)
    trb = usage.table[usage.table["locus"] == "TRB"]
    assert _rows(trb, "group", "v_call", "j_call") == [
        ("d1", "TRBV1", "TRBJ1"),
        ("d1", "TRBV3", "TRBJ3"),
        ("d1", "TRBV4", "TRBJ4"),
        ("d2", "TRBV2", "TRBJ2"),
    ]


def test_clonotypes_count_once_each(tmp_path) -> None:
    path = write_lines(tmp_path, "clonal.csv", CELLRANGER_HEADER, CLONAL_ROWS)
    receptors = read_receptors(path, CELL_IDS)
    clonotypes = compute_clonotypes(receptors).cells["clonotype"]
    # clonotype_1 (cell0, cell1, cell4), clonotype_3 (cell3) and
    # clonotype_4 (cell2) all have TRBV1 beta chains.
    by_clonotype = compute_gene_usage(
        receptors, count="clonotypes", clonotypes=clonotypes
    ).table
    assert by_clonotype.loc[
        by_clonotype["locus"] == "TRB", "n_clonotypes"
    ].tolist() == [3]
    assert _rows(
        by_clonotype[by_clonotype["locus"] == "TRA"], "v_call", "n_clonotypes"
    ) == [
        ("TRAV1", 1),
        ("TRAV2", 1),
    ]
    by_cell = compute_gene_usage(receptors, clonotypes=clonotypes).table
    assert by_cell.loc[by_cell["locus"] == "TRB", "n_cells"].tolist() == [5]
    # Only the cells with a clonotype count: cell7 has none, and clonotypes of
    # the VJ arm give none to cell3, whose one chain is a beta chain.
    assert compute_gene_usage(receptors, clonotypes=clonotypes).n_cells == 7
    by_alpha = compute_clonotypes(receptors, receptor_arms="VJ").cells["clonotype"]
    alpha_usage = compute_gene_usage(receptors, clonotypes=by_alpha)
    assert alpha_usage.n_cells == 6
    assert alpha_usage.table.loc[
        alpha_usage.table["locus"] == "TRB", "n_cells"
    ].tolist() == [4]
    assert alpha_usage.diagnostics["cellsWithoutClone"] == 2


@pytest.mark.parametrize(
    ("options", "error", "message"),
    [
        ({"genes": "x_call"}, ValueError, "genes must hold distinct fields"),
        ({"genes": []}, TypeError, "genes must be a gene field"),
        ({"level": "species"}, ValueError, "level must be one of"),
        ({"slots": ("VJ_3",)}, ValueError, "slots must hold distinct slots"),
        ({"slots": 3}, TypeError, "slots must be a slot name"),
        ({"count": "chains"}, ValueError, "count must be 'cells' or 'clonotypes'"),
        ({"count": "clonotypes"}, ValueError, "needs each cell's clonotype"),
        ({"clonotypes": ["clonotype_1"]}, TypeError, "clonotypes must be a pandas"),
    ],
)
def test_gene_usage_options_are_checked(receptors, options, error, message) -> None:
    with pytest.raises(error, match=message):
        compute_gene_usage(receptors, **options)


def test_the_table_needs_the_counted_columns(receptors) -> None:
    with pytest.raises(ValueError, match="'VJ_1_locus'"):
        compute_gene_usage(receptors.cells.drop(columns="VJ_1_locus"))
    with pytest.raises(ValueError, match="'VDJ_1_j_call'"):
        compute_gene_usage(receptors.cells.drop(columns="VDJ_1_j_call"), genes="j_call")
    with pytest.raises(ValueError, match="sequence must be one of"):
        compute_spectratype(receptors, sequence="dna")
    with pytest.raises(TypeError, match="ImmuneReceptors record or its table"):
        compute_spectratype("receptors")


def test_d_calls_of_vj_slots_are_missing(receptors) -> None:
    # The VJ slots hold no D call, so their four chains have none to count;
    # of the six VDJ chains, cell0's beta and cell4's heavy chain have one.
    usage = compute_gene_usage(receptors, genes="d_call")
    assert usage.diagnostics["chainsWithoutValue"] == 8
    assert _rows(usage.table, "locus", "d_call", "n_cells") == [
        ("IGH", "IGHD1", 1),
        ("TRB", "TRBD1", 1),
    ]
    # Of the VJ slots alone, cell0's, cell1's two, cell4's and cell6's chains.
    alpha = compute_gene_usage(receptors, genes="d_call", slots=("VJ_1", "VJ_2"))
    assert alpha.table.empty and alpha.diagnostics["chainsWithoutValue"] == 5
    assert list(alpha.table.columns) == [
        "group",
        "locus",
        "d_call",
        "n_cells",
        "fraction",
    ]


def test_figures_refuse_counts_computed_without_a_store(receptors) -> None:
    pytest.importorskip("matplotlib")
    from cytearc import plotting

    with pytest.raises(ValueError, match="computed without a store"):
        plotting.gene_usage(None, compute_gene_usage(receptors))
    with pytest.raises(ValueError, match="computed without a store"):
        plotting.spectratype(None, compute_spectratype(receptors))


@pytest.fixture(scope="module")
def truth_tables(tmp_path_factory):
    folder = tmp_path_factory.mktemp("usage_truth")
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
    clonotypes = compute_clonotypes(read, sequence="aa").cells["clonotype"]
    sample = pd.Series(truth.samples, index=truth.cell_ids, name="sample")
    return store, ref, clonotypes_ref, read, clonotypes, sample


_RECORD_FIELDS = (
    "table",
    "group_keys",
    "slots",
    "count",
    "n_cells",
    "diagnostics",
    "group_by",
)


@pytest.mark.parametrize(
    "options",
    [
        {},
        {"genes": ("v_call", "j_call"), "level": "allele"},
        {"genes": "c_call", "slots": ("VDJ_1", "VDJ_2")},
        {"genes": "d_call", "level": "family", "count": "clonotypes"},
        {"slots": ("VJ_1", "VJ_2", "VDJ_1", "VDJ_2"), "count": "clonotypes"},
    ],
)
@pytest.mark.parametrize("grouped", [False, True])
def test_gene_usage_equals_the_stores(truth_tables, options, grouped) -> None:
    store, ref, clonotypes_ref, read, clonotypes, sample = truth_tables
    by_clonotype = options.get("count") == "clonotypes"
    expected = store.repertoire.gene_usage(
        clonotypes_ref if by_clonotype else ref,
        group_by="sample" if grouped else None,
        **options,
    )
    found = compute_gene_usage(
        read,
        sample if grouped else None,
        clonotypes=clonotypes if by_clonotype else None,
        **options,
    )
    for name in (*_RECORD_FIELDS, "genes", "level"):
        left, right = getattr(found, name), getattr(expected, name)
        if isinstance(left, pd.DataFrame):
            pd.testing.assert_frame_equal(left, right)
        else:
            assert left == right, name


@pytest.mark.parametrize(
    "options",
    [{}, {"sequence": "nt", "slots": ("VDJ_1", "VDJ_2")}, {"count": "clonotypes"}],
)
@pytest.mark.parametrize("grouped", [False, True])
def test_spectratype_equals_the_stores(truth_tables, options, grouped) -> None:
    store, ref, clonotypes_ref, read, clonotypes, sample = truth_tables
    by_clonotype = options.get("count") == "clonotypes"
    expected = store.repertoire.spectratype(
        clonotypes_ref if by_clonotype else ref,
        group_by="sample" if grouped else None,
        **options,
    )
    found = compute_spectratype(
        read,
        sample if grouped else None,
        clonotypes=clonotypes if by_clonotype else None,
        **options,
    )
    for name in (*_RECORD_FIELDS, "sequence"):
        left, right = getattr(found, name), getattr(expected, name)
        if isinstance(left, pd.DataFrame):
            pd.testing.assert_frame_equal(left, right)
        else:
            assert left == right, name
