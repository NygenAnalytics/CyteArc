import csv
import gzip
import hashlib
import io
import weakref
import warnings
import zlib

import numpy as np
import pandas as pd
import pytest
import zarr
from scipy.sparse import csr_matrix

import cytearc.datastore._operations.record_tables as record_tables
import cytearc.datastore._operations.repertoire as repertoire_operations
import cytearc.writers.airr as airr_writer
import cytearc.writers.export as export_writer
from cytearc.readers._sparse import SparseRowStore
from cytearc import DiagnosticWarning
from cytearc.metadata.records import EncodedText, encode_text
from cytearc.storage.artifacts import artifact_group, inspect_artifact
from cytearc.storage.cell_order import shuffled_order, write_shuffled_cell_order
from cytearc.storage.refs import ArtifactRef
from cytearc.utils.logging import collect_warnings
from cytearc.readers import read_receptors
from cytearc.writers import SparseToZarr, to_h5ad, write_airr_rearrangements
from cytearc.writers.airr import (
    AIRR_REQUIRED_FIELDS,
    AirrRearrangementWriter,
    sequence_id_hashes,
    suffix_repeated_ids,
)
from tests.clone_helpers import (
    BCR_ROWS,
    CELLRANGER_HEADER,
    CLONAL_ROWS,
    N_RECEPTOR_CELLS,
    TCR_ROWS,
    clonal_receptors,
    receptor_store,
    write_cells_store,
    write_lines,
)
from cytearc.utils.memory_budget import MemoryLedger
from tests.memory_helpers import climb_refusals, headroom_budget, named_budget
from tests.perturbation_helpers import use_python_kernels
from tests.row_store_helpers import asked_bytes, finalized_bytes, free_disk
from tests.storage_helpers import by_cell_id, open_store

# Contig IDs repeat across the three files: X takes _3 and then _4, since the
# TCR file names a contig X_2, and Z takes _3, or _2 when only chains are
# written, since the contig named Z_2 is not a chain. Values hold @, double
# quotes, one at the start of a constant gene call, ', # and text beyond
# ASCII, which are written as they are, and some are missing.
EDGE_TCR = [
    'cell0,true,X,true,500,TRA,TRAV1@B,,TRAJ1,TRAC,true,true,CAVA,TGTGCTGTGGCC,90,9,"ct""1",ct1_1',
    "cell0,true,X_2,true,500,TRB,TRBV1,,TRBJ1,TRBC1,true,true,CASSA,TGTGCCAGCAGCGCC,80,8,ct1,ct1_2",
    """cell1,true,Y,true,500,TRB,TRBVé,,TRBJ2,\"\"\"TR'BC#1",true,true,CASSB,TGTGCCAGCAGCGCA,80,8,ct2,ct2_1""",
    "cell2,true,Z,true,500,TRA,TRAV2,,TRAJ2,,true,true,CAVB,TGTGCTGTGGCA,60,6,ct3,ct3_1",
]
EDGE_BCR = [
    "cell0,true,X,true,500,IGH,IGHV1,,IGHJ1,IGHM,true,true,CARW,TGTGCGAGATGG,500,20,cb1,cb1_1",
    "cell3,true,Z,true,500,IGH,IGHV2,,IGHJ2,IGHM,true,true,CARX,TGTGCGAGATGA,400,,cb2,cb2_1",
    "cell4,true,Z_2,true,500,IGK,IGKV1,,IGKJ1,IGKC,true,false,CQQY,TGTCAGCAGTAT,400,15,cb3,cb3_1",
]
EDGE_AIRR_HEADER = (
    "cell_id\tsequence_id\tv_call\td_call\tj_call\tc_call\tjunction\tjunction_aa"
    "\tproductive\trev_comp\tumi_count\tv_identity\td_identity\tj_identity"
    "\tsequence\tv_cigar"
)
EDGE_AIRR = [
    "cell5\tcell5_contig_1\tIGHV3*01\t\tIGHJ4*02\tIGHG1\tTGTGCG\tCARW\tT\tF\t12\t1\t0.25\t\tACGTACGT\t5S10M",
    "cell5\tcell5_contig_2\tIGLV1*01\t\tIGLJ2*01\tIGLC2\tTGTCAG\tCQSY\tT\t\t\t0\t\t\t\t",
    "cell6\tX\tTRBV5*01\t\tTRBJ1*01\tTRBC1\tTGTGCC\tCASS\tT\tT\t3\t1\t0.5\t\tGG\t",
]
EDGE_FIELDS = [
    "c_call",
    "umi_count",
    "rev_comp",
    "v_identity",
    "d_identity",
    "j_identity",
    "sequence",
    "raw_clonotype_id",
]
# The edge receptors' files as the export wrote them before it streamed its
# contigs, which loaded every contig into one table and wrote it with
# DataFrame.to_csv, but with every value as it is, unquoted, as the AIRR file
# format asks. v_identity holds whole numbers only, so it is written as
# integers.
EXPECTED_EDGE = (
    "sequence_id\tsequence\trev_comp\tproductive\tv_call\td_call\tj_call"
    "\tsequence_alignment\tgermline_alignment\tjunction\tjunction_aa\tv_cigar"
    "\td_cigar\tj_cigar\tcell_id\tc_call\tumi_count\tv_identity\td_identity"
    "\tj_identity\traw_clonotype_id\n"
    "X\t\t\t\t\t\t\t\t\t\t\t\t\t\tcell0\tIGHM\t20\t\t\t\tcb1\n"
    'X_3\t\t\t\t\t\t\t\t\t\t\t\t\t\tcell0\tTRAC\t9\t\t\t\tct"1\n'
    "X_2\t\t\t\t\t\t\t\t\t\t\t\t\t\tcell0\tTRBC1\t8\t\t\t\tct1\n"
    "Y\t\t\t\t\t\t\t\t\t\t\t\t\t\tcell1\t\"TR'BC#1\t8\t\t\t\tct2\n"
    "Z\t\t\t\t\t\t\t\t\t\t\t\t\t\tcell2\t\t6\t\t\t\tct3\n"
    "Z_3\t\t\t\t\t\t\t\t\t\t\t\t\t\tcell3\tIGHM\t\t\t\t\tcb2\n"
    "Z_2\t\t\t\t\t\t\t\t\t\t\t\t\t\tcell4\tIGKC\t15\t\t\t\tcb3\n"
    "cell5_contig_1\tACGTACGT\tF\t\t\t\t\t\t\t\t\t\t\t\tcell5\tIGHG1\t12\t1\t0.25\t\t\n"
    "cell5_contig_2\t\t\t\t\t\t\t\t\t\t\t\t\t\tcell5\tIGLC2\t\t0\t\t\t\n"
    "X_4\tGG\tT\t\t\t\t\t\t\t\t\t\t\t\tcell6\tTRBC1\t3\t1\t0.5\t\t\n"
)
EXPECTED_EDGE_CHAINS = (
    "sequence_id\tsequence\trev_comp\tproductive\tv_call\td_call\tj_call"
    "\tsequence_alignment\tgermline_alignment\tjunction\tjunction_aa\tv_cigar"
    "\td_cigar\tj_cigar\tcell_id\tc_call\tumi_count\tv_identity\td_identity"
    "\tj_identity\traw_clonotype_id\n"
    "X\t\t\t\t\t\t\t\t\t\t\t\t\t\tcell0\tIGHM\t20\t\t\t\tcb1\n"
    'X_3\t\t\t\t\t\t\t\t\t\t\t\t\t\tcell0\tTRAC\t9\t\t\t\tct"1\n'
    "X_2\t\t\t\t\t\t\t\t\t\t\t\t\t\tcell0\tTRBC1\t8\t\t\t\tct1\n"
    "Y\t\t\t\t\t\t\t\t\t\t\t\t\t\tcell1\t\"TR'BC#1\t8\t\t\t\tct2\n"
    "Z\t\t\t\t\t\t\t\t\t\t\t\t\t\tcell2\t\t6\t\t\t\tct3\n"
    "Z_2\t\t\t\t\t\t\t\t\t\t\t\t\t\tcell3\tIGHM\t\t\t\t\tcb2\n"
    "cell5_contig_1\tACGTACGT\tF\t\t\t\t\t\t\t\t\t\t\t\tcell5\tIGHG1\t12\t1\t0.25\t\t\n"
    "cell5_contig_2\t\t\t\t\t\t\t\t\t\t\t\t\t\tcell5\tIGLC2\t\t0\t\t\t\n"
    "X_4\tGG\tT\t\t\t\t\t\t\t\t\t\t\t\tcell6\tTRBC1\t3\t1\t0.5\t\t\n"
)
# Each {cell} is that cell's clonotype label, empty for cell4, which has none.
EXPECTED_EDGE_CLONOTYPES = (
    "sequence_id\tsequence\trev_comp\tproductive\tv_call\td_call\tj_call"
    "\tsequence_alignment\tgermline_alignment\tjunction\tjunction_aa\tv_cigar"
    "\td_cigar\tj_cigar\tcell_id\tclone_id\n"
    "X\t\t\t\tIGHV1\t\t\t\t\t\t\t\t\t\tcell0\t{cell0}\n"
    "X_3\t\t\t\tTRAV1@B\t\t\t\t\t\t\t\t\t\tcell0\t{cell0}\n"
    "X_2\t\t\t\tTRBV1\t\t\t\t\t\t\t\t\t\tcell0\t{cell0}\n"
    "Y\t\t\t\tTRBVé\t\t\t\t\t\t\t\t\t\tcell1\t{cell1}\n"
    "Z\t\t\t\tTRAV2\t\t\t\t\t\t\t\t\t\tcell2\t{cell2}\n"
    "Z_3\t\t\t\tIGHV2\t\t\t\t\t\t\t\t\t\tcell3\t{cell3}\n"
    "Z_2\t\t\t\tIGKV1\t\t\t\t\t\t\t\t\t\tcell4\t\n"
    "cell5_contig_1\t\t\t\tIGHV3*01\t\t\t\t\t\t\t\t\t\tcell5\t{cell5}\n"
    "cell5_contig_2\t\t\t\tIGLV1*01\t\t\t\t\t\t\t\t\t\tcell5\t{cell5}\n"
    "X_4\t\t\t\tTRBV5*01\t\t\t\t\t\t\t\t\t\tcell6\t{cell6}\n"
)
EXPECTED_EDGE_ALL = (
    "sequence_id\tsequence\trev_comp\tproductive\tv_call\td_call\tj_call"
    "\tsequence_alignment\tgermline_alignment\tjunction\tjunction_aa\tv_cigar"
    "\td_cigar\tj_cigar\tcell_id\tlocus\tc_call\tumi_count\tconsensus_count"
    "\tis_cell\thigh_confidence\tfull_length\tv_identity\td_identity\tj_identity"
    "\traw_clonotype_id\traw_consensus_id\n"
    "X\t\t\tT\tIGHV1\t\tIGHJ1\t\t\tTGTGCGAGATGG\tCARW\t\t\t\tcell0\tIGH\tIGHM"
    "\t20\t500\tT\tT\tT\t\t\t\tcb1\tcb1_1\n"
    "X_3\t\t\tT\tTRAV1@B\t\tTRAJ1\t\t\tTGTGCTGTGGCC\tCAVA\t\t\t\tcell0\tTRA"
    '\tTRAC\t9\t90\tT\tT\tT\t\t\t\tct"1\tct1_1\n'
    "X_2\t\t\tT\tTRBV1\t\tTRBJ1\t\t\tTGTGCCAGCAGCGCC\tCASSA\t\t\t\tcell0\tTRB"
    "\tTRBC1\t8\t80\tT\tT\tT\t\t\t\tct1\tct1_2\n"
    "Y\t\t\tT\tTRBVé\t\tTRBJ2\t\t\tTGTGCCAGCAGCGCA\tCASSB\t\t\t\tcell1\tTRB"
    "\t\"TR'BC#1\t8\t80\tT\tT\tT\t\t\t\tct2\tct2_1\n"
    "Z\t\t\tT\tTRAV2\t\tTRAJ2\t\t\tTGTGCTGTGGCA\tCAVB\t\t\t\tcell2\tTRA\t\t6"
    "\t60\tT\tT\tT\t\t\t\tct3\tct3_1\n"
    "Z_3\t\t\tT\tIGHV2\t\tIGHJ2\t\t\tTGTGCGAGATGA\tCARX\t\t\t\tcell3\tIGH\tIGHM"
    "\t\t400\tT\tT\tT\t\t\t\tcb2\tcb2_1\n"
    "Z_2\t\t\tF\tIGKV1\t\tIGKJ1\t\t\tTGTCAGCAGTAT\tCQQY\t\t\t\tcell4\tIGK\tIGKC"
    "\t15\t400\tT\tT\tT\t\t\t\tcb3\tcb3_1\n"
    "cell5_contig_1\tACGTACGT\tF\tT\tIGHV3*01\t\tIGHJ4*02\t\t\tTGTGCG\tCARW"
    "\t5S10M\t\t\tcell5\tIGH\tIGHG1\t12\t\t\t\t\t1\t0.25\t\t\t\n"
    "cell5_contig_2\t\t\tT\tIGLV1*01\t\tIGLJ2*01\t\t\tTGTCAG\tCQSY\t\t\t\tcell5"
    "\tIGL\tIGLC2\t\t\t\t\t\t0\t\t\t\t\n"
    "X_4\tGG\tT\tT\tTRBV5*01\t\tTRBJ1*01\t\t\tTGTGCC\tCASS\t\t\t\tcell6\tTRB"
    "\tTRBC1\t3\t\t\t\t\t1\t0.5\t\t\t\n"
)


# The IDs of the receptor store's cells, packed as the export packs them.
_CELLS = EncodedText.from_categories(
    np.empty(0, dtype=np.int32), [f"cell{k}" for k in range(8)]
)


# The ends of the two warnings: values that start with a double quote, and
# values that hold another character that the AIRR format advises against.
LEADING_QUOTES = (
    " with a double quote, which airr's read_rearrangement, scirpy's read_airr "
    "and pandas' default reader take for an opening quote, so they can join or "
    "drop rows without an error; pandas reads every value as written with "
    "sep='\\t', dtype=str, keep_default_na=False and quoting=csv.QUOTE_NONE"
)
DISCOURAGED = (
    " @, #, ' or a double quote past the first character, which the AIRR format "
    "advises against since readers may take them differently; they are written "
    "as they are"
)


def _edge_files(folder):
    return [
        write_lines(folder, "tcr.csv", CELLRANGER_HEADER, EDGE_TCR),
        write_lines(folder, "bcr.csv", CELLRANGER_HEADER, EDGE_BCR),
        write_lines(folder, "airr.tsv", EDGE_AIRR_HEADER, EDGE_AIRR),
    ]


def _edge_receptors(tmp_path):
    store = receptor_store(tmp_path)
    receptors = store.repertoire.import_receptors(
        _edge_files(tmp_path), cell_selection=store.snapshot_cell_selection()
    )
    return store, receptors


def _text(path) -> str:
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rb") as handle:
        return handle.read().decode("utf-8")


def _read(path) -> pd.DataFrame:
    # The AIRR file format quotes no value, so quotes are read as text.
    return pd.read_csv(
        path, sep="\t", dtype=str, keep_default_na=False, quoting=csv.QUOTE_NONE
    )


def test_the_writer_puts_required_fields_first_and_renders_values(tmp_path) -> None:
    table = pd.DataFrame(
        {
            "cell_id": ["c1", "c2"],
            "sequence_id": ["s1", "s2"],
            "productive": pd.array([True, None], dtype="boolean"),
            "umi_count": pd.array([3, None], dtype="Int64"),
            "v_identity": [0.95, np.nan],
            "junction_aa": pd.array(["CASSF", None], dtype="string"),
        }
    )
    path = tmp_path / "out.tsv"
    assert write_airr_rearrangements(table, path).rows == 2
    written = _read(path)
    assert written.columns.tolist() == [
        *AIRR_REQUIRED_FIELDS,
        "cell_id",
        "umi_count",
        "v_identity",
    ]
    assert written["productive"].tolist() == ["T", ""]
    assert written["umi_count"].tolist() == ["3", ""]
    assert written["v_identity"].tolist() == ["0.95", ""]
    assert written["junction_aa"].tolist() == ["CASSF", ""]
    assert written["sequence"].tolist() == ["", ""]
    chosen = tmp_path / "chosen.tsv.gz"
    assert (
        write_airr_rearrangements(
            table, chosen, columns=["umi_count", "junction_aa"]
        ).rows
        == 2
    )
    with gzip.open(chosen, "rt") as handle:
        header = handle.readline().rstrip("\n").split("\t")
    assert header == [*AIRR_REQUIRED_FIELDS, "umi_count"]
    with pytest.raises(TypeError, match="path must be a path"):
        write_airr_rearrangements(table, 3)
    with pytest.raises(ValueError, match="need a sequence_id"):
        write_airr_rearrangements(table.drop(columns="sequence_id"), path)
    with pytest.raises(ValueError, match="have no column"):
        write_airr_rearrangements(table, path, columns=["c_call"])


def test_the_writer_names_repeated_ids_as_the_export_does(tmp_path) -> None:
    # The edge files read without a store, written as the export writes them:
    # X repeats three times and Z twice, and the TCR file already names X_2.
    receptors = read_receptors(
        _edge_files(tmp_path),
        [f"cell{index}" for index in range(N_RECEPTOR_CELLS)],
        fields=["sequence_id", *EDGE_FIELDS],
    )
    table = receptors.chains.drop(columns=["slot", "chain"]).rename(
        columns={"ids": "cell_id"}
    )
    path = tmp_path / "plain.tsv"
    with collect_warnings() as messages:
        summary = write_airr_rearrangements(
            table,
            path,
            columns=["cell_id", "c_call", "umi_count", "v_identity", "d_identity"]
            + ["j_identity", "raw_clonotype_id"],
        )
    assert _text(path) == EXPECTED_EDGE
    assert summary.diagnostics["renamedContigIds"] == 3
    assert (
        "3 contig IDs repeat; their later occurrences are written with a suffix "
        "such as _2"
    ) in messages
    # The table keeps its own IDs.
    assert table["sequence_id"].tolist().count("X") == 3


def test_the_writer_reads_logical_text_and_whole_counts(tmp_path) -> None:
    # A table as pandas reads an AIRR file: logical fields as text, and counts
    # as real numbers when one is missing.
    table = pd.read_csv(
        io.StringIO(
            "sequence_id\tproductive\trev_comp\tumi_count\tv_identity\n"
            "c1\tT\tFALSE\t3\t0.95\n"
            "c2\tF\ttrue\t\t1\n"
            "c3\t\t0\t12\t1\n"
        ),
        sep="\t",
    )
    path = tmp_path / "read.tsv"
    write_airr_rearrangements(table, path)
    written = _read(path)
    assert written["productive"].tolist() == ["T", "F", ""]
    assert written["rev_comp"].tolist() == ["F", "T", "F"]
    assert written["umi_count"].tolist() == ["3", "", "12"]
    assert written["v_identity"].tolist() == ["0.95", "1.0", "1.0"]
    numbers = pd.DataFrame(
        {"sequence_id": ["c1", "c2"], "productive": [1, 0], "is_cell": [1.0, np.nan]}
    )
    write_airr_rearrangements(numbers, path)
    assert _read(path)[["productive", "is_cell"]].values.tolist() == [
        ["T", "T"],
        ["F", ""],
    ]
    with pytest.raises(ValueError, match="productive must hold logical values"):
        write_airr_rearrangements(table.assign(productive=["T", "maybe", "F"]), path)
    with pytest.raises(ValueError, match="productive must hold logical values"):
        write_airr_rearrangements(numbers.assign(productive=[2, 0]), path)


@pytest.mark.parametrize(
    "productive",
    [
        ["T", "F", "T", "maybe", "F"],
        [1, 0, 1, 2, 0],
        pd.Categorical(["T", "F", "T", "X", "F"]),
    ],
)
def test_a_table_of_values_that_are_not_logical_leaves_no_file(
    tmp_path, monkeypatch, productive
) -> None:
    # Written two rows at a time, the value that is not logical comes in the
    # second chunk, after the first could have been written.
    monkeypatch.setattr(airr_writer, "_CHUNK_ROWS", 2)
    table = pd.DataFrame({"sequence_id": list("abcde"), "productive": productive})
    path = tmp_path / "refused.tsv"
    with pytest.raises(ValueError, match="productive must hold logical values"):
        write_airr_rearrangements(table, path)
    assert not path.exists()


def test_export_writes_each_contig_with_its_cell_and_clonotype(tmp_path) -> None:
    store, receptors = clonal_receptors(tmp_path, CLONAL_ROWS)
    clonotypes = store.repertoire.clonotypes(receptors)
    path = tmp_path / "export.tsv"
    assert store.repertoire.export_airr(clonotypes, path).rows == len(CLONAL_ROWS)
    written = _read(path)
    assert written.columns[: len(AIRR_REQUIRED_FIELDS)].tolist() == list(
        AIRR_REQUIRED_FIELDS
    )
    assert written.columns[
        len(AIRR_REQUIRED_FIELDS) : len(AIRR_REQUIRED_FIELDS) + 5
    ].tolist() == [
        "cell_id",
        "clone_id",
        "locus",
        "c_call",
        "umi_count",
    ]
    by_contig = written.set_index("sequence_id")
    assert by_contig.loc["cell0_contig_1", "cell_id"] == "cell0"
    assert by_contig.loc["cell0_contig_1", "clone_id"] == "clonotype_1"
    assert by_contig.loc["cell5_contig_2", "clone_id"] == "clonotype_2"
    assert by_contig.loc["cell0_contig_1", "productive"] == "T"
    assert by_contig.loc["cell0_contig_1", "junction"] == "TGTGCTGTGGCC"
    plain = store.repertoire.export_airr(
        receptors, tmp_path / "plain.tsv", fields=["junction_aa", "v_call"]
    )
    assert plain.rows == len(CLONAL_ROWS)
    columns = _read(tmp_path / "plain.tsv").columns.tolist()
    assert "clone_id" not in columns and "umi_count" not in columns
    assert columns[len(AIRR_REQUIRED_FIELDS) :] == ["cell_id"]


def test_export_repeats_round_trip_through_an_import(tmp_path) -> None:
    store = receptor_store(tmp_path)
    cells = store.snapshot_cell_selection()
    tcr = write_lines(tmp_path, "tcr.csv", CELLRANGER_HEADER, TCR_ROWS)
    bcr = write_lines(tmp_path, "bcr.csv", CELLRANGER_HEADER, BCR_ROWS)
    # The TCR rows name a barcode outside the store, about which the shared
    # join of barcodes to cells warns.
    with pytest.warns(UserWarning, match="match no cell of the store"):
        receptors = store.repertoire.import_receptors([tcr, bcr], cell_selection=cells)
    path = tmp_path / "both.tsv.gz"
    written = store.repertoire.export_airr(receptors, path)
    exported = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False)
    assert written.rows == len(exported)
    assert written.path == path
    # Contig IDs that the TCR and BCR files share get a suffix, so every
    # sequence_id is unique.
    assert exported["sequence_id"].is_unique
    again = store.repertoire.import_receptors(path, cell_selection=cells)
    first = store.repertoire.load_receptors(receptors).cells
    second = store.repertoire.load_receptors(again).cells
    for column in (
        "receptor_type",
        "receptor_subtype",
        "chain_pairing",
        "VDJ_1_junction_aa",
    ):
        pd.testing.assert_series_equal(first[column], second[column], check_names=False)


def test_export_suffixes_never_repeat_an_id(tmp_path) -> None:
    store = receptor_store(tmp_path)
    # The TCR file already names a contig X_2, the suffix that the repeated X
    # of the BCR file would take.
    tcr = write_lines(
        tmp_path,
        "tcr.csv",
        CELLRANGER_HEADER,
        [
            "cell0,true,X,true,500,TRA,TRAV1,,TRAJ1,TRAC,true,true,CAVA,TGTGCTGTGGCC,90,9,ct1,ct1_1",
            "cell0,true,X_2,true,500,TRB,TRBV1,,TRBJ1,TRBC1,true,true,CASSA,TGTGCCAGCAGCGCC,80,8,ct1,ct1_2",
        ],
    )
    bcr = write_lines(
        tmp_path,
        "bcr.csv",
        CELLRANGER_HEADER,
        [
            "cell1,true,X,true,500,IGH,IGHV1,,IGHJ1,IGHM,true,true,CARW,TGTGCGAGATGG,500,20,cb1,cb1_1",
        ],
    )
    receptors = store.repertoire.import_receptors(
        [tcr, bcr], cell_selection=store.snapshot_cell_selection()
    )
    path = tmp_path / "ids.tsv"
    assert store.repertoire.export_airr(receptors, path).rows == 3
    assert sorted(_read(path)["sequence_id"]) == ["X", "X_2", "X_3"]


def test_export_keeps_only_chains_on_request(tmp_path) -> None:
    rows = CLONAL_ROWS + [
        "cell7,true,cell7_contig_1,true,500,TRB,TRBV9,,TRBJ9,TRBC1,true,false,CASSQ,TGTGCCAGCAGCCAG,10,1,ct9,ct9_1",
    ]
    store, receptors = clonal_receptors(tmp_path, rows)
    everything = store.repertoire.export_airr(receptors, tmp_path / "all.tsv")
    chains = store.repertoire.export_airr(
        receptors, tmp_path / "chains.tsv", chains_only=True
    )
    assert everything.rows == chains.rows + 1
    assert "cell7_contig_1" not in set(_read(tmp_path / "chains.tsv")["sequence_id"])


def test_export_refuses_other_sources_and_arguments(tmp_path) -> None:
    store, receptors = clonal_receptors(tmp_path, CLONAL_ROWS)
    clonotypes = store.repertoire.clonotypes(receptors)
    expansion = store.clones.expansion(clonotypes)
    with pytest.raises(ValueError, match="immune_receptors or clonotypes artifact"):
        store.repertoire.export_airr(expansion, tmp_path / "x.tsv")
    with pytest.raises(TypeError, match="source must be an ArtifactRef"):
        store.repertoire.export_airr("receptors", tmp_path / "x.tsv")
    with pytest.raises(TypeError, match="path must be a path"):
        store.repertoire.export_airr(receptors, 5)
    with pytest.raises(TypeError, match="chains_only must be a boolean"):
        store.repertoire.export_airr(receptors, tmp_path / "x.tsv", chains_only=1)
    with pytest.raises(ValueError, match="store no field"):
        store.repertoire.export_airr(receptors, tmp_path / "x.tsv", fields=["sequence"])
    with pytest.raises(TypeError, match="fields must be a sequence"):
        store.repertoire.export_airr(receptors, tmp_path / "x.tsv", fields="v_call")


def test_the_writer_writes_a_file_one_block_at_a_time(tmp_path) -> None:
    path = tmp_path / "blocks.tsv.gz"
    # Text stored once per distinct value: c1 and c2, coded 0 and 1.
    cells = encode_text(["c2", "c1", None])
    with AirrRearrangementWriter(
        path, ["cell_id", "umi_count", "v_identity"], whole={"v_identity"}
    ) as writer:
        assert writer.columns == (
            *AIRR_REQUIRED_FIELDS,
            "cell_id",
            "umi_count",
            "v_identity",
        )
        frame = pd.DataFrame(
            {
                "sequence_id": ["a"],
                "cell_id": ["c0"],
                "umi_count": pd.array([3], dtype="Int64"),
                "v_identity": [2.0],
                "junction": ["TGT"],
            }
        )
        assert writer.write(frame) == 1
        block = {
            "sequence_id": np.array(["b", "c", "d"], dtype=object),
            "cell_id": cells,
            "umi_count": pd.array([None, -7, 2**63 - 1], dtype="Int64"),
            "v_identity": np.array([np.nan, 1.0, -3.0]),
            "productive": pd.array([True, None, False], dtype="boolean"),
        }
        assert writer.write(block) == 3
        empty = {name: np.empty(0) for name in ("sequence_id", *writer.columns[-3:])}
        assert writer.write(empty) == 0
        assert writer.n_rows == 4 and not writer.closed
    assert writer.closed
    writer.close()
    with pytest.raises(ValueError, match="writer is closed"):
        writer.write(block)
    written = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False)
    assert written.columns.tolist() == list(writer.columns)
    assert written["sequence_id"].tolist() == ["a", "b", "c", "d"]
    assert written["cell_id"].tolist() == ["c0", "c2", "c1", ""]
    assert written["umi_count"].tolist() == ["3", "", "-7", "9223372036854775807"]
    assert written["v_identity"].tolist() == ["2", "", "1", "-3"]
    assert written["productive"].tolist() == ["", "T", "", "F"]
    assert written["junction"].tolist() == ["TGT", "", "", ""]
    assert written["sequence"].tolist() == ["", "", "", ""]


def test_the_writer_refuses_blocks_without_their_columns(tmp_path) -> None:
    with pytest.raises(TypeError, match="path must be a path"):
        AirrRearrangementWriter(3)
    path = tmp_path / "refused.tsv"
    with AirrRearrangementWriter(path, ["cell_id"]) as writer:
        with pytest.raises(ValueError, match="need a sequence_id"):
            writer.write({"cell_id": ["c1"]})
        with pytest.raises(ValueError, match=r"have no column \['cell_id'\]"):
            writer.write({"sequence_id": ["s1"]})
        with pytest.raises(ValueError, match="differ in length"):
            writer.write({"sequence_id": ["s1", "s2"], "cell_id": ["c1"]})
        # A DataFrame whose columns repeat a label is refused by name.
        repeated = pd.DataFrame(
            [["s1", "c1", "c2"]], columns=["sequence_id", "cell_id", "cell_id"]
        )
        with pytest.raises(
            ValueError, match=r"The block's columns name \['cell_id'\] more than once"
        ):
            writer.write(repeated)
    assert path.read_text() == "\t".join([*AIRR_REQUIRED_FIELDS, "cell_id"]) + "\n"


@pytest.mark.parametrize("python_kernels", [False, True])
def test_the_writer_writes_values_as_they_are(
    tmp_path, monkeypatch, python_kernels
) -> None:
    if python_kernels:
        use_python_kernels(monkeypatch, airr_writer)
    path = tmp_path / "unquoted.tsv"
    # Double quotes at the start, within and at the end, ', @, # and text
    # beyond ASCII: the AIRR file format quotes no value.
    ids = np.array(['"a', 'q"x', 'b""', "o'k", "@c#", "é"], dtype=object)
    cells = encode_text(['"c1', None, "c1", "c'2", "c'2", "c1"])
    with AirrRearrangementWriter(path, ["cell_id", "c_call"]) as writer:
        writer.write({"sequence_id": ids, "cell_id": cells, "c_call": ids})
    empty = "\t" * (len(AIRR_REQUIRED_FIELDS) - 1)
    rows = path.read_bytes().decode("utf-8").split("\n", 1)[1]
    assert rows == (
        f'"a{empty}\t"c1\t"a\n'
        f'q"x{empty}\t\tq"x\n'
        f'b""{empty}\tc1\tb""\n'
        f"o'k{empty}\tc'2\to'k\n"
        f"@c#{empty}\tc'2\t@c#\n"
        f"é{empty}\tc1\té\n"
    )
    # Read without quoting, as the format asks, each value is as written.
    written = _read(path)
    assert written["sequence_id"].tolist() == ids.tolist()
    assert written["c_call"].tolist() == ids.tolist()
    assert written["cell_id"].tolist() == ['"c1', "", "c1", "c'2", "c'2", "c1"]
    # A double quote that starts a value is counted on its own: in "a, the
    # same call and the cell "c1, which hold no other such character. The
    # other characters are in four IDs, the same four calls and two cells.
    assert writer.n_leading_quotes == 3
    assert writer.n_discouraged == 10


def test_values_the_format_advises_against_warn_outside_phred_scores(
    tmp_path,
) -> None:
    table = pd.DataFrame(
        {
            "sequence_id": ["s1", "s2", "s3"],
            "v_call": ["IGHV1@2", "IGHV1", "IGHV#3"],
            "junction_aa": ["CAR'W", 'CAR"W', "CARW"],
            # Phred scores, ASCII 33 to 126, hold these characters by the
            # format's own encoding, but one that starts with a double quote
            # is counted, as in any field.
            "quality": ["II#@\"'", "IIII", '"@@@'],
            "quality_alignment": ["#'\"@", "", "IIII"],
        }
    )
    with pytest.warns(DiagnosticWarning) as caught:
        summary = write_airr_rearrangements(table, tmp_path / "phred.tsv")
    assert summary.rows == 3
    assert [str(warning.message) for warning in caught] == [
        "1 value of quality starts" + LEADING_QUOTES,
        "4 values of v_call and junction_aa hold" + DISCOURAGED,
    ]
    assert [
        (warning.message.operation, warning.message.diagnostic, warning.message.value)
        for warning in caught
    ] == [
        ("write_airr_rearrangements", "leadingQuoteValues", 1),
        ("write_airr_rearrangements", "discouragedValues", 4),
    ]
    assert summary.diagnostics == {
        "contigs": 3,
        "renamedContigIds": 0,
        "leadingQuoteValues": 1,
        "discouragedValues": 4,
        "leadingQuoteFields": "quality",
        "discouragedFields": "v_call and junction_aa",
    }
    # Each count adds up over the blocks of a file, which the writer counts
    # without a warning of its own.
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with AirrRearrangementWriter(tmp_path / "scores.tsv", ["quality"]) as writer:
            writer.write({"sequence_id": ["s9"], "quality": ['@"#'], "d_call": ["D#1"]})
            writer.write({"sequence_id": ["t9"], "quality": ['"I'], "d_call": ["D'1"]})
            writer.write({"sequence_id": ["u9"], "quality": ['"J']})
    assert (writer.n_discouraged, writer.n_leading_quotes) == (2, 2)
    assert writer.diagnostics == {
        "contigs": 3,
        "leadingQuoteValues": 2,
        "discouragedValues": 2,
        "leadingQuoteFields": "quality",
        "discouragedFields": "d_call",
    }
    written = _read(tmp_path / "phred.tsv")
    for name in table.columns:
        assert written[name].tolist() == table[name].tolist()
    # A tab is no Phred score, so quality is refused for it as any field is.
    with pytest.raises(ValueError, match="1 value of quality, in contig 's2'"):
        write_airr_rearrangements(
            table.assign(quality=["II", "I\tI", "II"]), tmp_path / "tab.tsv"
        )


@pytest.mark.parametrize("character", ["\t", "\n", "\r"])
def test_tables_of_values_that_hold_a_tab_or_a_line_break_are_refused(
    tmp_path, character
) -> None:
    path = tmp_path / "refused.tsv"
    table = pd.DataFrame(
        {
            "sequence_id": ["s0", "s1", "s2", "s3"],
            "v_call": ["V0", f"V{character}1", "V2", f"V{character}{character}3"],
            "c_call": pd.Categorical(["C0", "C1", f"C{character}2", "C3"]),
            "umi_count": [1, 2, 3, 4],
        }
    )
    with pytest.raises(ValueError) as refused:
        write_airr_rearrangements(table, path)
    assert str(refused.value) == (
        "AIRR values must not hold a tab, a newline or a carriage return, which "
        "these values of the table do: 2 values of v_call, the first in contig "
        "'s1'; 1 value of c_call, in contig 's2'"
    )
    # An ID that holds one names itself, and a contig without an ID is named
    # by its empty ID, as the file would write it.
    ids = table.assign(sequence_id=["s0", "s1", f"s{character}2", "s3"])
    ids = ids.assign(v_call="V", c_call="C")
    with pytest.raises(ValueError) as refused:
        write_airr_rearrangements(ids, path)
    assert str(refused.value).endswith(
        f"1 value of sequence_id, in contig {'s' + character + '2'!r}"
    )
    unnamed = table.assign(sequence_id=["s0", None, "s2", "s3"], c_call="C")
    with pytest.raises(ValueError, match="2 values of v_call, the first in contig ''$"):
        write_airr_rearrangements(unnamed, path)
    # The fields come in the order of their first contigs, not of the file.
    later = table.assign(c_call=[f"C{character}0", "C1", "C2", "C3"])
    with pytest.raises(ValueError) as refused:
        write_airr_rearrangements(later, path)
    assert str(refused.value).endswith(
        "1 value of c_call, in contig 's0'; 2 values of v_call, the first in "
        "contig 's1'"
    )
    assert not path.exists()


def test_a_table_refusal_names_the_first_contig_of_a_later_chunk(
    tmp_path, monkeypatch
) -> None:
    # A table is checked three rows at a time, and the first value that holds
    # a tab is in the third chunk.
    monkeypatch.setattr(airr_writer, "_CHUNK_ROWS", 3)
    table = pd.DataFrame(
        {
            "sequence_id": [f"s{k}" for k in range(9)],
            "v_call": ["V"] * 7 + ["V\t7", "V\t8"],
        }
    )
    path = tmp_path / "chunks.tsv"
    with pytest.raises(
        ValueError, match="2 values of v_call, the first in contig 's7'$"
    ):
        write_airr_rearrangements(table, path)
    assert not path.exists()


@pytest.mark.parametrize("python_kernels", [False, True])
def test_the_writer_refuses_a_block_before_writing_any_of_it(
    tmp_path, monkeypatch, python_kernels
) -> None:
    if python_kernels:
        use_python_kernels(monkeypatch, airr_writer)
    path = tmp_path / "blocks.tsv"
    with AirrRearrangementWriter(path, ["cell_id"]) as writer:
        writer.write({"sequence_id": ["a"], "cell_id": ["c1"]})
        with pytest.raises(ValueError) as refused:
            writer.write(
                {
                    "sequence_id": np.array(["b", "c", "d"], dtype=object),
                    "cell_id": encode_text(["c1", "c\r2", "c\r2"]),
                }
            )
        writer.write({"sequence_id": ["e"], "cell_id": ["c3"]})
    assert str(refused.value) == (
        "AIRR values must not hold a tab, a newline or a carriage return, which "
        "these values of the block do: 2 values of cell_id, the first in contig 'c'"
    )
    empty = "\t" * (len(AIRR_REQUIRED_FIELDS) - 1)
    header = "\t".join([*AIRR_REQUIRED_FIELDS, "cell_id"])
    assert path.read_bytes().decode("utf-8") == (
        f"{header}\na{empty}\tc1\ne{empty}\tc3\n"
    )
    assert writer.n_rows == 2
    # The fields come in the order of their first contigs, not of the file.
    with AirrRearrangementWriter(tmp_path / "ordered.tsv", ["cell_id"]) as writer:
        with pytest.raises(ValueError) as refused:
            writer.write(
                {
                    "sequence_id": ["g", "h"],
                    "v_call": ["V", "V\n1"],
                    "cell_id": ["c\r6", "c7"],
                }
            )
    assert str(refused.value).endswith(
        "1 value of cell_id, in contig 'g'; 1 value of v_call, in contig 'h'"
    )
    # A contig without an ID is named by its empty ID.
    with AirrRearrangementWriter(tmp_path / "unnamed.tsv", ["cell_id"]) as writer:
        with pytest.raises(ValueError, match="1 value of cell_id, in contig ''$"):
            writer.write(
                {"sequence_id": encode_text(["f", None]), "cell_id": ["c4", "c\t5"]}
            )


def test_the_writer_renders_each_kind_of_column(tmp_path) -> None:
    path = tmp_path / "kinds.tsv"
    columns = ["a", "b", "c", "d", "e", "f", "g", "is_cell", "stop_codon"]
    with AirrRearrangementWriter(path, columns) as writer:
        writer.write(
            {
                "sequence_id": np.array(["s1", "s2", "s3"]),
                "a": np.array([-(2**63), 0, 9], dtype=np.int64),
                "b": np.array([1, 200, 65535], dtype=np.uint16),
                "c": np.array(["x", None, np.nan], dtype=object),
                "d": pd.Categorical(["p", None, "q"]),
                "e": np.array([0.5, np.nan, 1.0], dtype=np.float32),
                "f": np.array([True, False, True]),
                "g": np.array([2**64 - 1, 0, 1], dtype=np.uint64),
                "is_cell": np.array([True, False, True]),
                "stop_codon": encode_text(["TRUE", None, "0"]),
                "productive": pd.Series(["t", "F", ""]),
            }
        )
    written = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False)
    assert written["a"].tolist() == ["-9223372036854775808", "0", "9"]
    assert written["b"].tolist() == ["1", "200", "65535"]
    assert written["c"].tolist() == ["x", "", ""]
    assert written["d"].tolist() == ["p", "", "q"]
    assert written["e"].tolist() == ["0.5", "", "1.0"]
    assert written["f"].tolist() == ["True", "False", "True"]
    assert written["g"].tolist() == ["18446744073709551615", "0", "1"]
    assert written["is_cell"].tolist() == ["T", "F", "T"]
    assert written["stop_codon"].tolist() == ["T", "", "F"]
    assert written["productive"].tolist() == ["T", "F", ""]


def test_repeated_ids_take_the_next_free_suffix() -> None:
    ids = np.array(["A_2", "A", "B", "A", "A", "B", "A_3"], dtype=object)
    asked = []

    def ids_at(rows):
        asked.append(rows.tolist())
        return ids[rows]

    rows, names = suffix_repeated_ids(sequence_id_hashes(ids), ids_at)
    # A_2 and A_3 name other contigs, and A_4 the third A.
    assert rows.tolist() == [3, 4, 5]
    assert names.tolist() == ["A_4", "A_5", "B_2"]
    # The repeated IDs are read, then the IDs that a suffixed ID's hash names.
    assert asked == [[1, 2, 3, 4, 5], [0, 6]]

    def unread(rows):
        raise AssertionError("no ID repeats")

    unique = suffix_repeated_ids(sequence_id_hashes(["a", "b"]), unread)
    assert unique[0].tolist() == [] and unique[1].tolist() == []
    # IDs whose hashes collide stay apart.
    same = np.zeros(3, dtype=np.uint64)
    rows, names = suffix_repeated_ids(
        same, lambda rows: np.array(["a", "b", "a"])[rows]
    )
    assert rows.tolist() == [2] and names.tolist() == ["a_2"]
    rows, names = suffix_repeated_ids(same[:2], lambda rows: np.array(["a", "b"])[rows])
    assert rows.tolist() == [] and names.tolist() == []


@pytest.mark.parametrize(
    ("block_bytes", "chunk_bytes"), [(None, None), (1, None), (None, 16)]
)
def test_streamed_exports_match_the_exports_of_one_table(
    tmp_path, monkeypatch, block_bytes, chunk_bytes
) -> None:
    if chunk_bytes is not None:
        # Cell positions stored four to a chunk and offsets two, so blocks of
        # four contigs read their windows across stored chunks.
        monkeypatch.setattr(record_tables, "_RECORD_CHUNK_BYTES", chunk_bytes)
    store, receptors = _edge_receptors(tmp_path)
    clonotypes = store.repertoire.clonotypes(receptors)
    if block_bytes is not None:
        # One contig per block, so the repeats of each ID fall in other blocks.
        monkeypatch.setattr(repertoire_operations, "_EXPORT_BLOCK_BYTES", block_bytes)
    labels = store.repertoire.load_clonotypes(clonotypes).cells["clonotype"]
    cases = [
        ("edge.tsv", receptors, {"fields": EDGE_FIELDS}, EXPECTED_EDGE, 10),
        (
            "chains.tsv.gz",
            receptors,
            {"fields": EDGE_FIELDS, "chains_only": True},
            EXPECTED_EDGE_CHAINS,
            9,
        ),
        (
            "clonotypes.tsv",
            clonotypes,
            {"fields": ["v_call"]},
            EXPECTED_EDGE_CLONOTYPES.format(**labels.dropna().to_dict()),
            10,
        ),
        ("all.tsv.gz", receptors, {}, EXPECTED_EDGE_ALL, 10),
    ]
    for name, source, options, expected, n_contigs in cases:
        path = tmp_path / name
        assert store.repertoire.export_airr(source, path, **options).rows == n_contigs
        assert _text(path) == expected


def test_export_refuses_more_than_the_memory_budget(tmp_path, monkeypatch) -> None:
    store, receptors = _edge_receptors(tmp_path)
    path = tmp_path / "refused.tsv"
    monkeypatch.setattr(store, "memoryBytes", 1_000)
    with pytest.raises(MemoryError, match="Raise mem_budget"):
        store.repertoire.export_airr(receptors, path)
    assert not path.exists()
    # Within the budget of the blocks, the repeated IDs may not fit.
    monkeypatch.setattr(store, "memoryBytes", 10**9)
    monkeypatch.setattr(repertoire_operations, "_ID_BYTES", 10**9)
    with pytest.raises(MemoryError, match="for naming 5 repeated contig IDs"):
        store.repertoire.export_airr(receptors, path)
    assert not path.exists()


def test_export_names_missing_and_incomplete_sources(tmp_path) -> None:
    store, receptors = clonal_receptors(tmp_path, CLONAL_ROWS)
    clonotypes = store.repertoire.clonotypes(receptors)
    path = tmp_path / "refused.tsv"
    for source in (receptors, clonotypes):
        unsaved = ArtifactRef(
            scope=source.scope, kind=source.kind, artifact_id="f" * 64
        )
        with pytest.raises(KeyError, match="Artifact does not exist"):
            store.repertoire.export_airr(unsaved, path)
    # An import that stopped before it finished leaves incomplete receptors,
    # which the clonotypes read too.
    attributes = artifact_group(store.zw, receptors).attrs
    attributes["complete"] = False
    try:
        for source in (receptors, clonotypes):
            with pytest.raises(RuntimeError, match="Artifact is incomplete"):
                store.repertoire.export_airr(source, path)
    finally:
        attributes["complete"] = True
    attributes = artifact_group(store.zw, clonotypes).attrs
    attributes["complete"] = False
    try:
        with pytest.raises(RuntimeError, match="Artifact is incomplete"):
            store.repertoire.export_airr(clonotypes, path)
    finally:
        attributes["complete"] = True
    # Clonotypes whose receptors the store no longer holds.
    folder = tmp_path / "store.zarr" / inspect_artifact(store.zw, receptors).path
    folder.rename(folder.with_name(folder.name + "_moved"))
    with pytest.raises(KeyError, match="Artifact does not exist"):
        store.repertoire.export_airr(clonotypes, path)
    assert not path.exists()


@pytest.mark.slow
@pytest.mark.parametrize("source", ["receptors", "clonotypes"])
def test_a_refusal_comes_before_the_file_is_written(tmp_path, source) -> None:
    store, receptors = _edge_receptors(tmp_path)
    ref = (
        store.repertoire.clonotypes(receptors) if source == "clonotypes" else receptors
    )
    n_fields = len(artifact_group(store.zw, receptors).attrs["fields"])
    refused, path = tmp_path / "refused.tsv.gz", tmp_path / "export.tsv.gz"
    budget = store.memoryBytes
    store.memoryBytes = 1_000
    try:
        with pytest.raises(
            MemoryError,
            match=f"^Exporting the 10 contigs of 8 cells with {n_fields} fields",
        ):
            store.repertoire.export_airr(ref, refused, chains_only=True)
    finally:
        store.memoryBytes = budget
    # Only the export that ran created its file, which holds the 9 chains.
    assert not refused.exists()
    store.repertoire.export_airr(ref, path, chains_only=True)
    assert len(_read(path)) == 9


def test_measuring_finds_the_longest_value_of_each_field(tmp_path) -> None:
    store = receptor_store(tmp_path)
    header = "cell_id\tsequence_id\tlocus\tv_call\tj_call\tjunction_aa\tproductive\tumi_count\tv_identity\td_identity\tsequence"
    rows = [
        # A chain of an 8-base sequence and whole identities.
        "cell0\tc0_1\tIGH\tIGHV1\tIGHJ1\tCARW\tT\t3\t1\t123456\tACGTACGT",
        # A sequence of 50 bases beyond ASCII in a contig that is no chain,
        # and an identity that is not whole.
        "cell1\tc1_1\tIGH\tIGHV1\tIGHJ1\tCARW\tF\t2\t0.5\t\t" + "\u00e9" * 25,
        "cell2\tc2_1\tIGK\tIGKV1\tIGKJ1\tCQQY\tT\t1\t-2\t-7\tGG",
    ]
    path = write_lines(tmp_path, "airr.tsv", header, rows)
    receptors = store.repertoire.import_receptors(
        path, cell_selection=store.snapshot_cell_selection()
    )
    group = artifact_group(store.zw, receptors)
    fields = tuple(group.attrs["fields"])
    widths = {}
    for chains_only in (False, True):
        contigs = repertoire_operations._ExportContigs(
            group,
            fields,
            chains_only=chains_only,
            ledger=MemoryLedger(10**9, "Measuring"),
        )
        contigs.hold_text()
        contigs.measure(10**9, cells=_CELLS, clones=None)
        widths[chains_only] = {
            name: contigs.width(name)
            for name in ("sequence_id", "sequence", "umi_count", "productive")
            + ("v_identity", "d_identity")
        } | {"whole": contigs.whole}
    # The 25 two-byte characters are 50 bytes; without them, 8. Whole numbers
    # are written as integers with a sign: 123456 takes 7 bytes and 1 or -2
    # takes 2, and other numbers as repr writes them, in at most 24 bytes.
    assert widths[False] == {
        "sequence_id": 4,
        "sequence": 50,
        "umi_count": 19,
        "productive": 1,
        "v_identity": 24,
        "d_identity": 7,
        "whole": {"d_identity"},
    }
    assert widths[True] == {
        "sequence_id": 4,
        "sequence": 8,
        "umi_count": 19,
        "productive": 1,
        "v_identity": 2,
        "d_identity": 7,
        "whole": {"v_identity", "d_identity"},
    }
    # Only the chains' identities are whole, so they are written as integers.
    store.repertoire.export_airr(receptors, tmp_path / "chains.tsv", chains_only=True)
    store.repertoire.export_airr(receptors, tmp_path / "all.tsv")
    assert _read(tmp_path / "chains.tsv")["v_identity"].tolist() == ["1", "-2"]
    assert _read(tmp_path / "all.tsv")["v_identity"].tolist() == ["1.0", "0.5", "-2.0"]


def test_the_longest_value_sizes_the_blocks(tmp_path) -> None:
    store = receptor_store(tmp_path)
    header = (
        "cell_id\tsequence_id\tlocus\tv_call\tj_call\tjunction_aa\tproductive\tsequence"
    )
    rows = [
        f"cell{cell % 8}\tc{index}\tIGH\tIGHV1\tIGHJ1\tCARW\tT\tACGT"
        for index, cell in enumerate(range(40))
    ]
    plain = store.repertoire.import_receptors(
        write_lines(tmp_path, "short.tsv", header, rows),
        cell_selection=store.snapshot_cell_selection(),
    )
    rows[17] = rows[17].replace("\tACGT", "\t" + "A" * 20_000)
    long = store.repertoire.import_receptors(
        write_lines(tmp_path, "long.tsv", header, rows),
        cell_selection=store.snapshot_cell_selection(),
    )
    planned = {}
    for name, receptors in (("short", plain), ("long", long)):
        group = artifact_group(store.zw, receptors)
        contigs = repertoire_operations._ExportContigs(
            group,
            tuple(group.attrs["fields"]),
            chains_only=False,
            ledger=MemoryLedger(10**9, "Planning"),
        )
        contigs.hold_text()
        contigs.measure(10**9, cells=_CELLS, clones=None)
        planned[name] = contigs.plan_blocks(
            n_columns=20,
            cell_width=5,
            clone_width=None,
            block_bytes=100_000,
        )
    # One sequence of 20,000 bytes, read and rendered, leaves room for at
    # most two rows of 40,000 bytes in 100,000 bytes; short rows all fit.
    assert planned["short"] == 40 and planned["long"] <= 2


def test_rendered_rows_reach_the_file_in_bounded_writes(tmp_path, monkeypatch) -> None:
    # Compressing a write holds what it compresses, so the rows reach the
    # file a few bytes at a time.
    store, receptors = _edge_receptors(tmp_path)
    store.repertoire.export_airr(receptors, tmp_path / "whole.tsv")
    monkeypatch.setattr(airr_writer, "_WRITE_BYTES", 7)
    write = gzip.GzipFile.write
    sizes = []

    def recorded(handle, data):
        sizes.append(memoryview(data).nbytes)
        return write(handle, data)

    monkeypatch.setattr(gzip.GzipFile, "write", recorded)
    store.repertoire.export_airr(receptors, tmp_path / "pieces.tsv.gz")
    monkeypatch.undo()
    # After the header, no write holds more than 7 bytes.
    assert len(sizes) > 10 and max(sizes[1:]) == 7
    assert _text(tmp_path / "pieces.tsv.gz") == _text(tmp_path / "whole.tsv")


def test_repeated_ids_match_a_count_of_every_id(monkeypatch) -> None:
    # Hashes of one byte collide often, so most IDs are read as text.
    rng = np.random.default_rng(11)
    ids = np.asarray(
        [f"X{value}" for value in rng.integers(0, 40, size=2_000)]
        + [f"X{value}_2" for value in rng.integers(0, 40, size=50)],
        dtype=object,
    )
    rng.shuffle(ids)

    def weak(texts) -> np.ndarray:
        return np.asarray(
            [zlib.crc32(str(text).encode()) % 251 for text in texts], dtype=np.uint64
        )

    monkeypatch.setattr(airr_writer, "sequence_id_hashes", weak)
    rows, names = suffix_repeated_ids(weak(ids), lambda positions: ids[positions])
    # Each later occurrence takes the next suffix that no row holds and no
    # earlier occurrence took.
    expected_rows, expected_names = [], []
    taken = set(ids.tolist())
    seen: dict[str, int] = {}
    for row, text in enumerate(ids.tolist()):
        seen[text] = seen.get(text, 0) + 1
        if seen[text] == 1:
            continue
        number = seen[text]
        while f"{text}_{number}" in taken:
            number += 1
        taken.add(f"{text}_{number}")
        expected_rows.append(row)
        expected_names.append(f"{text}_{number}")
    assert rows.tolist() == expected_rows
    assert names.tolist() == expected_names


def test_every_export_read_decodes_one_chunk_at_a_time(tmp_path, monkeypatch) -> None:
    # The checks count one decoded chunk of each array read, which zarr's
    # default concurrency would exceed for arrays of several chunks.
    store, receptors = _edge_receptors(tmp_path)
    clonotypes = store.repertoire.clonotypes(receptors)
    getitem = zarr.Array.__getitem__
    limits = []

    def recorded(array, selection):
        limits.append(
            (array.path.rsplit("/", 1)[-1], zarr.config.get("async.concurrency"))
        )
        return getitem(array, selection)

    monkeypatch.setattr(zarr.Array, "__getitem__", recorded)
    store.repertoire.export_airr(clonotypes, tmp_path / "x.tsv", chains_only=True)
    monkeypatch.undo()
    names = {name for name, _limit in limits}
    assert {"codes", "clonotype_ids", "contig_cells", "contig_chain"} <= names
    assert {"contig_sequence_id", "contig_v_call_values", "contig_umi_count"} <= names
    assert {
        limit
        for name, limit in limits
        if name.startswith(("contig_", "codes", "clonotype_ids"))
    } == {1}
    assert zarr.config.get("async.concurrency") != 1


def test_categorical_logical_values_are_written_as_flags(tmp_path) -> None:
    # A table read with categories may hold booleans as categories.
    path = tmp_path / "categories.tsv"
    table = pd.DataFrame(
        {
            "sequence_id": ["s1", "s2", "s3"],
            "productive": pd.Categorical([True, None, False]),
            "rev_comp": pd.Categorical(["T", "f", None]),
        }
    )
    assert write_airr_rearrangements(table, path).rows == 3
    written = _read(path)
    assert written["productive"].tolist() == ["T", "", "F"]
    assert written["rev_comp"].tolist() == ["T", "F", ""]


_LONG = 20_000
_LONG_HEADER = (
    "cell_id\tsequence_id\tlocus\tv_call\tj_call\tjunction_aa\tproductive\tsequence"
)


def _long_files(folder, kind: str) -> list:
    """200 contigs of the eight cells, each holding one value of 20,000 bytes.

    Long IDs come in two files of 100 contigs that name them alike, as the
    TCR and BCR files of one cell do, so every ID of the second is named again.
    """
    rows = []
    for index in range(200):
        sequence_id = f"c{index}"
        junction, sequence = "CARW", "ACGT"
        if kind == "text":
            # One distinct value, stored once and written in every row.
            junction = "C" + "A" * _LONG + "F"
        elif kind == "ragged":
            sequence = "ACGT" * (_LONG // 4)
        else:
            sequence_id = f"{index % 100:05d}" + "x" * _LONG
        rows.append(
            f"cell{index % 8}\t{sequence_id}\tIGH\tIGHV1\tIGHJ1\t{junction}\tT\t{sequence}"
        )
    if kind != "ids":
        return [write_lines(folder, "long.tsv", _LONG_HEADER, rows)]
    return [
        write_lines(folder, "first.tsv", _LONG_HEADER, rows[:100]),
        write_lines(folder, "second.tsv", _LONG_HEADER, rows[100:]),
    ]


@pytest.mark.parametrize(
    "kind",
    [
        "text",
        pytest.param("ragged", marks=pytest.mark.slow),
        pytest.param("ids", marks=pytest.mark.slow),
    ],
)
def test_exports_of_long_values_name_each_contig_once(tmp_path, kind) -> None:
    store = receptor_store(tmp_path)
    receptors = store.repertoire.import_receptors(
        _long_files(tmp_path, kind), cell_selection=store.snapshot_cell_selection()
    )
    path = tmp_path / "long_export.tsv"
    store.repertoire.export_airr(receptors, path)
    written = _read(path)
    assert len(written) == 200 and written["sequence_id"].is_unique


def test_receptors_without_contigs_export_their_header(tmp_path) -> None:
    store = receptor_store(tmp_path)
    elsewhere = [
        "elsewhere,true,e_contig_1,true,500,TRA,TRAV1,,TRAJ1,TRAC,true,true,CAVA,TGTGCTGTGGCC,90,9,ct1,ct1_1"
    ]
    with pytest.warns(UserWarning, match="match no cell of the store"):
        receptors = store.repertoire.import_receptors(
            write_lines(tmp_path, "none.csv", CELLRANGER_HEADER, elsewhere),
            cell_selection=store.snapshot_cell_selection(),
        )
    clonotypes = store.repertoire.clonotypes(receptors)
    for source, name in ((receptors, "none.tsv.gz"), (clonotypes, "none.tsv")):
        assert (
            store.repertoire.export_airr(source, tmp_path / name, chains_only=True).rows
            == 0
        )
        header = _text(tmp_path / name)
        assert header.endswith("\n") and header.count("\n") == 1
        assert header.split("\t")[: len(AIRR_REQUIRED_FIELDS)] == list(
            AIRR_REQUIRED_FIELDS
        )


def test_the_cells_ids_are_packed_for_the_export(tmp_path) -> None:
    store, receptors = _edge_receptors(tmp_path)
    packed, longest, order = store._export_cell_ids(
        MemoryLedger(10**9, "Reading"), receptors, 8, 1, "source"
    )
    assert bytes(packed.data) == b"".join(f"cell{k}".encode() for k in range(8))
    assert packed.offsets.tolist() == list(range(0, 45, 5)) and longest == 5
    # A store without source rows is in its file's order already.
    assert order is None
    # Rows that claim the file rows of a shuffle are written by those rows,
    # or in store order.
    claimed = _claimed(tmp_path / "store.zarr")
    for cell_order, expected in (("source", _SOURCE_CELLS), ("stored", None)):
        ledger = MemoryLedger(10**9, "Reading")
        packed, _, order = claimed._export_cell_ids(ledger, receptors, 8, 1, cell_order)
        assert bytes(packed.data) == b"".join(f"cell{k}".encode() for k in range(8))
        if expected is None:
            assert order is None
        else:
            assert order.tolist() == expected
            # The order stays held beside the packed IDs, the offsets of
            # nine and 40 bytes of text.
            assert ledger.held_bytes == 8 * 8 + 8 * 9 + 40

    class Recording(MemoryLedger):
        """A ledger that notes each peak it checks."""

        def __init__(self) -> None:
            super().__init__(10**9, "Reading")
            self.peaks: list[tuple[str, int]] = []

        def peak(self, item, nbytes, *, remedy=None):
            self.peaks.append((item, int(nbytes)))
            super().peak(item, nbytes, remedy=remedy)

    # Finding the file's order holds each of the eight cells' source row,
    # its place in the sort and the order, 8 bytes each; store order finds
    # nothing.
    finding = "the cells' order in the imported file"
    for cell_order, peaks in (("source", [(finding, 3 * 8 * 8)]), ("stored", [])):
        recording = Recording()
        claimed._export_cell_ids(recording, receptors, 8, 1, cell_order)
        assert [peak for peak in recording.peaks if peak[0] == finding] == peaks


def test_packing_text_counts_each_slice_and_their_join() -> None:
    # 60 values of 1,000 characters beyond ASCII, 1,997 bytes each, in
    # chunks of two rows, so joining the packed slices outweighs any slice.
    values = np.asarray([f"{k:03d}" + "é" * 997 for k in range(60)])
    array = zarr.create_array(
        store=zarr.storage.MemoryStore(), shape=(60,), chunks=(2,), dtype=values.dtype
    )
    array[:] = values
    ledgers = []

    def pack(limit):
        ledgers.append(MemoryLedger(limit, "Packing"))
        return repertoire_operations._packed_text(
            ledgers[-1], array, None, 1, item="the values"
        )

    refusals, (packed, longest) = climb_refusals(pack, at_needs=True)
    # The offsets are refused first, then each slice as it is packed beside
    # the slices before it, and then their join, so the climb passes a step
    # for each slice.
    assert len(refusals) > 60
    assert bytes(packed.data).decode("utf-8") == "".join(values.tolist())
    assert longest == 1_997


def _edge_contigs(store, receptors, limit, fields=("sequence_id", "v_call")):
    """The edge receptors' contigs of some fields, read within ``limit``."""
    return repertoire_operations._ExportContigs(
        artifact_group(store.zw, receptors),
        fields,
        chains_only=False,
        ledger=MemoryLedger(limit, "Exporting"),
    )


@pytest.mark.parametrize("wider", [0, 2**20])
def test_measuring_is_checked_with_a_span_of_contigs(
    tmp_path, monkeypatch, wider
) -> None:
    store, receptors = _edge_receptors(tmp_path)
    stored = repertoire_operations._stored_chunk_bytes

    def model(array):
        # The bytes of the ragged fields, which measuring reads to check
        # each value, may come in stored chunks larger than their offsets'.
        name = str(array.path).rsplit("/", 1)[-1]
        chunk = stored(array)
        if name in ("contig_sequence_id", "contig_sequence"):
            chunk += wider
        return chunk

    monkeypatch.setattr(repertoire_operations, "_stored_chunk_bytes", model)
    fields = ("sequence_id", "sequence", "v_identity", "d_identity")

    def measured(limit):
        contigs = _edge_contigs(store, receptors, limit, fields)
        contigs.measure(10**9, cells=_CELLS, clones=None)
        return contigs

    refusals, contigs = climb_refusals(measured)
    # The span is checked once, before it reads, beside a stored chunk of the
    # arrays it reads, which the larger chunks of the ragged fields' bytes
    # raise; the longest ID is cell5_contig_1.
    assert [error.item for error in refusals] == [
        "measuring the widest value of each field"
    ]
    assert refusals[0].needed_bytes > wider
    assert contigs.width("sequence_id") == 14


def test_hashing_the_ids_is_checked_with_the_hashes(tmp_path) -> None:
    store, receptors = _edge_receptors(tmp_path)

    def scan(limit):
        contigs = _edge_contigs(store, receptors, 10**9, ("sequence_id",))
        contigs.measure(10**9, cells=_CELLS, clones=None)
        contigs.ledger.budget = limit
        return contigs.scan(10**9)

    # The hashes of the ten contigs are held first, then a block of all ten
    # IDs is checked as they are decoded and hashed beside the window of
    # their offsets and a stored chunk of the IDs' arrays.
    refusals, (hashes, _block_rows) = climb_refusals(scan, at_needs=True)
    assert [error.item for error in refusals] == [
        "the hashes of the contigs' IDs",
        "hashing a block of the contigs' IDs",
    ]
    assert np.array_equal(hashes, scan(10**9)[0]) and len(hashes) == 10


def test_renamed_ids_stay_held_while_the_blocks_are_written(
    tmp_path, monkeypatch
) -> None:
    store, receptors = _edge_receptors(tmp_path)
    plan = repertoire_operations._ExportContigs.plan_blocks
    held = []

    def recorded(contigs, **options):
        held.append(contigs.ledger.charged)
        return plan(contigs, **options)

    monkeypatch.setattr(repertoire_operations._ExportContigs, "plan_blocks", recorded)
    store.repertoire.export_airr(receptors, tmp_path / "named.tsv")
    monkeypatch.setattr(repertoire_operations, "_ID_BYTES", 1_200)
    store.repertoire.export_airr(receptors, tmp_path / "renamed.tsv")
    # X_3, X_4 and Z_3 stay held with their new names, 1,000 bytes more each.
    assert held[1] - held[0] == 3 * 1_000


class _StoredRows:
    """An array of six rows in chunks of two, which notes what it held at each read."""

    chunks = (2,)
    shape = (6,)

    def __init__(self) -> None:
        self.values = np.arange(6)
        self.previous: weakref.ref | None = None
        self.held_at_read: list[bool] = []

    def __getitem__(self, selection):
        out = self.values[selection].copy()
        if len(out):
            self.held_at_read.append(
                self.previous is not None and self.previous() is not None
            )
            self.previous = weakref.ref(out)
        return out


def test_a_window_lets_go_of_its_chunk_before_reading_the_next() -> None:
    stored = _StoredRows()
    window = repertoire_operations._Window(stored)
    assert [window.read(start, start + 2).tolist() for start in (0, 2, 4)] == [
        [0, 1],
        [2, 3],
        [4, 5],
    ]
    # Each chunk is read once, and the one before is gone by then.
    assert stored.held_at_read == [False, False, False]


def test_a_block_is_let_go_before_the_next_is_read(tmp_path, monkeypatch) -> None:
    # Contigs of small chunks, one per block, so every block reads its windows.
    monkeypatch.setattr(record_tables, "_RECORD_CHUNK_BYTES", 16)
    monkeypatch.setattr(repertoire_operations, "_EXPORT_BLOCK_BYTES", 1)
    store, receptors = _edge_receptors(tmp_path)
    written: list[weakref.ref] = []
    alive: list[bool] = []
    write = airr_writer.AirrRearrangementWriter.write
    read = repertoire_operations._Window.read

    def recorded_write(writer, block):
        written.append(weakref.ref(block["sequence_id"].data))
        return write(writer, block)

    def recorded_read(window, start, stop):
        if written:
            alive.append(written[-1]() is not None)
        return read(window, start, stop)

    monkeypatch.setattr(airr_writer.AirrRearrangementWriter, "write", recorded_write)
    monkeypatch.setattr(repertoire_operations._Window, "read", recorded_read)
    assert store.repertoire.export_airr(receptors, tmp_path / "blocks.tsv").rows == 10
    # Ten blocks were written, and no block was held while the next was read.
    assert len(written) == 10 and len(alive) > 10 and not any(alive)


def test_clonotypes_hold_their_codes_and_labels_while_blocks_are_written(
    tmp_path, monkeypatch
) -> None:
    store, receptors = _edge_receptors(tmp_path)
    clonotypes = store.repertoire.clonotypes(receptors)
    plan = repertoire_operations._ExportContigs.plan_blocks
    held = []

    def recorded(contigs, **options):
        held.append(contigs.ledger.charged)
        return plan(contigs, **options)

    monkeypatch.setattr(repertoire_operations._ExportContigs, "plan_blocks", recorded)
    store.repertoire.export_airr(receptors, tmp_path / "receptors.tsv")
    store.repertoire.export_airr(clonotypes, tmp_path / "clonotypes.tsv")
    labels = store.repertoire.load_clonotypes(clonotypes).clonotypes["clonotype"]
    # Each of the eight cells' int32 code, and the labels as packed bytes
    # with their offsets.
    packed = sum(len(str(label).encode()) for label in labels)
    assert held[1] - held[0] == 4 * 8 + 8 * (len(labels) + 1) + packed


def test_the_export_warns_of_discouraged_characters_and_repeated_ids(
    tmp_path, monkeypatch
) -> None:
    store, receptors = _edge_receptors(tmp_path)
    with collect_warnings() as messages:
        whole = store.repertoire.export_airr(receptors, tmp_path / "all.tsv")
        # One contig per block names the same fields in the file's order.
        monkeypatch.setattr(repertoire_operations, "_EXPORT_BLOCK_BYTES", 1)
        blocks = store.repertoire.export_airr(receptors, tmp_path / "blocks.tsv")
    # The second and third X and the second Z take suffixes; a V call holds
    # @, a constant gene call starts with a double quote and holds ' and #,
    # and a clonotype ID holds a double quote past its first character.
    assert list(messages) == 2 * [
        "3 contig IDs repeat; their later occurrences are written with a suffix "
        "such as _2",
        "1 value of c_call starts" + LEADING_QUOTES,
        "3 values of v_call, c_call and raw_clonotype_id hold" + DISCOURAGED,
    ]
    assert (
        whole.diagnostics
        == blocks.diagnostics
        == {
            "contigs": whole.rows,
            "renamedContigIds": 3,
            "leadingQuoteValues": 1,
            "discouragedValues": 3,
            "leadingQuoteFields": "c_call",
            "discouragedFields": "v_call, c_call and raw_clonotype_id",
        }
    )
    # The warnings are DiagnosticWarnings of the export, which a reader can
    # filter and whose numbers the summary holds.
    with pytest.warns(DiagnosticWarning) as caught:
        store.repertoire.export_airr(receptors, tmp_path / "again.tsv")
    assert [warning.message.diagnostic for warning in caught] == [
        "renamedContigIds",
        "leadingQuoteValues",
        "discouragedValues",
    ]
    assert {warning.message.operation for warning in caught} == {"export_airr"}


# T cell rows with tabs in three V calls, two of one value and one of two
# tabs, a newline in two constant gene calls and a carriage return in one ID,
# all of which the AIRR format forbids within a value; the contig with the
# carriage return is not a chain. Stored
# four contigs to a chunk of cells and 16 bytes to a chunk of IDs, the first
# span's IDs take three pieces, the carriage return in the third, and the V
# calls hold a tab in both spans.
FORBIDDEN_TCR = [
    'cell0,true,x_contig_1,true,500,TRA,"TRAV1\tB",,TRAJ1,TRAC,true,true,CAVA,TGTGCTGTGGCC,90,9,ct1,ct1_1',
    "cell0,true,x_contig_2,true,500,TRB,TRBV1,,TRBJ1,TRBC1,true,true,CASSA,TGTGCCAGCAGCGCC,80,8,ct1,ct1_2",
    'cell1,true,y_contig_1,true,500,TRB,TRBV2,,TRBJ2,"TR\nBC1",true,true,CASSB,TGTGCCAGCAGCGCA,80,8,ct2,ct2_1',
    'cell2,true,"z_con\rtig_1",true,500,TRA,"TRAV1\tB",,TRAJ2,"TR\nBC1",true,false,CAVB,TGTGCTGTGGCA,60,6,ct3,ct3_1',
    "cell3,true,w_contig_1,true,500,TRB,TRBV3,,TRBJ3,TRBC1,true,true,CASSC,TGTGCCAGCAGCTGT,70,7,ct4,ct4_1",
    'cell4,true,v_contig_1,true,500,TRA,"TRAV4\t\tD",,TRAJ4,TRAC,true,true,CAVD,TGTGCTGTGGAT,50,5,ct5,ct5_1',
]
_FORBIDDEN = (
    "AIRR values must not hold a tab, a newline or a carriage return, which these "
    "values of the contigs do: "
)


def _forbidden_receptors(tmp_path):
    store = receptor_store(tmp_path)
    receptors = store.repertoire.import_receptors(
        write_lines(tmp_path, "tcr.csv", CELLRANGER_HEADER, FORBIDDEN_TCR),
        cell_selection=store.snapshot_cell_selection(),
    )
    return store, receptors


@pytest.mark.parametrize(
    ("source", "chunk_bytes"),
    [("receptors", None), ("clonotypes", None), ("receptors", 16)],
)
def test_export_refuses_values_the_format_forbids_before_the_file(
    tmp_path, monkeypatch, source, chunk_bytes
) -> None:
    if chunk_bytes is not None:
        # Contigs stored four to a chunk of cells and IDs 16 bytes to a chunk,
        # so measuring reads spans of four contigs and IDs in pieces.
        monkeypatch.setattr(record_tables, "_RECORD_CHUNK_BYTES", chunk_bytes)
    store, receptors = _forbidden_receptors(tmp_path)
    ref = (
        store.repertoire.clonotypes(receptors) if source == "clonotypes" else receptors
    )
    path = tmp_path / "refused.tsv.gz"
    cases = [
        (
            {},
            "3 values of v_call, the first in contig 'x_contig_1'; 2 values of "
            "c_call, the first in contig 'y_contig_1'; 1 value of sequence_id, in "
            "contig 'z_con\\rtig_1'",
        ),
        # Only the chains are written, and z_con\rtig_1 is no chain.
        (
            {"chains_only": True},
            "2 values of v_call, the first in contig 'x_contig_1'; 1 value of "
            "c_call, in contig 'y_contig_1'",
        ),
        (
            {"fields": ["umi_count"]},
            "1 value of sequence_id, in contig 'z_con\\rtig_1'",
        ),
    ]
    for options, found in cases:
        with pytest.raises(ValueError) as refused:
            store.repertoire.export_airr(ref, path, **options)
        assert str(refused.value) == _FORBIDDEN + found
        assert not path.exists()
    # Without the fields that hold them, the five chains are written.
    assert (
        store.repertoire.export_airr(
            ref, path, chains_only=True, fields=["umi_count", "j_call"]
        ).rows
        == 5
    )


def test_a_chains_only_refusal_names_the_first_chain_that_holds_the_value(
    tmp_path,
) -> None:
    # a_1 is no chain, so the first chain with a V call of a tab is a_2.
    rows = [
        "cell0,true,a_1,true,500,TRA,TRAV2,,TRAJ1,TRAC,true,false,CAVA,TGTGCT,80,8,ct1,ct1_1",
        'cell0,true,a_2,true,500,TRB,"TRBV1\tB",,TRBJ1,TRBC1,true,true,CASSA,TGTGCC,80,8,ct1,ct1_1',
    ]
    store = receptor_store(tmp_path)
    receptors = store.repertoire.import_receptors(
        write_lines(tmp_path, "tcr.csv", CELLRANGER_HEADER, rows),
        cell_selection=store.snapshot_cell_selection(),
    )
    path = tmp_path / "chains.tsv"
    with pytest.raises(ValueError) as refused:
        store.repertoire.export_airr(receptors, path, chains_only=True)
    assert str(refused.value) == _FORBIDDEN + "1 value of v_call, in contig 'a_2'"
    assert not path.exists()


def test_ragged_values_of_discouraged_characters_are_written_and_counted(
    tmp_path,
) -> None:
    # IDs and sequences, which each contig stores as its own bytes, may hold
    # @, # and quotes, which are written as they are, not refused.
    store = receptor_store(tmp_path)
    header = (
        "cell_id\tsequence_id\tlocus\tv_call\tj_call\tjunction_aa\tproductive\tsequence"
    )
    rows = [
        "cell0\tc0#1\tIGH\tIGHV1\tIGHJ1\tCARW\tT\tAC@GT",
        "cell1\tc1_1\tIGH\tIGHV1\tIGHJ1\tCARW\tT\tACGT",
        "cell2\t\"c2'1\tIGK\tIGKV1\tIGKJ1\tCQQY\tT\tGG",
    ]
    receptors = store.repertoire.import_receptors(
        write_lines(tmp_path, "airr.tsv", header, rows),
        cell_selection=store.snapshot_cell_selection(),
    )
    with collect_warnings() as messages:
        written = store.repertoire.export_airr(receptors, tmp_path / "ragged.tsv")
    assert written.rows == 3
    exported = _read(tmp_path / "ragged.tsv")
    assert exported["sequence_id"].tolist() == ["c0#1", "c1_1", "\"c2'1"]
    assert exported["sequence"].tolist() == ["AC@GT", "ACGT", "GG"]
    # One ID starts with a double quote; it and another hold ' and #, and a
    # sequence @.
    assert list(messages) == [
        "1 value of sequence_id starts" + LEADING_QUOTES,
        "3 values of sequence_id and sequence hold" + DISCOURAGED,
    ]


def test_export_refuses_cell_ids_and_labels_the_format_forbids(tmp_path) -> None:
    # Cells whose IDs hold a tab within them, as the store holds them.
    store = write_cells_store(tmp_path / "store.zarr", ["ce\tll0", "cell1"])
    rows = [
        '"ce\tll0",true,a_1,true,500,TRB,TRBV1,,TRBJ1,TRBC1,true,true,CASSA,TGTGCC,80,8,ct1,ct1_1',
        "cell1,true,b_1,true,500,TRB,TRBV1,,TRBJ1,TRBC1,true,true,CASSA,TGTGCC,80,8,ct1,ct1_1",
        '"ce\tll0",true,a_2,true,500,TRA,TRAV1,,TRAJ1,TRAC,true,true,CAVA,TGTGCT,80,8,ct1,ct1_1',
    ]
    receptors = store.repertoire.import_receptors(
        write_lines(tmp_path, "tcr.csv", CELLRANGER_HEADER, rows),
        cell_selection=store.snapshot_cell_selection(),
    )
    path = tmp_path / "cells.tsv"
    with pytest.raises(ValueError) as refused:
        store.repertoire.export_airr(receptors, path)
    assert str(refused.value) == (
        _FORBIDDEN + "2 values of cell_id, the first in contig 'a_1'"
    )
    assert not path.exists()
    # A clonotype label that holds a newline, through each cell's code: cell1
    # and cell2 of the edge receptors hold it, so do their contigs Y and Z.
    edge, edge_receptors = _edge_receptors(tmp_path / "edge")
    group = artifact_group(edge.zw, edge_receptors)
    clones = EncodedText.from_categories(
        np.asarray([0, 1, 1, -1, 0, 2, 2, -1]), ["a", "b\nc", "d"]
    )
    contigs = repertoire_operations._ExportContigs(
        group,
        tuple(group.attrs["fields"]),
        chains_only=False,
        ledger=MemoryLedger(10**9, "Exporting"),
    )
    contigs.hold_text()
    with pytest.raises(ValueError) as refused:
        contigs.measure(10**9, cells=_CELLS, clones=clones)
    assert str(refused.value) == (
        _FORBIDDEN + "2 values of clone_id, the first in contig 'Y'"
    )


def test_measuring_counts_the_codes_of_values_that_hold_forbidden_characters(
    tmp_path,
) -> None:
    store, receptors = _forbidden_receptors(tmp_path)
    fields = ("sequence_id", "v_call")

    def contigs_within(limit):
        contigs = _edge_contigs(store, receptors, 10**9, fields)
        contigs.hold_text()
        contigs.ledger.budget = limit
        return contigs

    def run(limit):
        with pytest.raises(ValueError, match="3 values of v_call"):
            contigs_within(limit).measure(10**9, cells=_CELLS, clones=None)

    # The codes of the two V calls that hold a tab, one of them two, stay
    # held, then the span is checked as without such values; once both fit,
    # measuring finds the three values. The climb starts at the bytes that
    # the held text takes, so that the codes refuse by their own charge.
    held = contigs_within(10**9).ledger.held_bytes
    refusals, _ = climb_refusals(run, start=held, at_needs=True)
    assert [error.item for error in refusals] == [
        "the codes of the v_call values that the format forbids",
        "measuring the widest value of each field",
    ]
    # Reading the ID of the V call's first contig, x_contig_1, is checked too,
    # and a quarter more than its refusal needs, which the budget it names
    # rounds up, reads it.
    contigs = contigs_within(10**9)
    with pytest.raises(ValueError):
        contigs.measure(10**9, cells=_CELLS, clones=None)
    contigs.ledger.budget = 1
    with pytest.raises(MemoryError) as refused:
        contigs._contig_id(0)
    assert refused.value.item == (
        "the sequence_id of a contig whose value the format forbids"
    )
    named_budget(refused.value)
    contigs.ledger.budget = headroom_budget(refused.value)
    assert contigs._contig_id(0) == "x_contig_1"


@pytest.mark.parametrize("python_kernels", [False, True])
def test_rows_are_marked_by_the_value_that_holds_a_forbidden_byte(
    monkeypatch, python_kernels
) -> None:
    if python_kernels:
        use_python_kernels(monkeypatch, airr_writer)
    # Five values: one that starts with a tab, an empty one, as a missing
    # value is, one that ends with a newline, one without, and one of a
    # carriage return and a tab within it.
    data = np.frombuffer(b"\tabcd\nef\rg\th", dtype=np.uint8)
    bounds = np.asarray([0, 3, 3, 6, 7, 12], dtype=np.int64)
    # Pieces of each length, as stored chunks of each length give them.
    for step in range(1, 13):
        marks = np.zeros(5, dtype=np.bool_)
        for start in range(0, 12, step):
            piece = data[start : start + step].copy()
            airr_writer._mark_forbidden_rows(piece, start, bounds, marks)
        assert marks.tolist() == [True, False, True, False, True], step


def _packed_values(values: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Pack text as the writer does: UTF-8 bytes, with each value's offsets."""
    encoded = [value.encode("utf-8") for value in values]
    data = np.frombuffer(b"".join(encoded), dtype=np.uint8).copy()
    offsets = np.zeros(len(values) + 1, dtype=np.int64)
    np.cumsum([len(value) for value in encoded], out=offsets[1:])
    return data, offsets


@pytest.mark.parametrize("python_kernels", [False, True])
@pytest.mark.parametrize(
    "values",
    [
        # No value holds a forbidden byte: discouraged characters, an empty
        # value and text beyond ASCII are allowed.
        ["IGHV1", "", "é@#\"'", "TRBV2"],
        [],
        # Several do: one starts with a tab, one ends with a newline, one
        # holds two forbidden bytes and counts once, and the last ends with a
        # carriage return.
        ["\tA", "", "B", "C\n", "D\r\tE", "F", "G\r"],
    ],
)
def test_forbidden_values_are_counted_and_found_by_their_positions(
    monkeypatch, python_kernels, values
) -> None:
    if python_kernels:
        use_python_kernels(monkeypatch, airr_writer)
    data, offsets = _packed_values(values)
    positions = [
        position
        for position, value in enumerate(values)
        if {"\t", "\n", "\r"} & set(value)
    ]
    assert airr_writer._count_forbidden_values(data, offsets) == len(positions)
    # The writer asks for the first value alone, and an export for them all.
    for count in range(len(positions) + 1):
        found = airr_writer._forbidden_values(data, offsets, count)
        assert found.dtype == np.int64
        assert found.tolist() == positions[:count]


@pytest.mark.parametrize("python_kernels", [False, True])
def test_rows_are_marked_by_the_code_of_a_forbidden_value(
    monkeypatch, python_kernels
) -> None:
    if python_kernels:
        use_python_kernels(monkeypatch, airr_writer)
    # Each contig's code of a text field, -1 for a missing value, and 7 past
    # the largest code that is marked.
    codes = np.asarray([-1, 0, 2, 5, 2, 3, 7], dtype=np.int64)
    # Each contig's cell, and each cell's clonotype code, -1 for none.
    cells = np.asarray([0, 1, 2, 3, 3, 0], dtype=np.int64)
    clonotypes = np.asarray([1, -1, 0, 2], dtype=np.int64)
    cases = [
        (codes, [2, 5], None),
        (codes, [], None),
        (cells, [1], clonotypes),
        (cells, [0, 1, 2], clonotypes),
        (cells, [], clonotypes),
    ]
    for values, marked, through in cases:
        coded = [
            int(value if through is None or value < 0 else through[value])
            for value in values
        ]
        expected = [code >= 0 and code in marked for code in coded]
        marks = np.zeros(len(values), dtype=np.bool_)
        airr_writer._mark_coded_rows(
            values,
            np.asarray(marked, dtype=np.int64),
            airr_writer._NO_CODES if through is None else through,
            through is not None,
            marks,
        )
        assert marks.tolist() == expected, (marked, through is not None)


def test_exported_values_read_back_through_an_import_as_they_were(tmp_path) -> None:
    store, receptors = _edge_receptors(tmp_path)
    path = tmp_path / "all.tsv"
    store.repertoire.export_airr(receptors, path)
    again = store.repertoire.import_receptors(
        path, cell_selection=store.snapshot_cell_selection()
    )
    store.repertoire.export_airr(again, tmp_path / "again.tsv")
    # The import reads each value as it was written, the constant gene call
    # that starts with a double quote too, so the export of what it read is
    # the first export.
    assert _text(tmp_path / "again.tsv") == _text(path) == EXPECTED_EDGE_ALL
    cells = store.repertoire.load_receptors(again).cells
    assert cells.loc["cell1", "VDJ_1_c_call"] == "\"TR'BC#1"
    assert cells.loc["cell0", "VJ_1_v_call"] == "TRAV1@B"


@pytest.mark.parametrize("python_kernels", [False, True])
def test_integers_of_every_length_are_written_whole(
    tmp_path, monkeypatch, python_kernels
) -> None:
    if python_kernels:
        use_python_kernels(monkeypatch, airr_writer)
    values = [0, 9, 10, 99, 100, *(10**k for k in range(3, 19)), -10, -100]
    values += [-(10**18), 2**63 - 1]
    table = pd.DataFrame(
        {
            "sequence_id": [f"s{k}" for k in range(len(values))],
            "np1_length": np.asarray(values, dtype=np.int64),
        }
    )
    write_airr_rearrangements(table, tmp_path / "digits.tsv")
    written = _read(tmp_path / "digits.tsv")["np1_length"].tolist()
    assert written == [str(value) for value in values]


@pytest.mark.parametrize("python_kernels", [False, True])
def test_each_integer_width_is_written_to_its_extremes_as_python_writes_it(
    tmp_path, monkeypatch, python_kernels
) -> None:
    if python_kernels:
        use_python_kernels(monkeypatch, airr_writer)
    columns: dict[str, object] = {"sequence_id": [f"s{k}" for k in range(7)]}
    expected = {}
    for dtype in ("int8", "int16", "int32", "int64", "uint8", "uint16", "uint32"):
        info = np.iinfo(dtype)
        middle = [-1, 0, 9] if info.min < 0 else [9, 10, 99]
        values = [int(info.min), int(info.min) + 1, *middle, int(info.max) - 1]
        values.append(int(info.max))
        columns[dtype] = np.asarray(values, dtype=dtype)
        expected[dtype] = [str(value) for value in values]
        # The nullable array of the same width, with its fourth value missing.
        nullable = dtype.replace("uint", "UInt").replace("int", "Int")
        columns[nullable] = pd.array([*values[:3], None, *values[4:]], dtype=nullable)
        expected[nullable] = [*expected[dtype][:3], "", *expected[dtype][4:]]
    write_airr_rearrangements(pd.DataFrame(columns), tmp_path / "widths.tsv")
    written = _read(tmp_path / "widths.tsv")
    for name, texts in expected.items():
        assert written[name].tolist() == texts, name
    # The smallest and largest values reach the width's own digits.
    assert written["int64"].tolist()[0] == "-9223372036854775808"
    assert written["UInt32"].tolist()[-1] == "4294967295"


def test_zero_counts_are_written_as_zero(tmp_path) -> None:
    store = receptor_store(tmp_path)
    header = (
        "cell_id\tsequence_id\tlocus\tv_call\tj_call\tjunction_aa\tproductive"
        "\tumi_count\tduplicate_count\tnp1_length"
    )
    rows = [
        "cell0\tc0\tIGH\tIGHV1\tIGHJ1\tCARW\tT\t0\t0\t0",
        "cell1\tc1\tIGH\tIGHV1\tIGHJ1\tCARW\tF\t5\t\t2",
    ]
    receptors = store.repertoire.import_receptors(
        write_lines(tmp_path, "zeros.tsv", header, rows),
        cell_selection=store.snapshot_cell_selection(),
    )
    store.repertoire.export_airr(receptors, tmp_path / "zeros_export.tsv")
    written = _read(tmp_path / "zeros_export.tsv")
    assert written["umi_count"].tolist() == ["0", "5"]
    assert written["duplicate_count"].tolist() == ["0", ""]
    assert written["np1_length"].tolist() == ["0", "2"]
    assert written["productive"].tolist() == ["T", "F"]


def test_clonotypes_replace_an_imported_clone_id(tmp_path) -> None:
    store = receptor_store(tmp_path)
    header = (
        "cell_id\tsequence_id\tlocus\tv_call\tj_call\tjunction\tjunction_aa"
        "\tproductive\tclone_id"
    )
    rows = [
        "cell0\tc0\tTRB\tTRBV1\tTRBJ1\tTGTGCCAGC\tCAS\tT\timported_a",
        "cell1\tc1\tTRB\tTRBV1\tTRBJ1\tTGTGCCAGC\tCAS\tT\timported_b",
        "cell2\tc2\tTRB\tTRBV2\tTRBJ1\tTGTGCCTTT\tCAF\tT\timported_c",
    ]
    receptors = store.repertoire.import_receptors(
        write_lines(tmp_path, "cloned.tsv", header, rows),
        cell_selection=store.snapshot_cell_selection(),
    )
    clonotypes = store.repertoire.clonotypes(receptors)
    store.repertoire.export_airr(receptors, tmp_path / "imported.tsv")
    store.repertoire.export_airr(clonotypes, tmp_path / "defined.tsv")
    imported = _read(tmp_path / "imported.tsv")
    assert imported["clone_id"].tolist() == ["imported_a", "imported_b", "imported_c"]
    defined = _read(tmp_path / "defined.tsv")
    labels = store.repertoire.load_clonotypes(clonotypes).cells["clonotype"]
    assert defined.columns.tolist().count("clone_id") == 1
    assert defined["clone_id"].tolist() == [labels[f"cell{k}"] for k in range(3)]
    # cell0 and cell1 share their junction, so their clonotype.
    clones = defined["clone_id"].tolist()
    assert clones[0] == clones[1] != clones[2]


def test_a_selection_of_some_cells_exports_their_ids(tmp_path) -> None:
    store = receptor_store(tmp_path)
    store.cells.insert(
        "chosen",
        by_cell_id(
            store.cells,
            np.asarray([False, False, True, False, True, True, False, True]),
        ),
    )
    rows = [
        f"cell{k},true,cell{k}_contig_1,true,500,TRB,TRBV{k},,TRBJ1,TRBC1,true,true,"
        f"CASS{k},TGTGCCAGCAGC,100,5,ct{k},ct{k}_1"
        for k in (0, 2, 4, 5, 7)
    ]
    # cell0 is a cell of the store outside the selection, which gives no
    # warning.
    with collect_warnings() as messages:
        receptors = store.repertoire.import_receptors(
            write_lines(tmp_path, "some.csv", CELLRANGER_HEADER, rows),
            cell_selection=store.snapshot_cell_selection("chosen"),
        )
    assert list(messages) == []
    assert store.artifacts.inspect(receptors).diagnostics["unselectedBarcodes"] == 1
    assert store.repertoire.export_airr(receptors, tmp_path / "some.tsv").rows == 4
    written = _read(tmp_path / "some.tsv")
    assert written["cell_id"].tolist() == ["cell2", "cell4", "cell5", "cell7"]
    assert written["sequence_id"].tolist() == [
        f"cell{k}_contig_1" for k in (2, 4, 5, 7)
    ]


def test_blocks_hold_a_sixteenth_of_the_budget(tmp_path, monkeypatch) -> None:
    store, receptors = _edge_receptors(tmp_path)
    plan = repertoire_operations._ExportContigs.plan_blocks
    sizes = []

    def recorded(contigs, **options):
        sizes.append(options["block_bytes"])
        return plan(contigs, **options)

    monkeypatch.setattr(repertoire_operations._ExportContigs, "plan_blocks", recorded)
    for budget in (160 * 2**20, 2**30):
        monkeypatch.setattr(store, "memoryBytes", budget)
        store.repertoire.export_airr(receptors, tmp_path / "sized.tsv")
    # A sixteenth of 160 MiB, and at most 32 MiB.
    assert sizes == [10 * 2**20, 32 * 2**20]


def test_compressed_exports_are_reproducible(tmp_path) -> None:
    store, receptors = _edge_receptors(tmp_path)
    first, second = tmp_path / "first.tsv.gz", tmp_path / "second.tsv.gz"
    store.repertoire.export_airr(receptors, first)
    store.repertoire.export_airr(receptors, second)
    data = first.read_bytes()
    assert data == second.read_bytes()
    # The header names no file and no time, and its extra flags, 0, mark a
    # level neither the fastest nor the best.
    assert data[:10] == b"\x1f\x8b\x08\x00\x00\x00\x00\x00\x00\xff"
    assert gzip.decompress(data) == _text(first).encode("utf-8")


def test_tables_and_columns_are_checked_before_writing(tmp_path) -> None:
    path = tmp_path / "checked.tsv"
    table = pd.DataFrame({"sequence_id": ["a", "b"], "umi_count": [1, 2]})
    with pytest.raises(TypeError, match="table must be a pandas DataFrame"):
        write_airr_rearrangements({"sequence_id": ["a"]}, path)
    with pytest.raises(TypeError, match="columns must be a sequence"):
        write_airr_rearrangements(table, path, columns="umi_count")
    with pytest.raises(ValueError, match=r"name \['umi_count'\] more than once"):
        write_airr_rearrangements(table, path, columns=["umi_count", "umi_count"])
    # A repeated ID gets a suffix, but IDs missing in two rows are refused.
    with pytest.raises(ValueError, match="sequence_id is missing in 2 rows"):
        write_airr_rearrangements(
            pd.DataFrame({"sequence_id": ["a", None, None]}), path
        )
    # A table whose columns repeat a label, sequence_id too, is refused by name.
    for labels in (["sequence_id", "v_call", "v_call"], ["sequence_id", "sequence_id"]):
        repeated = pd.DataFrame([["a"] * len(labels)], columns=labels)
        with pytest.raises(
            ValueError,
            match=rf"The table's columns name \['{labels[-1]}'\] more than once",
        ):
            write_airr_rearrangements(repeated, path)
    with pytest.raises(TypeError, match="columns must be a sequence"):
        AirrRearrangementWriter(path, "cell_id")
    with pytest.raises(TypeError, match="columns must be a sequence of column names"):
        AirrRearrangementWriter(path, ["cell_id", 3])
    with pytest.raises(ValueError, match=r"name \['cell_id'\] more than once"):
        AirrRearrangementWriter(path, ["cell_id", "cell_id"])
    # A column's name is a field of the header row.
    with pytest.raises(
        ValueError, match=r"Column names must not hold .* \['my\\tfield'\]"
    ):
        write_airr_rearrangements(
            pd.DataFrame({"sequence_id": ["a"], "my\tfield": ["x"]}), path
        )
    for name in ("cell\nid", "cell\rid"):
        with pytest.raises(ValueError, match="Column names must not hold"):
            AirrRearrangementWriter(path, [name])
    assert not path.exists()


def test_fields_may_name_the_columns_that_are_always_written(tmp_path) -> None:
    store, receptors = clonal_receptors(tmp_path)
    clonotypes = store.repertoire.clonotypes(receptors)
    plain = store.repertoire.export_airr(
        receptors, tmp_path / "cells.tsv", fields=["cell_id", "v_call"]
    )
    labeled = store.repertoire.export_airr(
        clonotypes, tmp_path / "clones.tsv", fields=["clone_id", "cell_id"]
    )
    assert plain.rows == labeled.rows == len(CLONAL_ROWS)
    columns = _read(tmp_path / "cells.tsv").columns.tolist()
    assert columns.count("cell_id") == 1 and "clone_id" not in columns
    columns = _read(tmp_path / "clones.tsv").columns.tolist()
    assert columns[len(AIRR_REQUIRED_FIELDS) :] == ["cell_id", "clone_id"]
    # Receptors from Cell Ranger CSVs store no clone_id.
    with pytest.raises(ValueError, match="store no field 'clone_id'"):
        store.repertoire.export_airr(receptors, tmp_path / "x.tsv", fields=["clone_id"])


#: The SHA-256 of each export's bytes, which a summary of what it wrote leaves
#: as they were: the clonal receptors whole, compressed and of two fields,
#: their clonotypes, and the receptors whose IDs repeat and whose values hold
#: quotes, whole and as chains.
_EXPORT_DIGESTS = {
    "receptors.tsv": "18df411b769e686d7b8480ac6837a0c46185e2c58130cf91ccdd7247566df51a",
    "receptors.tsv.gz": "b84ce8fd2ad12ff6ef9f9985176d7dda71620fe54863e6b2d0a62fe58a24fa2a",
    "fields.tsv": "6941faf48813d663597dc8a8d15023dac0f29055aaa918c5525aae4518c0fc48",
    "clonotypes.tsv": "033fe55454ce89d91af0406c871dc26d8e59cd5f4aa1917c803260c24da0b116",
    "edge.tsv": "e9626d64f9e2a7a3dc506452a21a3a0242099e40efd3354504a678e4e05be4f6",
    "edge_chains.tsv": "c03fc2e5489c7b575f7fc0d7d991965ced7a4d4007bbcb799b0ac8b0ee7b55cc",
}


def test_exports_write_the_same_bytes_and_summarize_them(tmp_path) -> None:
    (tmp_path / "clonal").mkdir()
    store, receptors = clonal_receptors(tmp_path / "clonal")
    clonotypes = store.repertoire.clonotypes(receptors)
    summaries = {
        name: store.repertoire.export_airr(source, tmp_path / name, **options)
        for name, source, options in (
            ("receptors.tsv", receptors, {}),
            ("receptors.tsv.gz", receptors, {}),
            ("fields.tsv", receptors, {"fields": ["v_call", "junction_aa"]}),
            ("clonotypes.tsv", clonotypes, {}),
        )
    }
    (tmp_path / "edge").mkdir()
    edge_store, edge = _edge_receptors(tmp_path / "edge")
    for name, options in (("edge.tsv", {}), ("edge_chains.tsv", {"chains_only": True})):
        with pytest.warns(DiagnosticWarning):
            summaries[name] = edge_store.repertoire.export_airr(
                edge, tmp_path / name, **options
            )
    for name, summary in summaries.items():
        data = (tmp_path / name).read_bytes()
        assert hashlib.sha256(data).hexdigest() == _EXPORT_DIGESTS[name], name
        assert summary.path == tmp_path / name
        # The rows are the file's contigs, its lines after the header.
        text = gzip.decompress(data) if name.endswith(".gz") else data
        assert summary.rows == text.count(b"\n") - 1 == summary.diagnostics["contigs"]
    assert summaries["receptors.tsv"].diagnostics == {
        "contigs": len(CLONAL_ROWS),
        "renamedContigIds": 0,
        "leadingQuoteValues": 0,
        "discouragedValues": 0,
        "leadingQuoteFields": "",
        "discouragedFields": "",
    }


# ---------------------------------------------------------------------------
# Cell order

# A shuffle of the eight cells with seed 0 puts file row _SHUFFLED[r] in store
# row r, so the file's order lists store rows _SOURCE_CELLS.
_SHUFFLED = shuffled_order(N_RECEPTOR_CELLS, 0)
_SOURCE_CELLS = [1, 7, 3, 6, 4, 2, 0, 5]
# The IDs that the edge receptors' export writes when store rows cell0 to
# cell7 claim those file rows. Cell6's X now comes first, before cell0's X and
# X, which take _3, since cell0's X_2 holds that name, and _4; cell3's Z comes
# before cell2's, which takes Z_3, since cell4 holds Z_2. Cell4's Z_2 is no
# chain, so without it cell2's Z takes Z_2.
_SOURCE_IDS = {
    False: ["Y", "Z", "X", "Z_2", "Z_3", "X_3", "X_4", "X_2"],
    True: ["Y", "Z", "X", "Z_2", "X_3", "X_4", "X_2"],
}
# The IDs that an export in store order writes for the stores that shuffled
# imports of seeds 0 and 1 wrote, whose store rows hold cell6, cell0, cell5,
# cell2, cell4, cell7, cell3 and cell1, and cell1, cell0, cell7, cell6, cell3,
# cell2, cell4 and cell5.
_STORED_IDS = {
    0: ["X", "X_3", "X_4", "X_2", "cell5_contig_1", "cell5_contig_2", "Z", "Z_2"]
    + ["Z_3", "Y"],
    1: ["Y", "X", "X_3", "X_2", "X_4", "Z", "Z_3", "Z_2", "cell5_contig_1"]
    + ["cell5_contig_2"],
}


def _shuffled_edge_receptors(folder, seed=0):
    """The edge receptors of a store that a shuffled import of cells cell0 to cell7 wrote."""
    counts = np.random.default_rng(5).poisson(2.0, size=(N_RECEPTOR_CELLS, 6)) + 1
    SparseToZarr(
        csr_matrix(counts.astype(np.float32)),
        str(folder / "store.zarr"),
        cell_ids=[f"cell{k}" for k in range(N_RECEPTOR_CELLS)],
        feature_ids=[f"RNA{k}" for k in range(6)],
        shuffle_seed=seed,
        nthreads=1,
    ).dump()
    store = open_store(folder / "store.zarr")
    receptors = store.repertoire.import_receptors(
        _edge_files(folder), cell_selection=store.snapshot_cell_selection()
    )
    return store, receptors


def _claimed(path):
    """Reopen a store whose rows, cell0 to cell7 in order, now claim the file rows of a shuffle with seed 0."""
    cells = zarr.open_group(str(path), mode="r+")["cellData"]
    write_shuffled_cell_order(cells, _SHUFFLED, 0)
    return open_store(path)


def _cell_runs(table: pd.DataFrame) -> list[str]:
    """The cells of a table of contigs in the order of their runs of rows."""
    cells = table["cell_id"]
    return cells[cells != cells.shift()].tolist()


@pytest.mark.parametrize("seed", [0, 1])
def test_a_shuffled_import_exports_its_contigs_in_the_files_order(
    tmp_path, seed
) -> None:
    store, receptors = _shuffled_edge_receptors(tmp_path, seed)
    ids = np.asarray(store.cells.fetch_all("ids")).astype(str)
    assert ids.tolist() == [f"cell{k}" for k in shuffled_order(N_RECEPTOR_CELLS, seed)]
    clonotypes = store.repertoire.clonotypes(receptors)
    labels = store.repertoire.load_clonotypes(clonotypes).cells["clonotype"]
    # The file lists cell0 to cell7, so the export of every shuffle writes
    # the bytes that the export of the store in the file's order writes.
    cases = [
        ("edge.tsv", receptors, {"fields": EDGE_FIELDS}, EXPECTED_EDGE),
        (
            "chains.tsv.gz",
            receptors,
            {"fields": EDGE_FIELDS, "chains_only": True},
            EXPECTED_EDGE_CHAINS,
        ),
        (
            "clonotypes.tsv",
            clonotypes,
            {"fields": ["v_call"]},
            EXPECTED_EDGE_CLONOTYPES.format(**labels.dropna().to_dict()),
        ),
        ("all.tsv.gz", receptors, {}, EXPECTED_EDGE_ALL),
    ]
    for name, source, options, expected in cases:
        store.repertoire.export_airr(source, tmp_path / name, **options)
        assert _text(tmp_path / name) == expected, name
    # In store order the cells follow the store's rows, and the repeated IDs
    # take their suffixes in that order.
    store.repertoire.export_airr(
        receptors, tmp_path / "stored.tsv", fields=EDGE_FIELDS, cell_order="stored"
    )
    stored = _read(tmp_path / "stored.tsv")
    assert _cell_runs(stored) == [cell for cell in ids if cell != "cell7"]
    assert stored["sequence_id"].tolist() == _STORED_IDS[seed]


def test_stored_order_writes_the_bytes_that_the_export_wrote_before(tmp_path) -> None:
    # Store rows that claim the file rows of a shuffle are written, in store
    # order, as the export wrote them before it read source rows: the bytes
    # that _EXPORT_DIGESTS pins. In the file's order the cells move.
    (tmp_path / "clonal").mkdir()
    _, receptors = clonal_receptors(tmp_path / "clonal")
    store = _claimed(tmp_path / "clonal" / "store.zarr")
    clonotypes = store.repertoire.clonotypes(receptors)
    (tmp_path / "edge").mkdir()
    _, edge = _edge_receptors(tmp_path / "edge")
    edge_store = _claimed(tmp_path / "edge" / "store.zarr")
    cases = {
        "receptors.tsv": (store, receptors, {}),
        "receptors.tsv.gz": (store, receptors, {}),
        "fields.tsv": (store, receptors, {"fields": ["v_call", "junction_aa"]}),
        "clonotypes.tsv": (store, clonotypes, {}),
        "edge.tsv": (edge_store, edge, {}),
        "edge_chains.tsv": (edge_store, edge, {"chains_only": True}),
    }
    for name, (owner, source, options) in cases.items():
        stored, moved = tmp_path / name, tmp_path / f"source_{name}"
        owner.repertoire.export_airr(source, stored, cell_order="stored", **options)
        assert (
            hashlib.sha256(stored.read_bytes()).hexdigest() == (_EXPORT_DIGESTS[name])
        ), name
        owner.repertoire.export_airr(source, moved, **options)
        assert moved.read_bytes() != stored.read_bytes(), name


@pytest.mark.parametrize("chains_only", [False, True])
def test_cells_follow_their_source_rows_and_keep_their_contigs(
    tmp_path, chains_only
) -> None:
    _, receptors = _edge_receptors(tmp_path)
    store = _claimed(tmp_path / "store.zarr")
    options = {"fields": EDGE_FIELDS, "chains_only": chains_only}
    store.repertoire.export_airr(receptors, tmp_path / "source.tsv", **options)
    store.repertoire.export_airr(
        receptors, tmp_path / "stored.tsv", cell_order="stored", **options
    )
    source, stored = _read(tmp_path / "source.tsv"), _read(tmp_path / "stored.tsv")
    # The cells with contigs, by the file row that each claims; cell7, whose
    # file row is second, has no contig, and with chains only neither has
    # cell4, whose one contig is no chain.
    written = set(stored["cell_id"])
    expected = [f"cell{k}" for k in _SOURCE_CELLS if f"cell{k}" in written]
    assert _cell_runs(source) == expected
    assert _cell_runs(stored) == sorted(written)
    # Each cell's contigs keep their stored order and values; only the
    # suffixes of IDs that repeat across cells follow the file's rows.
    for cell in expected:
        pd.testing.assert_frame_equal(
            source[source["cell_id"] == cell]
            .drop(columns="sequence_id")
            .reset_index(drop=True),
            stored[stored["cell_id"] == cell]
            .drop(columns="sequence_id")
            .reset_index(drop=True),
        )
    assert source["sequence_id"].tolist() == [
        *_SOURCE_IDS[chains_only],
        "cell5_contig_1",
        "cell5_contig_2",
    ]
    # Both files name the same contigs, only in another order of the cells.
    assert sorted(source["sequence_id"]) == sorted(stored["sequence_id"])


@pytest.mark.parametrize("chains_only", [False, True])
def test_both_orders_write_the_same_rows(tmp_path, chains_only) -> None:
    # The clonal contigs' IDs are unique, so each row is the same in both.
    _, receptors = clonal_receptors(tmp_path)
    store = _claimed(tmp_path / "store.zarr")
    clonotypes = store.repertoire.clonotypes(receptors)
    for source in (receptors, clonotypes):
        files = {}
        for cell_order in ("source", "stored"):
            path = tmp_path / f"{cell_order}.tsv"
            written = store.repertoire.export_airr(
                source, path, chains_only=chains_only, cell_order=cell_order
            )
            files[cell_order] = path.read_text().splitlines()
            assert written.rows == len(files[cell_order]) - 1
        assert files["source"][0] == files["stored"][0]
        assert sorted(files["source"][1:]) == sorted(files["stored"][1:])
        assert files["source"][1:] != files["stored"][1:]


def test_a_selection_of_some_cells_exports_them_by_their_source_rows(tmp_path) -> None:
    receptor_store(tmp_path)
    store = _claimed(tmp_path / "store.zarr")
    # Cells 1, 2, 4, 5 and 7 are selected, and cell1 has no contig; cell0's
    # contig names a cell outside the selection.
    store.cells.insert(
        "chosen",
        by_cell_id(
            store.cells,
            np.asarray([False, True, True, False, True, True, False, True]),
        ),
    )
    rows = [
        f"cell{k},true,cell{k}_contig_{j},true,500,TRB,TRBV{k},,TRBJ1,TRBC1,true,"
        f"true,CASS{k},TGTGCCAGCAGC,100,5,ct{k},ct{k}_{j}"
        for k in (0, 2, 4, 5, 7)
        for j in (1, 2)
    ]
    receptors = store.repertoire.import_receptors(
        write_lines(tmp_path, "some.csv", CELLRANGER_HEADER, rows),
        cell_selection=store.snapshot_cell_selection("chosen"),
    )
    assert store.repertoire.export_airr(receptors, tmp_path / "some.tsv").rows == 8
    written = _read(tmp_path / "some.tsv")
    # Cells 7, 4, 2 and 5 claim file rows 1, 4, 5 and 7.
    assert written["cell_id"].tolist() == [
        cell for k in (7, 4, 2, 5) for cell in (f"cell{k}", f"cell{k}")
    ]
    assert written["sequence_id"].tolist() == [
        f"cell{k}_contig_{j}" for k in (7, 4, 2, 5) for j in (1, 2)
    ]


@pytest.mark.parametrize(
    ("block_bytes", "chunk_bytes"), [(None, None), (1, None), (None, 16), (1, 16)]
)
def test_rows_reach_the_files_order_across_blocks_chunks_and_buckets(
    tmp_path, monkeypatch, block_bytes, chunk_bytes
) -> None:
    if chunk_bytes is not None:
        # Cell positions stored four to a chunk and offsets two, so the blocks
        # read their windows across stored chunks.
        monkeypatch.setattr(record_tables, "_RECORD_CHUNK_BYTES", chunk_bytes)
    store, receptors = _shuffled_edge_receptors(tmp_path)
    if block_bytes is not None:
        # One contig per block, so cell0's three contigs take three blocks,
        # and buckets that read in the least that one row holds, so the rows
        # of a cell fall in several buckets.
        monkeypatch.setattr(repertoire_operations, "_EXPORT_BLOCK_BYTES", block_bytes)
    finalize = SparseRowStore.finalize
    buckets = []

    def recorded(store):
        finalize(store)
        buckets.append(store.bucket_starts.size - 1)

    monkeypatch.setattr(SparseRowStore, "finalize", recorded)
    for options, expected in (
        ({"fields": EDGE_FIELDS}, EXPECTED_EDGE),
        ({"fields": EDGE_FIELDS, "chains_only": True}, EXPECTED_EDGE_CHAINS),
    ):
        store.repertoire.export_airr(receptors, tmp_path / "x.tsv", **options)
        assert _text(tmp_path / "x.tsv") == expected
    assert len(buckets) == 2
    assert (min(buckets) > 1) == (block_bytes is not None)


@pytest.mark.parametrize(
    ("chains_only", "expected"),
    [(False, [3, 5, 9, 6, 4, 0, 1, 2, 7, 8]), (True, [3, 5, 8, 4, 0, 1, 2, 6, 7])],
)
def test_the_files_rows_follow_each_cell_in_the_order_of_the_cells(
    tmp_path, chains_only, expected
) -> None:
    # The edge contigs of cell0 are rows 0 to 2, of cell1 to cell4 rows 3 to
    # 6, of cell5 rows 7 and 8, and of cell6 row 9; cell7 has none. Of the
    # chains, cell4's contig is not one, so cell5's are rows 6 and 7.
    store, receptors = _edge_receptors(tmp_path)
    contigs = repertoire_operations._ExportContigs(
        artifact_group(store.zw, receptors),
        ("sequence_id",),
        chains_only=chains_only,
        ledger=MemoryLedger(10**9, "Ordering"),
    )
    rows = contigs.file_order(np.asarray(_SOURCE_CELLS))
    assert rows.dtype == np.int64 and rows.tolist() == expected
    # The contigs' cells and flags were let go; the rows stay held.
    assert contigs.ledger.held_bytes == 8 * len(expected)


def test_the_files_rows_keep_the_stored_order_of_each_cells_many_contigs(
    tmp_path,
) -> None:
    # Six contigs of each of the eight cells: 48 rows, among which a sort that
    # is not stable would move the rows of a cell.
    rows = [
        f"cell{k},true,cell{k}_contig_{j},true,500,TRB,TRBV{j},,TRBJ1,TRBC1,true,"
        f"true,CASS{k},TGTGCCAGCAGC,100,5,ct{k},ct{k}_{j}"
        for k in range(N_RECEPTOR_CELLS)
        for j in range(1, 7)
    ]
    store, receptors = clonal_receptors(tmp_path, rows)
    group = artifact_group(store.zw, receptors)
    contigs = repertoire_operations._ExportContigs(
        group,
        ("sequence_id",),
        chains_only=False,
        ledger=MemoryLedger(10**9, "Ordering"),
    )
    found = contigs.file_order(np.asarray(_SOURCE_CELLS))
    # Each cell in the file's order, its contigs in the rows that hold them.
    cells = np.asarray(group["contig_cells"][:])
    assert found.tolist() == [
        row for cell in _SOURCE_CELLS for row in np.flatnonzero(cells == cell)
    ]


def test_a_renamed_id_can_make_the_widest_row_of_an_export_in_the_files_order(
    tmp_path,
) -> None:
    # Two files name the one contig of a cell X, each holding the same values
    # otherwise, so the row whose ID takes a suffix is wider than any stored
    # row.
    files = [
        write_lines(
            tmp_path,
            f"cell{k}.csv",
            CELLRANGER_HEADER,
            [
                f"cell{k},true,X,true,500,TRB,TRBV1,,TRBJ1,TRBC1,true,true,CASSA,"
                "TGTGCCAGCAGCGCC,80,8,ct1,ct1_1"
            ],
        )
        for k in (0, 7)
    ]
    receptor_store(tmp_path)
    store = _claimed(tmp_path / "store.zarr")
    receptors = store.repertoire.import_receptors(
        files, cell_selection=store.snapshot_cell_selection()
    )
    # Text fields alone, whose widest values bound the rows exactly: 26 bytes
    # with X and 28 with X_2.
    store.repertoire.export_airr(receptors, tmp_path / "x.tsv", fields=["v_call"])
    assert [len(line) for line in _text(tmp_path / "x.tsv").splitlines()[1:]] == [
        25,
        27,
    ]
    written = _read(tmp_path / "x.tsv")
    # Cell7 claims file row 1 and cell0 file row 6, so cell7's contig keeps X.
    assert written["cell_id"].tolist() == ["cell7", "cell0"]
    assert written["sequence_id"].tolist() == ["X", "X_2"]


def test_the_reorder_is_charged_beside_a_block_and_held_while_rows_are_written(
    tmp_path, monkeypatch
) -> None:
    store, receptors = _shuffled_edge_receptors(tmp_path)
    charges: list[tuple[str, str, int]] = []

    class Recording(MemoryLedger):
        """The export's ledger, noting each charge."""

        def hold(self, item, nbytes, *, remedy=None):
            charges.append(("hold", item, int(nbytes)))
            return super().hold(item, nbytes, remedy=remedy)

        def peak(self, item, nbytes, *, remedy=None):
            charges.append(("peak", item, int(nbytes)))
            super().peak(item, nbytes, remedy=remedy)

    plans = []
    plan = export_writer.plan_text_reorder

    def recorded(*args):
        plans.append(plan(*args))
        return plans[-1]

    monkeypatch.setattr(repertoire_operations, "MemoryLedger", Recording)
    monkeypatch.setattr(export_writer, "plan_text_reorder", recorded)
    store.repertoire.export_airr(receptors, tmp_path / "x.tsv", fields=EDGE_FIELDS)
    assert _text(tmp_path / "x.tsv") == EXPECTED_EDGE

    (reorder,) = plans
    (block,) = [
        nbytes for _, item, nbytes in charges if item == "writing a block of contigs"
    ]
    # The reorder is checked beside the block that each rendered batch holds,
    # then held while its rows are written.
    sending = "sending the contigs to their places in the imported file's order"
    assert [(kind, nbytes) for kind, item, nbytes in charges if item == sending] == [
        ("peak", reorder.held_bytes + block),
        ("hold", reorder.held_bytes),
    ]


@pytest.mark.parametrize("source", ["receptors", "clonotypes"])
def test_an_export_in_the_files_order_refuses_before_it_writes(
    tmp_path, monkeypatch, source
) -> None:
    store, receptors = _shuffled_edge_receptors(tmp_path)
    clonotypes = store.repertoire.clonotypes(receptors)
    ref = clonotypes if source == "clonotypes" else receptors
    # A megabyte for each row that the reorder sends to its bucket, so that
    # sending the rows needs more than any other step.
    monkeypatch.setattr(export_writer, "_TEXT_ROW_SEND_BYTES", 2**20)
    path = tmp_path / "climbed.tsv"
    budget = store.memoryBytes

    def run(limit):
        # Every refusal came before the file was opened.
        assert not path.exists()
        store.memoryBytes = limit
        try:
            store.repertoire.export_airr(ref, path, fields=EDGE_FIELDS)
        finally:
            store.memoryBytes = budget
        return _read(path)

    refusals, written = climb_refusals(run)
    # The last refusal is the reorder's, which names store order as the way
    # around it, and the budget that it names writes the file.
    assert refusals[-1].item == (
        "sending the contigs to their places in the imported file's order"
    )
    assert str(refusals[-1]).endswith(", or export with cell_order='stored'.")
    store.repertoire.export_airr(ref, tmp_path / "whole.tsv", fields=EDGE_FIELDS)
    pd.testing.assert_frame_equal(written, _read(tmp_path / "whole.tsv"))
    assert _cell_runs(written) == [f"cell{k}" for k in range(7)]


def _store_folders(folder) -> list[str]:
    """The folders of the row bucket stores under ``folder``."""
    return sorted(path.name for path in folder.iterdir())


def test_temporary_files_take_temp_dir_and_go_as_they_are_read(
    tmp_path, monkeypatch
) -> None:
    store, receptors = _shuffled_edge_receptors(tmp_path)
    temporary = tmp_path / "temporary"
    temporary.mkdir()
    # Blocks of one contig, and buckets of one row, so the rows are read back
    # from ten buckets.
    monkeypatch.setattr(repertoire_operations, "_EXPORT_BLOCK_BYTES", 1)
    write = AirrRearrangementWriter.write_rendered
    held = []

    def recorded(writer, rendered, n_rows):
        # The buckets left in the store's folder as each batch is written.
        (folder,) = temporary.iterdir()
        held.append(len(list(folder.glob("rows-*[0-9]"))))
        return write(writer, rendered, n_rows)

    monkeypatch.setattr(AirrRearrangementWriter, "write_rendered", recorded)
    store.repertoire.export_airr(
        receptors, tmp_path / "x.tsv", fields=EDGE_FIELDS, temp_dir=temporary
    )
    assert _text(tmp_path / "x.tsv") == EXPECTED_EDGE
    # Each bucket's files go once its rows are taken, and the store's folder
    # goes with the export.
    assert held == sorted(held, reverse=True) and held[0] > held[-1]
    assert _store_folders(temporary) == []
    # In store order, the export writes no temporary files.
    monkeypatch.setattr(AirrRearrangementWriter, "write_rendered", write)
    monkeypatch.setattr(
        SparseRowStore,
        "__init__",
        lambda *args, **kwargs: pytest.fail("store order needs no temporary files"),
    )
    store.repertoire.export_airr(
        receptors, tmp_path / "y.tsv", cell_order="stored", temp_dir=temporary
    )


@pytest.mark.parametrize("failing", ["render", "write_rendered"])
def test_temporary_files_go_when_the_export_fails(
    tmp_path, monkeypatch, failing
) -> None:
    store, receptors = _shuffled_edge_receptors(tmp_path)
    temporary = tmp_path / "temporary"
    temporary.mkdir()
    # One contig per block and per bucket, so the export fails while it
    # sends its rows, or while it writes them back.
    monkeypatch.setattr(repertoire_operations, "_EXPORT_BLOCK_BYTES", 1)
    original = getattr(AirrRearrangementWriter, failing)
    folders = []

    def fails(writer, *args):
        folders.append(len(_store_folders(temporary)))
        if len(folders) == 2:
            raise OSError("The disk failed")
        return original(writer, *args)

    monkeypatch.setattr(AirrRearrangementWriter, failing, fails)
    with pytest.raises(OSError, match="The disk failed"):
        store.repertoire.export_airr(receptors, tmp_path / "x.tsv", temp_dir=temporary)
    # The store's folder was made at the first rendered block and held the
    # rows when the export failed, and it is gone.
    assert folders == ([0, 1] if failing == "render" else [1, 1])
    assert _store_folders(temporary) == []


def test_a_disk_short_of_the_temporary_files_is_refused_before_a_row_is_sent(
    tmp_path,
) -> None:
    store, receptors = _shuffled_edge_receptors(tmp_path)
    temporary = tmp_path / "temporary"
    temporary.mkdir()

    def export(name: str) -> str:
        store.repertoire.export_airr(receptors, tmp_path / name, temp_dir=temporary)
        return _text(tmp_path / name)

    with finalized_bytes() as peaks:
        written = export("roomy.tsv")
    (peak,) = peaks
    with (
        free_disk(10),
        pytest.raises(OSError, match="AIRR export in source order needs") as full,
    ):
        export("full.tsv")
    assert "pass temp_dir on a disk with more free space" in str(full.value)
    asked = asked_bytes(full.value)
    # The check asks for every byte that the files take: the rows, the
    # store's record of each row, and its settings.
    assert peak <= asked
    # One byte short, the export is refused before a row is sent: the file
    # holds the header alone, and the temporary files are gone.
    with free_disk(asked - 1), pytest.raises(OSError, match=f"needs {asked} "):
        export("short.tsv")
    assert _text(tmp_path / "short.tsv").count("\n") == 1
    assert _store_folders(temporary) == []
    with free_disk(asked):
        assert export("enough.tsv") == written
    assert _store_folders(temporary) == []


@pytest.mark.parametrize("chains_only", [False, True])
def test_the_order_of_the_files_rows_is_charged_before_it_is_built(
    tmp_path, chains_only
) -> None:
    store, receptors = _edge_receptors(tmp_path)

    class Recording(MemoryLedger):
        """A ledger without a budget that notes each charge."""

        def __init__(self) -> None:
            super().__init__(None, "Ordering")
            self.charges: list[tuple[str, str, int]] = []

        def hold(self, item, nbytes, *, remedy=None):
            self.charges.append(("hold", item, int(nbytes)))
            return super().hold(item, nbytes, remedy=remedy)

        def peak(self, item, nbytes, *, remedy=None):
            self.charges.append(("peak", item, int(nbytes)))
            super().peak(item, nbytes, remedy=remedy)

    ledger = Recording()
    contigs = repertoire_operations._ExportContigs(
        artifact_group(store.zw, receptors),
        ("sequence_id",),
        chains_only=chains_only,
        ledger=ledger,
    )
    rows = contigs.file_order(np.asarray(_SOURCE_CELLS))
    n_rows = len(rows)
    held = [(kind, item) for kind, item, _ in ledger.charges if kind == "hold"]
    # The contigs' cells are held as read, and with chains only their flags
    # and then the chains' cells; the rows are charged before they are sorted
    # and held once sorted.
    assert held == [
        ("hold", "each contig's cell"),
        *(
            [
                ("hold", "the contigs that count as chains"),
                ("hold", "the cells of the chains"),
            ]
            if chains_only
            else []
        ),
        ("hold", "the rows of the file in the imported file's order"),
    ]
    sorting = [
        nbytes
        for kind, item, nbytes in ledger.charges
        if kind == "peak"
        and item == "the rows of the file in the imported file's order"
    ]
    assert ledger.charges[-1] == (
        "hold",
        "the rows of the file in the imported file's order",
        8 * n_rows,
    )
    # The sort holds each row's rank and its place, at least 16 bytes a row,
    # and each cell's rank.
    assert len(sorting) == 1 and sorting[0] >= 16 * n_rows + 8 * N_RECEPTOR_CELLS
    # Only the rows stay held.
    assert ledger.held_bytes == 8 * n_rows


def test_rendered_blocks_write_the_rows_that_write_writes_in_any_order(
    tmp_path,
) -> None:
    table = pd.DataFrame(
        {
            "sequence_id": ["a", "b", "c"],
            "cell_id": ["c1", "c2", "c3"],
            "v_call": ["IGHV1#x", "IGHV2", '"IGHV3'],
            "umi_count": pd.array([3, None, 5], dtype="Int64"),
        }
    )
    columns = ["cell_id", "v_call", "umi_count"]
    blocks = [table.iloc[:2], table.iloc[2:]]
    with AirrRearrangementWriter(tmp_path / "written.tsv", columns) as writer:
        for block in blocks:
            writer.write(block)
    with AirrRearrangementWriter(tmp_path / "moved.tsv", columns) as moved:
        rendered = [moved.render(block) for block in blocks]
        # Rendering counts the blocks' values but writes no row.
        assert moved.n_rows == 0
        for values, offsets in reversed(rendered):
            assert moved.write_rendered(values, offsets.size - 1) == offsets.size - 1
    lines = _text(tmp_path / "written.tsv").splitlines()
    assert _text(tmp_path / "moved.tsv").splitlines() == [
        lines[0],
        lines[3],
        lines[1],
        lines[2],
    ]
    assert moved.n_rows == 3 and moved.diagnostics == writer.diagnostics
    # Each row's offsets bound it with its newline.
    values, offsets = rendered[0]
    assert [bytes(values[offsets[i] : offsets[i + 1]]) for i in range(2)] == [
        f"{line}\n".encode() for line in lines[1:3]
    ]
    for closed in (
        lambda: moved.render(blocks[0]),
        lambda: moved.write_rendered(values, 2),
    ):
        with pytest.raises(ValueError, match="The writer is closed"):
            closed()


def test_cell_order_is_checked_as_the_other_exports_check_it(tmp_path) -> None:
    store, receptors = _shuffled_edge_receptors(tmp_path)
    clonotypes = store.repertoire.clonotypes(receptors)
    path, table = tmp_path / "x.tsv", tmp_path / "x.csv"
    for value, error in (
        ("file", ValueError),
        ("Source", ValueError),
        (1, TypeError),
        (None, TypeError),
    ):
        with pytest.raises(error) as airr:
            store.repertoire.export_airr(receptors, path, cell_order=value)
        with pytest.raises(error) as clones:
            store.clones.export_clones(clonotypes, table, cell_order=value)
        assert str(airr.value) == str(clones.value)
        assert str(airr.value).startswith("cell_order must be 'source'")
    # The directory of the temporary files is checked as to_h5ad checks it.
    with pytest.raises(TypeError) as airr:
        store.repertoire.export_airr(receptors, path, temp_dir=5)
    with pytest.raises(TypeError) as h5ad:
        to_h5ad(store.RNA, str(tmp_path / "x.h5ad"), temp_dir=5)
    assert (
        str(airr.value)
        == str(h5ad.value)
        == ("temp_dir must be a path or None, not int")
    )
    assert not path.exists() and not table.exists()


@pytest.mark.parametrize("width", ["fixed", "variable"])
def test_packed_cell_ids_keep_only_their_bytes_and_offsets_charged(
    tmp_path, width
) -> None:
    # Cell IDs of differing lengths, some beyond ASCII, read a few rows at a
    # time in reverse; each slice that is read is let go once packed, as
    # fixed-width or variable-width text, which another tool can store.
    values = np.asarray(
        [
            f"cell-{index}" + "é" * (index % 7) + "x" * (index % 40)
            for index in range(500)
        ]
    )
    group = zarr.open_group(tmp_path / "ids.zarr", mode="w")
    array = group.create_array(
        "ids",
        data=values if width == "fixed" else values.astype(np.dtypes.StringDType()),
        chunks=(64,),
    )
    rows = np.arange(len(values))[::-1].copy()
    ledger = MemoryLedger(None, "Packing the cells' IDs")

    packed, longest = repertoire_operations._packed_text(
        ledger, array, rows, 4_096, item="the cells' IDs"
    )

    encoded = [value.encode("utf-8") for value in values[rows]]
    assert packed.data.tobytes() == b"".join(encoded)
    assert np.diff(packed.offsets).tolist() == [len(value) for value in encoded]
    assert longest == max(map(len, encoded))
    assert ledger.held_bytes == 8 * (len(rows) + 1) + sum(map(len, encoded))
