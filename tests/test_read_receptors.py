"""Reading immune receptor contigs of cells given by ID, without a store.

Hand-written contig rows of eight cells pin the chain ranking, the labels, the
categorical slot fields and the fields read; the synthetic truth, written in
every encoding of ``tests/clone_truth.py``, checks that each recovers every
cell's chains and that ``read_receptors`` gives the tables that the store's
import and load give.
"""

import gzip
import shutil
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from cytearc import DiagnosticWarning
from cytearc.readers import read_receptors
from cytearc.repertoire import (
    CHAIN_PAIRINGS,
    FIELDS,
    RECEPTOR_SUBTYPES,
    RECEPTOR_TYPES,
    SLOT_FIELDS,
)
from cytearc.utils.digest import file_sha256
from cytearc.utils.memory_budget import MemoryBudgetError
from tests.clone_helpers import (
    AIRR_ROWS,
    BCR_ROWS,
    CELLRANGER_HEADER,
    N_RECEPTOR_CELLS,
    TCR_ROWS,
    airr_file,
    bcr_file,
    every_cell,
    tcr_file,
    write_lines,
    write_truth_store,
)
from tests.memory_helpers import climb_refusals
from tests.clone_truth import (
    N_OUTSIDE,
    RECEPTOR_SLOTS,
    SAMPLES,
    clone_truth,
    receptor_truth,
    write_airr_contigs,
    write_cellranger_contigs,
)

CELL_IDS = [f"cell{index}" for index in range(N_RECEPTOR_CELLS)]
TRUTH = clone_truth()
RECEPTORS = receptor_truth(TRUTH)
ENCODINGS = ("filtered", "all", "release_4", "gzip", "airr", "airr_without_locus")


def _quiet_read(*args, **options):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DiagnosticWarning)
        return read_receptors(*args, **options)


def test_reading_ranks_and_labels_each_cells_chains(tmp_path) -> None:
    receptors = _quiet_read(
        [tcr_file(tmp_path), bcr_file(tmp_path), airr_file(tmp_path)], CELL_IDS
    )
    cells = receptors.cells
    assert cells.index.tolist() == CELL_IDS and cells.index.name == "ids"
    # The labels that the rows give each cell, derived by hand.
    assert cells["receptor_type"].tolist() == [
        "ambiguous",
        "TCR",
        "TCR",
        "multichain",
        "BCR",
        "no IR",
        "BCR",
        "no IR",
    ]
    assert cells["chain_pairing"].tolist() == [
        "ambiguous",
        "extra VJ",
        "orphan VDJ",
        "multichain",
        "single pair",
        "no IR",
        "single pair",
        "no IR",
    ]
    for column, categories in (
        ("receptor_type", RECEPTOR_TYPES),
        ("receptor_subtype", RECEPTOR_SUBTYPES),
        ("chain_pairing", CHAIN_PAIRINGS),
    ):
        assert list(cells[column].cat.categories) == list(categories)
    assert cells["n_vj"].tolist() == [1, 2, 0, 0, 1, 0, 1, 0]
    assert cells["n_vdj"].tolist() == [2, 1, 1, 3, 1, 0, 1, 0]
    assert cells["n_contigs"].tolist() == [3, 3, 2, 3, 2, 1, 2, 0]
    # cell1's alpha chains rank by UMIs, cell3's three beta chains keep the
    # two with most, and cell2's non-productive alpha chain fills no slot.
    assert cells.loc["cell1", ["VJ_1_junction_aa", "VJ_2_junction_aa"]].tolist() == [
        "CAVG",
        "CAVH",
    ]
    assert cells.loc["cell3", ["VDJ_1_junction_aa", "VDJ_2_junction_aa"]].tolist() == [
        "CASSI",
        "CASSK",
    ]
    assert pd.isna(cells.loc["cell2", "VJ_1_junction_aa"])
    assert cells.loc["cell0", "VDJ_2_locus"] == "IGH"
    assert cells.loc["cell6", "VJ_1_locus"] == "IGL"  # inferred from its calls
    assert cells.loc["cell0", "VDJ_1_umi_count"] == 8
    assert pd.isna(cells.loc["cell7", "VDJ_1_umi_count"])
    assert "VJ_1_d_call" not in cells.columns


def test_slot_text_is_categorical_over_the_values_that_slots_hold(tmp_path) -> None:
    cells = _quiet_read(tcr_file(tmp_path), CELL_IDS).cells
    # Every junction of a chain in a slot, in code point order: not cell2's
    # non-productive CAVI, cell3's third beta chain CASSL, cell5's flagged
    # CASSM or the outside barcode's CASSN.
    expected = ["CASSF", "CASSG", "CASSH", "CASSI", "CASSK", "CAVF", "CAVG", "CAVH"]
    columns = [f"{slot}_junction_aa" for slot in RECEPTOR_SLOTS]
    for column in columns:
        assert isinstance(cells[column].dtype, pd.CategoricalDtype)
        assert list(cells[column].cat.categories) == expected
    # A code names one junction in every slot.
    assert cells.loc["cell1", "VDJ_1_junction_aa"] == "CASSG"
    assert cells[columns[0]].cat.codes["cell1"] == expected.index("CAVG")
    assert cells[columns[2]].cat.codes["cell1"] == expected.index("CASSG")
    # d_call belongs to the VDJ slots, where cell0's beta chain alone has one.
    assert list(cells["VDJ_1_d_call"].cat.categories) == ["TRBD1"]
    assert list(cells["VDJ_2_d_call"].cat.categories) == ["TRBD1"]
    assert cells["VDJ_1_umi_count"].dtype == "Int64"


def test_the_chains_table_holds_every_contig_of_the_cells(tmp_path) -> None:
    paths = [tcr_file(tmp_path), bcr_file(tmp_path), airr_file(tmp_path)]
    chains = _quiet_read(paths, CELL_IDS, fields=list(FIELDS)).chains
    # The rows of the files, less the outside barcode's.
    assert len(chains) == len(TCR_ROWS) + len(BCR_ROWS) + len(AIRR_ROWS) - 1
    by_id = chains.set_index("sequence_id")
    assert by_id.loc["cell2_contig_2", "chain"] == np.False_  # non-productive
    assert by_id.loc["cell3_contig_3", ["chain", "slot"]].tolist() == [True, ""]
    assert by_id.loc["cell1_contig_2", "slot"] == "VJ_2"
    assert by_id.loc["cell6_contig_1", "sequence_alignment"] == "ACGT-ACGT"
    assert chains["junction_aa"].dtype == "string"


def test_only_the_fields_asked_and_those_that_rank_chains_are_read(tmp_path) -> None:
    # A value of the wrong kind in a column that ranking does not read, which
    # parsing every field refuses.
    rows = list(TCR_ROWS)
    rows[0] = rows[0].replace("TRAJ1,TRAC,true,true,", "TRAJ1,TRAC,maybe,true,")
    path = tcr_file(tmp_path, rows, "odd.csv")
    with pytest.raises(ValueError, match="full_length"):
        _quiet_read(path, CELL_IDS, fields=list(FIELDS))
    receptors = _quiet_read(path, CELL_IDS, fields=["junction_aa"])
    assert "full_length" not in receptors.fields
    assert set(receptors.fields) == {
        "sequence_id",
        "locus",
        "junction",
        "junction_aa",
        "productive",
        "umi_count",
        "consensus_count",
        "is_cell",
        "high_confidence",
    }
    assert list(receptors.chains.columns) == ["ids", "slot", "chain", "junction_aa"]
    assert [name for name in receptors.cells.columns if name.startswith("VJ_1")] == [
        "VJ_1_junction_aa"
    ]
    # The ranking reads its fields all the same.
    assert receptors.cells.loc["cell1", "VJ_1_junction_aa"] == "CAVG"
    empty = _quiet_read(path, CELL_IDS, fields=[])
    assert list(empty.chains.columns) == ["ids", "slot", "chain"]
    assert empty.cells.columns.tolist()[-1] == "n_contigs"


def test_a_file_without_a_locus_reads_its_gene_calls_to_infer_one(tmp_path) -> None:
    receptors = _quiet_read(airr_file(tmp_path), CELL_IDS, fields=["junction_aa"])
    assert receptors.cells.loc["cell6", "receptor_subtype"] == "IGH+IGL"
    # The calls are read for the locus and let go.
    assert "v_call" not in receptors.fields and "locus" in receptors.fields
    # A field that no file holds is left out.
    counts = _quiet_read(airr_file(tmp_path), CELL_IDS)
    assert "VJ_1_umi_count" not in counts.cells.columns
    assert "VJ_1_consensus_count" in counts.cells.columns


def test_the_slot_fields_are_read_by_default(tmp_path) -> None:
    receptors = _quiet_read(tcr_file(tmp_path), CELL_IDS)
    assert list(receptors.chains.columns) == [
        "ids",
        "slot",
        "chain",
        *(name for name in SLOT_FIELDS),
    ]


def test_a_barcode_that_matches_no_cell_is_shown_beside_a_cell_id(tmp_path) -> None:
    with pytest.warns(DiagnosticWarning) as caught:
        receptors = read_receptors(tcr_file(tmp_path), CELL_IDS)
    messages = [str(warning.message) for warning in caught]
    # cell0, cell1, cell2, cell3, cell5 and outside-1 are the file's barcodes.
    assert messages == [
        "1 of 6 barcodes of the contig file match no cell ID, for example "
        "'outside-1', and a cell ID is 'cell0'. Check barcode_prefix, "
        "barcode_suffix and barcode_pattern against the cell IDs."
    ]
    assert caught[0].message.diagnostic == "unmatchedBarcodes"
    assert caught[0].message.operation == "read_receptors"
    diagnostics = receptors.diagnostics
    assert diagnostics["fileBarcodes"] == 6
    assert diagnostics["unmatchedBarcodes"] == 1
    assert diagnostics["unselectedBarcodes"] == 0
    assert diagnostics["unmatchedBarcodeExamples"] == ["outside-1"]
    assert diagnostics["fileContigs"] == len(TCR_ROWS)
    assert diagnostics["contigsPerFile"] == [len(TCR_ROWS)]
    assert diagnostics["unmatchedContigs"] == 1
    # cell0 to cell3 have a chain; cell5's one contig is flagged.
    assert diagnostics["cellsWithChain"] == 4


def test_barcode_options_name_the_cells(tmp_path) -> None:
    ids = [f"s1__{cell}-1" for cell in CELL_IDS]
    with pytest.warns(DiagnosticWarning, match="a cell ID is 's1__cell0-1'"):
        unnamed = read_receptors(tcr_file(tmp_path), ids)
    assert set(unnamed.cells["receptor_type"]) == {"no IR"}
    affixed = _quiet_read(
        tcr_file(tmp_path), ids, barcode_prefix="s1__", barcode_suffix="-1"
    )
    assert affixed.cells.loc["s1__cell1-1", "VJ_1_junction_aa"] == "CAVG"
    # A pattern keeps the part of each barcode that names the cell.
    rows = [row.replace("cell", "xcell", 1) for row in TCR_ROWS]
    patterned = _quiet_read(
        tcr_file(tmp_path, rows, "x.csv"),
        CELL_IDS,
        barcode_pattern=r"^x(?P<barcode>cell\d)$",
    )
    pd.testing.assert_frame_equal(
        patterned.cells, _quiet_read(tcr_file(tmp_path), CELL_IDS).cells
    )
    assert patterned.sources[0]["barcode_pattern"] == r"^x(?P<barcode>cell\d)$"


def test_sources_identify_the_files_and_their_options(tmp_path) -> None:
    tcr, bcr = tcr_file(tmp_path), bcr_file(tmp_path)
    forward = _quiet_read([tcr, bcr], CELL_IDS, barcode_prefix=[None, None])
    backward = _quiet_read([bcr, tcr], CELL_IDS)
    assert forward.sources == backward.sources
    assert {source["sha256"] for source in forward.sources} == {
        file_sha256(tcr),
        file_sha256(bcr),
    }
    assert [source["sha256"] for source in forward.sources] == sorted(
        file_sha256(path) for path in (tcr, bcr)
    )
    assert {source["format"] for source in forward.sources} == {"cellranger"}
    pd.testing.assert_frame_equal(forward.cells, backward.cells)


def test_a_compressed_file_reads_as_the_plain_one(tmp_path) -> None:
    plain = tcr_file(tmp_path)
    packed = tmp_path / "tcr.csv.gz"
    with gzip.open(packed, "wb") as handle:
        handle.write(plain.read_bytes())
    pd.testing.assert_frame_equal(
        _quiet_read(packed, CELL_IDS).cells, _quiet_read(plain, CELL_IDS).cells
    )


def test_non_productive_chains_count_when_asked(tmp_path) -> None:
    cells = _quiet_read(tcr_file(tmp_path), CELL_IDS, productive_only=False).cells
    assert cells.loc["cell2", "VJ_1_junction_aa"] == "CAVI"
    assert cells.loc["cell2", "chain_pairing"] == "single pair"


def test_a_file_without_contig_rows_warns_and_gives_no_receptor(tmp_path) -> None:
    path = write_lines(tmp_path, "empty.csv", CELLRANGER_HEADER, [])
    with pytest.warns(DiagnosticWarning, match="The import read no contig from"):
        receptors = read_receptors(path, CELL_IDS)
    assert set(receptors.cells["receptor_type"]) == {"no IR"}
    assert receptors.diagnostics["contigsPerFile"] == [0]
    assert len(receptors.chains) == 0


def test_joined_tcr_and_bcr_files_are_refused_with_their_cause(tmp_path) -> None:
    # cell0's TCR and BCR contigs are both named cell0_contig_1.
    joined = write_lines(tmp_path, "joined.csv", CELLRANGER_HEADER, TCR_ROWS + BCR_ROWS)
    with pytest.raises(
        ValueError,
        match="'cell0_contig_1' repeats in .*; each contig of a file needs its own "
        "ID. Cell Ranger's TCR and BCR files of one sample share contig IDs, so pass "
        "them as two files$",
    ):
        read_receptors(joined, CELL_IDS)
    # As two files, the same IDs are two contigs.
    receptors = _quiet_read([tcr_file(tmp_path), bcr_file(tmp_path)], CELL_IDS)
    assert receptors.cells.loc["cell0", "receptor_type"] == "ambiguous"


@pytest.mark.parametrize(
    ("cell_ids", "error", "message"),
    [
        ([0, 1, 2], TypeError, "cell_ids must be text"),
        (["cell0", None], TypeError, "cell_ids must be text"),
        ("cell0", TypeError, "sequence of text cell IDs"),
        ([], ValueError, "cell_ids holds no cell"),
        (["cell0", "cell1", "cell0"], ValueError, "The cell ID 'cell0' repeats"),
    ],
)
def test_cell_ids_are_checked(tmp_path, cell_ids, error, message) -> None:
    with pytest.raises(error, match=message):
        read_receptors(tcr_file(tmp_path), cell_ids)


@pytest.mark.parametrize(
    ("options", "error", "message"),
    [
        ({"fields": "junction_aa"}, TypeError, "fields must be a sequence"),
        ({"fields": ["cdr4"]}, ValueError, "fields names 'cdr4'"),
        ({"format": "fasta"}, ValueError, "format must be"),
        ({"productive_only": "yes"}, TypeError, "productive_only"),
        ({"barcode_prefix": ["a", "b"]}, ValueError, "lists 2 values for 1"),
        ({"barcode_pattern": "cell"}, ValueError, "no named group 'barcode'"),
    ],
)
def test_options_are_checked(tmp_path, options, error, message) -> None:
    with pytest.raises(error, match=message):
        read_receptors(tcr_file(tmp_path), CELL_IDS, **options)


def test_files_that_are_neither_format_or_missing_are_refused(tmp_path) -> None:
    other = tmp_path / "other.txt"
    other.write_text("a,b\n1,2\n")
    with pytest.raises(ValueError, match="is neither an AIRR Rearrangement file"):
        read_receptors(other, CELL_IDS)
    with pytest.raises(FileNotFoundError):
        read_receptors(tmp_path / "missing.csv", CELL_IDS)
    # An AIRR file without a locus or gene calls cannot give chains.
    bare = write_lines(
        tmp_path, "bare.tsv", "cell_id\tsequence_id\tjunction_aa\tproductive", []
    )
    with pytest.raises(ValueError, match="lacks the fields 'locus'"):
        read_receptors(bare, CELL_IDS)


def _write_truth(folder: Path, encoding: str) -> list[Path]:
    """Write each sample's TCR and BCR contigs of the truth in one encoding."""
    paths = []
    for sample in SAMPLES:
        if encoding.startswith("airr"):
            path = folder / f"{sample}_airr_rearrangement.tsv"
            write_airr_contigs(
                RECEPTORS, path, sample=sample, with_locus=encoding == "airr"
            )
            paths.append(path)
            continue
        for receptor in ("TCR", "BCR"):
            path = folder / f"{sample}_{receptor}_{encoding}.csv"
            write_cellranger_contigs(
                RECEPTORS,
                path,
                sample=sample,
                receptor=receptor,
                all_contigs=encoding == "all",
                release="4" if encoding == "release_4" else "5",
                compress=encoding == "gzip",
            )
            paths.append(path)
    return paths


def _plain(frame: pd.DataFrame) -> pd.DataFrame:
    """Values as text, a missing one as "-", so tables compare cell by cell."""
    values = frame.astype(object)
    return values.where(values.notna(), "-").astype(str)


@pytest.mark.parametrize("encoding", ENCODINGS)
def test_every_encoding_recovers_the_receptors_of_the_truth(tmp_path, encoding) -> None:
    paths = _write_truth(tmp_path, encoding)
    prefixes = [f"{path.name.split('_')[0]}__" for path in paths]
    with pytest.warns(DiagnosticWarning, match=f"{N_OUTSIDE} of .* match no cell ID"):
        receptors = read_receptors(paths, list(TRUTH.cell_ids), barcode_prefix=prefixes)
    expected = RECEPTORS.expected
    columns = [
        "receptor_type",
        "receptor_subtype",
        "chain_pairing",
        "n_vj",
        "n_vdj",
        *(f"{slot}_junction_aa" for slot in RECEPTOR_SLOTS),
    ]
    pd.testing.assert_frame_equal(
        _plain(receptors.cells.loc[expected.index, columns]), _plain(expected[columns])
    )
    assert receptors.diagnostics["unmatchedBarcodes"] == N_OUTSIDE


@pytest.fixture(scope="module")
def truth_store(tmp_path_factory):
    path = tmp_path_factory.mktemp("read_truth") / "store.zarr"
    return write_truth_store(path, TRUTH)


@pytest.mark.parametrize("encoding", ENCODINGS)
@pytest.mark.parametrize("fields", [None, ["junction_aa", "v_call"], []])
def test_reading_gives_the_tables_of_the_stores_import_and_load(
    truth_store, tmp_path, encoding, fields
) -> None:
    paths = _write_truth(tmp_path, encoding)
    prefixes = [f"{path.name.split('_')[0]}__" for path in paths]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DiagnosticWarning)
        ref = truth_store.repertoire.import_receptors(
            paths, cell_selection=every_cell(truth_store), barcode_prefix=prefixes
        )
        loaded = truth_store.repertoire.load_receptors(ref, fields=fields)
    asked = list(FIELDS) if fields is None else fields
    read = _quiet_read(
        paths, list(TRUTH.cell_ids), barcode_prefix=prefixes, fields=asked
    )
    pd.testing.assert_frame_equal(read.cells, loaded.cells)
    pd.testing.assert_frame_equal(read.chains, loaded.chains)
    assert read.diagnostics == loaded.diagnostics
    assert read.sources == loaded.sources
    assert read.productive_only == loaded.productive_only
    # Reading every field reads what the import stores.
    if fields is None:
        assert read.fields == loaded.fields


def test_a_moved_file_reads_alike(tmp_path) -> None:
    first = tcr_file(tmp_path)
    moved = tmp_path / "moved" / "renamed.csv"
    moved.parent.mkdir()
    shutil.copy(first, moved)
    one, two = _quiet_read(first, CELL_IDS), _quiet_read(moved, CELL_IDS)
    assert one.sources == two.sources
    pd.testing.assert_frame_equal(one.cells, two.cells)


def test_reading_refuses_the_default_budget_that_the_store_would_refuse(
    tmp_path, monkeypatch
) -> None:
    path = tcr_file(tmp_path)

    def run(budget: int):
        monkeypatch.setenv("CYTEARC_MEM_BUDGET", str(budget))
        return _quiet_read(path, CELL_IDS)

    refusals, receptors = climb_refusals(run, start=1024**2)
    # A chunk of a thousand rows of 18 fields as parsed passes 1 MiB.
    assert [refusal.item for refusal in refusals] == [
        "a chunk of 1000 contig rows as parsed"
    ]
    assert str(refusals[0]).endswith(
        "Raise CYTEARC_MEM_BUDGET to at least 2 MiB, or pass fewer cell IDs or fields."
    )
    assert isinstance(refusals[0], MemoryBudgetError)
    assert receptors.cells.loc["cell1", "VJ_1_junction_aa"] == "CAVG"
