"""Read the immune receptor chains of a set of cells from their contig files.

Cell Ranger's contig annotations and AIRR Rearrangement files name each
contig's cell by its barcode. Reading them checks the files and their barcode
options in a canonical order (``contig_sources``), parses each file in chunks
of rows, joins each contig to a cell through ``CellBarcodeJoin`` and encodes
the cells' contigs (``encode_contigs``); the chains of each cell are then
ranked and its receptor labeled (:func:`cytearc.repertoire.chains.rank_receptors`).
``read_receptors`` takes these steps for cell IDs given without a store, and
``ds.repertoire.import_receptors`` takes the same steps for a store's cells,
so both read, join, count and rank alike.
"""

import os
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from ..metadata.cell_barcodes import (
    BarcodeFile,
    CellBarcodeJoin,
    barcode_files,
    empty_files_rule,
    files_text,
    unmatched_barcode_rules,
)
from ..metadata.records import RAGGED, RecordTable
from ..repertoire.chains import ChainIndex, rank_receptors
from ..repertoire.contigs import FIELDS, contig_encoder
from ..repertoire.receptors import (
    SLOT_FIELDS,
    ImmuneReceptors,
    contig_frame,
    receptor_cell_frame,
    receptor_table_bytes,
)
from ..storage.budget import default_ledger
from ..utils.arguments import bool_argument, quoted_value
from ..utils.memory_budget import MemoryLedger
from ..utils.warnings import DiagnosticWarning, warn
from .airr import (
    AIRR_FORMAT,
    airr_columns,
    contig_file_format,
    iter_airr_rearrangements,
)
from .cellranger import CELLRANGER_VDJ_FORMAT, iter_vdj_contigs, vdj_contig_columns

__all__ = [
    "IMPORT_BYTES_PER_CELL",
    "PEAK_PER_ENCODED_BYTE",
    "RANKING_FIELDS",
    "ContigSource",
    "contig_sources",
    "empty_contig_files_rule",
    "encode_contigs",
    "import_diagnostics",
    "read_receptors",
]

#: The fields that ranking a cell's chains reads, which every read parses:
#: the contig's ID, locus, junctions, flags and counts.
RANKING_FIELDS = (
    "sequence_id",
    "locus",
    "junction",
    "junction_aa",
    "productive",
    "umi_count",
    "duplicate_count",
    "consensus_count",
    "is_cell",
    "high_confidence",
)
#: At its peak, while it orders the contigs, ranks the chains and writes the
#: artifact, an import holds up to three times the bytes of its encoded
#: contigs beside what it holds for each selected cell.
PEAK_PER_ENCODED_BYTE = 3
#: Bytes that a read holds for each cell beside the join's lookup of the
#: cells' IDs and their text, which the join counts: the selection, and each
#: cell's chain slots, counts and labels, about 70 bytes as their arrays add
#: up.
IMPORT_BYTES_PER_CELL = 100
# Parsing a chunk of a contig file holds its raw text, its split fields and
# the parsed table, about 64 bytes for each field of a row. Chunks hold
# 1,000 to 50,000 rows.
_PARSE_BYTES_PER_FIELD = 64
_LEAST_PARSED_ROWS = 1_000
_MOST_PARSED_ROWS = 50_000


@dataclass(frozen=True, slots=True)
class ContigSource:
    """One contig file of an import, its format and the columns of its header."""

    file: BarcodeFile
    format: str
    n_columns: int

    def record(self) -> dict[str, Any]:
        """Return the file's identity: its format, bytes and barcode options."""
        return {"format": self.format, **self.file.record()}


def contig_sources(
    paths: Any,
    *,
    barcode_prefix: Any,
    barcode_suffix: Any,
    barcode_pattern: Any,
    format: Any,
) -> tuple[ContigSource, ...]:
    """Check the files of an import and their options, in canonical order.

    Each file's format is ``format``, or is read from its header when
    ``format`` is None.
    """
    formats = (CELLRANGER_VDJ_FORMAT, AIRR_FORMAT)
    if format is not None and not isinstance(format, str):
        raise TypeError("format must be a format name or None")
    if format is not None and format not in formats:
        raise ValueError(
            "format must be "
            + " or ".join(quoted_value(name) for name in formats)
            + f", or None to read each file's format from its header, not {quoted_value(format)}"
        )
    files = barcode_files(
        paths,
        barcode_prefix=barcode_prefix,
        barcode_suffix=barcode_suffix,
        barcode_pattern=barcode_pattern,
        what="contig file",
    )
    sources = []
    for file in files:
        file_format = format or contig_file_format(file.path)
        header = (
            vdj_contig_columns(file.path)
            if file_format == CELLRANGER_VDJ_FORMAT
            else airr_columns(file.path)
        )
        sources.append(
            ContigSource(file=file, format=file_format, n_columns=len(header))
        )
    return tuple(sources)


def _contig_chunks(
    source: ContigSource, chunk_rows: int, fields: Sequence[str] | None
) -> Iterator[tuple[np.ndarray, pd.DataFrame]]:
    if source.format == CELLRANGER_VDJ_FORMAT:
        return iter_vdj_contigs(source.file.path, chunk_rows=chunk_rows, fields=fields)
    return iter_airr_rearrangements(
        source.file.path, chunk_rows=chunk_rows, fields=fields
    )


def encode_contigs(
    sources: Sequence[ContigSource],
    join: CellBarcodeJoin,
    ledger: MemoryLedger,
    *,
    fields: Sequence[str] | None = None,
) -> RecordTable:
    """Read the contig files and encode the contigs of the selected cells.

    Each contig joins the selected cell that its barcode names, through
    ``join``, which counts the contigs and barcodes of the files and those
    that match no selected cell. Each file is parsed in chunks of as many
    rows as half the ledger's room holds, from 1,000 to 50,000, or 50,000
    without a budget, so that the encoded contigs keep the other half; a
    chunk's parse is charged beside the contigs encoded so far before the
    file is read and held until it is read, since the reader keeps each
    chunk's text until it parses the next, and after each chunk, the peak
    that the encoded contigs reach while the caller orders them, ranks the
    chains and writes or tabulates them.

    Args:
        sources: The files, in canonical order.
        join: The join of barcodes to the selected cells.
        ledger: What the caller holds, and the budget.
        fields: The fields to parse and encode, or None for every field that
            the files hold; the other columns are not read.

    Raises:
        MemoryBudgetError: If a chunk's parse or the peak would pass the
            ledger's budget.
        ValueError: If a contig of a selected cell has no ID, or an ID repeats
            among the contigs of selected cells within one file.
    """
    encoder = contig_encoder(ledger)
    for position, source in enumerate(sources):
        per_row = _PARSE_BYTES_PER_FIELD * source.n_columns
        # The encoder holds the contigs encoded so far, which the room leaves
        # out; a chunk takes half of what the room and they leave together.
        room = ledger.room
        fitting = (
            _MOST_PARSED_ROWS
            if room is None
            else (room - encoder.nbytes) // 2 // per_row
        )
        chunk_rows = min(_MOST_PARSED_ROWS, max(_LEAST_PARSED_ROWS, fitting))
        chunks = _contig_chunks(source, chunk_rows, fields)
        # The reader keeps a chunk's text until it parses the next, so a
        # chunk's parse stays charged until the file is read.
        parsing = chunk_rows * per_row
        ledger.hold(f"a chunk of {chunk_rows} contig rows as parsed", parsing)
        while True:
            parsed = next(chunks, None)
            if parsed is None:
                break
            chunk = parsed[1]
            rows = join.cells(source.file, chunk["cell_id"].to_numpy(dtype=object))
            matched = rows >= 0
            encoder.add(
                chunk.loc[matched].drop(columns="cell_id"), rows[matched], position
            )
            del chunk, parsed, rows, matched
            # Beside the contigs encoded, which the encoder holds; the parse is
            # let go before the peak, so only what the copies of the contigs
            # take beyond it counts beside what is held now.
            ledger.peak(
                f"the {encoder.n_records} contigs of the selected cells at the "
                "import's peak",
                max(0, (PEAK_PER_ENCODED_BYTE - 1) * encoder.nbytes - parsing),
            )
        ledger.release(parsing)
    if encoder.missing_ids:
        raise ValueError(
            f"{encoder.missing_ids} contigs of the selected cells have no "
            "sequence_id (contig_id in Cell Ranger's files)"
        )
    repeated = encoder.repeated_ids()
    if repeated:
        position, name = repeated[0]
        raise ValueError(
            f"Contig ID {quoted_value(name)} repeats in "
            f"{quoted_value(os.fspath(sources[position].file.path))}; each contig "
            "of a file needs its own ID. Cell Ranger's TCR and BCR files of one "
            "sample share contig IDs, so pass them as two files"
        )
    return encoder.finish()


def import_diagnostics(
    join: CellBarcodeJoin, sources: Sequence[ContigSource], index: ChainIndex
) -> dict[str, Any]:
    """Count the barcodes and contigs that an import's files gave, as it saves them.

    These are the join's counts of the files' barcodes, those that match no
    cell and those of cells outside the selection, with examples of each,
    then ``fileContigs``, the files' contigs, ``contigsPerFile``, those of
    each file in the canonical order of the files, ``unmatchedContigs``,
    those that match no selected cell, and ``cellsWithChain``, the selected
    cells with a chain.
    """
    return {
        **join.diagnostics(),
        "fileContigs": join.n_rows,
        "contigsPerFile": join.file_rows([source.file for source in sources]),
        "unmatchedContigs": join.n_unmatched_rows,
        "cellsWithChain": int(np.count_nonzero(index.has_receptor)),
    }


def empty_contig_files_rule(sources: Sequence[ContigSource]) -> Any:
    """Return the warning of an import's files that hold no contig, naming them."""
    return empty_files_rule(
        "contigsPerFile",
        "contig",
        [source.file for source in sources],
        kind="contig",
        item="a receptor",
        remedy=(
            "Pass a file that holds the V(D)J library's contigs, such as "
            "Cell Ranger's filtered_contig_annotations.csv.",
            "Pass files that hold the V(D)J library's contigs, such as "
            "Cell Ranger's filtered_contig_annotations.csv.",
        ),
    )


def _checked_fields(fields: Any) -> tuple[str, ...]:
    """The fields of a read's tables, in the order of ``FIELDS``."""
    if fields is None:
        return SLOT_FIELDS
    if isinstance(fields, str) or not isinstance(fields, Sequence):
        raise TypeError("fields must be a sequence of AIRR field names or None")
    unknown = [name for name in fields if name not in FIELDS]
    if unknown:
        raise ValueError(
            "fields names "
            + ", ".join(quoted_value(str(name)) for name in unknown)
            + ", which are not contig fields; contig fields are those of "
            "cytearc.repertoire.FIELDS"
        )
    return tuple(name for name in FIELDS if name in set(fields))


def _checked_cell_ids(cell_ids: Any) -> np.ndarray:
    """The cell IDs as an object array of text, refusing other values."""
    if isinstance(cell_ids, str) or not isinstance(
        cell_ids, Sequence | np.ndarray | pd.Index | pd.Series
    ):
        raise TypeError("cell_ids must be a sequence of text cell IDs")
    ids = np.asarray(cell_ids, dtype=object).reshape(-1)
    if not len(ids):
        raise ValueError("cell_ids holds no cell")
    if pd.api.types.infer_dtype(ids, skipna=False) != "string":
        raise TypeError(
            "cell_ids must be text, every one of them, without missing IDs; "
            "convert numbered IDs to text first"
        )
    return ids


def _warn(diagnostics: dict[str, Any], rules: Sequence[Any]) -> None:
    """Give the warnings that the rules derive from the read's diagnostics."""
    for rule in rules:
        if rule.applies(diagnostics):
            warn(
                DiagnosticWarning(
                    rule.message(diagnostics),
                    "read_receptors",
                    rule.name,
                    diagnostics[rule.name],
                )
            )


def read_receptors(
    paths: str | os.PathLike[str] | Sequence[str | os.PathLike[str]],
    cell_ids: Any,
    *,
    barcode_prefix: str | Sequence[str | None] | None = None,
    barcode_suffix: str | Sequence[str | None] | None = None,
    barcode_pattern: str | Sequence[str | None] | None = None,
    format: str | None = None,
    productive_only: bool = True,
    fields: Sequence[str] | None = None,
) -> ImmuneReceptors:
    """Read the T and B cell receptor chains of a set of cells from their contig files, without a store.

    The receptors are those that ``ds.repertoire.load_receptors`` gives after
    ``ds.repertoire.import_receptors``, which read, join and rank the contigs
    with the same code. The files are Cell Ranger's contig annotations,
    ``filtered_contig_annotations.csv`` or ``all_contig_annotations.csv``, or
    AIRR Rearrangement files with a ``cell_id`` field, such as Cell Ranger's
    ``airr_rearrangement.tsv``, plain or gzip-compressed; each file's format
    is read from its header unless ``format`` names it. Pass the TCR and BCR
    files of one library together, so a cell with both kinds of chain is
    found.

    A contig's cell ID is its file's ``barcode_prefix``, its barcode and
    ``barcode_suffix``, matched exactly to ``cell_ids``; ``barcode_pattern``
    keeps the part of each barcode that its ``barcode`` group matches first.
    Each cell's chains are ranked as scirpy ranks them, as the repertoire
    API reference describes, and fill its ``VJ_1``, ``VJ_2``, ``VDJ_1`` and
    ``VDJ_2`` slots; a cell without a chain is ``"no IR"``.

    Only the fields that ranking the chains reads and those of ``fields``
    are parsed, so the sequences and alignments that make up most of an
    AIRR file are read only when ``fields`` names them. Barcodes that match
    no cell ID give a ``DiagnosticWarning`` that shows some of them beside a
    cell ID, and files without a contig give another.

    Args:
        paths: One contig file, or several.
        cell_ids: The cells' IDs, as text, one per cell, such as
            ``"sample1_AAACCTGAGAAACCAT-1"``.
        barcode_prefix: Text before each barcode in the cell IDs: one for
            every file, or one per file. None adds nothing.
        barcode_suffix: Text after each barcode in the cell IDs, such as
            ``"-1"``: one for every file, or one per file.
        barcode_pattern: A regular expression whose named group ``barcode``
            is the part of each barcode that names the cell, found as
            ``re.search`` finds it, such as ``r"^(?P<barcode>[ACGT]{16})"``;
            a barcode it does not match names no cell. One for every file,
            or one per file.
        format: ``"cellranger"`` or ``"airr"`` for every file, or None to read
            each file's format from its header.
        productive_only: Count only productive contigs as chains.
        fields: The contig fields of the tables, by AIRR name, or None for
            ``SLOT_FIELDS``; ``cytearc.repertoire.FIELDS`` reads every field,
            as an AIRR export needs. A field that no file holds is left out.

    Returns:
        The receptors: one row per cell, in the order of ``cell_ids``, with
        its labels and its slots' fields, and one row per contig of the
        cells, with ``fields``, as ``ImmuneReceptors`` describes them; their
        ``diagnostics``, the counts of the files' barcodes and contigs that an
        import saves, and ``sources``, each file's format, SHA-256 and barcode
        options.

    Raises:
        TypeError: If an argument has the wrong type, or a cell ID is not
            text.
        ValueError: If ``cell_ids`` is empty or repeats an ID, a file is
            neither format or not the named one, is malformed or repeats a
            contig ID, as a file that joins a sample's TCR and BCR files
            does, a file is listed twice with the same prefix and suffix, an
            option lists a value for another number of files, a pattern has
            no ``barcode`` group, or ``fields`` names a field that is not a
            contig field.
        FileNotFoundError: If a file does not exist.
        MemoryBudgetError: If reading would pass the default memory budget,
            ``CYTEARC_MEM_BUDGET`` or 75% of the machine's memory, as the
            store's import and load charge it: the files' chunks as they are
            parsed, three times the bytes of the encoded contigs at their
            peak, 100 bytes for each cell beside its ID, and the tables.
    """
    productive_only = bool_argument(productive_only, "productive_only")
    wanted = _checked_fields(fields)
    ids = _checked_cell_ids(cell_ids)
    sources = contig_sources(
        paths,
        barcode_prefix=barcode_prefix,
        barcode_suffix=barcode_suffix,
        barcode_pattern=barcode_pattern,
        format=format,
    )
    n_cells = len(ids)
    ledger = default_ledger(
        f"Reading the contigs of {n_cells} cells",
        remedy="pass fewer cell IDs or fields",
    )
    ledger.hold(
        "each cell's chain slots, counts and labels", IMPORT_BYTES_PER_CELL * n_cells
    )
    join = CellBarcodeJoin(ids, ledger=ledger)
    parsed = tuple(name for name in FIELDS if name in {*RANKING_FIELDS, *wanted})
    table = encode_contigs(sources, join, ledger, fields=parsed)
    index, quality = rank_receptors(table, n_cells, productive_only=productive_only)
    kept = [name for name in wanted if name in table.fields]
    ledger.peak(
        "the tables of the cells and the contigs",
        receptor_table_bytes(
            n_cells,
            table.n_records,
            kept,
            sum(len(table.ragged[name][0]) for name in kept if FIELDS[name] == RAGGED),
        ),
    )
    cells = receptor_cell_frame(
        ids,
        table,
        receptor_type=quality.receptor_type,
        receptor_subtype=quality.receptor_subtype,
        chain_pairing=quality.chain_pairing,
        n_vj=index.n_vj,
        n_vdj=index.n_vdj,
        slots=index.slots,
        fields=kept,
    )
    chains = contig_frame(
        ids,
        contig_cells=table.cells,
        slots=index.slots,
        eligible=index.eligible,
        columns=((name, table.column(name)) for name in kept),
    )
    diagnostics = import_diagnostics(join, sources, index)
    _warn(
        diagnostics,
        (
            *unmatched_barcode_rules(files_text("contig", len(sources)), str(ids[0])),
            empty_contig_files_rule(sources),
        ),
    )
    return ImmuneReceptors(
        cells=cells,
        chains=chains,
        fields=table.fields,
        productive_only=productive_only,
        diagnostics=diagnostics,
        sources=tuple(source.record() for source in sources),
    )
