"""The record of a set of cells' immune receptor chains.

Reading contigs, from files or from an ``immune_receptors`` artifact, gives
every contig of the cells and, for each cell, its ranked chains and its
receptor type, subtype and chain pairing (:mod:`cytearc.repertoire.chains`).
``ImmuneReceptors`` presents them as two tables: one row per cell, with the
main fields of each of its four chain slots side by side, and one row per
contig. ``receptor_cell_frame`` builds the first from encoded contigs and
``contig_frame`` the second from decoded fields, so ``read_receptors`` and
``ds.repertoire.load_receptors`` give the same tables.
"""

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from ..metadata.records import FLAG, INTEGER, RAGGED, TEXT, RecordTable, take_text
from ..utils.arguments import quoted_value
from ..utils.arrays import code_ranks
from .chains import CHAIN_PAIRINGS, RECEPTOR_SUBTYPES, RECEPTOR_TYPES, SLOTS
from .contigs import FIELDS

__all__ = [
    "SLOT_FIELDS",
    "ImmuneReceptors",
    "contig_frame",
    "receptor_cell_frame",
    "receptor_cells",
    "receptor_table_bytes",
    "slot_codes",
    "text_codes",
]

#: The fields of each chain slot in the table of cells, in column order:
#: text and counts; ``d_call`` belongs to the VDJ slots only.
SLOT_FIELDS = (
    "locus",
    "v_call",
    "d_call",
    "j_call",
    "c_call",
    "junction",
    "junction_aa",
    "umi_count",
    "consensus_count",
)

# Bytes that a decoded contig field takes in the table of contigs, per contig,
# besides the text of ragged fields.
_TABLE_BYTES_PER_FIELD = 64
# Bytes per cell of the table of cells without its slot fields: the cell IDs,
# the labels and chain counts as read and as table columns, and the slots.
_CELL_TABLE_BYTES_PER_CELL = 700


@dataclass(frozen=True, slots=True)
class ImmuneReceptors:
    """The immune receptor chains of a set of cells.

    Attributes:
        cells: One row per cell, indexed by cell ``ids``: ``receptor_type``,
            ``receptor_subtype`` and ``chain_pairing``, as categoricals of
            ``RECEPTOR_TYPES``, ``RECEPTOR_SUBTYPES`` and ``CHAIN_PAIRINGS``;
            ``multichain``, ``n_vj`` and ``n_vdj`` (the cell's chains of each
            arm), ``n_contigs`` (its contigs, chains or not), and for each
            slot, ``VJ_1``, ``VJ_2``, ``VDJ_1`` and ``VDJ_2``, the slot's
            chain fields, such as ``VDJ_1_junction_aa``, missing for an empty
            slot. Text fields are categoricals whose categories are the
            field's values that some slot holds, in code point order, shared
            by the field's slots, so a cell's code names the same value in
            every slot; counts are ``Int64``. Of ``SLOT_FIELDS``, the table
            holds those that were loaded, and ``d_call`` for the VDJ slots
            only.
        chains: One row per contig: the cell's ``ids``, its ``slot`` (``""``
            for a contig in no slot), ``chain`` (whether it counts as a chain)
            and each loaded field. Text is ``string``, counts and positions
            ``Int64`` and flags ``boolean``, each with ``<NA>`` where missing,
            and numbers are NaN where missing.
        fields: The contig fields that were read or stored, by AIRR name.
        productive_only: Whether only productive contigs count as chains.
        diagnostics: The counts of the files' barcodes and contigs, as the
            import saves them: ``fileBarcodes``, ``unmatchedBarcodes`` and
            ``unselectedBarcodes`` with up to five examples of each,
            ``fileContigs``, ``contigsPerFile``, ``unmatchedContigs`` and
            ``cellsWithChain``.
        sources: Each contig file's format, the SHA-256 of its bytes and its
            barcode options, ordered by SHA-256, so equal sources mean that
            the same files were read alike, whatever their paths and order.
    """

    cells: pd.DataFrame = field(repr=False)
    chains: pd.DataFrame = field(repr=False)
    fields: tuple[str, ...]
    productive_only: bool
    diagnostics: Mapping[str, Any] = field(repr=False)
    sources: tuple[Mapping[str, Any], ...] = field(repr=False)


def _field_column(kind: str, values: np.ndarray) -> Any:
    """Return stored values of one field kind in their table dtype."""
    if kind in (TEXT, RAGGED):
        # Text has pandas' string dtype, NA where missing, even in a column
        # without any text.
        return pd.array(np.asarray(values, dtype=object), dtype="string")
    if kind == INTEGER:
        integers = np.asarray(values, dtype=np.int64)
        missing = integers < 0
        return pd.arrays.IntegerArray(np.where(missing, 0, integers), missing)
    if kind == FLAG:
        flags = np.asarray(values, dtype=np.int8)
        return pd.arrays.BooleanArray(flags == 1, flags < 0)
    # Numbers keep NaN where missing.
    return np.asarray(values, dtype=np.float64)


def receptor_table_bytes(
    n_cells: int, n_contigs: int, fields: Sequence[str], ragged_bytes: int
) -> int:
    """What the tables of the cells and the contigs hold at most, for ``fields``.

    Each contig takes 64 bytes for each field and for its cell's ID, slot and
    chain flag, and its ragged fields twice their bytes; each cell takes 700
    bytes for its ID, labels and chain counts, and 64 for each slot field.

    Args:
        n_cells: The cells.
        n_contigs: The contigs.
        fields: The fields of the tables.
        ragged_bytes: The bytes of the contigs' ragged fields among ``fields``.
    """
    slot_columns = len(SLOTS) * sum(name in SLOT_FIELDS for name in fields)
    return (
        _TABLE_BYTES_PER_FIELD * n_contigs * (len(fields) + 3)
        + 2 * ragged_bytes
        + (_CELL_TABLE_BYTES_PER_CELL + _TABLE_BYTES_PER_FIELD * slot_columns) * n_cells
    )


def contig_frame(
    cell_ids: np.ndarray,
    *,
    contig_cells: np.ndarray,
    slots: np.ndarray,
    eligible: np.ndarray,
    columns: Iterable[tuple[str, np.ndarray]],
) -> pd.DataFrame:
    """Return the table of contigs.

    Args:
        cell_ids: The ``ids`` of the cells.
        contig_cells: Each contig's cell, as a position in ``cell_ids``.
        slots: The contig in each cell's slots, -1 for an empty slot.
        eligible: Whether each contig counts as a chain.
        columns: Each field and its decoded values, by AIRR name, in table
            order; a generator that decodes one field at a time holds one
            field's values as decoded at once.
    """
    n_contigs = len(contig_cells)
    slot_names = np.full(n_contigs, "", dtype=object)
    slots = np.asarray(slots, dtype=np.int64)
    for column, name in enumerate(SLOTS):
        filled = slots[:, column] >= 0
        slot_names[slots[filled, column]] = name
    frame: dict[str, Any] = {
        "ids": np.asarray(cell_ids, dtype=object)[np.asarray(contig_cells)],
        "slot": slot_names,
        "chain": np.asarray(eligible, dtype=bool),
    }
    for name, values in columns:
        frame[name] = _field_column(FIELDS[name], values)
    return pd.DataFrame(frame)


def receptor_cell_frame(
    cell_ids: np.ndarray,
    contigs: RecordTable,
    *,
    receptor_type: np.ndarray,
    receptor_subtype: np.ndarray,
    chain_pairing: np.ndarray,
    n_vj: np.ndarray,
    n_vdj: np.ndarray,
    slots: np.ndarray,
    fields: Sequence[str],
) -> pd.DataFrame:
    """Return the table of cells with each chain slot's fields.

    A text field of the slots is coded by the stored codes of its contigs:
    only the values that some slot holds are decoded, and they become the
    categories of the field's slot columns, so no cell's value is decoded.

    Args:
        cell_ids: The ``ids`` of the cells.
        contigs: The encoded contigs, ordered by cell, holding the fields of
            ``SLOT_FIELDS`` among ``fields``.
        receptor_type: Each cell's receptor type.
        receptor_subtype: Each cell's receptor subtype.
        chain_pairing: Each cell's chain pairing.
        n_vj: Each cell's chains of the VJ arm.
        n_vdj: Each cell's chains of the VDJ arm.
        slots: The contig in each cell's slots, -1 for an empty slot.
        fields: The loaded contig fields.
    """
    n_cells = len(cell_ids)
    n_vj = np.asarray(n_vj, dtype=np.int32)
    n_vdj = np.asarray(n_vdj, dtype=np.int32)
    frame: dict[str, Any] = {
        "receptor_type": _labels(receptor_type, RECEPTOR_TYPES),
        "receptor_subtype": _labels(receptor_subtype, RECEPTOR_SUBTYPES),
        "chain_pairing": _labels(chain_pairing, CHAIN_PAIRINGS),
        "multichain": (n_vj > 2) | (n_vdj > 2),
        "n_vj": n_vj,
        "n_vdj": n_vdj,
        "n_contigs": np.bincount(
            np.asarray(contigs.cells, dtype=np.int64), minlength=n_cells
        ).astype(np.int32),
    }
    slots = np.asarray(slots, dtype=np.int64).reshape(n_cells, len(SLOTS))
    filled = slots >= 0
    columns: dict[str, Any] = {}
    for name in (name for name in SLOT_FIELDS if name in fields):
        # d_call belongs to the VDJ slots only.
        kept = [2, 3] if name == "d_call" else [0, 1, 2, 3]
        if FIELDS[name] == TEXT:
            encoded = contigs.text[name]
            codes = np.full((n_cells, len(kept)), -1, dtype=np.int64)
            held = filled[:, kept]
            codes[held] = np.asarray(encoded.codes)[slots[:, kept][held]]
            local, needed = code_ranks(codes, len(encoded.offsets) - 1)
            dtype = pd.CategoricalDtype(
                pd.Index(take_text(encoded.data, encoded.offsets, needed), dtype=object)
            )
            for at, column in enumerate(kept):
                columns[f"{SLOTS[column]}_{name}"] = pd.Categorical.from_codes(
                    local[:, at], dtype=dtype
                )
        else:
            values = np.asarray(contigs.values[name], dtype=np.int64)
            for column in kept:
                taken = np.full(n_cells, -1, dtype=np.int64)
                taken[filled[:, column]] = values[slots[filled[:, column], column]]
                columns[f"{SLOTS[column]}_{name}"] = _field_column(INTEGER, taken)
    # Each slot's fields side by side, in slot order.
    for slot in SLOTS:
        for name in SLOT_FIELDS:
            key = f"{slot}_{name}"
            if key in columns:
                frame[key] = columns.pop(key)
    return pd.DataFrame(
        frame, index=pd.Index(np.asarray(cell_ids, dtype=object), name="ids")
    )


def _labels(values: np.ndarray, categories: Sequence[str]) -> pd.Categorical:
    """Each cell's label as a categorical of ``categories``, in their order."""
    return pd.Categorical(np.asarray(values, dtype=object), categories=categories)


def receptor_cells(receptors: Any) -> pd.DataFrame:
    """The table of cells of an ``ImmuneReceptors`` record, or the table itself.

    Raises:
        TypeError: If ``receptors`` is neither.
    """
    cells = receptors.cells if isinstance(receptors, ImmuneReceptors) else receptors
    if not isinstance(cells, pd.DataFrame):
        raise TypeError(
            "receptors must be an ImmuneReceptors record or its table of cells"
        )
    return cells


def text_codes(column: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    """A column's codes among its values, -1 where missing, and the values.

    A categorical's codes and categories are taken as they are; other text is
    coded in the order of first appearance.

    Raises:
        TypeError: If the column holds values other than text.
    """
    if isinstance(column.dtype, pd.CategoricalDtype):
        codes = column.cat.codes.to_numpy(dtype=np.int64)
        values = column.cat.categories.to_numpy(dtype=object)
    else:
        found, distinct = pd.factorize(column.to_numpy(dtype=object))
        codes = np.asarray(found, dtype=np.int64)
        values = np.asarray(distinct, dtype=object)
    kind = pd.api.types.infer_dtype(values, skipna=False)
    if len(values) and kind != "string":
        raise TypeError(
            f"{column.name} must hold text, missing where a slot is empty, not "
            f"values of type {kind}"
        )
    return codes, values


def slot_codes(
    cells: pd.DataFrame, name: str, slots: Sequence[str] = SLOTS
) -> tuple[np.ndarray, np.ndarray]:
    """Each cell's code of a text field in its slots, and the field's values.

    Slot columns that are categoricals of one set of values in code point
    order, as :func:`receptor_cell_frame` builds them, give their codes as they
    are, so no value is decoded. Other columns, text or categoricals of other
    values, are coded among the values of the four columns, sorted, so a
    code names one value in every slot and codes sort as their values do.

    Args:
        cells: A table of cells, such as ``ImmuneReceptors.cells``.
        name: The field, such as ``junction_aa``.
        slots: The slots, by default all four.

    Returns:
        The codes, one row per cell and one column per slot, -1 where a slot
        has no value, and the values, as an object array of text.

    Raises:
        ValueError: If the table lacks a slot's column of the field.
        TypeError: If a column holds values other than text.
    """
    columns = [f"{slot}_{name}" for slot in slots]
    missing = [column for column in columns if column not in cells.columns]
    if missing:
        raise ValueError(
            "The receptors' table of cells has no column "
            + ", ".join(quoted_value(column) for column in missing)
            + f"; read the receptors with {name} among their fields"
        )
    coded = [text_codes(cells[column]) for column in columns]
    values = coded[0][1]
    shared = all(
        found is values or np.array_equal(found, values) for _codes, found in coded[1:]
    )
    if shared and bool((values[1:] > values[:-1]).all()):
        return np.column_stack([codes for codes, _found in coded]), values
    # Each column's values take their place among the four columns' values,
    # which the inverse gives for the columns' values in turn.
    union, inverse = np.unique(
        np.concatenate([found for _codes, found in coded]), return_inverse=True
    )
    placed = []
    start = 0
    for codes, found in coded:
        places = np.append(inverse[start : start + len(found)], -1)
        start += len(found)
        placed.append(places[codes])
    return np.column_stack(placed), np.asarray(union, dtype=object)
