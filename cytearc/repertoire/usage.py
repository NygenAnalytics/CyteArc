"""Gene usage and junction lengths of groups of cells.

A repertoire's V, D, J and constant genes, and the lengths of its junctions,
summarize how its receptors were assembled: a sample dominated by a few
expanded clones shows their genes, and a public or invariant receptor shows
its gene pair. Each cell counts by its chains in the chosen slots, as scirpy
counts them, and each slot's locus keeps the chains of each arm apart.
Gene calls are named at one of three levels: as called, with their allele
(``"TRBV12-3*01"``), as genes (``"TRBV12-3"``), or as families
(``"TRBV12"``). Chains are counted by integer codes, and each distinct gene
call or junction is named or measured once. These functions work on labels
and codes and never touch storage.
"""

import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from ..clones.groups import (
    checked_group_names,
    clone_codes,
    group_key_table,
    label_groups,
)
from ..storage.refs import ArtifactRef
from ..utils.arrays import code_ranks, sorted_unique, unique_rows
from .chains import SLOTS
from .clonotypes import SEQUENCES
from .receptors import receptor_cells, slot_codes

__all__ = [
    "COUNTS",
    "GENE_FIELDS",
    "GENE_LEVELS",
    "GeneUsage",
    "Spectratype",
    "compute_gene_usage",
    "compute_spectratype",
    "count_chains",
    "counted_genes",
    "counted_slots",
    "gene_codes",
    "gene_names",
    "shares_an_arm",
    "text_lengths",
]

#: The gene calls that usage counts.
GENE_FIELDS = ("v_call", "d_call", "j_call", "c_call")
#: The levels at which gene calls are named.
GENE_LEVELS = ("allele", "gene", "family")
#: What usage counts: each cell's chains, or each clonotype once.
COUNTS = ("cells", "clonotypes")
# A V, D or J gene's family: its locus, segment and first number.
_FAMILY = re.compile(r"^([A-Z]+[VDJ]\d+)")


def counted_slots(slots: Any) -> tuple[str, ...]:
    """Check the chain slots that a summary counts and return them as a tuple.

    Raises:
        TypeError: If ``slots`` is not a slot name or a sequence of them.
        ValueError: If a slot is unknown or named twice.
    """
    if isinstance(slots, str):
        slots = (slots,)
    if not isinstance(slots, tuple | list) or not slots:
        raise TypeError("slots must be a slot name or a sequence of slot names")
    chosen = tuple(slots)
    if any(slot not in SLOTS for slot in chosen) or len(set(chosen)) != len(chosen):
        raise ValueError(f"slots must hold distinct slots from {', '.join(SLOTS)}")
    return chosen


def counted_genes(genes: Any) -> tuple[str, ...]:
    """Check the gene fields that gene usage counts and return them as a tuple.

    Raises:
        TypeError: If ``genes`` is not a gene field or a sequence of them.
        ValueError: If a field is not a gene field or is named twice.
    """
    fields = (genes,) if isinstance(genes, str) else genes
    if not isinstance(fields, tuple | list) or not fields:
        raise TypeError("genes must be a gene field or a sequence of gene fields")
    fields = tuple(fields)
    if any(name not in GENE_FIELDS for name in fields) or len(set(fields)) != len(
        fields
    ):
        raise ValueError(
            f"genes must hold distinct fields from {', '.join(GENE_FIELDS)}"
        )
    return fields


def shares_an_arm(slots: tuple[str, ...]) -> bool:
    """Whether two of the slots hold chains of one arm, which may share values."""
    chosen = set(slots)
    return {"VJ_1", "VJ_2"} <= chosen or {"VDJ_1", "VDJ_2"} <= chosen


def gene_names(calls: Any, level: str) -> np.ndarray:
    """Name gene calls at a level, None where a call is missing.

    A call naming several genes, such as ``"TRBV6-2,TRBV6-3"``, keeps its
    first. ``"allele"`` keeps the call; ``"gene"`` drops the allele after
    ``*``; ``"family"`` keeps the locus, segment and first number of a V, D
    or J gene, such as ``"TRBV12"`` for ``"TRBV12-3"``, ``"TRAV29"`` for
    ``"TRAV29/DV5"`` and ``"IGKV1"`` for ``"IGKV1D-39"``, and the gene of a
    constant region.

    Raises:
        ValueError: If ``level`` is not one of ``GENE_LEVELS``.
    """
    if level not in GENE_LEVELS:
        raise ValueError(f"level must be one of {', '.join(GENE_LEVELS)}")
    values = np.asarray(calls, dtype=object).reshape(-1)
    # Each distinct call is named once.
    codes, distinct = pd.factorize(values, use_na_sentinel=True)
    names = np.full(len(distinct), None, dtype=object)
    for position, call in enumerate(np.asarray(distinct, dtype=object).tolist()):
        if not isinstance(call, str) or not call.strip():
            continue
        name = call.split(",")[0].strip()
        if level != "allele":
            name = name.split("*")[0]
        if level == "family":
            match = _FAMILY.match(name)
            if match is not None:
                name = match.group(1)
        names[position] = name
    named = np.full(len(values), None, dtype=object)
    named[codes >= 0] = names[codes[codes >= 0]]
    return named


def gene_codes(
    codes: np.ndarray, calls: np.ndarray, level: str
) -> tuple[np.ndarray, np.ndarray]:
    """Name the gene calls of chains at a level, naming each distinct call once.

    Args:
        codes: Each chain's call, a position in ``calls``, -1 for none.
        calls: The distinct calls.
        level: ``"allele"``, ``"gene"`` or ``"family"``, as
            :func:`gene_names` names calls.

    Returns:
        Each chain's name, a position in the names, -1 where the call is
        missing or names nothing, and the names, sorted.
    """
    named = gene_names(calls, level)
    present = np.asarray([name is not None for name in named.tolist()], dtype=bool)
    names = np.asarray(sorted(set(named[present].tolist())), dtype=object)
    ranks = np.full(len(named), -1, dtype=np.int64)
    ranks[present] = np.searchsorted(names, named[present])
    codes = np.asarray(codes, dtype=np.int64)
    named_codes = np.full(len(codes), -1, dtype=np.int64)
    known = codes >= 0
    named_codes[known] = ranks[codes[known]]
    return named_codes, names


def text_lengths(
    data: np.ndarray, offsets: np.ndarray, positions: np.ndarray
) -> np.ndarray:
    """The characters of some values of packed UTF-8 text.

    ASCII text, such as junction residues and nucleotides, has one byte per
    character, so its lengths follow from the offsets. In other text, each
    character starts with the one byte of its encoding that does not continue
    another, so those bytes are counted without decoding the text. The count
    holds a byte and four more for each packed byte, or eight more beyond
    ``2**31`` bytes.

    Args:
        data: The packed bytes.
        offsets: The offsets of every value in ``data``.
        positions: The values to measure, as positions.
    """
    positions = np.asarray(positions, dtype=np.int64)
    data = np.asarray(data, dtype=np.uint8)
    bounds = np.asarray(offsets, dtype=np.int64)
    starts, ends = bounds[positions], bounds[positions + 1]
    lengths: np.ndarray = ends - starts
    if not len(data) or int(data.max()) < 0x80:
        return lengths
    # Each byte's count of the bytes up to it that continue a character, of
    # the form 0b10xxxxxx, summed in place: a sum into another type would
    # first copy every byte in that type.
    continued = ((data & 0xC0) == 0x80).astype(
        np.int32 if len(data) < 2**31 else np.int64
    )
    np.cumsum(continued, out=continued)

    def before(points: np.ndarray) -> np.ndarray:
        """The continuation bytes before each point."""
        return np.where(points > 0, continued[np.maximum(points - 1, 0)], 0)

    lengths -= before(ends) - before(starts)
    return lengths


def _distinct(
    columns: list[np.ndarray], widths: list[int]
) -> tuple[np.ndarray, np.ndarray]:
    """The distinct rows of integer columns, in lexicographic order, and their counts.

    Each column holds values from 0 to below its width. Rows whose widths
    multiply below ``2**62`` are counted as one integer each, by sorting;
    others by :func:`~cytearc.utils.arrays.unique_rows`.
    """
    if math.prod(widths) >= 2**62:
        distinct, inverse = unique_rows(np.column_stack(columns))
        return distinct, np.bincount(inverse, minlength=len(distinct))
    combined = np.zeros(len(columns[0]), dtype=np.int64)
    for column, width in zip(columns, widths, strict=True):
        combined *= width
        combined += column
    combined.sort()
    ordered = combined
    starts = np.flatnonzero(np.diff(ordered, prepend=-1) != 0)
    counts = np.diff(starts, append=len(ordered))
    remaining = ordered[starts]
    digits = []
    for width in reversed(widths):
        digits.append(remaining % width)
        remaining = remaining // width
    return np.column_stack(digits[::-1]), counts


def count_chains(
    names: Sequence[str],
    groups: np.ndarray,
    cells: np.ndarray,
    loci: tuple[np.ndarray, np.ndarray],
    values: Mapping[str, tuple[np.ndarray, np.ndarray]],
    count: str,
    *,
    clonotypes: np.ndarray | None = None,
    by_count: bool = True,
    once_per_cell: bool = False,
) -> tuple[pd.DataFrame, int]:
    """Count chains by group, locus and values, with each count's share of its keys.

    Each chain's locus and values are codes, positions among names in the
    order of the table, and a chain with a missing value, a code of -1, is
    left out. ``count="clonotypes"`` counts each clonotype once per group,
    locus and values, and ``once_per_cell`` each cell, such as one whose two
    chains of an arm share their values.

    Args:
        names: Each group's name, which the table holds in ``group``.
        groups: Each chain's group, a position in ``names``.
        cells: Each chain's cell.
        loci: Each chain's locus, as a code, and the loci.
        values: For each counted column, each chain's code and the names.
        count: ``"cells"`` or ``"clonotypes"``, what the count column,
            ``n_cells`` or ``n_clonotypes``, counts.
        clonotypes: Each chain's clonotype code, to count clonotypes.
        by_count: Order the rows of each group and locus by count, most
            first, and then by value; otherwise by value.
        once_per_cell: With ``count="cells"``, count each cell once per
            group, locus and values rather than each chain.

    Returns:
        One row per group, locus and values with a chain, by group and
        locus: ``group``, ``locus``, the values, the count and ``fraction``,
        the count's share of the group's chains of that locus; and the cells
        with a counted chain.

    Raises:
        ValueError: If ``names`` does not hold one text name for each group
            or names two groups alike.
    """
    named = checked_group_names(names)
    column = f"n_{count}"
    columns = ["group", "locus", *values, column, "fraction"]
    codes = [
        np.asarray(chain_codes, dtype=np.int64) for chain_codes, _ in values.values()
    ]
    known = np.ones(len(groups), dtype=bool)
    for chain_codes in codes:
        known &= chain_codes >= 0
    n_cells = len(sorted_unique(np.asarray(cells, dtype=np.int64)[known]))
    if not known.any():
        # The table keeps its columns and their types without rows.
        empty = pd.DataFrame({"group": named[:0]})
        empty["locus"] = pd.Series(dtype=object)
        for name, (_codes, value_names) in values.items():
            empty[name] = pd.Series(dtype=np.asarray(value_names).dtype)
        empty[column] = pd.Series(dtype=np.int64)
        empty["fraction"] = pd.Series(dtype=np.float64)
        return empty[columns], n_cells
    rows = [
        np.asarray(groups, dtype=np.int64)[known],
        np.asarray(loci[0], dtype=np.int64)[known],
        *(chain_codes[known] for chain_codes in codes),
    ]
    widths = [
        len(named),
        len(loci[1]),
        *(len(value_names) for _, value_names in values.values()),
    ]
    if count == "clonotypes" or once_per_cell:
        # Each clonotype, or each cell, once per group, locus and values.
        identities = np.asarray(
            clonotypes if count == "clonotypes" else cells, dtype=np.int64
        )[known]
        with_clonotypes = _distinct(
            [*rows, identities], [*widths, int(identities.max()) + 1]
        )[0]
        rows = [with_clonotypes[:, at] for at in range(len(widths))]
    distinct, counts = _distinct(rows, widths)
    # The rows of each group and locus are adjacent among the distinct rows.
    changes = np.diff(distinct[:, :2], axis=0, prepend=-1) != 0
    starts = np.flatnonzero(changes.any(axis=1))
    totals = np.add.reduceat(counts, starts)
    fraction = counts / np.repeat(totals, np.diff(starts, append=len(distinct)))
    if by_count:
        order = np.lexsort(
            (*(distinct[:, at] for at in range(len(codes) + 1, 1, -1)), -counts)
            + (distinct[:, 1], distinct[:, 0])
        )
    else:
        order = np.arange(len(distinct))
    table = pd.DataFrame({"group": named.take(distinct[order, 0])})
    table["locus"] = np.asarray(loci[1], dtype=object)[distinct[order, 1]]
    for at, (name, (_, value_names)) in enumerate(values.items()):
        table[name] = np.asarray(value_names)[distinct[order, 2 + at]]
    table[column] = counts[order]
    table["fraction"] = fraction[order]
    return table, n_cells


@dataclass(frozen=True, slots=True)
class GeneUsage:
    """The gene usage of groups of cells.

    The table names each group in ``group``, and ``group_keys`` holds its
    labels, so ``table.join(group_keys, on="group")`` gives each row its
    group's labels.

    Attributes:
        table: One row per group, locus and gene, or gene combination:
            ``group`` (its labels joined by commas, or ``"all cells"``),
            ``locus``, one column per gene field, ``n_cells`` or
            ``n_clonotypes``, the cells or clonotypes with the genes, and
            their ``fraction`` of the group's chains of that locus.
        group_keys: One row per group, indexed by its name, ``group``, with
            its label in each key column, the ``group_by`` columns and the
            kind of the ``groups`` artifact, under their own names.
        source: The ``immune_receptors`` or ``clonotypes`` artifact, or None
            for receptors given as a table.
        genes: The gene fields, such as ``("v_call", "j_call")``.
        level: ``"allele"``, ``"gene"`` or ``"family"``.
        slots: The chain slots counted.
        count: ``"cells"`` or ``"clonotypes"``.
        group_by: The cell metadata columns of the groups, or the key
            columns of the labels given.
        groups: The label artifact of the groups, or None.
        cell_selection: The cells kept, or None for every cell.
        n_cells: The cells with a counted chain.
        diagnostics: The cells and chains that the summary leaves out, by
            name: ``cellsWithoutClone``, the cells kept without a chain in
            the counted slots, or without a clonotype when the source is
            clonotypes, ``cellsWithoutGroup``, those counted but in no
            group, the ``groups``, and ``chainsWithoutValue``, the counted chains without the gene
            fields counted.
    """

    table: pd.DataFrame = field(repr=False)
    group_keys: pd.DataFrame = field(repr=False)
    source: ArtifactRef | None
    genes: tuple[str, ...]
    level: str
    slots: tuple[str, ...]
    count: str
    group_by: tuple[str, ...]
    groups: ArtifactRef | None
    cell_selection: ArtifactRef | None
    n_cells: int
    diagnostics: dict[str, Any]


@dataclass(frozen=True, slots=True)
class Spectratype:
    """The junction lengths of groups of cells.

    The table names each group in ``group``, and ``group_keys`` holds its
    labels, as :class:`GeneUsage` holds them.

    Attributes:
        table: One row per group, locus and length, by group, locus and
            length: ``group`` (its labels joined by commas, or ``"all
            cells"``), ``locus``, ``length`` (residues or nucleotides),
            ``n_cells`` or ``n_clonotypes``, the cells or clonotypes with
            junctions of that length, and their ``fraction`` of the group's
            chains of that locus.
        group_keys: One row per group, indexed by its name, ``group``, with
            its label in each key column, the ``group_by`` columns and the
            kind of the ``groups`` artifact, under their own names.
        source: The ``immune_receptors`` or ``clonotypes`` artifact, or None
            for receptors given as a table.
        sequence: ``"aa"`` for residues or ``"nt"`` for nucleotides.
        slots: The chain slots counted.
        count: ``"cells"`` or ``"clonotypes"``.
        group_by: The cell metadata columns of the groups, or the key
            columns of the labels given.
        groups: The label artifact of the groups, or None.
        cell_selection: The cells kept, or None for every cell.
        n_cells: The cells with a counted chain.
        diagnostics: The cells and chains that the summary leaves out, by
            name: ``cellsWithoutClone``, the cells kept without a chain in
            the counted slots, or without a clonotype when the source is
            clonotypes, ``cellsWithoutGroup``, those counted but in no
            group, the ``groups``, and ``chainsWithoutValue``, the counted chains without a
            junction.
    """

    table: pd.DataFrame = field(repr=False)
    group_keys: pd.DataFrame = field(repr=False)
    source: ArtifactRef | None
    sequence: str
    slots: tuple[str, ...]
    count: str
    group_by: tuple[str, ...]
    groups: ArtifactRef | None
    cell_selection: ArtifactRef | None
    n_cells: int
    diagnostics: dict[str, Any]


def _field_codes(
    cells: pd.DataFrame, name: str, slots: tuple[str, ...]
) -> tuple[np.ndarray, np.ndarray]:
    """Each cell's code of a field in the chosen slots, and the field's values.

    The VJ slots hold no ``d_call``, so their D calls are missing.
    """
    held = [slot for slot in slots if not (name == "d_call" and slot.startswith("VJ"))]
    codes = np.full((len(cells), len(slots)), -1, dtype=np.int64)
    if not held:
        return codes, np.empty(0, dtype=object)
    found, values = slot_codes(cells, name, held)
    codes[:, [slots.index(slot) for slot in held]] = found
    return codes, values


def _counted_chains(
    receptors: Any,
    fields: tuple[str, ...],
    *,
    slots: Any,
    count: Any,
    groups: Any,
    clonotypes: Any,
) -> tuple[
    pd.DataFrame, dict[str, Any], tuple[str, ...], dict[str, int], tuple[str, ...]
]:
    """Each counted chain of the chosen slots, with its group, cell and fields.

    A slot holds a chain where it has a locus. With ``clonotypes``, only the
    cells with a clonotype count, each clonotype once with
    ``count="clonotypes"``.

    Returns:
        The groups' keys; for each chain, ``group``, ``cell``, ``locus`` and
        each field as its code among the values that the chains hold with
        those values, and ``clonotype`` with clonotypes; the slots; the
        grouping's diagnostics, as the store's summaries count them; and the
        groups' key columns.
    """
    chosen = counted_slots(slots)
    if count not in COUNTS:
        raise ValueError("count must be 'cells' or 'clonotypes'")
    if count == "clonotypes" and clonotypes is None:
        raise ValueError(
            "count='clonotypes' needs each cell's clonotype, from compute_clonotypes"
        )
    cells = receptor_cells(receptors)
    locus = _field_codes(cells, "locus", chosen)
    present = locus[0] >= 0
    rows = present.any(axis=1)
    clonotype = None
    if clonotypes is not None:
        clonotype = clone_codes(clonotypes, cells.index, what="clonotypes")[0]
        rows &= clonotype >= 0
    grouped = label_groups(groups, cells.index, rows)
    counted = (grouped.codes >= 0)[:, None] & present
    cell_rows, positions = np.nonzero(counted)
    units: dict[str, Any] = {"group": grouped.codes[cell_rows], "cell": cell_rows}
    for name in ("locus", *fields):
        codes, values = locus if name == "locus" else _field_codes(cells, name, chosen)
        local, needed = code_ranks(codes[cell_rows, positions], len(values))
        units[name] = (local, values[needed])
    if clonotype is not None:
        units["clonotype"] = clonotype[cell_rows]
    diagnostics = {
        "cellsWithoutClone": int(np.count_nonzero(~rows)),
        "cellsWithoutGroup": grouped.n_without_group,
        "groups": len(grouped.keys),
    }
    keys = group_key_table(grouped.key_columns, grouped.keys)
    return keys, units, chosen, diagnostics, grouped.key_columns


def compute_gene_usage(
    receptors: Any,
    groups: Any = None,
    *,
    genes: str | Sequence[str] = "v_call",
    level: str = "gene",
    slots: str | Sequence[str] = ("VJ_1", "VDJ_1"),
    count: str = "cells",
    clonotypes: Any = None,
) -> GeneUsage:
    """Count the genes of the chains of groups of cells, without a store.

    The usage is that of ``ds.repertoire.gene_usage``, which counts it with
    the same code: each cell counts by its chains in ``slots``, by default
    its primary chain of each arm, within each chain's locus; ``genes``
    names one gene field or several, such as ``("v_call", "j_call")`` for
    the V-J pairs of each chain, and ``level`` names calls as called
    (``"allele"``), as genes (``"gene"``) or as families (``"family"``).
    With ``clonotypes``, only the cells with a clonotype count, and
    ``count="clonotypes"`` counts each clonotype once per group and gene
    instead of each cell.

    Args:
        receptors: An ``ImmuneReceptors`` record, or its table of cells, with
            the ``locus`` and gene columns of the slots counted.
        groups: A Series of labels, named by its key column, or a DataFrame
            of key columns, matched to the cells by their index; None for one
            group of every cell.
        genes: One gene field or several, from ``v_call``, ``d_call``,
            ``j_call`` and ``c_call``.
        level: ``"allele"``, ``"gene"`` or ``"family"``.
        slots: The chain slots to count.
        count: ``"cells"`` or ``"clonotypes"``.
        clonotypes: Each cell's clonotype, indexed by cell ID, such as the
            ``clonotype`` column of ``compute_clonotypes``, or None.

    Returns:
        One row per group, locus and gene, or gene combination, and the
        groups' labels in ``group_keys``.

    Raises:
        TypeError: If an argument has the wrong type, or a slot column holds
            values other than text.
        ValueError: If an option is unknown, the table lacks a counted
            column, ``count="clonotypes"`` has no clonotypes, a column of the
            groups is named twice, an index repeats a cell, or two groups get
            one name.
    """
    fields = counted_genes(genes)
    gene_names(np.asarray([], dtype=object), level)
    keys, units, chosen, grouping, key_columns = _counted_chains(
        receptors,
        fields,
        slots=slots,
        count=count,
        groups=groups,
        clonotypes=clonotypes,
    )
    named = {}
    for name in fields:
        codes, calls = units.pop(name)
        named[name] = gene_codes(codes, calls, level)
    without_value = np.zeros(len(units["cell"]), dtype=bool)
    for codes, _names in named.values():
        without_value |= codes < 0
    table, n_cells = count_chains(
        keys.index,
        units["group"],
        units["cell"],
        units.pop("locus"),
        named,
        count,
        clonotypes=units.get("clonotype"),
        once_per_cell=count == "cells" and shares_an_arm(chosen),
    )
    return GeneUsage(
        table=table,
        group_keys=keys,
        source=None,
        genes=fields,
        level=level,
        slots=chosen,
        count=count,
        group_by=key_columns,
        groups=None,
        cell_selection=None,
        n_cells=n_cells,
        diagnostics={
            **grouping,
            "chainsWithoutValue": int(np.count_nonzero(without_value)),
        },
    )


def compute_spectratype(
    receptors: Any,
    groups: Any = None,
    *,
    sequence: str = "aa",
    slots: str | Sequence[str] = ("VJ_1", "VDJ_1"),
    count: str = "cells",
    clonotypes: Any = None,
) -> Spectratype:
    """Count the junction lengths of the chains of groups of cells, without a store.

    The spectratype is that of ``ds.repertoire.spectratype``, which counts it
    with the same code: the distribution of the junction lengths of each
    group's chains, in residues (``sequence="aa"``) or nucleotides
    (``"nt"``), as scirpy's ``spectratype`` counts them. Cells, slots, counts
    and groups are those of :func:`compute_gene_usage`.

    Args:
        receptors: An ``ImmuneReceptors`` record, or its table of cells, with
            the ``locus`` and junction columns of the slots counted.
        groups: A Series of labels, named by its key column, or a DataFrame
            of key columns, matched to the cells by their index; None for one
            group of every cell.
        sequence: ``"aa"`` or ``"nt"``.
        slots: The chain slots to count.
        count: ``"cells"`` or ``"clonotypes"``.
        clonotypes: Each cell's clonotype, indexed by cell ID, such as the
            ``clonotype`` column of ``compute_clonotypes``, or None.

    Returns:
        One row per group, locus and length, and the groups' labels in
        ``group_keys``.

    Raises:
        TypeError: If an argument has the wrong type, or a slot column holds
            values other than text.
        ValueError: If an option is unknown, the table lacks a counted
            column, ``count="clonotypes"`` has no clonotypes, a column of the
            groups is named twice, an index repeats a cell, or two groups get
            one name.
    """
    if sequence not in SEQUENCES:
        raise ValueError(f"sequence must be one of {', '.join(SEQUENCES)}")
    field_name = "junction_aa" if sequence == "aa" else "junction"
    keys, units, chosen, grouping, key_columns = _counted_chains(
        receptors,
        (field_name,),
        slots=slots,
        count=count,
        groups=groups,
        clonotypes=clonotypes,
    )
    local, values = units.pop(field_name)
    lengths = np.asarray([len(value) for value in values.tolist()], dtype=np.int64)
    measured = np.where(local >= 0, lengths[np.maximum(local, 0)], -1)
    table, n_cells = count_chains(
        keys.index,
        units["group"],
        units["cell"],
        units.pop("locus"),
        {
            "length": (
                measured,
                np.arange(int(lengths.max(initial=-1)) + 1, dtype=np.int64),
            )
        },
        count,
        clonotypes=units.get("clonotype"),
        by_count=False,
        once_per_cell=count == "cells" and shares_an_arm(chosen),
    )
    table["length"] = table["length"].astype(np.int64)
    return Spectratype(
        table=table,
        group_keys=keys,
        source=None,
        sequence=sequence,
        slots=chosen,
        count=count,
        group_by=key_columns,
        groups=None,
        cell_selection=None,
        n_cells=n_cells,
        diagnostics={
            **grouping,
            "chainsWithoutValue": int(np.count_nonzero(measured < 0)),
        },
    )
