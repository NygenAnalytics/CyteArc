"""Clonotypes: cells that share a receptor.

A clonotype groups the cells of one T or B cell clone, which share their
receptor because they descend from one cell. CyteArc defines clonotypes as
scirpy's ``define_clonotypes`` does (Sturm et al. 2020): two cells share a
clonotype when the junctions of their chains are identical, nucleotide by
nucleotide or residue by residue, under rules for which arms and which chains
must agree, and clonotypes are the connected groups that these links form.

- ``receptor_arms`` chooses the arms that must agree: ``"all"`` (both arms
  when both cells have both, else the one arm that each has), ``"any"`` (one
  arm is enough), ``"VJ"`` or ``"VDJ"`` (that arm alone).
- ``dual_ir`` chooses the chains of an arm that must agree: ``"any"`` (one
  of a cell's up to two chains matching one of the other's), ``"all"`` (both
  cells with the same number of chains, each chain matched), or
  ``"primary_only"`` (the first chains alone).
- ``same_v_gene`` and ``same_j_gene`` also require matched chains to share
  their V or J gene call.
- Cells of different groups, such as receptor types or donors, never share a
  clonotype.

Under ``"all"``, an arm counts for a cell when its primary chain has the
compared sequence: a cell with both arms is linked only to cells with both,
through both arms, and a cell with one arm only to cells with one, through
either arm. A cell without a compared sequence among the slots that take part
gets no clonotype.

Links are found through keys rather than through pairs of cells. Each chain
that takes part becomes an element, its sequence with the genes that must
match. Each distinct receptor configuration, the elements of a cell's slots
with its group, gets the keys that the rules derive from its elements: under
``"any"`` one key per element; under ``"all"`` the arm's sorted elements as one
key; with both arms required, every combination of a VJ and a VDJ key. Two
configurations are linked exactly when they share a key, and clonotypes are
the connected components of the graph of configurations and keys, so their
cost grows with the number of chains, not with the number of pairs of cells.

These functions work on encoded chains and never touch storage.
"""

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from ..clones.groups import group_key_table, label_groups
from ..clones.sequences import DISTANCE_METRICS, neighbor_pairs
from ..storage.budget import default_ledger
from ..storage.refs import ArtifactRef
from ..utils.arguments import bool_argument, integer_argument, quoted_value
from ..utils.arrays import unique_inverse, unique_rows
from ..utils.memory_budget import MemoryLedger
from ..utils.numba import njit
from .chains import NO_RECEPTOR, SLOTS
from .receptors import receptor_cells, slot_codes, text_codes

__all__ = [
    "CLONOTYPE_BYTES_PER_CELL",
    "CLUSTER_SEARCH_BYTES",
    "DUAL_IR",
    "METRICS",
    "RECEPTOR_ARMS",
    "REPRESENTATIVE_FIELDS",
    "SEQUENCES",
    "ClonotypeAssignment",
    "Clonotypes",
    "assign_clonotype_clusters",
    "assign_clonotypes",
    "clonotype_frames",
    "clonotype_labels",
    "clonotype_nouns",
    "clonotype_options",
    "compute_clonotypes",
    "define_clonotypes",
    "representative_cells",
    "shared_text",
    "within_type_parts",
]

#: The values of ``receptor_arms``.
RECEPTOR_ARMS: tuple[str, ...] = ("all", "any", "VJ", "VDJ")
#: The values of ``dual_ir``.
DUAL_IR: tuple[str, ...] = ("any", "all", "primary_only")
#: The values of ``sequence``: the junction's nucleotides or its residues.
SEQUENCES: tuple[str, ...] = ("nt", "aa")
#: The values of ``metric``: ``identity`` links identical junctions, and the
#: distances link junctions within ``max_distance``.
METRICS: tuple[str, ...] = ("identity", *DISTANCE_METRICS)

_VJ, _VDJ = 0, 1
# Key kinds keep the keys of different rules apart.
_ARM_KEY, _PAIR_KEY, _SINGLE_ARM_KEY = 0, 1, 2


def clonotype_labels(n_clonotypes: int) -> np.ndarray:
    """Return the labels of clonotypes by rank: ``clonotype_1`` is the largest."""
    return np.asarray(
        [f"clonotype_{rank}" for rank in range(1, int(n_clonotypes) + 1)],
        dtype=object,
    )


# Finding each clonotype within a type's clonotype and type holds, for each
# cell, whether it has one, its clonotype within its type and in turn its
# clonotype or type and the one gathered back to check them, and for each
# clonotype within a type both found; then, for each, whether its clonotype
# holds others, from each clonotype's count, and the text it adds; and,
# beside each one's clonotype, type and text, for each of those of
# clonotypes that span types, its place in their order, its key, run and
# number, beside the lists they are named from and their text.
_WITHIN_TYPE_BYTES_PER_CELL = 30
_WITHIN_TYPE_BYTES_PER_PART = 20
_ALONE_BYTES_PER_PART = 48
_FOUND_BYTES_PER_PART = 24
_SPANNING_BYTES_PER_PART = 240


def within_type_parts(
    codes: np.ndarray,
    codes_within_type: np.ndarray,
    types: np.ndarray,
    type_names: Sequence[str],
    *,
    ledger: MemoryLedger | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Name each clonotype within a receptor type as a part of a clonotype across types.

    Clonotypes defined across receptor types can join clonotypes that the
    types keep apart, such as the T cells and the ambiguous cell of one
    clone, and cells of two types, such as doublets, can join two clonotypes
    of one type. Each clonotype within a type lies within one clonotype
    across types, and every clone summary measures it as a clonotype of its
    own, labeled by its clonotype across types and, where that clonotype
    holds others, by its type, and by its number where its type holds
    several: ``clonotype_1 (TCR 2)`` is clonotype_1's second clonotype of T
    cells, and ``clonotype_1 (BCR)`` its only one of B cells.

    Args:
        codes: Each cell's clonotype across receptor types, -1 for none.
        codes_within_type: Each cell's clonotype within its receptor type,
            from 0 by rank, -1 for none.
        types: Each cell's receptor type, a position in ``type_names``.
        type_names: The receptor types' names.
        ledger: A memory ledger that each step is charged to before it
            allocates; the arrays returned and the texts added are the
            caller's to charge.

    Returns:
        For each clonotype within a type, by code: its clonotype across
        types, and the text that its label adds to that clonotype's: nothing
        where the clonotype across types holds no other, else its type and,
        where the type holds several, its number among them from 1 in the
        order of their codes, in parentheses after a space.

    Raises:
        ValueError: If the arrays do not align, a cell has a clonotype in one
            and not the other, or the cells of a clonotype within a type lie
            in two clonotypes across types or have two types.
    """
    codes = np.asarray(codes, dtype=np.int64)
    within = np.asarray(codes_within_type, dtype=np.int64)
    types = np.asarray(types, dtype=np.int64)
    if codes.ndim != 1 or within.shape != codes.shape or types.shape != codes.shape:
        raise ValueError("codes, codes_within_type and types must align")
    n_parts = int(within.max(initial=-1)) + 1
    if ledger is not None:
        ledger.peak(
            f"finding the clonotype and type of {n_parts} clonotypes within types",
            _WITHIN_TYPE_BYTES_PER_CELL * len(within)
            + _WITHIN_TYPE_BYTES_PER_PART * n_parts,
        )
    has = within >= 0
    if not np.array_equal(has, codes >= 0):
        raise ValueError(
            "A cell has a clonotype across receptor types and none within its "
            "type, or one within and none across"
        )
    # Each clonotype within a type takes the clonotype and type of its cells,
    # which must all agree.
    parts = within[has]
    clonotypes = np.full(n_parts, -1, dtype=np.int64)
    part_types = np.full(n_parts, -1, dtype=np.int64)
    for found, cells in ((clonotypes, codes), (part_types, types)):
        values = cells[has]
        found[parts] = values
        if not np.array_equal(found[parts], values):
            raise ValueError(
                "The cells of a clonotype within a receptor type lie in two "
                "clonotypes across types or have two receptor types"
            )
        del values
    del has, parts
    if (clonotypes < 0).any():
        raise ValueError("A clonotype within a receptor type holds no cell")
    # A clonotype within a type that is its clonotype's only one adds
    # nothing; the others add their type, and their number where their
    # clonotype holds several of their type, numbered in the order of their
    # codes.
    if ledger is not None:
        ledger.peak(
            f"finding which of {n_parts} clonotypes within types share a clonotype",
            _ALONE_BYTES_PER_PART * n_parts,
        )
    alone = np.bincount(clonotypes)[clonotypes] == 1
    added = np.full(n_parts, "", dtype=object)
    spanning = np.flatnonzero(~alone)
    del alone
    if len(spanning):
        if ledger is not None:
            ledger.peak(
                f"numbering {len(spanning)} clonotypes within types of clonotypes "
                "that span types",
                _FOUND_BYTES_PER_PART * n_parts
                + _SPANNING_BYTES_PER_PART * len(spanning),
            )
        order = spanning[
            np.lexsort((spanning, part_types[spanning], clonotypes[spanning]))
        ]
        keys = clonotypes[order] * (len(type_names) + 1) + part_types[order]
        starts = np.flatnonzero(np.diff(keys, prepend=-1) != 0)
        lengths = np.diff(starts, append=len(order))
        run = np.repeat(np.arange(len(starts)), lengths)
        numbers = np.arange(len(order)) - starts[run] + 1
        several = lengths[run] > 1
        names = [str(name) for name in type_names]
        for part, kind, number, split in zip(
            order.tolist(),
            part_types[order].tolist(),
            numbers.tolist(),
            several.tolist(),
            strict=True,
        ):
            added[part] = f" ({names[kind]} {number})" if split else f" ({names[kind]})"
    return clonotypes, added


def clonotype_nouns(metric: str) -> tuple[str, str]:
    """Return what the clonotypes that ``metric`` defines are called, plural and singular.

    Identical junctions define ``"clonotypes"``, one ``"clonotype"``, and a
    distance metric ``"clonotype clusters"``, one ``"clonotype cluster"``.
    """
    if metric not in METRICS:
        raise ValueError(f"metric must be one of {', '.join(METRICS)}")
    if metric == "identity":
        return "clonotypes", "clonotype"
    return "clonotype clusters", "clonotype cluster"


@dataclass(frozen=True, slots=True)
class ClonotypeAssignment:
    """The clonotype of each cell.

    Attributes:
        codes: Each cell's clonotype as its rank minus one, 0 for the largest
            clonotype, and -1 for a cell without one.
        sizes: The cells of each clonotype, largest first.
        configurations: Each cell's receptor configuration, -1 without one.
            Cells with equal configurations have equal compared chains and
            groups; configurations are numbered in the sorted order of their
            codes.
        configuration_clonotypes: The clonotype of each configuration.
    """

    codes: np.ndarray
    sizes: np.ndarray
    configurations: np.ndarray
    configuration_clonotypes: np.ndarray

    @property
    def n_clonotypes(self) -> int:
        return len(self.sizes)


def _elements(
    sequences: np.ndarray, genes: list[np.ndarray]
) -> tuple[np.ndarray, np.ndarray]:
    """Number each slot's element, -1 without one, and return each element's codes."""
    present = sequences >= 0
    ids = np.full(sequences.shape, -1, dtype=np.int64)
    if not present.any():
        return ids, np.empty((0, 1 + len(genes)), dtype=np.int64)
    stacked = np.column_stack(
        [sequences[present]] + [gene[present] for gene in genes]
    ).astype(np.int64)
    rows, inverse = unique_rows(stacked)
    ids[present] = inverse
    return ids, rows


@dataclass(frozen=True, slots=True)
class _Configurations:
    """The distinct configurations of the cells that take part in clonotypes.

    Attributes:
        n_cells: The cells, those that take part and those that do not.
        cells: The cells that take part: with a group and an element.
        inverse: The configuration of each cell that takes part.
        configurations: Each cell's configuration, -1 for no part.
        rows: Each configuration's group and elements, one row each.
        groups: Each configuration's group.
        arms: Each configuration's elements of each arm that takes part.
        taking: The arms that take part.
        element_rows: Each element's sequence and gene codes.
    """

    n_cells: int
    cells: np.ndarray
    inverse: np.ndarray
    configurations: np.ndarray
    rows: np.ndarray
    groups: np.ndarray
    arms: dict[int, np.ndarray]
    taking: list[int]
    element_rows: np.ndarray

    def unassigned(self) -> "ClonotypeAssignment":
        """The assignment of cells none of which takes part."""
        return ClonotypeAssignment(
            codes=np.full(self.n_cells, -1, dtype=np.int64),
            sizes=np.empty(0, dtype=np.int64),
            configurations=self.configurations,
            configuration_clonotypes=np.empty(0, dtype=np.int64),
        )


def _configurations(
    sequences: np.ndarray,
    groups: np.ndarray,
    v_genes: np.ndarray | None,
    j_genes: np.ndarray | None,
    receptor_arms: str,
    dual_ir: str,
) -> _Configurations:
    """Check the rules and number the cells' distinct configurations.

    A cell's configuration is its group and the elements, sequences with
    their gene calls, in the slots that the rules compare; cells of one
    configuration share a clonotype under any rule.

    Raises:
        ValueError: If an option is unknown or the arrays do not align.
    """
    if receptor_arms not in RECEPTOR_ARMS:
        raise ValueError(f"receptor_arms must be one of {', '.join(RECEPTOR_ARMS)}")
    if dual_ir not in DUAL_IR:
        raise ValueError(f"dual_ir must be one of {', '.join(DUAL_IR)}")
    sequences = np.asarray(sequences, dtype=np.int64)
    if sequences.ndim != 2 or sequences.shape[1] != 4:
        raise ValueError("sequences must hold four slots per cell")
    n_cells = sequences.shape[0]
    groups = np.asarray(groups, dtype=np.int64).reshape(-1)
    if len(groups) != n_cells:
        raise ValueError("groups must hold one group per cell")
    genes = [
        np.asarray(gene, dtype=np.int64)
        for gene in (v_genes, j_genes)
        if gene is not None
    ]
    if any(gene.shape != sequences.shape for gene in genes):
        raise ValueError("Gene codes must align with the sequences")
    chains = [0] if dual_ir == "primary_only" else [0, 1]
    taking = (
        [_VJ, _VDJ]
        if receptor_arms in ("all", "any")
        else [_VJ if receptor_arms == "VJ" else _VDJ]
    )
    columns = [2 * arm + chain for arm in taking for chain in chains]
    elements, element_rows = _elements(
        sequences[:, columns], [gene[:, columns] for gene in genes]
    )
    cells = np.flatnonzero((groups >= 0) & (elements >= 0).any(axis=1))
    configurations = np.full(n_cells, -1, dtype=np.int64)
    # Cells with the same group and elements in every slot that takes part
    # share a configuration, and so a clonotype.
    rows, inverse = unique_rows(np.column_stack([groups[cells], elements[cells]]))
    configurations[cells] = inverse
    width = len(chains)
    return _Configurations(
        n_cells=n_cells,
        cells=cells,
        inverse=inverse,
        configurations=configurations,
        rows=rows,
        groups=rows[:, 0],
        arms={
            arm: rows[:, 1 + position * width : 1 + (position + 1) * width]
            for position, arm in enumerate(taking)
        },
        taking=taking,
        element_rows=element_rows,
    )


def assign_clonotypes(
    sequences: np.ndarray,
    *,
    groups: np.ndarray,
    v_genes: np.ndarray | None = None,
    j_genes: np.ndarray | None = None,
    receptor_arms: str = "all",
    dual_ir: str = "any",
) -> ClonotypeAssignment:
    """Group cells into clonotypes by identical chains.

    Args:
        sequences: Each cell's compared sequence in its ``VJ_1``, ``VJ_2``,
            ``VDJ_1`` and ``VDJ_2`` slots, as codes that are equal exactly when
            the sequences are, -1 for an empty slot or a missing sequence; one
            row per cell.
        groups: Each cell's group, such as its receptor type and donor, as a
            code; -1 keeps a cell out, such as a cell without a receptor.
        v_genes: Each slot's V gene code, when matched chains must share it;
            -1 for a missing call, which matches another missing call.
        j_genes: Each slot's J gene code, alike.
        receptor_arms: The arms that must agree.
        dual_ir: The chains of an arm that must agree.

    Returns:
        The clonotype of each cell, ranked by size and then by configuration.

    Raises:
        ValueError: If an option is unknown or the arrays do not align.
    """
    found = _configurations(sequences, groups, v_genes, j_genes, receptor_arms, dual_ir)
    if not len(found.cells):
        return found.unassigned()
    config_groups, arm_elements, taking = found.groups, found.arms, found.taking

    owners: list[np.ndarray] = []
    keys: list[np.ndarray] = []

    def arm_keys(arm: int, subset: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return each key of an arm: its configuration and its key columns."""
        values = arm_elements[arm][subset]
        if dual_ir == "all":
            # The sorted elements of the arm form one key, so two
            # configurations share it exactly when they have the same number
            # of chains and every chain is matched. An arm without elements
            # has no key.
            keep = (values >= 0).any(axis=1)
            missing = np.iinfo(np.int64).max
            ordered = np.sort(np.where(values < 0, missing, values), axis=1)
            ordered[ordered == missing] = -1
            return subset[keep], ordered[keep]
        # One key per element that is present.
        owner = np.repeat(subset, values.shape[1])
        flat = values.reshape(-1)
        keep = flat >= 0
        return owner[keep], flat[keep, None]

    ids = np.arange(len(found.rows), dtype=np.int64)
    if receptor_arms == "all":
        primary = {arm: arm_elements[arm][:, 0] >= 0 for arm in taking}
        both = ids[primary[_VJ] & primary[_VDJ]]
        vj_owner, vj_key = arm_keys(_VJ, both)
        vdj_owner, vdj_key = arm_keys(_VDJ, both)
        # Every combination of a VJ and a VDJ key of one configuration.
        pairs = pd.merge(
            pd.DataFrame({"owner": vj_owner, "vj": np.arange(len(vj_owner))}),
            pd.DataFrame({"owner": vdj_owner, "vdj": np.arange(len(vdj_owner))}),
            on="owner",
        )
        owner = pairs["owner"].to_numpy(dtype=np.int64)
        _append(
            owners,
            keys,
            owner,
            [
                np.full((len(owner), 1), _PAIR_KEY),
                config_groups[owner, None],
                vj_key[pairs["vj"].to_numpy()],
                vdj_key[pairs["vdj"].to_numpy()],
            ],
        )
        # Configurations with one arm, or none whose primary chain has the
        # sequence: the keys of either arm, kept apart from configurations
        # with both arms and by their number of such arms.
        arm_count = primary[_VJ].astype(np.int64) + primary[_VDJ].astype(np.int64)
        single = ids[arm_count < 2]
        for arm in taking:
            owner, key = arm_keys(arm, single)
            _append(
                owners,
                keys,
                owner,
                [
                    np.full((len(owner), 1), _SINGLE_ARM_KEY),
                    arm_count[owner, None],
                    np.full((len(owner), 1), arm),
                    config_groups[owner, None],
                    key,
                ],
            )
    else:
        for arm in taking:
            owner, key = arm_keys(arm, ids)
            _append(
                owners,
                keys,
                owner,
                [
                    np.full((len(owner), 1), _ARM_KEY),
                    np.full((len(owner), 1), arm),
                    config_groups[owner, None],
                    key,
                ],
            )
    clusters = _components(len(found.rows), owners, keys)
    return _ranked(
        clusters, found.inverse, found.cells, found.n_cells, found.configurations
    )


def assign_clonotype_clusters(
    sequences: np.ndarray,
    texts: Any,
    *,
    groups: np.ndarray,
    metric: str,
    max_distance: int,
    v_genes: np.ndarray | None = None,
    j_genes: np.ndarray | None = None,
    receptor_arms: str = "all",
    dual_ir: str = "any",
    ledger: MemoryLedger | None = None,
) -> ClonotypeAssignment:
    """Group cells into clonotype clusters by similar chains.

    The rules are those of :func:`assign_clonotypes`, with two chains matching
    when their sequences are within ``max_distance`` of each other by ``metric``,
    and share their gene calls when those are given, rather than identical:
    as in scirpy's ``define_clonotype_clusters``, two cells are linked when
    the arms that ``receptor_arms`` requires match, an arm matching through
    any one pair of chains (``"any"``), its primary chains
    (``"primary_only"``), or every chain in some pairing of two arms of the
    same number of chains (``"all"``). Clusters are the connected groups of
    linked cells.

    Cells are linked through their chains rather than pair by pair: under
    rules that one arm satisfies, as components through the chains of each
    group; with both arms required, each configuration meets its candidates
    through the arm whose chains reach the fewest configurations, in chunks
    of ``_PAIRS_PER_CHUNK`` pairs that are checked in the other arm. Links
    join two near chains of a group, or under ``dual_ir="all"`` two arms of
    a group whose chains match one by one; each is charged to ``ledger``
    before it is allocated.

    Args:
        sequences: Each cell's sequence code in its four slots, -1 for none.
        texts: The sequence of each code.
        groups: Each cell's group; -1 keeps a cell out.
        metric: ``"hamming"``, ``"normalized_hamming"`` or ``"levenshtein"``.
        max_distance: The largest distance of matching chains.
        v_genes: Each slot's V gene code, when matched chains must share it.
        j_genes: Each slot's J gene code, alike.
        receptor_arms: The arms that must agree.
        dual_ir: The chains of an arm that must agree.
        ledger: What the caller holds, and the budget, charged with 32 bytes
            for each pair of chains within ``max_distance`` and 32 for each
            link while it is held, and let go of them on return. The search for
            near chains and the chunks of candidate cells may hold
            ``CLUSTER_SEARCH_BYTES`` beside the ledger's room, which the caller
            holds in the ledger. None for no limit.

    Returns:
        The clonotype cluster of each cell, ranked as clonotypes are.

    Raises:
        ValueError: If an option is unknown or the arrays do not align.
        MemoryBudgetError: If the search for the pairs of chains within
            ``max_distance`` would hold more than ``CLUSTER_SEARCH_BYTES`` and
            the ledger's room together, or the pairs and links would pass the
            ledger's budget.
    """
    if metric not in DISTANCE_METRICS:
        raise ValueError(f"metric must be one of {', '.join(DISTANCE_METRICS)}")
    found = _configurations(sequences, groups, v_genes, j_genes, receptor_arms, dual_ir)
    if not len(found.cells):
        return found.unassigned()
    names = np.asarray(texts, dtype=object)
    config_groups, arm_elements, taking = found.groups, found.arms, found.taking
    n_configurations = len(found.rows)
    element_rows = found.element_rows
    held = 0

    def reserve(needed: int, what: str) -> None:
        """Charge ``needed`` more bytes held to the ledger, which refuses them beyond its budget."""
        nonlocal held
        if ledger is not None:
            ledger.hold(what, needed, remedy=_LINKING_REMEDY)
        held += needed

    def release(freed: int) -> None:
        """Let go of ``freed`` bytes held."""
        nonlocal held
        held -= freed
        if ledger is not None:
            ledger.release(freed)

    # Elements within max_distance, with matching genes when asked: their
    # sequences are compared within blocks of equal gene calls.
    n_elements = len(element_rows)
    blocks = unique_rows(element_rows[:, 1:])[1] if element_rows.shape[1] > 1 else None
    low, high = neighbor_pairs(
        names[element_rows[:, 0]],
        metric,
        int(max_distance),
        blocks=blocks,
        ledger=_search_ledger(ledger),
    )
    n_pairs = len(low)
    reserve(
        _NEAR_PAIR_BYTES * n_pairs,
        f"the {n_pairs} pairs of chains within max_distance",
    )
    # Each pair in both directions and each element with itself, codes that
    # are distinct, so a sort in place orders them for searching.
    near_codes = np.empty(2 * n_pairs + n_elements, dtype=np.int64)
    np.multiply(low, n_elements, out=near_codes[:n_pairs])
    near_codes[:n_pairs] += high
    np.multiply(high, n_elements, out=near_codes[n_pairs : 2 * n_pairs])
    near_codes[n_pairs : 2 * n_pairs] += low
    np.multiply(np.arange(n_elements), n_elements + 1, out=near_codes[2 * n_pairs :])
    near_codes.sort()

    def is_near(first: np.ndarray, second: np.ndarray) -> np.ndarray:
        """Whether element pairs are within max_distance; -1 is never near."""
        valid = (first >= 0) & (second >= 0)
        encoded = np.where(valid, first * n_elements + second, -1)
        found = np.searchsorted(near_codes, encoded)
        found = np.minimum(found, len(near_codes) - 1)
        return np.asarray(valid & (near_codes[found] == encoded), dtype=bool)

    def full_match(first: np.ndarray, second: np.ndarray) -> np.ndarray:
        """Whether arms of sorted elements match chain by chain, straight or crossed."""
        counts = (first >= 0).sum(axis=1)
        same = (counts == (second >= 0).sum(axis=1)) & (counts > 0)
        # Under "all" every arm has two slots.
        straight = is_near(first[:, 0], second[:, 0])
        straight &= (counts == 1) | is_near(first[:, 1], second[:, 1])
        crossed = (
            (counts == 2)
            & is_near(first[:, 0], second[:, 1])
            & is_near(first[:, 1], second[:, 0])
        )
        return np.asarray(same & (straight | crossed), dtype=bool)

    # Each configuration's elements of an arm in sorted order, -1 last.
    sorted_arms = {}
    for arm, values in arm_elements.items():
        ordered = np.sort(np.where(values < 0, _NONE, values), axis=1)
        ordered[ordered == _NONE] = -1
        sorted_arms[arm] = ordered

    def arm_matches(arm: int, first: np.ndarray, second: np.ndarray) -> np.ndarray:
        """Whether the configurations of each pair match in one arm."""
        if dual_ir == "all":
            return full_match(sorted_arms[arm][first], sorted_arms[arm][second])
        values = arm_elements[arm]
        matched = np.zeros(len(first), dtype=bool)
        for left in range(values.shape[1]):
            for right in range(values.shape[1]):
                matched |= is_near(values[first, left], values[second, right])
        return matched

    def element_nodes(rows: np.ndarray, arm: int) -> tuple[np.ndarray, np.ndarray]:
        """Each slot's node, its group and element, -1 without one; and each node."""
        values = arm_elements[arm][rows]
        present = values >= 0
        owners = np.broadcast_to(config_groups[rows][:, None], values.shape)
        nodes, inverse = unique_rows(
            np.column_stack([owners[present], values[present]])
        )
        ids = np.full(values.shape, -1, dtype=np.int64)
        ids[present] = inverse.reshape(-1)
        return ids, nodes

    def element_links(nodes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Pairs of nodes of one group whose distinct elements are near.

        The links are counted before they are allocated, and each holds
        ``_LINK_BYTES`` until the caller releases it.
        """
        empty = np.empty(0, dtype=np.int64)
        if not n_pairs or not len(nodes):
            return empty, empty.copy()
        # The nodes of each element, in order of their groups.
        by_element = np.lexsort((nodes[:, 0], nodes[:, 1]))
        node_groups = np.ascontiguousarray(nodes[by_element, 0], dtype=np.int64)
        element_starts = np.searchsorted(
            nodes[by_element, 1], np.arange(n_elements + 1)
        ).astype(np.int64)
        arguments = (low, high, element_starts, node_groups, by_element)
        n_links = _node_links(*arguments, empty, empty)
        reserve(_LINK_BYTES * n_links, f"the {n_links} links between near chains")
        firsts = np.empty(n_links, dtype=np.int64)
        seconds = np.empty(n_links, dtype=np.int64)
        if n_links:
            _node_links(*arguments, firsts, seconds)
        return firsts, seconds

    def signature_nodes(rows: np.ndarray, arm: int) -> tuple[np.ndarray, np.ndarray]:
        """Each row's arm as a node, its group and sorted elements, -1 without one."""
        ordered = sorted_arms[arm][rows]
        valid = ordered[:, 0] >= 0
        nodes, inverse = unique_rows(
            np.column_stack([config_groups[rows][valid], ordered[valid]])
        )
        ids = np.full(len(rows), -1, dtype=np.int64)
        ids[valid] = inverse.reshape(-1)
        return ids, nodes

    def signature_links(nodes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Pairs of arm nodes of one group whose chains match one by one.

        A match pairs every chain, so each arm meets its matches through its
        rarest chain alone: arms that share a common chain cost no pairs when
        their other chains differ. The links between chains are released once
        the matches are found, and each match holds ``_LINK_BYTES`` from when
        it is found until the caller releases it.
        """
        elements = nodes[:, 1:]
        present = elements >= 0
        owners = np.broadcast_to(np.arange(len(nodes))[:, None], elements.shape)
        parts, inverse = unique_rows(
            np.column_stack(
                [
                    np.broadcast_to(nodes[:, :1], elements.shape)[present],
                    elements[present],
                ]
            )
        )
        part_ids = np.full(elements.shape, -1, dtype=np.int64)
        part_ids[present] = inverse.reshape(-1)
        firsts, seconds = element_links(parts)
        reach = _reach(len(parts), firsts, seconds, part_ids[present])
        cost = np.where(present, reach[np.maximum(part_ids, 0)], np.iinfo(np.int64).max)
        rarest = part_ids[np.arange(len(nodes)), np.argmin(cost, axis=1)]
        kept_firsts = [np.empty(0, dtype=np.int64)]
        kept_seconds = [np.empty(0, dtype=np.int64)]
        for first, second in _candidate_pairs(
            len(parts),
            firsts,
            seconds,
            rarest,
            np.arange(len(nodes)),
            part_ids[present],
            owners[present],
        ):
            keep = full_match(elements[first], elements[second])
            n_kept = int(np.count_nonzero(keep))
            reserve(
                _LINK_BYTES * n_kept,
                f"{n_kept} more arms whose chains match one by one",
            )
            kept_firsts.append(first[keep])
            kept_seconds.append(second[keep])
        matched = np.concatenate(kept_firsts), np.concatenate(kept_seconds)
        release(_LINK_BYTES * len(firsts))
        return matched

    def arm_nodes(rows: np.ndarray, arm: int) -> tuple[np.ndarray, np.ndarray]:
        """Each row's nodes of an arm, -1 without one, a column per slot; and each node."""
        if dual_ir == "all":
            ids, nodes = signature_nodes(rows, arm)
            return ids[:, None], nodes
        return element_nodes(rows, arm)

    def arm_links(nodes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The pairs of an arm's nodes that match, each held until it is released."""
        return signature_links(nodes) if dual_ir == "all" else element_links(nodes)

    def either_components(rows: np.ndarray, arms: list[int]) -> np.ndarray:
        """Components of rows linked when one of the arms matches.

        Rows join the nodes of their arms and linked nodes join, one arm at a
        time, so rows that share a chain need no pair of their own. Every
        node is a row's, so a path through nodes passes through rows that
        are linked in turn.
        """
        structures = [arm_nodes(rows, arm) for arm in arms]
        n_items = len(rows) + sum(len(nodes) for _ids, nodes in structures)
        parent = np.arange(n_items, dtype=np.int64)
        offset = len(rows)
        for ids, nodes in structures:
            has = ids >= 0
            slot_rows = np.nonzero(has)[0]
            _union(
                parent,
                slot_rows,
                offset + ids[has],
                np.ones(len(slot_rows), dtype=bool),
            )
            firsts, seconds = arm_links(nodes)
            firsts += offset
            seconds += offset
            _union(parent, firsts, seconds, np.ones(len(firsts), dtype=bool))
            release(_LINK_BYTES * len(firsts))
            del firsts, seconds
            offset += len(nodes)
        return unique_inverse(_roots(parent)[: len(rows)])[1]

    def both_components(rows: np.ndarray) -> np.ndarray:
        """Components of rows linked when both of their arms match.

        A pair that matches in both arms matches in each, so each row meets
        its candidates, in bounded chunks, through the arm whose nodes reach
        the fewest rows, and the candidates are checked in the other arm:
        many cells that share one chain, such as an invariant alpha chain,
        cost no pairs when their other chains differ.
        """
        structures = {}
        costs = []
        for arm in (_VJ, _VDJ):
            ids, nodes = arm_nodes(rows, arm)
            firsts, seconds = arm_links(nodes)
            n_nodes = len(nodes)
            has = ids >= 0
            node_of, row_of = ids[has], np.nonzero(has)[0]
            reach = _reach(n_nodes, firsts, seconds, node_of)
            cost = np.zeros(len(rows), dtype=np.int64)
            np.add.at(cost, row_of, reach[node_of])
            structures[arm] = (n_nodes, firsts, seconds, node_of, row_of)
            costs.append(cost)
        anchored = np.where(costs[_VJ] <= costs[_VDJ], _VJ, _VDJ)
        parent = np.arange(len(rows), dtype=np.int64)
        for arm in (_VJ, _VDJ):
            n_nodes, firsts, seconds, node_of, row_of = structures[arm]
            chosen = anchored[row_of] == arm
            other = _VDJ if arm == _VJ else _VJ
            for first, second in _candidate_pairs(
                n_nodes,
                firsts,
                seconds,
                node_of[chosen],
                row_of[chosen],
                node_of,
                row_of,
            ):
                _union(
                    parent, first, second, arm_matches(other, rows[first], rows[second])
                )
        for _n_nodes, firsts, _seconds, _node_of, _row_of in structures.values():
            release(_LINK_BYTES * len(firsts))
        return unique_inverse(_roots(parent))[1]

    if receptor_arms == "all":
        # A row with both primary chains links only to rows with both,
        # through both arms; others only to rows with as many, through either.
        arm_count = (arm_elements[_VJ][:, 0] >= 0).astype(np.int64) + (
            arm_elements[_VDJ][:, 0] >= 0
        ).astype(np.int64)
        clusters = np.empty(n_configurations, dtype=np.int64)
        offset = 0
        for count in (0, 1, 2):
            rows = np.flatnonzero(arm_count == count)
            if not len(rows):
                continue
            labels = (
                both_components(rows) if count == 2 else either_components(rows, taking)
            )
            clusters[rows] = labels + offset
            offset += int(labels.max()) + 1
    else:
        clusters = either_components(np.arange(n_configurations), taking)
    ranked = _ranked(
        clusters, found.inverse, found.cells, found.n_cells, found.configurations
    )
    # The pairs within max_distance, held until now, are let go.
    low = high = near_codes = np.empty(0, dtype=np.int64)
    release(held)
    return ranked


# Sorts missing elements last.
_NONE = np.iinfo(np.int64).max
#: The memory that a clonotype cluster search holds beyond the clonotypes and
#: the pairs of chains it finds, at most: the encoded junctions, one pass of
#: variant keys with the pairs within the distance that it finds, and one
#: chunk of candidate pairs of cells.
CLUSTER_SEARCH_BYTES = 512 * 2**20
#: The bytes that defining clonotypes holds for each cell: the chains of every
#: slot, their distinct configurations and keys, and the labels. Cells with
#: more chains give more keys, so the definition reserves 1,000 bytes per
#: cell, beside the codes of each compared field.
CLONOTYPE_BYTES_PER_CELL = 1_000
# The bytes that each pair of chains within max_distance holds while the cells
# are linked: its two codes, and its codes in both directions among those
# that tell whether two chains are near.
_NEAR_PAIR_BYTES = 32
# What a refusal of the links of clonotype clusters suggests beside a larger
# budget.
_LINKING_REMEDY = "require the same V and J genes, or lower max_distance"
# The bytes that each link holds while the cells are linked: its two nodes,
# and its two places among the nodes' neighbors while candidate cells are
# drawn through it. A link joins two nodes of one group: near chains, or
# under dual_ir="all", arms whose chains match one by one, which are then
# collected and joined.
_LINK_BYTES = 32
# Candidate pairs checked at once: two arrays of this many int64 values and
# the checks' temporaries, about 150 MB together.
_PAIRS_PER_CHUNK = 1 << 21


def _search_ledger(ledger: MemoryLedger | None) -> MemoryLedger | None:
    """A ledger for the search for near chains: the caller's, with the search's reservation free to use.

    It holds what the caller holds less ``CLUSTER_SEARCH_BYTES``, which the
    caller holds for the search, so that the search may use them beside the
    caller's room and a refusal names the caller's whole budget. A caller
    that holds less than the reservation gives the search the reservation
    beside its room, a budget of their sum.
    """
    if ledger is None or ledger.budget is None:
        return None
    beside = ledger.held_bytes - CLUSTER_SEARCH_BYTES
    budget = ledger.budget if beside >= 0 else CLUSTER_SEARCH_BYTES + (ledger.room or 0)
    search = MemoryLedger(
        budget,
        ledger.doing,
        remedy=ledger.remedy,
        codec_threads=ledger.codec_threads,
        setting=ledger.setting,
    )
    if beside > 0:
        search.hold("what clustering holds beside the search", beside)
    return search


@njit(cache=True)
def _node_links(
    low: np.ndarray,
    high: np.ndarray,
    element_starts: np.ndarray,
    node_groups: np.ndarray,
    node_ids: np.ndarray,
    firsts: np.ndarray,
    seconds: np.ndarray,
) -> int:
    """Count the pairs of nodes of one group whose elements are near, or write them.

    The nodes of element ``e`` are ``node_ids[element_starts[e]:element_starts[e
    + 1]]``, in ascending order of their groups ``node_groups``, so the nodes
    of a near pair of elements that share a group are found by walking both
    in step. With empty outputs the links are only counted.
    """
    write = len(firsts) > 0
    at = 0
    for pair in range(len(low)):
        left = element_starts[low[pair]]
        left_end = element_starts[low[pair] + 1]
        right = element_starts[high[pair]]
        right_end = element_starts[high[pair] + 1]
        while left < left_end and right < right_end:
            if node_groups[left] < node_groups[right]:
                left += 1
            elif node_groups[right] < node_groups[left]:
                right += 1
            else:
                if write:
                    firsts[at] = node_ids[left]
                    seconds[at] = node_ids[right]
                at += 1
                left += 1
                right += 1
    return at


@njit(cache=True)
def _neighbor_lists(
    n_nodes: int, firsts: np.ndarray, seconds: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Each node's neighbors, itself and the nodes it links to, grouped by node.

    Returns where each node's neighbors start, and the neighbors.
    """
    starts = np.zeros(n_nodes + 1, dtype=np.int64)
    for node in range(n_nodes):
        starts[node + 1] = 1
    for at in range(len(firsts)):
        starts[firsts[at] + 1] += 1
        starts[seconds[at] + 1] += 1
    for node in range(n_nodes):
        starts[node + 1] += starts[node]
    neighbors = np.empty(starts[n_nodes], dtype=np.int64)
    filled = starts[:n_nodes].copy()
    for node in range(n_nodes):
        neighbors[filled[node]] = node
        filled[node] += 1
    for at in range(len(firsts)):
        first = firsts[at]
        second = seconds[at]
        neighbors[filled[first]] = second
        filled[first] += 1
        neighbors[filled[second]] = first
        filled[second] += 1
    return starts, neighbors


def _candidate_pairs(
    n_nodes: int,
    link_firsts: np.ndarray,
    link_seconds: np.ndarray,
    anchor_nodes: np.ndarray,
    anchors: np.ndarray,
    member_nodes: np.ndarray,
    members: np.ndarray,
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Yield, in bounded chunks, each anchor with the members of its node's neighbors.

    A node's neighbors are the node itself and the nodes it links to. An
    anchor never pairs with itself, and a pair can come more than once.
    """
    starts, neighbors = _neighbor_lists(n_nodes, link_firsts, link_seconds)

    def grouped(nodes: np.ndarray, items: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        table = unique_rows(np.column_stack([nodes, items]))[0]
        bounds = np.searchsorted(table[:, 0], np.arange(n_nodes + 1)).astype(np.int64)
        return bounds, np.ascontiguousarray(table[:, 1], dtype=np.int64)

    anchor_starts, anchor_items = grouped(anchor_nodes, anchors)
    member_starts, member_items = grouped(member_nodes, members)
    state = np.zeros(4, dtype=np.int64)
    firsts = np.empty(_PAIRS_PER_CHUNK, dtype=np.int64)
    seconds = np.empty(_PAIRS_PER_CHUNK, dtype=np.int64)
    while state[0] < n_nodes:
        written = _fill_pairs(
            starts,
            neighbors,
            anchor_starts,
            anchor_items,
            member_starts,
            member_items,
            state,
            firsts,
            seconds,
        )
        if written:
            yield firsts[:written].copy(), seconds[:written].copy()


@njit(cache=True)
def _fill_pairs(
    starts: np.ndarray,
    neighbors: np.ndarray,
    anchor_starts: np.ndarray,
    anchors: np.ndarray,
    member_starts: np.ndarray,
    members: np.ndarray,
    state: np.ndarray,
    firsts: np.ndarray,
    seconds: np.ndarray,
) -> int:
    """Write the next pairs from ``state`` until the buffers fill; return how many.

    Each anchor of a node pairs with every member of the node's neighbors.
    ``state`` holds the node and the positions of the anchor, the neighbor
    and the member, and holds the number of nodes once every pair is written.
    """
    n_nodes = len(starts) - 1
    capacity = len(firsts)
    written = 0
    node, anchor, position, member = state[0], state[1], state[2], state[3]
    while node < n_nodes:
        while anchor_starts[node] + anchor < anchor_starts[node + 1]:
            first = anchors[anchor_starts[node] + anchor]
            while starts[node] + position < starts[node + 1]:
                other = neighbors[starts[node] + position]
                while member_starts[other] + member < member_starts[other + 1]:
                    second = members[member_starts[other] + member]
                    if second != first:
                        if written == capacity:
                            state[0] = node
                            state[1] = anchor
                            state[2] = position
                            state[3] = member
                            return written
                        firsts[written] = first
                        seconds[written] = second
                        written += 1
                    member += 1
                member = 0
                position += 1
            position = 0
            anchor += 1
        anchor = 0
        node += 1
    state[0] = n_nodes
    state[1] = 0
    state[2] = 0
    state[3] = 0
    return written


def _reach(
    n_nodes: int,
    link_firsts: np.ndarray,
    link_seconds: np.ndarray,
    member_nodes: np.ndarray,
) -> np.ndarray:
    """The members of each node and of the nodes it links to."""
    degree = np.bincount(member_nodes, minlength=n_nodes).astype(np.int64)
    reach = degree.copy()
    np.add.at(reach, link_firsts, degree[link_seconds])
    np.add.at(reach, link_seconds, degree[link_firsts])
    return reach


@njit(cache=True)
def _root(parent: np.ndarray, item: int) -> int:
    """The root of an item's component, compressing the path to it."""
    root = item
    while parent[root] != root:
        root = parent[root]
    while parent[item] != root:
        following = parent[item]
        parent[item] = root
        item = following
    return root


@njit(cache=True)
def _union(
    parent: np.ndarray, firsts: np.ndarray, seconds: np.ndarray, keep: np.ndarray
) -> None:
    """Join the components of every kept pair."""
    for at in range(len(firsts)):
        if keep[at]:
            first = _root(parent, firsts[at])
            second = _root(parent, seconds[at])
            if first < second:
                parent[second] = first
            elif second < first:
                parent[first] = second


@njit(cache=True)
def _roots(parent: np.ndarray) -> np.ndarray:
    """The root of every item's component."""
    roots = np.empty(len(parent), dtype=np.int64)
    for item in range(len(parent)):
        roots[item] = _root(parent, item)
    return roots


def _append(
    owners: list[np.ndarray],
    keys: list[np.ndarray],
    owner: np.ndarray,
    columns: list[np.ndarray],
) -> None:
    """Add keys and their configurations, when there are any."""
    if len(owner):
        owners.append(np.asarray(owner, dtype=np.int64))
        keys.append(np.column_stack(columns).astype(np.int64))


def _components(
    n_configurations: int, owners: list[np.ndarray], keys: list[np.ndarray]
) -> np.ndarray:
    """Return the connected component of each configuration through shared keys.

    Every configuration has at least one key, since it has an element.
    """
    width = max(key.shape[1] for key in keys)
    # Keys of different shapes never collide: kinds differ in their first
    # column, and the padding value -2 occurs in no key.
    padded = np.concatenate(
        [
            np.pad(key, ((0, 0), (0, width - key.shape[1])), constant_values=-2)
            for key in keys
        ]
    )
    all_owners = np.concatenate(owners)
    _unique, key_ids = unique_rows(padded)
    n_keys = int(key_ids.max()) + 1
    size = n_configurations + n_keys
    graph = coo_matrix(
        (
            np.ones(len(all_owners), dtype=np.int8),
            (all_owners, n_configurations + key_ids),
        ),
        shape=(size, size),
    )
    _count, labels = connected_components(graph, directed=False)
    return np.asarray(labels[:n_configurations], dtype=np.int64)


def _ranked(
    clusters: np.ndarray,
    inverse: np.ndarray,
    cells: np.ndarray,
    n_cells: int,
    configurations: np.ndarray,
) -> ClonotypeAssignment:
    """Number clonotypes by size, largest first, ties by their first configuration."""
    n_clusters = int(clusters.max()) + 1
    sizes = np.bincount(clusters[inverse], minlength=n_clusters)
    # Configurations are numbered in the sorted order of their codes, so a
    # cluster's first configuration breaks ties independently of cell order.
    first = np.full(n_clusters, np.iinfo(np.int64).max, dtype=np.int64)
    np.minimum.at(first, clusters, np.arange(len(clusters), dtype=np.int64))
    present = np.flatnonzero(sizes > 0)
    order = np.lexsort((first[present], -sizes[present]))
    rank = np.full(n_clusters, -1, dtype=np.int64)
    rank[present[order]] = np.arange(len(present), dtype=np.int64)
    codes = np.full(n_cells, -1, dtype=np.int64)
    codes[cells] = rank[clusters[inverse]]
    return ClonotypeAssignment(
        codes=codes,
        sizes=sizes[present[order]].astype(np.int64),
        configurations=configurations,
        configuration_clonotypes=rank[clusters],
    )


def representative_cells(
    assignment: ClonotypeAssignment,
) -> tuple[np.ndarray, np.ndarray]:
    """Return a representative cell of each clonotype and its configurations.

    A clonotype's representative is the first cell, in cell order, of its most
    frequent configuration, ties going to the configuration first in sorted
    order, so the representative's chains are those of most of its cells.

    Returns:
        The representative cell of each clonotype, by rank, and the number of
        distinct configurations of each.
    """
    n_clonotypes = assignment.n_clonotypes
    cells = np.flatnonzero(assignment.codes >= 0)
    if not len(cells):
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
    configurations = assignment.configurations[cells]
    present, first, counts = np.unique(
        configurations, return_index=True, return_counts=True
    )
    owners = assignment.configuration_clonotypes[present]
    order = np.lexsort((present, -counts, owners))
    leading = np.r_[True, owners[order][1:] != owners[order][:-1]]
    representatives = np.empty(n_clonotypes, dtype=np.int64)
    representatives[owners[order][leading]] = cells[first[order][leading]]
    return representatives, np.bincount(owners, minlength=n_clonotypes).astype(np.int64)


#: The fields of each slot of a clonotype's representative chains, in column
#: order, of those that the receptors store.
REPRESENTATIVE_FIELDS = ("junction_aa", "junction", "v_call", "j_call")


@dataclass(frozen=True, slots=True)
class Clonotypes:
    """The clonotypes of a set of cells, read from a ``clonotypes`` artifact.

    Attributes:
        cells: One row per cell, indexed by cell ``ids``: ``clonotype`` (its
            label, as a categorical of the labels in rank order, NA without
            one) and ``clone_size`` (the cells of its clonotype, 0 without
            one).
        clonotypes: One row per clonotype, largest first: ``clonotype``,
            ``n_cells``, ``fraction`` (its share of the cells with a
            clonotype), ``n_configurations`` (its distinct combinations of
            compared chains), ``receptor_type``, ``group`` (the name of its
            cells' ``within`` group, their labels joined by commas, or
            ``"all cells"`` without ``within``), and the chains of its
            representative cell, the first cell of its most frequent
            configuration: for each slot, ``VJ_1`` to ``VDJ_2``, the slot's
            ``junction_aa``, ``junction``, ``v_call`` and ``j_call`` that the
            receptors store, such as ``VDJ_1_junction_aa``, as pandas text,
            missing where the slot is empty.
        group_keys: One row per ``within`` group, indexed by its name,
            ``group``, with its label in each ``within`` column under the
            column's own name, so ``clonotypes.join(group_keys, on="group")``
            gives each clonotype its labels; one group without labels,
            ``"all cells"``, without ``within``.
        receptors: The ``immune_receptors`` artifact that the clonotypes
            group, or None for receptors given as a table.
        sequence: ``"nt"`` or ``"aa"``.
        receptor_arms: The arms that had to agree.
        dual_ir: The chains of an arm that had to agree.
        same_v_gene: Whether matched chains had to share their V gene call.
        same_j_gene: Whether matched chains had to share their J gene call.
        within: The columns whose labels kept clonotypes apart: cell
            metadata columns, or the key columns of the labels given.
        within_receptor_type: Whether receptor types kept clonotypes apart.
        metric: ``"identity"`` or the distance that linked similar chains.
        max_distance: The largest distance of linked chains, 0 for identity.
    """

    cells: pd.DataFrame = field(repr=False)
    clonotypes: pd.DataFrame = field(repr=False)
    group_keys: pd.DataFrame = field(repr=False)
    receptors: ArtifactRef | None
    sequence: str
    receptor_arms: str
    dual_ir: str
    same_v_gene: bool
    same_j_gene: bool
    within: tuple[str, ...]
    within_receptor_type: bool
    metric: str
    max_distance: int


def clonotype_frames(
    cell_ids: np.ndarray,
    *,
    codes: np.ndarray,
    clone_size: np.ndarray,
    clonotype_ids: np.ndarray,
    clonotype_sizes: np.ndarray,
    n_configurations: np.ndarray,
    receptor_type: np.ndarray,
    groups: np.ndarray,
    slots: np.ndarray,
    chains: Mapping[str, np.ndarray],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return the tables of cells and clonotypes of stored clonotypes.

    The table of clonotypes names each one's ``within`` group in ``group``;
    the group's labels stay out of it, so a ``within`` column may take any
    name.

    Args:
        cell_ids: The ``ids`` of the cells.
        codes: Each cell's clonotype, a position in ``clonotype_ids``, -1
            without one.
        clone_size: Each cell's clone size.
        clonotype_ids: The labels of the clonotypes, by rank.
        clonotype_sizes: The cells of each clonotype.
        n_configurations: The configurations of each clonotype.
        receptor_type: The receptor type of each clonotype's representative.
        groups: The name of each clonotype's ``within`` group.
        slots: The contigs in the four slots of each clonotype's
            representative, -1 for an empty slot.
        chains: Each representative field's decoded values per contig.
    """
    # The labels are categories coded by the stored codes, ordered as the
    # clonotypes rank, so the table holds no text per cell; both tables share
    # one string per label.
    labels = np.asarray(clonotype_ids, dtype=object)
    cells = pd.DataFrame(
        {
            "clonotype": pd.Categorical.from_codes(
                np.asarray(codes, dtype=np.int64), categories=pd.Index(labels)
            ),
            "clone_size": np.asarray(clone_size, dtype=np.int64),
        },
        index=pd.Index(np.asarray(cell_ids), name="ids"),
        copy=False,
    )
    sizes = np.asarray(clonotype_sizes, dtype=np.int64)
    total = int(sizes.sum())
    table: dict[str, Any] = {
        "clonotype": labels,
        "n_cells": sizes,
        "fraction": sizes / total if total else np.zeros(len(sizes)),
        "n_configurations": np.asarray(n_configurations, dtype=np.int64),
        "receptor_type": shared_text(receptor_type),
        "group": shared_text(groups),
    }
    slots = np.asarray(slots, dtype=np.int64).reshape(len(sizes), 4)
    for position, slot in enumerate(SLOTS):
        contigs = slots[:, position]
        filled = contigs >= 0
        for name in REPRESENTATIVE_FIELDS:
            if name not in chains:
                continue
            taken = np.full(len(sizes), None, dtype=object)
            taken[filled] = np.asarray(chains[name], dtype=object)[contigs[filled]]
            table[f"{slot}_{name}"] = pd.array(taken, dtype="string")
    # The columns are not copied again.
    return cells, pd.DataFrame(table, copy=False)


def shared_text(values: Any) -> np.ndarray:
    """Return text as objects, with one string for each distinct value.

    Fixed-width text becomes a string per value when it is converted; coding
    it first makes the few distinct values, such as receptor types, the only
    strings. Missing values stay None.
    """
    array = np.asarray(values)
    if array.dtype.kind != "U":
        return np.asarray(array, dtype=object)
    distinct, inverse = np.unique(array, return_inverse=True)
    return np.asarray(distinct.tolist(), dtype=object)[inverse.reshape(array.shape)]


def clonotype_options(
    sequence: Any,
    receptor_arms: Any,
    dual_ir: Any,
    metric: Any,
    max_distance: Any,
) -> int:
    """Check the options of a clonotype definition and return its ``max_distance``.

    Returns:
        The largest distance of linked chains, 0 for ``metric="identity"``.

    Raises:
        ValueError: If an option is unknown, ``"identity"`` has a
            ``max_distance`` other than 0, a distance metric has none, or a
            ``"normalized_hamming"`` distance is beyond 100 percent.
        TypeError: If ``max_distance`` is not a whole number.
    """
    if sequence not in SEQUENCES:
        raise ValueError(f"sequence must be one of {', '.join(SEQUENCES)}")
    if receptor_arms not in RECEPTOR_ARMS:
        raise ValueError(f"receptor_arms must be one of {', '.join(RECEPTOR_ARMS)}")
    if dual_ir not in DUAL_IR:
        raise ValueError(f"dual_ir must be one of {', '.join(DUAL_IR)}")
    if metric not in METRICS:
        raise ValueError(f"metric must be one of {', '.join(METRICS)}")
    if metric == "identity":
        # Only the 0 that a definition records stands for no distance.
        if max_distance is not None and (
            isinstance(max_distance, bool | np.bool_)
            or not isinstance(max_distance, int | np.integer)
            or max_distance != 0
        ):
            raise ValueError("metric='identity' takes no max_distance")
        return 0
    if max_distance is None:
        raise ValueError(
            f"metric={quoted_value(metric)} needs a max_distance, such as 1 or 2 "
            "substitutions or edits, or 15 percent"
        )
    limit = integer_argument(max_distance, "max_distance", minimum=0)
    if metric == "normalized_hamming" and limit > 100:
        raise ValueError(
            "A normalized_hamming max_distance is a percentage of the length, at most 100"
        )
    return limit


def define_clonotypes(
    sequences: np.ndarray,
    texts: Any,
    *,
    groups: np.ndarray,
    metric: str,
    max_distance: int,
    v_genes: np.ndarray | None,
    j_genes: np.ndarray | None,
    receptor_arms: str,
    dual_ir: str,
    ledger: MemoryLedger | None,
) -> ClonotypeAssignment:
    """Group cells into clonotypes by identical chains, or into clusters by near ones.

    ``metric="identity"`` gives :func:`assign_clonotypes`, and a distance
    metric :func:`assign_clonotype_clusters`, which charges ``ledger``.
    """
    if metric == "identity":
        return assign_clonotypes(
            sequences,
            groups=groups,
            v_genes=v_genes,
            j_genes=j_genes,
            receptor_arms=receptor_arms,
            dual_ir=dual_ir,
        )
    return assign_clonotype_clusters(
        sequences,
        texts,
        groups=groups,
        metric=metric,
        max_distance=max_distance,
        v_genes=v_genes,
        j_genes=j_genes,
        receptor_arms=receptor_arms,
        dual_ir=dual_ir,
        ledger=ledger,
    )


def _type_codes(types: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    """Each cell's receptor type's code among the types that cells hold, sorted, and the types.

    Raises:
        ValueError: If a cell has no receptor type.
    """
    raw, names = text_codes(types)
    if (raw < 0).any():
        raise ValueError(
            f"receptor_type is missing for {int(np.count_nonzero(raw < 0))} cells; "
            "every cell needs one, 'no IR' for a cell without a chain"
        )
    held = np.flatnonzero(np.bincount(raw, minlength=len(names)))
    order = held[np.argsort(names[held].astype(str), kind="stable")]
    rank = np.full(len(names), -1, dtype=np.int64)
    rank[order] = np.arange(len(order))
    return rank[raw], names[raw]


def compute_clonotypes(
    receptors: Any,
    *,
    within: Any = None,
    sequence: str = "nt",
    receptor_arms: str = "all",
    dual_ir: str = "any",
    same_v_gene: bool = False,
    same_j_gene: bool = False,
    metric: str = "identity",
    max_distance: int | None = None,
) -> Clonotypes:
    """Group cells into clonotypes by their receptor chains, without a store.

    The clonotypes are those of ``ds.repertoire.clonotypes``, which defines
    them with the same code: two cells share a clonotype when the junctions
    of their chains are identical, as scirpy's ``define_clonotypes`` decides,
    or within ``max_distance`` by a distance ``metric``, as
    ``define_clonotype_clusters`` decides, under the rules that
    ``receptor_arms``, ``dual_ir``, ``same_v_gene`` and ``same_j_gene``
    choose, and clonotypes are the connected groups that these links form.
    Cells of different receptor types never share a clonotype, nor do cells
    with different ``within`` labels, such as their donors. A cell without a
    receptor, or without a compared junction among the chains that take
    part, has none.

    The receptors are a table of cells with each slot's fields, as
    ``read_receptors`` and ``ds.repertoire.load_receptors`` give it. Slot
    columns that are categoricals of one set of values in code point order,
    as those tables hold them, are compared by their codes, so no junction is
    decoded but those that a distance metric compares; other text columns
    are coded first.

    Clonotypes are numbered by size, so ``clonotype_1`` is the largest; ties
    follow the receptor type in sorted order, then the ``within`` labels in
    natural order, then the sorted chains, so the numbers do not depend on
    the order of the cells.

    Args:
        receptors: An ``ImmuneReceptors`` record, or its table of cells,
            indexed by cell ID, with ``receptor_type`` and the slot columns of
            the compared junction, such as ``VJ_1_junction`` to
            ``VDJ_2_junction``.
        within: Labels that keep clonotypes apart: a Series named by its key
            column, such as the donor, or a DataFrame of key columns, matched
            to the cells by their index; every cell with a receptor needs a
            label.
        sequence: ``"nt"`` compares the junctions' nucleotides, ``"aa"``
            their residues.
        receptor_arms: ``"all"``, ``"any"``, ``"VJ"`` or ``"VDJ"``.
        dual_ir: ``"any"``, ``"all"`` or ``"primary_only"``.
        same_v_gene: Require matched chains to share their V gene call.
        same_j_gene: Require matched chains to share their J gene call.
        metric: ``"identity"``, ``"hamming"``, ``"normalized_hamming"`` or
            ``"levenshtein"``.
        max_distance: The largest distance of linked chains for the distance
            metrics: substitutions, percent, or edits; None with
            ``"identity"``.

    Returns:
        The clonotypes: one row per cell, in the receptors' order, with its
        ``clonotype`` and ``clone_size``, and one row per clonotype, largest
        first, with the chains of its representative cell and the name of
        its ``within`` group, whose labels ``group_keys`` holds; ``receptors``
        is None.

    Raises:
        TypeError: If an argument has the wrong type, or a slot column or
            ``receptor_type`` holds values other than text.
        ValueError: If an option is unknown, a distance metric has no
            ``max_distance``, the table lacks ``receptor_type`` or a compared
            column, a cell has no receptor type, or a cell with a receptor
            has no ``within`` label.
        MemoryBudgetError: If the definition would pass the default memory
            budget, ``CYTEARC_MEM_BUDGET`` or 75% of the machine's memory, as
            ``ds.repertoire.clonotypes`` charges it: 1,000 bytes per cell and,
            with a distance metric, the 512 MiB of the search and 32 bytes
            for each pair of chains within ``max_distance`` and each link.
    """
    same_v_gene = bool_argument(same_v_gene, "same_v_gene")
    same_j_gene = bool_argument(same_j_gene, "same_j_gene")
    limit = clonotype_options(sequence, receptor_arms, dual_ir, metric, max_distance)
    cells = receptor_cells(receptors)
    if "receptor_type" not in cells.columns:
        raise ValueError("The receptors' table of cells has no receptor_type column")
    n_cells = len(cells)
    field_name = "junction" if sequence == "nt" else "junction_aa"
    compared, texts = slot_codes(cells, field_name)
    genes = {}
    for name, flag, gene in (
        ("same_v_gene", same_v_gene, "v_call"),
        ("same_j_gene", same_j_gene, "j_call"),
    ):
        if flag:
            genes[gene] = slot_codes(cells, gene)[0]
    type_codes, types = _type_codes(cells["receptor_type"])
    with_receptor = types != NO_RECEPTOR
    grouped = label_groups(within, cells.index, with_receptor, what="within")
    if grouped.n_without_group:
        raise ValueError(
            f"within has no label for {grouped.n_without_group} cells with a "
            "receptor. Every cell with a receptor needs a label in within."
        )
    within_codes = np.maximum(grouped.codes, 0)
    groups = np.where(
        with_receptor, type_codes * max(1, len(grouped.keys)) + within_codes, -1
    )
    ledger = default_ledger(f"Defining the clonotypes of {n_cells} cells")
    ledger.hold(
        "the chains and clonotypes of each cell", CLONOTYPE_BYTES_PER_CELL * n_cells
    )
    if metric != "identity":
        # A cluster search holds its encoded junctions, one pass of keys with
        # their candidate pairs, and one chunk of candidate cells. Only the
        # junctions that the slots compare are searched, coded by their
        # position among them.
        ledger.hold("the search for near junctions", CLUSTER_SEARCH_BYTES)
        present = compared >= 0
        compared_codes, local = np.unique(compared[present], return_inverse=True)
        compared[present] = local.reshape(-1)
        texts = texts[compared_codes]
    assignment = define_clonotypes(
        compared,
        texts,
        groups=groups,
        metric=metric,
        max_distance=limit,
        v_genes=genes.get("v_call"),
        j_genes=genes.get("j_call"),
        receptor_arms=receptor_arms,
        dual_ir=dual_ir,
        ledger=ledger,
    )
    labels = clonotype_labels(assignment.n_clonotypes)
    has = assignment.codes >= 0
    sizes = np.zeros(n_cells, dtype=np.int64)
    sizes[has] = assignment.sizes[assignment.codes[has]]
    representatives, n_configurations = representative_cells(assignment)
    # Without within labels, every clonotype is in one group without labels.
    keys = group_key_table(
        grouped.key_columns, grouped.keys if grouped.key_columns else [{}]
    )
    names = keys.index.to_numpy(dtype=object)
    # Each representative's fields in its four slots, row by row; a slot
    # without a value gives no text.
    chains: dict[str, np.ndarray] = {}
    for name in REPRESENTATIVE_FIELDS:
        columns = [f"{slot}_{name}" for slot in SLOTS]
        if all(column in cells.columns for column in columns):
            taken = cells[columns].iloc[representatives].to_numpy(dtype=object)
            chains[name] = np.asarray(np.where(pd.isna(taken), None, taken)).reshape(-1)
    cell_table, table = clonotype_frames(
        cells.index.to_numpy(),
        codes=assignment.codes,
        clone_size=sizes,
        clonotype_ids=labels,
        clonotype_sizes=assignment.sizes,
        n_configurations=n_configurations,
        receptor_type=types[representatives],
        groups=names[within_codes[representatives]]
        if grouped.key_columns
        else np.repeat(names, assignment.n_clonotypes),
        slots=np.arange(len(SLOTS) * assignment.n_clonotypes),
        chains=chains,
    )
    return Clonotypes(
        cells=cell_table,
        clonotypes=table,
        group_keys=keys,
        receptors=None,
        sequence=sequence,
        receptor_arms=receptor_arms,
        dual_ir=dual_ir,
        same_v_gene=same_v_gene,
        same_j_gene=same_j_gene,
        within=grouped.key_columns,
        within_receptor_type=True,
        metric=metric,
        max_distance=limit,
    )
