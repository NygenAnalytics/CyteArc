"""The clones that groups of cells share, and the cells of chosen clones.

Two samples of one donor share the clones that both sampled, and two cell
types share the clones whose cells took both fates. Presence indices count
shared clones: their number, the Jaccard and Sørensen indices, the overlap
coefficient, and Ochiai's cosine of presence. Abundance indices weigh each
clone by its cells: the Morisita-Horn index (Horn 1966) and the cosine of the
clone sizes, both near 1 when the same expanded clones dominate both groups.
Every comparison multiplies the cells of each clone in each group, counted by
:func:`~cytearc.clones.groups.pair_counts`, as a sparse matrix of groups by
clones. These functions work on codes and never touch storage.
"""

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from scipy import sparse

from ..storage.refs import ArtifactRef
from ..utils.arrays import sorted_unique
from .groups import clone_groups, pair_counts

__all__ = [
    "OVERLAP_INDICES",
    "CloneOverlap",
    "CloneTracking",
    "compute_overlap",
    "group_clone_counts",
    "group_clone_matrix",
    "overlap_extent",
    "overlap_pairs",
    "top_clones",
    "tracking_cells",
    "tracking_reach",
]

#: The indices of each pair of groups, in the order of the table's columns.
OVERLAP_INDICES = (
    "shared",
    "jaccard",
    "sorensen",
    "overlap",
    "cosine",
    "morisita_horn",
    "abundance_cosine",
)


def group_clone_matrix(
    pair_groups: np.ndarray,
    pair_clones: np.ndarray,
    pair_cells: np.ndarray,
    n_groups: int,
    n_clones: int | None = None,
) -> sparse.csr_matrix:
    """The cells of each clone in each group, one row per group and one column per clone.

    Args:
        pair_groups: The group of each pair of group and clone, such as the
            distinct pairs that :func:`~cytearc.clones.groups.pair_counts`
            counts; a pair given twice counts the cells of both.
        pair_clones: The clone code of each pair.
        pair_cells: The cells of the clone in the group, or any non-negative
            weight; a pair of 0 holds nothing.
        n_groups: The number of groups, the matrix's rows.
        n_clones: The number of clones, the matrix's columns, or None for one
            column per clone code up to the largest.

    Returns:
        A float64 matrix of ``n_groups`` rows and ``n_clones`` columns, which
        stores only the clones that each group holds.

    Raises:
        TypeError: If ``n_clones`` is not an integer or None.
        ValueError: If the three arrays are not one-dimensional and of one
            length, a group or clone code is out of range, a count is
            negative or not finite, or ``n_clones`` is below a clone code.
    """
    cells = np.asarray(pair_cells, dtype=np.float64)
    groups, clones = np.asarray(pair_groups), np.asarray(pair_clones)
    if cells.ndim != 1 or groups.shape != cells.shape or clones.shape != cells.shape:
        raise ValueError(
            "pair_groups, pair_clones and pair_cells must be one-dimensional "
            "arrays of one length"
        )
    if not np.isfinite(cells).all() or (cells < 0).any():
        raise ValueError("pair_cells must hold non-negative, finite counts")
    needed = int(np.max(clones)) + 1 if len(clones) else 0
    if n_clones is None:
        n_clones = needed
    elif isinstance(n_clones, bool) or not isinstance(n_clones, int | np.integer):
        raise TypeError("n_clones must be an integer or None")
    elif n_clones < needed:
        raise ValueError(f"n_clones is {n_clones}, below the clone code {needed - 1}")
    # Repeated pairs are summed, and pairs of no cells are dropped.
    matrix = sparse.csr_matrix(
        (cells, (groups, clones)), shape=(int(n_groups), int(n_clones))
    )
    matrix.eliminate_zeros()
    return matrix


def _ratio(numerator: np.ndarray, denominator: np.ndarray) -> np.ndarray:
    """Divide, NaN where the denominator is 0."""
    out = np.full(np.broadcast(numerator, denominator).shape, np.nan)
    np.divide(numerator, denominator, out=out, where=denominator > 0)
    return out


def _strata_members(n_groups: int, strata: np.ndarray | None) -> list[np.ndarray]:
    """The groups of each stratum, ascending, or every group as one stratum."""
    if strata is None:
        return [np.arange(n_groups)]
    names, codes = np.unique(np.asarray(strata), return_inverse=True)
    codes = codes.reshape(-1)
    order = np.argsort(codes, kind="stable")
    bounds = np.searchsorted(codes[order], np.arange(len(names) + 1))
    return [order[bounds[at] : bounds[at + 1]] for at in range(len(names))]


def overlap_extent(n_groups: int, strata: np.ndarray | None = None) -> tuple[int, int]:
    """The pairs that :func:`overlap_pairs` compares, and the groups of its largest stratum."""
    sizes = np.asarray([len(members) for members in _strata_members(n_groups, strata)])
    return int((sizes * (sizes - 1) // 2).sum()), int(sizes.max(initial=0))


def overlap_pairs(
    pair_groups: np.ndarray,
    pair_clones: np.ndarray,
    pair_cells: np.ndarray,
    n_groups: int,
    strata: np.ndarray | None = None,
) -> pd.DataFrame:
    """Compare every pair of groups by the clones they share.

    Args:
        pair_groups: The group of each pair of group and clone, as for
            :func:`group_clone_matrix`: a pair given twice counts the cells of
            both, and a pair of 0 cells counts no clone.
        pair_clones: The clone code of each pair.
        pair_cells: The cells of the clone in the group.
        n_groups: The number of groups.
        strata: Each group's stratum, such as its labels in the columns that
            the clones keep apart; only groups of one stratum are compared.
            None compares every pair.

    Returns:
        One row per pair ``first < second`` of group positions, by ``first``
        and then ``second``: ``first``, ``second``, the indices of
        ``OVERLAP_INDICES``, and ``shared_fraction_1`` and
        ``shared_fraction_2``, the share of the first and the second group's
        cells whose clone the other group holds.

        ``shared`` counts the clones of both groups; ``jaccard`` is
        ``shared / (S1 + S2 - shared)``, ``sorensen`` ``2 shared / (S1 +
        S2)``, ``overlap`` ``shared / min(S1, S2)`` and ``cosine`` ``shared /
        sqrt(S1 S2)``, with ``S1`` and ``S2`` the groups' clones.
        ``morisita_horn`` is ``2 sum(x y) / ((sum(x^2) / X^2 + sum(y^2) / Y^2)
        X Y)`` and ``abundance_cosine`` ``sum(x y) / sqrt(sum(x^2) sum(y^2))``,
        with ``x`` and ``y`` the clone sizes and ``X`` and ``Y`` the cells.

    Raises:
        ValueError: If the pairs are invalid, as :func:`group_clone_matrix`
            checks them.
    """
    cells = group_clone_matrix(pair_groups, pair_clones, pair_cells, n_groups)
    presence = cells.copy()
    presence.data[:] = 1.0
    # Each group's clones, cells and squared clone sizes, from the matrix's
    # entries, which sum repeated pairs and leave out pairs of no cells. Every
    # product is a sum of whole numbers, exact in floating point.
    entry_groups = np.repeat(np.arange(n_groups), np.diff(cells.indptr))
    richness = np.bincount(entry_groups, minlength=n_groups).astype(np.float64)
    totals = np.bincount(entry_groups, weights=cells.data, minlength=n_groups)
    squares = np.bincount(entry_groups, weights=cells.data**2, minlength=n_groups)
    del entry_groups
    # Only groups of one stratum are compared, so the products are computed
    # for each stratum's groups, a block of those of all groups.
    blocks: list[dict[str, np.ndarray]] = []
    for members in _strata_members(n_groups, strata):
        upper, lower = np.triu_indices(len(members), k=1)
        block, block_presence = cells[members], presence[members]
        parts = {"first": members[upper], "second": members[lower]}
        for name, left, right in (
            ("shared", block_presence, block_presence),
            ("dot", block, block),
            ("reached", block, block_presence),
        ):
            dense = np.asarray((left @ right.T).todense())
            parts[name] = dense[upper, lower]
            if name == "reached":
                parts["reached_back"] = dense[lower, upper]
            del dense
        blocks.append(parts)

    def joined(name: str, dtype: Any = np.float64) -> np.ndarray:
        """One value of every pair, each block's taken out as it is joined."""
        return np.concatenate(
            [np.empty(0, dtype=dtype), *(b.pop(name) for b in blocks)]
        )

    first, second = joined("first", np.int64), joined("second", np.int64)
    # The pairs of all strata, by first and then second group.
    order = np.argsort(first * n_groups + second, kind="stable")
    first, second = first[order], second[order]

    def ordered(name: str) -> np.ndarray:
        return joined(name)[order]

    both = ordered("shared")
    s1, s2 = richness[first], richness[second]
    columns = {
        "first": first,
        "second": second,
        "shared": both.astype(np.int64),
        "jaccard": _ratio(both, s1 + s2 - both),
        "sorensen": _ratio(2 * both, s1 + s2),
        "overlap": _ratio(both, np.minimum(s1, s2)),
        "cosine": _ratio(both, np.sqrt(s1 * s2)),
    }
    del both, s1, s2
    dot = ordered("dot")
    n1, n2 = totals[first], totals[second]
    q1, q2 = squares[first], squares[second]
    columns["morisita_horn"] = _ratio(
        2 * dot, (_ratio(q1, n1**2) + _ratio(q2, n2**2)) * n1 * n2
    )
    columns["abundance_cosine"] = _ratio(dot, np.sqrt(q1 * q2))
    del dot, q1, q2
    columns["shared_fraction_1"] = _ratio(ordered("reached"), n1)
    columns["shared_fraction_2"] = _ratio(ordered("reached_back"), n2)
    return pd.DataFrame(columns)


def top_clones(
    pair_groups: np.ndarray,
    pair_clones: np.ndarray,
    pair_cells: np.ndarray,
    n_groups: int,
    top_n: int,
) -> np.ndarray:
    """The union of each group's ``top_n`` clones with the most cells.

    Ties go to the lower clone code, the larger clone overall, so the choice
    does not depend on the order of the cells.

    Returns:
        The chosen clone codes, ascending.
    """
    order = np.lexsort((pair_clones, -np.asarray(pair_cells), pair_groups))
    ordered_groups = np.asarray(pair_groups)[order]
    first = np.searchsorted(ordered_groups, np.arange(n_groups), side="left")
    rank = np.arange(len(order)) - first[ordered_groups]
    return sorted_unique(np.asarray(pair_clones, dtype=np.int64)[order][rank < top_n])


def _chosen_pairs(
    pair_clones: np.ndarray, chosen: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """The pairs of chosen clones, and the position of each one's clone."""
    pair_clones = np.asarray(pair_clones, dtype=np.int64)
    at = np.searchsorted(chosen, pair_clones)
    found = at < len(chosen)
    found[found] = chosen[at[found]] == pair_clones[found]
    return np.flatnonzero(found), at[found]


def tracking_reach(
    pair_groups: np.ndarray,
    pair_clones: np.ndarray,
    chosen: np.ndarray,
    strata: np.ndarray,
    fallback: np.ndarray,
) -> np.ndarray:
    """The strata of groups through which each chosen clone is followed.

    A clone is followed through the groups of every stratum in which it has
    cells, and a clone without cells through the groups of its ``fallback``
    stratum.

    Args:
        pair_groups: The group of each distinct pair of group and clone.
        pair_clones: The clone code of each pair.
        chosen: The clone codes to follow, ascending.
        strata: Each group's stratum, from 0, such as a code of its labels in
            the columns that the clones keep apart.
        fallback: The stratum of each chosen clone without cells, -1 for
            none.

    Returns:
        Whether each chosen clone, a row, is followed through the groups of
        each stratum, a column.
    """
    strata = np.asarray(strata, dtype=np.int64)
    chosen = np.asarray(chosen, dtype=np.int64)
    fallback = np.asarray(fallback, dtype=np.int64)
    reach = np.zeros((len(chosen), int(strata.max(initial=-1)) + 1), dtype=bool)
    pairs, positions = _chosen_pairs(pair_clones, chosen)
    reach[positions, strata[np.asarray(pair_groups)[pairs]]] = True
    lone = np.flatnonzero(~reach.any(axis=1) & (fallback >= 0))
    reach[lone, fallback[lone]] = True
    return reach


def tracking_cells(
    pair_groups: np.ndarray,
    pair_clones: np.ndarray,
    pair_cells: np.ndarray,
    chosen: np.ndarray,
    strata: np.ndarray,
    reach: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The cells of each chosen clone in each group that follows it.

    Args:
        pair_groups: The group of each distinct pair of group and clone.
        pair_clones: The clone code of each pair.
        pair_cells: The cells of the clone in the group.
        chosen: The clone codes to follow, ascending.
        strata: Each group's stratum, from 0.
        reach: The strata of groups through which each chosen clone is
            followed, as :func:`tracking_reach` gives them.

    Returns:
        For each row, by chosen clone and then group, both ascending: the
        position of its clone in ``chosen``, its group, and the clone's cells
        there, 0 included.
    """
    chosen = np.asarray(chosen, dtype=np.int64)
    strata = np.asarray(strata, dtype=np.int64)
    n_groups = len(strata)
    positions, groups = np.nonzero(reach[:, strata])
    pairs, pair_positions = _chosen_pairs(pair_clones, chosen)
    keys = pair_positions * n_groups + np.asarray(pair_groups, dtype=np.int64)[pairs]
    order = np.argsort(keys, kind="stable")
    keys = keys[order]
    wanted = positions * n_groups + groups
    at = np.minimum(np.searchsorted(keys, wanted), max(len(keys) - 1, 0))
    found = (keys[at] == wanted) if len(keys) else np.zeros(len(wanted), dtype=bool)
    cells = np.zeros(len(wanted), dtype=np.int64)
    cells[found] = np.asarray(pair_cells, dtype=np.int64)[pairs[order[at[found]]]]
    return positions.astype(np.int64), groups.astype(np.int64), cells


@dataclass(frozen=True, slots=True)
class CloneOverlap:
    """The clones that groups of cells share.

    The groups are the combinations of the ``group_by`` columns' labels, the
    ``groups`` artifact's labels and the labels that the clones keep apart;
    each table names a group by its labels joined by commas, and
    ``group_keys`` holds its labels.

    Attributes:
        group_sizes: One row per group: ``group``, ``n_cells`` and
            ``n_clones``.
        pairs: One row per pair of groups: ``group_1`` and ``group_2``, the
            indices ``shared``, ``jaccard``, ``sorensen``, ``overlap``,
            ``cosine``, ``morisita_horn`` and ``abundance_cosine``, and
            ``shared_fraction_1`` and ``shared_fraction_2``, the share of each
            group's cells whose clone the other holds.
        group_keys: One row per group, indexed by its name, ``group``, with
            its label in each key column: the ``group_by`` columns, the kind
            of the ``groups`` artifact, then the columns that the clones keep
            apart, under their own names.
        clones: The clone artifact, such as a ``clones`` artifact, or None
            for clones given as labels.
        group_by: The cell metadata columns of the groups, or the key
            columns of the labels given.
        groups: The label artifact of the groups, or None.
        cell_selection: The cells kept, or None for every cell.
        diagnostics: The cells that the summary leaves out, by name:
            ``cellsWithoutClone``, the cells without a clone among those
            kept, ``cellsWithoutGroup``, those with a clone but no group,
            and the ``groups``.
    """

    group_sizes: pd.DataFrame = field(repr=False)
    pairs: pd.DataFrame = field(repr=False)
    group_keys: pd.DataFrame = field(repr=False)
    clones: ArtifactRef | None
    group_by: tuple[str, ...]
    groups: ArtifactRef | None
    cell_selection: ArtifactRef | None
    diagnostics: dict[str, Any]


@dataclass(frozen=True, slots=True)
class CloneTracking:
    """The cells of chosen clones in each group of cells.

    The groups are those of :class:`CloneOverlap`, and ``group_keys`` holds
    their labels, so ``table.join(group_keys, on="group")`` gives each row
    its group's labels.

    Attributes:
        table: One row per chosen clone and group, zeros included: ``clone``,
            ``group`` (its labels joined by commas), ``n_cells`` and
            ``fraction``, the share of the group's cells with a clone.
        group_keys: One row per group, indexed by its name, ``group``, with
            its label in each key column, as :class:`CloneOverlap` holds them.
        clones: The clone artifact, such as a ``clones`` artifact.
        tracked: The chosen clone labels, largest first.
        group_by: The cell metadata columns of the groups.
        groups: The label artifact of the groups, or None.
        cell_selection: The cells kept, or None for every cell.
        diagnostics: The cells that the summary leaves out, by name:
            ``cellsWithoutClone``, the cells without a clone among those
            kept, ``cellsWithoutGroup``, those with a clone but no group,
            and the ``groups``, and ``trackedClones``, the clones tracked.
    """

    table: pd.DataFrame = field(repr=False)
    group_keys: pd.DataFrame = field(repr=False)
    clones: ArtifactRef
    tracked: tuple[str, ...]
    group_by: tuple[str, ...]
    groups: ArtifactRef | None
    cell_selection: ArtifactRef | None
    diagnostics: dict[str, Any]


def group_clone_counts(
    keys: pd.DataFrame, pair_groups: np.ndarray, pair_cells: np.ndarray
) -> pd.DataFrame:
    """One row per group of ``keys``: its name, cells with a clone and clones."""
    n_groups = len(keys)
    return pd.DataFrame(
        {
            "group": keys.index,
            "n_cells": np.bincount(
                pair_groups, weights=pair_cells, minlength=n_groups
            ).astype(np.int64),
            "n_clones": np.bincount(pair_groups, minlength=n_groups),
        }
    )


def compute_overlap(clones: Any, groups: Any, *, strata: Any = None) -> CloneOverlap:
    """Compare groups of cells by the clones they share, without a store.

    The overlap is that of ``ds.clones.overlap``, which compares the groups
    with the same code: for each pair of groups, the incidence indices,
    which count shared clones, and the abundance indices, which weigh them
    by their cells, as scRepertoire's ``clonalOverlap`` and immunarch's
    ``repOverlap`` report them, and the share of each group's cells whose
    clone the other holds. ``strata`` names key columns whose labels keep
    groups apart, so only groups of one stratum are compared: to compare
    clonotypes as ``ds.clones.overlap`` compares them, within each receptor
    type, pass the cells' ``receptor_type`` as the last column of ``groups``
    and ``strata="receptor_type"``.

    Args:
        clones: Each cell's clone label, indexed by cell ID, missing for a
            cell without one, such as the ``clonotype`` column of
            ``compute_clonotypes``.
        groups: A Series of labels, named by its key column, or a DataFrame
            of key columns, matched to the cells by their index.
        strata: A key column of ``groups``, or several, whose labels keep
            groups apart, or None to compare every pair of groups.

    Returns:
        Each group's cells and clones, one row per pair of groups compared,
        and the groups' labels in ``group_keys``.

    Raises:
        TypeError: If an argument has the wrong type.
        ValueError: If no cell has both a clone and a group, fewer than two
            groups hold one, ``strata`` names a column that ``groups`` lacks,
            no two groups share their strata, a column of the groups is
            named twice, an index repeats a cell, or two groups get one name.
    """
    if groups is None:
        raise TypeError("groups must be a pandas Series or DataFrame of labels")
    columns = (strata,) if isinstance(strata, str) else strata
    if columns is not None and (
        not isinstance(columns, tuple | list)
        or not all(isinstance(column, str) for column in columns)
    ):
        raise TypeError("strata must be a key column of groups, several, or None")
    grouped = clone_groups(clones, groups)
    unknown = [column for column in columns or () if column not in grouped.key_columns]
    if unknown:
        raise ValueError(
            f"strata names {unknown}, which are not key columns of groups; they are "
            f"{list(grouped.key_columns)}"
        )
    counted = grouped.groups >= 0
    pair_groups, pair_codes, pair_cells = pair_counts(
        grouped.groups[counted], grouped.clones[counted]
    )
    keys = grouped.keys
    if len(pair_cells) == 0:
        raise ValueError("No cell has both a clone and a group")
    if len(keys) < 2:
        raise ValueError("Overlap needs at least two groups of cells with a clone")
    stratum_codes = (
        np.asarray(keys.groupby(list(columns), sort=True).ngroup(), dtype=np.int64)
        if columns
        else None
    )
    if overlap_extent(len(keys), stratum_codes)[0] == 0:
        raise ValueError(
            f"No two groups share their labels in {list(columns or ())}, so no "
            "pair of groups can be compared"
        )
    pairs = overlap_pairs(
        pair_groups, pair_codes, pair_cells, len(keys), strata=stratum_codes
    )
    names = keys.index.to_numpy(dtype=object)
    pairs.insert(0, "group_1", names[pairs.pop("first").to_numpy()])
    pairs.insert(1, "group_2", names[pairs.pop("second").to_numpy()])
    return CloneOverlap(
        group_sizes=group_clone_counts(keys, pair_groups, pair_cells),
        pairs=pairs,
        group_keys=keys,
        clones=None,
        group_by=grouped.key_columns,
        groups=None,
        cell_selection=None,
        diagnostics=grouped.diagnostics,
    )
