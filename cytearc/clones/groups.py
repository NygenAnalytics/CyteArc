"""The groups of cells that clone summaries count within, and their clones.

A group is a combination of labels, one in each key column, such as a sample
and a cell type. Tables and figures name it by its labels joined by commas,
and a summary's record holds each group's labels apart, in a table of one row
per group indexed by that name, so a key column may take any name, even one
of a table's own columns. The summaries count each clone's cells within each
group, from each cell's group and clone codes. Each key column's labels are
coded in the natural order of their texts, and the combinations that the cells
hold are numbered in the order of those codes, so groups of labels given as
tables (``label_groups``) and of a store's cells number alike. These
functions work on labels and codes and never touch storage.
"""

from collections.abc import Sequence
from typing import Any, NamedTuple

import numpy as np
import pandas as pd

from ..metadata.selection import category_codes
from ..utils.arguments import quoted_value
from ..utils.arrays import unique_rows

__all__ = [
    "CloneGroups",
    "LabelGroups",
    "checked_group_names",
    "clone_codes",
    "clone_groups",
    "combination_keys",
    "group_key_table",
    "group_names",
    "label_combinations",
    "label_groups",
    "pair_counts",
]


def group_names(group_keys: Sequence[dict[str, str]]) -> list[str]:
    """Name each group by its labels joined by commas, or ``"all cells"``.

    Raises:
        ValueError: If two groups get one name, as labels that hold a comma
            can give them.
    """
    names = [", ".join(key.values()) if key else "all cells" for key in group_keys]
    first: dict[str, dict[str, str]] = {}
    for key, name in zip(group_keys, names, strict=True):
        if name in first and first[name] != key:
            raise ValueError(
                f"The groups {first[name]} and {key} are both named {quoted_value(name)}; "
                "remove the commas from their labels"
            )
        first.setdefault(name, key)
    return names


def group_key_table(
    key_columns: Sequence[str],
    group_keys: Sequence[dict[str, str]],
    *,
    index: str = "group",
) -> pd.DataFrame:
    """One row per group, indexed by its name, with its label in each key column.

    The index, named ``index``, holds each group's name as
    :func:`group_names` gives it, the name that the tables of grouped
    results hold in their own column of that name, and the columns are the
    key columns under their own names, whatever those are, so
    ``table.join(keys, on="group")`` gives each row of such a table its
    group's labels; pandas asks for an ``rsuffix`` when a key column shares
    a name with a column of the table.

    Raises:
        ValueError: If two groups get one name, as :func:`group_names` names
            them.
    """
    return pd.DataFrame(
        {column: [key[column] for key in group_keys] for column in key_columns},
        index=pd.Index(group_names(group_keys), name=index),
    )


def label_combinations(
    codes: Sequence[np.ndarray],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Number the combinations of labels that cells hold, one code per key column.

    Args:
        codes: Each cell's code in each key column, -1 without a label.

    Returns:
        Whether each cell has a label in every column; the distinct
        combinations of codes, in lexicographic order; and each labeled
        cell's combination.
    """
    stacked = np.column_stack(codes)
    keep = (stacked >= 0).all(axis=1)
    combinations, group_codes = unique_rows(stacked[keep])
    return keep, combinations, group_codes


def combination_keys(
    key_columns: Sequence[str], names: Sequence[list[str]], combinations: np.ndarray
) -> list[dict[str, str]]:
    """Each combination's label in each key column, from each column's names of its codes."""
    return [
        {
            column: column_names[code]
            for column, column_names, code in zip(key_columns, names, row, strict=True)
        }
        for row in combinations.tolist()
    ]


class LabelGroups(NamedTuple):
    """Each cell's group among the combinations of its labels.

    Attributes:
        key_columns: The columns of the groups' labels.
        keys: Each group's label in each key column.
        codes: Each cell's group, a position in ``keys``, -1 for none.
        n_without_group: The member cells without a label in some column.
    """

    key_columns: tuple[str, ...]
    keys: list[dict[str, str]]
    codes: np.ndarray
    n_without_group: int


def _label_frame(labels: Any, what: str) -> pd.DataFrame | None:
    """The labels as a table of key columns, refusing other values."""
    if labels is None:
        return None
    if isinstance(labels, pd.Series):
        if not isinstance(labels.name, str) or not labels.name:
            raise ValueError(
                f"{what} needs a name for its labels, the key column of the "
                "groups; name the Series, such as labels.rename('donor')"
            )
        labels = labels.to_frame()
    if not isinstance(labels, pd.DataFrame):
        raise TypeError(
            f"{what} must be a pandas Series or DataFrame of labels, or None"
        )
    names = list(labels.columns)
    if not all(isinstance(name, str) and name for name in names):
        raise TypeError(f"The columns of {what} must be named by text")
    if len(set(names)) != len(names):
        raise ValueError(f"{what} names a column twice")
    if not labels.index.is_unique:
        raise ValueError(
            f"The index of {what} repeats a cell, so its labels cannot be "
            "matched to the cells"
        )
    return labels


def label_groups(
    labels: Any, index: pd.Index, members: np.ndarray, *, what: str = "groups"
) -> LabelGroups:
    """Group member cells by their labels, as a store's cells are grouped.

    The labels are matched to the cells by their index. Each column's labels
    of the member cells are coded in the natural order of their texts, and
    the combinations that they hold are the groups, in the order of those
    codes; a member cell without a label in some column, missing or blank,
    is in no group. Without labels, every member cell is in one group without
    labels.

    Args:
        labels: A Series of labels, named by its key column, a DataFrame of
            key columns, or None.
        index: The cells, by ID.
        members: The cells that may join a group, as a mask aligned to
            ``index``.
        what: The argument that holds the labels, named in errors.

    Returns:
        The groups' key columns and labels, each cell's group and the member
        cells without a group.

    Raises:
        TypeError: If ``labels`` is not a Series, a DataFrame or None, or a
            column is not named by text.
        ValueError: If a Series has no name, a column is named twice, the
            labels' index repeats a cell, or two groups get one name.
    """
    frame = _label_frame(labels, what)
    members = np.asarray(members, dtype=bool)
    codes = np.full(len(members), -1, dtype=np.int64)
    if frame is None or not len(frame.columns):
        codes[members] = 0
        return LabelGroups((), [{}] if members.any() else [], codes, 0)
    aligned = frame.reindex(index)
    coded = [
        category_codes(
            column.array[members]
            if isinstance(column.dtype, pd.CategoricalDtype)
            else column.to_numpy(dtype=object)[members]
        )
        for _name, column in aligned.items()
    ]
    keep, combinations, group_codes = label_combinations([code for code, _ in coded])
    key_columns = tuple(frame.columns)
    keys = combination_keys(key_columns, [names for _, names in coded], combinations)
    group_names(keys)
    codes[np.flatnonzero(members)[keep]] = group_codes
    return LabelGroups(key_columns, keys, codes, int(np.count_nonzero(~keep)))


class CloneGroups(NamedTuple):
    """Each cell's clone and group, from labels given as tables.

    Attributes:
        keys: One row per group, indexed by its name, with its label in each
            key column, as :func:`group_key_table` gives it.
        key_columns: The key columns of the groups.
        cells: The cells, by ID.
        clones: Each cell's clone, a position in ``clone_names``, -1 for none.
        clone_names: Each clone's label, in the natural order of the labels.
        groups: Each cell's group, a position in ``keys``, -1 for none.
        diagnostics: The cells that a summary leaves out: ``cellsWithoutClone``,
            ``cellsWithoutGroup``, those with a clone but no group, and the
            ``groups``.
    """

    keys: pd.DataFrame
    key_columns: tuple[str, ...]
    cells: pd.Index
    clones: np.ndarray
    clone_names: np.ndarray
    groups: np.ndarray
    diagnostics: dict[str, int]


def clone_codes(
    clones: Any, index: pd.Index | None = None, *, what: str = "clones"
) -> tuple[np.ndarray, list[str]]:
    """Code each cell's clone in the natural order of the clones' labels.

    Args:
        clones: Each cell's clone label, a Series indexed by cell ID, missing
            for a cell without one.
        index: The cells to code, matched to ``clones`` by ID, or None for
            the cells of ``clones``.
        what: The argument that holds the labels, named in errors.

    Returns:
        Each cell's code, -1 for none, and the labels in the order of their
        codes.

    Raises:
        TypeError: If ``clones`` is not a pandas Series.
        ValueError: If its index repeats a cell.
    """
    if not isinstance(clones, pd.Series):
        raise TypeError(
            f"{what} must be a pandas Series of each cell's clone label, indexed "
            "by cell ID, such as compute_clonotypes(...).cells['clonotype']"
        )
    if not clones.index.is_unique:
        raise ValueError(
            f"The index of {what} repeats a cell, so each cell cannot have one clone"
        )
    aligned = clones if index is None else clones.reindex(index)
    return category_codes(
        aligned.array
        if isinstance(aligned.dtype, pd.CategoricalDtype)
        else aligned.to_numpy(dtype=object)
    )


def clone_groups(clones: Any, groups: Any = None) -> CloneGroups:
    """Group the cells with a clone by their labels, as a store's clones are grouped.

    Each cell's clone is coded in the natural order of the clones' labels,
    and the cells with a clone are grouped by :func:`label_groups`.

    Args:
        clones: Each cell's clone label, indexed by cell ID, missing for a
            cell without one, such as the ``clonotype`` column of
            ``compute_clonotypes``.
        groups: A Series of labels, named by its key column, a DataFrame of
            key columns, or None for one group of every cell with a clone;
            matched to the cells by their index.

    Raises:
        TypeError: If ``clones`` is not a pandas Series, or ``groups`` not a
            Series, a DataFrame or None.
        ValueError: If the index of ``clones`` or ``groups`` repeats a cell, a
            Series of groups has no name, a column is named twice, or two
            groups get one name.
    """
    codes, names = clone_codes(clones)
    with_clone = codes >= 0
    grouped = label_groups(groups, clones.index, with_clone)
    return CloneGroups(
        keys=group_key_table(grouped.key_columns, grouped.keys),
        key_columns=grouped.key_columns,
        cells=clones.index,
        clones=codes,
        clone_names=np.asarray(names, dtype=object),
        groups=grouped.codes,
        diagnostics={
            "cellsWithoutClone": int(np.count_nonzero(~with_clone)),
            "cellsWithoutGroup": grouped.n_without_group,
            "groups": len(grouped.keys),
        },
    )


def checked_group_names(names: Sequence[str], n_groups: int | None = None) -> pd.Index:
    """The groups' names as an index, one text name for each group.

    The table builders of the summaries take the groups' names, so a frame
    of names and labels, whose rows pandas would turn into tuples, is
    refused rather than named row by row.

    Args:
        names: Each group's name, in the order of the groups.
        n_groups: The number of groups, or None when ``names`` sets it.

    Raises:
        ValueError: If ``names`` is not one text name for each group, names
            two groups alike, or names another number of groups than
            ``n_groups``.
    """
    if isinstance(names, pd.DataFrame | np.ndarray) and np.ndim(names) != 1:
        raise ValueError("names must hold one text name for each group")
    named = pd.Index(names)
    if (
        isinstance(named, pd.MultiIndex)
        or named.hasnans
        or (len(named) and pd.api.types.infer_dtype(named, skipna=False) != "string")
    ):
        raise ValueError("names must hold one text name for each group")
    if n_groups is not None and len(named) != n_groups:
        raise ValueError(
            f"names must name each of the {n_groups} groups, not {len(named)}"
        )
    if named.has_duplicates:
        repeated = named[named.duplicated()][0]
        raise ValueError(
            f"names must name each group once; {quoted_value(repeated)} names two"
        )
    return named


def pair_counts(
    groups: np.ndarray, clones: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Count the cells of each distinct pair of group and clone.

    Args:
        groups: Each cell's group code, from 0.
        clones: Each cell's clone code, from 0.

    Returns:
        The group, the clone code and the cells of each distinct pair, sorted
        by group and clone code.
    """
    groups = np.asarray(groups, dtype=np.int64)
    clones = np.asarray(clones, dtype=np.int64)
    n_codes = int(clones.max()) + 1 if len(clones) else 1
    # Sorting and comparing neighbors counts each pair, as np.unique does,
    # without hashing many distinct pairs.
    ordered = np.sort(groups * n_codes + clones)
    starts = np.flatnonzero(np.diff(ordered, prepend=-1) != 0)
    pairs = ordered[starts]
    cells = np.diff(starts, append=len(ordered)).astype(np.int64)
    return pairs // n_codes, pairs % n_codes, cells


def pair_count_bytes(n_cells: int, n_pairs: int) -> int:
    """Return the most bytes that :func:`pair_counts` holds beside its inputs, for ``n_cells`` cells and at most ``n_pairs`` pairs.

    Sorting the cells' pairs holds three int64 values a cell at once: the
    sorted values, those values beside a leading -1, and their differences.
    Making each pair's group, clone and cells holds the sorted values beside
    40 bytes a pair, of which the 24 bytes of the three results stay.
    """
    return int(max(24 * n_cells, 8 * n_cells + 40 * n_pairs))
