"""Clonal expansion: how many cells each clone holds within a group.

A clone that holds more than one cell has expanded: its founding cell
divided. Expansion is measured within groups of cells, such as samples, since
a clone large in one sample may be small in another. A cell's clone size in
its group places it in an expansion category, either by bounds on the number
of cells, as scirpy's ``clonal_expansion`` does with ``breakpoints``, or by
bounds on the clone's frequency, its share of the group's cells with a clone,
as scRepertoire's ``clonalHomeostasis`` does. The clonal space of a group is
the share of its cells in each category, and the share of its cells held by
its clones ranked into windows by size, such as the ten largest, as
scRepertoire's ``clonalProportion`` reports.

These functions work on clone and group codes and never touch storage.
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from itertools import pairwise
from numbers import Integral, Real
from typing import Any

import numpy as np
import pandas as pd

from ..storage.refs import ArtifactRef
from .groups import checked_group_names, clone_groups

__all__ = [
    "DEFAULT_BREAKPOINTS",
    "DEFAULT_FREQUENCY_BREAKPOINTS",
    "DEFAULT_RANK_SPLITS",
    "ClonalExpansion",
    "breakpoint_labels",
    "checked_bounds",
    "compute_expansion",
    "expansion_bounds",
    "expansion_categories",
    "expansion_tables",
    "frequency_labels",
    "group_clone_sizes",
    "rank_window_labels",
    "rank_windows",
]

#: The default bounds of the expansion categories in cells: clones of 1, 2,
#: 3 to 5, 6 to 20, 21 to 100, and more than 100 cells.
DEFAULT_BREAKPOINTS = (1, 2, 5, 20, 100)
#: The bounds of scRepertoire's frequency categories, which it names Rare,
#: Small, Medium, Large and Hyperexpanded.
DEFAULT_FREQUENCY_BREAKPOINTS = (0.0001, 0.001, 0.01, 0.1, 1.0)
#: The rank windows of scRepertoire's ``clonalProportion``: the 10 largest
#: clones, 11 to 100, 101 to 1000, 1001 to 10000, 10001 to 30000, and 30001
#: to 100000, and here also the rest.
DEFAULT_RANK_SPLITS = (10, 100, 1_000, 10_000, 30_000, 100_000)
# The largest whole bound, which int64 codes hold.
_LARGEST_INT64 = int(np.iinfo(np.int64).max)


def checked_bounds(values: Any, name: str, *, whole: bool) -> tuple[Any, ...]:
    """Return positive, strictly increasing bounds as ints or floats.

    A sequence or a one-dimensional array of Python or NumPy numbers is
    accepted. Whole bounds are at most ``2**63 - 1``, the largest int64.

    Raises:
        TypeError: If ``values`` is not a sequence of numbers, or of whole
            numbers when ``whole``.
        ValueError: If it is empty, not positive and strictly increasing, or
            beyond the range of its type.
    """
    kind = Integral if whole else Real
    if isinstance(values, np.ndarray) and values.ndim == 1:
        values = values.tolist()
    if isinstance(values, str | bytes) or not isinstance(values, Sequence):
        raise TypeError(f"{name} must be a sequence of numbers")
    if any(isinstance(value, bool) or not isinstance(value, kind) for value in values):
        raise TypeError(f"{name} must hold {'whole numbers' if whole else 'numbers'}")
    try:
        bounds = tuple(int(value) if whole else float(value) for value in values)
    except OverflowError:
        raise ValueError(f"{name} must be positive and finite") from None
    if not bounds:
        raise ValueError(f"{name} must hold at least one bound")
    # Whole numbers are finite, however large.
    finite = whole or all(math.isfinite(bound) for bound in bounds)
    if not finite or bounds[0] <= 0:
        raise ValueError(f"{name} must be positive and finite")
    if any(later <= earlier for earlier, later in pairwise(bounds)):
        raise ValueError(f"{name} must be strictly increasing")
    if whole and bounds[-1] > _LARGEST_INT64:
        raise ValueError(f"{name} must be at most {_LARGEST_INT64}")
    return bounds


def _whole_ranges(bounds: tuple[int, ...]) -> list[str]:
    """Name the ranges of whole numbers that end at each bound."""
    labels = []
    lower = 1
    for upper in bounds:
        labels.append(str(upper) if upper == lower else f"{lower} to {upper}")
        lower = upper + 1
    return labels


def breakpoint_labels(breakpoints: Sequence[int]) -> tuple[str, ...]:
    """Name the categories that bounds in cells make, such as ``"3 to 5 cells"``.

    A category holds the clones with at most its bound of cells and more than
    the bound before it; the last, ``"more than"`` the last bound, holds the
    larger ones. Every name starts with a number but the last and none is a
    bare number, so the names sort in this order naturally, as plots and
    groupings order labels.
    """
    bounds = checked_bounds(breakpoints, "breakpoints", whole=True)
    return (
        *(
            f"{name} {'cell' if name == '1' else 'cells'}"
            for name in _whole_ranges(bounds)
        ),
        f"more than {bounds[-1]} {'cell' if bounds[-1] == 1 else 'cells'}",
    )


def frequency_labels(frequency_breakpoints: Sequence[float]) -> tuple[str, ...]:
    """Name the categories that frequency bounds make, such as ``"0.001 to 0.01"``.

    A category holds the clones whose frequency is at most its bound and more
    than the bound before it, as scRepertoire's bins ``(lower, upper]`` do;
    the first starts at 0. The last bound must be 1, so every clone has a
    category.
    """
    bounds = checked_bounds(frequency_breakpoints, "frequency_breakpoints", whole=False)
    if bounds[-1] != 1.0:
        raise ValueError("The last of frequency_breakpoints must be 1")
    lowers = (0.0, *bounds[:-1])
    digits = _distinguishing_digits(bounds)
    return tuple(
        f"{lower:.{digits}g} to {upper:.{digits}g}"
        for lower, upper in zip(lowers, bounds, strict=True)
    )


def _distinguishing_digits(bounds: tuple[float, ...]) -> int:
    """The significant digits, at least 6, that print distinct bounds apart.

    Six is the ``g`` format's default; 17 tell any two distinct floats apart.
    """
    for digits in range(6, 17):
        if len({f"{bound:.{digits}g}" for bound in bounds}) == len(bounds):
            return digits
    return 17


def rank_window_labels(splits: Sequence[int]) -> tuple[str, ...]:
    """Name the rank windows that splits make, such as ``"11 to 100"``."""
    bounds = checked_bounds(splits, "splits", whole=True)
    return (*_whole_ranges(bounds), f"after {bounds[-1]}")


def _pair_codes(clones: np.ndarray, groups: np.ndarray) -> np.ndarray:
    """Number each counted cell's pair of group and clone, densely."""
    pairs = groups * (int(clones.max()) + 1) + clones
    codes, _uniques = pd.factorize(pairs)
    return np.asarray(codes, dtype=np.int64)


def group_clone_sizes(
    clones: np.ndarray, groups: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Count the cells of each cell's clone within the cell's group.

    Args:
        clones: Each cell's clone code, -1 without one.
        groups: Each cell's group code, -1 without one.

    Returns:
        Each cell's clone size in its group, 0 for a cell without a clone or
        a group, and its clone frequency, the size as a share of the group's
        cells with a clone, NaN for those cells.
    """
    clones = np.asarray(clones, dtype=np.int64)
    groups = np.asarray(groups, dtype=np.int64)
    if clones.shape != groups.shape or clones.ndim != 1:
        raise ValueError("clones and groups must be aligned one-dimensional codes")
    counted = (clones >= 0) & (groups >= 0)
    sizes = np.zeros(len(clones), dtype=np.int64)
    frequencies = np.full(len(clones), np.nan, dtype=np.float64)
    if counted.any():
        codes = _pair_codes(clones[counted], groups[counted])
        sizes[counted] = np.bincount(codes)[codes]
        totals = np.bincount(groups[counted])
        frequencies[counted] = sizes[counted] / totals[groups[counted]]
    return sizes, frequencies


def expansion_categories(
    sizes: np.ndarray,
    frequencies: np.ndarray,
    *,
    breakpoints: Sequence[int] | None = None,
    frequency_breakpoints: Sequence[float] | None = None,
) -> tuple[np.ndarray, tuple[str, ...]]:
    """Place each cell in an expansion category.

    Exactly one of ``breakpoints``, bounds in cells, and
    ``frequency_breakpoints``, bounds on the clone frequency, sets the
    categories. A cell's category is the first whose bound its clone does not
    exceed.

    Args:
        sizes: Each cell's clone size in its group, 0 without a clone.
        frequencies: Each cell's clone frequency in its group.
        breakpoints: Bounds in cells.
        frequency_breakpoints: Bounds on the frequency, the last 1.

    Returns:
        Each cell's category, a position in the names, -1 for a cell without
        a clone, and the names of the categories, smallest first.

    Raises:
        ValueError: If both or neither bounds are given, or they are invalid.
    """
    if (breakpoints is None) == (frequency_breakpoints is None):
        raise ValueError("Pass exactly one of breakpoints and frequency_breakpoints")
    sizes = np.asarray(sizes, dtype=np.int64)
    counted = sizes > 0
    categories = np.full(len(sizes), -1, dtype=np.int64)
    if breakpoints is not None:
        labels = breakpoint_labels(breakpoints)
        bounds: np.ndarray = np.asarray(breakpoints, dtype=np.int64)
        measured = sizes[counted]
    else:
        assert frequency_breakpoints is not None
        labels = frequency_labels(frequency_breakpoints)
        bounds = np.asarray(frequency_breakpoints, dtype=np.float64)
        measured = np.asarray(frequencies, dtype=np.float64)[counted]
    # side="left" finds the first bound that the value does not exceed, so a
    # category holds the values in (previous bound, its bound].
    categories[counted] = np.searchsorted(bounds, measured, side="left")
    return categories, labels


def rank_windows(
    clones: np.ndarray,
    groups: np.ndarray,
    n_groups: int,
    splits: Sequence[int],
) -> np.ndarray:
    """Count the cells that each group's clones hold, by rank window.

    Within a group, its clones are ranked by their cells in the group,
    largest first. The first window holds the cells of the clones ranked 1 to
    ``splits[0]``, and the last those ranked after ``splits[-1]``. Ties do not
    change the counts, since tied clones hold the same cells.

    Args:
        clones: Each cell's clone code, -1 without one.
        groups: Each cell's group code, -1 without one.
        n_groups: The number of groups.
        splits: The last rank of each window but the last.

    Returns:
        The cells of each group, one row per group, in each window, one
        column per window.
    """
    bounds = np.asarray(checked_bounds(splits, "splits", whole=True), dtype=np.int64)
    clones = np.asarray(clones, dtype=np.int64)
    groups = np.asarray(groups, dtype=np.int64)
    windows = np.zeros((n_groups, len(bounds) + 1), dtype=np.int64)
    counted = (clones >= 0) & (groups >= 0)
    if not counted.any():
        return windows
    codes = _pair_codes(clones[counted], groups[counted])
    cells = np.bincount(codes)
    pair_group = np.empty(len(cells), dtype=np.int64)
    pair_group[codes] = groups[counted]
    # Within each group, the largest clones first.
    order = np.lexsort((-cells, pair_group))
    ordered_groups = pair_group[order]
    first = np.searchsorted(ordered_groups, np.arange(n_groups), side="left")
    rank = np.arange(len(order)) - first[ordered_groups] + 1
    window = np.searchsorted(bounds, rank, side="left")
    np.add.at(windows, (ordered_groups, window), cells[order])
    return windows


@dataclass(frozen=True, slots=True)
class ClonalExpansion:
    """The clonal expansion of a set of cells, from a ``clonal_expansion`` artifact.

    The groups are the combinations of the labels of the ``group_by``
    columns, of the ``groups`` artifact and of the labels that the clones
    keep apart, such as receptor types. Each table names a group in
    ``group``, its labels joined by commas, and ``group_keys`` holds its
    labels, so ``categories.join(group_keys, on="group")`` gives each row its
    group's labels.

    Attributes:
        cells: One row per cell, indexed by cell ``ids``: ``clone``,
            ``category`` (its expansion category, NA without a clone or a
            group), ``group`` (the group's name, NA without one),
            ``group_clone_size`` (the cells of its clone in its group, 0
            without one) and ``group_clone_frequency`` (their share of the
            group's cells with a clone, NaN without one). The labels are
            categoricals, and ``category`` is ordered, smallest first.
        categories: One row per group and category, every category of every
            group: ``group``, ``category``, ``n_cells``, ``n_clones``, and
            ``fraction``, the share of the group's cells with a clone that
            the category holds.
        rank_windows: One row per group and rank window: ``group``,
            ``window``, ``n_cells``, the cells that the group's clones ranked
            in the window hold, and their ``fraction`` of the group's cells.
        group_keys: One row per group, indexed by its name, ``group``, with
            its label in each key column: the ``group_by`` columns, the kind
            of the ``groups`` artifact, then the columns that the clones keep
            apart, under their own names.
        clones: The clone artifact, such as a ``clones`` artifact, or None
            for clones given as labels.
        labels: The categories, smallest clones first.
        breakpoints: The bounds in cells, or None with frequency bounds.
        frequency_breakpoints: The frequency bounds, or None with bounds in
            cells.
        splits: The last rank of each window but the last.
        group_by: The cell metadata columns of the groups, or the key
            columns of the labels given.
        groups: The label artifact of the groups, or None.
        cell_selection: The cells measured, which the artifact labels: the
            selection given, or the clones' cells; None for clones given as
            labels.
        diagnostics: The cells that the expansion leaves out, by name, as
            the artifact saved them: ``cellsWithoutClone``, the measured
            cells without a clone, ``cellsWithoutGroup``, those with a clone
            but no group, and the ``groups``.
    """

    cells: pd.DataFrame = field(repr=False)
    categories: pd.DataFrame = field(repr=False)
    rank_windows: pd.DataFrame = field(repr=False)
    group_keys: pd.DataFrame = field(repr=False)
    clones: ArtifactRef | None
    labels: tuple[str, ...]
    breakpoints: tuple[int, ...] | None
    frequency_breakpoints: tuple[float, ...] | None
    splits: tuple[int, ...]
    group_by: tuple[str, ...]
    groups: ArtifactRef | None
    cell_selection: ArtifactRef | None
    diagnostics: dict[str, Any]


def _shares(counts: np.ndarray) -> np.ndarray:
    """Divide each row by its total, NaN for a row without counts."""
    totals = counts.sum(axis=1, keepdims=True)
    shares = np.full(counts.shape, np.nan, dtype=np.float64)
    np.divide(counts, totals, out=shares, where=totals > 0)
    return shares


def expansion_tables(
    cell_ids: np.ndarray,
    *,
    categories: np.ndarray,
    labels: Sequence[str],
    clones: np.ndarray,
    clone_ids: np.ndarray,
    groups: np.ndarray,
    group_names: Sequence[str],
    sizes: np.ndarray,
    frequencies: np.ndarray,
    splits: Sequence[int],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return the tables of cells, categories and rank windows.

    The tables name each group in ``group``; its labels stay out of them,
    so a key column may take any name.

    Args:
        cell_ids: The ``ids`` of the cells.
        categories: Each cell's category, a position in ``labels``, -1 without
            one.
        labels: The names of the categories.
        clones: Each cell's clone code, -1 without one.
        clone_ids: The label of each clone code.
        groups: Each cell's group, a position in ``group_names``, -1 without
            one.
        group_names: Each group's name, its labels joined by commas.
        sizes: Each cell's clone size in its group.
        frequencies: Each cell's clone frequency in its group.
        splits: The last rank of each window but the last.

    Raises:
        ValueError: If ``group_names`` does not hold one text name for each
            group or names two groups alike.
    """
    categories = np.asarray(categories, dtype=np.int64)
    groups = np.asarray(groups, dtype=np.int64)
    clones = np.asarray(clones, dtype=np.int64)
    names = np.asarray(list(labels), dtype=object)
    group_labels = checked_group_names(group_names).to_numpy(dtype=object)
    n_groups, n_categories = len(group_labels), len(names)
    counted = categories >= 0
    # Each cell's labels are categories coded by the stored codes, so the
    # table holds no text per cell.
    cell_columns: dict[str, Any] = {
        "clone": pd.Categorical.from_codes(
            np.where(clones >= 0, clones, -1),
            categories=pd.Index(np.asarray(clone_ids, dtype=object)),
        ),
        "category": pd.Categorical.from_codes(
            categories, categories=pd.Index(names), ordered=True
        ),
        "group": pd.Categorical.from_codes(groups, categories=pd.Index(group_labels)),
    }
    cell_columns["group_clone_size"] = np.asarray(sizes, dtype=np.int64)
    cell_columns["group_clone_frequency"] = np.asarray(frequencies, dtype=np.float64)
    cells = pd.DataFrame(cell_columns, index=pd.Index(np.asarray(cell_ids), name="ids"))

    cell_counts = np.zeros((n_groups, n_categories), dtype=np.int64)
    np.add.at(cell_counts, (groups[counted], categories[counted]), 1)
    # A clone has one size in a group, so one category there: each pair of
    # group and clone counts once, in the category of its first cell.
    clone_counts = np.zeros((n_groups, n_categories), dtype=np.int64)
    if counted.any():
        pair_keys = groups[counted] * (int(clones.max()) + 1) + clones[counted]
        _pairs, first = np.unique(pair_keys, return_index=True)
        np.add.at(clone_counts, (groups[counted][first], categories[counted][first]), 1)
    table = pd.DataFrame(
        {
            "group": pd.array(np.repeat(group_labels, n_categories), dtype="string"),
            "category": pd.array(np.tile(names, n_groups), dtype="string"),
            "n_cells": cell_counts.reshape(-1),
            "n_clones": clone_counts.reshape(-1),
            "fraction": _shares(cell_counts).reshape(-1),
        }
    )
    windows = rank_windows(clones, np.where(counted, groups, -1), n_groups, splits)
    window_names = np.asarray(rank_window_labels(splits), dtype=object)
    ranks = pd.DataFrame(
        {
            "group": pd.array(
                np.repeat(group_labels, len(window_names)), dtype="string"
            ),
            "window": pd.array(np.tile(window_names, n_groups), dtype="string"),
            "n_cells": windows.reshape(-1),
            "fraction": _shares(windows).reshape(-1),
        }
    )
    return cells, table, ranks


def expansion_bounds(
    breakpoints: Any, frequency_breakpoints: Any
) -> tuple[tuple[int, ...] | None, tuple[float, ...] | None]:
    """Check the bounds of the expansion categories, in cells or as frequencies.

    Without either, the bounds are ``DEFAULT_BREAKPOINTS`` in cells.

    Returns:
        The bounds in cells, or None, and the frequency bounds, or None.

    Raises:
        ValueError: If both are given, or the bounds are invalid.
    """
    if breakpoints is not None and frequency_breakpoints is not None:
        raise ValueError("Pass breakpoints or frequency_breakpoints, not both")
    if frequency_breakpoints is None:
        counts = checked_bounds(
            DEFAULT_BREAKPOINTS if breakpoints is None else breakpoints,
            "breakpoints",
            whole=True,
        )
        return counts, None
    frequencies = checked_bounds(
        frequency_breakpoints, "frequency_breakpoints", whole=False
    )
    # Naming the bins checks that the last bound is 1.
    frequency_labels(frequencies)
    return None, frequencies


def compute_expansion(
    clones: Any,
    groups: Any = None,
    *,
    breakpoints: Sequence[int] | None = None,
    frequency_breakpoints: Sequence[float] | None = None,
    splits: Sequence[int] = DEFAULT_RANK_SPLITS,
) -> ClonalExpansion:
    """Place each cell in an expansion category by its clone's size in its group, without a store.

    The expansion is that of ``ds.clones.expansion`` and
    ``ds.clones.load_expansion``, which measure it with the same code: a
    clone's size counts its cells within each group of ``groups``, or in
    every cell without groups; ``breakpoints`` sort the cells by their
    clone's size, as scirpy's ``clonal_expansion`` does, and
    ``frequency_breakpoints`` by its share of the group's cells with a
    clone, as scRepertoire's ``clonalHomeostasis`` does; and each group's
    clones, ranked by their cells, count the cells of each window of ranks,
    as scRepertoire's ``clonalProportion`` does. Cells without a clone or a
    group are counted in no group. To measure clonotypes as
    ``ds.clones.expansion`` measures them, within each receptor type, pass
    the cells' ``receptor_type`` as the last column of ``groups``.

    Args:
        clones: Each cell's clone label, indexed by cell ID, missing for a
            cell without one, such as the ``clonotype`` column of
            ``compute_clonotypes``.
        groups: A Series of labels, named by its key column, or a DataFrame
            of key columns, matched to the cells by their index; None for one
            group of every cell with a clone.
        breakpoints: Strictly increasing bounds in cells, or None.
        frequency_breakpoints: Strictly increasing frequency bounds, the last
            1, or None. Pass at most one of the two bounds; without either,
            ``breakpoints`` are ``(1, 2, 5, 20, 100)``.
        splits: The last rank of each window but the last, strictly
            increasing.

    Returns:
        The clonal expansion, with one row per cell, one per group and
        category, and one per group and rank window, each naming its group,
        and the groups' labels in ``group_keys``.

    Raises:
        TypeError: If an argument has the wrong type.
        ValueError: If both bounds are given, the bounds or splits are
            invalid, no cell has both a clone and a group, a column of the
            groups is named twice, an index repeats a cell, or two groups get
            one name.
    """
    counts, frequencies = expansion_bounds(breakpoints, frequency_breakpoints)
    bounds = checked_bounds(splits, "splits", whole=True)
    grouped = clone_groups(clones, groups)
    if not len(grouped.keys):
        raise ValueError("No cell has both a clone and a group")
    sizes, clone_frequencies = group_clone_sizes(grouped.clones, grouped.groups)
    categories, labels = expansion_categories(
        sizes,
        clone_frequencies,
        breakpoints=counts,
        frequency_breakpoints=frequencies,
    )
    cells, table, ranks = expansion_tables(
        grouped.cells.to_numpy(),
        categories=categories,
        labels=labels,
        clones=grouped.clones,
        clone_ids=grouped.clone_names,
        groups=grouped.groups,
        group_names=grouped.keys.index.tolist(),
        sizes=sizes,
        frequencies=clone_frequencies,
        splits=bounds,
    )
    return ClonalExpansion(
        cells=cells,
        categories=table,
        rank_windows=ranks,
        group_keys=grouped.keys,
        clones=None,
        labels=tuple(labels),
        breakpoints=counts,
        frequency_breakpoints=frequencies,
        splits=bounds,
        group_by=grouped.key_columns,
        groups=None,
        cell_selection=None,
        diagnostics=grouped.diagnostics,
    )
