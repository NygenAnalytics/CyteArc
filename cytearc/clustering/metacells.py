"""Metacells: groups of a few dozen similar cells, whose summed counts average out the noise of single cells.

A fine Leiden clustering gives such groups, but the resolution that gives a
group size depends on the number of cells and on the graph. The search here
finds the resolution from the size that the caller asks for.
"""

from dataclasses import dataclass
from math import exp, log

import numpy as np
from scipy.sparse import sparray, spmatrix
from scipy.sparse.csgraph import connected_components

from ..utils.logging import logger
from ..utils.shutdown import shutdown_checkpoint
from .leiden import leiden_membership

__all__ = ["Metacells", "find_metacells", "metacell_fineness"]

# The search stops at groups within this share of the size asked for.
_TOLERANCE = 0.05
_MAX_CLUSTERINGS = 12
# Group sizes that modularity gives a graph of nearest neighbors: one in
# _CELLS_PER_UNIT of the cells at resolution 1, falling as a power of the
# resolution. They only start the search and set its first steps.
_CELLS_PER_UNIT = 9.0
_SIZE_POWER = 0.8


@dataclass(frozen=True, slots=True, eq=False)
class Metacells:
    """Groups of similar cells, and the clustering that gave them.

    Attributes:
        labels: The group of each cell, numbered from 1.
        resolution: The Leiden resolution that gave the groups.
        sizes: The number of cells of each group.
    """

    labels: np.ndarray
    resolution: float
    sizes: np.ndarray

    @property
    def medianCells(self) -> float:
        """The median number of cells of a group."""
        return float(np.median(self.sizes))


def metacell_fineness(
    median_cells: float,
    n_metacells: int,
    *,
    cells_per_metacell: float,
    max_metacells: float,
) -> float:
    """How many times finer groups are than asked for.

    It is 1 for groups of the size asked for, and where the limit on their
    number is what sets their size, for as many groups as the limit.
    """
    return max(cells_per_metacell / median_cells, n_metacells / max_metacells)


def find_metacells(
    graph: spmatrix | sparray,
    *,
    cells_per_metacell: int,
    max_metacells: int,
    random_seed: int,
    nthreads: int,
) -> Metacells:
    """Cluster a cell graph into groups of about ``cells_per_metacell`` cells.

    Leiden clusterings at a few resolutions narrow down the one whose groups
    have a median of ``cells_per_metacell`` cells. Where that takes more than
    ``max_metacells`` groups, the groups grow until their number is just below
    the limit.

    Args:
        graph: Weighted cell graph, as ``leiden_membership`` takes it.
        cells_per_metacell: The median number of cells to aim for.
        max_metacells: The most groups to return.
        random_seed: Seed of each clustering.
        nthreads: Threads of each clustering, which do not change the groups.

    Returns:
        The groups nearest to the size asked for.

    Raises:
        ValueError: If the graph holds fewer than two groups of
            ``cells_per_metacell`` cells, or falls into more than
            ``max_metacells`` parts that no link joins.
    """
    n_cells = graph.shape[0]
    if n_cells < 2 * cells_per_metacell:
        raise ValueError(
            f"cells_per_metacell must be at most half of the {n_cells} cells of the "
            f"graph, not {cells_per_metacell}"
        )
    # Aim a little below the limit, so that groups within the tolerance of the
    # aim never pass it.
    limit = max_metacells / (1 + _TOLERANCE)
    step = log(n_cells / (_CELLS_PER_UNIT * max(cells_per_metacell, n_cells / limit)))
    found: Metacells | None = None
    closest = np.inf
    # The nearest clusterings that are too coarse and too fine, each as the log
    # of its resolution and of its fineness.
    coarse: tuple[float, float] | None = None
    fine: tuple[float, float] | None = None
    last = np.nan
    stride = 1.0
    for _ in range(_MAX_CLUSTERINGS):
        resolution = exp(step)
        labels = np.asarray(
            leiden_membership(graph, resolution, random_seed, nthreads=nthreads)
        )
        shutdown_checkpoint()
        groups = Metacells(labels, resolution, np.bincount(labels)[1:])
        n_groups = len(groups.sizes)
        logger.debug(
            f"Resolution {resolution:.3g} gives {n_groups} groups with a median of "
            f"{groups.medianCells:g} cells"
        )
        error = log(
            metacell_fineness(
                groups.medianCells,
                n_groups,
                cells_per_metacell=cells_per_metacell,
                max_metacells=limit,
            )
        )
        if n_groups <= max_metacells and abs(error) < closest:
            closest = abs(error)
            found = groups
        if abs(error) <= log(1 + _TOLERANCE):
            break
        if error < 0:
            coarse = (step, error) if coarse is None else max(coarse, (step, error))
        else:
            fine = (step, error) if fine is None else min(fine, (step, error))
        if coarse is not None and fine is not None:
            # Interpolate between the nearest clusterings on either side.
            share = -coarse[1] / (fine[1] - coarse[1])
            step = coarse[0] + min(max(share, 0.1), 0.9) * (fine[0] - coarse[0])
        else:
            if error == last:
                # The groups stay the same over a range of resolutions. No lower
                # one joins them if no link does.
                if error > 0 and n_groups == _linked_parts(graph):
                    break
                stride *= 2
            step -= stride * error / _SIZE_POWER
        last = error
    if found is None:
        raise ValueError(
            f"The coarsest clustering of the graph has {n_groups} groups, more than "
            f"max_metacells={max_metacells}; pass at least {n_groups}. Cells that no "
            "path of links joins are never in one group"
        )
    return found


def _linked_parts(graph: spmatrix | sparray) -> int:
    """The number of parts of a graph that no link joins."""
    return int(connected_components(graph, directed=False, return_labels=False))
