"""Small stores of cells along a trajectory: one whose trunk parts into two ends, with genes planted that change along it, and one of few cells, many genes and many ends.

In the first, the genes of each kind change where their kind says and nowhere
else, and every cell expects the same total, so that library-size
normalization makes no other gene change with them.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from tests.storage_helpers import open_store

if TYPE_CHECKING:
    from cytearc.datastore.datastore import DataStore
    from cytearc.storage.refs import ArtifactRef

LINEAGES = ("A end", "B end")
# How many genes of each kind there are.
KINDS = {
    "trunk": 30,
    "wave": 30,
    "a_rise": 30,
    "a_wave": 30,
    "b_rise": 30,
    "steady": 350,
    "rare": 20,
}
_N_CELLS = 1500
_BRANCH_POINT = 0.4


@dataclass(frozen=True)
class StoredTrajectory:
    """A store of cells, with their pseudotime, their fate map and the selection of all its genes."""

    store: "DataStore"
    pseudotime: "ArtifactRef"
    fate: "ArtifactRef"
    genes: "ArtifactRef"


@dataclass(frozen=True)
class SimulatedLineages(StoredTrajectory):
    """A stored trajectory and what is known of its cells and genes.

    ``time``, ``stages`` and ``counts`` are in the order of the store's cells,
    and ``kinds`` names the kind of each gene.
    """

    time: np.ndarray
    stages: np.ndarray
    counts: np.ndarray
    kinds: np.ndarray

    @property
    def normalized(self) -> np.ndarray:
        """The counts of each cell over its total, times the assay's size factor."""
        totals = self.counts.sum(axis=1, keepdims=True)
        return np.asarray(self.counts / totals * self.store.RNA.sf)

    def by_kind(self, values: pd.Series) -> dict[str, np.ndarray]:
        """Return the values of one row per gene, in the order of the genes, by kind."""
        assert len(values) == len(self.kinds)
        return {kind: values.to_numpy()[self.kinds == kind] for kind in KINDS}

    def pseudotime_at(self, time: float, stage: str) -> float:
        """Return the median pseudotime of the cells of a stage near a simulated time."""
        values = self.store.trajectory.load_pseudotime(self.pseudotime).values
        near = (np.abs(self.time - time) < 0.03) & (self.stages == stage)
        return float(np.median(values[near]))


def _simulated_counts(
    n_cells: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return each cell's time and stage, the counts, and each gene's kind.

    Cells spread evenly over [0, 1]. After ``_BRANCH_POINT``, three in five go
    to end A and the others to B. A ``trunk`` gene falls eightfold before the
    branch point, a ``wave`` gene rises tenfold until the middle and falls
    back along both ends, an ``a_rise`` or ``b_rise`` gene rises tenfold along
    its end, an ``a_wave`` gene peaks midway to A and falls back, a ``steady``
    gene never changes, and a ``rare`` gene has a count in four cells.
    """
    rng = np.random.default_rng(5)
    time = rng.random(n_cells)
    ends = np.where(
        time < _BRANCH_POINT, "", np.where(rng.random(n_cells) < 0.6, "A", "B")
    )
    kinds = np.repeat(list(KINDS), list(KINDS.values()))
    since = np.clip((time - _BRANCH_POINT) / (1.0 - _BRANCH_POINT), 0.0, 1.0)
    shapes = {
        "trunk": 8.0 ** -np.clip(time / _BRANCH_POINT, 0.0, 1.0),
        "wave": 0.1 + 0.9 * np.sin(np.pi * time) ** 2,
        "a_rise": np.where(ends == "A", 0.1 + 0.9 * since, 0.1),
        "b_rise": np.where(ends == "B", 0.1 + 0.9 * since, 0.1),
        "a_wave": np.where(ends == "A", 0.1 + 0.9 * np.sin(np.pi * since) ** 2, 0.1),
        "steady": np.ones(n_cells),
        "rare": np.zeros(n_cells),
    }
    # The share of the counts that each gene has where it is highest.
    highest = np.where(
        kinds == "steady",
        np.geomspace(2e-5, 3e-3, len(kinds)),
        rng.uniform(1e-3, 3e-3, len(kinds)),
    )
    shares = np.stack([shapes[kind] for kind in kinds], axis=1) * highest
    # One more gene takes what the others leave, so that every cell expects
    # the same total.
    shares = np.column_stack([shares, 1.0 - shares.sum(axis=1)])
    noisy = shares * rng.gamma(4.0, 0.25, size=shares.shape)
    depths = 2000.0 * rng.lognormal(0.0, 0.3, (n_cells, 1))
    counts = rng.poisson(noisy * depths)
    for gene in np.flatnonzero(kinds == "rare"):
        counts[rng.choice(n_cells, 4, replace=False), gene] = 1
    stages = np.where(
        time < 0.1, "root", np.where(time < _BRANCH_POINT, "trunk", ends)
    ).astype(object)
    late = since > 0.8
    stages[late] = stages[late] + " end"
    return time, stages.astype(str), counts, np.append(kinds, "filler")


def _stored_trajectory(
    folder: Path,
    counts: np.ndarray,
    stages: np.ndarray,
    gene_ids: list[str],
    sinks: list[str],
    **graph: int,
) -> tuple[StoredTrajectory, np.ndarray]:
    """Store cells and the pseudotime and fate map of their own graph, from the cells of the stage "root" to the ``sinks``.

    Returns the stored trajectory, and the place in ``counts`` of each cell of
    the store.
    """
    from cytearc.writers import SparseToZarr
    from tests.fixtures_datastore import build_neighborhood_graph

    path = str(folder / "trajectory.zarr")
    ids = pd.Index([f"cell{cell}" for cell in range(len(counts))])
    SparseToZarr(
        csr_matrix(counts.astype(np.uint32)),
        path,
        cell_ids=ids.tolist(),
        feature_ids=gene_ids,
        nthreads=1,
    ).dump()
    store = open_store(path, nthreads=2)
    store.cells.insert("stage", pd.Series(stages, index=ids))
    cells = store.snapshot_cell_selection()
    labels = store.snapshot_cluster_labels("stage", cell_selection=cells)
    neighbors = build_neighborhood_graph(
        store,
        cell_selection=cells,
        features=store.features.hvgs(
            cells, top_n=150, show_plot=False, min_cells=5, max_cells=np.inf
        ),
        local_cache=False,
        **graph,
    )
    pseudotime = store.trajectory.pseudotime(
        neighbors, source_sink=labels, sources=["root"], sinks=sinks
    )
    trajectory = StoredTrajectory(
        store=store,
        pseudotime=pseudotime,
        fate=store.trajectory.fate(pseudotime, labels, sinks=sinks),
        genes=store.features.universe(from_assay="RNA"),
    )
    return trajectory, ids.get_indexer(store.cells.fetch_all("ids").astype(str))


def simulate_many_ends(folder: Path) -> StoredTrajectory:
    """Store 60 cells of 6,000 genes along one path, whose last cells take turns among five ends.

    What the analyses hold of each gene along each lineage is then as large as
    the values of the gene in the cells.
    """
    rng = np.random.default_rng(3)
    time = np.sort(rng.random(60))
    highest = rng.uniform(1e-3, 3e-3, 6_000)
    shares = np.tile(highest, (60, 1))
    shares[:, :150] *= 6.0 * np.clip(1.0 - time, 0.05, 1.0)[:, np.newaxis]
    shares[:, 150:300] *= 6.0 * np.clip(time, 0.05, 1.0)[:, np.newaxis]
    counts = rng.poisson(3000.0 * shares / shares.sum(axis=1, keepdims=True))
    ends = [f"end {cell % 5}" for cell in range(60)]
    stages = np.where(time < 0.1, "root", np.where(time > 0.8, ends, "between"))
    trajectory, _ = _stored_trajectory(
        folder,
        counts,
        stages.astype(str),
        [f"gene{gene}" for gene in range(6_000)],
        sorted({stage for stage in stages.tolist() if stage.startswith("end")}),
        dims=8,
        k=10,
        n_centroids=10,
    )
    return trajectory


def simulate_lineages(folder: Path, n_cells: int = _N_CELLS) -> SimulatedLineages:
    """Store the simulated cells and the fate map of their own graph."""
    time, stages, counts, kinds = _simulated_counts(n_cells)
    trajectory, order = _stored_trajectory(
        folder,
        counts,
        stages,
        [f"{kind}{gene}" for gene, kind in enumerate(kinds)],
        list(LINEAGES),
        dims=8,
        k=15,
        n_centroids=50,
    )
    return SimulatedLineages(
        store=trajectory.store,
        pseudotime=trajectory.pseudotime,
        fate=trajectory.fate,
        genes=trajectory.genes,
        time=time[order],
        stages=stages[order],
        counts=counts[order],
        kinds=kinds,
    )
