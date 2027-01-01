from collections.abc import Mapping
from dataclasses import asdict, dataclass, replace
from typing import TYPE_CHECKING, Any, Literal, cast

import numpy as np
import pandas as pd

from ...graph.arguments import graph_load_flags
from ...graph.feature_projection import graph_cell_selection
from ...graph.kinds import require_graph_kind
from ...metadata.artifacts import (
    plan_cell_data_artifact,
    write_cell_data_artifact,
)
from ...metadata.arguments import LeidenArguments, MetacellArguments
from ...storage.validation_scope import validation_scoped
from ...storage.artifacts import (
    ArtifactRef,
    inspect_artifact,
)
from ...storage.artifact_writer import (
    ArrayRequirement,
    AttributeRequirement,
    PlannedArtifact,
    artifact_transaction,
    plan_artifact,
    reused_artifact_group,
)
from ...storage.arrays import create_zarr_dataset
from ...storage.diagnostics import DiagnosticRule, warn_diagnostics
from ...storage.types import as_zarr_array, as_zarr_group
from ...storage.errors import ArtifactResolutionError
from ...utils.arguments import bool_argument, integer_argument
from ...utils.logging import logger
from ...utils.shutdown import shutdown_checkpoint

if TYPE_CHECKING:
    from scipy.sparse import csr_matrix

    from ...clustering.connectivity import ClusterConnectivity
    from ...clustering.paris_multiscale import ParisClusteringResult
    from .graph import _GraphOperationsMixin as _ClusteringOperationsBase
else:
    _ClusteringOperationsBase = object

# Metacells this many times finer or coarser than asked for bring a warning.
_FAR_OFF_METACELLS = 1.25


@dataclass(frozen=True, slots=True)
class _PreparedLeidenClustering:
    planned: PlannedArtifact
    graph: ArtifactRef
    resolution: float
    backend: Literal["cytearc", "igraph", "leidenalg"]
    symmetric_graph: bool
    graph_upper_only: bool
    random_seed: int
    n_cells: int


class _ClusteringOperationsMixin(_ClusteringOperationsBase):
    def _clustering_graph(self, graph: ArtifactRef) -> tuple[str, int, int]:
        """Return a complete clustering graph's location, cell count, and k."""
        if not isinstance(graph, ArtifactRef):
            raise TypeError("graph must be an ArtifactRef")
        require_graph_kind(graph)
        status = inspect_artifact(self.zw, graph)
        if not status.complete:
            raise ValueError("Graph artifact is unavailable or incomplete")
        n_cells, k = self._get_graph_ncells_k(status.path)
        return status.path, n_cells, k

    def _run_paris_from_artifacts(
        self,
        *,
        graph_ref: ArtifactRef,
        graph_loc: str,
        fixed_cluster_count: int | None,
        effective_min_cluster_size: int | None,
        invalidate_cache: bool,
    ) -> "ParisClusteringResult":
        from ...clustering._paris_core import ParisHierarchy
        from ...clustering._paris_modularity import modularity_split_gains
        from ...clustering.paris import (
            fit_paris_hierarchy,
            fixed_cut,
            hierarchy_to_dendrogram,
        )
        from ...clustering.paris_multiscale import (
            ParisClusteringResult,
            PlateauForest,
            adaptive_cut,
            collapse_equal_height_plateaus,
        )
        from .paris_persistence import (
            hierarchy_array_requirements,
            hierarchy_attribute_requirements,
            load_hierarchy_group,
            plan_paris_dendrogram,
            preflight_hierarchy_artifact_cut,
            preflight_paris_adaptive_cut,
            preflight_paris_fit,
            read_paris_cut_diagnostics,
            write_hierarchy_group,
            write_paris_dendrogram,
        )

        artifact_scope = graph_ref.scope
        artifact_assay = graph_ref.assay
        cell_selection = graph_cell_selection(self.zw, graph_ref)
        n_cells, _effective_k = self._get_graph_ncells_k(graph_loc)
        cut_mode: Literal["adaptive", "fixed"] = (
            "fixed" if fixed_cluster_count is not None else "adaptive"
        )
        mode: Literal["auto", "fixed"] = (
            "fixed" if fixed_cluster_count is not None else "auto"
        )
        graph_group = as_zarr_group(self.zw[graph_loc], name=graph_loc)
        budget = self.resources
        # Structurally incomplete hierarchies are skipped here and refitted.
        hierarchy_plan = plan_artifact(
            self.zw,
            scope=artifact_scope,
            assay=artifact_assay,
            kind="cluster_hierarchy",
            operation="fit_paris_hierarchy",
            parameters={},
            inputs={"connectivity_map": graph_ref},
            execution_options={"invalidate_cache": invalidate_cache},
            invalidate_cache=invalidate_cache,
            required_arrays=hierarchy_array_requirements(),
            required_attributes=hierarchy_attribute_requirements(n_cells),
        )
        loaded: tuple[ParisHierarchy, PlateauForest] | None = None
        fitted_graph = None

        def hierarchy_payload() -> tuple[ParisHierarchy, PlateauForest]:
            # Load or fit the hierarchy only when a cut or dendrogram needs it.
            nonlocal loaded, fitted_graph
            if loaded is not None:
                return loaded
            if hierarchy_plan.reused:
                hierarchy_group = reused_artifact_group(self.zw, hierarchy_plan)
                preflight_hierarchy_artifact_cut(
                    hierarchy_group,
                    cut_mode,
                    budget,
                )
                try:
                    loaded = load_hierarchy_group(
                        hierarchy_group,
                        hierarchy_plan.ref.artifact_id,
                    )
                except (KeyError, TypeError, ValueError) as error:
                    raise ArtifactResolutionError(
                        f"Paris hierarchy artifact {hierarchy_plan.ref.artifact_id} "
                        "is unreadable. Rerun with invalidate_cache=True to "
                        "recompute it.",
                        code="corrupt_payload",
                        context={"artifact_id": hierarchy_plan.ref.artifact_id},
                    ) from error
            else:
                estimated_peak_bytes = preflight_paris_fit(
                    graph_group,
                    n_cells,
                    budget,
                )
                fitted_graph = self._load_graph_artifact(
                    graph_ref,
                    symmetric=False,
                    upper_only=False,
                    use_k=None,
                )
                shutdown_checkpoint()
                hierarchy = fit_paris_hierarchy(
                    fitted_graph,
                    nthreads=budget.workers,
                )
                shutdown_checkpoint()
                plateau_forest = collapse_equal_height_plateaus(hierarchy)
                with artifact_transaction(self.zw, hierarchy_plan) as hierarchy_group:
                    write_hierarchy_group(hierarchy_group, hierarchy, plateau_forest)
                    hierarchy_group.attrs["estimated_peak_bytes"] = estimated_peak_bytes
                loaded = hierarchy, plateau_forest
            if loaded[0].n_leaves != n_cells:
                raise ValueError("Paris hierarchy size does not match graph")
            return loaded

        cut_parameters = (
            {"mode": mode, "n_clusters": fixed_cluster_count}
            if fixed_cluster_count is not None
            else {
                "mode": mode,
                "min_cluster_size": effective_min_cluster_size,
            }
        )
        cut_inputs = {
            "cluster_hierarchy": hierarchy_plan.ref,
            "connectivity_map": graph_ref,
            "cell_selection": cell_selection,
        }

        def valid_cluster_count(value: object) -> bool:
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                return False
            return fixed_cluster_count is None or value == fixed_cluster_count

        def readable_cut(_ref: ArtifactRef, group: Any) -> bool:
            try:
                read_paris_cut_diagnostics(group, mode)
            except (TypeError, ValueError):
                return False
            return True

        # A new hierarchy has a fresh identity, so its cut is never reused.
        cut_plan = plan_artifact(
            self.zw,
            scope=artifact_scope,
            assay=artifact_assay,
            kind="cluster_cut",
            operation="cut_paris_hierarchy",
            parameters=cut_parameters,
            inputs=cut_inputs,
            execution_options={"invalidate_cache": invalidate_cache},
            invalidate_cache=invalidate_cache,
            required_arrays=(
                ArrayRequirement("labels", shape=(n_cells,), dtype_kind="i"),
            ),
            required_attributes=(
                AttributeRequirement("n_clusters", predicate=valid_cluster_count),
            ),
            reuse_validator=readable_cut,
        )
        dendrogram_plan = (
            plan_paris_dendrogram(self.zw, hierarchy_plan.ref)
            if fixed_cluster_count is not None
            else None
        )
        # Refuse a read-only store before any hierarchy is fitted or loaded.
        for plan in (hierarchy_plan, cut_plan, dendrogram_plan):
            if plan is not None and not plan.reused:
                self._require_writable(plan.provenance["operation"])
        if cut_plan.reused:
            cut_group = reused_artifact_group(self.zw, cut_plan)
            result = ParisClusteringResult(
                labels=np.asarray(
                    as_zarr_array(cut_group["labels"], name="labels")[:],
                    dtype=np.int32,
                ),
                mode=mode,
                n_clusters=int(cast(int, cut_group.attrs["n_clusters"])),
                diagnostics=read_paris_cut_diagnostics(cut_group, mode),
                min_cluster_size=effective_min_cluster_size,
            )
        else:
            hierarchy, plateau_forest = hierarchy_payload()
            if fixed_cluster_count is None:
                assert effective_min_cluster_size is not None
                if fitted_graph is None:
                    preflight_paris_adaptive_cut(
                        graph_group,
                        n_cells,
                        budget,
                    )
                    fitted_graph = self._load_graph_artifact(
                        graph_ref,
                        symmetric=None,
                        upper_only=None,
                        use_k=None,
                    )
                split_gate = modularity_split_gains(
                    hierarchy,
                    plateau_forest,
                    fitted_graph,
                )
                shutdown_checkpoint()
                result = adaptive_cut(
                    hierarchy,
                    effective_min_cluster_size,
                    plateau_forest=plateau_forest,
                    split_gate=split_gate,
                )
                shutdown_checkpoint()
            else:
                n_components = len(hierarchy.component_roots)
                if 1 < fixed_cluster_count < n_components:
                    raise ValueError(
                        f"The graph has {n_components} connected components, so a "
                        f"fixed Paris cut cannot produce {fixed_cluster_count} "
                        f"clusters. Request n_clusters=1, at least "
                        f"{n_components} clusters, or n_clusters='auto'."
                    )
                labels = fixed_cut(hierarchy, fixed_cluster_count).astype(
                    np.int32,
                    copy=False,
                )
                shutdown_checkpoint()
                result = ParisClusteringResult(
                    labels=labels,
                    mode="fixed",
                    n_clusters=fixed_cluster_count,
                )
            with artifact_transaction(self.zw, cut_plan) as cut_group:
                labels_array = create_zarr_dataset(
                    cut_group,
                    "labels",
                    (min(max(n_cells, 1), 100_000),),
                    "i4",
                    result.labels.shape,
                )
                labels_array[:] = result.labels
                cut_group.attrs["n_clusters"] = int(result.n_clusters)
                cut_group.attrs["diagnostics"] = [
                    asdict(diagnostic) for diagnostic in result.diagnostics
                ]

        if dendrogram_plan is not None:
            if not dendrogram_plan.reused:
                write_paris_dendrogram(
                    self.zw,
                    dendrogram_plan,
                    hierarchy_to_dendrogram(
                        hierarchy_payload()[0],
                        compatibility=True,
                    ),
                )

        action = "Reused" if cut_plan.reused else "Stored"
        logger.info(f"{action} Paris clustering with {result.n_clusters} clusters")
        return replace(
            result,
            hierarchy_artifact_id=hierarchy_plan.ref.artifact_id,
            ref=cut_plan.ref,
        )

    def _prepare_leiden_clustering(
        self,
        graph: ArtifactRef,
        *,
        resolution: float = 1.0,
        backend: Literal["cytearc", "igraph", "leidenalg"] = "cytearc",
        symmetric_graph: bool = False,
        graph_upper_only: bool = False,
        random_seed: int = 4444,
        invalidate_cache: bool = False,
    ) -> _PreparedLeidenClustering:
        from ...clustering.leiden import canonical_resolution, leiden_settings

        backend, random_seed = leiden_settings(backend=backend, random_seed=random_seed)
        resolution = canonical_resolution(resolution)
        symmetric_graph, graph_upper_only = graph_load_flags(
            symmetric_graph, graph_upper_only
        )
        _graph_loc, n_cells, _k = self._clustering_graph(graph)
        graph_input = graph
        artifact_scope = graph_input.scope
        selection = graph_cell_selection(self.zw, graph_input)
        arguments = LeidenArguments(
            graph=graph_input,
            resolution=resolution,
            backend=backend,
            edge_weighting="graph",
            symmetric_graph=symmetric_graph,
            graph_upper_only=graph_upper_only,
            random_seed=random_seed,
            invalidate_cache=invalidate_cache,
        )
        record = arguments.to_record()
        planned = plan_cell_data_artifact(
            self.zw,
            scope=artifact_scope,
            assay=(graph_input.assay if graph_input.scope == "assay" else None),
            kind=arguments.artifact_kind,
            operation=arguments.operation,
            parameters=record.parameters,
            inputs=record.inputs,
            execution_options=record.execution_options,
            cell_selection=selection,
            arrays={"values": ((n_cells,), "i")},
            invalidate_cache=invalidate_cache,
        )
        return _PreparedLeidenClustering(
            planned=planned,
            graph=graph_input,
            resolution=resolution,
            backend=backend,
            symmetric_graph=symmetric_graph,
            graph_upper_only=graph_upper_only,
            random_seed=random_seed,
            n_cells=n_cells,
        )

    def _load_leiden_graph(
        self,
        graph: ArtifactRef,
        *,
        symmetric: bool,
        upper_only: bool,
        native: bool,
        held_bytes: int,
        work: str,
    ) -> "csr_matrix":
        """Load a graph to cluster with Leiden, once the memory budget holds both.

        ``native`` counts what CyteArc's own backend takes, and ``held_bytes``
        what the caller holds beside a clustering.
        """
        from ...clustering.leiden import native_leiden_peak_bytes

        # The native backend partitions W + W^T, which has the entries of a
        # symmetrized graph and at most twice those of another. The GPL
        # backends' own memory is not counted.
        union_factor = 1 if symmetric and not upper_only else 2
        self._require_graph_load_budget(
            graph,
            symmetric=symmetric,
            upper_only=upper_only,
            held_bytes=held_bytes,
            working_bytes=lambda cells, load: (
                native_leiden_peak_bytes(cells, union_factor * load.maxEntries)
                if native
                else 0
            ),
            work=work,
        )
        graph_matrix = self._load_graph_artifact(
            graph, symmetric=symmetric, upper_only=upper_only, use_k=None
        )
        shutdown_checkpoint()
        return graph_matrix

    def _run_leiden_artifact(
        self,
        graph: ArtifactRef,
        *,
        resolution: float = 1.0,
        backend: Literal["cytearc", "igraph", "leidenalg"] = "cytearc",
        symmetric_graph: bool = False,
        graph_upper_only: bool = False,
        random_seed: int = 4444,
        invalidate_cache: bool = False,
    ) -> ArtifactRef:
        """Execute Leiden clustering and return its immutable artifact.

        Args:
            graph: Explicit connectivity map or integrated graph to partition.
            resolution: Finite positive Leiden resolution, recorded as a float.
            backend: Leiden implementation. ``"cytearc"``, CyteArc's own
                multi-threaded implementation, is the default; ``"igraph"``
                and ``"leidenalg"`` need those GPL-licensed packages, which
                CyteArc does not install, and are kept to reproduce earlier
                results. The ``"cytearc"`` backend uses ``self.nthreads``
                threads, which never change its labels.
            symmetric_graph: Forwarded to `graph.load`: if True, Leiden
                partitions the fuzzy union of the directed edge weights.
            graph_upper_only: Forwarded to `graph.load`: keep the upper
                triangle of the symmetrized graph. It requires
                ``symmetric_graph=True``.
            random_seed: Non-negative integer seed for the Leiden optimizer.
            invalidate_cache: Force a new cluster-labels artifact.

        Returns:
            Reference to the cluster-labels artifact.

        Raises:
            ValueError: If ``graph_upper_only`` is True without
                ``symmetric_graph``.
            MemoryError: If loading the graph and, for the ``"cytearc"``
                backend, partitioning it exceed the memory budget. The check
                runs before the graph is read.
            PermissionError: If new labels are needed and the store is not
                opened with ``zarr_mode='r+'``. The check runs before the graph
                is read.
        """
        from ...clustering.leiden import leiden_membership

        prepared = self._prepare_leiden_clustering(
            graph,
            resolution=resolution,
            backend=backend,
            symmetric_graph=symmetric_graph,
            graph_upper_only=graph_upper_only,
            random_seed=random_seed,
            invalidate_cache=invalidate_cache,
        )
        if prepared.planned.reused:
            logger.info("Reused Leiden clustering artifact")
            return prepared.planned.ref
        self._require_writable(LeidenArguments.operation)
        graph_matrix = self._load_leiden_graph(
            prepared.graph,
            symmetric=prepared.symmetric_graph,
            upper_only=prepared.graph_upper_only,
            native=prepared.backend == "cytearc",
            held_bytes=0,
            work="Leiden clustering",
        )
        membership = np.asarray(
            leiden_membership(
                graph_matrix,
                prepared.resolution,
                prepared.random_seed,
                backend=prepared.backend,
                nthreads=self.nthreads,
            )
        )
        shutdown_checkpoint()
        if membership.shape != (prepared.n_cells,):
            raise ValueError("Leiden membership must contain one label per graph cell")
        if membership.dtype.kind not in {"i", "u"}:
            raise TypeError("Leiden membership must contain integer labels")
        write_cell_data_artifact(self.zw, prepared.planned, {"values": membership})
        logger.info(
            f"Stored Leiden clustering with {np.unique(membership).size} clusters"
        )
        return prepared.planned.ref

    @validation_scoped
    def _clusters_leiden(
        self,
        graph: ArtifactRef,
        *,
        resolution: float = 1.0,
        backend: Literal["cytearc", "igraph", "leidenalg"] = "cytearc",
        symmetric_graph: bool = False,
        graph_upper_only: bool = False,
        random_seed: int = 4444,
        invalidate_cache: bool = False,
    ) -> ArtifactRef:
        """Build and return immutable Leiden cluster labels.

        ``resolution`` must be a finite positive number and is recorded as a
        float, so ``1`` and ``1.0`` identify the same artifact. ``random_seed``
        must be a non-negative integer because stored labels are reused.
        ``backend`` selects the Leiden implementation: ``"cytearc"``,
        CyteArc's own multi-threaded implementation, is the default;
        ``"igraph"`` and ``"leidenalg"`` need those GPL-licensed packages,
        which CyteArc does not install, and are kept to reproduce earlier
        results. The thread count is not part of the artifact identity and
        never changes the labels. ``symmetric_graph`` partitions the fuzzy
        union of the directed edge weights, and ``graph_upper_only``, which
        keeps its upper triangle, requires ``symmetric_graph=True``.

        Raises:
            MemoryError: If loading the graph and, for the ``"cytearc"``
                backend, partitioning it exceed the memory budget, before the
                graph is read.
            PermissionError: If new labels are needed and the store is not
                opened with ``zarr_mode='r+'``, before the graph is read.
        """
        symmetric_graph = bool_argument(symmetric_graph, "symmetric_graph")
        graph_upper_only = bool_argument(graph_upper_only, "graph_upper_only")
        invalidate_cache = bool_argument(invalidate_cache, "invalidate_cache")
        return self._run_leiden_artifact(
            graph,
            resolution=resolution,
            backend=backend,
            symmetric_graph=symmetric_graph,
            graph_upper_only=graph_upper_only,
            random_seed=random_seed,
            invalidate_cache=invalidate_cache,
        )

    @validation_scoped
    def _clusters_metacells(
        self,
        graph: ArtifactRef,
        *,
        cells_per_metacell: int = 30,
        max_metacells: int = 6000,
        random_seed: int = 4444,
        invalidate_cache: bool = False,
    ) -> ArtifactRef:
        """Group similar cells into metacells of about a given size.

        The counts of single cells are noisy, and summing them over a few
        dozen similar cells averages the noise out. ``regulons.profiles`` sums
        such groups, and gene programs and region-to-gene links compare genes
        between them. Small groups keep more of the differences between cells,
        and large ones more counts.

        The groups are Leiden clusters. The resolution that gives a group size
        depends on the number of cells and on the graph, so the call clusters
        at a few resolutions until the median group holds about
        ``cells_per_metacell`` cells. Where that takes more than
        ``max_metacells`` groups, the groups grow until their number is just
        below the limit.

        Args:
            graph: Connectivity map or integrated graph of the cells.
            cells_per_metacell: The median number of cells of a group to aim
                for, an integer of at least 2 and at most half of the cells.
            max_metacells: The most groups, an integer of at least 2. It bounds
                the memory and time of what compares the groups on large data:
                with the defaults, on more than about 200,000 cells.
            random_seed: Non-negative integer seed for the Leiden optimizer.
            invalidate_cache: Force a new artifact.

        Returns:
            A ``cluster_labels`` artifact that numbers the groups from 1.
            ``ds.artifacts.inspect(ref).diagnostics`` holds the ``resolution``
            found, the number of ``metacells`` and their median size,
            ``medianCells``.

        Raises:
            ValueError: If ``cells_per_metacell`` is more than half of the
                cells, or the graph falls into more than ``max_metacells``
                parts that no link joins.
            MemoryError: If loading and clustering the graph exceed the memory
                budget, before the graph is read.
            PermissionError: If new labels are needed and the store is not
                opened with ``zarr_mode='r+'``, before the graph is read.
        """
        from ...clustering.leiden import canonical_random_seed
        from ...clustering.metacells import find_metacells, metacell_fineness

        cells_per_metacell = integer_argument(
            cells_per_metacell, "cells_per_metacell", minimum=2
        )
        max_metacells = integer_argument(max_metacells, "max_metacells", minimum=2)
        random_seed = canonical_random_seed(random_seed)
        invalidate_cache = bool_argument(invalidate_cache, "invalidate_cache")
        _graph_loc, n_cells, _k = self._clustering_graph(graph)
        arguments = MetacellArguments(
            graph=graph,
            cells_per_metacell=cells_per_metacell,
            max_metacells=max_metacells,
            random_seed=random_seed,
            invalidate_cache=invalidate_cache,
        )
        record = arguments.to_record()
        planned = plan_cell_data_artifact(
            self.zw,
            scope=graph.scope,
            assay=graph.assay if graph.scope == "assay" else None,
            kind=arguments.artifact_kind,
            operation=arguments.operation,
            parameters=record.parameters,
            inputs=record.inputs,
            execution_options=record.execution_options,
            cell_selection=graph_cell_selection(self.zw, graph),
            arrays={"values": ((n_cells,), "i")},
            invalidate_cache=invalidate_cache,
        )
        if planned.reused:
            logger.info("Reused metacells")
        else:
            self._require_writable(arguments.operation)
            metacells = find_metacells(
                self._load_leiden_graph(
                    graph,
                    symmetric=False,
                    upper_only=False,
                    native=True,
                    # The labels of the best groups so far.
                    held_bytes=8 * n_cells,
                    work="Finding metacells",
                ),
                cells_per_metacell=cells_per_metacell,
                max_metacells=max_metacells,
                random_seed=random_seed,
                nthreads=self.nthreads,
            )
            write_cell_data_artifact(
                self.zw,
                planned,
                {"values": metacells.labels},
                diagnostics={
                    "resolution": metacells.resolution,
                    "metacells": len(metacells.sizes),
                    "medianCells": metacells.medianCells,
                },
            )
            logger.info(
                f"Stored {len(metacells.sizes)} metacells with a median of "
                f"{metacells.medianCells:g} cells (Leiden resolution "
                f"{metacells.resolution:.3g})"
            )

        def far_off(numbers: Mapping[str, Any]) -> bool:
            fineness = metacell_fineness(
                numbers["medianCells"],
                numbers["metacells"],
                cells_per_metacell=cells_per_metacell,
                max_metacells=max_metacells,
            )
            return not 1 / _FAR_OFF_METACELLS <= fineness <= _FAR_OFF_METACELLS

        warn_diagnostics(
            arguments,
            inspect_artifact(self.zw, planned.ref).diagnostics,
            (
                DiagnosticRule(
                    "medianCells",
                    applies=far_off,
                    message=lambda numbers: (
                        f"No Leiden clustering of the graph came near {cells_per_metacell} "
                        f"cells per metacell within {max_metacells} metacells; the "
                        f"nearest has {numbers['metacells']} metacells with a median of "
                        f"{numbers['medianCells']:g} cells"
                    ),
                ),
            ),
        )
        return planned.ref

    def _run_paris_artifact(
        self,
        graph: ArtifactRef,
        *,
        n_clusters: int | Literal["auto"] = "auto",
        min_cluster_size: int | None = None,
        invalidate_cache: bool = False,
    ) -> ArtifactRef:
        """Fit the canonical Paris hierarchy and write a fixed or adaptive cut.

        Pass ``graph`` to partition an explicit connectivity map or integrated
        graph. The returned reference identifies the immutable cut artifact;
        ``clusters.load_paris`` reconstructs labels and diagnostics.
        """
        from ...clustering.paris_multiscale import paris_settings

        fixed_cluster_count, checked_min_cluster_size = paris_settings(
            n_clusters=n_clusters, min_cluster_size=min_cluster_size
        )
        graph_loc, n_cells, effective_k = self._clustering_graph(graph)
        if fixed_cluster_count is not None and fixed_cluster_count > n_cells:
            raise ValueError(f"n_clusters must not exceed the graph size ({n_cells})")

        if fixed_cluster_count is None:
            effective_min_cluster_size = (
                effective_k + 1
                if checked_min_cluster_size is None
                else checked_min_cluster_size
            )
        else:
            effective_min_cluster_size = None

        result = self._run_paris_from_artifacts(
            graph_ref=graph,
            graph_loc=graph_loc,
            fixed_cluster_count=fixed_cluster_count,
            effective_min_cluster_size=effective_min_cluster_size,
            invalidate_cache=invalidate_cache,
        )
        if result.ref is None:
            raise RuntimeError("Paris clustering did not produce an artifact")
        return result.ref

    def _load_paris_artifact_result(
        self,
        ref: ArtifactRef,
    ) -> "ParisClusteringResult":
        from ...clustering.paris_multiscale import ParisClusteringResult
        from .paris_persistence import read_paris_cut_diagnostics

        status = inspect_artifact(self.zw, ref)
        if not status.complete or status.operation != "cut_paris_hierarchy":
            raise ValueError("Paris cut artifact is unavailable or invalid")
        group = as_zarr_group(self.zw[status.path], name=status.path)
        labels = np.asarray(
            as_zarr_array(group["labels"], name="labels")[:],
            dtype=np.int32,
        )
        parameters = status.parameters or {}
        mode = parameters.get("mode")
        if mode not in {"auto", "fixed"}:
            raise ValueError("Paris cut mode is invalid")
        try:
            diagnostics = read_paris_cut_diagnostics(
                group,
                cast(Literal["auto", "fixed"], mode),
            )
        except (TypeError, ValueError) as error:
            raise ArtifactResolutionError(
                f"Paris cut artifact {ref.artifact_id} does not match the current "
                "diagnostics schema. Recompute it with clusters.paris("
                "invalidate_cache=True).",
                code="corrupt_payload",
                context={"artifact_id": ref.artifact_id},
            ) from error
        raw_hierarchy = (status.inputs or {}).get("cluster_hierarchy")
        if not isinstance(raw_hierarchy, dict):
            raise ArtifactResolutionError(
                f"Paris cut artifact {ref.artifact_id} does not name its hierarchy",
                code="corrupt_payload",
                context={"artifact_id": ref.artifact_id},
            )
        return ParisClusteringResult(
            labels=labels,
            mode=cast(Literal["auto", "fixed"], mode),
            n_clusters=int(cast(int | float | str, group.attrs["n_clusters"])),
            diagnostics=diagnostics,
            min_cluster_size=(
                int(parameters["min_cluster_size"]) if mode == "auto" else None
            ),
            hierarchy_artifact_id=ArtifactRef.from_dict(raw_hierarchy).artifact_id,
            ref=ref,
        )

    @validation_scoped
    def _clusters_load_paris(
        self,
        ref: ArtifactRef,
    ) -> "ParisClusteringResult":
        """Load a Paris result from an explicit completed cut artifact."""
        if not isinstance(ref, ArtifactRef):
            raise TypeError("ref must be an ArtifactRef")
        if ref.kind != "cluster_cut":
            raise ValueError("ref must be a cluster_cut artifact")
        return self._load_paris_artifact_result(ref)

    @validation_scoped
    def _clusters_paris(
        self,
        graph: ArtifactRef,
        *,
        n_clusters: int | Literal["auto"] = "auto",
        min_cluster_size: int | None = None,
        invalidate_cache: bool = False,
    ) -> ArtifactRef:
        """Build and return an immutable Paris cut artifact.

        A fixed integer ``n_clusters`` must be 1 or at least the number of
        connected components in ``graph``, and the hierarchy must split into
        exactly that many clusters at one height. Otherwise a ``ValueError``
        names the alternatives, such as ``n_clusters='auto'``.
        """
        invalidate_cache = bool_argument(invalidate_cache, "invalidate_cache")
        return self._run_paris_artifact(
            graph,
            n_clusters=n_clusters,
            min_cluster_size=min_cluster_size,
            invalidate_cache=invalidate_cache,
        )

    @validation_scoped
    def _clusters_connectivity(
        self,
        graph: ArtifactRef,
        groups: ArtifactRef | str,
        *,
        minimum_edge_weight: float = 0.0,
        max_edges_per_node: int | None = None,
    ) -> "ClusterConnectivity":
        """Sum a cell graph's weight between each pair of clusters, as tables.

        Compare cluster structure across resolutions, or report which
        clusters the graph joins, without drawing a figure. ``nodes`` holds
        each cluster's cells and incident weight, the summed weighted degree
        of its cells, and ``edges`` each pair of clusters that the graph
        joins: ``rawWeight`` sums the weights of the edges between their
        cells, each undirected edge once, and ``normalizedWeight`` divides it
        by ``sqrt(incidentWeight[source] * incidentWeight[target])``. The
        graph is read as ``graph.load(symmetric=True)`` returns it, and
        ``plots.cluster_connectivity`` draws the same weights on a layout.
        Nothing is saved.

        Args:
            graph: Connectivity-map or integrated-graph artifact.
            groups: The clusters: a categorical cell artifact, such as a
                clustering, or a user-owned cell metadata column. Labels are
                read for the graph's cells, which an artifact's own cells
                must include, so labels of more cells serve.
            minimum_edge_weight: Keep the pairs whose ``normalizedWeight``
                is at least this. The default, 0, keeps every pair.
            max_edges_per_node: Keep at most this many pairs for each
                cluster, the largest ``normalizedWeight`` first, or every
                pair with None, the default.

        Returns:
            The ``nodes`` and ``edges`` tables, as
            :class:`~cytearc.clustering.connectivity.ClusterConnectivity`,
            with the clusters in the natural order of their labels.

        Raises:
            TypeError: If ``graph`` is not an ArtifactRef, or ``groups`` is
                neither an ArtifactRef nor a column name.
            ValueError: If a filter is invalid, which is checked before
                anything is read, ``groups`` belongs to another assay than
                ``graph`` or holds no label for some of the graph's cells, or
                a label is missing: NaN, None, blank, or flagged by a linked
                missing mask.
        """
        from ...clustering.connectivity import (
            check_edge_filters,
            cluster_connectivity_tables,
            filter_cluster_edges,
            label_codes,
        )
        from ...metadata.selection import (
            CellField,
            resolve_grouping,
            valid_category_mask,
        )
        from ...utils.arrays import sort_categories

        check_edge_filters(minimum_edge_weight, max_edges_per_node)
        if not isinstance(graph, ArtifactRef):
            raise TypeError("graph must be an ArtifactRef")
        grouping: ArtifactRef | CellField
        if isinstance(groups, ArtifactRef):
            if groups.assay is not None and groups.assay != graph.assay:
                raise ValueError("groups and graph must belong to the same assay")
            grouping = groups
        elif isinstance(groups, str):
            grouping = CellField(groups)
        else:
            raise TypeError("groups must be an ArtifactRef or a cell column name")
        selection = graph_cell_selection(self.zw, graph)
        try:
            resolved = resolve_grouping(
                self.zw, self.cells, grouping, cell_selection=selection
            )
        except ValueError as error:
            if not isinstance(groups, ArtifactRef) or (
                "must be a subset of the artifact cell selection" not in str(error)
            ):
                raise
            raise ValueError(
                f"The {groups.kind} artifact of groups holds no label for some "
                "cells of the graph; compute it on cells that include the "
                "graph's, such as the graph's cell selection"
            ) from error
        labels = np.asarray(resolved.labels)
        if not valid_category_mask(labels, missing_mask=resolved.missing_mask).all():
            raise ValueError("groups contains missing labels")
        categories = sort_categories(pd.unique(labels).tolist())
        connectivity = cluster_connectivity_tables(
            self._graph_load(graph, symmetric=True),
            label_codes(labels, categories),
            categories,
        )
        return filter_cluster_edges(
            connectivity,
            minimum_edge_weight=minimum_edge_weight,
            max_edges_per_node=max_edges_per_node,
        )
