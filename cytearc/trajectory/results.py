from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from ..matrix import ChunkedArray
from ..storage.refs import ArtifactRef
from ..utils.arrays import read_only_copy
from .artifacts import CHANGE_STATISTICS
from .curves import curve_values_at, project_onto_curve
from .feature_changes import CHANGING_PROFILE_FDR
from .membership import BRANCH_POINT_COLUMNS


@dataclass(frozen=True, slots=True)
class _PseudotimeAggregationFeatureIdentity:
    names: np.ndarray
    ids: np.ndarray

    def __post_init__(self) -> None:
        names = np.asarray(self.names)
        ids = np.asarray(self.ids)
        if names.ndim != 1 or ids.ndim != 1 or names.shape != ids.shape:
            raise ValueError("Frozen feature names and IDs must align")
        object.__setattr__(self, "names", read_only_copy(names))
        object.__setattr__(self, "ids", read_only_copy(ids))


# What a table says of a feature whose profile was tested for a change.
_CHANGE_STATUSES = np.array(["changes", "does not change", "not tested"], dtype=object)


def change_columns(
    statistics: Mapping[str, np.ndarray], changing: np.ndarray
) -> dict[str, np.ndarray]:
    """Return the columns of a table that say how each feature's profile changes.

    ``statistics`` holds the saved arrays of ``artifacts.CHANGE_STATISTICS``,
    whose p-value is NaN for a feature that was not tested, and ``changing``
    marks the features whose profiles change.
    """
    untested = np.isnan(statistics["p_value"])
    codes = np.where(changing, 0, np.where(untested, 2, 1))
    return {
        "status": _CHANGE_STATUSES[codes],
        **{name: statistics[name] for name in CHANGE_STATISTICS},
    }


def marker_columns(
    method: str, statistics: Mapping[str, np.ndarray]
) -> dict[str, np.ndarray]:
    """Return the columns of a marker table that a search by ``method`` gives its features."""
    if method == "correlation":
        return dict(statistics)
    return change_columns(
        statistics, statistics["p_value_adjusted"] <= CHANGING_PROFILE_FDR
    )


class _PseudotimeAggregationIdentityCarrier:
    __slots__ = ("_feature_identity",)


@dataclass(frozen=True, slots=True, eq=False)
class FateMappingResult:
    """Fate probabilities loaded from an immutable artifact.

    The walk of a fate map is directed by a pseudotime, which ``pseudotime``
    names, or by a per-cell score, which ``direction`` names; the other is
    None.
    """

    ref: ArtifactRef
    graph: ArtifactRef
    pseudotime: ArtifactRef | None
    sink_labels_artifact: ArtifactRef
    cell_selection: ArtifactRef
    sink_labels: tuple[Any, ...]
    values: np.ndarray = field(repr=False)
    valid: np.ndarray = field(repr=False)
    direction: ArtifactRef | None = None

    def __post_init__(self) -> None:
        if (self.pseudotime is None) == (self.direction is None):
            raise ValueError(
                "A fate map is directed by either a pseudotime or a direction score"
            )
        if self.values.ndim != 2:
            raise ValueError("Fate probabilities must be two-dimensional")
        if self.valid.ndim != 1:
            raise ValueError("Fate validity must be one-dimensional")
        if self.values.shape[0] != self.valid.shape[0]:
            raise ValueError("Fate probabilities and validity rows must align")
        n_sinks = self.values.shape[1]
        if n_sinks != len(self.sink_labels):
            raise ValueError("Fate probability columns and sink labels must align")


@dataclass(frozen=True, slots=True, eq=False)
class PseudotimeScoreResult:
    """Pseudotime values loaded from an immutable artifact.

    ``component`` gives each cell's connected component of the graph,
    numbered by decreasing size, and ``component_sizes`` the components' cell
    counts, largest first; each component holds a cell. The ``valid`` cells
    form the scored component.
    """

    ref: ArtifactRef
    graph: ArtifactRef
    cell_selection: ArtifactRef
    values: np.ndarray = field(repr=False)
    valid: np.ndarray = field(repr=False)
    component: np.ndarray = field(repr=False)
    component_sizes: tuple[int, ...]

    def __post_init__(self) -> None:
        if self.values.ndim != 1 or self.valid.ndim != 1:
            raise ValueError("Pseudotime values and validity must be one-dimensional")
        if self.values.shape != self.valid.shape:
            raise ValueError("Pseudotime values and validity must have the same shape")
        component = np.asarray(self.component)
        if component.shape != self.values.shape:
            raise ValueError("Pseudotime components must align with the values")
        if component.dtype.kind not in "iu" or (
            component.size and int(component.min()) < 0
        ):
            raise ValueError("Pseudotime components must be non-negative integers")
        sizes = tuple(int(size) for size in self.component_sizes)
        if any(size < 1 for size in sizes):
            raise ValueError("Pseudotime component sizes must be positive")
        if list(sizes) != sorted(sizes, reverse=True):
            raise ValueError("Pseudotime component sizes must be largest first")
        if np.bincount(component).tolist() != list(sizes):
            raise ValueError("Pseudotime component sizes must count the components")
        valid = np.asarray(self.valid, dtype=bool)
        if valid.any() and not np.array_equal(
            valid, component == component[np.argmax(valid)]
        ):
            raise ValueError("Valid pseudotime cells must form one whole component")
        object.__setattr__(self, "component_sizes", sizes)


@dataclass(frozen=True, slots=True, eq=False)
class PotencyResult:
    """Potency scores loaded from an immutable artifact.

    Each array holds one value per cell of ``cell_selection``, in its order.
    ``potency`` is the rank in [0, 1] of the ``measure``, smoothed over
    ``graph`` when a graph smoothed it, and ``differentiation`` is one minus
    ``potency``, so it rises along the process and directs
    ``ds.trajectory.fate`` as it stands. ``signaling_entropy`` and ``ccat``
    hold both raw measures, unsmoothed, whichever of them ranks the cells.
    ``network`` names the network's source, version, file name and SHA-256
    digest; ``genes_matched`` counts the network genes that the assay's
    features matched, by ``matched_by`` (``"ensembl_id"`` or ``"symbol"``),
    and ``genes_used`` and ``edges_used`` the largest connected part of them,
    over which the scores were computed.
    """

    ref: ArtifactRef
    cell_selection: ArtifactRef
    graph: ArtifactRef | None
    measure: str
    smoothing: float | None
    species: str
    network: dict[str, str]
    genes_matched: int
    genes_used: int
    edges_used: int
    matched_by: str
    differentiation: np.ndarray = field(repr=False)
    potency: np.ndarray = field(repr=False)
    signaling_entropy: np.ndarray = field(repr=False)
    ccat: np.ndarray = field(repr=False)

    def __post_init__(self) -> None:
        names = ("differentiation", "potency", "signaling_entropy", "ccat")
        arrays = [np.asarray(getattr(self, name), dtype=np.float64) for name in names]
        if (
            any(array.ndim != 1 for array in arrays)
            or len({array.shape for array in arrays}) != 1
        ):
            raise ValueError("Potency arrays must be one-dimensional and align")
        if (self.graph is None) != (self.smoothing is None):
            raise ValueError(
                "A potency smoothed over a graph names both, and only then"
            )
        for name, array in zip(names, arrays, strict=True):
            object.__setattr__(self, name, read_only_copy(array))
        object.__setattr__(self, "network", dict(self.network))


@dataclass(frozen=True, slots=True, eq=False)
class PseudotimeMarkerResult:
    """Features associated with pseudotime, loaded from an immutable artifact.

    ``table`` has one row for every selected feature, in the order of the
    selection, with its ``feature_index``, ``feature_name`` and
    ``feature_id``. The columns after them depend on the ``method`` of the
    search. ``"correlation"`` gives ``r_value``, ``p_value`` and
    ``p_value_adjusted``. ``"any_shape"`` gives the ``status``,
    ``mean_expression``, ``p_value``, ``p_value_adjusted``,
    ``log2_fold_change`` and ``peak_pseudotime`` that
    :class:`PseudotimeAggregationResult` describes, where a feature is
    ``"not tested"`` when fewer than ``min_cells`` cells express it, or when
    its value is the same in every cell.
    """

    ref: ArtifactRef
    table: pd.DataFrame = field(repr=False)
    assay: str
    cell_selection: ArtifactRef
    feature_selection: ArtifactRef
    pseudotime: ArtifactRef
    method: str = "correlation"

    def __post_init__(self) -> None:
        if (
            not isinstance(self.feature_selection, ArtifactRef)
            or self.feature_selection.kind != "feature_selection"
            or self.feature_selection.scope != "assay"
            or self.feature_selection.assay != self.assay
        ):
            raise ValueError(
                "Pseudotime marker feature selection must belong to its assay"
            )
        required = _marker_table_columns(
            self.method,
            frozenset({"feature_index", "feature_name", "r_value", "p_value"}),
        )
        _require_table_columns(self.table, required, "Pseudotime marker")


@dataclass(frozen=True, slots=True, eq=False)
class PseudotimeAggregationResult(_PseudotimeAggregationIdentityCarrier):
    """Lazy pseudotime aggregation loaded from an immutable artifact.

    ``data`` holds the smoothed profiles of the features that have a module,
    features by bins, and ``feature_clusters`` their modules.

    ``table`` has one row for every selected feature, in the order of the
    selection, when ``n_clusters="auto"`` tested which features change along
    pseudotime, and is None for a number of modules. Its columns are:

    - ``feature_index``, ``feature_name`` and ``feature_id``.
    - ``status``: ``"changes"`` or ``"does not change"``, at a false discovery
      rate of 1%, or ``"not tested"`` for a feature whose mean expression is
      at most ``min_exp``, or whose value is the same in every cell.
    - ``mean_expression``: the mean of the normalized values over the scored
      cells.
    - ``p_value`` and ``p_value_adjusted``: the probability that noise alone
      makes the profile vary as much, and that probability adjusted by
      Benjamini-Hochberg over the tested features.
    - ``log2_fold_change``: the log2 ratio of the highest to the lowest value
      of the smoothed profile, which ``z_scale=False`` returns, after it is
      drawn toward its mean by the share of its variance that noise explains.
      It is 0 where noise explains all of it, and NaN for a profile that falls
      below zero, such as one of Pearson residuals. With
      ``log_transform=True`` the ratio is that of the values plus 1.
    - ``peak_pseudotime``: the mean pseudotime of the cells in the bin where
      the profile is highest.
    - ``module``: the feature's module, missing for a feature without one.

    The columns after ``mean_expression`` are NaN for features that were not
    tested.
    """

    ref: ArtifactRef
    data: ChunkedArray = field(repr=False)
    feature_indices: np.ndarray = field(repr=False)
    feature_clusters: np.ndarray = field(repr=False)
    assay: str
    cell_selection: ArtifactRef
    feature_selection: ArtifactRef
    pseudotime: ArtifactRef
    table: pd.DataFrame | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        if (
            not isinstance(self.feature_selection, ArtifactRef)
            or self.feature_selection.kind != "feature_selection"
            or self.feature_selection.scope != "assay"
            or self.feature_selection.assay != self.assay
        ):
            raise ValueError(
                "Pseudotime aggregation feature selection must belong to its assay"
            )
        if len(self.data.shape) != 2:
            raise ValueError("Pseudotime aggregation data must be two-dimensional")
        if self.feature_indices.ndim != 1 or self.feature_clusters.ndim != 1:
            raise ValueError("Feature indices and clusters must be one-dimensional")
        n_features = int(self.data.shape[0])
        if len(self.feature_indices) != n_features:
            raise ValueError("Feature indices do not align with aggregation rows")
        if len(self.feature_clusters) != n_features:
            raise ValueError("Feature clusters do not align with aggregation rows")
        if self.table is not None:
            _require_table_columns(
                self.table, _AGGREGATION_TABLE_COLUMNS, "Pseudotime-aggregation"
            )

    def _attach_feature_identity(
        self,
        names: np.ndarray,
        ids: np.ndarray,
    ) -> None:
        if hasattr(self, "_feature_identity"):
            raise RuntimeError("Frozen feature identity is already attached")
        identity = _PseudotimeAggregationFeatureIdentity(names=names, ids=ids)
        if identity.names.shape != (int(self.data.shape[0]),):
            raise ValueError(
                "Frozen feature identity does not align with aggregation rows"
            )
        object.__setattr__(self, "_feature_identity", identity)

    @property
    def feature_names(self) -> np.ndarray:
        """Frozen feature names aligned to the aggregation rows."""
        identity = getattr(self, "_feature_identity", None)
        if not isinstance(identity, _PseudotimeAggregationFeatureIdentity):
            raise RuntimeError(
                "Frozen feature names are available on results loaded with "
                "ds.trajectory.load_aggregation"
            )
        return identity.names

    @property
    def feature_ids(self) -> np.ndarray:
        """Frozen feature IDs aligned to the aggregation rows."""
        identity = getattr(self, "_feature_identity", None)
        if not isinstance(identity, _PseudotimeAggregationFeatureIdentity):
            raise RuntimeError(
                "Frozen feature IDs are available on results loaded with "
                "ds.trajectory.load_aggregation"
            )
        return identity.ids


_AGGREGATION_TABLE_COLUMNS = frozenset(
    {
        "feature_index",
        "feature_name",
        "feature_id",
        "status",
        *CHANGE_STATISTICS,
        "module",
    }
)
_LINEAGE_TABLE_COLUMNS = frozenset(
    {
        "feature_index",
        "feature_name",
        "feature_id",
        "lineage",
        "r_value",
        "p_value",
        "p_value_adjusted",
    }
)


def _marker_table_columns(method: str, correlations: frozenset[str]) -> frozenset[str]:
    """Return the columns that a marker table needs, ``correlations`` for a correlation search."""
    if method == "correlation":
        return correlations
    if method == "any_shape":
        return (correlations - {"r_value"}) | {"status", *CHANGE_STATISTICS}
    raise ValueError(
        f"The method of markers must be 'correlation' or 'any_shape', got {method!r}"
    )


def _require_assay_features(
    feature_selection: ArtifactRef, assay: str, label: str
) -> None:
    if (
        not isinstance(feature_selection, ArtifactRef)
        or feature_selection.kind != "feature_selection"
        or feature_selection.scope != "assay"
        or feature_selection.assay != assay
    ):
        raise ValueError(f"{label} feature selection must belong to its assay")


def _require_table_columns(
    table: pd.DataFrame, required: frozenset[str], label: str
) -> None:
    missing = required.difference(table.columns)
    if missing:
        raise ValueError(
            f"{label} table is missing columns: " + ", ".join(sorted(missing))
        )


@dataclass(frozen=True, slots=True, eq=False)
class LineageMarkerResult:
    """Fate-weighted associations of features with pseudotime, per lineage.

    ``table`` holds one row per tested or untested selected feature and
    lineage. Beside the feature and its ``lineage``, it has the columns that
    :class:`~cytearc.PseudotimeMarkerResult` describes for the ``method`` of the
    search, each for the cells of the lineage: with ``"any_shape"`` a
    feature's ``mean_expression`` weighs every cell by its fate probability,
    and ``"not tested"`` marks a feature whose expressing cells carry less
    than ``min_cells`` of that weight. For its ``log2_fold_change``, each bin
    of the profile is drawn toward the profile's mean by the noise of its own
    cells, because the bins at the end of a small lineage average few.

    ``effective_cells`` gives each lineage's Kish effective number of cells,
    which the p-values of correlations use.
    """

    ref: ArtifactRef
    table: pd.DataFrame = field(repr=False)
    assay: str
    lineages: tuple[Any, ...]
    effective_cells: np.ndarray = field(repr=False)
    cell_selection: ArtifactRef
    feature_selection: ArtifactRef
    fate: ArtifactRef
    method: str = "correlation"

    def __post_init__(self) -> None:
        _require_assay_features(self.feature_selection, self.assay, "Lineage-marker")
        _require_table_columns(
            self.table,
            _marker_table_columns(self.method, _LINEAGE_TABLE_COLUMNS),
            "Lineage-marker",
        )
        if self.effective_cells.shape != (len(self.lineages),):
            raise ValueError("Effective cell counts must align with the lineages")
        object.__setattr__(
            self, "effective_cells", read_only_copy(self.effective_cells)
        )


@dataclass(frozen=True, slots=True, eq=False)
class LineageDriverResult:
    """Correlations of features with each lineage's fate probability.

    ``table`` adds the Fisher-z confidence interval of each correlation,
    ``ci_low`` and ``ci_high``. ``n_cells`` counts the cells that were
    correlated, and ``driver_cells`` is the selection they were drawn from.
    """

    ref: ArtifactRef
    table: pd.DataFrame = field(repr=False)
    assay: str
    lineages: tuple[Any, ...]
    n_cells: int
    cell_selection: ArtifactRef
    driver_cells: ArtifactRef
    feature_selection: ArtifactRef
    fate: ArtifactRef

    def __post_init__(self) -> None:
        _require_assay_features(self.feature_selection, self.assay, "Lineage-driver")
        _require_table_columns(
            self.table,
            _LINEAGE_TABLE_COLUMNS | {"ci_low", "ci_high"},
            "Lineage-driver",
        )
        if self.n_cells < 1:
            raise ValueError("Lineage drivers need at least one correlated cell")


@dataclass(frozen=True, slots=True, eq=False)
class LineageAggregationResult:
    """Fate-weighted feature profiles along each lineage, with feature modules.

    ``data`` holds the retained features by lineages by bins. Each lineage's
    bins split its fate weight into equal parts along pseudotime;
    ``bin_pseudotime`` is the weighted mean pseudotime of each bin and
    ``lineage_weight`` each lineage's total weight.

    ``table`` has a row for every selected feature along each lineage, sorted
    by lineage, when ``n_clusters="auto"`` tested which features change along
    the lineages, and is None for a number of modules. Beside the feature and
    its ``lineage``, it has the columns that
    :class:`~cytearc.PseudotimeAggregationResult` describes, each for the
    cells of the lineage, with the sizes that :class:`LineageMarkerResult`
    describes. A feature is ``"not tested"`` along every lineage when its mean
    expression over the scored cells is at most ``min_exp``, and along one
    lineage when no cell of that lineage expresses it. The ``module`` is that of the
    feature's profiles along all lineages together. It is the same in each of
    the feature's rows, also those of lineages along which it does not
    change, and missing for a feature that changes along none.
    """

    ref: ArtifactRef
    data: np.ndarray = field(repr=False)
    feature_indices: np.ndarray = field(repr=False)
    feature_clusters: np.ndarray = field(repr=False)
    feature_names: np.ndarray = field(repr=False)
    feature_ids: np.ndarray = field(repr=False)
    lineages: tuple[Any, ...]
    bin_pseudotime: np.ndarray = field(repr=False)
    lineage_weight: np.ndarray = field(repr=False)
    assay: str
    cell_selection: ArtifactRef
    feature_selection: ArtifactRef
    fate: ArtifactRef
    table: pd.DataFrame | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        _require_assay_features(
            self.feature_selection, self.assay, "Lineage-aggregation"
        )
        if self.table is not None:
            _require_table_columns(
                self.table,
                _AGGREGATION_TABLE_COLUMNS | {"lineage"},
                "Lineage-aggregation",
            )
        if self.data.ndim != 3 or self.data.shape[1] != len(self.lineages):
            raise ValueError("Lineage profiles must be features by lineages by bins")
        n_features = self.data.shape[0]
        for name in ("feature_indices", "feature_clusters", "feature_names"):
            if getattr(self, name).shape != (n_features,):
                raise ValueError(f"{name} does not align with the profiles")
        if self.feature_ids.shape != (n_features,):
            raise ValueError("feature_ids does not align with the profiles")
        if self.bin_pseudotime.shape != self.data.shape[1:]:
            raise ValueError("Bin pseudotime must be lineages by bins")
        if self.lineage_weight.shape != (len(self.lineages),):
            raise ValueError("Lineage weights must align with the lineages")
        for name in (
            "data",
            "feature_indices",
            "feature_clusters",
            "feature_names",
            "feature_ids",
            "bin_pseudotime",
            "lineage_weight",
        ):
            object.__setattr__(self, name, read_only_copy(getattr(self, name)))


@dataclass(frozen=True, slots=True, eq=False)
class CurveProjection:
    """Positions of cells on lineage curves.

    Each array is cells by lineages. ``progress`` is the rank of the nearest
    curve point, from zero at the start to one at the sink; ``pseudotime``
    the curve's fitted pseudotime there; and ``distance`` the Euclidean
    distance to it.
    """

    lineages: tuple[Any, ...]
    progress: np.ndarray = field(repr=False)
    pseudotime: np.ndarray = field(repr=False)
    distance: np.ndarray = field(repr=False)

    def __post_init__(self) -> None:
        expected = self.progress.shape
        if len(expected) != 2 or expected[1] != len(self.lineages):
            raise ValueError("Curve positions must be rows by lineages")
        if self.pseudotime.shape != expected or self.distance.shape != expected:
            raise ValueError("Curve positions must be rows by lineages")
        for name in ("progress", "pseudotime", "distance"):
            object.__setattr__(self, name, read_only_copy(getattr(self, name)))


@dataclass(frozen=True, slots=True, eq=False)
class LineageCurvesResult:
    """Fate-weighted curves through reduced coordinates, one per lineage.

    ``points`` holds lineages by points by dimensions in the space of
    ``coordinates``, and ``curve_pseudotime`` the fitted pseudotime of each
    point. ``progress`` and ``distance`` place every scored cell on every
    curve, cells by lineages, and ``weights`` holds the fate probability
    with which each cell weighed in each curve's fit; unscored cells hold
    NaN and a false ``valid``.
    """

    ref: ArtifactRef
    fate: ArtifactRef
    coordinates: ArtifactRef
    cell_selection: ArtifactRef
    lineages: tuple[Any, ...]
    points: np.ndarray = field(repr=False)
    curve_pseudotime: np.ndarray = field(repr=False)
    progress: np.ndarray = field(repr=False)
    distance: np.ndarray = field(repr=False)
    weights: np.ndarray = field(repr=False)
    valid: np.ndarray = field(repr=False)

    def __post_init__(self) -> None:
        n_lineages = len(self.lineages)
        if self.points.ndim != 3 or self.points.shape[0] != n_lineages:
            raise ValueError("Curve points must be lineages by points by dimensions")
        if self.points.shape[1] < 2:
            raise ValueError("Each curve needs at least two points")
        if self.curve_pseudotime.shape != self.points.shape[:2]:
            raise ValueError("Curve pseudotime must be lineages by points")
        if self.valid.ndim != 1:
            raise ValueError("Curve validity must be one-dimensional")
        expected = (self.valid.shape[0], n_lineages)
        if self.progress.shape != expected or self.distance.shape != expected:
            raise ValueError("Cell positions must be cells by lineages")
        if self.weights.shape != expected:
            raise ValueError("Cell weights must be cells by lineages")
        for name in (
            "points",
            "curve_pseudotime",
            "progress",
            "distance",
            "weights",
            "valid",
        ):
            object.__setattr__(self, name, read_only_copy(getattr(self, name)))

    @property
    def curve_progress(self) -> np.ndarray:
        """The rank of each curve point, from zero to one."""
        return np.linspace(0.0, 1.0, self.points.shape[1])

    def project(self, coordinates: np.ndarray, *, nthreads: int = 1) -> CurveProjection:
        """Place rows of coordinates on every curve.

        ``coordinates`` must lie in the space the curves were fitted in, with
        one column per dimension of ``points``, such as rows of the same
        reduction for cells that were not scored. Rows are projected in
        parallel over ``nthreads`` threads.

        Raises:
            ValueError: If the coordinates are not finite or have the wrong
                number of dimensions.
        """
        rows = np.asarray(coordinates, dtype=np.float64)
        if rows.ndim != 2 or rows.shape[1] != self.points.shape[2]:
            raise ValueError(
                f"coordinates must have {self.points.shape[2]} columns, one per "
                "curve dimension"
            )
        if not np.isfinite(rows).all():
            raise ValueError("coordinates must be finite")
        progress = self.curve_progress
        n_lineages = len(self.lineages)
        positions = np.empty((rows.shape[0], n_lineages), dtype=np.float64)
        distances = np.empty_like(positions)
        pseudotime = np.empty_like(positions)
        for lineage in range(n_lineages):
            position, distance = project_onto_curve(
                rows, self.points[lineage], progress, nthreads=nthreads
            )
            positions[:, lineage] = position
            distances[:, lineage] = distance
            pseudotime[:, lineage] = curve_values_at(
                position, progress, self.curve_pseudotime[lineage]
            )
        return CurveProjection(
            lineages=self.lineages,
            progress=positions,
            pseudotime=pseudotime,
            distance=distances,
        )


def _check_cluster_tree(tree: "ClusterTree | LineageTreeResult", label: str) -> None:
    """Check that a tree's sizes, means and edges fit its clusters, and freeze its arrays."""
    n_clusters = len(tree.clusters)
    if tree.sizes.shape != (n_clusters,):
        raise ValueError("Cluster sizes must align with the clusters")
    if tree.means.ndim != 2 or tree.means.shape[0] != n_clusters:
        raise ValueError("Cluster means must be clusters by dimensions")
    _require_table_columns(tree.edges, frozenset({"source", "target", "length"}), label)
    if len(tree.edges) != n_clusters - 1:
        raise ValueError("A tree over n clusters has n - 1 edges")
    for name in ("sizes", "means"):
        object.__setattr__(tree, name, read_only_copy(getattr(tree, name)))


@dataclass(frozen=True, slots=True, eq=False)
class ClusterTree:
    """A minimum spanning tree over clusters and the lineages it proposes, built without a store.

    :func:`~cytearc.trajectory.build_cluster_tree` returns it, with the
    fields of the :class:`~cytearc.trajectory.LineageTreeResult` that
    ``ds.trajectory.lineage_tree`` saves, less the artifacts that a saved
    tree records. ``clusters`` holds the cluster labels in their natural
    order, ``sizes`` the cells of each cluster and ``means`` its mean
    coordinates. ``edges`` lists the tree's edges by cluster label with
    their Slingshot distance. ``leaves`` are clusters joined to one other
    cluster; with a root, ``lineages`` are the paths from it to the other
    leaves. Leaves are candidates for sinks, not discovered fates: a tree
    must join every cluster, so similar terminal clusters can be chained.
    """

    clusters: tuple[Any, ...]
    sizes: np.ndarray = field(repr=False)
    means: np.ndarray = field(repr=False)
    edges: pd.DataFrame = field(repr=False)
    root: Any
    ends: tuple[Any, ...]
    leaves: tuple[Any, ...]
    lineages: tuple[tuple[Any, ...], ...]

    def __post_init__(self) -> None:
        _check_cluster_tree(self, "Cluster-tree")

    @property
    def candidate_sinks(self) -> tuple[Any, ...]:
        """Leaves other than the root, the clusters to check as sinks."""
        return tuple(leaf for leaf in self.leaves if not bool(leaf == self.root))


@dataclass(frozen=True, slots=True, eq=False)
class LineageTreeResult:
    """A minimum spanning tree over clusters and the lineages it proposes.

    ``edges`` lists the tree's edges by cluster label with their Slingshot
    distance. ``leaves`` are clusters joined to one other cluster; with a
    root, ``lineages`` are the paths from it to the other leaves. Leaves are
    candidates for sinks, not discovered fates: a tree must join every
    cluster, so similar terminal clusters can be chained.
    """

    ref: ArtifactRef
    labels: ArtifactRef
    coordinates: ArtifactRef
    cell_selection: ArtifactRef
    clusters: tuple[Any, ...]
    sizes: np.ndarray = field(repr=False)
    means: np.ndarray = field(repr=False)
    edges: pd.DataFrame = field(repr=False)
    root: Any
    ends: tuple[Any, ...]
    leaves: tuple[Any, ...]
    lineages: tuple[tuple[Any, ...], ...]

    def __post_init__(self) -> None:
        _check_cluster_tree(self, "Lineage-tree")

    @property
    def candidate_sinks(self) -> tuple[Any, ...]:
        """Leaves other than the root, the clusters to check as sinks."""
        return tuple(leaf for leaf in self.leaves if not bool(leaf == self.root))


@dataclass(frozen=True, slots=True, eq=False)
class LineageMembershipResult:
    """Which lineages each cell follows, and where each pair of lineages parts.

    ``labels`` names, for each cell of ``cell_selection``, what it follows:
    the text of one lineage's sink label, ``"shared"`` for several lineages,
    or ``"none"``. ``members`` holds the lineages that each cell follows,
    cells by lineages, and unscored cells follow none with a false
    ``valid``. ``distance_limits`` holds, lineages by bins of progress, the
    farthest distance from each curve that lies on it. ``branch_points``
    holds one row per pair of lineages in their order: ``first`` and
    ``second``, the ``pseudotime`` at which they part, the
    ``first_progress`` and ``second_progress`` there on their curves, and
    the ``shared_cells`` and ``parted_cells`` that place the split. A pair
    that never shares a cell, never parts, or whose shared cells do not come
    before its parted cells has no branch point and holds NaN.
    ``trunk_probabilities`` holds, for each graph component that holds sink
    cells of the lineages, indexed by its ``component`` number, each
    lineage's trunk probability there: its mean probability over the
    earliest tenth of the component's cells outside the sinks. It is NaN
    where the component holds none of the lineage's sink cells, or no cell
    outside the sinks.
    """

    ref: ArtifactRef
    curves: ArtifactRef
    cell_selection: ArtifactRef
    lineages: tuple[Any, ...]
    labels: np.ndarray = field(repr=False)
    members: np.ndarray = field(repr=False)
    valid: np.ndarray = field(repr=False)
    distance_limits: np.ndarray = field(repr=False)
    branch_points: pd.DataFrame = field(repr=False)
    trunk_probabilities: pd.DataFrame = field(repr=False)

    def __post_init__(self) -> None:
        n_lineages = len(self.lineages)
        if self.valid.ndim != 1:
            raise ValueError("Membership validity must be one-dimensional")
        n_cells = self.valid.shape[0]
        if self.labels.shape != (n_cells,):
            raise ValueError("Membership labels must hold one label per cell")
        if self.members.shape != (n_cells, n_lineages):
            raise ValueError("Membership must be cells by lineages")
        if self.distance_limits.ndim != 2 or (
            self.distance_limits.shape[0] != n_lineages
        ):
            raise ValueError("Distance limits must be lineages by bins")
        _require_table_columns(
            self.branch_points, frozenset(BRANCH_POINT_COLUMNS), "Branch-point"
        )
        if len(self.branch_points) != n_lineages * (n_lineages - 1) // 2:
            raise ValueError("Branch points need one row per pair of lineages")
        if (
            list(self.trunk_probabilities.columns) != list(self.lineages)
            or self.trunk_probabilities.empty
        ):
            raise ValueError(
                "Trunk probabilities need one column per lineage and a row per "
                "graph component"
            )
        for name in ("labels", "members", "valid", "distance_limits"):
            object.__setattr__(self, name, read_only_copy(getattr(self, name)))


#: The columns of a state search's table, one row per state.
STATE_TABLE_COLUMNS = (
    "label",
    "role",
    "cells",
    "cell_share",
    "walk_share",
    "enrichment",
    "stability",
    "direction",
)


@dataclass(frozen=True, slots=True, eq=False)
class TrajectoryStatesResult:
    """The initial, intermediate and terminal states of a walk, loaded from an artifact.

    ``names`` lists the states in the order of the walk, earliest mean
    direction first. ``labels`` gives, for each cell of ``cell_selection``,
    the state whose most likely cells it is among, missing elsewhere, and
    ``memberships`` each cell's membership in each state, cells by states,
    in float32 as stored, NaN outside the ``valid`` cells that the search
    covered. ``coarse_transitions`` is the walk between the states, each row
    summing to one. ``table`` holds one row per state: the ``label`` that
    most of its cells hold, which its name repeats with a suffix where
    states share one, None without labels; its ``role``, the ``cells``
    that its name marks, its ``cell_share``, the mean of its memberships,
    its ``walk_share``, its share of a long walk's time, their ratio
    ``enrichment``, its ``stability``, the probability that one step of the
    walk stays in it, and its mean ``direction`` score rescaled to [0, 1].
    The first state is the initial one, and each other state whose
    enrichment exceeds one is terminal. ``eigenvalues`` holds the walk's
    ``n_states + 1`` leading eigenvalues, largest real part first, and
    ``crispness`` how little the states overlap, from 0 to 1.
    """

    ref: ArtifactRef
    graph: ArtifactRef
    direction: ArtifactRef
    cell_selection: ArtifactRef
    labels_artifact: ArtifactRef | None
    names: tuple[str, ...]
    labels: pd.Categorical = field(repr=False)
    memberships: np.ndarray = field(repr=False)
    valid: np.ndarray = field(repr=False)
    coarse_transitions: np.ndarray = field(repr=False)
    table: pd.DataFrame = field(repr=False)
    eigenvalues: np.ndarray = field(repr=False)
    crispness: float

    def __post_init__(self) -> None:
        n_states = len(self.names)
        if n_states < 2 or len(set(self.names)) != n_states:
            raise ValueError("A state search names at least two distinct states")
        valid = np.asarray(self.valid, dtype=bool)
        if valid.ndim != 1:
            raise ValueError("State validity must be one-dimensional")
        if np.shape(self.memberships) != (valid.shape[0], n_states):
            raise ValueError("State memberships must be cells by states")
        if len(self.labels) != valid.shape[0] or list(self.labels.categories) != list(
            self.names
        ):
            raise ValueError("State labels must name a state of each labeled cell")
        if np.shape(self.coarse_transitions) != (n_states, n_states):
            raise ValueError("The coarse transitions must be states by states")
        if list(self.table.index) != list(self.names) or list(
            self.table.columns
        ) != list(STATE_TABLE_COLUMNS):
            raise ValueError("The state table needs one row per state and its columns")
        if np.shape(self.eigenvalues) != (n_states + 1,):
            raise ValueError("A state search holds n_states + 1 eigenvalues")
        object.__setattr__(self, "valid", read_only_copy(valid))
        for name in ("memberships", "coarse_transitions", "eigenvalues"):
            object.__setattr__(
                self, name, read_only_copy(np.asarray(getattr(self, name)))
            )

    @property
    def initial(self) -> str:
        """The name of the initial state, the one that the direction places earliest."""
        return str(self.names[0])

    @property
    def terminal(self) -> list[str]:
        """The names of the terminal states, in the order of the walk, to pass to ``fate`` as ``sinks``."""
        return [
            str(name) for name in self.table.index[self.table["role"] == "terminal"]
        ]
