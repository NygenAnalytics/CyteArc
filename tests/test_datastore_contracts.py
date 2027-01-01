import inspect
import pydoc

import pytest

from cytearc.datastore.artifact_accessor import ArtifactAccessor
from cytearc.datastore.base_datastore import BaseDataStore
from cytearc.datastore.datastore import DataStore
from cytearc.datastore.graph_datastore import GraphDataStore
from cytearc.datastore.mapping_datastore import MappingDatastore
from cytearc.datastore.namespaces import (
    ClonesAccessor,
    ClustersAccessor,
    CompareAccessor,
    EmbeddingsAccessor,
    FeaturesAccessor,
    GraphAccessor,
    ImputationAccessor,
    IntegrationAccessor,
    MappingAccessor,
    MarkersAccessor,
    PerturbationAccessor,
    QcAccessor,
    ReductionAccessor,
    RegulonsAccessor,
    RepertoireAccessor,
    ScoresAccessor,
    TrajectoryAccessor,
    VariantsAccessor,
)
from tests.signature_contracts import signature_digest


_METHODS = {
    BaseDataStore: {
        "__init__": BaseDataStore.__init__,
        "get_cell_vals": BaseDataStore.get_cell_vals,
        "inspect_artifact": ArtifactAccessor.inspect,
        "lineage": ArtifactAccessor.lineage,
        "list_artifacts": ArtifactAccessor.list,
        "load_artifact": ArtifactAccessor.load,
        "load_cell_values": ArtifactAccessor.load_values,
        "snapshot_cell_selection": BaseDataStore.snapshot_cell_selection,
        "snapshot_cluster_labels": BaseDataStore.snapshot_cluster_labels,
        "summary": BaseDataStore.summary,
    },
    GraphDataStore: {
        "__init__": GraphDataStore.__init__,
        "build_ann_index": GraphAccessor.ann_index,
        "build_connectivity_map": GraphAccessor.connectivity,
        "build_embedding_initialization": EmbeddingsAccessor.initialization,
        "build_mapping_reference": MappingAccessor.build_reference,
        "get_imputed": ImputationAccessor.compute_imputed,
        "get_mapping_reference": MappingAccessor.load_reference,
        "integrate_assays": IntegrationAccessor.modalities,
        "load_diffusion_operator": ImputationAccessor.load_diffusion,
        "load_graph": GraphAccessor.load,
        "query_neighbors": GraphAccessor.neighbors,
        "run_fate_mapping": TrajectoryAccessor.fate,
        "run_leiden_clustering": ClustersAccessor.leiden,
        "run_lsi": ReductionAccessor.lsi,
        "run_custom_reduction": ReductionAccessor.custom,
        "run_harmony": ReductionAccessor.harmony,
        "run_normalization": FeaturesAccessor.normalize,
        "run_paris_clustering": ClustersAccessor.paris,
        "run_pca": ReductionAccessor.pca,
        "run_diffusion_operator": ImputationAccessor.diffusion,
        "run_pseudotime_scoring": TrajectoryAccessor.pseudotime,
        "run_tsne": EmbeddingsAccessor.tsne,
        "run_umap": EmbeddingsAccessor.umap,
    },
    MappingDatastore: {
        "get_label_transfer": MappingAccessor.load_label_transfer,
        "get_mapping_result": MappingAccessor.load_result,
        "get_mapping_score": MappingAccessor.compute_scores,
        "run_label_transfer": MappingAccessor.transfer_labels,
        "run_mapping": MappingAccessor.run,
    },
    DataStore: {
        "__init__": DataStore.__init__,
        "add_grouped_assay": DataStore.add_grouped_assay,
        "add_melded_assay": DataStore.add_melded_assay,
        "auto_filter_cells": QcAccessor.auto_filter,
        "calc_membership_strength": ClustersAccessor.membership_strength,
        "discard_interrupted_assay": DataStore.discard_interrupted_assay,
        "export_markers_to_csv": MarkersAccessor.export_csv,
        "filter_cells": QcAccessor.filter,
        "get_assay": DataStore.get_assay,
        "get_enrichment": ScoresAccessor.load,
        "get_markers": MarkersAccessor.load,
        "make_bulk": CompareAccessor.compute_bulk,
        "select_all_features": FeaturesAccessor.universe,
        "select_hvgs": FeaturesAccessor.hvgs,
        "select_prevalent_peaks": FeaturesAccessor.prevalent_peaks,
        "metric_clisi": IntegrationAccessor.compute_clisi,
        "metric_cluster_separability": IntegrationAccessor.compute_cluster_separability,
        "metric_graph_connectivity": IntegrationAccessor.compute_graph_connectivity,
        "metric_graph_silhouette": IntegrationAccessor.compute_graph_silhouette,
        "metric_ilisi": IntegrationAccessor.compute_ilisi,
        "metric_label_concordance": ClustersAccessor.compute_concordance,
        "metric_proportional_batch_mixing": IntegrationAccessor.compute_batch_mixing,
        "resolve_features": FeaturesAccessor.resolve,
        "run_aucell": ScoresAccessor.aucell,
        "run_cell_cycle_scoring": ScoresAccessor.cell_cycle,
        "run_doublet_detection": QcAccessor.doublets,
        "run_feature_percentage": QcAccessor.feature_percentage,
        "run_hto_demultiplexing": QcAccessor.hto_demultiplexing,
        "run_marker_search": MarkersAccessor.search,
        "run_pseudotime_aggregation": TrajectoryAccessor.aggregation,
        "run_pseudotime_marker_search": TrajectoryAccessor.markers,
        "run_waggr": ScoresAccessor.waggr,
        "select_cells": DataStore.select_cells,
        "select_detected_features": FeaturesAccessor.detected,
        "select_measured_cells": DataStore.select_measured_cells,
        "set_feature_selection": FeaturesAccessor.snapshot,
        "show_zarr_tree": DataStore.show_zarr_tree,
        "smart_label": ClustersAccessor.relabel_by_overlap,
        "to_anndata": DataStore.to_anndata,
        "import_coordinates": ReductionAccessor.import_coordinates,
    },
    ArtifactAccessor: {
        "find": ArtifactAccessor.find,
        "prune_incomplete": ArtifactAccessor.prune_incomplete,
    },
}

# Keep the existing digest keys so moving a method cannot hide a signature change.
_SIGNATURE_DIGESTS = {
    # Base and inherited graph constructors accept DataStore's optional setup values.
    # min_features_per_cell is int | None: None applies 10 on a store's first
    # writable open, and later opens never filter. load_cell_values takes
    # ref: ArtifactRef | CellField, and the keyword-only cell_ids: bool = True.
    # source_storage_options is dict[str, Any] | None, since a mount takes the
    # options of its one source and a composite a dict of them by source name.
    BaseDataStore: "d411462caec24cafbac481213b92e7a94031f732bb006b84d832e67a74caab56",
    # run_leiden_clustering gained the native backend: backend is now
    # Literal["cytearc", "igraph", "leidenalg"] with the default "cytearc".
    # The inherited constructor takes min_features_per_cell: int | None.
    # build_ann_index defaults to ann_efc=200, ann_ef=200, and ann_m=24, and
    # query_neighbors gained the keyword ann_ef: int | None = None.
    # run_pseudotime_scoring's component_policy is Literal["largest",
    # "sources", "error"], and it gained the keyword-only solver_tol:
    # float | None = None and max_iterations: int | None = None, then
    # method: Literal["untruncated", "truncated"] = "untruncated", with
    # n_singular_vals: int | None = None and random_seed: int | None = None,
    # which only method="truncated" takes, then the keyword-only cells:
    # ArtifactRef | None = None, some of the graph's cells to score.
    # get_imputed takes feature_name: str | FeatureRef | Sequence[str |
    # FeatureRef] | np.ndarray | pd.Series. The inherited constructor takes
    # source_storage_options: dict[str, Any] | None. run_fate_mapping takes
    # pseudotime: ArtifactRef | None = None and sink_labels: ArtifactRef |
    # None = None, and the keyword-only graph: ArtifactRef | None = None and
    # direction: ArtifactRef | pd.Series | None = None after sinks, so a
    # per-cell score keyed by cell ID can direct the walk. ss_vec is a
    # pd.Series | None, and the UMAP, t-SNE and LocalMAP initialization an
    # ArtifactRef | pd.DataFrame, each keyed by cell ID.
    GraphDataStore: "acb38b1b0bca76685e5446ca82606f183fa3c95a50b7f361c25b5852ded46ea7",
    # run_mapping gained the keyword-only feature_key: Literal["ids",
    # "names"] = "ids" after missing_feature_policy. get_mapping_score
    # takes target_groups: pd.Series | None, keyed by cell ID.
    MappingDatastore: "5af43f262bc00812accf1673e1e0231ed4d343a42b51bd65fdce00e3615d9ee8",
    # run_hto_demultiplexing gained the keyword-only positive_quantile: float
    # with the default 0.99, then hashtags: Sequence[str] | Mapping[str,
    # Sequence[str]] | None = None and sample_column: str | None = None after
    # it. auto_filter_cells gained the keyword-only
    # metric_policies: dict[str, dict[str, str]] | None with the default None.
    # to_anndata gained the keyword-only cell_selection, obsm, obs, graph, and
    # dtype, each None by default, reduction.import_coordinates is new, and
    # min_features_per_cell: int | None = None. select_hvgs gained flavor,
    # batch, span, theta, and clip, and its min_cells defaults to None, the
    # flavor's own default. get_markers and export_markers_to_csv take
    # min_score: float | None = None, min_frac_exp: float | None = 0.2,
    # min_auc: float | None = 0.6, max_p_adj: float | None = 0.05, and
    # sort_by: MarkerSortKey = "score"; make_bulk gained the keyword-only
    # remove_empty_columns: bool = True, then returns a BulkProfiles record,
    # with count_detected: bool = False in place of return_fraction and
    # without return_n_cells. run_doublet_detection gained sample_column,
    # expected_doublet_rate, and threshold, with new defaults for the parent
    # pool, simulation_ratio, heterotypic_fraction, save_k, smoothing_t, and
    # normalize_scores; select_cells gained value. source_storage_options is
    # dict[str, Any] | None: a mount's source options, or a composite's by name.
    # run_pseudotime_aggregation takes n_neighbors: int | None = None, 11 with a
    # number of modules, in place of n_neighbours, n_clusters: int |
    # Literal["auto"] = 10, and max_module_correlation: float | None = None.
    # to_anndata gained the keyword-only cell_order: CellOrder =
    # "source", "source" or "stored". run_pseudotime_marker_search gained
    # method: Literal["correlation", "any_shape"] = "correlation".
    DataStore: "ae182b279cfcf0fd496f330a38c2a6d794f0b9cabefdf053ad02c981fafd25ba",
    # artifacts.prune_incomplete(*, dry_run: bool = True) -> list[str] was added.
    ArtifactAccessor: "6d4befabbbc91b00684038f44e0b3063905c84437587be0994c26370efa2570c",
}


_ACCESSORS = {
    "artifacts": ArtifactAccessor,
    "clones": ClonesAccessor,
    "clusters": ClustersAccessor,
    "compare": CompareAccessor,
    "embeddings": EmbeddingsAccessor,
    "features": FeaturesAccessor,
    "graph": GraphAccessor,
    "imputation": ImputationAccessor,
    "integration": IntegrationAccessor,
    "mapping": MappingAccessor,
    "markers": MarkersAccessor,
    "perturbation": PerturbationAccessor,
    "qc": QcAccessor,
    "reduction": ReductionAccessor,
    "regulons": RegulonsAccessor,
    "repertoire": RepertoireAccessor,
    "scores": ScoresAccessor,
    "trajectory": TrajectoryAccessor,
    "variants": VariantsAccessor,
}
_NAMESPACE_METHODS = [
    (namespace, accessor, name, method)
    for namespace, accessor in _ACCESSORS.items()
    for name, method in vars(accessor).items()
    if not name.startswith("_") and inspect.isfunction(method)
]


def test_datastore_namespace_bindings_cover_all_moved_methods_and_find():
    # reduction.import_coordinates, artifacts.prune_incomplete, the five
    # ambient RNA methods of qc, and qc.call_cells, qc.load_cell_calls, and
    # qc.barcode_ranks joined the moved methods and find, then the ten
    # lineage methods of trajectory: lineage_markers, drivers,
    # lineage_aggregation, curves, and lineage_tree with their loaders, then
    # perturbation.import_guide_calls and perturbation.load_guide_calls, then
    # perturbation.call_guides and perturbation.load_guide_thresholds, then
    # perturbation.labels and perturbation.load_labels, then
    # perturbation.efficiency and perturbation.load_efficiency, then
    # perturbation.edistance and perturbation.load_edistance, then
    # perturbation.signature and perturbation.load_signature, then
    # perturbation.mixscape and perturbation.load_mixscape, then
    # perturbation.associations and perturbation.load_associations, then
    # perturbation.profiles, perturbation.load_profiles, perturbation.cluster
    # and perturbation.load_clusters, then clones.import_clones,
    # clones.from_column, clones.load_clones and clones.export_clones, then
    # clones.expansion, clones.load_expansion, clones.diversity and
    # clones.rarefaction, then clones.overlap and clones.track, then
    # clones.coupling, clones.fate_bias and clones.load_fate_bias, then
    # repertoire.import_receptors and repertoire.load_receptors, then
    # repertoire.clonotypes and repertoire.load_clonotypes, then
    # repertoire.gene_usage and repertoire.spectratype, then
    # repertoire.export_airr, then clones.import_barcodes and
    # clones.load_barcodes, then clones.barcode_clones, then
    # variants.import_counts and variants.load_counts, then
    # variants.informative, variants.load_informative and
    # variants.frequency_clones,
    # then variants.genotypes, variants.load_genotypes and
    # variants.genotype_clones, then clones.import_alleles,
    # clones.load_alleles and clones.export_characters, then
    # clones.allele_clones, then clones.import_phylogeny,
    # clones.load_phylogeny and clones.phylogeny_clones, then
    # clusters.connectivity, then trajectory.curves_in_layout, then
    # regulons.specificity and regulons.connection_specificity, then
    # trajectory.lineage_membership, trajectory.load_lineage_membership and
    # trajectory.branch_cells, then scores.potency and scores.load_potency,
    # then embeddings.localmap, then trajectory.states and
    # trajectory.load_states, then trajectory.plan, then clusters.metacells,
    # then regulons.varying_genes.
    assert len(_NAMESPACE_METHODS) == 167
    assert {
        "import_receptors",
        "load_receptors",
        "clonotypes",
        "load_clonotypes",
        "gene_usage",
        "spectratype",
        "export_airr",
    } == {
        name
        for namespace, _, name, _ in _NAMESPACE_METHODS
        if namespace == "repertoire"
    }
    assert {
        "import_counts",
        "load_counts",
        "informative",
        "load_informative",
        "frequency_clones",
        "genotypes",
        "load_genotypes",
        "genotype_clones",
    } == {
        name for namespace, _, name, _ in _NAMESPACE_METHODS if namespace == "variants"
    }
    assert {
        "import_clones",
        "from_column",
        "load_clones",
        "export_clones",
        "expansion",
        "load_expansion",
        "diversity",
        "rarefaction",
        "overlap",
        "track",
        "coupling",
        "fate_bias",
        "load_fate_bias",
        "import_barcodes",
        "load_barcodes",
        "barcode_clones",
        "import_alleles",
        "load_alleles",
        "export_characters",
        "allele_clones",
        "import_phylogeny",
        "load_phylogeny",
        "phylogeny_clones",
    } == {name for namespace, _, name, _ in _NAMESPACE_METHODS if namespace == "clones"}
    assert {
        "import_guide_calls",
        "load_guide_calls",
        "call_guides",
        "load_guide_thresholds",
        "labels",
        "load_labels",
        "efficiency",
        "load_efficiency",
        "edistance",
        "load_edistance",
        "signature",
        "load_signature",
        "mixscape",
        "load_mixscape",
        "associations",
        "load_associations",
        "profiles",
        "load_profiles",
        "cluster",
        "load_clusters",
    } == {
        name
        for namespace, _, name, _ in _NAMESPACE_METHODS
        if namespace == "perturbation"
    }
    assert {
        "lineage_markers",
        "load_lineage_markers",
        "drivers",
        "load_drivers",
        "lineage_aggregation",
        "load_lineage_aggregation",
        "curves",
        "load_curves",
        "curves_in_layout",
        "lineage_tree",
        "load_lineage_tree",
        "lineage_membership",
        "load_lineage_membership",
        "branch_cells",
        "states",
        "load_states",
        "plan",
    } <= {
        name
        for namespace, _, name, _ in _NAMESPACE_METHODS
        if namespace == "trajectory"
    }
    assert {"call_cells", "load_cell_calls", "barcode_ranks"} <= {
        name for namespace, _, name, _ in _NAMESPACE_METHODS if namespace == "qc"
    }


@pytest.mark.parametrize(
    ("namespace", "accessor", "name", "method"),
    _NAMESPACE_METHODS,
    ids=[f"{namespace}.{name}" for namespace, _, name, _ in _NAMESPACE_METHODS],
)
def test_datastore_namespace_binding_preserves_entry_contract(
    namespace, accessor, name, method
):
    entry = getattr(DataStore, f"_{namespace}_{name}")
    assert method.__wrapped__ is entry
    assert method.__annotations__ == entry.__annotations__
    assert method.__doc__ == entry.__doc__
    assert inspect.signature(method) == inspect.signature(entry)

    store = object.__new__(DataStore)
    bound = getattr(getattr(store, namespace), name)
    assert isinstance(bound.__self__, accessor)
    assert bound.__self__._store is store
    assert inspect.signature(bound) == inspect.signature(entry).replace(
        parameters=list(inspect.signature(entry).parameters.values())[1:]
    )


@pytest.mark.parametrize(
    ("namespace", "accessor", "name", "method"),
    _NAMESPACE_METHODS,
    ids=[f"{namespace}.{name}" for namespace, _, name, _ in _NAMESPACE_METHODS],
)
def test_datastore_namespace_methods_show_public_names(
    namespace, accessor, name, method
):
    assert method.__name__ == name
    assert method.__qualname__ == f"{accessor.__qualname__}.{name}"
    assert method.__module__ == accessor.__module__
    bound = getattr(getattr(object.__new__(DataStore), namespace), name)
    assert repr(bound).startswith(f"<bound method {accessor.__qualname__}.{name} ")
    help_lines = pydoc.render_doc(bound, renderer=pydoc.plaintext).splitlines()
    assert help_lines[0] == (
        f"Python Library Documentation: method {name} in module {accessor.__module__}"
    )
    assert help_lines[2].startswith(f"{name}(")


def test_datastore_namespace_dispatch_honors_subclass_overrides():
    class RnaStore(DataStore):
        def _features_resolve(self, assay, features):
            if assay != "RNA":
                raise ValueError("This store requires the RNA assay")
            return super()._features_resolve(assay, features)

    store = object.__new__(RnaStore)
    with pytest.raises(ValueError, match="This store requires the RNA assay"):
        store.features.resolve("ATAC", None)
    with pytest.raises(TypeError, match="features must be an ArtifactRef"):
        store.features.resolve(assay="RNA", features=None)


def test_datastore_public_method_signatures_are_stable():
    for cls, methods in _METHODS.items():
        assert signature_digest(methods) == _SIGNATURE_DIGESTS[cls]


def test_datastore_public_class_chain_is_stable():
    public_classes = {BaseDataStore, GraphDataStore, MappingDatastore, DataStore}
    assert [cls for cls in DataStore.mro() if cls in public_classes] == [
        DataStore,
        MappingDatastore,
        GraphDataStore,
        BaseDataStore,
    ]
    assert DataStore.__module__ == "cytearc.datastore.datastore"
    assert MappingDatastore.__module__ == "cytearc.datastore.mapping_datastore"
    assert GraphDataStore.__module__ == "cytearc.datastore.graph_datastore"
    assert BaseDataStore.__module__ == "cytearc.datastore.base_datastore"


def test_live_label_transfer_readers_are_removed():
    # Label transfer is a saved artifact: run_label_transfer produces it and
    # get_label_transfer loads it.
    for name in (
        "get_target_classes",
        "get_target_label_evidence",
        "_label_transfer_codes",
        "_reference_label_codes",
        "_iter_label_votes",
    ):
        assert not hasattr(MappingDatastore, name)


def test_stored_graph_path_lookup_is_removed():
    assert not hasattr(GraphDataStore, "lookup_stored_graph")
    assert not hasattr(GraphDataStore, "_lookup_stored_graph")
    assert not hasattr(GraphDataStore, "get_latest_graph_loc")
    assert not hasattr(GraphDataStore, "get_normalized_group_path")
    assert not hasattr(DataStore, "set_hvgs")
    assert not hasattr(DataStore, "mark_hto_identities")


def test_datastore_property_contracts_are_stable():
    for name in ("assay_names", "zw"):
        descriptor = inspect.getattr_static(BaseDataStore, name)
        assert isinstance(descriptor, property)
        assert descriptor.fget is not None
        assert list(inspect.signature(descriptor.fget).parameters) == ["self"]
        assert inspect.getattr_static(DataStore, name) is descriptor


def test_datastore_accessor_namespace_contract_is_stable():
    for name in (
        "pipeline",
        "plots",
        "artifacts",
        "qc",
        "features",
        "reduction",
        "graph",
        "embeddings",
        "integration",
        "clusters",
        "markers",
        "scores",
        "imputation",
        "trajectory",
        "mapping",
        "compare",
        "regulons",
        "perturbation",
        "clones",
        "repertoire",
        "variants",
    ):
        descriptor = inspect.getattr_static(DataStore, name)
        assert isinstance(descriptor, property)
        assert descriptor.fget is not None
        assert list(inspect.signature(descriptor.fget).parameters) == ["self"]
        assert name in DataStore.__dict__
        for cls in (BaseDataStore, GraphDataStore, MappingDatastore):
            assert not hasattr(cls, name)


def test_datastore_static_method_contracts_are_stable():
    static_methods = {
        GraphDataStore: ("_resolve_local_cache_plan",),
        MappingDatastore: (
            "_projection_block_size",
            "_query_batch_design",
        ),
        DataStore: ("_write_marker_slot",),
    }
    for cls, names in static_methods.items():
        assert all(
            isinstance(inspect.getattr_static(cls, name), staticmethod)
            for name in names
        )

    for name in (
        "_same_assay_store",
        "_validate_projection_arrays",
        "_projection_has_provenance",
        "_PROJECTION_SCHEMA_VERSION",
        "_LEGACY_PROJECTION_SCHEMA_VERSIONS",
        "_LEGACY_PROJECTION_ATTRS",
        "_LEGACY_PROJECTION_ARRAYS",
        "_projection_attr",
        "_projection_array_name",
    ):
        assert not hasattr(MappingDatastore, name)


def test_graph_datastore_private_mixin_order_is_stable():
    from cytearc.datastore._operations.clustering import _ClusteringOperationsMixin
    from cytearc.datastore._operations.embeddings import _EmbeddingOperationsMixin
    from cytearc.datastore._operations.graph import _GraphOperationsMixin
    from cytearc.datastore._operations.mapping_reference import (
        _MappingReferenceOperationsMixin,
    )
    from cytearc.datastore._operations.trajectory import _TrajectoryOperationsMixin

    assert GraphDataStore.__bases__ == (
        _EmbeddingOperationsMixin,
        _ClusteringOperationsMixin,
        _TrajectoryOperationsMixin,
        _MappingReferenceOperationsMixin,
        _GraphOperationsMixin,
        BaseDataStore,
    )
    assert not hasattr(GraphDataStore, "make_graph")


def test_mapping_datastore_private_mixin_order_is_stable():
    from cytearc.datastore._operations.mapping import _MappingOperationsMixin

    assert MappingDatastore.__bases__ == (
        _MappingOperationsMixin,
        GraphDataStore,
    )
    assert MappingDatastore.mro()[:3] == [
        MappingDatastore,
        _MappingOperationsMixin,
        GraphDataStore,
    ]


def test_datastore_private_mixin_order_is_stable():
    from cytearc.datastore._operations.ambient import _AmbientOperationsMixin
    from cytearc.datastore._operations.cell_calling import _CellCallingOperationsMixin
    from cytearc.datastore._operations.clones import _CloneOperationsMixin
    from cytearc.datastore._operations.features import _FeatureOperationsMixin
    from cytearc.datastore._operations.integration_metrics import (
        _IntegrationMetricsOperationsMixin,
    )
    from cytearc.datastore._operations.lineage_barcodes import (
        _LineageBarcodeOperationsMixin,
    )
    from cytearc.datastore._operations.perturbation_associations import (
        _PerturbationAssociationOperationsMixin,
    )
    from cytearc.datastore._operations.perturbation_effects import (
        _PerturbationEffectOperationsMixin,
    )
    from cytearc.datastore._operations.perturbation_guides import (
        _PerturbationGuideOperationsMixin,
    )
    from cytearc.datastore._operations.perturbation_mixscape import (
        _PerturbationMixscapeOperationsMixin,
    )
    from cytearc.datastore._operations.perturbation_profiles import (
        _PerturbationProfileOperationsMixin,
    )
    from cytearc.datastore._operations.phylogeny import _PhylogenyOperationsMixin
    from cytearc.datastore._operations.recorder_alleles import (
        _RecorderAlleleOperationsMixin,
    )
    from cytearc.datastore._operations.presentation import _PresentationOperationsMixin
    from cytearc.datastore._operations.quality_control import (
        _QualityControlOperationsMixin,
    )
    from cytearc.datastore._operations.regulons import _RegulonOperationsMixin
    from cytearc.datastore._operations.repertoire import _RepertoireOperationsMixin
    from cytearc.datastore._operations.trajectory import (
        _TrajectoryFeatureOperationsMixin,
    )
    from cytearc.datastore._operations.variants import _VariantOperationsMixin

    assert DataStore.__bases__ == (
        _CellCallingOperationsMixin,
        _QualityControlOperationsMixin,
        _AmbientOperationsMixin,
        _FeatureOperationsMixin,
        _TrajectoryFeatureOperationsMixin,
        _IntegrationMetricsOperationsMixin,
        _PresentationOperationsMixin,
        _RegulonOperationsMixin,
        _PerturbationGuideOperationsMixin,
        _PerturbationEffectOperationsMixin,
        _PerturbationMixscapeOperationsMixin,
        _PerturbationAssociationOperationsMixin,
        _PerturbationProfileOperationsMixin,
        _PhylogenyOperationsMixin,
        _CloneOperationsMixin,
        _LineageBarcodeOperationsMixin,
        _RecorderAlleleOperationsMixin,
        _RepertoireOperationsMixin,
        _VariantOperationsMixin,
        MappingDatastore,
    )
    assert DataStore.mro()[:21] == [
        DataStore,
        _CellCallingOperationsMixin,
        _QualityControlOperationsMixin,
        _AmbientOperationsMixin,
        _FeatureOperationsMixin,
        _TrajectoryFeatureOperationsMixin,
        _IntegrationMetricsOperationsMixin,
        _PresentationOperationsMixin,
        _RegulonOperationsMixin,
        _PerturbationGuideOperationsMixin,
        _PerturbationEffectOperationsMixin,
        _PerturbationMixscapeOperationsMixin,
        _PerturbationAssociationOperationsMixin,
        _PerturbationProfileOperationsMixin,
        _PhylogenyOperationsMixin,
        _CloneOperationsMixin,
        _LineageBarcodeOperationsMixin,
        _RecorderAlleleOperationsMixin,
        _RepertoireOperationsMixin,
        _VariantOperationsMixin,
        MappingDatastore,
    ]


def test_datastore_facades_only_own_composition_methods():
    def defined_methods(cls: type) -> set[str]:
        return {
            name
            for name, value in cls.__dict__.items()
            if inspect.isfunction(value)
            or isinstance(value, (classmethod, staticmethod))
        }

    assert defined_methods(GraphDataStore) == set()
    assert defined_methods(MappingDatastore) == set()
    assert defined_methods(DataStore) == {
        "__init__",
        "get_assay",
        "_features_resolve",
    }


def test_datastore_operation_mixins_have_unique_method_owners():
    from cytearc.datastore._operations.cell_calling import _CellCallingOperationsMixin
    from cytearc.datastore._operations.clones import _CloneOperationsMixin
    from cytearc.datastore._operations.clustering import _ClusteringOperationsMixin
    from cytearc.datastore._operations.embeddings import _EmbeddingOperationsMixin
    from cytearc.datastore._operations.features import _FeatureOperationsMixin
    from cytearc.datastore._operations.graph import _GraphOperationsMixin
    from cytearc.datastore._operations.integration_metrics import (
        _IntegrationMetricsOperationsMixin,
    )
    from cytearc.datastore._operations.lineage_barcodes import (
        _LineageBarcodeOperationsMixin,
    )
    from cytearc.datastore._operations.recorder_alleles import (
        _RecorderAlleleOperationsMixin,
    )
    from cytearc.datastore._operations.mapping import _MappingOperationsMixin
    from cytearc.datastore._operations.mapping_reference import (
        _MappingReferenceOperationsMixin,
    )
    from cytearc.datastore._operations.perturbation_associations import (
        _PerturbationAssociationOperationsMixin,
    )
    from cytearc.datastore._operations.perturbation_effects import (
        _PerturbationEffectOperationsMixin,
    )
    from cytearc.datastore._operations.perturbation_guides import (
        _PerturbationGuideOperationsMixin,
    )
    from cytearc.datastore._operations.perturbation_mixscape import (
        _PerturbationMixscapeOperationsMixin,
    )
    from cytearc.datastore._operations.perturbation_profiles import (
        _PerturbationProfileOperationsMixin,
    )
    from cytearc.datastore._operations.phylogeny import _PhylogenyOperationsMixin
    from cytearc.datastore._operations.presentation import _PresentationOperationsMixin
    from cytearc.datastore._operations.quality_control import (
        _QualityControlOperationsMixin,
    )
    from cytearc.datastore._operations.regulons import _RegulonOperationsMixin
    from cytearc.datastore._operations.repertoire import _RepertoireOperationsMixin
    from cytearc.datastore._operations.trajectory import (
        _TrajectoryFeatureOperationsMixin,
        _TrajectoryOperationsMixin,
    )
    from cytearc.datastore._operations.variants import _VariantOperationsMixin

    mixins = (
        _EmbeddingOperationsMixin,
        _ClusteringOperationsMixin,
        _TrajectoryOperationsMixin,
        _MappingReferenceOperationsMixin,
        _GraphOperationsMixin,
        _MappingOperationsMixin,
        _QualityControlOperationsMixin,
        _FeatureOperationsMixin,
        _TrajectoryFeatureOperationsMixin,
        _IntegrationMetricsOperationsMixin,
        _PresentationOperationsMixin,
        _RegulonOperationsMixin,
        _CellCallingOperationsMixin,
        _PerturbationGuideOperationsMixin,
        _PerturbationEffectOperationsMixin,
        _PerturbationMixscapeOperationsMixin,
        _PerturbationAssociationOperationsMixin,
        _PerturbationProfileOperationsMixin,
        _CloneOperationsMixin,
        _LineageBarcodeOperationsMixin,
        _RecorderAlleleOperationsMixin,
        _RepertoireOperationsMixin,
        _VariantOperationsMixin,
        _PhylogenyOperationsMixin,
    )
    owners: dict[str, list[str]] = {}
    for mixin in mixins:
        for name, value in mixin.__dict__.items():
            if inspect.isfunction(value) or isinstance(
                value, (classmethod, staticmethod)
            ):
                owners.setdefault(name, []).append(mixin.__name__)
    assert {name: owner for name, owner in owners.items() if len(owner) > 1} == {}


def test_feature_selection_and_pseudotime_methods_have_domain_owners():
    from cytearc.datastore._operations.features import _FeatureOperationsMixin
    from cytearc.datastore._operations.quality_control import (
        _QualityControlOperationsMixin,
    )
    from cytearc.datastore._operations.trajectory import (
        _TrajectoryFeatureOperationsMixin,
        _TrajectoryOperationsMixin,
    )

    assert "_features_hvgs" in _FeatureOperationsMixin.__dict__
    assert "_scores_load" in _FeatureOperationsMixin.__dict__
    assert "_scores_aucell" in _FeatureOperationsMixin.__dict__
    assert "_scores_waggr" in _FeatureOperationsMixin.__dict__
    assert "_features_hvgs" not in _QualityControlOperationsMixin.__dict__
    assert "_features_prevalent_peaks" in _QualityControlOperationsMixin.__dict__
    assert "_trajectory_fate" in _TrajectoryOperationsMixin.__dict__
    assert "_trajectory_fate" not in _TrajectoryFeatureOperationsMixin.__dict__
    assert "_trajectory_markers" in (_TrajectoryFeatureOperationsMixin.__dict__)
    assert "_trajectory_aggregation" in _TrajectoryFeatureOperationsMixin.__dict__
    assert "_trajectory_markers" not in _FeatureOperationsMixin.__dict__
    assert "_trajectory_aggregation" not in _FeatureOperationsMixin.__dict__
    assert not hasattr(GraphDataStore, "_trajectory_markers")
    assert not hasattr(GraphDataStore, "_trajectory_aggregation")
    assert not hasattr(MappingDatastore, "_trajectory_markers")
    assert not hasattr(MappingDatastore, "_trajectory_aggregation")
