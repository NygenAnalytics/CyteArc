import ast
import importlib
import inspect
import pkgutil
import textwrap
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field, fields
from functools import cache

import pytest

from cytearc.datastore.namespaces import (
    ClonesAccessor,
    ClustersAccessor,
    CompareAccessor,
    EmbeddingsAccessor,
    FeaturesAccessor,
    GraphAccessor,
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
from cytearc.datastore import _operations as operations_package
from cytearc.datastore._operations.clustering import _ClusteringOperationsMixin
from cytearc.datastore._operations.embeddings import _EmbeddingOperationsMixin
from cytearc.datastore._operations.features import _FeatureOperationsMixin
from cytearc.datastore._operations.graph import _GraphOperationsMixin
from cytearc.datastore._operations.perturbation_guides import (
    _PerturbationGuideOperationsMixin,
)
from cytearc.datastore._operations.quality_control import _QualityControlOperationsMixin
from cytearc.graph import arguments as graph_arguments
from cytearc.graph.arguments import OperationArguments
from cytearc.metadata import arguments as metadata_arguments


_SIGNATURE_REASONS = {
    "execution",
    "parent_stage",
    "routing",
    "transformed",
}
_MODEL_REASONS = {
    "algorithm_policy",
    "derived",
    "execution",
    "output",
    "resolved_input",
}
_OPERATION_MODULES = tuple(
    importlib.import_module(f"{operations_package.__name__}.{module.name}")
    for module in pkgutil.iter_modules(operations_package.__path__)
)


def _classified(reason: str, *names: str) -> dict[str, str]:
    return dict.fromkeys(names, reason)


@dataclass(frozen=True, slots=True)
class OperationContract:
    producer: Callable[..., object]
    arguments: type[OperationArguments]
    constructor: Callable[..., object] | None = None
    aliases: dict[str, str] = field(default_factory=dict)
    signature_only: dict[str, str] = field(default_factory=dict)
    model_only: dict[str, str] = field(default_factory=dict)


_CONTRACTS = (
    OperationContract(
        GraphAccessor.ann_index,
        graph_arguments.AnnIndexArguments,
        model_only={
            **_classified("execution", "nthreads"),
        },
    ),
    OperationContract(
        GraphAccessor.connectivity,
        graph_arguments.ConnectivityMapArguments,
    ),
    OperationContract(
        ReductionAccessor.custom,
        graph_arguments.CustomReductionArguments,
        constructor=_GraphOperationsMixin._run_reduction_artifact_impl,
        signature_only={
            **_classified("execution", "batch_size"),
            **_classified("execution", "local_cache"),
        },
        model_only={
            **_classified("resolved_input", "feature_scaling"),
            **_classified("derived", "dims", "feat_scaling"),
        },
    ),
    OperationContract(
        _GraphOperationsMixin._build_embedding_initialization,
        graph_arguments.EmbeddingInitializationArguments,
    ),
    OperationContract(
        _GraphOperationsMixin._run_reduction_artifact_impl,
        graph_arguments.FeatureScalingArguments,
        aliases={"feat_scaling": "enabled"},
        signature_only=_classified(
            "parent_stage",
            "custom_loadings",
            "dims",
            "lsi_n_iter",
            "lsi_n_oversamples",
            "lsi_solver",
            "lsi_skip_first",
            "local_cache",
            "method",
            "pca_cell_selection",
            "rand_state",
            "show_elbow_plot",
        ),
    ),
    OperationContract(
        ReductionAccessor.harmony,
        graph_arguments.HarmonyArguments,
        constructor=_GraphOperationsMixin._run_harmony_artifact,
        aliases={"harmony_params": "harmony_parameters"},
        model_only={
            **_classified("resolved_input", "batch_snapshot"),
        },
    ),
    OperationContract(
        ReductionAccessor.lsi,
        graph_arguments.LsiArguments,
        constructor=_GraphOperationsMixin._run_reduction_artifact_impl,
        signature_only={
            **_classified("execution", "local_cache"),
        },
        model_only=_classified("resolved_input", "feature_scaling"),
    ),
    OperationContract(
        GraphAccessor.neighbors,
        graph_arguments.NeighborQueryArguments,
        model_only={
            **_classified("derived", "distance_metric"),
            **_classified("execution", "nthreads"),
        },
    ),
    OperationContract(
        FeaturesAccessor.normalize,
        graph_arguments.NormalizationArguments,
        aliases={"features": "feature_selection"},
        model_only={
            **_classified(
                "resolved_input",
                "dataset_fingerprint",
            ),
            **_classified(
                "derived",
                "normalization_method",
                "size_factor",
                "measured_features_fingerprint",
            ),
        },
    ),
    OperationContract(
        ReductionAccessor.pca,
        graph_arguments.PcaArguments,
        constructor=_GraphOperationsMixin._run_reduction_artifact_impl,
        signature_only={
            **_classified("execution", "local_cache"),
        },
        model_only={
            **_classified("resolved_input", "feature_scaling"),
            # Set only when the randomized solver fits more than 4096 features.
            **_classified("derived", "solver"),
        },
    ),
    OperationContract(
        ScoresAccessor.aucell,
        metadata_arguments.AucellArguments,
        aliases={
            "features": "feature_selection",
            "net": "network_digest",
        },
        signature_only={
            **_classified("routing", "from_assay"),
            # The network digest hashes only the retained edges.
            **_classified("transformed", "ambiguous_targets"),
        },
    ),
    OperationContract(
        ScoresAccessor.chromvar,
        metadata_arguments.ChromvarArguments,
        aliases={
            "features": "feature_selection",
            "gc": "gc_digest",
            "net": "network_digest",
        },
        signature_only={
            **_classified("routing", "from_assay"),
            # The network digest hashes only the retained edges, and the GC
            # digest hashes the selected peaks' GC content, read from either.
            **_classified("transformed", "ambiguous_targets", "genome"),
        },
    ),
    OperationContract(
        RegulonsAccessor.grn,
        metadata_arguments.GrnArguments,
        aliases={
            "features": "feature_selection",
            "tfs": "regulators_digest",
        },
        signature_only=_classified("routing", "from_assay"),
        model_only=_classified("algorithm_policy", "method", "values"),
    ),
    OperationContract(
        QcAccessor.call_cells,
        metadata_arguments.CellCallingArguments,
        signature_only={
            **_classified("routing", "from_assay"),
            # The call_cells selection keeps the barcodes whose adjusted
            # p-value of the saved statistics is at most fdr.
            **_classified("parent_stage", "fdr"),
        },
        model_only={
            **_classified("resolved_input", "dataset_fingerprint"),
            **_classified("execution", "nthreads"),
        },
    ),
    OperationContract(
        ScoresAccessor.potency,
        metadata_arguments.PotencyArguments,
        signature_only={
            **_classified("routing", "from_assay"),
            # A local copy of the network, checked against the digest that a
            # download is checked against, so it computes the same scores.
            **_classified("execution", "network"),
        },
        model_only={
            # The network file's source, version, name and digest, which the
            # species and CyteArc's record of the networks give, and the genes
            # that every source of a merged store's cells measured.
            **_classified("derived", "string_network", "measured_features_fingerprint"),
        },
    ),
    OperationContract(
        ScoresAccessor.cell_cycle,
        metadata_arguments.CellCycleArguments,
        constructor=_QualityControlOperationsMixin._run_cell_cycle_scoring_artifact,
        aliases={
            "g2m_genes": "g2m_gene_indices",
            "s_genes": "s_gene_indices",
            "ctrl_size": "control_size",
        },
        model_only={
            **_classified("resolved_input", "feature_summary"),
            # The previous HGNC symbols that gene matching used.
            **_classified("derived", "gene_aliases"),
        },
        signature_only=_classified("routing", "from_assay"),
    ),
    OperationContract(
        QcAccessor.doublets,
        metadata_arguments.DoubletScoreArguments,
        constructor=_QualityControlOperationsMixin._run_doublet_detection_artifact,
        aliases={
            "graph": "connectivity_map",
            # The pipeline's Harmony runs record several columns.
            "sample_column": "sample_columns",
        },
        signature_only=_classified("routing", "from_assay"),
        model_only=_classified(
            "resolved_input", "neighbors", "sample_assignments_fingerprint"
        ),
    ),
    OperationContract(
        TrajectoryAccessor.fate,
        metadata_arguments.FateMappingArguments,
        # A pseudotime records its graph, which the map records too; a
        # direction score comes with the graph it directs.
        aliases={"graph": "connectivity_map"},
        model_only=_classified("resolved_input", "cell_selection"),
    ),
    OperationContract(
        TrajectoryAccessor.states,
        metadata_arguments.TrajectoryStatesArguments,
        aliases={"graph": "connectivity_map"},
        # The graph's cells are the search's cell selection.
        model_only=_classified("resolved_input", "cell_selection"),
    ),
    OperationContract(
        ClonesAccessor.import_clones,
        metadata_arguments.CloneImportArguments,
        # Each file is identified by its format and columns, the SHA-256 of
        # its bytes and of the lists beside a matrix, how its barcodes name
        # cells and the namespace of its labels, in canonical order; its path
        # is not recorded.
        signature_only=_classified(
            "transformed",
            "paths",
            "barcode_prefix",
            "barcode_suffix",
            "barcode_pattern",
            "format",
            "columns",
        ),
        model_only=_classified("resolved_input", "sources"),
    ),
    OperationContract(
        ClonesAccessor.from_column,
        metadata_arguments.CloneColumnArguments,
        # The selected cells' labels in the column are recorded by their
        # fingerprint.
        model_only=_classified("resolved_input", "labels_fingerprint"),
    ),
    OperationContract(
        ClonesAccessor.expansion,
        metadata_arguments.ClonalExpansionArguments,
        # Each measured cell's group is recorded by its fingerprint.
        model_only=_classified("resolved_input", "group_assignments_fingerprint"),
    ),
    OperationContract(
        ClonesAccessor.fate_bias,
        metadata_arguments.CloneFateBiasArguments,
        # The early cells are the cells that the artifact labels, and each
        # late cell's fate is recorded by its fingerprint.
        aliases={"early": "cell_selection"},
        model_only=_classified("resolved_input", "group_assignments_fingerprint"),
    ),
    OperationContract(
        RepertoireAccessor.import_receptors,
        metadata_arguments.ImmuneReceptorImportArguments,
        # Each file is identified by its format, the SHA-256 of its bytes and
        # how its barcodes name cells, in canonical order; its path is not
        # recorded.
        signature_only=_classified(
            "transformed",
            "paths",
            "barcode_prefix",
            "barcode_suffix",
            "barcode_pattern",
            "format",
        ),
        model_only=_classified("resolved_input", "sources"),
    ),
    OperationContract(
        RepertoireAccessor.clonotypes,
        metadata_arguments.ClonotypeArguments,
        # The labels of the within columns are recorded by their fingerprint.
        model_only=_classified("resolved_input", "within_fingerprint"),
    ),
    OperationContract(
        ClonesAccessor.barcode_clones,
        metadata_arguments.BarcodeCloneArguments,
        # The allowlist is recorded by the fingerprint of its distinct
        # barcodes, the labels of the within columns by theirs; the preset
        # resolves into the rules recorded, TREX's own among them.
        signature_only=_classified("transformed", "allowlist"),
        model_only=_classified(
            "resolved_input", "within_fingerprint", "allowlist_fingerprint"
        ),
    ),
    OperationContract(
        ClonesAccessor.import_barcodes,
        metadata_arguments.LineageBarcodeImportArguments,
        # Each file is identified by its format, columns and library, the
        # SHA-256 of its bytes and how its barcodes name cells, in canonical
        # order, or the assay by its name, dataset fingerprint and feature
        # IDs; paths are not recorded.
        signature_only=_classified(
            "transformed",
            "paths",
            "from_assay",
            "barcode_prefix",
            "barcode_suffix",
            "barcode_pattern",
            "format",
            "columns",
            "library",
        ),
        model_only=_classified("resolved_input", "sources"),
    ),
    OperationContract(
        VariantsAccessor.import_counts,
        metadata_arguments.VariantCountImportArguments,
        # Each source is identified by its format, the SHA-256 of each file it
        # reads by role and how its barcodes name cells, in canonical order;
        # its path is not recorded. The count unit is recorded as the format's
        # own when the files state it, and the variants of Tapestri and
        # DAb-seq files by those they add to the passing ones.
        signature_only=_classified(
            "transformed",
            "paths",
            "barcode_prefix",
            "barcode_suffix",
            "barcode_pattern",
            "format",
            "include_variants",
        ),
        model_only=_classified("resolved_input", "sources"),
    ),
    OperationContract(
        VariantsAccessor.informative,
        metadata_arguments.VariantSelectionArguments,
    ),
    OperationContract(
        VariantsAccessor.frequency_clones,
        metadata_arguments.FrequencyCloneArguments,
        model_only={
            # The clones label the cells of the selection's counts; the within
            # columns' labels are recorded by their fingerprint.
            **_classified("resolved_input", "cell_selection", "within_fingerprint"),
            # The Leiden seed and Seurat's pruning of the shared-neighbor
            # graph are fixed choices of the method.
            **_classified("algorithm_policy", "random_seed", "shared_neighbor_prune"),
        },
    ),
    OperationContract(
        VariantsAccessor.genotypes,
        metadata_arguments.VariantGenotypeArguments,
        # The genotypes cover the counts' cells; sites, alleles and swap
        # probabilities are recorded as resolved for the sites genotyped.
        model_only=_classified("resolved_input", "cell_selection"),
    ),
    OperationContract(
        VariantsAccessor.genotype_clones,
        metadata_arguments.GenotypeCloneArguments,
        model_only={
            # The clones label the genotypes' cells; the within columns'
            # labels are recorded by their fingerprint.
            **_classified("resolved_input", "cell_selection", "within_fingerprint"),
            # The likelihood's priors on each site's rates and its cap on a
            # site's error, and the exact rule's Jaccard index of 1 with
            # ambiguous cells left out, are fixed choices of each method.
            **_classified(
                "algorithm_policy",
                "dropout_prior_calls",
                "error_prior_calls",
                "max_site_error_ratio",
                "max_pooled_error",
                "similarity",
                "inclusive",
                "ambiguous",
            ),
        },
    ),
    OperationContract(
        ClonesAccessor.import_alleles,
        metadata_arguments.RecorderAlleleImportArguments,
        # Each file is identified by its format, its one integration or the
        # slots of its shorter integrations, the columns it reads, the SHA-256
        # of its bytes and of the files read beside it, and how its barcodes
        # name cells, in canonical order; paths are not recorded.
        signature_only=_classified(
            "transformed",
            "paths",
            "format",
            "integrations",
            "barcode_prefix",
            "barcode_suffix",
            "barcode_pattern",
            "columns",
        ),
        model_only=_classified("resolved_input", "sources"),
    ),
    OperationContract(
        ClonesAccessor.allele_clones,
        metadata_arguments.AlleleCloneArguments,
        # Each character's bank is recorded by the fingerprint of its sorted
        # alleles, frequencies and samples, the labels of the within columns
        # by theirs.
        signature_only=_classified("transformed", "frequencies"),
        model_only=_classified(
            "resolved_input", "within_fingerprint", "frequencies_fingerprint"
        ),
    ),
    OperationContract(
        ClonesAccessor.import_phylogeny,
        metadata_arguments.PhylogenyImportArguments,
        # Each file is identified by its format, the SHA-256 of its bytes, how
        # its leaves name cells and the name its trees take, in canonical
        # order; its path is not recorded.
        signature_only=_classified(
            "transformed",
            "paths",
            "format",
            "barcode_prefix",
            "barcode_suffix",
            "barcode_pattern",
        ),
        model_only=_classified("resolved_input", "sources"),
    ),
    OperationContract(
        ClonesAccessor.phylogeny_clones,
        metadata_arguments.PhylogenyCloneArguments,
        # The clones label the phylogeny's cells.
        model_only=_classified("resolved_input", "cell_selection"),
    ),
    OperationContract(
        PerturbationAccessor.import_guide_calls,
        metadata_arguments.GuideCallImportArguments,
        # The file is identified by the SHA-256 of its bytes, not its path.
        aliases={"path": "call_file_fingerprint"},
        signature_only=_classified("routing", "from_assay"),
        model_only=_classified(
            "resolved_input",
            "dataset_fingerprint",
            "guide_ids_fingerprint",
        ),
    ),
    OperationContract(
        PerturbationAccessor.call_guides,
        metadata_arguments.GuideCallArguments,
        signature_only={
            **_classified("routing", "from_assay"),
            # The thresholds input records the samples of the fits.
            **_classified("transformed", "sample_column"),
        },
        model_only=_classified(
            "resolved_input",
            "dataset_fingerprint",
            "guide_ids_fingerprint",
            "guide_thresholds",
        ),
    ),
    OperationContract(
        PerturbationAccessor.call_guides,
        metadata_arguments.GuideThresholdArguments,
        constructor=_PerturbationGuideOperationsMixin._plan_guide_thresholds,
        aliases={"sample_column": "sample_columns"},
        signature_only={
            **_classified("routing", "from_assay"),
            # The floor and the fraction belong to the calls, so another
            # value reuses the fits.
            **_classified("parent_stage", "min_umi", "fraction_threshold"),
        },
        model_only=_classified(
            "resolved_input",
            "dataset_fingerprint",
            "guide_ids_fingerprint",
            "sample_assignments_fingerprint",
        ),
    ),
    OperationContract(
        PerturbationAccessor.labels,
        metadata_arguments.PerturbationLabelArguments,
        aliases={"calls": "guide_calls"},
        # The column and the overrides become each guide's target, which the
        # targets fingerprint records.
        signature_only=_classified("transformed", "target_column", "targets"),
        model_only=_classified("resolved_input", "targets_fingerprint"),
    ),
    OperationContract(
        PerturbationAccessor.efficiency,
        metadata_arguments.PerturbationEfficiencyArguments,
        signature_only={
            **_classified("routing", "from_assay"),
            # The ID column matches each target to a feature, which the
            # target features fingerprint records.
            **_classified("transformed", "id_column"),
        },
        model_only={
            **_classified(
                "resolved_input", "dataset_fingerprint", "target_features_fingerprint"
            ),
            # The genes that every source of a merged store's cells measured.
            **_classified("derived", "measured_features_fingerprint"),
        },
    ),
    OperationContract(
        PerturbationAccessor.edistance,
        metadata_arguments.PerturbationEDistanceArguments,
    ),
    OperationContract(
        PerturbationAccessor.signature,
        metadata_arguments.PerturbationSignatureArguments,
        aliases={"features": "feature_selection", "sample_column": "sample_columns"},
        model_only={
            **_classified(
                "resolved_input",
                "dataset_fingerprint",
                "sample_assignments_fingerprint",
            ),
            # The genes that every source of a merged store's cells measured.
            **_classified("derived", "measured_features_fingerprint"),
        },
    ),
    OperationContract(
        PerturbationAccessor.mixscape,
        metadata_arguments.MixscapeArguments,
        aliases={"split_column": "split_columns"},
        model_only=_classified(
            "resolved_input", "dataset_fingerprint", "split_assignments_fingerprint"
        ),
    ),
    OperationContract(
        PerturbationAccessor.associations,
        metadata_arguments.PerturbationAssociationArguments,
        aliases={
            "features": "feature_selection",
            "sample_column": "sample_columns",
            "covariates": "covariate_columns",
        },
        signature_only={
            **_classified("routing", "from_assay"),
            # The pairs, the positive controls and the ID column that matches
            # them become fingerprints of target and feature IDs.
            **_classified("transformed", "pairs", "positive_controls", "id_column"),
        },
        model_only={
            **_classified(
                "resolved_input",
                "dataset_fingerprint",
                "pairs_fingerprint",
                "positive_controls_fingerprint",
                "sample_assignments_fingerprint",
                "covariates_fingerprint",
            ),
            # The genes that every source of a merged store's cells measured.
            **_classified("derived", "measured_features_fingerprint"),
        },
    ),
    OperationContract(
        PerturbationAccessor.profiles,
        metadata_arguments.PerturbationProfileArguments,
        aliases={"features": "feature_selection", "sample_column": "sample_columns"},
        # The ID column matches each target to the feature that masking sets
        # to 0, which the target features fingerprint records.
        signature_only=_classified("transformed", "id_column"),
        model_only={
            **_classified(
                "resolved_input",
                "dataset_fingerprint",
                "sample_assignments_fingerprint",
                "target_features_fingerprint",
            ),
            # The genes that every source of a merged store's cells measured.
            **_classified("derived", "measured_features_fingerprint"),
        },
    ),
    OperationContract(
        PerturbationAccessor.cluster,
        metadata_arguments.PerturbationClusterArguments,
        aliases={"profiles": "perturbation_profiles"},
        # The named perturbations become a fingerprint of their names.
        signature_only=_classified("transformed", "perturbations"),
        model_only=_classified("resolved_input", "perturbations_fingerprint"),
    ),
    OperationContract(
        QcAccessor.hto_demultiplexing,
        metadata_arguments.HtoIdentityArguments,
        model_only={
            **_classified("derived", "method"),
            **_classified(
                "resolved_input",
                "feature_ids_fingerprint",
                "sample_assignments_fingerprint",
            ),
        },
        signature_only={
            **_classified("routing", "from_assay"),
            # The method record holds the quantile as its cutoff quantile.
            **_classified("transformed", "positive_quantile"),
        },
    ),
    OperationContract(
        ClustersAccessor.leiden,
        metadata_arguments.LeidenArguments,
        constructor=_ClusteringOperationsMixin._prepare_leiden_clustering,
        model_only=_classified("algorithm_policy", "edge_weighting"),
    ),
    OperationContract(
        ClustersAccessor.metacells,
        metadata_arguments.MetacellArguments,
    ),
    OperationContract(
        MarkersAccessor.search,
        metadata_arguments.MarkerTableArguments,
        constructor=_FeatureOperationsMixin._run_marker_search_artifact,
        aliases={
            "features": "feature_selection",
            "norm_params": "normalization",
        },
        signature_only=_classified("routing", "from_assay"),
        model_only=_classified(
            "resolved_input",
            "cell_selection",
            "normalization_method",
            "size_factor",
        )
        | _classified(
            "derived",
            "method",
            "alternative",
            "tie_correction",
            "continuity_correction",
            "adjustment_method",
            "adjustment_scope",
        ),
    ),
    OperationContract(
        ClustersAccessor.membership_strength,
        metadata_arguments.MembershipStrengthArguments,
        aliases={"graph": "connectivity_map"},
        model_only={
            **_classified(
                "resolved_input",
                "cell_selection",
            ),
            **_classified("derived", "decimals"),
        },
    ),
    OperationContract(
        FeaturesAccessor.prevalent_peaks,
        metadata_arguments.PrevalentPeakArguments,
        signature_only={
            **_classified("routing", "from_assay"),
            **_classified("transformed", "cell_selection"),
        },
        model_only={
            **_classified(
                "resolved_input",
                "feature_summary",
            ),
            **_classified("derived", "measured_features_fingerprint"),
        },
    ),
    OperationContract(
        TrajectoryAccessor.aggregation,
        metadata_arguments.PseudotimeAggregationArguments,
        aliases={
            "features": "feature_selection",
            "norm_params": "normalization",
            # The record keeps the key that 1.3.0 saved the argument under.
            "n_neighbors": "n_neighbours",
        },
        model_only=_classified(
            "resolved_input",
            "cell_selection",
            "dataset_fingerprint",
            "ordered_feature_ids_fingerprint",
            "ordered_feature_names_fingerprint",
            "normalization_method",
            "size_factor",
        )
        | _classified("execution", "nthreads"),
    ),
    OperationContract(
        TrajectoryAccessor.markers,
        metadata_arguments.PseudotimeMarkerArguments,
        aliases={
            "features": "feature_selection",
            "norm_params": "normalization",
        },
        # The record names what the method does, and the profiles it tests.
        signature_only=_classified("transformed", "method"),
        model_only=_classified(
            "resolved_input",
            "cell_selection",
            "dataset_fingerprint",
            "ordered_feature_ids_fingerprint",
            "ordered_feature_names_fingerprint",
            "normalization_method",
            "size_factor",
        )
        | _classified(
            "derived",
            "association_method",
            "p_value_method",
            "adjustment_method",
            "adjustment_scope",
            "window_size",
            "window_fraction",
            "n_bins",
        )
        | _classified("execution", "nthreads"),
    ),
    OperationContract(
        TrajectoryAccessor.lineage_markers,
        metadata_arguments.LineageMarkerArguments,
        aliases={
            "features": "feature_selection",
            "norm_params": "normalization",
        },
        # The record names what the method does, and the profiles it tests.
        signature_only=_classified("transformed", "method"),
        model_only=_classified(
            "resolved_input",
            "cell_selection",
            "dataset_fingerprint",
            "ordered_feature_ids_fingerprint",
            "ordered_feature_names_fingerprint",
            "normalization_method",
            "size_factor",
        )
        | _classified(
            "derived",
            "association_method",
            "p_value_method",
            "adjustment_method",
            "adjustment_scope",
            "n_bins",
            "smoothing",
        )
        | _classified("execution", "nthreads"),
    ),
    OperationContract(
        TrajectoryAccessor.drivers,
        metadata_arguments.LineageDriverArguments,
        aliases={
            "cells": "driver_cells",
            "features": "feature_selection",
            "norm_params": "normalization",
        },
        model_only=_classified(
            "resolved_input",
            "cell_selection",
            "dataset_fingerprint",
            "ordered_feature_ids_fingerprint",
            "ordered_feature_names_fingerprint",
            "normalization_method",
            "size_factor",
        )
        | _classified(
            "derived",
            "association_method",
            "p_value_method",
            "adjustment_method",
            "adjustment_scope",
        )
        | _classified("execution", "nthreads"),
    ),
    OperationContract(
        TrajectoryAccessor.lineage_aggregation,
        metadata_arguments.LineageAggregationArguments,
        aliases={
            "features": "feature_selection",
            "norm_params": "normalization",
            # The record keeps the key that 1.3.0 saved the argument under.
            "n_neighbors": "n_neighbours",
        },
        model_only=_classified(
            "resolved_input",
            "cell_selection",
            "dataset_fingerprint",
            "ordered_feature_ids_fingerprint",
            "ordered_feature_names_fingerprint",
            "normalization_method",
            "size_factor",
        )
        | _classified("execution", "nthreads"),
    ),
    OperationContract(
        TrajectoryAccessor.lineage_membership,
        metadata_arguments.LineageMembershipArguments,
        model_only=_classified("resolved_input", "cell_selection"),
    ),
    OperationContract(
        TrajectoryAccessor.curves,
        metadata_arguments.LineageCurveArguments,
        model_only=_classified("resolved_input", "cell_selection")
        | _classified("algorithm_policy", "fit_bins", "spline_basis"),
    ),
    OperationContract(
        TrajectoryAccessor.lineage_tree,
        metadata_arguments.LineageTreeArguments,
        # cells, or the graph's cells without it, is the tree's cell selection.
        aliases={"cells": "cell_selection"},
        signature_only=_classified("transformed", "graph"),
    ),
    OperationContract(
        TrajectoryAccessor.pseudotime,
        metadata_arguments.PseudotimeScoringArguments,
        # cells, or the graph's cells without it, is the cell selection scored.
        aliases={"graph": "connectivity_map", "cells": "cell_selection"},
        signature_only=_classified(
            "transformed",
            "ss_vec",
        ),
    ),
    OperationContract(
        ClustersAccessor.relabel_by_overlap,
        metadata_arguments.SmartLabelArguments,
        aliases={
            "base_label": "base_labels",
            "to_relabel": "values",
        },
        model_only={
            **_classified(
                "resolved_input",
                "cell_selection",
            ),
            **_classified("derived", "suffix_style"),
        },
    ),
    OperationContract(
        CompareAccessor.test,
        metadata_arguments.StatisticalTestingArguments,
        aliases={"adjustment": "adjustment_method"},
        signature_only={
            **_classified("transformed", "keys", "test", "study_design"),
            **_classified("execution", "skip_save"),
        },
        model_only={
            **_classified("algorithm_policy", "p_value_policy"),
            **_classified(
                "resolved_input",
                "group_field",
                "normalization_method",
                "size_factor",
                "source_dataset_fingerprint",
            ),
            **_classified(
                "derived",
                "method",
                "equal_var",
                "n_groups",
                "n_cells",
                "key_labels",
                "cell_selection_fingerprint",
                "tested_features",
                "source_assays",
                "group_fingerprint",
                "subset_fingerprint",
                "sample_fingerprint",
                "pair_fingerprint",
            ),
        },
    ),
    OperationContract(
        EmbeddingsAccessor.localmap,
        metadata_arguments.LocalmapArguments,
    ),
    OperationContract(
        EmbeddingsAccessor.tsne,
        metadata_arguments.TsneArguments,
    ),
    OperationContract(
        EmbeddingsAccessor.umap,
        metadata_arguments.UmapArguments,
        constructor=_EmbeddingOperationsMixin._run_umap_artifact,
        model_only=_classified("execution", "layout_threads"),
    ),
    OperationContract(
        ScoresAccessor.waggr,
        metadata_arguments.WaggrArguments,
        aliases={
            "features": "feature_selection",
            "net": "network_digest",
        },
        signature_only={
            **_classified("routing", "from_assay"),
            # The network digest hashes only the retained edges.
            **_classified("transformed", "ambiguous_targets"),
        },
        model_only={
            **_classified(
                "derived",
                "normalization_method",
                "size_factor",
                "measured_features_fingerprint",
            ),
        },
    ),
)


def _concrete_argument_classes() -> set[type[OperationArguments]]:
    classes: set[type[OperationArguments]] = set()
    for module in (graph_arguments, metadata_arguments):
        for _name, candidate in inspect.getmembers(module, inspect.isclass):
            if (
                candidate is not OperationArguments
                and issubclass(candidate, OperationArguments)
                and candidate.__module__ == module.__name__
            ):
                classes.add(candidate)
    return classes


def _parameter_names(producer: Callable[..., object]) -> set[str]:
    return set(inspect.signature(producer).parameters) - {"self"}


def _model_field_names(arguments: type[OperationArguments]) -> set[str]:
    return {model_field.name for model_field in fields(arguments)}


def _call_name(call: ast.Call) -> str | None:
    if isinstance(call.func, ast.Name):
        return call.func.id
    if isinstance(call.func, ast.Attribute):
        return call.func.attr
    return None


@cache
def _module_call_counts() -> dict[str, Counter[str]]:
    """Count the calls of each name in every operation module, parsed once."""
    return {
        module.__name__: Counter(
            name
            for call in ast.walk(ast.parse(textwrap.dedent(inspect.getsource(module))))
            if isinstance(call, ast.Call) and (name := _call_name(call)) is not None
        )
        for module in _OPERATION_MODULES
    }


def test_every_operation_arguments_class_has_a_contract() -> None:
    registered = [contract.arguments for contract in _CONTRACTS]

    assert len(registered) == len(set(registered))
    assert set(registered) == _concrete_argument_classes()


@pytest.mark.parametrize(
    "contract",
    _CONTRACTS,
    ids=lambda contract: contract.arguments.operation,
)
def test_operation_signature_and_model_fields_are_classified(
    contract: OperationContract,
) -> None:
    signature_names = _parameter_names(contract.producer)
    model_names = _model_field_names(contract.arguments)
    alias_sources = set(contract.aliases)
    alias_targets = set(contract.aliases.values())

    assert alias_sources <= signature_names - model_names
    assert alias_targets <= model_names - signature_names
    assert len(alias_targets) == len(contract.aliases)
    assert set(contract.signature_only.values()) <= _SIGNATURE_REASONS
    assert set(contract.model_only.values()) <= _MODEL_REASONS
    assert signature_names - model_names == (
        alias_sources | set(contract.signature_only)
    )
    assert model_names - signature_names == (alias_targets | set(contract.model_only))


@pytest.mark.parametrize(
    "contract",
    _CONTRACTS,
    ids=lambda contract: contract.arguments.operation,
)
def test_operation_constructor_wires_every_model_field(
    contract: OperationContract,
) -> None:
    constructor = contract.constructor or contract.producer
    source = textwrap.dedent(inspect.getsource(constructor))
    tree = ast.parse(source)
    calls = [
        call
        for call in ast.walk(tree)
        if isinstance(call, ast.Call)
        and _call_name(call) == contract.arguments.__name__
    ]

    assert calls, f"{contract.arguments.__name__} is not built by its producer"
    expected_fields = _model_field_names(contract.arguments)
    for call in calls:
        keyword_names = {
            keyword.arg for keyword in call.keywords if keyword.arg is not None
        }
        assert keyword_names == expected_fields


@pytest.mark.parametrize(
    "contract",
    _CONTRACTS,
    ids=lambda contract: contract.arguments.operation,
)
def test_operation_model_has_no_unregistered_producer(
    contract: OperationContract,
) -> None:
    constructor = contract.constructor or contract.producer
    expected_module = inspect.getmodule(inspect.unwrap(constructor))
    assert expected_module is not None
    calls_by_module = {
        module_name: counts[contract.arguments.__name__]
        for module_name, counts in _module_call_counts().items()
        if counts[contract.arguments.__name__]
    }

    assert calls_by_module == {expected_module.__name__: 1}
