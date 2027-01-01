---
description: Use CyteArc safely in an autonomous or AI-assisted single-cell analysis.
---

(analysis_with_agents)=
# Analysis with AI agents

This page is a routing and reasoning guide for an AI agent that uses CyteArc to analyze data.
It does not replace the workflow tutorials or define one correct analysis.
The study question, experimental design, and user instructions remain authoritative.
For step-by-step recipes, read the `cytearc-single-cell` skill in the repository's `skills/`
directory.

## Scope and authority

An agent may inspect data, run documented public methods, create reversible analysis branches, and compare alternatives.
Report a supported provisional choice and label each statement as:

- a computational fact, such as which artifact or cells produced a result;
- statistical evidence, such as a mixing score or marker AUC;
- a biological interpretation, which may require study context and independent validation.

Do not convert a default, visual pattern, or single metric into biological ground truth.
State assumptions when study metadata are incomplete.
Stop rather than claim an identified treatment, disease, or batch effect when the relevant variables are perfectly confounded.

## How CyteArc represents an analysis

### DataStore, selections, and artifacts

A `DataStore` contains count matrices, cell metadata, feature metadata, and persisted results.
A Boolean {term}`cell key` can define an initial cohort. Snapshot it before analysis so downstream
operations and agents consume an immutable cell-selection artifact. An immutable
{term}`feature selection` artifact selects assay features.
Analytical producers return exact [`ArtifactRef`](/api/artifacts.html#cytearc.ArtifactRef) values and leave metadata
unchanged. Filtering returns a cell-selection artifact without changing live `I` or
deleting counts.

Persisted results are immutable {term}`artifacts <artifact>`.
Their provenance records the operation, scientific parameters, and input artifacts.
A durable [`PipelineRun`](/api/pipeline.html#cytearc.PipelineRun) records one complete recipe invocation and exposes frozen
views over its selections and result fields. Granular workflows retain returned artifact refs and
pass them explicitly.

### Branches and mounts

Alternative results can coexist.
Retain each granular method's returned [`ArtifactRef`](/api/artifacts.html#cytearc.ArtifactRef) and pass that reference to the
next operation. No branch becomes a global implicit result.
See [](tutorials/reuse_and_tracing.ipynb) for a complete example and [](concepts/provenance.md) for the storage model.

Opening a mounted store with another workspace name does not create a separate analysis.
A mount records one source workspace, and reopening that target with a different workspace is rejected.
Create a separate mount target for each analysis that needs independent metadata and results.
Use artifact branches within one target when only parameters or downstream methods differ.
Mount behavior is documented in the [remote dataset tutorial](tutorials/remote_stores.ipynb); general layout is documented in the [cell and feature metadata tutorial](tutorials/data_organization.ipynb).

## Start or continue safely

### Inspect the current store

Start with `snapshot = ds.summary()`.
It reports the workspace, default assay, resource budget, metadata column names, complete or
incomplete artifacts, pipeline-run counts, and completed run labels without exposing a store
location.
`active_cells` and each assay's `active_features` count the literal `I` columns.
They do not follow a historical artifact or pipeline-run selection.
Resolve and inspect feature-selection artifacts separately when evaluating a branch.
Use `snapshot.to_dict()` for a deterministic JSON-safe record.

Before choosing the next operation:

1. Identify the assays and the current default assay.
2. Inspect cell and feature metadata columns, including active selections.
3. Use `ds.pipeline.list_runs()` and run reports to identify durable recipe invocations;
   `run.recipe` names the recipe of each run.
4. Use `ds.artifacts.list(complete_only=True)` to find persisted alternatives.
5. Use `ds.artifacts.inspect(ref)` before consuming an explicit result.
6. Use `ds.artifacts.lineage(ref)` to verify upstream inputs.

`lineage.to_markdown()` and `lineage.to_mermaid()` produce compact provenance records for an analysis log.
Do not infer state by reading private Zarr paths.
Use public methods instead of mutating `ds.z`, `ds.zw`, or stored run records.

Inspect unfamiliar H5AD files with [`cytearc.inspect_h5ad`](/api/import_export.html#cytearc.inspect_h5ad) before creating a reader.
This reports matrix candidates, encodings, dimensions, and suggested assays instead of relying on guessed keys.
Use the format-specific import guides for other inputs.
Prefer a deposit's raw counts. When it holds only normalized values, import them with `values=` as [normalized values](/api/import_export.html#normalized-values) describes, and expect steps that need counts, such as doublet scoring, to refuse them.

### Prospective execution record

Before the first mutating operation, make a short execution record containing:

- the scientific question and unit of inference;
- the cell-selection and feature-selection references, plus other input artifact references;
- the operations that will persist artifacts or export data;
- the alternatives and independent evidence that will be compared;
- the criteria for selecting a branch, preserving uncertainty, or stopping.

Update this record before changing the cohort, inputs, or decision criteria.
This prospective boundary makes unintended writes and retrospective justifications visible.

### When to use the pipeline

The pipeline recipes are persistent baseline workflows, one for each modality, one that
integrates modalities, and one for pooled CRISPR screens:

- `ds.pipeline.rna()` filters cells on their QC metrics, scores the cell cycle, selects highly
  variable genes, normalizes them, reduces them with PCA, builds a neighbor graph, embeds it with
  UMAP, clusters it with Leiden at several resolutions, scores doublets, and ranks markers.
- `ds.pipeline.atac()` filters cells, selects the most prevalent peaks, normalizes them with TF-IDF, reduces them with LSI, and builds, embeds, and clusters a graph; with `doublets=True` it also scores doublets on the LSI.
- `ds.pipeline.adt()` leaves isotype controls out of the antibody panel, normalizes the panel with
  CLR, reduces it with PCA, and builds, embeds, and clusters a graph. It filters cells only when
  asked, because it usually analyzes the QC-passing cells of an RNA run. Its default pattern
  leaves out antibodies whose names contain "isotype", "control", or "ctrl"; check the excluded
  names that the run records against the panel's controls, and set `panel={"exclude": ...}` when
  they differ. On a store merged from studies of different antibody panels, the panel and the
  markers also leave out the antibodies that not every study among the run's cells measured, since
  the other studies' cells hold zero counts of them that are not measurements; the merged feature
  columns `measured_in_<study>` record each study's panel. To analyze an antibody that only some
  studies stained, run the recipe on the cells of those studies, for example with a boolean cell
  column of them as `cells`; plots show the antibody as missing in the other studies' cells.
- `ds.pipeline.multimodal(runs)` integrates completed runs of the same cells into one graph, then
  embeds and clusters it.
- `ds.pipeline.perturbation(labels={"controls": [...]})` calls the guides of a pooled CRISPR screen, labels each cell by the genes its guides target, and measures each perturbation over the RNA recipe's highly variable genes and PCA ([Perturbation screens](#perturbation-screens)).

A recipe checks its call against the store before it writes anything: its keywords and settings, the columns and cells that it names, the combinations of its stages, and the setting values that can be checked without reading data. A `TypeError`, `ValueError`, or `KeyError` from the call therefore means that nothing was written: correct the call and run it again. A few values, such as a Leiden `backend` and the numeric `doublets` settings, are checked only when their stage runs, as are limits that depend on the data. A `PipelineExecutionError` names the stage that failed, and the run is recorded as failed; the stages before it keep their artifacts, which a corrected run reuses. A run writes immutable artifacts and a durable run ledger, but does not change live `I` or metadata columns.

Configure a stage with its own keyword. Its settings are the keywords of the stage's method and
mean what they mean there: `hvg={"top_n": 2000}` for `features.hvgs`, `pca={"dims": 30}` for
`reduction.pca`, `neighbors={"k": 21}` for `graph.neighbors`, or
`harmony={"batch_columns": ["sample"]}` for Harmony. An optional stage, such as `cell_cycle`,
`doublets`, `paris`, or `tsne`, takes `False` to skip it, `True` for its defaults, or a mapping of
settings. An omitted setting takes the method's default, except for a few defaults that a recipe
fits to its data, such as an ADT run's PCA dimensions, at most one fewer than its antibodies.
`cells` names the cells to analyze: a boolean cell column (`"I"` by default), a cell-selection
artifact, or a completed run, whose analysis cells are reused as they are. An RNA or ATAC run over
a column filters its cells on their QC metrics by default, and so does an RNA run that calls cells
or demultiplexes hashtags, whatever its `cells`. Otherwise a run over a selection or over another
run's cells filters only when `filtering` asks, and an ADT run filters only when asked.

The single-modality recipes score each Leiden candidate in the coordinates that built the graph
(PCA, LSI, or Harmony coordinates or, with `pca={"dims": 0}`, the normalized values), persist the
decision as `run["cluster_selection"]`, and expose the selected candidate's ref as
`run["clusters"]`. `leiden={"partitions": [...], "selected": r}` saves the candidate at resolution
`r` instead. Silhouette supplies a reproducible baseline, not validation or ground truth. Paris is
off by default; `paris=True` adds a Paris clustering, `run["paris"]`, for diagnosis.

Use `run.cells` and `run.features` for frozen inspection. Keep presentation and storage mutation on
the datastore: `ds.plots.embedding(run=run, ...)`, `ds.markers.load(marker=run["markers"], ...)`,
and `ds.to_anndata(run=run)`. Use an immutable run label when a completed run needs a
human-readable name. Use granular methods and explicit artifact refs for alternatives outside the
recipe stages. For example,
`ds.plots.embedding(layout=embedding_ref, color_by=cluster_ref)` consumes granular outputs without
materializing either as metadata.

### Raw droplets and hashed captures

Two optional RNA stages run before QC filtering, in this order:

- `cell_calling=True` calls cells in an unfiltered droplet matrix with EmptyDrops, so that QC
  filtering and its automatic bounds see cells rather than empty droplets. A matrix of called cells
  needs no cell calling. The stage tests the barcodes of `cells`, which must therefore include the
  empty droplets: open a store of raw droplets with `min_features_per_cell=-1`, which keeps every
  barcode in `I`. Each capture has its own ambient profile and knee, so pass
  `cell_calling={"sample_column": "<capture column>"}` to call the captures of a merged store
  apart.
- `hashing=True` demultiplexes the store's HTO assay (`hashing={"assay": ...}` names one when the
  store has several) and keeps the cells with exactly one hashtag, so negative droplets and
  multiplets of different hashtags leave the run. MAD filtering bounds are then computed within
  each hashtag's cells unless `filtering` names a `sample_column`. Hashing cannot see a doublet of
  two cells with the same hashtag, so keep doublet scoring on.
- When pools of cells used different hashtags, such as lanes that each pooled a few samples, demultiplex each pool on its own: name the cell column of each cell's pool with `hashing={"sample_column": ...}`, and give `hashtags` as a mapping from each pool's label to its hashtags when a pool holds stray counts of another pool's hashtag. A hashtag that a pool did not use has no ambient counts in that pool's cells, so one fit over every pool finds backgrounds of zeros and is refused, naming the hashtags. Leave out a hashtag that the experiment did not use, which the same refusal names when its few ambient counts would otherwise call cells doublets.

Report each stage's summary: the knee and the number of called cells, which a run that calls its
captures apart reports for each capture as `kneePerCapture` and `calledPerCapture`, and the cells
of each hashtag with the negatives and multiplets.

### Ambient RNA between two runs

Ambient RNA correction is not a recipe stage. It is an explicit step between two runs, because the
contamination estimate needs clusters of the uncorrected cells and the correction writes a new
assay:

1. Run a first RNA analysis over the called cells, `first = ds.pipeline.rna(...)`, for its
   clusters.
2. Estimate the soup from empty droplets with `qc.ambient_profile`, which needs a store of raw
   droplets.
3. Estimate the contamination of the first run's cells with `qc.ambient_contamination`, passing
   `first["analysis_cell_selection"]`, the profile, `gene_sets`, and
   `clusters=first["clusters"]`. Choose gene sets that some cell types of the sample cannot
   express, such as hemoglobin genes outside erythroid cells or immunoglobulin genes outside B and
   plasma cells.
4. Write the corrected assay with `qc.correct_ambient(estimate, assay_label="RNA_soupx")`.
5. Analyze the corrected counts over the same cells:
   `ds.pipeline.rna(assay="RNA_soupx", cells=first)`.

An estimate of exactly 0 comes with a warning: the gene sets held no counts in the cells that
should not express them, which bounds the contamination but does not measure it. Report such an
estimate rather than correct with it. Compare the markers of both runs: the correction should
lower soup genes in clusters that do not express them, and a cluster that only one run finds needs
its own marker evidence.

### Doublets in a second pass

The RNA recipe scores doublets after it clusters the cells (`doublets=True` by default), but it
removes nothing: the run's graph, clusters, and markers include the predicted doublets. To analyze
singlets, select them and run again over them:

```python
# Select the cells that the first run's doublet scoring calls singlets.
singlets = ds.select_cells(first["doublets"], value="predicted_doublets", include=[False])

# Analyze the singlets again, from feature selection to markers.
second = ds.pipeline.rna(cells=singlets, doublets=False, label="singlets")
```

The second run rebuilds the highly variable genes, PCA, graph, and clusters without the doublets. With ambient RNA correction, score doublets in the run over the corrected counts and remove them in a run after it. Doublets form among the cells of one capture whatever their hashtags, so score them within each capture with `doublets={"sample_column": "<capture column>"}`, never within each hashtag; a run with Harmony scores within its batches unless `doublets` names another `sample_column`. Report the predicted doublet rate of each sample from the stage summary and compare it with the rate that the capture's loading leads one to expect. A sample whose `thresholdMethod` is `"none"` calls no cell by design, not because it holds no doublets: every automatic threshold would have estimated a doublet rate above 50%, as in a sample of one cell type, so report it as unscored rather than as free of doublets; `threshold` sets calls from the scores, for every sample at once. A doublet of two cells of one type looks like a singlet and is rarely called. Cells between two populations, such as an intermediate state, can also score high, so check the markers of a cluster that is rich in predicted doublets before removing it as an artifact.

An ATAC run scores doublets only when asked, with `doublets=True`, and removes nothing either. Its score ranks doublets of two distinct cell types, such as a T cell and a monocyte, well above singlets, and doublets of two similar types, such as two T cell subsets, less well than SnapATAC2's Scrublet does on the same data ([Doublet detection](reference/methods.md#doublet_method)). A doublet that holds the fragments of both its cells also has more accessible peaks than a singlet, so read `ATAC_nFeatures` beside the score, and in a multiome dataset compare the calls of the RNA and ATAC runs of the same cells before removing any.

### Modalities of the same cells

A multimodal run integrates completed runs that analyze exactly the same cells, and it refuses
runs over different cells. Run the modality whose QC defines the cohort first, usually RNA, and
pass that run as `cells` to the others, which reuse its analysis cells as they are:

```python
# Filter and analyze the RNA cells; this run defines the cohort.
rna = ds.pipeline.rna(label="rna")

# Analyze the antibodies of the same cells.
adt = ds.pipeline.adt(cells=rna, label="adt")

# Integrate the two graphs with WNN, then embed and cluster the joint graph.
joint = ds.pipeline.multimodal([rna, adt], label="rna_adt_wnn")
```

When the cohort should pass the QC of every modality, name the QC metrics of each modality in the
first run's `filtering={"attrs": [...]}`, or pass one QC selection as `cells` to every run. WNN
(`method="wnn"`, the default) weighs each modality for each cell and needs runs whose graphs were
built on PCA, LSI, or Harmony coordinates. Inspect the modality weights, `weight_<assay>` in
`joint.cells` and `meanWeights` in the integration stage's summary: a joint cluster whose cells
rely on one modality is supported by that modality alone. The integrated graph has no shared
coordinates in which to compare Leiden candidates by silhouette, so a multimodal run clusters at
one resolution, 1.0 by default, and several `partitions` need a `selected` resolution.
`joint["markers_<assay>"]` ranks each modality's features for the joint clusters; name a joint
cluster from the markers of every modality.

## Scientific decision loop

Use the following loop for each consequential choice:

1. **Frame the question.** Decide whether the target is population discovery, technical integration, reference mapping, abundance, within-population state, differential expression, or a continuous trajectory.
2. **Establish the unit of inference.** Identify subjects, biological replicates, conditions, batches, paired measurements, and repeated measures.
   Inspect their contingency before correction or statistical comparison.
3. **Keep a baseline.** Evaluate uncorrected data before batch correction and preserve broad, pre-subclustering labels before splitting populations.
4. **Create alternatives.** Change one consequential choice at a time where practical, use explicit artifact references, and keep seeds fixed.
5. **Compare independent evidence.** Combine graph, marker, metadata, replicate, mapping, and method-specific diagnostics.
   Do not optimize one score in isolation.
6. **Decide or stop.** Select a fit-for-purpose branch when evidence is coherent.
   Preserve alternatives and report uncertainty when evidence conflicts.
   Stop when the design cannot identify the requested effect.

## Route by task

Use [API reference](/api/index.html) for exact public signatures and result contracts.
The pages below explain when and how to evaluate those operations.

### Import, quality control, and feature selection

- Use [](tutorials/import_and_export.ipynb) for supported inputs and exports.
- Before quality control, use [](tutorials/cell_calling.ipynb) to call cells in a raw droplet matrix, [](tutorials/ambient_rna.ipynb) to remove ambient RNA, and [](tutorials/hto_demultiplexing.ipynb) to assign hashed cells to their samples.
- Use [](tutorials/quality_control.ipynb) to inspect modality-specific distributions and derive dataset-specific, often sample-aware selections.
- Use [](tutorials/feature_selection.ipynb) to compare feature sets without treating partition agreement as proof of biological usefulness.
- Read `selectedDetectionRatio` in an HVG selection's diagnostics, the median number of cells that detect a selected gene over the same median for every gene it could select. Selections of one technology read about 1 or more: 0.96 to 4.3 on 10x 3' samples of Tabula Sapiens from 10,000 to 1M cells, and 1.0 to 1.9 on pancreas selections of 70 to 3,696 cells, at `top_n` 1,000 and 2,000. All of Tabula Sapiens, which adds 3.8% Smart-seq cells to its 10x cells, reads 0.20 to 0.21. A ratio that low means the HVGs come mostly from rarely detected genes. Check whether the cells mix technologies or batches, and compare with a selection made within one of them or with `batch=`, which ranks genes within each batch, before using the HVGs. A selection that CyteArc 1.4.0 saved, as in a run of that release, reads None because it did not measure the ratio. Select the HVGs again with `ds.features.hvgs` to measure it; with the same cells and the parameters that the saved selection records, `min_cells` among them, the genes stay the same.

Report retained cells by sample or condition when those columns are available.
Do not copy thresholds from another tissue or protocol without inspecting the current distributions.

### Reduction, graph construction, and clustering

- Use [](tutorials/graph_construction.ipynb) for granular normalization, reduction, neighbor, and graph methods.
- Use [](tutorials/dimensionality_reduction.ipynb) to compare dimension counts and layouts.
- `embeddings.localmap` lays out the same connectivity map as UMAP. It keeps more of each cell's nearest neighbors and separates neighboring cell types more sharply, which helps when fine types crowd together in a large atlas; the gaps it draws between nearby clusters are therefore weaker evidence of a boundary than UMAP's.
- Use [](tutorials/clustering.ipynb) to compare Leiden resolutions, Paris cuts, graph connectivity, membership strength, and marker specificity.

There is no universally optimal partition.
A defensible partition should fit the question, avoid being driven solely by technical covariates, retain replicate support, and have interpretable positive and negative evidence.
A split population should rebuild feature selection and its graph inside the subset.
Preserve the parent labels so the split remains auditable.

### Integration, mapping, and paired modalities

Start with [](tutorials/dataset_merging.ipynb) when compatible datasets need one joint datastore, then use [](tutorials/batch_correction.ipynb) only when a defensible technical covariate should be reduced.

- Merge without correction when compatible datasets need joint inspection but no technical effect has been identified.
- Datasets annotated against different gene, peak or antibody sets merge into a store that records which features each dataset measured. Highly variable genes, prevalent and detected features, the ADT panel, WAGGR, AUCell, cell-cycle, chromVAR and potency scores, feature percentages and the prepared percentage columns such as `RNA_percentMito`, regulatory networks, grouped and melded assays, the pseudotime and lineage analyses of features, pseudobulk profiles, and the perturbation signatures, Mixscape classes, association tests and profiles leave out, with a warning, the features that some dataset among their cells did not measure, and the perturbation efficiency gives a target whose gene is such a feature the status `"no_feature"`; normalizing or exporting normalized values of such a feature, and testing a table of pairs that names one, are refused; mapping projects each query cell on the reference genes that its own dataset measured. For datasets whose gene sets differ a lot, such as a targeted panel and a whole transcriptome, merge with `features="intersection"`, so that every analysis takes each cell's total over the shared genes. Analyze a feature that only some datasets measured over the cells of those datasets, and report how many features the warnings left out of the joint analysis.
- Compare an uncorrected graph with partial PCA or Harmony when a defensible technical covariate should be reduced.
- Use fixed-reference mapping when queries must remain comparable to one reference over time.
- Use WNN by default for modalities measured in the same cells. Use SNN only when equal graph
  support is the intended comparison. Neither method integrates independent batches.
  `ds.pipeline.multimodal(runs, method="wnn")` or `method="snn"` builds either one from modality
  runs over the same cells (see [Modalities of the same cells](#modalities-of-the-same-cells)).

The batch-correction workflow compares source mixing and structural preservation.
CyteArc's `metric_*` methods provide evidence, not an automatic winner.
Never correct a variable that is indistinguishable from the condition of interest and then claim the condition was preserved.

### Annotation, contrasts, and differential expression

Use [](tutorials/annotation.ipynb) to combine marker specificity, AUC, expression fraction, and known positive and negative markers.
Identify mixed populations explicitly and retain uncertain labels.

Marker search treats cells as observations.
For condition-level inference, use [pseudobulk export](tutorials/condition_comparisons.ipynb#pseudobulk_and_differential_expression) to aggregate by biological replicate and export counts to a replicate-aware statistical method.
Descriptive pseudo-replicates made by splitting the same cells are not independent biological replicates.

Separate three questions that require different evidence:

- whether population abundance changes across samples;
- whether expression changes within a defined population;
- whether the population definition itself changes.

### Trajectories and fate mapping

Use pseudotime only when the graph and biological question support a plausible continuous process.
Source and sink labels, or a per-cell direction score given to `fate` in place of a pseudotime, supervise the orientation, and `trajectory.states` finds the initial and terminal states of a walk that a score directs.

- Use [](tutorials/pseudotime.ipynb) for source and sink scoring, genes that correlate with pseudotime, and [expression modules](tutorials/pseudotime.ipynb#expression_dynamics) that catch genes that peak partway.
- Use [](tutorials/fate_mapping.ipynb) for multiple terminal outcomes, and for a map that `scores.potency` directs without source cells.
- Use `trajectory.states(graph, score, n_states=...)` to find the initial and terminal states when the ends are not known, then pass the artifact to `fate` as `sink_labels` with `sinks=found.terminal`, or with the states you choose. The roles need a direction: without one, at `beta=0`, enrichment follows the cells' degrees. Choose `n_states` a few above the populations expected along the process, and trust the terminal states that persist when it changes by one or two. Check each terminal state with markers: a late intermediate state where the walk slows, such as pre-endocrine cells, can also hold more than its share of the walk's time.
- Use [](tutorials/lineage_dynamics.ipynb) for genes along each lineage, where each pair of lineages parts, the drivers of each fate there, and lineage modules.
- To find every gene that changes along a pseudotime or a lineage, pass `method="any_shape"` to `trajectory.markers` or `trajectory.lineage_markers`. Their default, a correlation, ranks the genes that rise or fall steadily and misses those that peak partway. Rank the genes whose `status` is `changes` by `log2_fold_change`, because thousands of cells make small changes significant. The p-values describe these cells, not other donors.
- Use [](tutorials/lineage_curves.ipynb) for lineage curves, placing points on them, and candidate sinks from a cluster tree.
- Use `trajectory.lineage_membership` to call which lineages each cell follows, `"shared"` or `"none"`, instead of each cell's largest fate probability, which hides cells on no trajectory and uncommitted cells. The call keeps a cell on each lineage while its probability for it stays at least `band` times what the lineage's trunk receives, the earliest tenth of the cells outside the sinks in the cell's graph component, so a fate that the progenitors give a small share keeps their trunk, and a committing cell leaves lineages rather than joining one. Pass `trajectory.branch_cells` of two lineages as the `cells` of `trajectory.drivers`, with `lineages=[first, second]`: its table holds each gene's correlation with each of the two fates' probability among those cells, by which to rank the genes that rise with each fate and compare the two lists; report the `"none"` cells rather than dropping them unexamined. A pair whose shared cells do not come before its parted cells has no branch point, and `branch_cells` refuses it. A lower band moves the branch points later, so report the band with the branch points.
- Use [the trajectory checks](tutorials/lineage_curves.ipynb#trajectory_validation) to check graph components, probability rows, the order of a lineage scored on its own cells, the direction against a potency score, the cells that follow no lineage, and branch points.

Compare plausible source and sink definitions when the endpoints are uncertain. Check validity keys, graph components, terminal probabilities, and expected marker trends. A pseudotime scores one connected component of its graph, the largest unless `component_policy="sources"` asks for the one that holds the sources; read `component_sizes` from `load_pseudotime` and report the cells left unscored. The default potential solves graphs of a million cells in under a minute. Pass `method="truncated"` only to reproduce a pseudotime of a release before 1.4.0, and with it, on a graph of several hundred thousand cells, pass `max_iterations` so that a slow solve stops with `PseudotimeConvergenceError` instead of running for hours. To follow a process through some groups of a large graph, pass their cells as `cells` to `trajectory.pseudotime` and `trajectory.lineage_tree` rather than building a new graph: the subgraph that they induce keeps the neighbors that the whole dataset chose, so it orders the cells by the variation of the whole data, and it can split into components where the groups' edge cells lose their neighbors outside. Build a graph on the groups' own variable genes and PCA instead when the question concerns variation within the groups that the whole-data reduction may not resolve, such as a subtle state change inside one lineage, and compare the two orderings when the answer depends on it. To orient fate mapping without naming a source, call `fate(sink_labels=..., graph=..., direction=score, sinks=[...])` with a score that rises from the start to the ends, such as the `cell_potency` artifact of `scores.potency` or a pseudotime computed by another tool; reverse only a score from another tool that falls along the process. A direction score must score whole graph components; report the components that it leaves out of the map, and compare the map with one directed by a pseudotime when both are plausible. When a process branches, prefer lineage markers or drivers to a pooled pseudotime for fate-specific genes, and leave the endpoint cells out of driver searches. Treat cluster-tree leaves as candidate sinks to check with markers; a tree can chain similar endpoints, so prefer the terminal states of `trajectory.states`. A pseudotime or fate artifact is a model-based summary, not evidence of causal lineage.

`scores.potency` scores how differentiated each cell is from its own expression on a STRING protein interaction network, so it can direct a fate map when no source population can be named, or check the sources chosen for a pseudotime. The `differentiation` array of its `cell_potency` artifact rises along the process, so pass the artifact to `fate` as `direction` unchanged. Score the cells of the graph that `fate` walks on, such as a run's `analysis_cell_selection`, since `fate` refuses a score of other cells. Before trusting the direction:

- Read the network's coverage from `load_potency`: `genes_matched`, `genes_used`, `edges_used` and `matched_by`. Features named by gene symbol need `species=`. An assay that matches fewer than 5,000 network genes is refused, and the fifteen systems of the methods comparison matched 11,141 to 16,782.
- Check the order against stages or markers that the score did not use: the least differentiated cells should be the known progenitors. Compare it with the order of the stored `signaling_entropy` array, which every artifact holds beside `ccat`, and report where the two measures disagree.
- Treat a tissue that the comparison did not cover as untested. On fifteen systems of known order, both measures ordered the pancreas, the intestine, the ureter and neurogenesis. The signaling entropy rate left the mouse and human thymus unordered where CCAT ordered them, both measures reversed the epidermis by ranking spinous keratinocytes above basal ones, and neither ordered the oligodendrocyte lineages of the hippocampus and the neocortex ([Methods and limitations](reference/methods.md#potency_method)).
- Both measures rise with sequencing depth, so a deeply sequenced cell looks less differentiated than a shallow one of the same stage. Check that the score does not follow `<assay>_nCounts` within a population, especially across samples of different depth.
- When source cells are known, compare the potency-directed map with a pseudotime-directed one over the cells valid in both and outside the sinks: correlate each fate's probabilities, and compare each cell's most probable fate among the cells that one fate dominates. Uncommitted cells spread their probability over several fates, so their most probable fate can change with small differences in the direction.
- Smoothing with `graph=` is opt-in. In the comparison it sharpened the pancreas order but deepened the reversals where the measures fail, so a smoothed score needs the same checks.

### Regulons, chromatin activity, and gene programs

Use [](tutorials/regulons.ipynb) for RNA regulons, motif and binding-peak activity in ATAC
cells, and co-regulated gene programs.
Treat every regulon as a hypothesis about regulation, not as evidence of binding or causality.

- A SCENIC regulon combines co-expression with motif enrichment near target genes.
  GRNBoost2 is stochastic: rerun `regulons.grn` with a second `random_seed` and report regulons
  and targets that persist across seeds.
- Use a cisTarget database for the same species and gene naming as the expression data, and a
  JASPAR or cisTarget motif collection with the factor annotations it was built for.
  `prune_modules` logs how many modules each database skips because it lacks a fifth or more
  of their genes, and refuses one that skips them all; check how many modules survive. A factor
  with many annotated motifs passes by chance more often, so prefer direct annotations or a
  JASPAR ranking from `rank_genes_by_motifs` ([measured shares](reference/api/regulons.md#choose-the-motif-data)),
  and report what passes as co-expression near motifs, not as binding.
- The Aerts lab's cisTarget databases and motif tables state no license terms, and the v10
  motif collection includes motifs derived from TRANSFAC Professional, a commercial database.
  Confirm their terms before commercial work.
- chromVAR measures accessibility of every peak that matches a motif. Paralogous factors share
  motifs, so a motif deviation names a motif family; pair it with the factor's expression or a
  binding experiment before naming one factor. Cells that expect fewer than one fragment in a
  set have no value.
- CUT&RUN, CUT&Tag, and ChIP-seq peaks measure binding in the profiled cells. Peaks from a cell
  line or another cell type describe that context; remove blacklisted regions before mapping
  them onto your peaks.
- Region-to-gene links need RNA and ATAC from the same cells. Links from metacells are
  associations, so report them as candidate enhancers.
- Choose the genes of gene programs with `regulons.varying_genes`, which keeps every gene that
  differs between metacells more than noise explains. With many cells most expressed genes pass,
  so read its result as "differs", not as "differs much".
- Choose how alike two gene programs may be, not how many there are:
  `gene_programs(..., parameters=GeneProgramParameters(maxProgramCorrelation=0.85))` adds programs
  for as long as a distinct one fits. Compare limits such as 0.7 and 0.85, and report the limit
  with the number, since programs shade into each other and no number is the true one.
- Gene programs group genes that co-vary across metacells. Build them from independent samples
  (metacells or pseudobulk), never from smoothed cells, whose shared counts inflate correlations;
  the membership threshold screens chance groupings but is not a calibrated test of a program.
  Factors nominated by motif enrichment of a program are candidates to test, not its
  demonstrated regulators.
  For a program of more than 200 genes, test the 200 with the highest membership
  (`programs.groupby("source").head(200)`), which name known factors more often than all of them.

### Perturbation screens

A pooled screen labels each cell by the guides it carries, so every downstream comparison depends on guide calls. Call guides from the guide counts with `perturbation.call_guides`, or import Cell Ranger's calls with `perturbation.import_guide_calls`, and inspect `plots.guide_calls` before labeling cells by perturbation with `perturbation.labels`, which names the genes that each cell's guides target. Then measure with `perturbation.efficiency` whether each perturbation changed its own target gene, and with `perturbation.edistance` how far it moved its cells from the control cells. Use [](tutorials/crispr_screens.ipynb) for a screen analyzed from download to results, the [Perturbation API reference](/api/perturbation.html) for each method's settings, checks and records, and the [perturbation recipe](/api/pipeline.html#perturbation) for the stages of one run.

- Run the analysis as one durable run with `ds.pipeline.perturbation(labels={"controls": [...]})` once the guide assay, the control targets and the expression assay are known. The run calls the guides, labels the cells, measures each target's efficiency and E-distance and, on request, Mixscape's classes, the association tests over the highly variable genes, and the clusters of the profiles; it records every setting and each stage's numbers, reuses what earlier calls computed, and refuses settings that a stage would refuse before it writes anything. Give it the cells and the RNA settings of the RNA run that the analysis already uses, such as `cells=rna_run` with that run's `hvg`, `normalization`, `pca` and `harmony`, so that its E-distances and signatures read that run's PCA. Call the methods one by one when a step needs a choice that the recipe does not offer, such as a table of pairs to test, and read the stage summaries of `run.report()` in the order of the checks below before any result. In a high-MOI screen, pass `associations={"moi": "high"}` with `efficiency=False` and `edistance=False`, and leave `mixscape` and `clusters` off: the run refuses the stages that compare each perturbation with control-only cells.
- Call with the default `method="poisson_gaussian"` unless the study needs another method. The Poisson-Gaussian model fits each guide to the cells that hold any of its UMIs, as a Poisson background of ambient molecules and a Gaussian of the cells that carry the guide (Replogle et al. 2022), so cells without a UMI of the guide do not shape its threshold, and a cell can carry any number of guides.
- `method="gaussian"` reproduces Cell Ranger's calls. The two-Gaussian fit includes the cells without a UMI of the guide, so when few cells carry each guide the fit can split those cells from the cells with ambient UMIs and call the latter. A warning names this case when more than half of the cells with a call have several guides; inspect the fits with `plots.guide_thresholds` before using such calls, or call with `poisson_gaussian`.
- `method="fixed"` calls each guide from one UMI floor; choose the floor before seeing the calls, such as one that a published analysis used.
- `method="top_guide"` suits a low-MOI screen where each cell should carry one guide. A cell whose top guide holds too small a share of its guide UMIs gets the label `"Negative"` from `top_guide`, while the maximum rule of the [SCEPTRE book](https://timothy-barry.github.io/sceptre-book/assign-grnas.html) flags such a cell as holding several guides; tell these cells from cells with too few guide UMIs by `top_fraction` and `total_umi`, and do not count them as untransduced. Perturbation labels keep them `"Negative"`.
- Check the fits before using fitted calls. The warning of `call_guides` counts the fits that call no cell, `load_guide_thresholds(calls).table` lists the status and threshold of each guide in each sample, and `plots.guide_thresholds(calls, guides=[...])` shows a guide's counts, the posterior of the cells that carry it, and its threshold. A guide whose fits call no cell has no calls, which does not show that no cell carries the guide.
- Check the multiplicity of infection (MOI) that the design intended. In a low-MOI screen most called cells carry one guide, and cells with several calls are droplet doublets or cells with several integrations; analyze the cells with one called guide, which `select_cells(calls, value="n_guides", low=1, high=1, keep_bounds=True)` selects. Dual-guide constructs and high-MOI screens put several guides in each cell by design.
- Every cell holds a few ambient guide molecules. A cell called `"Multiple"` whose top guide holds nearly all of its guide UMIs (`top_fraction`) may carry one guide plus ambient molecules of others; report how many cells this affects instead of reassigning them.
- A cell called `"Negative"` has no confident guide: its guide was not captured, or the cell was not transduced. Negative cells are not controls. Controls are the cells that carry control guides only, which `perturbation.labels` labels `"control"` from the control targets it is given.
- Background guide levels differ between droplet runs. In a merged store, import each run's call file with its own `barcode_prefix` and a cell selection of that run. `call_guides` fits each run separately with `sample_column`; use `sample_column` only when each run holds enough cells that carry each guide, since a fit sets the guide's threshold from those cells. Otherwise fit all cells together, as Replogle et al. (2022) did after evening the sequencing depth across GEM groups.
- Name the controls from the guide assay's target column, which a 10x import fills from Cell Ranger's feature reference: read the distinct targets of `ds.CRISPR.feats.fetch_all("target_gene_name")` and pass the exact names, such as `controls=["Non-Targeting"]`. CyteArc never guesses controls. A library can hold several kinds of control guide; in a knockout screen, safe-targeting guides cut the genome at sites without a known function while non-targeting guides do not cut, so name the kinds that the study designed as its control group. Pass `targets` for guides whose target the column misses or names wrongly.
- Choose the policy from the design. The default `policy="single"` labels a cell whose guides target several genes `"Multiple"`, which suits a low-MOI screen, where such cells are mostly doublets or cells with several integrations. `policy="combinations"` labels such a cell with its genes, such as `"GENE1+GENE2"`, for a screen designed to perturb gene pairs. In a high-MOI screen each cell carries several guides at random, so most combinations hold few cells; analyze each gene across the cells whose guides target it, from each cell's genes in `load_labels(labels).targets`, which both policies keep.
- Compare each gene's cells with the `"control"` cells, and keep `"Multiple"` and `"Negative"` cells out of per-gene comparisons: a `"Multiple"` cell carries guides of several genes, and a `"Negative"` cell has no confident guide, so neither belongs to one gene or to the controls. Under `"combinations"`, keep the combination labels out of single-gene comparisons too.
- Labels merge the guides of each gene. A cell with two guides of one gene, or with a gene's guides and control guides, gets the gene's label, while its guide calls say `"Multiple"`. Merging changes the counts most where cells carry several guides: dual-guide constructs whose two guides target one gene, and screens at a higher MOI, where a gene's guide can sit beside a control guide or a second guide of the same gene. Report how many cells the merge moved by comparing `guide_label` with `label` in `load_labels(labels).cells`.
- Check that each perturbation changed its own target gene before reading its effects on other genes: `perturbation.efficiency(labels)` compares each target gene's expression in the cells of its perturbation with the `"control"` cells. Read `remaining_fraction`, the share of the control expression left in the perturbed cells after scaling each cell to a common library size, rather than the ratio of `mean_umi` to `control_mean_umi`, which also follows each group's sequencing depth. CRISPR interference should leave less than 1, such as 0.2 for an 80% knockdown, and CRISPR activation more than 1. A Cas9 knockout lowers its target's transcripts mainly when nonsense-mediated decay degrades the edited transcripts, so in a knockout screen a fraction near 1 does not show that the edit failed. Report perturbations whose target did not move as unconfirmed, not as perturbations without an effect.
- A guide can fail to edit its target, and the cells that carry it then look like controls. A gene's label pools the cells of all its guides, so compare the guides of a gene before trusting a gene-level effect: `perturbation.efficiency(labels, by="guide")` measures each guide on its target gene, and `select_cells(calls, include=["GUIDE-1"])` selects the cells of one guide.
- Weigh each row of the efficiency table by its cells and by the expression of its gene. Few cells (`n_cells`), or a gene with few UMIs in the control cells (`control_mean_umi`), give a noisy fraction and a test with little power. A `log2_fold_change` of minus infinity means that the perturbed cells hold no UMI of the gene, which can happen by chance when the gene is lowly expressed and the perturbation has few cells; read it with `n_cells` and `adjusted_p_value`. The p-values treat cells as independent, which suits this check of a perturbation's own target; test effects on other genes across replicates, as below.
- In a row with the status `"no_control_expression"`, the control cells hold no UMI of the target gene, so the row has no fraction. A knockdown of such a gene cannot be measured, since the cell type may not express the gene at all; in an activation screen, a `mean_umi` above 0 with a small `adjusted_p_value` shows that the gene was switched on.
- Check each `"no_feature"` row, whose target matched no feature of the expression assay, neither by the feature ID that `id_column` gives its guides (`target_gene_id` in a 10x import) nor by a unique feature name equal to the target; the warning of `efficiency` counts these rows and names a few. An ID from another annotation release, a gene symbol that the expression assay spells differently or holds twice, and a target that is not a gene, such as an enhancer, leave a row unmatched. Fix the match with `id_column`, or with the `targets` of `perturbation.labels`, rather than reporting the perturbation as ineffective. In a screen of enhancers or other non-coding regions, measure each target's effect on nearby genes with a differential expression test instead.
- Efficiency compares single-target cells only: the cells whose guides target one gene, with or without control guides, and with `by="guide"` the cells whose one called guide is that guide. `"Multiple"` cells, combination labels and `"Negative"` cells stay out. In a dual-guide screen, where each cell carries two guides of one gene, few cells have one called guide, so measure by target. Report `n_cells` beside each fraction, and in a high-MOI screen, where few cells carry one target alone, measure a gene across all the cells whose guides target it, from `load_labels(labels).targets`.
- Rank perturbations by the strength of their effect on the cells with `perturbation.edistance(labels, coordinates)`, which compares the cells of each perturbation with the `"control"` cells over the whole space of the coordinates. Use a space fitted on all the cells of the screen, perturbed and control alike, such as the PCA of a standard run, so that it holds the directions in which perturbations move cells. E-distances depend on the dimensions and scale of the space, so compare them within one table, or between tables measured on the same coordinates, never across datasets or spaces.
- When the cells come from several runs or lanes and the perturbations are spread unevenly across them, differences between runs also move cells. Measure on coordinates corrected for the runs, such as a `batch_correction` artifact, so that a perturbation sequenced mostly in one run does not look distant because of its run.
- Read each E-distance with its `n_cells` and `adjusted_p_value`. Few cells give a noisy distance, which can fall far below 0 for a few widely spread cells, and a test with little power, and a row's smallest p-value is 1 / (`n_permutations` + 1), so raise `n_permutations` when many rows are tested and the smallest adjusted p-values sit at that floor. The E-distance measures how far a perturbation moves the center of its cells, so a perturbation that only widens or splits its cells without moving their center, or that changes a few genes strongly without moving far in a PCA, scores low: a small E-distance does not show that a perturbation had no effect. A perturbation whose target gene did not move in `efficiency` but whose cells moved far can point to a guide that acts away from its target; compare its guides with `by="guide"` before reporting the effect.
- The permutation test treats cells as exchangeable, which suits ranking the perturbations of one screen. Report effects that must hold across runs or donors from tests across replicates, as below.
- In a knockout screen, compute Mixscape's perturbation signature with `perturbation.signature(labels, coordinates)` before asking which cells a perturbation changed. Use the PCA that the analysis already uses, fitted on perturbed and control cells alike, with `dims` up to its components (Seurat's vignette uses 40), and pass the replicate or lane column as `sample_column` when the runs differ, so that each cell is compared with control cells of its own run. Keep `n_neighbors` (20) well below the control cells of the smallest sample; a sample with fewer control cells than `n_neighbors` is refused, and a sample with barely more gives cells almost the same neighbors.
- The signature subtracts what a cell shares with nearby control cells, such as its cell-cycle phase, so a perturbation that moves cells along a direction where control cells also vary, for instance into another cell-cycle phase, can lose part of its effect in the signature. Read the expression of the perturbed cells as well before concluding that a perturbation changed nothing.
- Call knocked-out cells and escapers with `perturbation.mixscape(signature)` in a knockout screen, where some cells keep their target's function, and measure a target's effects on its KO cells, `select_cells(classes, include=["GENE1 KO"])`, so that escapers do not dilute them. Report each target's KO share from `load_mixscape(classes).targets` beside its efficiency: a target with a low KO share and a remaining fraction near 1 likely failed, while a high KO share confirms the edit.
- A `"few_de_genes"` target has fewer DE genes than `min_de_genes` against the control cells, so Mixscape calls all its cells escapers; this means no detectable effect, not proof that the edit failed. A `"few_cells"` target had fewer KO cells than `min_cells`. In a CRISPR interference or activation screen, where every cell's target moves by degree, prefer the efficiency and E-distance of each target, and use Mixscape's classes to describe responders rather than to discard cells.
- Mixscape's DE genes treat cells as independent and its posterior assumes equal priors, so borderline cells can change class between settings. Read `posterior` near 0.5 as uncertain, and compare KO shares rather than single cells.
- Ask which genes each perturbation changes with `perturbation.associations(labels, features=hvg)`, which tests every target against every gene of a feature selection, or pass a table of `target` and `feature` pairs for a focused question, such as a pathway's genes. Pass the replicate or lane column as `sample_column`, and add as `covariates` any numeric cell column, such as the mitochondrial share, that differs between guides for reasons other than the perturbation.
- In a high-MOI screen, where each cell carries several guides by design, test with `moi="high"`: a target's cells are all the cells whose guides target it, whatever else they carry, compared with every other labeled cell, and the covariates add each cell's log detected guides and log guide UMIs, so every labeled cell needs guide UMIs; call guides on `select_cells(calls, value="total_umi", low=1, keep_bounds=True)` when some cells lack them. Keep the default `resampling="conditional"`, which stays valid when sequencing depth drives both guide detection and expression. When the calibration grade is moderate or severe, consider covariates the formula lacks, such as cell type, and a higher `min_nonzero`, such as 15; with few pairs, test again with `approximation="none"`, which takes each p-value from the random sets alone, and `resampling="permutation"` for speed, as the [SCEPTRE book](https://timothy-barry.github.io/sceptre-book/) suggests.
- For a CRISPRi screen of enhancers, pass a table of each candidate enhancer with the genes near it, taken from all expressed genes, since an enhancer's genes need not be highly variable, and `side="left"`, since CRISPRi lowers the genes that an enhancer drives. An enhancer is not a gene and has no positive control of its own; guides that target transcription start sites give the positive controls. A test of every target against every gene costs about 499 random sets for each pair, each summing the target's cells, so in a screen of thousands of targets keep trans tests to the targets and genes that a question needs.
- Read the calibration check before the discoveries. `load_associations(tests).calibration_grade` grades the false discoveries among negative-control pairs, groups of control guides tested against the other control cells, or at high MOI against all other cells; it should be `"excellent"` or `"mild"`. A `"moderate"` or `"severe"` grade means the test is miscalibrated for this screen, for instance because a control guide behaves unlike the others or a covariate the formula lacks separates the cells, so fix the covariates or drop the guide before trusting any discovery. Count the false discoveries by their `control_guides` in `load_associations(tests).calibration`: when they concentrate in a few control guides, as large shifts of single genes, those guides act on genes of their own, through an off-target effect for instance, rather than the test being miscalibrated; leave them out of the controls by leaving out the cells that called them, and test again. Do not give them a target of their own instead, which would make every later stage test them as perturbations. [Methods and limitations](reference/methods.md#interpreting-the-comparisons) reports such guides in Replogle et al.'s K562 screen.
- Read the positive controls, each target with its own gene, as the power check: in a knockout or CRISPRi screen most targets should lower their own gene. A target whose own gene does not move had a weak perturbation, or its gene is too sparse to test; compare it with its efficiency before reading its trans effects as absent.
- The fold changes come from the pair's own fit, as SCEPTRE's do, so they shrink toward 0 when a target has many cells next to the controls. Use them for the direction and the ranking of effects, and the p-values for significance; for effect sizes to report, compare the target's cells with the control cells directly, as `efficiency` does for the target gene.
- Testing every target against thousands of genes makes many tests, and the Benjamini-Hochberg adjustment spans them all: restricting the features to the highly variable genes is a choice that changes which effects pass. Say which features were tested, and treat a target's discoveries as a set of affected genes rather than as proof about any single gene. With `integration="singleton"`, each guide is tested alone, which finds guides that disagree with the other guides of their target.
- Ask which perturbations act alike with `perturbation.profiles(labels, features)` and `perturbation.cluster(profiles)`. Pass the GEM group or lane column as `sample_column`, since each sample's control cells set its z-scores. Profile Mixscape classes in a knockout screen so that escapers do not dilute the profiles, and profile by guide (`by="guide"`) to check that a target's guides agree before reading its cluster. Mixscape classes keep only the targets it could fit, so in a small screen, or one where few targets have knocked-out cells, profile every labeled cell (`profiles={"cells": "labeled"}` in `pipeline.perturbation`) and restrict the clustering to the targets with a clear effect instead.
- Cluster only perturbations with a clear effect: weak perturbations have flat profiles whose correlations are noise and land in clusters by chance. Pass `perturbations`, such as the targets with a significant E-distance and a remaining fraction below about 0.7, and say which filter chose them. Replogle et al. required 50 differentially expressed genes, 25 cells and 30% knockdown, so a different filter gives a different set.
- Read a cluster as a hypothesis that its perturbations share a function, such as a complex or a pathway, and check it against known biology before reporting it. HDBSCAN leaves many perturbations unassigned (-1), which means no dense group, not no effect; their `probability` of 0 says so, and a low probability marks a member at a cluster's edge. Correlation ignores the strength of an effect, so pair a cluster with the efficiency and E-distance of its members.
- Cells from one droplet run are not independent replicates. Test differential expression against controls across replicates, such as runs or donors, by pooling cells per perturbation label and replicate with `compare.compute_bulk`. The labels belong to the guide assay, so name the expression assay with `from_assay`, and leave out `"Negative"` and `"Multiple"` with `null_vals`.

### Lineage tracing and immune repertoires

Use [](tutorials/lineage_tracing.ipynb) for clones marked by lineage barcodes and the fates they took, [](tutorials/lineage_recorders.ipynb) for clones cut from a lineage recorder's phylogenies, [](tutorials/mitochondrial_lineage_tracing.ipynb) for clones called from mitochondrial DNA variants, and [](tutorials/immune_repertoires.ipynb) for T and B cell clonotypes.

#### Clones and lineage tracing

A clone is the set of cells that descend from one ancestor cell. Import the clones that a lineage tracing tool assigned with `clones.import_clones`, or take them from a cell metadata column with `clones.from_column`, and check the artifact's count of unmatched barcodes before measuring how the clones expand, how diverse each sample is, which clones groups share, which fates are coupled and which fates the clones of early cells took.

- Measure expansion within each sample with `clones.expansion(clones, group_by=sample_column)`: a clone size is then a count of one sample's cells. Without `group_by` the cells of a clone in several samples add up, which suits a single sample or a question about the whole population.
- Keep the default bounds in cells to compare samples of different sizes. Frequency bounds, such as scRepertoire's `(0.0001, 0.001, 0.01, 0.1, 1)`, depend on the sample's size: one cell of a sample of 1,000 cells already has the frequency 0.001, so compare frequency categories only between samples of similar size.
- Expansion categories are per-cell labels. Color the embedding by them and draw `plots.clonal_expansion(expansion, group_by=cell_type_column)` to see which cell types hold the expanded cells. Select the cells of large clones for differential expression with `select_cells(expansion, include=["21 to 100 cells", "more than 100 cells"])`.
- Read the clonal space of each sample from `load_expansion(expansion).rank_windows` or the plot's second panel: the share of its cells that its 10 largest clones hold measures how much a few clones dominate it. A shallow sample has fewer clones to rank, so compare samples of similar depth.
- Measure diversity with `clones.diversity(clones, group_by=sample_column)` and compare samples by the Hill numbers at a common sample coverage (`hill.at_coverage`) or a common size (`hill.at_size`), not by observed indices: a sample with more cells finds more clones, so its observed richness and Shannon entropy are higher whatever its clonal structure.
- Draw `plots.clonal_rarefaction` before trusting any comparison. Curves that still rise steeply at their observed point are far from complete, as when most clones are singletons: their richness and Chao1 are poorly determined, while the Hill numbers of order 2, dominated by expanded clones, are stable. Report orders 1 and 2 when coverage is low.
- Chao1 has two common forms: `chao1`, iNEXT's and immunarch's, and `chao1_bias_corrected`, vegan's and scRepertoire's. Name the one you report. ACE is undefined when every rare clone is a singleton.
- A group far smaller than the others sets the default common size and coverage low: leave such groups out with `cell_selection`, or pass `size` or `coverage`. Diversity within clusters measures the clonal structure of each cell state, but a cluster of few cells is mostly singletons whatever its biology.
- Compare samples, tissues or cell types with `clones.overlap(clones, group_by=column)`. Report the Morisita-Horn index for how much the same expanded clones dominate two groups, and `shared_fraction_1` and `shared_fraction_2` for how much of each group's cells belong to clones the other holds. Presence indices such as Jaccard grow with both groups' cells, so compare them only between pairs of similar depth.
- Follow clones across time points with `plots.clone_tracking(clones.track(clones, group_by=time_point_column), order=[...])`, and across cell types to find clones whose cells took several fates. A clone found in one group only may be below detection in the others, not absent.
- Measure which cell types share clones with `clones.coupling(clones, group_by=cell_type_column, cell_selection=late_cells)`, on the cells of one time point. Rank pairs by their `coupling`, and use `z_score` to check that a pair beats chance: shuffled labels spread each clone over every cell type, so when clones commit to few fates most pairs fall below their null, strongly coupled pairs among them, such as neutrophils with monocytes on LARRY's day-6 cells. Keep the default `share_cosine`, which counts every clone once, so that a few large clones do not set a pair's coupling; `abundance_cosine` weighs clones by their cells.
- Coupling and its null treat the cells as exchangeable: the permutations shuffle labels across all cells with a clone, so a z-score says how unusual a pair's sharing is within this sample, not across animals or replicates. Treat coupling as exploratory, and compare it between conditions by computing it per replicate and comparing the values with a method that treats replicates as observations, such as those of [CytePool](https://docs.nygen.io/CytePool/).
- Ask which fates the clones of early cells took with `clones.fate_bias(clones, group_by=cell_type_column, early=early_cells, late=late_cells)`, the early cells at the first time point and the late cells at later ones, sharing no cell. Every early cell of a clone gets its clone's fractions, so count clones rather than early cells when you summarize, and report how many early cells have late clone-mates at all, since the others have no bias.
- Read the tests of `load_fate_bias(bias).clone_fates` by `q_value` within each fate. A clone of a few late cells cannot reach a small p-value, so the significant clones are the large ones. Each clone is compared with all late cells, those without a clone included; when the barcode is detected less in some cell types, pass only late cells with a clone as `late`, so that clones are compared with each other. Like coupling, the tests treat the late cells of one sample as exchangeable, so they rank the clones within it; compare fate bias between conditions per replicate. The dominant fate of early cells is also the outcome against which to score fate predictions from expression alone, such as `trajectory.fate`.
- Compare expansion or diversity between conditions with one value per sample, such as each sample's fraction of cells in clones of more than two cells or its Hill number at a common coverage, since the cells of one sample are not independent observations. Take each group's sample, condition and other labels from the record's `group_keys`, such as `diversity.hill.join(diversity.group_keys, on="group")`, rather than splitting the group's name, whose labels are joined by commas.
- Lineage barcodes that a tool extracted but did not group into clones, such as TREX's `molecules.txt`, pycashier's reads or BARtab's counts, are imported with `clones.import_barcodes`, which filters nothing. Read `load_barcodes(barcodes).libraries` and draw `plots.barcode_calls(barcodes)` first: one-read molecules and barcodes of one or two UMIs are mostly sequencing errors and ambient molecules, and most labeled cells should carry the few barcodes that the method's infection rate predicts. Import the libraries of one experiment together, naming each with `library`, such as CellTag-multi's RNA and ATAC reads, so that their cells can share clones; keep separately labeled populations, such as two transductions, in separate imports, since their barcodes come from independent draws.
- Call clones from imported barcodes with `clones.barcode_clones(barcodes, preset=...)`, naming the method that made the barcodes: `"larry"`, `"trex"`, `"celltag"` or `"celltag_multi"`. A preset sets each threshold to the method's published value, and the published values suit the sequencing depth of the published experiments: check the artifact's diagnostics, `ds.artifacts.inspect(clones).diagnostics`, which count what each rule removed, and if a rule removed most of the molecules or barcodes, such as `min_reads=10` on a shallow library, lower that one threshold rather than drop the preset. Identical barcode sets, LARRY's rule, split a clone whose cells lost a barcode to dropout. TREX's pruning splits it too when its cells lost different barcodes, since each such cell links only to the cells that kept every barcode, and TREX prunes an edge whose two cells share no neighbor. The CellTag presets' Jaccard graph, which prunes nothing, keeps such cells together at the cost of joining clones that share barcodes. Pass `within` the mouse or the independently labeled population, so that clones of different animals never merge.
- After calling barcode clones, read `load_clones(clones).diagnostics`. Its `mergedBarcodes` are the barcodes that correction merged as errors, and its `expectedChanceMatches` the pairs of compared barcodes that fall within `max_distance` by chance alone, which grow with the square of the barcodes compared. When correction merged barcodes, an expectation near or above their count means that it merges unrelated ones. Each chance match also links two barcodes, so an expectation that reaches a tenth or more of the `distinctBarcodes` starts to chain barcodes, and their cells, into large clones: on synthetic clones of at most 9 cells, TREX's rule expected 0.30 chance matches per compared cloneID at 200,000 cells, which gave a clone of 1,393 cells, and 1.5 at a million cells, which put four in five cells into one clone. A `largestCloneShare`, the largest clone's cells over the cells given a clone, far above the share of the next clones, or above what the labeling allows, suggests the same chaining. Either one calls for a smaller `max_distance`, or `within` groups that compare fewer barcodes at once; call again and compare the clones. The two numbers split the work: the expectation counts how often barcodes of different components of correction agree, so it measures chance merging while many components remain, and the largest share measures chaining however far it went. A group of one barcode and its errors therefore expects nothing, as TREX's own 10x test output, mostly one cloneID and its errors, expects 0.0002 chance matches beside 89 merged, and so does a group that correction chains into one component, whose largest share reads close to 1.
- Lineage recorders, such as DARLIN, PEtracer and DNA Typewriter, write edits that accumulate in each cell's target arrays. Import a pipeline's allele files with `clones.import_alleles` and draw `plots.recorder_states(alleles)` before building anything on them: sites that are mostly missing were rarely captured, sites that are mostly unedited carry little lineage, and a site marked in nearly every cell was edited early or in the founder, so it separates few cells. Name each DARLIN or CARLIN file's array with `integrations`, and the slots of contracted DNA Typewriter tapes; the import counts and warns about insertions in slots beyond them, and many such insertions mean that a length is wrong.
- Tree builders, not CyteArc, turn alleles into phylogenies: export with `clones.export_characters` for Cassiopeia or LAML. Where cells hold several alleles of one integration, the export keeps the most abundant one and warns, so check the warning's count against the number of cells: many such cells point to doublets or noisy integrations, which the pipeline's own filters, such as Cassiopeia's `pass`, are meant to remove first. An allele bank that ranks DARLIN alleles by their generation probability fits only alleles annotated by the same pipeline, which `load_alleles(alleles).files` names: CARLIN's MATLAB notation and darlin-core's place some events one base apart.
- Call clones from recorder alleles with `clones.allele_clones`, within each mouse. DARLIN's rules are `method="graph"` with `max_frequency=float(np.nextafter(2e-5, 0))`, the largest number below 2×10⁻⁵ since `max_frequency` keeps alleles at most its value, `max_samples=1` and `max_alleles=3`, given each array's bank as `frequencies`; CARLIN's are `method="p_clonal"` at `fdr=0.05`, whose p-value grows with the edited cells, so beyond tens of thousands of cells only the alleles missing from the bank, which take a rate of 0, survive it; prefer the graph there. Read the artifact's `bank_coverage` before the clones: most distinct alleles of an experiment are missing from any bank, since rare alleles arise once, but the alleles that hold most cells arise often and a bank of the same notation lists them. A bank that lists few of the cells' alleles is in another notation, and the alleles it misses count as rare and join unrelated clones. Without a bank, frequencies come from the cells and the alleles of large clones look frequent, so large clones split or vanish. When the diagnostics show many `cellsInClonesWithTooManyAlleles`, a frequent allele joined clones: lower `max_frequency` or `max_samples` rather than raise `max_alleles`.
- Cut a recorder's phylogeny into clones with `clones.phylogeny_clones(phylogeny, time=t)` when its trees are dated, as PEtracer's and DNA Typewriter's are in days. A clone at time t holds the cells of one lineage alive then, so an early cut gives a few large clones that span many fates and a late cut many small ones; compare cell types by the clones they share at several cuts rather than one, and report the cut with each result. Draw each cut with `plots.phylogeny(clones)` before comparing: one wedge that holds most cells, or gray wedges of many small clones, shows what a cut leaves for the comparison to separate.
- Cut at a depth, the branchings below each root, when the trees' lengths are not times (`time_unit=None`). Depth follows how finely the recorder resolved each part of a tree, so a depth compares clades within one tree better than across trees or experiments.
- Check the diagnostic `cellsInNoTree` after importing a phylogeny: cells whose recorder alleles were too sparse to place have no clone at any cut, and every summary leaves them out. Check the phylogeny's `leafTimeSpread` before cutting late: in a tree whose leaves end at different times, cells whose leaves end before the cut are in no clone, which the cut's `cellsBeforeCut` and a warning count.

#### Immune receptor repertoires

Single-cell immune profiling reads each T or B cell's receptor beside its transcriptome. Import the contigs with `repertoire.import_receptors` and inspect `plots.receptor_qc` before defining clonotypes or reading any repertoire statistic, since every later result counts cells by their chains.

- Import the TCR and the BCR files of one library in one call. `cellranger multi` writes them to `per_sample_outs/<sample>/vdj_t/` and `vdj_b/`; a cell with chains of both kinds is `"ambiguous"` only when both files are imported. Use `filtered_contig_annotations.csv`; `all_contig_annotations.csv` gives the same chains, since contigs outside a called cell or of low confidence do not count, and Cell Ranger's `airr_rearrangement.tsv` gives the same chains with each contig's full sequence and alignment. For other pipelines, import their AIRR Rearrangement files when they name each contig's cell in `cell_id`.
- Import for the cells of the expression analysis, such as the analysis cells of a completed run or `ds.snapshot_cell_selection()`. The V(D)J pipeline calls cells on its own, so some of its barcodes are not cells of the expression library: the `unmatchedContigs`, `unmatchedBarcodes` and `unselectedBarcodes` of the artifact's diagnostics count them, and a warning names those of no cell of the store. A few percent is usual; most barcodes unmatched points to a wrong `barcode_prefix` in a merged store, or to barcodes written with another suffix than the cell IDs, which `barcode_suffix` or `barcode_pattern` fixes.
- A cell without a receptor chain is `"no IR"`. In PBMCs most `"no IR"` cells are monocytes, NK cells and other cells without a T or B cell receptor; among cells whose expression marks them as T or B cells, many `"no IR"` cells point to a shallow V(D)J library.
- Read the chain pairings by sample with `plots.receptor_qc(receptors, group_by=sample_column)`. `"orphan VJ"` and `"orphan VDJ"` cells lost a chain in capture or sequencing, which is common; they still carry clonal information. `"extra VJ"` cells, with two alpha or two light chains, are often real: the alpha locus is not allelically excluded, so many T cells express two alpha chains, and some B cells express two light chains. `"extra VDJ"`, `"two full chains"`, `"multichain"` and `"ambiguous"` cells are more often doublets, or carry ambient chains of other cells; count them, and compare with the expression-based doublet calls of `qc.doublets` before removing them.
- A T cell with a heavy chain, or a B cell with a beta chain, is `"ambiguous"`. Look at where such cells sit in the expression clusters: scattered among T or B cells they point to ambient contigs, and in a cluster of their own to doublets.
- Count only productive contigs as chains, the default. `productive_only=False` keeps non-productive rearrangements, such as the second allele of an allelically excluded cell, which belong to studies of rearrangement itself, not to clonotypes.
- The receptor type, subtype and chain pairing are per-cell labels: select T cells with paired chains by `select_cells(receptors, value="chain_pairing", include=["single pair", "extra VJ"])` and color embeddings by them, as with cluster labels.
- Define clonotypes with `repertoire.clonotypes(receptors)` and its defaults, identical nucleotide junctions of both arms with either of two chains per arm, unless the study needs another definition, and report the options. `sequence="aa"` merges T cell clones whose junctions differ only in silent nucleotides, which arise independently, so keep nucleotides to count clones and amino acids to look for shared specificity. `dual_ir="all"` reproduces scRepertoire's clone keys and Cell Ranger's clonotypes before version 5; the default `"any"` lets a cell with a second alpha chain join the cells of either chain.
- Pass the donor as `within` when cells come from several donors: an identical receptor in two donors is a public receptor, recruited twice, not one clone. Do not pass the sample of one donor, such as two tissues or time points, since the clones that the study follows cross those samples.
- Under the default `receptor_arms="all"`, orphan cells with one chain form clonotypes of their own, apart from paired cells with the same chain. Read clone sizes with that in mind, or use `receptor_arms="VDJ"` to group T cells by their beta chain alone when many cells lost their alpha chain.
- B cells of one clone acquire somatic mutations, so identical junctions split a B cell clone into several clonotypes. Treat B cell clonotypes from identical junctions as exact sequence variants, not as clonal families. For clonal families, define B cell clonotype clusters on nucleotide junctions with `metric="normalized_hamming"`, a `max_distance` of about 10 to 20 percent, `same_v_gene=True`, `same_j_gene=True` and the donor as `within`, and report `max_distance`; the right distance depends on the repertoire's mutation level.
- Group T cells that likely share an epitope with clonotype clusters on residues, such as `metric="hamming", max_distance=1` or `metric="levenshtein", max_distance=1`, and both arms; larger distances link receptors of different specificity, and single-chain clusters (`receptor_arms="VDJ"`) link even more. Treat clusters as hypotheses for specificity, to check against epitope databases or functional data.
- Read the largest clonotypes from `load_clonotypes(clonotypes).clonotypes` and `plots.clone_abundance`, which labels each by its representative's junction, and by its number too where two share one, with `group_by` set to the sample: a clonotype that dominates one sample of many is expanded there. Select the cells of expanded clonotypes with `select_cells(clonotypes, value="clone_size", low=2, keep_bounds=True)`.
- Measure clonotypes with the clone summaries above: `clones.expansion`, `clones.diversity`, `clones.rarefaction`, `clones.overlap`, `clones.track`, `clones.coupling` and `clones.fate_bias` read a `clonotypes` artifact as clones and keep each receptor type apart, so a sample's T cells and B cells are two groups, and only groups of one receptor type are compared. In `clones.fate_bias` a late cell without a clonotype has no fate, so a clonotype's fate tests count only the late cells of its receptor type that have one. Ambiguous and multichain cells form small groups of their own, which set the default common size and coverage of `clones.diversity` low; measure one receptor type at a time with `cell_selection=select_cells(receptors, include=["TCR"])`.
- Count gene usage with `repertoire.gene_usage(clonotypes, count="clonotypes")` when comparing samples, so one expanded clone does not decide a gene's share, and with `count="cells"` when describing which genes the cells carry. Compare TRAV and TRBV shares within their locus, as the table gives them; families (`level="family"`) pool genes whose calls differ between references and pipelines.
- Export B cell contigs with `repertoire.export_airr(clonotypes, path)` for lineage trees, somatic hypermutation and isotype switching, which need IMGT-gapped alignments: run IgBLAST through Change-O on the exported sequences, or import Cell Ranger's `airr_rearrangement.tsv`, whose sequences the export carries; Cell Ranger CSVs carry no full sequences.
- Read invariant T cells from gene pairs: MAIT cells pair TRAV1-2 with TRAJ33 (or TRAJ12 and TRAJ20) and iNKT cells TRAV10 with TRAJ18; `repertoire.gene_usage(receptors, genes=("v_call", "j_call"))` finds them, and their cluster in the expression data confirms them.
- A narrow peak in `plots.spectratype` marks an expanded clone; compare spectratypes with `count="clonotypes"` to see the repertoire beneath expanded clones.

### Methods outside CyteArc

Use [](tutorials/custom_analyses.ipynb) for block streams, graph access, custom selections, external reductions, and supported export paths.
Export when the question needs RNA velocity, scVI, peak calling, FRiP/TSS, or another method outside CyteArc.
Do not write arbitrary artifact groups directly.

## Troubleshooting

Classify the problem before retrying:

- **Input or schema:** inspect the source format and verify assay, feature, and cell identifiers.
- **Run or provenance:** inspect the pipeline report (each stage's status, summary, and warnings),
  stored cell selection, feature-selection refs, artifact status, and lineage.
  `ArtifactResolutionError.code` distinguishes missing, incomplete, or changed selection inputs.
  Do not consume incomplete artifacts.
- **Resource or I/O:** inspect the configured memory budget, worker count, storage profile, and remote latency.
  If an RNA store fails to open, treat it as a missing or outdated count layout and rebuild or `repack_zarr` rather than retrying the analysis stage.
  See [](concepts/memory_and_execution.md), [measurement guidance](concepts/memory_and_execution.md#measuring-resource-use), and [](tutorials/remote_stores.ipynb).
- **Numerical or graph:** check dimensions, graph components, neighbor count, convergence, validity masks, and method-specific diagnostics.
- **Scientific ambiguity:** preserve branches, seek another independent form of evidence, narrow the claim, or report that the available design does not resolve the alternatives.

In a granular workflow, retry the lowest failed stage. A failed, interrupted, or cancelled pipeline run is not resumable; start a new run, which can reuse matching complete artifacts from the earlier attempt. Only a run that a recipe called with `run_until` paused resumes, with `ds.pipeline.resume(run_id)`, in any process that opens the store, such as one on a larger machine for the stages after `pca`, and `ds.pipeline.end_paused(run)` ends one that will not resume ([Pause and resume a run](reference/api/pipeline.md#pause-and-resume-a-run)). Before a costly rerun, or a run with a changed setting, call `ds.pipeline.plan` with the recipe's name and the same arguments: without writing anything, it reports which stages the run would reuse and which it would compute, with the reason for each, such as a changed setting, a superseding operation revision, or an earlier stage that it waits on, and what each computed stage took when an earlier run computed it ([Plan a call](reference/api/pipeline.md#plan-a-call)). For a trajectory, wrap its calls, written as they would run, in `with ds.trajectory.plan() as plan:`: the planned calls save nothing, and the plan reports which of them the store already holds and which would compute, and why, at the cost of about one graph load for each call but `lineage_tree` ([Plan a trajectory](reference/api/datastore.md#plan-a-trajectory)).

## Progress, cancellation, and deterministic comparisons

Every recipe takes `callback=`, which receives each [`PipelineEvent`](/api/pipeline.html#cytearc.datastore.pipeline_accessor.PipelineEvent) of the run, and `with cytearc.pipeline_listener(listener):` sends the events of every run started in its block to `listener`. Use either to update an external progress record. A run delivers its events in order, on the thread that runs it: `run_started`, or `run_resumed` in a process that resumes a paused run; for each stage, `stage_started`, any `stage_progress` events, and then `stage_completed`, `stage_failed`, or `stage_interrupted`, or only `stage_skipped` for a skipped stage; and last `run_completed`, `run_paused`, `run_failed`, or `run_interrupted`. While a stage runs, CyteArc's progress bars send throttled `stage_progress` events, even when progress display is off. `event.to_dict()` returns the event as JSON values for a log. A callback or listener that raises is logged and ignored, so it cannot stop or fail a run; a slow one delays the run, so hand events to a queue instead.

To stop a run, create a token, `token = cytearc.CancellationToken()`, pass it as `cancel=token`,
and call `token.cancel("reason")` from any thread, such as on a user's stop request. The run stops
at its next safe checkpoint and is recorded as interrupted with the interruption kind `cancelled`:
a stage whose work the cancellation cut short is recorded as interrupted, and one whose work had
finished as completed. The call raises `cytearc.PipelineCancelled`, which names the run, the stage
whose work was cut short, or None when no stage's work was, and the reason. A token that is
already cancelled stops the next run before it writes anything. Completed stages keep their
artifacts, so a new run with the same settings reuses them. Do not interrupt a run by mutating the
store or its records.

The durable report, `run.report()` or `run.report(format="markdown")`, records each stage's status,
timing, sampled process-tree RSS, exact created or reused artifact plans, a summary of its outputs,
and the warnings that CyteArc logged while it ran. Read the summaries before interpreting a run:
the cells that filtering removed, the variance that PCA explains, each Leiden candidate's number of
clusters and their largest and smallest sizes, the silhouette scores of cluster selection, and the
doublet rate of each sample. Report every stage warning with the result it qualifies. Granular
analytical methods return artifact references.

When comparing branches, retain the same cells, features, neighbor settings, and seeds unless one is the variable being tested.
Two runs that differ in one stage keyword, or only in their `snapshot_columns`, share every artifact
that does not depend on that difference, so their difference isolates that choice: runs with and
without Harmony share their filtered cells, highly variable genes, and PCA.
Record every deliberate difference.
A layout can vary in orientation or spacing without representing different biology.

## Analysis handoff

A useful handoff reports:

- the scientific question and unit of inference;
- the store workspace, exact cell selection, resolved feature selections, and relevant artifact refs;
- metadata roles and any confounding;
- alternatives considered and the evidence used to compare them;
- the selected result and why it is fit for the question;
- unresolved uncertainty, unsupported claims, and required external validation;
- exported files or external methods that continue the analysis.

Artifact provenance records how CyteArc produced a result.
It does not replace this study-level reasoning record.
See [](reference/methods.md) for the implemented methods and current boundaries.
