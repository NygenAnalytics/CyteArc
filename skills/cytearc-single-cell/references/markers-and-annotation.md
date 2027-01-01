# Markers and annotation

Find cluster markers, turn marker evidence into cautious cell-type labels, separate progenitors from multiplets, score gene sets, the cell cycle and differentiation potency, direct a fate map by potency without source cells, and run a final comparison with existing labels. Docs: <https://docs.nygen.io/CyteArc/tutorials/annotation>, <https://docs.nygen.io/CyteArc/tutorials/gene-set-scoring>, <https://docs.nygen.io/CyteArc/tutorials/cell-cycle>, <https://docs.nygen.io/CyteArc/tutorials/fate-mapping>, <https://docs.nygen.io/CyteArc/api/datastore.html>.

## When to use

- A partition is chosen (`clustering-and-embedding.md`) and its clusters need names.
- You need marker tables, panel checks, multiplet checks, signature scores or cell-cycle phases.
- A fate map needs a direction and no source population can be named: `ds.scores.potency`.
- Labels are final and a held-out reference exists for a post-hoc evaluation.

## Key concepts

- `markers.search(clusters, features=...)` takes an exact `cluster_labels` or `cluster_cut` ref
  and a feature-selection ref, streams counts once (remote for mounted stores) and returns
  `ArtifactRef(kind="marker_table")`. `run["markers"]` is the table for `run["clusters"]`; a
  multimodal run holds one table per modality, `run["markers_<assay>"]`, for its joint clusters.
- Columns: `score` (CyteArc specificity, 0 to 1, summing to 1 across groups for each gene; near
  1/n_groups means ubiquitous), `mean`/`mean_rest`, `frac_exp`/`frac_exp_rest`, `fold_change`,
  `auc`, two-sided Mann-Whitney `p_value`, `p_value_adjusted` (BH within each group) and
  `neg_log10_p_value` (no underflow where `p_value` reaches 0). They are one-versus-rest
  statistics over cells, not replicate-aware differential expression.
- `score` is capped by group size and number of groups: a marker with distinct values in an
  `n`-cell group and zeros elsewhere scores `(n + 3) / (n + 1 + 2 * n_groups)`, 0.14 for 10 cells
  among 40 groups. Compare scores within one partition; judge separation across partitions or
  group sizes with `auc`.
- p-values are exact for a group that can be split from the rest in at most 100,000 ways (2 cells
  among at most 447, 5 among at most 28); larger groups use the tie-corrected normal approximation.
- A group of 1 cell is skipped with a warning; its cells stay in every other group's rest and
  `markers.load` gives it no rows.
- `fold_change` is `mean / mean_rest` of the normalized values that the search ranks, with no
  pseudocount: `inf` when no other cell expresses the gene, `NaN` when no cell does (or a mean is
  negative, from signed counts). Every other column is finite, except `neg_log10_p_value` of a
  revision 1 table. With `log_transform=True` or CLR (ADT) it compares log-scale means, so compare
  it only within one assay and normalization. Tables missing `fold_change_policy` metadata raise
  `ValueError` on load; rerun `markers.search`.
- Tables of revision 1 (before release 1.3.0, without `p_value_policy`) still load, also from
  read-only stores: five-decimal statistics, asymptotic p-values for every group, and
  `neg_log10_p_value` derived as `-log10(p_value)`, `inf` where `p_value` is 0. On a writable
  store, `markers.search` recomputes them at revision 2.
- `markers.load` returns a DataFrame with a string `group_id`, rows sorted by `sort_by` (default
  `"score"`; also `"auc"`, `"p_value"`, `"fold_change"`) within each group and groups in natural
  order (`"2"` before `"10"`). Default filters keep `frac_exp >= 0.2`, `auc >= 0.6` and
  `p_value_adjusted <= 0.05`; `min_score` is `None`. Pass `None` to a filter to drop it, and
  `min_frac_exp=None, min_auc=None, max_p_adj=None` for every gene of every group.
- Each row holds `feature_name`, `feature_id` (the ID the table froze) and `feature_index`. Two genes can share a name, as `ENSG00000280987` and `ENSG00000015479` share MATR3 in the 10x Genomics human reference, so key rows by `feature_id` when one name may name several genes. `markers.export_csv` writes names only.
- A label is a hypothesis. It needs named positive markers, low lineage-negative markers and a
  plausible QC and doublet profile. Keep an explicit `unresolved` label instead of forcing a name.
- Doublet scores rise with RNA content, so plasma cells and other high-RNA types score high as
  whole clusters. Judge doublets within a lineage and per cell, not by a global cut.
- No public API saves user-assigned labels as an artifact. Store them as a live column with
  `ds.cells.insert` (mutable, unversioned, written into the store).
- AUCell and WAGGR return `kind="enrichment_scores"` (activity scores, not p-values); cell-cycle scoring returns `kind="cell_cycle"` (`phase`, `s_score`, `g2m_score`); potency scoring returns `kind="cell_potency"`. Rows follow the selection.
- `scores.potency(cell_selection, *, measure="ccat", graph=None, smoothing=0.9, species=None, network=None, from_assay=None, invalidate_cache=False)` scores how differentiated each cell is from its own expression on a STRING v12.5 protein network, by CCAT or the signaling entropy rate; one pass over the network genes' counts computes both. Its canonical array, `differentiation`, is one minus the rank of `measure` in [0, 1] and rises along the process, so `trajectory.fate(direction=ref)` takes the ref as it stands. `potency` is the rank itself; `signaling_entropy` and `ccat` hold both raw measures, unsmoothed, higher meaning less differentiated. `graph`, a connectivity map or integrated graph built on `cell_selection`, smooths the chosen measure before it ranks the cells (`d <- smoothing * P d + (1 - smoothing) * score` to its fixed point); `smoothing` must lie in (0, 0.99] and acts only with `graph`.
- `scores.load_potency(ref)` returns a `PotencyResult`: `differentiation`, `potency`, `signaling_entropy` and `ccat` in the order of `cell_selection`, with `ref`, `cell_selection`, `graph`, `measure`, `smoothing` (None without a graph), `species`, `network` (`source`, `version`, `name`, `sha256`), `genes_matched`, `genes_used`, `edges_used` and `matched_by` (`"ensembl_id"` or `"symbol"`).
- Potency genes match the network by Ensembl gene ID when the feature IDs are the species' Ensembl IDs, and by symbol otherwise. `species=None` reads the species from Ensembl IDs, so gene-symbol features need `species="human"` or `"mouse"`. The first call downloads the network (0.8 MB human, 0.5 MB mouse) into `$XDG_CACHE_HOME/cytearc/networks`, and every call checks its size and SHA-256; `network=` takes a local copy. Refused: an assay matching fewer than 5,000 network genes, fewer than two cells, cells without counts or without counts on the network's genes (leave them out of the selection), a `graph` of other cells, and an assay that is not an RNA assay.

## Recipes

### Get and read marker tables

```python
import numpy as np
import pandas as pd
import cytearc

cytearc.configure_output(level="WARNING", progress=False)
ds = cytearc.DataStore("analysis.zarr", nthreads=4, min_features_per_cell=-1)
run = ds.pipeline.open(label="baseline")
clusters, markers = run["clusters"], run["markers"]
# Another partition needs its own table (one pass over counts):
res1 = ds.artifacts.find(
    "clusters", graph=run["connectivity_map"], method="leiden", resolution=1.0
)  # a candidate of run["leiden"]
markers_res1 = ds.markers.search(res1, features=run["feature_universe"])

top = ds.markers.load(marker=markers)  # frac_exp >= 0.2, auc >= 0.6, p_value_adjusted <= 0.05
print(top.groupby("group_id", sort=False).head(8)
      .groupby("group_id", sort=False)["feature_name"].agg(", ".join))
one = ds.markers.load(marker=markers, group_id=3)  # an int matches the label "3"
print(one[["feature_name", "score", "frac_exp", "frac_exp_rest", "auc", "p_value_adjusted"]].head())
by_auc = ds.markers.load(marker=markers, min_auc=0.8, sort_by="auc")  # small groups and fine cuts
everything = ds.markers.load(  # all genes x groups, negative markers included
    marker=markers, min_frac_exp=None, min_auc=None, max_p_adj=None)
# ds.markers.export_csv(markers, "markers.csv") writes marker names per group, wide format
```

### Tabulate a canonical marker panel

```python
panel = ["CD3E", "IL7R", "CD8A", "NKG7", "GNLY", "MS4A1", "CD79A", "MZB1", "JCHAIN", "CD14",
         "LYZ", "FCGR3A", "FCER1A", "LILRA4", "PPBP", "HBB", "CD34", "MKI67"]
order = list(dict.fromkeys(everything["group_id"]))  # pivot would sort "10" before "2"
hits = everything[everything["feature_name"].isin(panel)]
frac = (hits.pivot(index="group_id", columns="feature_name", values="frac_exp")
        .reindex(index=order, columns=[g for g in panel if g in set(hits["feature_name"])]))
score = hits.pivot(index="group_id", columns="feature_name", values="score").reindex_like(frac)
print(frac.round(2), score.round(2), sep="\n\n")  # detection versus exclusivity
```

### Flag clusters for review: QC, doublets, multiplets and progenitors

Per cell, count lineages whose two specific genes are both detected, and the progenitor program
genes detected, from one raw-count panel export. Ambient genes (LYZ, HBB, JCHAIN, Ig) are left out
because they are detected almost everywhere.

```python
in_run = run.cells.fetch_all("I").astype(bool)
review = run.cells.to_pandas_dataframe(["ids", "clusters", "doublet_score"]).set_index("ids")
review = review.assign(**{c: ds.cells.fetch_all(c)[in_run]
                          for c in ("RNA_nCounts", "RNA_percentMito")})
lineages = {"T": ["CD3D", "CD3E"], "B": ["MS4A1", "CD79B"], "myeloid": ["CD14", "FCN1"],
            "plasma": ["MZB1", "TNFRSF17"]}
program = ["CD34", "PRSS57", "SPINK2", "CYTL1", "SOX4"]  # SOX4 alone is broadly detected
wanted = list(dict.fromkeys(sum(lineages.values(), []) + program))
present = [g for g in wanted if g in set(ds.RNA.feats.fetch_all("names"))]
counts = ds.to_anndata(from_assay="RNA", feature_names=present)  # obs_names are cell ids
hit = (pd.DataFrame(counts.X.toarray() > 0, index=counts.obs_names, columns=present)
       .reindex(index=review.index, columns=wanted, fill_value=False))
review["n_lineages"] = sum(hit[genes].all(axis=1).astype(int) for genes in lineages.values())
review["progenitor"] = hit["CD34"] & (hit[program[1:]].sum(axis=1) >= 2)  # coherent program
review["doublet_rank"] = review.groupby("clusters")["doublet_score"].rank(pct=True)
summary = review.groupby("clusters").agg(
    n=("doublet_score", "size"), doublet=("doublet_score", "median"),
    counts=("RNA_nCounts", "median"), mito=("RNA_percentMito", "median"),
    two_lineages=("n_lineages", lambda s: (s >= 2).mean()), progenitor=("progenitor", "mean"))
summary["n_markers"] = (top["group_id"].value_counts()
                        .reindex(summary.index.astype(str), fill_value=0).to_numpy())
print(summary.round(2))
suspects = review[(review["n_lineages"] >= 2) & (review["doublet_rank"] >= 0.9)]
print(len(suspects), "cells co-detect two lineages and sit in their cluster's top doublet decile")
```

Read the flags together, per cluster and per cell:

- Progenitor (HSPC): a coherent program in the same cells (CD34 with PRSS57, SPINK2, CYTL1; SOX4
  supports) and few two-lineage cells. Primed progenitors add early genes of one lineage
  (GATA2, KLF1, CPA3) that vary between cells, not mature markers of two lineages per cell.
- Multiplet: mature markers of two lineages in the same cells (T with myeloid, B or plasma with
  T or myeloid), counts or features above both parent lineages, few markers of its own and a
  high doublet rank. Single multiplets inside large clusters show up only in `suspects`.
- Doublet scores: compare a cluster with clusters of the same lineage, not the global median. A
  whole plasma cluster scoring high is expected; a plasma subset co-detecting T genes is not.
- Ambiguous (a program plus two-lineage cells, or high counts without co-detection): keep
  `unresolved` and record both readings.

### Assign labels and store them

Write the evidence next to each label. The map below is a template with placeholder IDs: never
copy a map from another dataset. Clusters not named stay `unresolved`.

```python
cluster_values = run.cells.fetch("clusters").astype(str)
labels = {  # TEMPLATE: replace "<id>" and every gene with this dataset's own evidence
    # "<id>": "CD14 monocyte",  # + CD14, LYZ, FCN1 | - CD3E, MS4A1 | confidence high
    # "<id>": "CD4 T",          # + CD3E, IL7R, CD40LG | - CD8A, NKG7 | medium: CD4 sparse
    # "<id>": "HSPC",           # + CD34, PRSS57, SPINK2 | - no two-lineage cells | medium
    # "<id>": "unresolved",     # + CD3E with CD14 in the same cells, high counts | low
}
per_cell = pd.Series(cluster_values).map(labels).fillna("unresolved").to_numpy()
print(pd.Series(per_cell).value_counts())
annotation = np.full(ds.cells.N, "not analyzed", dtype=object)
annotation[in_run] = per_cell
ids = ds.cells.fetch_all("ids")  # cell tables take values keyed by cell ID
ds.cells.insert("annotation_v1", pd.Series(annotation, index=ids), overwrite=True)  # full cell axis
ds.cells.insert("annotation_v1_cells", pd.Series(in_run, index=ids), overwrite=True)
named = sorted(int(c) for c, name in labels.items() if name != "unresolved")
keep = ds.select_cells(clusters, include=named) if named else run["analysis_cell_selection"]
```

`select_cells(include=[])` raises, hence the guard; `keep` can seed a graph without unresolved
clusters. Plot evidence with `ds.plots.dotplot(features=..., group_by="annotation_v1",
cell_key="annotation_v1_cells")` and `ds.plots.marker_heatmap(marker=markers, topn=3)`.

### Score gene sets with AUCell and WAGGR

```python
net = pd.DataFrame({  # or cytearc.read_gmt("sets.gmt"): one source-target row per gene
    "source": ["T_cell"] * 4 + ["B_cell"] * 3 + ["Monocyte"] * 4 + ["NK"] * 4,
    "target": ["CD3D", "CD3E", "TRAC", "IL7R", "MS4A1", "CD79A", "CD79B",
               "CD14", "LYZ", "S100A8", "FCN1", "NKG7", "GNLY", "KLRD1", "PRF1"]})
cells = run["analysis_cell_selection"]
universe = ds.features.universe(from_assay="RNA")
aucell = ds.scores.aucell(net, cells, features=universe, tmin=3)  # one pass over counts
waggr = ds.scores.waggr(net.assign(weight=1.0), cells, features=universe, tmin=3)
result = ds.scores.load(aucell)  # lazy; sources=[...] loads a subset
assert result.cell_selection == cells
scores = pd.DataFrame(result.data.compute(), columns=list(result.source_names))
print(scores.groupby(run.cells.fetch("clusters")).mean().round(2))
```

AUCell ranks raw counts within each cell (0 to 1, `n_up` defaults to 5% of the universe). WAGGR
averages library-size-normalized expression with edge weights (unbounded, signed weights allowed).

### Read or compute cell-cycle phase

```python
phase = run.cells.to_pandas_dataframe(["clusters", "cell_cycle_phase", "s_score", "g2m_score"])
print(pd.crosstab(phase["clusters"], phase["cell_cycle_phase"], normalize="index").round(2))
cycle = ds.scores.cell_cycle(keep)  # new artifact; one pass over counts
print(pd.Series(np.asarray(ds.artifacts.load(cycle)["phase"][:]).astype(str)).value_counts())
```

### Score potency and direct a fate map without source cells

Score the cells of the graph that `fate` walks on, and check the order against markers before the score directs anything. Author labels judge it only in a final comparison.

```python
cells = run["analysis_cell_selection"]  # the graph's cells; fate refuses a score of others
potency_ref = ds.scores.potency(cells, species="mouse")  # species= for gene-symbol features
potency = ds.scores.load_potency(potency_ref)
print(potency.genes_matched, potency.genes_used, potency.edges_used, potency.matched_by)

# Least differentiated clusters first, by both stored measures, with depth within clusters.
in_run = run.cells.fetch_all("I").astype(bool)
scored = pd.DataFrame({
    "differentiation": potency.differentiation,  # rank of CCAT, reversed
    "sr_order": 1 - pd.Series(potency.signaling_entropy).rank(pct=True),
    "depth": ds.cells.fetch_all("RNA_nCounts")[in_run],
    "cluster": run.cells.fetch("clusters"),  # run cells, in the score's order
})
by_cluster = scored.groupby("cluster").agg(
    differentiation=("differentiation", "median"), sr_order=("sr_order", "median"),
    cells=("differentiation", "size"),
).sort_values("differentiation")
by_cluster["depth_rho"] = scored.groupby("cluster")[["differentiation", "depth"]].corr(
    method="spearman").xs("depth", level=1)["differentiation"]
print(by_cluster.round(2))  # a strongly negative depth_rho: depth orders that cluster
top = ds.markers.load(marker=run["markers"])
for cluster in by_cluster.index[:3]:  # progenitor markers expected here
    print(cluster, top[top["group_id"] == str(cluster)]["feature_name"].head(8).tolist())

sinks = [3, 1, 12]  # TEMPLATE: terminal clusters named from their markers, never by potency
fate_ref = ds.trajectory.fate(sink_labels=run["clusters"], graph=run["connectivity_map"],
                              direction=potency_ref, sinks=sinks)
fate = ds.trajectory.load_fate(fate_ref)
print(int(fate.valid.sum()), "of", len(fate.valid), "cells mapped")

# With known sources, compare with a pseudotime-directed map of the same sinks.
pseudotime_ref = ds.trajectory.pseudotime(run["connectivity_map"], source_sink=run["clusters"],
                                          sources=[8], sinks=sinks)  # TEMPLATE: sources
by_pseudotime = ds.trajectory.load_fate(
    ds.trajectory.fate(pseudotime_ref, run["clusters"], sinks=sinks))
both = fate.valid & by_pseudotime.valid & ~np.isin(run.cells.fetch("clusters"), sinks)
a, b = fate.values[both], by_pseudotime.values[both]
same = a.argmax(axis=1) == b.argmax(axis=1)
committed = (a.max(axis=1) > 0.5) | (b.max(axis=1) > 0.5)  # uncommitted cells split evenly
print([round(float(np.corrcoef(a[:, j], b[:, j])[0, 1]), 3) for j in range(len(sinks))],
      round(float(same.mean()), 3), int(committed.sum()), round(float(same[committed].mean()), 3))
```

(Pancreas docs dataset, `bastidas-ponce_4K_pancreas-d15_rnaseq`, whose features are gene symbols) 14,004 network genes matched by symbol and 13,858 were used. By the default measure, CCAT, the least differentiated clusters were three mostly ductal clusters, two of them cycling by their markers, and the signaling entropy rate put two ductal clusters and an Ngn3-high progenitor cluster first. Within every cluster, deeper cells scored as less differentiated (Spearman -0.35 to -0.89 between differentiation and depth). With the Alpha, Beta and Delta clusters as sinks, every cell was mapped. Against a pseudotime from one ductal cluster, each fate's probabilities correlated at 0.99 outside the sinks, and the most probable fate agreed for 94% of those cells and 99% of the 394 that one fate dominated. The fate mapping tutorial runs the same comparison step by step.

### Find initial and terminal states without naming them

When the ends of a process are not known, find them from the walk that the score directs, and check each terminal state with markers before it becomes a sink.

```python
graph = run["connectivity_map"]
states_ref = ds.trajectory.states(graph, potency_ref, n_states=10,  # TEMPLATE: a few above the populations expected
                                  labels=run["clusters"])  # names each state by its most common cluster
found = ds.trajectory.load_states(states_ref)
print(found.table.round(3))  # label, role, cells, cell_share, walk_share, enrichment, stability, direction
for n in (9, 11):  # trust the terminal states that persist when n_states moves by one
    print(n, ds.trajectory.load_states(
        ds.trajectory.states(graph, potency_ref, n_states=n, labels=run["clusters"])).terminal)
top = ds.markers.load(marker=run["markers"])
for state in found.terminal:  # a late intermediate state can also collect the walk
    cluster = found.table.loc[state, "label"]  # the cluster that most of its cells hold
    print(state, top[top["group_id"] == cluster]["feature_name"].head(8).tolist())
fate_ref = ds.trajectory.fate(sink_labels=states_ref, graph=graph, direction=potency_ref,
                              sinks=found.terminal)  # or the states the markers support
```

Before trusting a terminal state, read how the search errs in [Methods and limitations](https://docs.nygen.io/CyteArc/reference/methods#trajectory-states-method), which gives the terminal states that 3 to 12 states call on the fate mapping tutorial's pancreas walk.

### Find the genes that change along a pseudotime or its lineages

`trajectory.markers` and `trajectory.lineage_markers` correlate each gene with pseudotime, which misses genes that rise and then fall. With `method="any_shape"` they test whether a gene's profile varies more than noise, in any shape.

```python
genes = run["feature_universe"]
markers_ref = ds.trajectory.markers(pseudotime_ref, features=genes, method="any_shape")
table = ds.trajectory.load_markers(markers_ref).table
print(table["status"].value_counts())  # changes, does not change, not tested (too rarely expressed)

# The same along each lineage of a fate map: a row per gene and lineage.
lineage_ref = ds.trajectory.lineage_markers(fate_ref, features=genes, method="any_shape")
by_lineage = ds.trajectory.load_lineage_markers(lineage_ref).table
for lineage, rows in by_lineage[by_lineage["status"] == "changes"].groupby("lineage"):
    top = rows.nlargest(10, "log2_fold_change")  # peak_pseudotime says where each gene is highest
    print(lineage, len(rows), top["feature_name"].tolist())
```

A change before two lineages part counts for both. A gene that changes far more along another lineage can be missed, because cells of undecided fate carry both changes. To find what sets lineages apart where they part, use `trajectory.drivers`.

`trajectory.aggregation(n_clusters="auto")` runs the same test along a pseudotime and groups the genes that change into as many modules as their profiles hold.

```python
modules_ref = ds.trajectory.aggregation(pseudotime_ref, features=genes, n_clusters="auto")
table = ds.trajectory.load_aggregation(modules_ref).table  # the columns of the markers, and the module
top = table[table["status"] == "changes"].sort_values("log2_fold_change", ascending=False)
print(top.groupby("module")["feature_name"].agg(lambda names: names.head(8).tolist()))
```

Where the process has several ends, group the genes over all lineages with `trajectory.lineage_aggregation(n_clusters="auto")`: along one order, genes that rise toward different ends at the same time share a module. A module holds at least 2% of the genes that change, so pass the highly variable genes when the few genes of a small fate matter.

```python
lineage_modules_ref = ds.trajectory.lineage_aggregation(
    fate_ref, features=run["highly_variable_features"], n_clusters="auto"
)
by_lineage = ds.trajectory.load_lineage_aggregation(lineage_modules_ref).table  # a row per gene and lineage
changing = by_lineage[by_lineage["status"] == "changes"]
print(changing.groupby(["module", "lineage"]).size().unstack(fill_value=0))  # genes that change along each
ds.plots.lineage_heatmap(aggregation=lineage_modules_ref)
```

Read `log2_fold_change` before the p-value: with thousands of cells, small changes are significant too. The test takes the pseudotime as given, so genes that the pseudotime was computed from agree with it partly by construction.

### Compare with existing labels (final post-hoc evaluation only)

Run once, after labels are frozen. Read the reference column here first, write the map from its
vocabulary before any crosstab, and never tune labels or parameters on the result.

```python
import hashlib
from sklearn.metrics import adjusted_rand_score, classification_report

ds.cells.to_pandas_dataframe(["ids", "annotation_v1"]).to_csv("labels_v1_frozen.csv", index=False)
print("sha256", hashlib.sha256(open("labels_v1_frozen.csv", "rb").read()).hexdigest())
reference = pd.Series(ds.cells.fetch_all("author_cell_type")[in_run]).astype(str)  # held out
print(sorted(reference.unique()))  # the vocabulary only; now write the map below
to_reference = {  # TEMPLATE: our label -> reference label, fixed before seeing any agreement
    # "CD4 T": "<reference label>",
}
ours = pd.Series(ds.cells.fetch_all("annotation_v1")[in_run]).astype(str)
pred = ours.map(to_reference).fillna("unmatched")
print(pd.crosstab(pred, reference))
shared = sorted(set(to_reference.values()))
both = (pred != "unmatched") & reference.isin(shared)  # drops unresolved and unmapped classes
print("ARI all cells", round(adjusted_rand_score(reference, pred), 3))
if both.any():
    print("ARI mapped only", round(adjusted_rand_score(reference[both], pred[both]), 3))
    print(classification_report(reference, pred, labels=shared, zero_division=0))
```

Report precision and recall per class, ARI with and without ambiguous classes, and reference
classes with no counterpart. Disagreement is evidence: inspect large off-diagonal cells.

## Canonical markers

Confirm with dataset markers and use two or more genes. Human symbols; mouse symbols are title
case (`Cd3e`, `Ptprc`, `Mki67`), and panel lookups are exact, so convert the panel.

| Population | Positive markers | Notes and negatives |
|---|---|---|
| T cell | CD3D, CD3E, TRAC | MS4A1, CD14 low |
| CD4 T | IL7R, CD40LG, CD4 (often poorly detected) | CD8A, CD8B low; CCR7, SELL, LEF1 mark naive T |
| CD8 T | CD8A, CD8B | effector GZMK, GZMH, NKG7 |
| Treg | FOXP3, IL2RA, CTLA4 | within CD4 T |
| MAIT, gamma-delta T | SLC4A10, KLRB1 (MAIT); TRDC, TRGC1 (gamma-delta) | often within CD8 or effector T |
| NK | NKG7, GNLY, KLRD1, KLRF1, NCAM1 | CD3E low; NKG7, GNLY also in CD8 effector T |
| B cell | MS4A1, CD79A, CD19 | naive IGHD, TCL1A |
| Plasma cell, plasmablast | MZB1, JCHAIN, XBP1, TNFRSF17 | MS4A1 low; plasmablasts express MKI67 |
| CD14 monocyte | CD14, LYZ, S100A8, S100A9, FCN1 | |
| CD16 monocyte | FCGR3A, MS4A7, CDKN1C | FCGR3A also on NK |
| Conventional DC | FCER1A, CD1C, CLEC10A; CLEC9A (cDC1) | FCER1A also on basophils |
| Plasmacytoid DC | LILRA4, IL3RA, CLEC4C | GZMB shared with NK; MZB1 also high |
| Basophil, mast cell | CPA3, HDC, MS4A2; TPSAB1, KIT (mast) | |
| Neutrophil | CSF3R, FCGR3B, CXCR2 | low counts; rare after density gradients |
| Platelet, megakaryocyte | PPBP, PF4 | often attached to monocytes |
| Erythroid | HBB, HBA1 | frequent ambient contamination |
| HSPC | CD34, PRSS57, SPINK2, CYTL1, SOX4 | rare in blood; primed subsets add GATA2, KLF1 or CPA3 |
| Cycling (a state) | MKI67, TOP2A | label as a state, not a type |
| Immune, macrophage | PTPRC; C1QA, CD68 (macrophage) | |
| Epithelium, gut | EPCAM, KRT8, KRT18; LGR5, OLFM4 (stem) | goblet MUC2; colonocyte CA1 |
| Fibroblast | PDGFRA, COL1A1, DCN | subtypes vary by tissue, e.g. APOD or CCN2 (CTGF) high; HVG selection keeps CCN1-6 since 1.3.0 (`^CCN[A-Z]`), and markers test every gene |
| Endothelium | PECAM1, VWF, CDH5 | |
| Smooth muscle, pericyte | ACTA2, MYH11, DES; RGS5 (pericyte) | ACTA2 also on myofibroblasts |
| Keratinocyte, melanocyte | KRT5, KRT14 (basal), KRT10 (suprabasal); PMEL, MLANA (melanocyte) | |
| Neuron | RBFOX3, SNAP25; SLC17A7 (excitatory); GAD1, GAD2 (inhibitory) | |
| Astrocyte, oligodendrocyte | GFAP, AQP4; MBP, PLP1, MOG (oligodendrocyte) | |
| OPC, microglia | PDGFRA, CSPG4 (OPC); CSF1R, P2RY12 (microglia) | CSF1R also on macrophages |

## Parameters that matter

| Parameter | Default | Change when |
|---|---|---|
| `min_auc` (`markers.load`) | `0.6` | `None` to see negative markers (AUC below 0.5); `0.8` for a short, specific list |
| `max_p_adj` (`markers.load`) | `0.05` | `None` for complete panel tables, with `min_frac_exp=None, min_auc=None` |
| `min_frac_exp` (`markers.load`) | `0.2` | `None` for negatives and rare-cell genes |
| `min_score` (`markers.load`) | `None` | A value only within one partition; it hides small groups' markers |
| `sort_by` (`markers.load`) | `"score"` | `"auc"` for small groups or many groups; `"p_value"`, `"fold_change"` |
| `features` (`markers.search`) | required | `run["feature_universe"]` tests every gene; an HVG ref limits the search |
| `log_transform` (`markers.search`) | `False` | `True` ranks `log1p` of the assay normalizer's values; ADT CLR, ATAC TF-IDF and `norm_lib_size_log` raise |
| `tmin` (AUCell, WAGGR) | `5` | Lower for short sets; sources with fewer matched targets are dropped |
| `n_up` (AUCell) | `None` (5% of universe) | Fix it when comparing runs; changes the score scale |
| `s_genes` / `g2m_genes` | built-in human and mouse lists | Other species or naming schemes. Names match without case; a renamed gene missing under its 2019 symbol matches its previous HGNC symbol (`parameters["gene_aliases"]`, for example PIMREG as `Fam64a`), and a gene listed twice counts once. |
| `measure` (`scores.potency`) | `"ccat"` | `"signaling_entropy"` when the stored `signaling_entropy` array orders known stages or markers better; on the mouse small intestine the signaling entropy rate ordered the stages at 0.84 where CCAT reached 0.52 |
| `graph`, `smoothing` (`scores.potency`) | `None`, `0.9` | A graph built on `cell_selection` smooths the measure before ranking; it sharpened the pancreas order but deepened the reversals where the measures fail, so check it like the unsmoothed score |
| `species` (`scores.potency`) | `None` (read from Ensembl gene IDs) | `"human"` or `"mouse"` when the features are gene symbols |
| `network` (`scores.potency`) | `None` (cached download) | A local copy of the network file on a machine without network access; it is checked like a download |

## Check before moving on

- Every named cluster has at least two positive markers with high `frac_exp` and `score` well above
  1/n_groups, and lineage negatives with low `frac_exp`. The evidence is written next to the label.
  Few markers usually means a split within one lineage: merge, or name a state only with evidence.
- Clusters with two lineages' markers in the same cells, counts above both parents or a high
  within-lineage doublet rank are `unresolved`. A CD34 program without co-detection is HSPC.
- Rare types hide in big clusters; check finer resolutions or subcluster the lineage.
- The label map, marker ref and run ID are recorded. Held-out labels were not read before this.
- A potency direction: the coverage is read, the least differentiated clusters carry progenitor markers and lead the `ccat` order too, the score does not follow depth within clusters, and with known sources the map agrees with a pseudotime-directed one among the cells that one fate dominates.

## Pitfalls

- Default `markers.load` filters (`auc >= 0.6`) hide negative markers. `group_id` is a string
  while Leiden labels are integers; convert before joining.
- Direct calls do not reuse pipeline outputs: `markers.search(run["clusters"], ...)` and
  `scores.cell_cycle(...)` write new artifacts and reread counts. Read the run's refs instead.
- Ambient genes (HBB, LYZ, S100A8, JCHAIN, immunoglobulins) show nonzero `frac_exp` in most
  clusters. Use `score` and `auc`, not detection alone, and leave them out of co-detection checks.
- Small groups score low: `score` is capped by group size, so a perfect marker of a 10-cell
  group can score 0.14 and a `min_score` filter hides it; filter and sort by `auc` instead. Small
  groups also inflate `fold_change`, and a 2-cell group's best exact p-value is about
  `2 / C(n_cells, 2)`; check group size.
  A descending sort by `fold_change` puts genes exclusive to a group first (`inf`) however faint
  they are, and `NaN` last; read `frac_exp` before trusting an `inf`. Use `np.isfinite` before
  averaging fold changes or taking their logarithm.
- `ds.cells.insert(..., overwrite=True)` silently replaces a column; use versioned names.
- `select_cells(include=...)` needs integers for integer cluster artifacts (`TypeError` otherwise).
- Scores from different feature universes, `n_up` or WAGGR `mode`/`log_transform` are not comparable.
- Reversing `differentiation` before `fate(direction=...)`: it already rises along the process. Reverse only another tool's score that falls along it.
- Trusting potency on a tissue that the methods comparison did not cover. On fifteen systems of known order, the signaling entropy rate left the mouse and human thymus unordered, both measures reversed the epidermis (spinous above basal keratinocytes), and neither ordered the oligodendrocyte lineages of the hippocampus and the neocortex. Both measures rise with sequencing depth, so a deeply sequenced cell looks less differentiated than a shallow one of the same stage.
- Reading the most probable fate of uncommitted cells. Their probabilities are nearly even, so it flips with small changes in the direction; compare fates among the cells that one fate dominates.

## See also

- `clustering-and-embedding.md`: choosing the partition and aligning artifacts to cell IDs.
- `features-and-graphs.md`: subclustering one lineage before naming its states.
- `quality-control.md`: doublet scores and QC covariates behind unresolved clusters.
- `plotting.md` (`dotplot`, `marker_heatmap`); `integration-and-comparisons.md` (label transfer,
  condition comparisons); `pipeline-runs-and-artifacts.md` (run fields, lineage).
