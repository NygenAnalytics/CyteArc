# Study design, integration, and condition comparisons

Identify donors, samples, batches and conditions, correct a technical batch with Harmony and score it, then compare composition and expression at the donor level. Docs: <https://docs.nygen.io/CyteArc/tutorials/batch-correction>, and in the same folder `condition-comparisons`, `dataset-merging` and `mapping-and-label-transfer`.

## When to use

- The store has several donors, samples, batches or conditions (most CELLxGENE atlases), or a
  layout separates by donor or batch and you must decide whether to correct it.
- The question compares conditions (abundance of a population, or expression within one), or you
  need to combine stores, map a query onto a fixed reference, or work on fewer cells.

## Key concepts

- **Units.** A donor is the biological replicate; a sample is one specimen from one donor; a
  library is one capture; a batch is a processing group. Cells are never replicates: the n of a
  condition comparison is the number of donors. Sample, library and batch columns may be absent.
- **Nesting.** Donors nested in conditions need between-donor tests. A donor sampled at several
  timepoints is repeated measures: pair on the donor. A donor in both arms needs the rules below.
- **Denominators.** A share of all cells moves when any other population moves. A state's share of
  its lineage parent (an activated state as a share of CD14 monocytes) does not depend on the
  parent's abundance. Excluding contaminants (erythrocytes, platelets) or unresolved cells raises
  every remaining share by `1 / (1 - excluded share)`, a factor that differs between samples.
- **Harmony corrects coordinates only.** `reduction.harmony` returns a `batch_correction` ref that
  replaces PCA for ANN, neighbors, graph, UMAP and clustering; counts are untouched. A batch
  holding one condition loses that condition's signal; CyteArc ran silently with `condition`.
- **Metrics are evidence, not a verdict.** `metric_*` take exact neighbor or graph refs and a live
  column and return a float. iLISI (mixing) should rise while cLISI and connectivity hold.
- **What CyteArc tests.** `compare.test` runs donor-level rank tests (a
  `statistical_tests` artifact; several keys share one BH pass). No count GLM (DESeq2, edgeR) or
  compositional model (scCODA, propeller): export pseudobulk counts ("Export pseudobulk counts" in
  `performance-and-export.md`) and model one population at a time with donor-level terms.

## Recipes

### Audit the study design

Later recipes reuse these imports and `ds`. All column names are placeholders; `cell_type` stands
for your own annotation column, never for author labels that are held out.

```python
import re

import numpy as np
import pandas as pd
import cytearc
from cytearc.plotting import CellField

ds = cytearc.DataStore("analysis.zarr", min_features_per_cell=-1)  # reopen; see data-access.md
hits = re.compile(r"donor|individual|patient|subject|sample|library|batch|"
                  r"condition|disease|treatment|time|day|assay|sex", re.I)
print([c for c in ds.cells.columns if hits.search(c)])

meta = ds.cells.to_pandas_dataframe(["donor_id", "condition", "timepoint", "batch"], key="I")
print(meta.isna().sum())                     # resolve missing labels first
print(meta.groupby("donor_id").agg(
    cells=("condition", "size"), conditions=("condition", "nunique"),
    timepoints=("timepoint", "nunique"), batches=("batch", "nunique"),
))
print(meta.drop_duplicates(["donor_id", "condition"])["condition"].value_counts())  # donors per arm
units = meta.drop_duplicates(["donor_id", "batch", "condition"])
print(pd.crosstab(units["batch"], units["condition"]))  # donors per batch x condition
```

`conditions == 1` for every donor means nested; `timepoints > 1` means repeated measures;
`conditions > 1` puts a donor in two arms. A batch row with donors in one condition only is
confounded with it. No sample column: join donor and timepoint strings (every row, none missing)
and `ds.cells.insert("sample_id", pd.Series(values, index=ds.cells.fetch_all("ids")), overwrite=True)`; `insert` writes to the store at once.

### Harmony through the pipeline, with a matched baseline

```python
design_cols = ("batch", "donor_id", "sample_id", "condition")
native = ds.pipeline.rna(label="native", snapshot_columns=design_cols)
corrected = ds.pipeline.rna(
    label="harmony_batch", harmony={"batch_columns": ["batch"]}, snapshot_columns=design_cols,
)
assert native["pca"] == corrected["pca"]   # same frozen cells and PCA; only the graph differs
print(corrected["harmony"])                # ArtifactRef(kind='batch_correction')
```

Harmony's batch columns and `snapshot_columns` are frozen apart from the QC columns that filtering
reads (as `harmony_snapshot` and `column_snapshot`), so the Harmony run filters to the same
`analysis_cell_selection` as the native run, whatever its snapshot columns, and reuses every
artifact up to PCA. Comparisons that need one cell selection, such as `compute_concordance`
below, then work across the two runs. `run.cells` exposes only `snapshot_columns`: read a filter
or Harmony column with `ds.cells.fetch_all(col)[run.cells.fetch_all("I")]`. Doublets are
simulated and scored within each batch on the plain PCA
(`report()["run"]["config"]["doubletSampleColumns"]`); `doublets={"sample_column": ...}` names
the capture column when batches are not captures.

As a branch of a run, `harmony = ds.reduction.harmony(run["pca"], ["batch"])` returns a ref to pass to
`graph.ann_index` in place of PCA (chain in `features-and-graphs.md`; keep the run's `k`). Score it
below with the run's `neighbors` and `connectivity_map` versus the new pair.
Tune the fit with `harmony_params={...}` on `reduction.harmony`, or in a run with
`harmony={"batch_columns": ["batch"], "harmony_params": {...}, "batch_size": ...}`. `harmony=True`
raises `ValueError` and a list such as `harmony=["batch"]` raises `TypeError`: the mapping must
name `batch_columns`. ATAC runs correct their LSI coordinates the same way. Every key and default: <https://docs.nygen.io/CyteArc/api/integration.html>.

### Score native versus corrected

A shuffled batch column gives the iLISI of perfect mixing for the same graph and `k`. Label
concordance (ARI) needs two clustering refs on the same frozen cell selection.

```python
rng = np.random.default_rng(0)
shuffled = rng.permutation(ds.cells.fetch_all("batch"))
ds.cells.insert("batch_shuffled", pd.Series(shuffled, index=ds.cells.fetch_all("ids")), overwrite=True)

def scores(neighbors, graph):
    return {
        "iLISI batch": ds.integration.compute_ilisi("batch", neighbors),
        "iLISI ceiling": ds.integration.compute_ilisi("batch_shuffled", neighbors),
        "batch mixing": ds.integration.compute_batch_mixing("batch", neighbors),
        "cLISI cell_type": ds.integration.compute_clisi("cell_type", neighbors),
        "connectivity cell_type": ds.integration.compute_graph_connectivity("cell_type", graph),
    }

print(pd.DataFrame({
    "native": scores(native["neighbors"], native["connectivity_map"]),
    "harmony": scores(corrected["neighbors"], corrected["connectivity_map"]),
}).T.round(3))
print(ds.clusters.compute_concordance(native["clusters"], corrected["clusters"], metric="ari"))
for r in (native, corrected):   # a condition-only cluster that vanishes signals overcorrection
    print(pd.crosstab(r.cells.fetch("clusters"), r.cells.fetch("condition")))
```

### A donor sampled in two arms

Example: a donor's first sample is in arm A and a later one in arm B (ventilation status changed
between timepoints). Decide per comparison and write the rule down before testing:

- **Pool to one value per donor** when all of its samples fall in one group of this comparison
  (patients versus healthy donors). Pool donors with several samples in one arm the same way.
- **Drop it from the between-group test** of the arms it spans (A versus B). Its samples share
  genotype and history: counting it twice makes the groups dependent and invents a donor.
- **Describe it within the donor only.** Its B minus A change is one pair (n = 1): report the two
  values, never a p-value. An exact Wilcoxon needs 6 such pairs to reach 0.03125.
- If dropping leaves 3 versus 3 donors (minimum exact two-sided p 0.1), report n, medians and
  effect sizes without a test. Add a sensitivity run that excludes the donor everywhere.
- `sample_by="donor_id"` makes CyteArc refuse such a donor ("Each sample must belong to exactly one
  group"); `sample_by="sample_id"` silently counts it in both arms.

### Composition per donor with exact tests

Per-unit proportions (a donor's samples pooled), two-sided Mann-Whitney between independent donor
groups, BH across populations, and the n = 1 rows of two-arm donors.

```python
from math import comb

from scipy.stats import PermutationMethod, false_discovery_control, mannwhitneyu

run = ds.pipeline.open(label="baseline")
in_run = np.asarray(run.cells.fetch_all("I"), dtype=bool)
cells = ds.cells.to_pandas_dataframe(["donor_id", "sample_id", "condition", "cell_type",
                                      "cell_state"])[in_run]
excluded = ["Erythrocyte", "Platelet", "Unresolved"]      # your contaminant and unresolved labels
drop = cells["cell_type"].isin(excluded)
print(drop.groupby(cells["sample_id"]).mean().round(3))   # report the removed share per sample
kept = cells[~drop]
arms = kept.groupby("donor_id")["condition"].nunique()
two_arm = arms.index[arms > 1].tolist()                   # donors sampled in both arms

per_sample = pd.crosstab(kept["sample_id"], kept["cell_type"], normalize="index")
independent = kept[~kept["donor_id"].isin(two_arm)]       # two-arm donors leave the tests
per_donor = pd.crosstab(independent["donor_id"], independent["cell_type"], normalize="index")
arm = independent.groupby("donor_id")["condition"].first()

def exact_tests(props, arm, g1, g2):
    rows = []
    for pop in props.columns:
        x = props[pop].reindex(arm.index[arm == g1]).dropna()   # units without a value drop out
        y = props[pop].reindex(arm.index[arm == g2]).dropna()
        row = {"population": pop, "n_1": len(x), "n_2": len(y), "median_1": x.median(),
               "median_2": y.median(), "auc": np.nan, "p_exact": np.nan}
        if min(len(x), len(y)) >= 2:   # as in CyteArc: fewer than 2 units in a group is not tested
            exact = comb(len(x) + len(y), len(x)) <= 100_000    # CyteArc's switch to asymptotic
            method = PermutationMethod(n_resamples=np.inf) if exact else "asymptotic"
            u = mannwhitneyu(x, y, method=method)               # the exact null counts ties
            row.update(auc=u.statistic / (len(x) * len(y)), p_exact=u.pvalue)
        rows.append(row)
    table = pd.DataFrame(rows)
    tested = table["p_exact"].notna()   # untested rows keep NaN and stay out of the correction
    table["p_bh"] = np.nan
    table.loc[tested, "p_bh"] = false_discovery_control(table.loc[tested, "p_exact"], method="bh")
    return table

print(exact_tests(per_donor, arm, "ctrl", "case").round(4))
parent = kept[kept["cell_type"] == "CD14 monocyte"]       # lineage parent as denominator
state = (parent["cell_state"] == "CD14 monocyte (state 1)").groupby(parent["donor_id"]).mean()
print(exact_tests(state.to_frame("state 1 of CD14 monocytes"), arm, "ctrl", "case").round(4))
sample_info = kept.groupby("sample_id")[["donor_id", "condition"]].first()
print(per_sample.join(sample_info)[lambda t: t["donor_id"].isin(two_arm)].round(3))  # n = 1
```

The same test in CyteArc (a saved artifact): a 0/1 column averaged per donor is the donor's share,
and the cell selection is the denominator (snapshot the parent's cells for a parent share).

```python
labels, donors = ds.cells.fetch_all("cell_type"), ds.cells.fetch_all("donor_id")
ids = ds.cells.fetch_all("ids")  # cell tables take values keyed by cell ID
keys = []
for pop in per_donor.columns:
    keys.append("is_" + re.sub(r"\W+", "_", pop))
    ds.cells.insert(keys[-1], pd.Series((labels == pop).astype(np.float64), index=ids), overwrite=True)
counted = in_run & ~np.isin(labels, excluded) & ~np.isin(donors, two_arm)
ds.cells.insert("in_composition", pd.Series(counted, index=ids), overwrite=True)
result = ds.compare.test(
    keys, CellField("condition"), cell_selection=ds.snapshot_cell_selection("in_composition"),
    groups=["ctrl", "case"], test="mann_whitney", sample_by="donor_id",
)
print(result.p_value_method, pd.concat([result.tables[k].assign(key=k) for k in keys]))
```

Both routes gave identical exact and BH p-values on a synthetic design. Report n per group,
medians, AUC (`U / (n_1 n_2)`; 0.5 is no shift) and BH values, then repeat with all cells as the
denominator. `ds.plots.composition(..., kind="per_sample", study_design=...)` draws a strip of
sample proportions per category (its intervals count samples, so a two-sample donor counts twice);
`kind="stacked", sample_by=...` draws one stacked bar per sample.

### Donor-level expression tests

```python
is_b = in_run & (labels == "B cell")
ds.cells.insert("is_b_cell", pd.Series(is_b, index=ids), overwrite=True)
ds.cells.insert("one_arm_donor", pd.Series(~np.isin(donors, two_arm), index=ids), overwrite=True)
b_cells = ds.snapshot_cell_selection("is_b_cell")                  # frozen cell_selection ref
between = ds.compare.test(                              # donors nested in condition
    ["CD79A", "MS4A1"], CellField("condition"), cell_selection=b_cells, subset_by="one_arm_donor",
    groups=["ctrl", "case"], test="mann_whitney", sample_by="donor_id",
)
within = ds.compare.test(                               # same donor, two timepoints
    ["CD79A", "MS4A1"], CellField("timepoint"), cell_selection=b_cells,
    groups=["t0", "t1"], test="wilcoxon", sample_by="sample_id", pair_by="donor_id",
)
print(between.tables["CD79A"], within.tables["CD79A"], between.artifact, sep="\n")
```

Expression is averaged per sample, then ranked; `groups` fixes the order (`mean_difference =
mean_1 - mean_2`). Mann-Whitney is exact up to 100,000 group splits (`result.p_value_method`);
Wilcoxon keeps donors seen at both levels (`n_pairs`). Reload: `ds.compare.load_tests(ref)`.

### Merge and map

`cytearc.DataStoreMerge(datasets=[ds_a, ds_b], zarr_path=..., names=[...], assays=["RNA"], prepend_text="orig", source_column="dataset", overwrite=True).dump()` gives an uncorrected joint store; drop `is_primary_data == False` cells first and score iLISI before Harmony (not executed: `MemoryError` under a 3 GB budget). Sources must declare the same type for each assay (`assayTypes`), and `<assay>_I` marks the cells each merged assay measured. Operations that read an assay refuse its unmeasured cells with `UnmeasuredCellsError`: narrow with `merged.select_measured_cells(assay, cell_selection=...)` first; WNN or SNN needs one selection that every integrated assay measured (chain the call per assay, pass it as the first modality run's `cells=` with `filtering=True`, then `cells=<first run>` to the others; modality recipes and `ds.pipeline.multimodal` are in `pipeline-runs-and-artifacts.md`). `overwrite=True` restarts only an earlier merge; a destination that holds another store or other files raises `ValueError`. Studies of different antibody panels: the default `features="union"` writes zero counts for an antibody in the cells of a study that never stained it and records each study's panel in the feature columns `measured_in_<name>`, which the ADT recipe reads to leave those antibodies out of its panel and markers (a run of one study's cells keeps that study's panel, also after the merged store is merged again, which records each of its studies as `<store>__<study>`, the start of its cells' IDs); plots show such an antibody as missing in the other studies' cells, `markers.search` leaves it out with a warning, and `compare.test` and `imputation.compute_imputed` refuse it over cells of a study that did not stain it. The same holds for genes and peaks of datasets annotated differently: `features.normalize` and `to_anndata(matrix="normed")` refuse such a feature, `perturbation.associations` refuses a table of pairs or positive controls that names one, `perturbation.efficiency` gives such a target gene the status `"no_feature"` with a warning, and `features.hvgs`, `features.prevalent_peaks`, `features.detected`, `scores.waggr`, `scores.aucell`, `scores.cell_cycle`, `scores.chromvar`, `scores.potency`, `qc.feature_percentage`, the prepared percentage columns such as `RNA_percentMito`, `regulons.grn`, the `trajectory` analyses of features, `add_grouped_assay`, `add_melded_assay`, `compare.compute_bulk`, `perturbation.signature`, `perturbation.mixscape`, the trans pairs and target positive controls of `perturbation.associations` and `perturbation.profiles` leave it out with one warning that names how many each study lacks; `mapping.run` projects each cell of a merged query on the reference genes that its own study measured. `features="intersection"` keeps only the antibodies that every study measured. Study names that differ only in case are refused when panels differ. Panels that share no antibody merge too, but an RNA or ATAC assay whose sources share no gene or peak is refused, since they then usually name the same genes differently (`feature_key="names"` matches by name); pass `require_overlap=False` to merge such sources, for example two species. `out_workspace=` adds a workspace to an existing CyteArc store and keeps its other members. Mapping keeps a reference fixed; the query is another store.

```python
reference = ds.mapping.load_reference(ds.mapping.build_reference(native["neighbors"]))
query = cytearc.DataStore("query.zarr", default_assay="RNA")
mapping_ref = query.mapping.run(reference, query.snapshot_cell_selection("I"), save_k=5)
print(query.mapping.load_result(mapping_ref, reference=reference).diagnostics)  # featureCoverage
transfer_ref = query.mapping.transfer_labels(          # reference column or cell-label artifact
    mapping_ref, reference=reference, reference_labels="cell_type", threshold_fraction=0.6,
)
transfer = query.mapping.load_label_transfer(transfer_ref)  # reads only the query store
calls = transfer.evidence.set_axis(pd.Index(transfer.cell_idx, name="query_row"))
print(calls["abstentionReason"].value_counts(dropna=False))  # None = labeled
print(calls.loc[~calls["abstained"], "label"].value_counts())
```

Features match by exact ID. A query whose IDs follow another scheme than the reference's (gene symbols against Ensembl IDs) maps with `query.mapping.run(..., feature_key="names")`, which matches exact names, sums query features that share a name, and refuses a reference whose features share a name; a match by name is its own projection. Check `featureCoverage` either way.

`mapping.transfer_labels` freezes the reference labels into the query store and saves a
`label_transfer` artifact; the same projection, labels and rule are reused. An abstained cell has
a missing `label` and an `abstentionReason`; `candidateLabel` and `voteFraction` let you compare
other thresholds without a new transfer, and `max_distance=` adds a distance rule as a second
transfer. Pass `transfer_ref` wherever a cell-label artifact is accepted (`color_by` of
`query.plots.embedding`, `mapping_evidence`, `mapping_confusion`) instead of inserting a column;
an inserted copy records abstentions only as missing values and loses their reasons.

## Parameters that matter

| Parameter | Default | Change when |
| --- | --- | --- |
| `harmony={"batch_columns": [...]}` / `reduction.harmony(batch_columns)` | `None` (off) / required | Technical columns only |
| `harmony_params` | `theta` 2, `n_clusters` cells / 30 (at most 100), dynamic ridge (`ridge_alpha` 0.2) | Mixing too weak: raise `theta`; distinct populations merge: lower it. `ridge_penalty=1.0` is the fixed 2019 penalty |
| `neighbors={"k": ...}` / `graph.neighbors(k=)` | 11 | 21 or more when LISI metrics decide |
| metric `perplexity` | `None` = `floor(k/3)` | Keep fixed across graphs; capped at `k/3` |
| `sample_by` / `pair_by` | `None` | Always `sample_by`; `pair_by` only if repeated |
| `sample_stat` | `"mean"` | `"fraction"` + `expression_cutoff` for detection |
| `subset_by` | `None` | A boolean column, e.g. to drop two-arm donors |

## Check before moving on

- Every sample maps to one donor and one condition; donors per arm is the n; read confounding from
  donors (`units`), not cells.
- Each donor counts once per test: `n_1` and `n_2` are donors, two-arm donors are pooled or
  dropped as decided, and the denominator and the excluded share per sample are reported.
- After Harmony: iLISI moves toward the shuffled ceiling, cLISI and connectivity do not drop, no
  condition-only cluster vanishes, and the ARI against native is explainable.

## Pitfalls

- `insert` records `None`, `NaN` and `pd.NA`, and the rows outside `key` of values given only for
  active cells, as missing: Harmony and the metrics raise on them, and `sift` and `select_cells`
  skip them. Replace missing values before inserting to make them a level; `fill_value` (it must
  fit the dtype, such as `"unknown"` for text) sets only the rows outside `key`.
  `to_pandas_dataframe` shows missingness.
- Correcting on `donor_id` or `sample_id` with a donor-level condition aligns donors and can absorb
  the condition. Prefer library or batch; otherwise recheck condition-specific clusters.
- Harmony, WNN and SNN check their memory against `mem_budget` before reading and raise
  `MemoryError` naming the bytes, cells, dimensions, clusters or neighbors, and the limit. Harmony
  holds about 1.5 KB per cell at 30 dims and 100 clusters (`n_clusters` defaults to cells / 30, at
  most 100), plus its batch labels (about 60 bytes per cell per column): lower
  `harmony_params={"n_clusters": ...}` or the PCA dims, or raise the budget. WNN holds every assay's
  neighbors and coordinates, SNN every graph plus a float64 matrix per graph. The estimates count
  the arrays that grow with the data, not every allocation, and are no cap on process memory;
  leave headroom.
- `reduction.harmony` and WNN reject coordinates that are normalized values (`pca={"dims": 0}`
  runs); build PCA first, or integrate such graphs with `method="snn"`.
- Keys of the earlier Harmony raise `ValueError: Unsupported Harmony parameter ...`, also
  from a recipe's `harmony={"harmony_params": ...}` before the run starts: `nclust` is
  `n_clusters`, `max_iter_kmeans` is
  `max_iter_cluster`, `lamb` is `ridge_penalty` (fixed and positive; omit it for the dynamic
  default), and `cluster_fn` is gone. `max_iter_harmony` must be at least 1.
- iLISI depends on `k`: a random synthetic batch scored 0.34, 0.67 and 0.76 at `k` 11, 21 and 31
  (10x 5K PBMC docs dataset). CELLxGENE `cell_type` may come from the authors' own integration,
  biasing cLISI toward it.
- `pair_by` on donors nested in conditions raises "Duplicate (pair, group) rows"; use `sample_by`.
- `scipy.stats.mannwhitneyu(method="exact")` ignores ties (donors at 0 tie), so it disagrees with
  CyteArc; `PermutationMethod(n_resamples=np.inf)` matches it but is exhaustive (12 versus 12: 20 s).
- Without `cell_selection`, a `CellField` grouping covers every stored cell, `I` False included.
- Marker search, Welch and ANOVA treat cells as observations; never use them for condition claims.
- A Symphony-style mapping correction (`query_batches`, a DataFrame indexed by the query cells' IDs) needs a technical batch, never a condition. Per-cell inputs of mapping and its plots (`target_groups`, `known_labels`, `label_vote_shares`) are pandas Series indexed by cell ID, such as `pd.Series(values, index=transfer.cell_ids)`; arrays raise `TypeError`.

## See also

- `quality-control.md`, `features-and-graphs.md`, `markers-and-annotation.md`, `plotting.md`
  (`composition`), `pipeline-runs-and-artifacts.md`, `performance-and-export.md` (pseudobulk).
