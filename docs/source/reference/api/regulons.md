---
myst:
  html_meta:
    description: CyteArc regulon API for GRNBoost2 networks, cisTarget motif pruning, chromVAR motif activity, motif and CUT&RUN cistromes, region-to-gene links, and co-regulated gene programs.
---

# Regulons API reference

`cytearc.regulons` builds transcription-factor regulons the way SCENIC does, and co-regulated
gene programs, from RNA, ATAC, and binding data such as CUT&RUN. Every set it returns, from
modules and regulons to programs and cistromes, is a table with
`source` (the set) and `target` (a member) columns, which {meth}`ds.scores.aucell
<cytearc.datastore.namespaces.ScoresAccessor.aucell>` (genes) and {meth}`ds.scores.chromvar
<cytearc.datastore.namespaces.ScoresAccessor.chromvar>` (peaks) score per cell and
`set_overlaps` compares. Regions are named by their `chrom:start-end` ids, as ATAC peaks are.
Reading cisTarget ranking databases needs the `regulons` extra: `pip install "cytearc[regulons]"`.

Every function on this page works on arrays, tables and files without a store, so another package, such as scarf, can call them on data of its own. The import paths of these functions, their keyword arguments with their defaults, and the meaning of their results stay stable through CyteArc 1.x. `infer_grn` fits on threads, with one copy of the factors' values, and needs no main guard in a script.

The cell-level steps run on a `DataStore`: {meth}`ds.regulons.grn <cytearc.datastore.namespaces.RegulonsAccessor.grn>` infers the co-expression network, {meth}`ds.clusters.metacells <cytearc.datastore.namespaces.ClustersAccessor.metacells>` groups similar cells into metacells of about 30 cells, {meth}`ds.regulons.profiles <cytearc.datastore.namespaces.RegulonsAccessor.profiles>` sums such groups into profiles, {meth}`ds.regulons.varying_genes <cytearc.datastore.namespaces.RegulonsAccessor.varying_genes>` tests which genes vary between them more than noise explains, the scoring methods above write `enrichment_scores` artifacts, which {meth}`EnrichmentResult.to_pandas <cytearc.EnrichmentResult.to_pandas>` reads as a table, and {meth}`ds.regulons.specificity <cytearc.datastore.namespaces.RegulonsAccessor.specificity>` and {meth}`ds.regulons.connection_specificity <cytearc.datastore.namespaces.RegulonsAccessor.connection_specificity>` score those artifacts a block of cells at a time. The functions on this page work on those results and on reference files, such as cisTarget databases, JASPAR motifs, a genome FASTA, a gene annotation, and peak files.

## RNA regulons (SCENIC)

GRNBoost2 importances become co-expression modules, motif enrichment keeps the targets that an
enriched, annotated motif of each module's factor recovers, and the leading edges merge into
`TF(+)` regulons. `compute_aucell` scores the regulons on counts held as arrays, as `ds.scores.aucell` scores them in a store.

### Choose the motif data

A module passes when a motif of its factor ranks the module's genes higher than the other motifs of the ranking file rank them, so a factor annotated with many motifs has many chances to pass. With the gene names of the ranking file shuffled, factors with one motif still gave a regulon in 2% of single networks, and those with 100 motifs or more in 84 to 89%. The motif data therefore decides how many regulons arise by chance.

The table gives means of two halves of each of the `kang_29K_ctrl-ifnb_pbmc_rnaseq` and `tabula_sapiens_100k` example datasets. Each half has six networks, each fitted to the raw counts of 1,000 cells, with the 2,000 most variable genes as targets and the factors of the Gene Ontology that 1% of the cells or more express as regulators. Each network is pruned on its own, and a regulon holds the targets that three of the six share, at least five:

| Motif data | PBMC regulons | By chance, all genes | By chance, target genes | Atlas regulons | By chance, all genes | By chance, target genes |
| --- | --- | --- | --- | --- | --- | --- |
| cisTarget v10, every annotation | 52 | 32% | 58% | 130.5 | 49% | 92% |
| cisTarget v10, `read_motif_annotations(..., categories=["direct"])` | 29.5 | 6% | 39% | 64 | 12% | 89% |
| JASPAR 2026 CORE vertebrates (non-redundant), ranked by `rank_genes_by_motifs` and annotated by `motif_annotations` | 6.5 | 0% | 16% | 11 | 2% | 6% |

The shares expected by chance are the regulons that the same networks give with the ranking file's gene names shuffled, as the mean of three shuffles, over those that the real file gives. The first shuffles the names among all genes that the file ranks, the second only among the 2,000 target genes.

Direct annotations leave out the motifs that a factor has only by similarity to another motif or by orthology, and with them some known factors, such as SPI1 and CEBPB in the PBMCs of `kang_29K_ctrl-ifnb_pbmc_rnaseq`. JASPAR rankings give the fewest regulons and the smallest shares by chance. `rank_genes_by_motifs` gives genes whose best matches score the same one shared rank, so a JASPAR ranking file holds no random choice, and the number of regulons that it gives depends only on the networks. The shares depend on the data: on 3,940 cells of `tenx_5K_pbmc_rnaseq`, PBMCs of a healthy donor, with 1,230 factors, shuffles among all genes gave 64% with every annotation and 26% with direct annotations, which keep SPI1 and CEBPB there, and shuffles among the target genes 89% and 45%.

None of these shows that a factor binds its targets. Shuffling only among the target genes keeps what those genes share, such as promoters rich in motifs, and most atlas regulons of either cisTarget table still pass. Their motifs mark variable genes in general rather than the factor's own targets. Treat a regulon as co-expression near the motifs of its factor, and test binding with ChIP-seq or CUT&RUN.

Take the ranking file and the motif table from one version of the cisTarget motif collection. With the human files of one version, 98 to 100% of the factors with direct annotations have a motif in the ranking file. A version 9 table leaves 69% of them with a motif in version 10 rankings, and a version 10 table 86% in version 9 rankings.

```{eval-rst}
.. autofunction:: cytearc.regulons.infer_grn

.. autoclass:: cytearc.regulons.GrnParameters

.. autofunction:: cytearc.regulons.modules_from_adjacencies

.. autoclass:: cytearc.regulons.ModuleParameters

.. autoclass:: cytearc.regulons.RankingDatabase
    :members: ranks, total

.. autofunction:: cytearc.regulons.read_motif_annotations

.. autofunction:: cytearc.regulons.rank_genes_by_motifs

.. autofunction:: cytearc.regulons.prune_modules

.. autoclass:: cytearc.regulons.PruningParameters

.. autofunction:: cytearc.regulons.regulons_from_motifs

.. autofunction:: cytearc.regulons.compute_aucell
```

## Motifs, genomes, and cistromes

```{eval-rst}
.. autoclass:: cytearc.regulons.IndexedFasta
    :members: fetch, encode, names, length, close

.. autofunction:: cytearc.regulons.gc_content

.. autoclass:: cytearc.regulons.Motif

.. autofunction:: cytearc.regulons.read_jaspar_motifs

.. autofunction:: cytearc.regulons.read_meme_motifs

.. autofunction:: cytearc.regulons.match_motifs

.. autofunction:: cytearc.regulons.motif_annotations

.. autofunction:: cytearc.regulons.cistromes_from_motifs

.. autofunction:: cytearc.regulons.read_peak_file

.. autofunction:: cytearc.regulons.binding_cistromes
```

## Region-to-gene links

With RNA and ATAC from the same cells, candidate links pair each peak with the genes near it,
and each link is scored by how the peak's accessibility follows the gene's expression across
metacells.

```{eval-rst}
.. autofunction:: cytearc.regulons.read_gene_annotation

.. autofunction:: cytearc.regulons.link_regions_to_genes

.. autofunction:: cytearc.regulons.region_gene_links
```

## Gene programs and specificity

`gene_programs` groups genes that rise and fall together across groups of cells. Give it the genes that `ds.regulons.varying_genes` keeps: genes that do not vary between the groups of cells only add noise, and a list of the most variable genes leaves many others out.

By default, it links each gene to the genes it correlates with most and splits the links into programs with Leiden, whose `resolution` sets how many there are. `GeneProgramParameters(maxProgramCorrelation=0.85)` finds the number from the profiles instead: it adds programs for as long as one fits whose average profile correlates with no other's above 0.85, and it also finds programs of a dozen genes among thousands. A lower limit gives fewer, broader programs. Gene programs shade into each other, so no number is the true one. The limit states how different two programs must be, and running more than one limit shows which programs split.

Profiles made with `size_factor="median"` keep weakly expressed genes from jumping between zero and a high value, which suits groups of a few dozen cells. With thousands of genes, cells without structure then give no programs. In a panel of a few hundred genes, the groups of cells follow the noise of the very genes that are grouped, so confirm the programs of a panel in other samples.

`coexpression_links` returns the links between genes, for example to draw a program as a network. `closest_programs` looks up any measured gene: the program it follows most closely, also when the programs were found without it, and why it is in none.

`regulon_specificity` and `connection_specificity` take a table of activity in memory. For the scores of many cells, the `ds.regulons` methods above give the same scores from the stored artifact without reading it whole.

```{eval-rst}
.. autofunction:: cytearc.regulons.gene_programs

.. autoclass:: cytearc.regulons.GeneProgramParameters

.. autofunction:: cytearc.regulons.closest_programs

.. autofunction:: cytearc.regulons.coexpression_links

.. autofunction:: cytearc.regulons.program_scores

.. autofunction:: cytearc.regulons.program_regulators

.. autofunction:: cytearc.regulons.set_overlaps

.. autofunction:: cytearc.regulons.regulon_specificity

.. autofunction:: cytearc.regulons.connection_specificity

.. autofunction:: cytearc.regulons.regulon_modules
```
