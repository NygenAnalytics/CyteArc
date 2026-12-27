---
myst:
  html_meta:
    description: Read, write, merge, and subset CyteArc datasets using Cell Ranger, H5AD, Matrix Market, Seurat, Tapestri, and Zarr formats.
---

# Import and export API reference

## Readers

```{eval-rst}
.. autoclass:: cytearc.readers.CrReader
    :members:
```

```{eval-rst}
.. autoclass:: cytearc.readers.CrH5Reader
    :members:
```

```{eval-rst}
.. autoclass:: cytearc.readers.CrDirReader
    :members:
    :inherited-members:
    :show-inheritance:
```

```{eval-rst}
.. autoclass:: cytearc.readers.MtxReader
    :members:
```

```{eval-rst}
.. autoclass:: cytearc.readers.H5adReader
    :members:
```

```{eval-rst}
.. autoclass:: cytearc.readers.CSVReader
    :members:
```

## H5AD inspection

Use this before `H5adReader` when you do not know which matrix and metadata keys an H5AD file uses.
Review the result before importing: `matrixKey` names the matrix that will become the counts, and
`matrixCandidates` lists every candidate in rank order.

`inspect_h5ad` ranks the candidate matrices so that counts come first. A matrix holds counts when a
sample of its stored values, up to 32 windows of 1,024 values spread over the whole matrix, is
finite, non-negative, and whole. Among counts, a conventional name wins: `raw/X`, `layers/counts`,
and `layers/raw_counts`, then `X`, then `layers/spliced`, then other matrices, and the `unspliced`
and `ambiguous` layers of velocity data last. Matrices of one tier rank by their total, estimated
from the same sample, so the one that holds the most reads wins. When other matrices of the same
cells also hold counts, a warning lists them with their estimated totals; pass `matrix_key` to
choose another. A velocity file whose `X`, `spliced`, and `unspliced` are normalized imports its
`matrix` layer, the total counts, rather than its `ambiguous` reads.

The cell IDs are the `obs` index when it holds unique text or integers, else a preferred ID column such as `cell_id` or `barcode` that does, else the first unique text column. Another column of distinct floating-point values, such as a score, is never chosen. When no column holds unique IDs, `cellIdsKey` names the index anyway, and a warning says what an import does with it. IDs that repeat, as `anndata.concat` writes them without `index_unique`, import with `H5adReader.from_inspect(inspection, duplicate_cell_ids="make_unique")`, which renames each later occurrence of a repeated ID by appending `-1`, `-2`, and so on, as AnnData's `obs_names_make_unique` does. An import refuses missing or blank IDs, such as NaN, and stores any other value, such as a floating-point number, as its text, so `0.5` becomes the ID `"0.5"`. A column of IDs that holds missing or blank values, such as an index of unique text but for one missing ID, gets a warning that an import refuses them. When no `var` column holds text feature IDs or names, the `var` index gives both, and its warning says the same of the feature IDs, which `duplicate_feature_ids="make_unique"` renames when they repeat. Only a table without an index gets generated IDs.

`H5adReader` checks the matrix shape against the lengths of `obs` and `var` when it is constructed, and a mismatch raises `ValueError`. Overriding `matrix_key`, for example with `raw/X`, in the constructor or through `H5adReader.from_inspect`, therefore also needs the matching `feature_attrs_key`, here `raw/var`. `inspect_h5ad(path, matrix_key="raw/X")` returns reader arguments that pair them. The constructor also raises `ValueError` for a file without the matrix that `matrix_key` names, `X` by default, and for a sparse matrix group that declares its layout in neither `encoding-type` nor `h5sparse_format`, since a CSR and a CSC group hold the same arrays.

`H5adReader` decodes AnnData categorical columns and pandas nullable columns, including the nullable string arrays that AnnData writes for dataframe indexes. By default it reads the index that the dataframe's `_index` attribute names. `get_cell_columns` and `get_feat_columns` return text as `str`, the text that an import stores, in object arrays. Missing categorical or object values become `None`; missing numeric values become `NaN`. Unsupported group encodings, multi-dimensional columns, and columns or categoricals whose values or categories are not one text value, number or boolean each, such as an array, a record or an HDF5 reference each, are skipped with a warning that names the column and the reason. Named in `cluster_keys`, such a column raises `TypeError` when the reader is constructed, before an import writes anything. `H5adToZarr` keeps missing rows under a linked missing mask and stores nullable booleans as booleans.

Categorical columns keep their categories. `H5adToZarr` stores, with each imported categorical column of `obs` or `var` that has at most 10,000 categories, a `levels` attribute that lists every category in its order, unused ones included, and an `ordered` attribute, as `SeuratToZarr` stores factor levels. A cell column also gets a categorical `display` attribute in that order, with the colors of `uns["<column>_colors"]` when the file holds a color for each category, or else CyteArc's palette; plots of the column show its categories in that order and colors. Categories that read alike once stored, such as text that the file repeats or `-0.0` beside `0.0`, name one label, which `levels` and `display` list once, at the place of the first of them; with the file's colors, the label takes the color of the first. Exports write such a column as the same categorical. Imported cluster labels keep the same attributes on their `values` array, and plots of the labels show the same order and colors. A store that CyteArc 1.3.0 or 1.4.0 imported lists such a label once for each of its categories, without a `display`, and exports, plots and merges read its repeated levels as the first of them. `H5adToZarr` stores each such column as its codes beside its categories by default, as [Storage controls](#storage-controls) describes.

A dataframe index that is neither the ID nor the name column imports as metadata only when it holds
other values: an index that repeats the IDs or the names is left out, and AnnData's unnamed index,
which no AnnData column may be named, imports as `source_index`, or `source_index_2` and so on when
that name is taken. A missing or blank feature name, such as a missing category, takes the
feature's ID as the file holds it, with a warning.

Pass `embedding_roles` and `cluster_keys` to select analytical H5AD values for artifact import.
Selected `obsm` arrays and cluster labels are excluded from live metadata and returned as exact
refs by `H5adToZarr.dump()`. Other supported `obs` columns remain literal metadata. The role
`"umap"` or `"tsne"` makes an `embedding` artifact, and `"coordinates"` an `imported_coordinates`
artifact, such as of `X_pca`, `X_scVI`, or `X_pca_harmony`, which `graph.ann_index`, embedding
initialization, and mapping accept as they accept a PCA. Coordinates computed after an import enter
a store through {py:meth}`~cytearc.datastore.namespaces.ReductionAccessor.import_coordinates`
({doc}`graph_construction`).

A matrix stored by column (CSC) is converted to rows on local disk before its counts are written: one pass over the columns sends each value to a bucket of its cell's rows, compressed to about a byte per stored value for whole-number counts, and the write reads the rows back a bucket at a time. Before it writes, the conversion checks that the disk has room for the values uncompressed. Pass `temp_dir` to `H5adReader` or `H5adReader.from_inspect` to choose the parent directory; the default uses the system temporary directory, including `TMPDIR`. The temporary files are removed when the reader closes.

```{eval-rst}
.. autofunction:: cytearc.inspect_h5ad
```

```{eval-rst}
.. autoclass:: cytearc.H5adInspectResult
    :members:
```

```{eval-rst}
.. autoclass:: cytearc.H5adImportResult
    :members:
```

## Matrix Market inspection

`inspect_mtx` reports every complete matrix, feature, and cell triplet in a supported source.
Pass one returned candidate to `MtxReader`.

Matrix Market coordinates may come in any order, and duplicate coordinates are summed wherever
they appear. `MtxReader` and `CrDirReader` stream a matrix sorted by cell, as Cell Ranger 3 and
later write it, straight from the file, and sort a matrix sorted by feature into temporary rows
on local disk when an import starts. Any other order, such as the descending features within each
barcode that Cell Ranger 1 and 2 write, or shuffled entries, is read once more at construction to
sort the entries of each kept cell into the same temporary rows. An import that {ref}`shuffles cells <shuffled_cells>` reads the kept cells once more in this order before it creates the store. The totals, the filtering
cutoff, and the count dtype follow the summed counts, so every order imports the counts and
identity of the same matrix in sorted order. `coordinateOrder` reports `cellMajor`,
`featureMajor`, or `unordered`, and `temporaryDiskBytes` the size of the rows, a count and a
feature index for each entry. Pass `temp_dir` to choose their parent directory; the default uses
the system temporary directory, including `TMPDIR`. The rows are removed at the end of an import
and when the reader closes, and a later import sorts the file again.

```{eval-rst}
.. autofunction:: cytearc.inspect_mtx
```

```{eval-rst}
.. autoclass:: cytearc.readers.MtxCandidate
```

## Seurat import

Import a serialized Seurat object from an `.rds` file.
Inspect with `inspect_seurat`, open `SeuratReader`, then write with `SeuratToZarr`.
This path does not attach to a live R session and does not read or write `.h5seurat`.
Sidecar matrices such as BPCells directories and HDF5 files resolve inside `sidecar_root`, which
defaults to the directory of the `.rds` file. A reader opened from a stream needs an explicit
`sidecar_root` before it reads sidecar-backed layers.
Without `assays` or `reductions`, `SeuratToZarr` imports every assay and reduction that can be
imported and reports the others as `skipped_assay` and `skipped_reduction` notices; named ones
must import. `cell_metadata` includes or excludes cell metadata columns, and a column that cannot
be decoded is otherwise left out with a `skipped_metadata_column` notice. `default_assay` chooses
the store's default assay, which an active assay that is not imported, such as an `integrated`
assay without raw counts (`counts_layer_missing`), requires. `reduction_roles` sets whether a
reduction imports as a UMAP or t-SNE embedding or as graph coordinates.

Counts that a Seurat object stores out of cell order, such as a matrix compressed by feature, a transposed matrix or counts derived from fragments, are read once and converted to rows on local disk in the same compact buckets as a CSC H5AD matrix. `SeuratReader`'s `temp_dir` chooses their parent directory, and they are removed when the reader closes. `SeuratToZarr(shuffle_cells=True)` {ref}`shuffles the cells <shuffled_cells>`, its per-cell arrays with them.
See [Import a saved Seurat object](../tutorials/seurat-import) for a worked import and [CyteArc for Seurat users](../seurat) for
workflow mapping.

```{eval-rst}
.. autoclass:: cytearc.SeuratReader
    :members:

.. autofunction:: cytearc.inspect_seurat

.. autoclass:: cytearc.SeuratInspectResult
    :members:

.. autoclass:: cytearc.SeuratImportResult
    :members:

.. autoclass:: cytearc.SeuratToZarr
    :members:
```

## Tapestri import

Mission Bio's Tapestri genotypes hundreds of amplicons in each cell, often beside surface proteins. `TapestriReader` reads a Tapestri Pipeline 2.0 `<sample>.dna+protein.h5`, or a `.dna.h5` without proteins, in the [layout that Mission Bio documents](https://missionbio.github.io/mosaic/manual/data_structure.html), and `TapestriToZarr` writes it to a store of its own. Each cell's reads of each amplicon (`assays/dna_read_counts`) form the `CNV` assay, a generic `Assay`, with each amplicon's `CHROM`, `start_pos` and `end_pos` as feature metadata, and the reads of each antibody tag (`assays/protein_read_counts`) form the `ADT` assay. Each cell's `sample_name` and its `filtered` flag, True for a cell that the pipeline's default filters removed, become cell metadata. `all_barcodes`, the reads of every barcode, cells or not, is not read, and the reader warns about any other assay group, which the store does not hold.

A cell's ID is its sample and barcode, `<sample>__<barcode>`, as a merged store names its cells, so the cells of several samples in one file stay apart where their barcodes repeat. The store's `tapestri` attribute, of the workspace when one is given, records the samples and the scalar metadata of each assay group, such as its `panel_name`, `genome_version` and `pipeline_version`, which can differ between the DNA and the protein libraries, and the file's own `metadata` group. The DNA variants go into the store with {meth}`ds.variants.import_counts(path, format="tapestri") <cytearc.datastore.namespaces.VariantsAccessor.import_counts>`, which names the file's cells as the store does; {doc}`variants` describes them.

```python
reader = cytearc.TapestriReader("sample.dna+protein.h5")
cytearc.TapestriToZarr(reader, zarr_loc="sample.zarr").dump()
reader.close()
ds = cytearc.DataStore("sample.zarr", default_assay="ADT")
counts = ds.variants.import_counts(
    "sample.dna+protein.h5", cell_selection=ds.snapshot_cell_selection()
)
```

The default count layout writes shards of up to 1 GB, which the narrow assays of a large run fill with many cells at once. The import plans that write from the nonzero reads, which it counts as it checks the file's values before writing: 200,000 cells of 600 amplicons and 45 antibodies need about 26 GB to write that way when nearly every read is nonzero, and less the more of the reads are zero. Below that, `TapestriToZarr` raises `MemoryError` before it writes, naming the largest smaller layout that fits the budget, such as `policy=CountMatrixPolicy(unitBytes=62_500_000, chunkBytes=6_250_000)` from `cytearc.storage.count_matrix`, which wrote those cells in 25 seconds within a budget of 24 GB. `policy="fit"` writes that layout without the refusal.

```{eval-rst}
.. autoclass:: cytearc.TapestriReader
    :members:

.. autoclass:: cytearc.TapestriToZarr
    :members:
```

## Storage controls

Writers, merge, subset, and ``DataStore`` accept the same optional storage controls. ``profile`` chooses the physical encoding. ``policy`` chooses paired count-matrix geometry, and a writer uses it exactly. Without it, the imports write the default geometry, so the geometry of an imported store does not depend on the budget of its import, and an import whose counts write or ``countsT`` transpose does not fit ``mem_budget`` raises ``CountLayoutMemoryError``, a ``MemoryError``, naming the largest policy, with the default ``unitBytes`` and ``chunkBytes`` halved together, that fits; the error holds that policy as ``fittingPolicy``. With ``policy="fit"``, an import writes that policy instead of refusing, and the default geometry whenever it fits. Each import writer reports the geometry it wrote as its ``policy`` attribute: ``SeuratToZarr``, and ``SparseToZarr`` given a mapping of matrices, fit each assay on its own and report a mapping of assay names to geometries. A smaller geometry makes every later ``countsT`` read slower. Subset, ``repack_zarr``, merge, and ``add_grouped_assay`` instead fit the geometry to ``mem_budget``: they halve the default ``unitBytes`` and ``chunkBytes`` together until their writes fit. Writers that choose their source batches (the sparse and Seurat imports, and merge) admit batches of one destination row band, so a geometry never leaves the write narrower batches than its bands. ``H5adToZarr`` writes a dense matrix through dense row bands, as ``CSVtoZarr`` does, copying about a million values at a time, or whole rows of its HDF5 chunks, into a band of each assay, so its plan holds no sparse copy of the values and does not grow with the share of nonzero values. A float32 matrix of 310,385 cells by 8,563 genes with 42% of its values nonzero writes the default geometry within a 3 GiB budget this way, where the sparse writer needs 33 GiB. A write that does not fit, with one-row count shards or with its explicit ``policy``, fails before it creates the destination: writers raise when they are constructed, and merge when it plans. ``MtxToZarr`` and ``CrToZarr`` take ``lines_in_mem`` in the constructor, so the import reserves the Matrix Market parse buffer, never for more lines than the file holds, where the parse runs: in the counts write of a file sorted by cell, and, before the write and on its own, in the sorting of a feature-major file's entries into rows of cells; an unordered file's entries are sorted when its reader is built. A resumed merge keeps the geometry of its completed counts. The geometry never changes the store's identity. ``io`` overrides automatic read, compute, and write widths. Unset values stay under automatic planning from ``mem_budget`` and ``nthreads``.

A budget must hold what an import's reader keeps while the import runs: about 200 MB for a raw Matrix Market directory of 3 million 18-character barcodes, whose reader keeps every barcode of the file as Python text, 67 bytes each, and 24 bytes for each cell it keeps; 8 bytes for each barcode of a raw 10x HDF5 file and 16 for each cell kept; the samples, barcodes and IDs of a Tapestri file's cells; and a CSV file's cell IDs, 4 bytes a character of the longest, and its ``cell_data_cols`` columns, text at 4 bytes a character of a column's widest value. Imports charge these at their scan, spill, counts and ``countsT`` writes and at the write of the cell table's IDs and names, which reads them a block at a time, in a shuffled import's order. A 10x HDF5 import reads the file's barcodes for that write as bytes, 18 bytes for each barcode of 16 bases and a suffix, beside a copy of the kept cells' when it keeps only some, and charges both. A CSV import also charges them at the writes of its cell columns, and an in-memory import charges its array of the cell IDs at its scan and at the check of its cell and feature IDs, which checks a copy of their NumPy text and first makes IDs that are not unicode text Python strings and then NumPy text. A step that the budget cannot hold beside them is refused before it runs, naming the budget that holds both.

``H5adToZarr`` stores each categorical column of ``obs`` and ``var`` as a [categorical column](../developers/zarr-internals#categorical-columns) by default, one code per row beside every one of its categories, in place of a column of its labels. A cell column of 600,000 cells with 300 labels of 20 characters then holds 1.8 MB of values instead of 48.6 MB, and 0.75 MB of compressed chunks instead of 3.8 MB. Every read returns the same labels, fingerprints and artifact identities equal those of an import of label columns, and the column keeps its ``levels``, ``ordered`` and ``display`` attributes. Each assay of a split import keeps every category and types them from its own features, as it types their labels. A categorical of more than 10,000 categories, which AnnData makes of nearly unique text, or one whose categories a categorical column cannot store, such as categories that read alike once stored, NaN, or numbers beside text, is stored as a column of its labels with a warning that names the column and the reason. CyteArc 1.4.0 and later open a store with categorical columns, and earlier releases refuse to open a table that holds one. ``categorical_columns=False`` stores every column as its labels, which keeps the store readable by those releases.

```{eval-rst}
.. autoclass:: cytearc.storage.io_policy.StorageIoPolicy
    :members:

.. autoclass:: cytearc.storage.count_matrix.CountMatrixPolicy
    :members:
```

### Count storage dtype

Every import stores each assay's counts in a dtype resolved from the values of that assay, whatever the reader and source encoding, and no import takes a count dtype argument. When every canonical (duplicate-summed) value is a non-negative integer, the counts are stored in the narrowest of ``uint8``, ``uint16``, ``uint32``, and ``uint64`` that holds them. Other counts keep their source dtype in native byte order, with ``float16`` read as ``float32``; values normalized before import are stored this way too, as {ref}`normalized_values` describes. Assays split from one source matrix (10x HDF5 and Matrix Market feature types, H5AD ``assay_split_key``) each resolve their own dtype. Each import reads every count once before it creates the destination: ``CrReader`` subclasses and ``H5adReader`` report the range of each group of features over the selected cells through ``count_value_ranges``, ``CSVReader`` records it as ``countRange`` in its first pass, and ``SparseToZarr`` and ``SeuratToZarr`` scan their sources. ``H5adToZarr`` scans a matrix of about 67 million stored values or more in processes of its own, each over its own rows, or columns of a CSC matrix: one for each worker, at most ``io.readWorkers``, as long as each process has about 75 MB of ``mem_budget`` for its scan. Starting them takes about half a second, and the scan's results do not depend on how many run. Count matrices hold finite, non-negative values, so imports reject NaN, infinity, and negative values before they create the destination. Writers cast through a checked cast, so a count that the stored dtype cannot hold raises instead of wrapping.

Subset and repack keep the source dtype. Merge stores the common type of the
source count dtypes, widened so that features summed by name cannot overflow
it, and rejects integer sources without a common integer dtype. Grouped and
melded assays keep their ``float64`` values.

```{eval-rst}
.. autofunction:: cytearc.storage.count_dtype.count_storage_dtype

.. autoclass:: cytearc.utils.count_values.CountValueRange
    :members:
```

(normalized_values)=

## Normalized values

Some deposits hold only normalized values, such as LARRY's in vitro matrix on GEO or the `X` of a CELLxGENE file. `H5adToZarr`, `CrToZarr`, `CSVtoZarr`, `SparseToZarr`, and `SeuratToZarr` take `values=`: `"counts"`, `"normalized"` for counts scaled by one factor per cell, `"log_normalized"` for their natural log (`log1p`, as scanpy and Seurat write it), or `"log2_normalized"` for `log2(x + 1)`, as scater writes it. The default, `None`, decides each assay from its values before the destination is created:

1. A negative value is refused: centered or scaled values, as prepared for PCA, have them.
2. Whole numbers are counts.
3. Otherwise the first 100 cells are read three ways: as they are, after undoing a natural log, and after undoing a base-2 log. A reading fits when every cell sums to one total within 1%, or when 99% of the values lie within 0.05 of a whole multiple of their cell's smallest value, as counts scaled per cell do. Exactly one fitting reading decides the values, and anything else refuses and asks for `values=`.

A declaration is checked against the readings that fit. `"counts"` imports fractional counts, such as alevin's or RSEM's estimates, as counts, and is refused only for values that fit a log alone. `"normalized"` accepts normalized values rounded to whole numbers. A declared kind that is not among the readings that fit is refused, and so are a log declared for whole numbers and a log whose largest value would overflow when undone, before the destination is created. For a split import, `values` may map assay names to kinds, and an assay that the mapping leaves out is decided from its values. An H5AD import of normalized values names the file's other matrices that hold counts.

Logs are undone once, at import, so every stored value is linear and scaled per cell. The assay group records the import in its `normalizedValues` attribute, such as `{"importedAs": "log_normalized", "cellTotal": 10000.0}`, where `cellTotal` is the total that every sampled cell shares, or null; `DataStore.summary()` reports it, and `Assay.holdsCounts` is False. Library-size normalization divides each cell by its own total, which cancels the factor that scaled the cell, so CyteArc normalizes these values as it normalizes counts and the RNA recipe gives the counts' highly variable genes, PCA, and clusters.

Steps that need counts refuse a normalized assay with a `TypeError` that says why and what to do instead: cell calling, barcode ranks, ambient RNA, doublet scoring, `seurat_v3` and Pearson residual gene selection, bounds on `<assay>_nCounts`, pseudobulk sums, CLR and Pearson residual normalization, guide calls, and association tests. ADT, HTO, and ATAC assays need counts, so they refuse normalized values at import and when a store opens. The RNA and perturbation recipes check these stages before a run starts, and one refusal names the argument that turns off each stage the run would use: gene selection by a flavor other than `cytearc`, a filtering bound on `RNA_nCounts`, cell calling and doublet scoring in the RNA recipe, and association tests and guide calling from a guide assay of normalized values in the perturbation recipe. Doublet scoring is on by default, so an RNA run of a normalized assay passes `doublets=False`; its default filtering leaves out `RNA_nCounts`.

Mount, repack, and subset stores carry the record. A merge or composite holds normalized values when any source does, keeps the import kind only when every source shares it, and keeps no cell total. Grouped and melded assays hold normalized values whatever their source. Matrix Market readers read whole numbers only: read a normalized Matrix Market file with `scipy.io.mmread` and write it with `SparseToZarr(values=...)`. Seurat imports read `counts` layers only. A store imported from normalized values by an earlier version of CyteArc holds no record and reads as counts; re-import it with `values=`.

(shuffled_cells)=

## Shuffled cells

Files usually group their cells by sample, donor or plate, so a contiguous slice of a store imported in the file's order, such as one count shard of about 11,000 cells or a training mini-batch, holds the cells of few groups. Every import writer therefore writes the cells in a uniformly random order by default, `shuffle_cells=True`, so that every contiguous slice of the store is a random sample of its cells: `H5adToZarr`, `CrToZarr` and `MtxToZarr` for 10x HDF5 and Matrix Market files, `TapestriToZarr`, `CSVtoZarr`, `SparseToZarr` and `SeuratToZarr`. Every per-cell array follows the one order: `counts` and `countsT`, the cell IDs and names, the cell metadata columns, assay membership, and imported embeddings, cluster labels, reductions and active identities. `shuffle_seed`, an integer from 0 to 2**64 - 1 and 0 by default, chooses the order, which one seed gives on every platform. `shuffle_cells=False` writes the cells in the file's order, as CyteArc 1.4.0 and earlier releases do, and writes neither `sourceRow` nor `cellOrder`. [Why CyteArc shuffles cells](../concepts/cell-order) gives the reasons, the costs and when to keep the file's order.

Each cell keeps its row in the file, from 0, in the int64 cell column `sourceRow`, and the cell table records the seed in its `cellOrder` attribute, as [cell order](../developers/zarr-internals#cell-order) describes. For a reader that drops cells, such as `CrH5Reader` or `MtxReader` with `is_filtered=False`, `sourceRow` is the row of each kept cell in the file, its barcode's index there, so it finds the cell in the file without filtering again; the rows of the dropped cells are missing from the column. Exports write the cells back in the file's order ([Cell order in exports](#cell-order-in-exports)). `insert`, `update_key`, `reset_key` and `drop` refuse `sourceRow`, and a shuffled import skips a source cell column of that name with a warning. The import decides what the values are from the file's first 100 cells, shuffled or not, so the shuffle never changes that decision.

The shuffled rows wait in temporary files on local disk, in the reader's `temp_dir`, which hold counts in about one byte per stored value. The counts write reads them back in shuffled order and deletes each file once read, so the temporary files never take disk beyond the final store of a local destination. Each import sends its rows to the files at one of these points:

| Import | When the rows go to the temporary files |
|---|---|
| H5AD of CSR or dense values, 10x HDF5, Tapestri | As the value scan reads them, so the file is read once. |
| H5AD of CSC values | As the conversion to rows, which writes such files anyway, places each value at its destination row. |
| Matrix Market | As the import reads its kept cells for the counts write, which it does before the store is created, since construction scanned the file before any import asked for a shuffle. The file is parsed as often as in the file's order. A matrix sorted by feature, or unordered, keeps its sorted rows on local disk beside the temporary files until that read ends. |
| CSV | As the import reads the file's rows for the counts write, which it does before the store is created, keeping the cell columns in memory. |
| Seurat | As the value scan of each assay reads them. Counts stored out of cell order pass through their own conversion first, so they take one more local pass. |
| In-memory matrices | Never: each batch of `SparseToZarr` gathers its rows from the matrices. |

On a CELLxGENE sample of 10 million cells, 17 billion stored counts in a 40 GB gzip H5AD file, imported with 8 workers and a 24 GiB budget, the shuffle added 4% to the import's 24 minutes: the scan took 127 seconds longer and wrote 18.5 GB of temporary files, and the counts write took 72 seconds less. On 1 million cells of the same dataset, 1.7 billion stored counts written as a 4.0 GB gzip 10x HDF5 file and imported the same way, the shuffled imports took 411 and 427 seconds against 474 and 455 in the file's order: the scan took about 30 seconds longer and wrote 1.8 GB of temporary files, and the counts write, which reads them instead of the gzip file, took 46 to 81 seconds less. The shuffled store's `countsT` takes 4% more disk. An import whose budget cannot hold the [memory of drawing the random order](../concepts/cell-order#what-the-shuffle-costs) beside the arrays that it already holds, such as an H5AD import's IDs, is refused before it draws the order. The import also refuses before it writes anything when the budget cannot hold its share of the row spill, or a per-cell array that it holds whole to write it in shuffled order, such as an H5AD embedding or a Seurat reduction, and when the temporary disk lacks a quarter more than the rows are estimated to take from the source's first million values, beside 16 bytes for each cell's place and length in the files and their record of it, up to 26 bytes and 9 more for each value-scan process of an H5AD import beyond the first; for dense values, such as those of Tapestri, CSV and dense H5AD or Seurat counts, those values also estimate how many of the rows' values are not zero.

An H5AD, 10x HDF5, Matrix Market or Tapestri reader holds the shuffled rows of one import at a time. Another import of the same reader releases them when it is created, and an import in the file's order also when it writes its counts, so that it always writes the file's rows. The shuffled import whose rows were released raises a `RuntimeError` when it writes its counts, instead of writing rows in another order; create a new writer to import the file again. CSV and Seurat imports keep their shuffled rows themselves, so several imports of one reader never share them. A shuffled import that is refused after it sent its rows to the temporary files removes them.

## Writers

Every writer owns the reserved metadata columns `ids`, `names` and `I` and the `__cytearc_missing__` prefix of missing-value masks. Source cell or feature metadata columns with these names are skipped with a warning, so imported identifiers are never replaced. Zarr reads `/` and `\` in a column name as path separators, so writers store a source column whose name contains either one under the name with `_` in their place and log the rename. A source name that is already valid keeps its name; a renamed column whose name is taken gets the first free `_2`, `_3`, and so on. `SeuratToZarr` raises for reserved names instead of skipping them. The H5AD, CSV, Matrix Market, and Cell Ranger readers reject missing or repeated cell IDs, and so does `SparseToZarr`, which also rejects missing or repeated feature IDs and converts a COO, CSC, or dense matrix to CSR before it scans it. `CSVReader` reads its ID column as the text that the file holds, so `001` stays `"001"` and `NA` is an ID, and it takes an empty field as a missing ID. `H5adReader` renames repeated cell IDs on request (`duplicate_cell_ids="make_unique"`). The readers also reject missing or repeated feature IDs. For `CSVReader` these are count columns whose names are missing or blank, or read as the same text, as `10` and `"10"` in `names` of `pandas_kwargs` do; names read from a header never repeat, since pandas renames each later occurrence of a repeated name by appending `.1`, `.2`, and so on, without a warning, and names a column with an empty header `Unnamed: <position>`. Some exporters use gene symbols as feature IDs, and these repeat. Pass `duplicate_feature_ids="make_unique"` to `MtxReader`, `CrDirReader`, `CrH5Reader`, or `H5adReader`, also through `H5adReader.from_inspect`, to keep the first occurrence of each feature ID and rename each later one, in file order, by appending `-1`, `-2`, and so on, as AnnData's `var_names_make_unique` does. A suffixed name that is already an ID is skipped, so the result is unique, and the reader logs how many IDs it renamed. IDs are made unique across all features, whatever their assay, so an antibody that repeats the ID of an earlier gene is renamed in its own assay, for example to `CD4-1`. Feature names are not changed: an H5AD file without a feature name column takes the names from the IDs it holds, and a Matrix Market feature reference matches the IDs of the feature sidecar. Cell IDs must be unique in either mode.

`H5adToZarr` reads and checks the cell IDs, feature IDs and feature names before it reads the matrix, so an import that refuses them writes nothing. NaN in an index or column of numbers counts as a missing ID, and IDs and names must be UTF-8 text. So must the text of every `obs` and `var` column that the import stores as metadata, and of each cluster key, which the import reads a block of rows at a time after the IDs: the values of a column of text, except in missing rows, and every category of a categorical, used or not, since the import stores them all. The refusal of a missing ID or of text that is not UTF-8 names the file, the table, the column and the rows, or the category of a categorical. An import split by feature type refuses feature types that are not UTF-8 text in the same way. `inspect_h5ad` refuses text that is not UTF-8 in the columns that it reads to find the IDs and names, as an import would, and leaves out with a warning a title or description in `uns` that is not UTF-8 text, which an import never reads. `H5adReader`, when it is constructed, and `inspect_h5ad` refuse a `column-order` or `_index` attribute or a member name of `obs` or `var` that is not UTF-8 text, naming the table and the attribute or the member. The reader keeps the IDs and names for the import, which charges them to `mem_budget` beside each later step, from the scan of the counts to the `countsT` write: 18-character barcodes take 59 bytes a cell, about 590 MB for 10 million cells.

`CrH5Reader`, `MtxReader`, `CrDirReader` and `TapestriReader` read and check the cell IDs, feature IDs, feature names and feature types that their files hold when they are created, so an import refuses them before it writes anything. They must be UTF-8 text, as must every field of a Matrix Market sidecar or feature reference, which pandas decodes whole. The refusal of text that is not UTF-8, or of a missing or blank ID, names the file, the dataset or the column, and the rows, and a sidecar without a header names its columns by position, counting from 1. `inspect_mtx` counts the rows of a sidecar that is not UTF-8 text and leaves the refusal to the reader. The IDs and names of a Parse Biosciences gene table, the cell IDs of a Parse cell table and the IDs of a 10x feature reference are the text that the file holds, as in `CSVReader`: `007` stays `"007"`, `NA` is an ID, and an empty field is a missing ID.

The cell column `<assay>_I` of every assay that an import writes is reserved for the membership of that assay ([Assay membership](../developers/zarr-internals#assay-membership)), because a merge reads a column of that name as which cells the assay measured. `H5adToZarr` restores such a column as the membership of the assay only when the file declares it in `uns["cytearc"]["assayMembership"]`, which maps each assay to its column, as CyteArc's exports write it; the declared column must be boolean without missing values, and a declaration that names another column, a column that `obs` lacks or a column whose name is not UTF-8 text raises `ValueError` before the destination is created. Every other source column named for an imported assay, in an H5AD file without the declaration or from `CSVtoZarr`, `CrToZarr`, or `MtxToZarr`, is skipped with a warning, as `I` is. `SeuratToZarr` writes the membership itself and raises for a metadata column named for any imported assay. A column named for an assay that the import does not write, such as `ADT_I` in an RNA-only import, stays an ordinary column. `SparseToZarr` imports no cell metadata; add columns afterwards with `ds.cells.insert`, as a pandas Series keyed by cell ID.

Tables of several modalities held in memory, such as RNA, guide, hashtag and protein counts read from GEO, become one store through `SparseToZarr` without a file between them. Pass a mapping of assay names to matrices of the same cells, with `feature_ids` mapping each assay to its IDs, and `feature_names`, `assay_type` and `values` mapping the assays they apply to. Each assay resolves its own dtype, values decision and count layout, and a feature ID needs to be unique only within its assay, so a gene and an antibody may both be `CD86`. `assay_name` names the assay of a single matrix and is refused beside a mapping.

```python
from cytearc.writers import SparseToZarr

SparseToZarr(
    {"RNA": rna_counts, "CRISPR": guide_counts, "ADT": protein_counts},
    "screen.zarr",
    cell_ids,
    {"RNA": gene_ids, "CRISPR": guide_ids, "ADT": antibody_ids},
).dump()
```

Import writers take their assay type from the assay name. Pass `assay_type` (or
`assay_types` on `CrToZarr`) to declare a custom-named assay as a preset such as `RNA`. A value
that is not a preset raises `ValueError`; use `Assay` for a generic assay. `DataStore(assay_types=...)`
and `add_melded_assay(assay_type=...)` apply the same rule. The presets and the persisted
`assayTypes` attribute are described in [Assay types](../developers/zarr-internals#assay-types-attribute).

Writers create a new store and replace only a store that no `DataStore` has opened. `CrToZarr`,
`MtxToZarr`, `H5adToZarr`, `SparseToZarr`, `CSVtoZarr`, `SeuratToZarr`, and `SubsetZarr` accept an
absent path, an empty directory, or an empty store, and raise `FileExistsError` for a destination
that holds any key, such as an earlier store or a `.DS_Store` file. With `overwrite=True`
(`overwrite_existing_file=True` for `SubsetZarr`) they replace a store whose root group holds no
prepared assay, no `matrixSource`, and only members that CyteArc writes (`cellData`, `matrices`,
`artifacts`, `pipeline`, assays, and workspaces of them).
A store that a `DataStore` has opened and content that CyteArc did not write, also inside its groups
and arrays, are never replaced, and `SubsetZarr` refuses a destination that overlaps a source. A
local destination inside a Zarr store, such as `s.zarr/RNA` or `s.zarr/new.zarr`, given as a path
or a local store, and a destination whose root group is an assay group raise `ValueError`.
`CrToZarr`, `MtxToZarr`, `H5adToZarr`, and `SeuratToZarr` check their destination before they
read the counts, and `SubsetZarr` when it is constructed. Each checks again as it creates the store
with Zarr mode `"w-"`, which refuses keys that appeared since the check, or with mode `"w"` for the
store that `overwrite=True` replaces. A local path is opened as it is written, also when it holds
`#`, `?`, or `;`. `subset_assay_zarr` adds one count array to an existing store and replaces
nothing: `out_grp` must not exist and must not be, contain, or lie inside `in_grp`, and its parent
group must not already record the layout of another count matrix.

`SubsetZarr`, `DataStoreMerge`, `mount_datastore`, and `repack_store` refuse a source store that
holds a pending derived assay, one that `add_grouped_assay` or `add_melded_assay` has not
published, and raise `ValueError` naming it before they write anything. Once no process is
writing it, remove it with `discard_interrupted_assay` on a `DataStore` of its workspace.

```{eval-rst}
.. autofunction:: cytearc.storage.destinations.check_destination

.. autofunction:: cytearc.storage.destinations.create_destination

.. autofunction:: cytearc.storage.destinations.refuse_pending_assays
```

```{eval-rst}
.. autoclass:: cytearc.writers.CrToZarr
    :members:
```

`MtxToZarr` is an alias of `CrToZarr` for use with `MtxReader`.

```{eval-rst}
.. autoclass:: cytearc.writers.MtxToZarr
    :members:
```

```{eval-rst}
.. autoclass:: cytearc.writers.H5adToZarr
    :members:
```

```{eval-rst}
.. autoclass:: cytearc.writers.SparseToZarr
    :members:
```

```{eval-rst}
.. autoclass:: cytearc.writers.CSVtoZarr
    :members:
```

```{eval-rst}
.. autoclass:: cytearc.writers.SubsetZarr
    :members:
```

```{eval-rst}
.. autofunction:: cytearc.writers.to_h5ad
```

```{eval-rst}
.. autofunction:: cytearc.writers.to_mtx
```

```{eval-rst}
.. autofunction:: cytearc.writers.write_airr_rearrangements
```

`cytearc.writers.airr` writes AIRR Rearrangement files one block of contigs at a time, for contigs that do not fit in one table, and names repeated contig IDs from their hashes. Both writers write each value as it is, unquoted, as the AIRR file format asks. A value that holds a tab, a newline or a carriage return raises `ValueError`, from `write_airr_rearrangements` before the file is opened and from the writer before any row of its block is written. Values that hold `@`, `#`, `'` or a double quote past their first character, which the format advises against, are written and counted, outside the Phred scores of `quality` and `quality_alignment`, which hold these characters by the format's own encoding. Values that start with a double quote are counted apart, in every field, since airr's `read_rearrangement`, scirpy's `read_airr` and pandas' default reader take such a value for an opening quote and can join or drop rows without an error. The writer counts both in its `diagnostics`, with their fields, and `write_airr_rearrangements` returns them in an {class}`~cytearc.ExportSummary` and warns of each count above 0 with a `DiagnosticWarning`.

```{eval-rst}
.. autoclass:: cytearc.writers.airr.AirrRearrangementWriter
    :members:
```

```{eval-rst}
.. autofunction:: cytearc.writers.airr.suffix_repeated_ids
```

```{eval-rst}
.. autofunction:: cytearc.writers.airr.sequence_id_hashes
```

```{eval-rst}
.. autodata:: cytearc.writers.airr.AIRR_REQUIRED_FIELDS
```

```{eval-rst}
.. autodata:: cytearc.writers.airr.AIRR_LOGICAL_FIELDS
```

```{eval-rst}
.. autofunction:: cytearc.writers.chunked_to_zarr
```

```{eval-rst}
.. autofunction:: cytearc.writers.create_zarr_dataset
```

```{eval-rst}
.. autofunction:: cytearc.writers.create_zarr_obj_array
```

```{eval-rst}
.. autofunction:: cytearc.writers.create_zarr_count_assay
```

```{eval-rst}
.. autofunction:: cytearc.writers.subset_assay_zarr
```

```{eval-rst}
.. autofunction:: cytearc.writers.write_renorm_subset_to_zarr
```

## Selection and layout behavior

{py:meth}`cytearc.datastore.datastore.DataStore.to_anndata` supports cell selection plus either `feature_names` or `feature_indexes`.
The two feature selectors are mutually exclusive.
`to_anndata` needs the optional `anndata` package and raises `ImportError` without it; install it
with `pip install 'cytearc[extra]'`. `to_h5ad` writes with h5py, which CyteArc always installs, and
needs no `anndata`, with or without a `run`.
`SubsetZarr` selects cells of one `DataStore`, the cells of a boolean `cell_key` column or those that `cell_ids` names by ID (pass one of the two), and keeps them in store order, whatever order the IDs come in. It retains every feature in each assay it writes.
It keeps the membership column `<assay>_I` of each assay it writes, for the selected cells, and
does not copy the membership column of an assay that `assays=` leaves out
([Assay membership](../developers/zarr-internals#assay-membership)).

Without a `run`, `to_h5ad` and `to_mtx` export a complete assay; `to_h5ad(..., cell_selection=ref)`
exports the cells of a cell-selection artifact instead.
For feature-selective disk export outside a pipeline run, call `to_anndata` and use AnnData's
writer.
`to_mtx` writes a feature ID, name, and type column in the features file whether or not it
compresses, `features.tsv.gz` with `compress=True` and `genes.tsv` without, so `CrDirReader`
reads an ADT export back as ADT. With `compress=True` it compresses the matrix, barcode and feature files with gzip level 6.
`to_mtx` writes each of its three files to a temporary file in the directory and moves it onto its name once all three are complete, so a failed export leaves no partial file, keeps the files that the directory held, and removes the directory if it made it; a replaced file keeps its permissions.
A Matrix Market directory holds no cell metadata, so `to_mtx` cannot say which cells an assay
measured, and a cell that it did not measure would be written as a zero row that `MtxToZarr`
reads back as a measured cell. `to_mtx` therefore raises
{py:exc}`~cytearc.metadata.membership.UnmeasuredCellsError` before it writes anything when the
assay's membership column `<assay>_I` marks a cell unmeasured ([Assay membership](../developers/zarr-internals#assay-membership)). Export
the measured cells from a subset that `SubsetZarr(..., cell_key="<assay>_I")` writes, or use
`to_h5ad` or `to_anndata` without layers, which declare the membership.

`to_h5ad` streams the matrix into the file one block of rows at a time, so it never holds the
complete matrix, and it converts a dense block to CSR a bounded step of rows at a time, which the
block's stream charges against the memory budget.
It compresses the stored values and column indices with gzip, as h5py's gzip filter does, on `nthreads` threads, or on the datastore's threads for a run, and the file is the same for any number of threads. Column indices are stored as 32-bit integers when every feature's index fits one, as SciPy and AnnData keep them, and row offsets as 64-bit integers.
It writes a temporary file in the same directory
and moves it onto the target once complete, so a failed export leaves no partial file and keeps an
earlier file of the same name; a replaced file keeps its permissions. Without a `run`, text without missing values is a string array and
both indexes are stored as `_index`. A column named `_index`, which AnnData reserves, as stores
imported before this release may hold, exports as `source_index`, and a column whose name the
export already uses, such as a `gene_short_name` beside the feature names that `to_h5ad` writes
under that name, takes the first free `<name>_2`, with a warning; the store is not changed.

A [categorical column](../developers/zarr-internals#categorical-columns), which a store keeps as codes beside its categories, exports as an AnnData categorical of those codes and categories. `to_anndata` returns a pandas `Categorical` of the codes of the exported cells or features, and `to_h5ad` writes them with AnnData's categorical encoding; both keep every category in its stored order, unused ones included, and the column's `ordered` flag, and a missing row takes code -1. The reserved entry that a store adds when the categories number exactly its rows is no category, so no export holds it. An `H5adToZarr` import of such a file stores its column as the same codes and categories, with the same labels and fingerprints. A run export reads the labels that its run froze, so its fields follow the run's own rules below.

A column of labels that keeps a source categorical's `levels` and `ordered` attributes, as H5AD and Seurat imports store them, exports as that categorical, with its category order, unused categories, and `ordered` flag. A value that the levels do not list is appended to the categories with a warning. Either kind of categorical writes the colors of its `display` attribute as `uns["<column>_colors"]` in category order.

### Cell order in exports

A shuffled store holds its cells in random order, which no file holds. `to_h5ad`, `to_mtx`, `to_anndata`, `clones.export_clones`, `clones.export_characters` and `repertoire.export_airr` therefore write the cells in the order of the file that the store imported, sorted by their `sourceRow`, unless `cell_order="stored"` asks for store order. A shuffled import exported this way gives back its file: the same `X`, `obs`, `obsm` and `var`, in the file's order, as an import in the file's order exports. A reader that dropped cells, such as `CrH5Reader` with `is_filtered=False`, gives back the cells it kept, in the file's order. A store without `sourceRow`, such as one imported before imports could shuffle, is in its file's order already and exports alike under either value. A subset, a repack and a mount keep each cell's `sourceRow`, so their exports keep the file's order with the cells they hold, and a merge writes each cell's row in the concatenation of its sources ([Merge](#merge)). The exported cells' artifacts, the `obsm` and `obs` entries and the `graph` of [Artifacts in exports](#artifacts-in-exports), and a run's frozen fields follow the same order, and a graph's connectivities and distances are permuted on both axes. Exports write no `sourceRow` column: the file is in that order, and an import of it records its own. A plain column of that name, which no import wrote, exports as any other column.

`to_anndata` and the clone exports gather the cells into the file's order in memory. `to_h5ad` and `to_mtx` read the counts in store order, the fastest, and send each row to its place in the file through temporary files on local disk, in `temp_dir`, the system's temporary directory by default. The files take about one byte per stored count, and each is deleted once its rows are written; a 1 million cell export of 1.7 billion counts wrote 1.8 GB of them beside a 4.3 GB file, so the export needs no disk beyond its file. On 8 CPUs, sending its rows through the files made that export take 148 seconds against 130 seconds in store order, 14% longer: the rows are converted and sent to their buckets while they stream, and compressed into the file on every thread once they come back, which an export in store order does while it reads. The export refuses before it writes anything when the memory budget cannot hold 25 bytes for each exported cell beside one step of converted rows, or the reading back of a row of every feature; `cell_order="stored"` needs neither. Before the first row is written to the temporary files, the export counts the values that it writes and checks the free disk there against a quarter more than they take at the bytes per value of the first rows, and 33 bytes for each cell: its place and length in the files and their record of it. The values are counted from the summaries that the store keeps of each cell. The values of a pipeline run, and counts that can be negative in a store written before the summaries counted them, take one more read of the values, which makes the export about an eighth longer. A failed export removes its temporary files, and neither `to_h5ad` nor `to_mtx` leaves a partial file. `repertoire.export_airr` renders its rows in store order and sends them to their places through the same kind of temporary files, in its own `temp_dir`, which hold the rows uncompressed, about the size of the file without gzip, while it holds a few of its blocks of rows ([Export AIRR Rearrangement files](repertoire.html#export-airr-rearrangement-files)).

Exported raw counts take the dtype that `dtype` names. Without it they keep the stored dtype,
except that `uint8` and `uint16` counts become `float32`: arithmetic on narrow unsigned integers
wraps silently, as `X * 300` does in `uint16`, and `numpy.log1p` of `uint8` returns `float16`,
while `float32` holds every such count exactly and is the dtype that Scanpy's readers return. A
count that an explicit dtype cannot hold raises `OverflowError`.

Nullable metadata columns keep a stored placeholder in each row that their linked missing mask flags. `to_anndata` and `to_h5ad` export those rows as missing values with or without `run`: numeric columns become float64 with `NaN`, boolean columns become nullable booleans, and other columns hold a missing value, which H5AD files store as a missing category. A column of dates or durations keeps its missing values as NaT, without a mask. `to_anndata` keeps such a column as pandas dates or durations, whose NaT pandas reads as missing, and `to_h5ad`, since AnnData stores no dates or durations, writes each value as the text that NumPy writes for it and each NaT as a missing category.

### Artifacts in exports

`to_anndata` and `to_h5ad`, with or without a `run`, export artifacts beside the cells:

```python
adata = ds.to_anndata(
    cell_selection=cells,
    obsm={"X_pca": pca, "X_umap": umap},
    obs={"leiden": leiden, "s_score": (cell_cycle, "s_score")},
    graph=graph,
)
cytearc.to_h5ad(ds.RNA, "analysis.h5ad", cell_selection=cells, obsm={"X_pca": pca})
```

`obsm` takes two-dimensional per-cell arrays, such as a `reduction`, a `batch_correction`,
`imported_coordinates`, or an `embedding`. The entry named `X_pca` also writes the loadings of a
PCA as `varm["PCs"]`, with a row per exported feature and zeros for features that the PCA did not
use, as Scanpy stores them; imported coordinates with a `stdev` add `uns["pca"]["variance"]`.
`obs` takes one-dimensional per-cell arrays: labels, such as a clustering, become categoricals of
text labels in natural order, or of the categories and colors that imported labels keep, and
scores stay numbers. A pair `(ref, name)` exports another per-cell array of an artifact. Every
artifact must hold every exported cell; `ValueError` names the remedy otherwise, which is to export
the cells of its cell selection with `cell_selection=`.

`graph`, a `connectivity_map` or `integrated_graph` built over exactly the exported cells, becomes
`obsp["connectivities"]`, the fuzzy union `W + W.T - W * W.T` of its directed weights, which
CyteArc's UMAP reads and Scanpy expects to be symmetric, and, for a connectivity map,
`obsp["distances"]`, its KNN distances with `k` entries per cell. `uns["neighbors"]` follows
Scanpy's layout: `connectivities_key`, `distances_key`, and `params` with `n_neighbors` (`k + 1`,
because Scanpy counts each cell among its own neighbors), `method`, `metric`, and `use_rep` when
the graph's coordinates are also exported in `obsm`. Exporting a graph holds about 96 bytes per
stored edge, which is checked against the memory budget. `uns["cytearc"]["artifacts"]` records the
reference of every exported artifact by element, such as `uns["cytearc"]["artifacts"]["obsm"]["X_pca"]`.

The two meanings of `matrix="normed"` differ. Without a `run`, `to_anndata(matrix="normed")`
exports the assay's `normed` values of the selected cells and features: for RNA, counts scaled by
each cell's library size over all of its features to 1,000, without a log transform. A run export
with `matrix="normed"` exports the run's stored `normalized` artifact over the run's selected
features only, which are then the only features: for an RNA run, log1p of counts scaled over its
highly variable genes, as described below.

Without `run`, `to_anndata` and `to_h5ad` export the membership column `<assay>_I` of the
exported assay as an ordinary `obs` column and declare it in `uns["cytearc"]["assayMembership"]`,
for example `{"RNA": "RNA_I"}`, so `H5adToZarr` restores it as the membership of an imported
assay of that name and a merged store survives export, import, and a second merge. The membership
columns of other assays, including the assays of `to_anndata` `layers`, describe assays that the
file does not hold and are not exported, as a merge or subset that leaves an assay out does not
copy its membership column; an import would otherwise keep them as ordinary metadata, which a
later merge with `prepend_text=None` that includes those assays would refuse. A run's frozen fields
declare no membership. Because a layer of another assay cannot declare its membership, every
exported cell must be one that the layer's assay measured: `to_anndata` with such a layer, with or
without `run`, raises `UnmeasuredCellsError` before it reads any value, and a `cell_key` of the
cells that the layer's assay measured exports them. A layer of the exported assay is declared with
it.

Pass a completed run to write its frozen cells, feature universe, and result fields directly:

```python
cytearc.to_h5ad(ds.RNA, "analysis.h5ad", run=run)
cytearc.to_h5ad(ds.RNA, "analysis_normalized.h5ad", run=run, matrix="normed")
```

The assay must be the run's assay, `run.assay`, as the exact assay object owned by the datastore that opened the run. A run export to a file holds exactly what {py:meth}`~cytearc.datastore.datastore.DataStore.to_anndata` returns for the same `run` and `matrix`, because one resolution of the run's rows, columns, and values serves both: the run's cells, its frozen cell fields in `obs` with the consecutive UMAP fields in `obsm["X_umap"]`, the PCA of an RNA or ADT run in `obsm["X_pca"]` with the loadings in `varm["PCs"]` and its Harmony correction, if any, in `obsm["X_pca_harmony"]`, the LSI of an ATAC run in `obsm["X_lsi"]` and its Harmony correction, if any, in `obsm["X_lsi_harmony"]`, and its frozen feature fields in `var`. `to_anndata` holds that object in memory; `to_h5ad` streams it into the file. The run's plan decides which fields are categoricals. Label fields, those with a categorical display (`clusters`, `paris`, `cell_cycle_phase`, and the `leiden_<resolution>` fields of runs of earlier releases), are categoricals whose categories are their labels as text in natural order, with the run's display colors as `uns["<field>_colors"]`, so that categorical plots and `rank_genes_groups(adata, "clusters")` use them without conversion. A frozen `snapshot_columns` field whose run records the column's order and colors, those of a column with a stored display or stored as ordered ([Frozen fields](pipeline.html#frozen-fields)), is a categorical of those categories in that order, unused ones included, with those colors as `uns["<field>_colors"]`, as run plots draw it; the run records no `ordered` flag, so the categorical is unordered, and runs of CyteArc 1.3.0 and earlier, which record no order, export the column as other text. With the default raw counts in `X`, run `sc.pp.normalize_total` and `sc.pp.log1p` before `rank_genes_groups`, which expects log-normalized values. Other text that repeats or has missing values is a categorical whose categories are in natural order (`d2` before `d10`, with a superscript or circled digit kept as text), and text missing in every row is a categorical without categories. `to_anndata` returns those fields as pandas categoricals with exactly those categories, and the file stores the same categories and codes, so the object, the file, and a file that `AnnData.write_h5ad` writes from the object agree whatever the AnnData version. Other text is a string array, and the indexes are named `ids` and `gene_ids`. The export stores `X` compressed, stores distinct text as a string array, and leaves out empty `layers`, `obsp`, `uns`, `varm`, and `varp` groups. `embeddings_cols`, feature-count recalculation, a cell selection, and a writer-specific thread override apply only to ordinary assay export and are rejected when `run` is supplied; `obsm`, `obs`, and `graph` add artifacts over the run's cells, such as `graph=run["connectivity_map"]`.

With `matrix="raw"`, the default, `X` holds the raw counts of the run's cells over its feature universe. With `matrix="normed"`, `X` is the run's `normalized` artifact: the float32 values that {py:meth}`~cytearc.datastore.namespaces.FeaturesAccessor.normalize` stored for the run, over the run's selected features in stored feature order: the highly variable genes of an RNA run, the prevalent peaks of an ATAC run, or the panel of an ADT run. `var` then holds the frozen fields of those features only, and `to_anndata` `layers` align to them. The values are read in the artifact's stored row bands and never converted to float64. The export checks that the store's dataset fingerprint still matches the artifact and raises `ValueError` when the run has no normalized output, or when the artifact's cell selection is not the run's cell selection or its feature selection is not the run's selected features. A multimodal run has no normalized output and exports with `matrix="raw"`: `X` holds the raw counts of `run.assay`, its first source run's assay, beside the run's joint fields, and `to_h5ad` takes that assay as its `assay`. Without a `run`, `to_anndata(matrix="normed")` normalizes the selected cells and features with the assay's `normed`, and refuses a feature that the input of an exported cell of a merged store did not measure; `to_h5ad` rejects `matrix="normed"`.

`H5adToZarr.dump()` returns an `H5adImportResult` containing the written assays, analysis assay,
all-cell selection, and imported embedding and clustering refs. Set `analysis_assay` when a
multi-assay import selects analytical values. Use `DataStore.artifacts.load(ref)` for payload access
or pass the exact ref to a consumer. Import does not flatten these results into metadata columns.

Ordinary `to_h5ad` export writes a complete assay and live metadata. Run-aware export reads only
the completed run's frozen selections and fields, and for normalized values its `normalized`
artifact, so export does not require physical result columns.

`CrToZarr`, `MtxToZarr`, `H5adToZarr`, `SparseToZarr`, and `SeuratToZarr` select source batch
rows automatically when `batch_size` is omitted, starting from the smallest destination
row-shard height, which the fitted count layout admits. An explicit positive `batch_size` is
capped at that height.

## Merge

Use `DataStoreMerge` to merge DataStores.
Pass `assays=["RNA"]` when only one assay type is needed.
Features are matched by exact feature ID by default. Gene symbols are display labels and do not
merge distinct IDs; suffixes such as `_1` are preserved. An RNA or ATAC assay present in multiple inputs
raises an error if none of its IDs overlap, since the inputs then usually name the same genes differently. Pass `require_overlap=False` to merge such inputs, for example datasets of two species. Panels of antibodies, hashtags or CRISPR guides merge also when they share no feature.
Each merged assay holds the union of its inputs' features by default, `features="union"`, and the cells of an input that lacks a feature get zero counts of it, which an analysis that does not read the record of what each input measured, below, reads as measured. Planning logs a warning for each assay whose inputs measured different features, such as two antibody panels: it gives the number of features that each input lacks and names up to five of them. `features="intersection"` keeps only the features that every input holding the assay measured. The plan reports the share of the assay's features that every input measured as `featureOverlapFraction`, 1 for an intersection. An input whose assay holds no features lacks every feature: the warning names it, and the share is 0, while an assay of no features in any input reports 1. An input without the assay is left out of the warning, the share and the intersection, since its cells are marked as not measured. An intersection that keeps no feature of an assay that has some is refused before anything is written, and one that keeps fewer than a tenth of the inputs' features logs a warning with both counts and how many it would keep without each input, so an input that shares few features stands out. `create_composite` takes the same `features` and gives the same warnings, and a union composite reads zero counts for the features that a source lacks; its warning also names `features="intersection"`, or says that it would keep none.

When the inputs measured different features, the merged feature table records which features each input measured: a Boolean column `measured_in_<name>` for each input that holds the assay, true for the features that it measured, as a composite's feature table does too. Read them as any feature column, for example `ds.ADT.feats.to_pandas_dataframe(["names", "measured_in_ctrl", "measured_in_stim"])` for inputs named `ctrl` and `stim`. The column of an input whose name holds `/` or `\` takes `_` in their place, and each column keeps its input's name in its `source` attribute; inputs whose columns would differ only in case, such as `Ctrl` and `ctrl`, are refused before anything is written, since a file system that ignores case stores the two as one. Beside them, the merge writes each cell's input in a categorical cell column of the input names, `dataset` unless `source_column` names another, which each record column names in its `sourceColumn` attribute and through which analyses find which features a cell's input measured; while a record names the column, it cannot be overwritten or dropped. Subsets, repacks, mounts and H5AD exports keep both, and an H5AD export declares the cell column in `uns["cytearc"]["cellSources"]`, so an import restores it with the record. The ADT recipe ({doc}`pipeline`) leaves the antibodies that some input of the run's cells did not measure out of its panel and its markers, plots show a feature as missing in the cells of an input that did not measure it ({doc}`plotting`), and marker search ranks only the features that the input of every selected cell measured; normalization and normalized exports refuse such a feature, feature selection, gene-set, cell-cycle and chromVAR scores, feature percentages, regulatory networks, grouped assays and bulk profiles leave it out, and mapping projects each cell of a merged query on the reference features that its own input measured ({doc}`datastore`). An input that a merge or a composite wrote with such a record, such as `inner` merged from `left` and `right`, is recorded by its own inputs: `inner__left` and `inner__right`, which start the IDs of their cells, become inputs of the merge, each with its own column in each assay that it holds, such as `measured_in_inner__left`, and each cell keeps its own input in the cell column of inputs, so a run of one study's cells keeps that study's antibodies however often its store is merged again. The merged input's own columns are not copied. A merged store without a record, whose inputs measured the same features, is recorded as one input. An input column of the same name as one of these columns is left out with a warning. A store merged by an earlier release has no such columns, and every input counts as having measured every feature. An earlier release that merges a store holding the columns copies them as ordinary columns, with missing values for the features of its other inputs; a read of the record then names the column and the call that drops it, such as `ds.ADT.feats.drop("measured_in_ctrl")`.
When inputs use different identifier conventions for the same genes, for example Ensembl IDs in
one input and gene symbols in another, pass `feature_key="names"` to match features by name.
The merged feature IDs are then the names, and features that share a name within one input are
summed.
Feature annotation columns are merged when the inputs agree. A column whose values differ for a shared feature, such as per-dataset highly variable gene flags, is left out with a warning. The same applies when features that share a name within one input disagree. A NaN or NaT is a missing value, which agrees with any annotation, also where another input holds the column as text. Dates, and durations, of different units take the finest of the units, as cell columns do.

(merged_cell_order)=

A merge and a composite interleave the cells of their sources at random, and each source gives its cells in the order that it stores them, from a random first cell on and then from its first stored cell up to that one. Pair per-cell values with their cells by cell ID, `{name}__{cell_id}`, or by `sourceRow`, each cell's row in the concatenation of its sources, and never by position. The sources' cells take turns in the order that the import shuffle with `seed` gives their concatenation, and `seed` draws each source's first cell too, so every contiguous slice of the merged rows holds each source's cells in proportion to the cells that it gives. When the sources list their cells in random orders of different seeds, as their `cellOrder` records state, the merged order is uniformly random: every contiguous slice is a random sample of the merged cells, and the merged cell table records the shuffle in its `cellOrder` attribute, with the seed of the interleaving. The rule compares only the seeds that the merge's own sources record, and a merged source records the seed of its own interleave, so a merge of merges does not look at the import seeds beneath them. Sources that an import shuffled with one seed, as default imports share `shuffle_seed=0`, list each file row at about the same place; the random first cells set them apart, so their merge is close to uniform, and it records no shuffle. Close is not exact: two sources of 50 cells that share a seed list their file rows in one order, which the first cells only shift against each other, and over 3,000 such merges the count of a group in the first 20 merged cells departs from the hypergeometric law of a random sample (chi-square p = 7e-6). A source in its file's order keeps that order from its first cell, so the cells that a slice takes from it come from one stretch of its file, and the merged store records no shuffle. A contiguous slice of a composite reads about one stored shard of every source, since its cells come from every source, so slices of a composite of many sources read more than slices of a merged store, which holds its cells itself. `seed` is an integer from 0 to 2**64 - 1, 42 by default, and one seed gives one order on every platform; `seed=None` draws a new order for each merge. `create_composite` takes no seed and orders the cells that `rows` selects by the same rule with the merge's default seed, 42, so a composite of every cell of its sources lists them as a merge of the same sources does. `rows` selects cells and doesn't order them: `rows={"a": [12, 0, 7, 4]}` gives the composite that `rows={"a": [0, 4, 7, 12]}` gives. A source whose `rows` entry is empty contributes no cells, but its features still count toward the union or intersection that `features` asks for. For example, to attach `scores`, one value for each cell of `sources["a"]` in its store order, to `joint = create_composite(sources, ...)`:

```python
# Key the scores by the IDs that the cells of source a take in the composite.
ids = sources["a"].cells.fetch_all("ids")
keyed = pd.Series(scores, index=[f"a__{cell}" for cell in ids])

# Line the scores up with the composite's cells; the cells of other sources get NaN.
joint.cells.insert("score", keyed.reindex(joint.cells.fetch_all("ids")))
```

Each merged cell gets the int64 column `sourceRow`: its row in the concatenation of the sources, in the order that the merge receives them, each source's cells in the order that an export of the source writes them. A cell's `sourceRow` is the number of cells that the sources before its own hold, plus its rank in its source's `sourceRow`, or in its source's store order when the source holds none, so an export of the merged store in [file order](#cell-order-in-exports) writes the exports of its sources one after the other. A source column named `sourceRow` that no import wrote is replaced with a warning, and `source_column` cannot be `sourceRow`. `create_composite` writes `sourceRow` alike over the cells that `rows` selects, and neither copies a source's `sourceRow` as an ordinary column such as `orig_sourceRow`.
Merged cell IDs are `{name}__{cell_id}`, so source names cannot contain `__`. Cell metadata columns keep their attributes when the inputs agree, and any other differing attribute is dropped with a warning, except a column's categories. A column that a source stores as a categorical, or with the `levels` or categorical `display` that an import keeps, keeps the categories of the first source that records them, in their order, followed in natural order by the other categories that sources record and the labels of the merged cells, as plots draw the labels that a stored order leaves out; `create_composite` takes the labels of the cells that `rows` selects. Categories and labels are compared as the merged column stores them, so where one source holds a column as text and another as integers, the merged column stores text, and the integer `1` and the text `"1"` are one category. A source that holds the column as floats or dates holds NaN or NaT where a value is missing, and each is a missing row of the merged text column, which its missing mask flags, never a label or category. A column that the sources hold as dates, or as durations, at different units, such as `datetime64[s]` beside `datetime64[ns]`, takes the finest of the units, as NumPy promotes them, and keeps each NaT, which readers take as missing. A value that the finest unit cannot hold exactly, such as the year 1500 in nanoseconds, or a month between the weeks that months beside weeks take, is refused before the merge writes anything, with an error that names the source's column and the source, as are durations in months or years beside durations of fixed length, which no unit holds both of. A merged `display` takes each category's label and color from the first display that lists it, keeps the color of a later display only when no earlier category has that color, and gives every other category the color that plots generate for its place in the order, or beyond the 102 colors of CyteArc's palettes the hue that an import gives it, so the display colors every label of the column. The categories stay ordered only when every source stores them ordered in that order. A column of more than 10,000 categories, or of a type that holds no categories, such as dates, keeps its labels alone, as an import keeps a categorical of that many.
Each merged assay keeps the type that its sources declare in `assayTypes`, such as `HTO` or
`GeneActivity`, rather than the preset of its assay class, so a merged HTO assay can be
demultiplexed. Sources that declare different types for one assay are rejected before anything is
written; reopen the source whose declaration is wrong with `zarr_mode="r+"` and a matching
`assay_types`.
A merged RNA assay keeps the size factor that its sources normalize with, each session's `sf` or, where a session sets none, the factor that the source stores ([Library-size normalization](../developers/zarr-internals#library-size-normalization)), and sources of different size factors are rejected before anything is written; set one on each source, such as `ds.RNA.sf = 1000`, and merge again. `create_composite` keeps and checks it alike.
RNA assays write both `counts` and a gene-major `countsT` copy, which roughly doubles stored counts for those assays.
Non-RNA assays never write `countsT`.
Every merged assay gets the membership column `<assay>_I` described in [Assay membership](../developers/zarr-internals#assay-membership). A
merged cell keeps its source's membership: False when the source lacks the assay, True when the
source measured every cell with it, and the source's own value when the source records partial
membership. A source's membership column is not merged again as an ordinary column such as
`orig_<assay>_I`, and the membership column of a source assay that `assays=` leaves out is not
merged at all, so a merge with `assays=["RNA"]` writes no `ADT_I` or `orig_ADT_I` that a later
merge including ADT would trip over. Planning rejects a malformed source membership column, an
ordinary column whose merged name equals a membership column, and a source whose cells outside an
assay have counts of it. A source column named
`<assay>_I` for a merged assay that lacks the membership attributes raises `Cell column
'<assay>_I' is reserved for the membership of assay ...`. Import the file again, which
restores a declared membership and otherwise skips the column with a warning, or drop the plain
column from the source with `source.cells.drop("<assay>_I")`, after which the source counts every
cell of the assay as measured. `MetaData` writes no membership column itself: `insert`,
`update_key`, and `reset_key` refuse `<assay>_I` for any assay of the store, and `drop` refuses one
that carries the membership role ([Assay membership](../developers/zarr-internals#assay-membership)).
The destination must be empty or hold a merge written by `DataStoreMerge`. A destination that
aliases, contains, or lies inside a source store, or that already holds other content, is refused.
`overwrite=True` replaces only a merge-owned destination whose assays have not been prepared by
opening it as a `DataStore`, and it clears the recorded default assay.
Interrupted merges resume at whole-component boundaries (`cellData`, each assay `counts`, and each RNA `countsT`) rather than mid-matrix.
A resume requires the same configuration, the same source counts, assay types, and membership; a
completed `countsT` whose layout differs from the plan is not rewritten in place. The manifest
must record `assayTypes` and `sourceMembership`; without those fields, restart with
`overwrite=True`. Completed counts keep the layout persisted
with them, so a resume under another `mem_budget` reuses them, while counts that a resume rewrites
get a layout fitted to its budget.

```{eval-rst}
.. autoclass:: cytearc.merge.DataStoreMerge
    :members:

.. autoclass:: cytearc.merge.MergePlan
    :members:

.. autoclass:: cytearc.merge.AssayMergePlan
    :members:

.. autoclass:: cytearc.merge.MergeResult
    :members:

.. autoclass:: cytearc.merge.ComponentResult
    :members:
```
