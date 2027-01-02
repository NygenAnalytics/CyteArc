---
description: Understand CyteArc package boundaries, dependency direction, and where storage, computation, orchestration, and plotting code belong.
---

(architecture)=
# Architecture

CyteArc uses concrete domain packages and a one-way module-load dependency structure.
The public API is exposed through package facades, while reusable computation and storage mechanics live in focused implementation modules.

## Dependency direction

Module-load dependencies point toward the earlier layers in this list:

1. Foundation: `storage`, `matrix`, and `utils`
2. Data model: `metadata`, `assay`, and `graph`
3. Domain algorithms: `neighbors`, `embeddings`, `clustering`, `trajectory`, `metrics`, `features`, `quality_control`, `mapping`, `regulons`, `perturbation`, `clones`, `repertoire`, and `variants`
4. Import and export: `readers`, `writers`, and `merge`
5. Orchestration: `datastore` and `datastore._operations`
6. Presentation: `plotting`

### Root facade

The root `cytearc` package is a public import facade.
It does not form another runtime layer and must not eagerly import the implementation graph.
Only modules listed by that facade are available as lazy root attributes.
Presentation and lower-level algorithm packages such as `plotting`, `clustering`, `neighbors`, and `trajectory` require explicit imports.
This keeps the root surface small and avoids loading optional presentation code.

### Plotting and local imports

`plotting` does not import `datastore`.
Unified plotting consumes a narrow datastore adapter instead of resolving projection paths.
Existing heatmap functions still read Zarr-backed values from their duck-typed `store` and `assay` inputs.
Removing that remaining storage coupling is deferred.

Function-local imports may cross toward presentation when a public method explicitly requests a plot.
Examples include RNA feature selection and datastore quality-control helpers.
These calls do not create module-load cycles.

## Package responsibilities

### Foundation

- `storage/` owns stores, layouts, schemas, arrays, sharding, copying, resource budgets, storage
  profiles, materialization, ANN persistence, selection snapshots, run/stage records, Zarr runtime
  guards, and artifact lineage reports.
  It also owns the operation revision registry (`storage/operation_revisions.py`, see [](operation_revisions.md)), the finite-value contract of artifact arrays (`storage/finite_values.py`), and the writer destination contract (`storage/destinations.py`).
  `storage/diagnostics.py` owns the diagnostics that an artifact saves about its computation, such as the barcodes of a file that match no cell of the store: one flat `diagnostics` attribute of camelCase keys, whose values are integers, finite floats, text, null for a number not measured, or, under a key that ends in `Examples`, up to five texts. Each operation declares its keys in the `diagnostics` class variable of its `OperationArguments`, with the `call` that computes its artifact, and shared pieces contribute theirs: the barcode join `JOIN_DIAGNOSTICS`, the clone writer `CLONE_DIAGNOSTICS` and the grouping `GROUPING_DIAGNOSTICS`, all in `metadata/arguments.py`. `write_cell_data_artifact` and `write_clones` take `diagnostics=`, and every writer checks them with `planned_diagnostics`, which refuses other keys before anything is written; planning reuses only an artifact that holds them, and `ArtifactStatus.diagnostics`, which `ds.artifacts.inspect(ref)` and `require_complete_artifact` read, refuses an artifact whose keys differ or that holds none, naming the call that computes it anew. An artifact of an earlier operation revision reads a diagnostic that a later revision added as None ({ref}`diagnostics_added_after_a_release`). An operation that declares none, such as a Paris cut with its own list under the attribute, reads none. Operations derive their warnings from saved diagnostics with `DiagnosticRule` and `warn_diagnostics`, after they compute or reuse the artifact, so a reused artifact warns as a computed one does; readers never warn. Diagnostics never enter an artifact's identity.
  `storage/layout.py` holds `column_chunk_rows`, by which every writer of a cell table chunks a new column, a saved phylogeny its node names and a saved feature analysis the names and IDs of its features, through `storage/copy.copy_metadata_array`; the writers that cell and feature tables share take their chunk rows from their caller ({ref}`cell column chunks <cell_column_chunks>`).
  `storage/cell_order.py` owns the cell order of imports that shuffle cells ({ref}`cell order <cell_order>`): the name `sourceRow` of the column that holds each cell's row in the imported file, the permutation `shuffled_order`, built on `utils.digest.mix64_array`, and its inverse `destination_rows`, which imports and the reorder of an export share; what drawing them holds at its peak, `SHUFFLE_BYTES_PER_CELL`, which every import writer checks with `check_shuffle_fits` beside what it holds before it shuffles, and a merge's row plan charges too; the cell table's `cellOrder` record, with its reader and `copy_cell_order`, which subsets, mounts and repacks use; and the order of an export: `exported_cell_order`, which every export's `cell_order` argument reaches, `source_order_rows`, which sorts a selection's rows into the file's order, and `source_order_ranks`, from which a merge writes its own `sourceRow`. `storage/identity.protect_metadata_column` refuses every change to `sourceRow`.
  `storage/categorical.py` owns the categorical layout of a metadata column, codes beside their linked `__cytearc_categories__<name>` array ({ref}`categorical columns <categorical_columns>`): the codes' dtype, the reserved entry that keeps a categories array's length off its table's row count, the strict reader of the link, and `CategoricalColumn`, which reads such a column as its labels, the reserved entry left out. `storage/identity.replace_metadata_column` writes and restores both layouts, in an import writer's storage profile when it passes one, `clear_column` removes the categories with the codes, `storage/copy` copies codes and categories together, and run snapshots decode the labels.
  `storage/content_stamps.py` reuses a value computed from a stored array, such as the
  fingerprint of the ordered row IDs that every selection check compares, while a stamp of the
  array's metadata document and stored chunk bytes is unchanged; any change to those bytes
  computes the value again.
  `storage/virtual_arrays.py` is the one seam for arrays that a store computes, such as composite counts: a `VirtualArrayStore` hands out a `VirtualArrayReader` for such an array. Count selections are read through `read_selection`, and `storage.feature_stream` hands a virtual array's feature streams to its reader, so no other module checks for a virtual array. `read_selection` runs a read through `run_array_read`, the store check that composite creation's count pass also uses: on an event loop of its own in the calling thread, through `storage/async_execution.run_read`, when every store the read touches is known to work on any loop: Zarr's local and memory stores, obstore's `ObjectStore`, and an fsspec store over Zarr's wrapper of a synchronous file system, such as `HfReadStore`; a virtual array's store names the stores its reads touch through `VirtualArrayStore.stores_read`. The readers of a block stream then copy their chunks at once instead of in turn on Zarr's one loop thread; store calls and decodes still run on Zarr's codec pool, which each loop borrows, and a loop closes only after every task its read started has ended; an interruption while those tasks run, such as a second Ctrl-C, cancels them and waits for them to stop before it is raised, a further one leaves that wait, and `run_read` still waits for the calls that the read handed to Zarr's codec pool, which only another interruption leaves. Any other read, such as one through a native asynchronous fsspec file system whose session is bound to the loop it first ran on, runs on Zarr's loop, through `run_on_zarr_loop`, as `tests/test_count_read_loops.py` checks. Closing a block stream stops its running reads instead of waiting for them to finish: `storage/parallel.py` gives each stream a `ReadStop`, set in a context variable while its reads run, which cancels each read's task on the loop that runs it and stops a read before the next operation of its block, since an operation that runs cannot be interrupted. The stream still returns from `close()` only after its reads have ended, and drops the `ReadStopped` they raise. A shared cache fill or listing that a stopped read started still runs to its end for the reads that wait for it, and a read on its own loop also waits for the store calls and decodes it handed to Zarr's codec pool, which `_LentPool` tracks. A read through Zarr's loop shares that pool with every other such read, so a call it had started can end just after `close()` returns. A read whose task anything but its stream's stop cancels raises `asyncio.CancelledError` on either loop, although Zarr's `sync` reports it as `concurrent.futures.CancelledError`, and an error that a read raises itself keeps its class. `tests/test_stream_stop.py` checks each of these. A read that fails frees its output and the shards it decoded as its error leaves the runner: `run_read` and `run_on_zarr_loop` clear the finished frames of the error's traceback, of its causes and contexts, and of the errors of a group, through `release_exception_frames`, which the composite source cache's shared fills also use, and drop the read's task once the read ends. Reference counting then frees what those frames held, without waiting for Python's cycle collector and even while a caller or IPython still holds the error, whose traceback keeps its lines; a stopped read frees its output the same way, while its `ReadStopped` is held and once it is dropped, as `tests/test_count_read_loops.py` checks. `AsyncStorageRunner.run` clears the frames of a failed operation's error the same way, on its own loop and on the helper thread that runs it inside a running loop, and so does `write_dense_in_shard_rows` for each band it reads and writes, which covers the copies, repacks, subsets, normalization and materialization that write dense row bands.
  `storage/async_execution.py` decides which threads of Zarr's codec pool each read and write decodes and encodes on: those of a `zarr_decoding_threads` context, such as a pipeline stage's or a memory ledger's, else the fewest that DataStores and writers registered for the store with `register_store_threads`, which its codec pipeline `StoreThreadsCodecPipeline` applies, else the host's, as [](zarr_internals.md) describes under "Memory controls".
- `matrix/` owns the lazy blockwise matrix abstraction used over NumPy and Zarr arrays.
  Its arithmetic, indexing, and reduction behavior keeps it separate from low-level storage mechanics.
  An assay's `ChunkedArray` over `counts` carries the validated `countsT`. Streams that allow it,
  such as feature value reads, take the selected rows from `countsT` through
  `storage/feature_major_rows.py` when that touches fewer chunk bytes, and the matrix's operations
  transform them exactly as rows of `counts`, so a normalization has one implementation.
- `utils/` owns generic array, argument validation, compute, logging, process, and progress helpers.
  `utils/files.py` opens every plain or gzip-compressed file that readers and domain packages read, deciding by the file's first bytes, never its name, and reading text as UTF-8 without a byte-order mark at its start. `utils/delimited.py` reads delimited tables through it, counting each row's fields and naming a malformed row by its line, for the readers and for domain packages, such as the cisTarget motif annotations of `regulons/`, which may not import `readers/`.
  The process-tree RSS sampler of pipeline stages finds a process's descendants through the
  `/proc/<pid>/task/<tid>/children` lists, and reads the parent of every process only where the
  kernel has no such lists.
  It also owns streamed column moments (`utils/moments.py`) and the one warning helper (`utils/warnings.py`), which points each warning at the caller's code and issues the `DiagnosticWarning` that an operation derives from a saved diagnostic, a `UserWarning` that names the operation, the diagnostic and its value.
  `utils/errors.py` holds `raise_collected_errors`, which raises the errors that a cleanup collected, behind the error that ended the work, and empties its list before the error leaves. A frame that kept an error raised in it would form a reference cycle with the error's traceback, which keeps the frame's data until Python's cycle collector runs, so the block streams of `storage/parallel.py` and `utils/progress.py`'s `iter_progress` catch the ending error with `except ... as` and end through this helper: a stream that stops frees its blocks at once, as `tests/test_parallel.py` checks.
  `utils/cache.py` holds `cache_directory`, the one cache root, `$XDG_CACHE_HOME/cytearc/<name>` or `~/.cache/cytearc/<name>`, that the gene references of `features/gene_reference.py` and the networks of `datasets.py` share.
  `utils/digest.py` holds the digests that identify the files an import reads, `file_sha256`, `directory_sha256` and `path_sha256`, which readers and operations share, and SplitMix64's finalizer, `mix64` and `mix64_array`, through which every counter-based random stream and the set hashes of clone calling mix, as `tests/test_digests.py` checks.
  Every public flag goes through `utils/arguments.bool_argument`, or `optional_bool_argument` for one that also takes None, first in its function: Python and NumPy booleans pass as Python booleans, and integers and text are refused, as `tests/test_flag_arguments.py` checks for each flag that a public signature names. The clone stack's modules quote values through `quoted_value`, which cuts a value to 80 characters around `...`, keeping its start and its end, as `tests/test_error_messages.py` checks for every `!r` and `repr()` outside a `__repr__`.
  Native thread counts change through two helpers, as `tests/test_compute_thread_limits.py` checks: `utils/compute.process_thread_limit` for BLAS, OpenMP and the other runtimes that threadpoolctl knows, with `user_api="blas"` for BLAS alone, and `utils/numba.numba_threads` for Numba's count of the calling thread. Streams and the storage runner set no BLAS or OpenMP limit, which would apply to the whole process beside their consumers; work that runs BLAS or OpenMP holds its own.
  `utils/numba.py` defines `njit`, which compiles every CyteArc kernel, and gives third-party Numba kernels compiled without a cache, such as umap-learn's, an on-disk cache once per process and before their first use. Each cache it gives a kernel keeps its own files for each set of compile options and is tied to the source of the package that defines the kernel: for CyteArc's kernels, the release part of CyteArc's version, such as `1.3.1` of `1.3.1.dev35+g1eadbb736`, and a digest of every module that uses `njit`; for a third-party kernel, a digest of every Python file of its package. A kernel then compiles again when a kernel it calls or a constant it reads changes in another file, which Numba's own cache misses. It also compiles again after a new release, but not after a commit that changes no module that uses `njit`. Constants that kernels read belong in modules that use `njit`, as `tests/test_numba_dispatcher_cache.py` checks. A process digests a package's files once, when the first of the package's kernels gets a cache. Once one of those files changes, as with an edit followed by a module reload, the modules that the process imported before and after the change may hold different sources, so from then on the package's kernels compile in that process without loading or saving cache entries: each load first compares the modification time and size of every file digested, and each save also digests them again. An index file that cannot be read counts as empty, so the next save rewrites it. `import_umap` imports umap-learn so that the kernels its import compiles, most of them pynndescent's, get that cache too. A lock on each cache directory, which every process shares, keeps those caches' saves atomic, so processes that import at once compile each kernel once. On Windows, which has no `flock`, the lock is the first byte of the same file, locked with `msvcrt`, which has no shared locks, so every block holds it alone; there too the system releases the lock of a process that ends. Tests take this path on macOS and Linux with a stand-in for `msvcrt` backed by `flock`.
  `utils/memory_budget.py` holds `MemoryLedger`, which an operation charges with what each step will keep or hold for a moment before the step allocates: the arrays and blocks that grow with its data, and `READ_ALLOWANCE_BYTES` for each read of stored arrays in flight, which `ArrayGeometry.heldDecodeBytes` charges, but not the runtime's other objects, buffers or temporaries; its refusal, `MemoryBudgetError` with `needed_bytes`, `budget_bytes` and `item`, which every memory refusal outside the modules of the clone stack raises, as `tests/test_memory_refusals.py` checks, and whose message closes naming `suggested_budget_bytes`, the budget of `suggested_budget`, a quarter more than `needed_bytes` rounded up to a whole MiB; `admitted_need`, for a step whose need grows with its budget by more than that quarter, which checks the step at the budget that its refusal would name and names the need at which it passes; `refusal_words`, for a step that restates an inner step's refusal in terms of its own budget; and the builder of that refusal, `memory_refusal`, for a step that has no message of its own; and the shared per-item costs of Python strings, fixed-width text, object arrays, sorts, pandas' hash tables, factorizations and index lookups, each of which bounds what its items hold at any size, with `held_array_bytes`, the bytes of an array that a reader keeps with the objects of an object array, each object once however many rows share it, which the H5AD, Matrix Market and Tapestri readers measure once. `metadata/rows.py`'s `read_rows`, `read_text_rows` and `read_whole` read stored arrays through a ledger, and its `row_read_bytes` states what `read_rows` charges, for a check that runs before the rows are read, all from the read costs of `storage/geometry.py`'s `ArrayGeometry`, and the repertoire operations, guide calling, the import of guide calls, labeling and the perturbation recipe's check of a call file charge every step to one ledger. Text of variable width, which another tool can write with Zarr's `dtype=str`, reads as Python strings through `read_text_rows` and `read_whole_text` as fixed-width text does, and every charged read of it counts the extent of its values: its longest value, its most UTF-8 bytes, its widest character, and the totals of every value and of its fullest chunk. `storage/geometry.variable_text_extent` measures it a stored chunk at a time, charging the read's ledger as it reads, once in each operation, while the validation scope that each public call opens keeps the measure, and `array_geometry(array, measure_text=True, ledger=ledger)` gives it to the read's `ArrayGeometry` as `text`; its scattered rows are read a stored chunk's span at a time by `storage/partition.read_variable_text_rows`, since Zarr's selections of scattered rows mishandle such text on NumPy before 2.3.2. The reads that a ledger charges decode within `storage/async_execution.zarr_decoding_threads` on a pool of exactly the ledger's `codec_threads`, the store's `nthreads`, so they decode on as many threads on any machine; `ensure_zarr_host_ceiling` installs those pools as Zarr's codec pool, as [](zarr_internals.md) describes under "Memory controls". The parts that importers and summaries share charge the caller's ledger in place of an integer budget: the join of barcodes to cells, the grouping of cells, `clones/assignments.CloneAssigner`, `metadata/records.RecordEncoder`, the clone writer and `metadata/selection.category_codes`, whose natural order of labels costs what `utils/arrays.sort_categories_bytes` states beside `sort_categories`.
  Zarr-specific helpers belong in `storage`, not `utils`.

Facade aliases do not change implementation ownership.
`cytearc.load_zarr` is a facade alias for `storage.stores.load_zarr`.

### Data model

- `metadata/` owns Zarr-backed metadata tables, row streaming, and table queries.
  It is shared by datastore cell metadata and assay feature metadata, so neither `datastore`, `assay`, nor `storage` owns it.
  `metadata/cell_barcodes.py` joins the barcodes of imported files to cells for every importer and for `readers/receptors.py`: a file's prefix, suffix and barcode pattern, the canonical order of files by the SHA-256 that identifies each, from `utils/digest.py`: `file_sha256` of a file's bytes, or what an importer passes as `digest` (`path_sha256`, which takes `directory_sha256` of a Zarr store's paths and bytes, for recorder alleles and phylogenies, and the digests of the files that each source's reader takes for variant counts), and the join's diagnostics: `fileBarcodes`, the files' distinct barcodes by the cell ID they name, `unmatchedBarcodes`, those that name no cell of the store, and `unselectedBarcodes`, those that name a cell of the store outside the selection, each kind with up to five examples that show the barcode beside the cell ID it derives. The join tells the two kinds apart by the 64-bit hashes of the store's cell IDs, which it reads once, a band of chunks at a time, the first time a barcode matches no selected cell; it charges what that pass holds when it starts, so that what an importer sizes from its ledger afterwards leaves room for it, and neither reads nor charges anything for a selection of every cell of the store, nor for cell IDs given without a store, whose unmatched barcodes name no cell of them; it counts a barcode that the pattern does not match apart from one that names the same ID, so the counts do not depend on the order or the chunks of the rows; it charges the hashes of the barcodes of each kind, the store's hashes and each block that it hashes to the importer's memory ledger with its lookup of the cells' IDs. Only unmatched barcodes give the join's warning, which a reused import gives again from the saved diagnostics. The join also counts each file's rows, which `file_rows` gives in the order of an import's files, and `empty_files_rule` is the warning that the clone, receptor, lineage barcode and recorder allele imports give from those counts, saved as `rowsPerFile` or `contigsPerFile`, naming the files that hold none, `files_with_rows` picks from them the files that hold rows, which the warnings of files whose rows give the selected cells no clone or no barcode name, and `selected_cells_named` counts those cells from the join's saved counts.
  `metadata/alignment.py` aligns per-cell values to the cells they describe by cell ID for the cell table, the operations and plotting: `align_to_cell_ids` takes the values, the ordered IDs of those cells and the name of the call, and refuses values that would land on cells by position. `MetaData(..., cell_table=True)`, which `DataStore` builds for its cell table, takes per-cell values in `insert` and `update_key` only keyed by cell ID. CyteArc's own writers of values computed in store order, the quality metrics of assay preparation and the cell filter of a first writable open, use the private `_insert_in_store_order` and `_update_key_in_store_order`; no public call takes positional per-cell values.
  A table's columns are the members that Zarr lists with their metadata, so a stray object such
  as `.DS_Store` is never a column; `head` and the membership columns reuse the arrays that one
  listing opened, and `to_pandas_dataframe` opens only the requested columns, each once.
  Shared value-selection contracts also live here so domain, orchestration, and presentation code can use one typed contract without reversing dependencies.
  These include the nullable value contract of metadata columns (`metadata/encoding.py`), the assay-membership contract (`metadata/membership.py`), and `CELL_VALUE_NAMES`, the table of cell-aligned artifact kinds, with the reader that aligns their rows to cells and the reader of a cell column over a cell selection (`metadata/selection.py`).
  `metadata/records.py` encodes long tables of records that belong to cells, such as the contigs of a V(D)J library or the molecules of a lineage barcode library: it parses their text chunk by chunk, naming the file lines of values it refuses, stores a text field once per distinct value with a sorted code per record and a ragged field record by record as UTF-8 bytes with offsets, and merges the chunks with `RecordEncoder` into one `RecordTable` ordered by cell, source and file row. It never touches storage.
  `metadata/palettes.py` holds the generated colors of categories: `category_color`, which a display that CyteArc stores for categories without colors of their own takes, Scanpy's palettes and `palette_for_n`, which plots draw for categories without a stored color, and `stored_category_colors`, which a merge gives the categories that it adds to a column's display, so the import and export layer reaches them without importing `plotting` or seaborn.
  `metadata/artifacts.py` plans and writes artifacts of one row per selected cell. `write_cell_data_artifact` stores text at the width of its widest value, converting and writing one stored chunk at a time, and `cell_data_write_bytes` states what a write holds, from the shapes and stored widths of its arrays, for the operations that check it against their memory budget.
- `assay/` owns normalization, blockwise feature-summary computation, and the RNA, ATAC, and ADT assay types.
  `assay/hvg_statistics.py` streams the per-batch count statistics of the HVG flavors from
  `countsT`, and `RNAassay._batch_hvg_scores` turns them into each batch's scores with the trend
  and residual formulas of `features.variability`.
  `DataStore` owns planning and persistence of feature-summary artifacts; a bare `Assay.score_features` remains computation-only.
  `assay/normalization.py` owns the normalizer flag policy: each assay class declares the flags that its `normed` applies, and callers resolve flags through `applicable_normalization_flags` and `default_normalization_flags` instead of per-assay branches.
- `graph/` owns graph feature projection through named artifact inputs and rejects encoded-path inputs.
  Analysis execution follows explicit artifact references and must not resolve inputs by parsing
  encoded paths or choosing an implicit result.

Data-model modules may call domain algorithms from the method that needs them.
They must not import those packages at module load time.

### Domain algorithms

- `neighbors/` owns ANN construction, KNN queries, graph operations, diffusion, and weighted-neighbor integration.
  It does not own stored KNN graph arrays; persistence lives in `datastore` and `storage`.
- `embeddings/` owns PCA, LSI, Harmony2 batch correction, UMAP, SG-tSNE, embedding initialization,
  and the narrow storage adapter for imported coordinate artifacts.
- `clustering/` owns Leiden clustering, PARIS hierarchy operations, and the graph weight between clusters. `clustering/profile_modules.py` finds modules of features with alike profiles, as many as have distinct averages, for the modules along pseudotime and for gene programs.
  `connectivity.py` sums a cell graph's weight between each pair of clusters from each cell's cluster code, for `DataStore.clusters.connectivity`, which returns the tables, and `plots.cluster_connectivity`, which draws them on a layout.
  `metacells.py` searches for the Leiden resolution whose clusters hold a given median number of cells, within a limit on their number, for `DataStore.clusters.metacells`.
  `leiden.py` holds the public `leiden_membership` and dispatches between the native `"cytearc"`
  backend and the `"igraph"` and `"leidenalg"` backends, whose GPL packages it imports only when
  one of them is requested (CyteArc does not install them). The native backend lives in the private
  `_leiden_*.py` modules, described in `cytearc/clustering/README.md`, and loads lazily, so
  importing `cytearc.clustering.leiden` loads no Numba kernel. After a release, a change that
  alters the native labels for unchanged parameters needs an `OperationRevision` of
  `run_leiden_clustering` scoped to `backend == "cytearc"`, and one of `find_metacells`, whose
  groups are such labels (placement rule 10).
- `trajectory/` owns pseudotime scoring, feature-profile aggregation, feature module clustering, and pseudotime result records, and in `errors.py` the typed errors of pseudotime scoring and fate mapping.
  `pseudotime.py` computes a pseudotime from arrays, `compute_pseudotime`, through the two steps that `DataStore.trajectory.pseudotime` takes, `choose_scored_component` and `solve_pseudotime`. The operation plans its artifact between them, because reusing or forecasting a pseudotime needs its scored cells but no solve. Only `compute_pseudotime` checks the graph itself, by `neighbors.graph.canonical_graph_copy`, since the operation's graph is built by CyteArc. `parameters.py` holds the rules of the arguments of pseudotimes and fate maps, which their calls and records share.
  Lineage-resolved statistics weighted by fate probabilities (`lineages.py`), fate-weighted lineage
  curves (`curves.py`), cluster spanning trees (`lineage_tree.py`), lineage membership and branch points (`membership.py`), and their result records also
  live there; their persisted contracts join the others in `artifacts.py`.
  `lineage_tree.py` builds a tree without a store, `build_cluster_tree`, through the steps that `DataStore.trajectory.lineage_tree` takes over coordinate blocks, and names a saved tree's clusters for `load_lineage_tree` as it names its own, so the two give one tree. `DataStore.trajectory.curves_in_layout` draws fitted curves in a layout with `curves.smooth_against_progress`, and `plots.lineage_curves` draws the points it returns.
  `potency.py` scores how differentiated each cell is, the signaling entropy rate or CCAT of its expression on a protein network, a block of counts at a time, and smooths and ranks the scores; `DataStore.scores.potency` streams the counts of the network's genes to it and saves a `cell_potency` artifact, whose canonical array, `differentiation`, directs a fate map as it stands.
  `fate.py` computes a fate map from arrays, `compute_fate_probabilities`, through the steps that `DataStore.trajectory.fate` takes: `sink_groups` matches the sinks to the cells' labels, `choose_mapped_cells` gives the cells that the map covers, `cells_by_score` puts them in the order of the pseudotime, in which a solve takes about three quarters of the time of an arbitrary order, and `solve_fates` biases the walk and solves its probabilities by iterative refinement: GMRES solves for what the last correction left, which the walk's equations give in twice the precision of a float. The operation plans its artifact before the solve, and only the function checks the graph itself. `direction_scores` checks that what directs the walk, a pseudotime or a direction score, covers whole graph components, and `fate_map_cells` gives the scored cells of the components that hold a sink, so `fate` and `load_fate` apply one rule.
  `states.py` finds the initial and terminal states of the walk that a fate map takes, never touching storage: it builds the walk with `fate.py`'s bias, takes the leading real invariant subspace of the walk by ARPACK, finds the memberships by robust Perron cluster analysis and coarse-grains the walk between the states, then picks each state's most likely cells, names the states and gives them their roles; `search_bytes` states what a search holds. `DataStore.trajectory.states` loads the graph and the direction as `fate` does, through `_load_fate_direction`, searches the largest connected component of the scored cells and saves a `trajectory_states` artifact, whose canonical labels give `fate` its sinks.
- `metrics/` owns LISI, silhouette, graph, concordance, and integration scores, including the neighbor label agreement that membership strength stores.
- `features/` owns variability selection (the cytearc, seurat_v3, and pearson_residuals flavors,
  their LOWESS and LOESS trend fits, and batch-aware ranking), feature scoring, enrichment, rank and regression marker searches, group-wise statistical tests, bulk aggregation, GFF parsing, genomic intervals, coordinate-based feature construction, and the name-based gene-family registry.
  `features/genomic/` also owns genome sequence access (`sequence.py`: an indexed FASTA reader
  and GC content), gene annotations and region-to-gene windows (`annotation.py`), and motif
  matrices with MOODS-equivalent thresholds and a two-strand scanner (`motifs.py`).
  `features/enrichment/chromvar.py` owns chromVAR background peaks and deviation scoring beside
  AUCell and WAGGR. `features/enrichment/aucell.py` scores counts held as arrays, `compute_aucell`, through the steps that `DataStore.scores.aucell` takes between its artifact plan and its blocks.
  It also owns presentation-independent feature resolution and normalized value fetching used by datastore workflows and plots.
  `features/statistical.py` owns the statistical design of `compare.test`, and `features/aggregation.py` the bulk profiles of `compare.compute_bulk` and the `BulkProfiles` record that holds them; `features/group_variation.py` the streamed test of `regulons.varying_genes`, which holds the sums of one range of features for each group at a time; the datastore methods keep grouping resolution, value reads, artifact planning, and persistence.
- `quality_control/` owns filtering, HTO demultiplexing, doublet processing, cell-cycle assignment, and the default cell-cycle gene references.
  `cell_calling.py` owns EmptyDrops cell calling of unfiltered droplet matrices: the barcode-rank
  knee, Good-Turing ambient profiles, the Dirichlet-multinomial precision estimate, and seeded
  Monte Carlo p-values. Its functions read count blocks that a caller streams, so the datastore
  operation in `datastore._operations.cell_calling` owns the Zarr reads and the artifacts.
- `mapping/` owns reference artifacts, feature alignment, confidence, Symphony-style correction, label transfer, and mapping results.
- `regulons/` owns transcription-factor regulon inference: GRNBoost2-equivalent importance networks (`grn.py`), co-expression modules (`modules.py`), cisTarget ranking databases and motif annotations (`databases.py`), recovery-curve enrichment (`cistarget.py`), pruning into regulons (`pruning.py`), cistromes from motifs or binding peaks (`cistromes.py`), region-to-gene links (`links.py`), co-regulated gene programs, the links between their genes and the program that each gene follows (`programs.py`), and regulon specificity (`specificity.py`). Its functions work on in-memory tables and reference files, and every set they return has `source` and `target` columns, the network shape that the enrichment scorers read. `polars` is an optional dependency for ranking databases, so the `regulons` extra does not install `pyarrow`. `results.py` holds `GrnResult`, which names `storage.refs` only. `DataStore.regulons.profiles` sums cell groups with `compare.compute_bulk` and writes nothing. The specificity scores and the connection specificity index need a regulon's activity only through sums over cells: `specificity_scores` adds each block of cells to two sums of each group and regulon in a second pass over the cells, after a first sums each regulon's activity, and `activity_correlation` merges each block's sums of products of deviations into the correlations. `DataStore.regulons.specificity` and `DataStore.regulons.connection_specificity` stream a stored score artifact through them, one block of a stored chunk's cells at a time, or fewer as the memory budget holds, which they charge to one ledger with the cells' positions and labels and the sums, and write nothing; `regulon_specificity` and `connection_specificity` run them on blocks of rows of a table in memory.
- `perturbation/` owns the analysis of pooled CRISPR screens. `guide_calls.py` turns guide calls into the per-cell arrays of a `guide_calls` artifact, summarizes each cell's guide counts from blocks that a caller streams, and holds the `GuideCalls` record that `DataStore.perturbation.load_guide_calls` returns. `histograms.py` counts, in one streamed pass, how many cells of each sample hold each UMI count of each guide; `mixtures.py` fits the Poisson-Gaussian and two-Gaussian models to those exact histograms and sets each guide's threshold in each sample; `calling.py` calls guides from thresholds, or from each cell's top guide, in a second streamed pass. `guide_thresholds.py` holds the settings of the four methods of `DataStore.perturbation.call_guides` (their names, the default `min_umi` and `fraction_threshold`, and the parameters that each fitted method stores), raises fitted thresholds to `min_umi`, and turns the arrays of a `guide_thresholds` artifact into the tables of the `GuideThresholds` record that `DataStore.perturbation.load_guide_thresholds` returns. `labels.py` resolves each guide's target from a feature column and the targets given by guide ID, refuses targets other than controls that equal a reserved label and controls that no guide has, turns each cell's called guides into the arrays of a `perturbation_labels` artifact, sorting them in place, estimates the memory that this holds, and holds the `PerturbationLabels` record that `DataStore.perturbation.load_labels` returns. `efficiency.py` compares each row's target gene between the cells that carry its perturbation alone and the control cells, from counts and library sizes that a caller reads: the mean UMIs and library-size scaled means of each group, the remaining fraction and its base-2 logarithm, two-sided Mann-Whitney p-values with Benjamini-Hochberg adjustment, and each row's status, and estimates the memory that this holds; the module also holds the status names and the `PerturbationEfficiency` record that `DataStore.perturbation.load_efficiency` returns. `edistance.py` computes each row's E-distance to the control cells from coordinates that a caller reads, in closed form from each group's sums and squared norms, and its permutation p-values with a Numba kernel that draws each permuted group by Floyd's algorithm, rows running on threads; the module also holds the status names and the `PerturbationEDistance` record that `DataStore.perturbation.load_edistance` returns. `signature.py` finds each cell's nearest control cells exactly, from fast squared distances ranked again exactly with ties to the lower control, computes Mixscape's perturbation signature of blocks of cells with a parallel Numba kernel, and holds the `PerturbationSignature` record that `DataStore.perturbation.load_signature` returns. `mixscape.py` scales signatures as Seurat's `ScaleData` does, fits the two-component normal mixture with a fixed control component by expectation maximization, tests each target's DE genes a band of features at a time, runs one target's Mixscape iterations, assembles each cell's class from the targets' fits, and holds the status names and the `MixscapeResult` record that `DataStore.perturbation.load_mixscape` returns. `associations.py` builds the covariates of the association tests, fits each gene's Poisson regression on the control cells and each pair's on its treatment and control cells with the negative binomial size of the likelihood, scores the treatment cells and the random sets of each group with Numba kernels, draws the calibration groups, counts each pair's expressing cells for QC and draws the calibration pairs in `association_pairs`, which both tests share, and holds the `PerturbationAssociations` record that `DataStore.perturbation.load_associations` returns. `p_values.py` takes each pair's p-value from up to three rounds of random sets in `staged_p_values`, with skew-normal fits to the second round's statistics, for both tests, and adjusts the p-values by Benjamini-Hochberg. `glm.py` holds the regression kernels of both association tests: the Cholesky factor and its solves, the Poisson fit by Newton's method, the likelihood and Pearson sizes of the negative binomial, the score statistic and fold change of a set of cells, and the logistic fit of a group's indicator. `random_sets.py` keys each group's random sets by the seed, the group, the round and the set with a counter-based generator, and draws uniform sets by Floyd's algorithm and Bernoulli sets, which take each cell with its own probability, by buckets of probability, drawing a Bernoulli set again when it holds no cell or every cell. `high_moi.py` tests each group of a high-MOI screen against all other cells: it finds each group's cells from blocks of the cells' codes that a caller streams, fits each gene once on all cells, holds a band of genes' scores and weights cell by cell for every group to share, counts the expressing cells of overlapping groups for QC, fits each group's detection model, and scores conditional or permutation sets in the rounds of `staged_p_values`, so that results depend neither on threads nor on bands. `profiles.py` holds the choices that define a perturbation profile in one place, the depth target and the divisor of the control variance, and accumulates, from blocks of counts that a caller streams, each sample's running control mean and centered sum of squares and each perturbation's sum of z-scores with Numba kernels that add the cells in order, a tile of features per thread, so the sums depend neither on the blocks nor on the threads; it also holds the `PerturbationProfiles` record that `DataStore.perturbation.load_profiles` returns. `clusters.py` computes the correlation or Euclidean distances between profiles, runs scikit-learn's HDBSCAN on them, orders them by average linkage, lays them out with CyteArc's UMAP layout on the graph of each perturbation's nearest perturbations, estimates the clustering's peak memory, and holds the `PerturbationClusters` record that `DataStore.perturbation.load_clusters` returns. Each module also holds the checks of its method's settings, such as `call_settings` of `guide_thresholds.py` and `mixscape_settings` of `mixscape.py`, which the datastore method and the perturbation pipeline recipe run alike, with the same messages, the recipe's after the stage's name. These modules never touch storage: `readers/cellranger.py` reads Cell Ranger's call file, and the datastore operations in the `datastore._operations.perturbation_*` modules own the reads, the join of barcodes to cells through `metadata/cell_barcodes.py`, the samples, the match of each target to an expression feature, and the artifacts.
- `clones/` owns clones, the cells that descend from one ancestor cell, whatever defined them. `assignments.py` turns clone labels of any type into text, gathers each cell's clone from rows that a caller reads chunk by chunk with `CloneAssigner`, which refuses or drops a cell given two clones and refuses a label that two sources share, ranks the clones by size and then by label, and holds the `Clones` record that `DataStore.clones.load_clones` returns. The clone summaries work on each cell's clone and group codes. `groups.py` names groups by their labels, numbers the combinations of coded labels as every summary's groups, groups the cells of clone and group labels given as tables, builds the table of each group's labels that every summary's record holds as `group_keys`, and counts each clone's cells in each group. `compute_expansion`, `compute_diversity`, `compute_rarefaction` and `compute_overlap` take those labels and run the cores that the datastore's summaries run. `expansion.py` counts each clone's cells within its group, places cells in expansion categories by bounds in cells or on the clone frequency, counts the cells of each group's clones by rank window, and holds the `ClonalExpansion` record that `DataStore.clones.load_expansion` returns. `diversity.py` computes the diversity indices, the richness estimators and the Hill numbers of each group, rarefied with compiled loops and extrapolated, with the `ClonalDiversity` and `Rarefaction` records. `overlap.py` compares groups by the clones they share through a sparse matrix of each clone's cells in each group, chooses the largest clones of each group to follow, and holds the `CloneOverlap` and `CloneTracking` records. `fate.py` measures the fate coupling of every pair of groups from the same counts with CoSpar's definitions, and its null with a parallel Numba kernel that shuffles each permutation's labels within strata from a SplitMix64 stream keyed by the seed and the permutation and adds the permutations to running means in their order, so the null depends neither on threads nor on how many permutations a thread measures at once; it orders the groups by average linkage, plans the null's threads and batch from the memory left, follows each early cell's clone to its late cells, tests each clone in each fate with Fisher's exact test and the Benjamini-Hochberg adjustment, and holds the `CloneCoupling` and `CloneFateBias` records. `sequences.py` finds every pair of texts within a Hamming, normalized Hamming or Levenshtein distance, optionally within blocks, through keys that mask positions or runs of positions, whose texts are compared as each run of equal keys is read, deletion-variant keys, whose candidate pairs are sorted and each checked once, or compiled comparisons of every pair, whichever is estimated to take less time, and charges what it holds to the caller's memory ledger, which refuses a search that would pass its budget; under Hamming it can leave out the positions where either text holds a character of no base, as TREX compares partial cloneIDs, grouping such texts by the positions where they hold none so that each pair of groups is searched on the positions both hold. Of the pairs that the search compares, `expected_chance_pairs` gives those expected within the maximum distance by chance, from how often the texts of two components agree at each position, one text per component, such as the barcodes that correction links: exactly under substitutions, and under edits through the edit distance's dynamic programming over pairs of positions treated as independent. Clonotype clusters link similar chains with it, and lineage barcode correction merges near barcodes with it. `calling.py` calls clones from any per-cell sets of integer item codes, the rows of a sparse cells-by-items matrix, with each cell's unknown items, such as uncovered sites, apart: identical sets within groups, the Jaccard graph of the sets that share an item, found through each set's prefix of the items that the fewest sets hold where that takes fewer steps, and otherwise, as with unknown items, from the sparse product of the sets with their transpose, over the items both cells know, links through any shared item, TREX's pruning of edges whose ends share no neighbor and removal of local cut vertices as doublets, the removal of nodes whose sets agree with two nodes that disagree where they hold unknown items, as genotype clones need, and connected components, each step charging its bytes to the caller's memory ledger, so the clones of lineage barcodes, genotypes and recorder alleles share it. `barcode_clones.py` holds the presets and rules of barcode clone calling: the resolved settings, each library's count unit, the molecule filter, correction on `sequences.py`, the allowlist, TREX's rules for partial cloneIDs and its pair filters, the pair filters and the cell filter, before it calls the clones through `calling.py`, and records the diagnostics of `BARCODE_DIAGNOSTICS` about its correction and its clones. `barcodes.py` holds the records of expressed lineage barcodes, molecules and pairs of a cell and a barcode as a `RecordTable` of `metadata/records.py` whose sources are libraries: `BarcodeCounter` collapses rows of reads into molecules chunk by chunk, merging the chunks into the records once they outnumber them, and the module counts each cell's distinct barcodes, UMIs and reads, collapses records into pairs, and holds the `LineageBarcodes` record that `DataStore.clones.load_barcodes` returns. `recorders.py` holds lineage recorder alleles: the five states of a site and the three kinds of site, the `SiteRules` that map a format's tokens to states, the prefix rule of ordered slots, the records of each chunk, per-cell counts, the `LineageAlleles` record that `DataStore.clones.load_alleles` returns, and the character matrix of integer states that the export writes. `allele_clones.py` calls clones from rare recorder alleles: the banks of each character, the rules of DARLIN's graph and CARLIN's p_clonal with Benjamini-Hochberg within each group, the frequencies of each group's cells without a bank, each bank's coverage, and DARLIN's limit on a clone's alleles, with the cells linked through `calling.py`. These modules never touch storage: `readers/clone_tables.py` recognizes and reads the clone files of each tool, `readers/lineage_barcodes.py` the barcode files of each extraction tool, with Cell Ranger's `molecule_info.h5` read by `readers/cellranger.py`, `writers/clone_tables.py` writes CoSpar's clone table and a labeled Matrix Market file, and the datastore operations in `datastore._operations.clones` own the join of barcodes to cells, the namespaces of several files, the reading of every kind of clone artifact that the summaries accept, `clones` and `clonotypes`, with the labels that each keeps apart, such as the receptor types of clonotypes, the labels that figures give clones, such as a clonotype's representative junction, which the repertoire operations read, the memory checks and the artifacts; those in `datastore._operations.lineage_barcodes` own the import of lineage barcodes from files or an assay, its join, memory checks and artifact, and the calling of clones from them, which reads the records, groups the cells by their `within` labels through `datastore._operations.cell_groups`, and writes the `clones` artifact through `datastore._operations.clone_artifacts`; and those in `datastore._operations.recorder_alleles` own the import of recorder alleles, its join, the check that the arrays of one library share cells, the memory checks, the artifact and the export of character matrices, and the calling of clones from them, which reads the records of edited sites, groups the cells by their `within` labels through `datastore._operations.cell_groups`, fingerprints the banks and writes the `clones` artifact through `datastore._operations.clone_artifacts`.
- `clones/phylogeny.py` holds cell phylogenies, forests stored as arrays over their nodes, each tree in preorder: it resolves each node's time from the node times and branch lengths a file gives, counts each node's branchings below its root with single-child nodes merged, finds each node's clade at a cut, the first node at or past it from the root, names the clones by their roots, holds the `CellPhylogeny` record that `DataStore.clones.load_phylogeny` returns, and collapses a cut phylogeny to a cap of wedges for its figure, `collapse_phylogeny`, in three compiled passes over the nodes that charge the caller's memory ledger as they go. It never touches storage: `readers/phylogeny.py` reads Newick text without recursion, with a compiled scan that keeps open parentheses on a stack, and TreeData's `obst` in `.h5td` files and `.zarr` stores through `readers/_treedata.py`, and the datastore operations in `datastore._operations.phylogeny` own the join of leaves to cells through `metadata/cell_barcodes.py`, the memory checks, the `cell_phylogeny` artifact, and the `clones` artifact of a cut, which they write through `datastore._operations.clone_artifacts`.
- `repertoire/` owns the analysis of single-cell T cell and B cell receptor repertoires. `contigs.py` holds the AIRR fields that an import keeps, their kinds and the fields every contig file must provide, and builds the contig encoder of `metadata/records.py`, which identifies each contig by its `sequence_id`. `chains.py` holds scirpy's receptor model: the loci of the VJ and VDJ arms, the inference of a contig's locus from its gene calls, the ranking of each cell's chains into its `VJ_1`, `VJ_2`, `VDJ_1` and `VDJ_2` slots, and each cell's receptor type, subtype and chain pairing. `clonotypes.py` groups cells into clonotypes by identical chains under scirpy's rules: each distinct receptor configuration gets the keys that its chains and the options derive, and clonotypes are the connected components, found by SciPy, of the graph of configurations and keys. Clonotype clusters link chains within a distance instead, through the pairs of similar chains that `clones/sequences.py` finds, as connected components through each group's chains or, when both arms must match, by checking each cell's candidates through its cheaper arm in bounded chunks, both with compiled union-find; the links between chains are counted against the memory budget before they are built. The module also ranks clonotypes, picks each one's representative cell, and holds the `Clonotypes` record that `DataStore.repertoire.load_clonotypes` returns. `usage.py` names gene calls by allele, gene or family, measures junctions in characters from their packed bytes, counts chains by group, locus and values as integer codes, and holds the `GeneUsage` and `Spectratype` records. `receptors.py` holds the `ImmuneReceptors` record that `DataStore.repertoire.load_receptors` returns, with its tables of cells and contigs. `compute_clonotypes`, `compute_gene_usage` and `compute_spectratype` take a table of cells, whose slot columns `receptors.py` turns back into codes, and run the cores that the datastore operations run. These modules read no store, only the default memory budget of `storage/budget.py`: `readers/cellranger.py` reads Cell Ranger's contig annotations and `readers/airr.py` AIRR Rearrangement files, both through the shared parser in `readers/_contigs.py`, parsing only the fields asked for; `readers/receptors.py` checks the contig files, joins their barcodes to cells through `metadata/cell_barcodes.py` and encodes the contigs, for `read_receptors` and the datastore's import alike; and the datastore operations in `datastore._operations.repertoire` own the reads of each cell's chains, their grouping through `datastore._operations.cell_groups`, the memory checks, and the artifacts.
- `variants/` owns per-cell allele evidence at variant sites: the positions of the mitochondrial genome and targets and probes without coordinates. `counts.py` holds the vocabulary (count units, depth definitions and allele roles), the `SiteTable` of sites and alleles that each reader describes, `merge_sites`, which gives the sites of several files one order and refuses files on different references, the `EntryBatch` rows and `VariantSource` protocol that readers implement, `finish_band`, which turns a band of sorted rows into stored depth and counts (summing counts into depth, or keeping a stated depth and deriving the reference count from it), and the `VariantCounts` record that `DataStore.variants.load_counts` returns. `sorting.py` holds `CellRowSorter`, which gathers rows that arrive in any order and returns them sorted by cell in bands, spilling sorted runs to a temporary folder when they outgrow the memory budget, so an import reads its files once whatever their order. `statistics.py` holds `VariantStatisticsAccumulator`, which gathers mgatk's per-variant statistics from the stored rows of bands of cells, exact integer sums and allele-frequency variances merged band by band, the presets and thresholds that select informative variants, variant labels, and the `VariantSelection` record that `DataStore.variants.load_informative` returns. `masks.py` holds the cited lists of variants that NUMTs, RNA-DNA differences and homopolymers mimic, in rCRS coordinates. `frequencies.py` turns a band's rows into allele frequencies, undefined where a cell was not covered, finds each cell's neighborhood by the cosine similarity of square-root frequencies over the variants two cells both cover, and calls clones with `neighbors.graph.shared_neighbor_graph`, which weighs each neighbor edge by the Jaccard index of the two neighborhoods as Seurat does, and the Leiden algorithm of `clustering`. `genotypes.py` holds the vocabulary of genotype calls (`CALLS`, and `SOURCE_CALLS`, which maps each tool's call labels to it), GoT's threshold rules, GIFT's per-UMI posteriors and calls, the checked rules of each method, and the `VariantGenotypes` record that `DataStore.variants.load_genotypes` returns. `genotype_mixture.py` holds SCClone's mixture of clone genotypes over calls packed 64 sites to a word, with a dropout and an error rate per site, and its bit-packed kernels: the E-step down a spanning tree of the genotypes, the M-step from each cell's unread and other-state bits, and a split's local fit with the lower bound on its gain, each summed over fixed chunks of cells so that results do not depend on the thread count. `genotype_clones.py` holds the search for the number of clones by Schwarz's criterion, its merges and pruning, and the checked rules of both methods. These modules never touch the store: `readers/mgatk.py`, `readers/cellsnp.py`, `readers/vartrix.py`, `readers/mito_afm.py`, `readers/giftwrap.py`, `readers/got.py` and `readers/tapestri.py` read each tool's files, with the shared file helpers in `readers/_variant_files.py`, the tables of GoT and giftwrap through `utils/delimited.py` and the Matrix Market files of cellsnp-lite, MQuad and VarTrix through `readers/_matrix_market.py`, and the datastore operations in `datastore._operations.variants` own the join of barcodes to cells, the memory checks and the artifact.

Domain algorithm packages must not import `datastore`, `plotting`, or general import/export packages at module load time.
A domain that persists an artifact may use a narrow, named `storage` adapter.

### Import and export

- `datasets.py` owns the public example-dataset downloads: `list_repositories`, `connect`, and
  `Repository` list and download the example repositories, such as `cytearc_docs`, in the public
  `Nygen/cytebase` Hugging Face bucket.
  It also downloads the STRING networks of the bucket's `cytearc_networks` repository, the one place that names where they are hosted: `STRING_NETWORKS` records each network's species, STRING version, size and SHA-256 digest, and `string_network_file` returns a network after checking it against that record, whether it was just downloaded into the cache, found there or given as a local path, so a download that fails or does not match leaves nothing in the cache.
- `cytebase.py` keeps the earlier names of those downloads, `Repository`, `connect`, and
  `list_repositories`, through CyteArc 1.x. The CyteBase catalog SDK and its build pipeline are
  the separate `cytebase` package in the
  [CyteBase repository](https://github.com/NygenAnalytics/CyteBase), which depends on CyteArc.
  CyteArc never imports it, which `tests/test_import_architecture.py` enforces; reading a catalog
  name such as `cytearc.cytebase.Catalog` raises an `AttributeError` that names the package.
  CyteArc opens CyteBase datasets by their `hf://` URIs like any other remote store.
- `readers/` parses supported input formats, including the clone files of lineage tracing tools (`readers/clone_tables.py`), the lineage barcode files of extraction tools (`readers/lineage_barcodes.py`), the allele files of lineage recorder pipelines (`readers/recorder_alleles.py`), immune receptor contigs (`readers/cellranger.py` and `readers/airr.py`), and the per-cell allele counts of variant callers and genotyping tools (`readers/mgatk.py`, `readers/cellsnp.py`, `readers/vartrix.py`, `readers/mito_afm.py`, `readers/giftwrap.py`, `readers/got.py` and `readers/tapestri.py`, whose `TapestriReader` also reads Tapestri's amplicon and protein reads as a `CrReader`). One module reads each shared kind of file: `utils/delimited.py` every delimited table of these readers, counting each row's fields and naming each row by its line in the file; `readers/_matrix_market.py` the header and entries of every Matrix Market file, `readers/mtx.py`'s count matrices among them; `readers/_h5ad_columns.py` the names of an AnnData table's index, through `index_names` and `obs_names`; and `readers/_treedata.py` TreeData files, their character matrices and their trees, so the store that `writers/characters.py` exports is the layout that the reader reads. `readers/_contigs.py` parses contigs from the tables that `utils/delimited.py` reads. The parser of Cell Ranger's guide call file, `readers/cellranger.py`'s `read_protospacer_calls`, strips its fields with `utils/delimited.py`'s `stripped_text`, without pandas' `.str` accessor, which pandas 2 keeps in a reference cycle with the table's text. `readers/_sparse.py` holds `SparseRowStore`, the one store of rows that arrive out of order: rows tagged with their destination row go to buckets of rows on local disk, in compact blocks, from this and other processes, and reads return canonical CSR, or the bytes of ragged rows, a bucket at a time. The CSC conversion of `H5adReader` and the Seurat sources that store cells out of order, compressed by feature, transposed or counted from fragments, convert through it, every import that shuffles cells sends its rows through it to their destinations, and `writers/export.py` sends the rows that it reads in store order through it to write them in the file's order: the counts of `to_h5ad` and `to_mtx` as sparse rows, and the rendered rows of the AIRR export as ragged rows of bytes. `readers/_row_spill.py` sizes the store of a shuffle and what its writers hold within the import's budget, the same way for every format: H5AD, 10x HDF5 and Tapestri imports send each row that their value scan reads, and Matrix Market, CSV and Seurat imports send batches of rows that they read in the file's order. Its plan refuses a budget whose buckets, a quarter of it, cannot read the longest row, which arrives whole in one bucket, and `admitted_spill_plan` names a budget that a refused plan admits, through `admitted_need`, which each import restates beside what it holds. `CrToZarr` charges the arrays that its reader reports, so a reader's `count_value_ranges` scans and spills within what the import leaves it, and writes its cell table from the reader's `_cell_names_source`: the barcodes that a Matrix Market or Tapestri reader keeps, or a 10x HDF5 file's barcodes as the file holds them, bytes of one width, which the import charges until the table is written. `SparseToZarr` gathers its rows from the matrices in memory and needs no store.
- `writers/` materializes CyteArc stores and exports supported formats, including clone tables and clone matrices (`writers/clone_tables.py`), AIRR Rearrangement files of immune receptor contigs (`writers/airr.py`), stores of Tapestri files (`writers/tapestri.py`, whose `TapestriToZarr` extends `CrToZarr`), and the character matrices of lineage recorders for Cassiopeia and LAML (`writers/characters.py`). The count imports write their cell table through `storage/schema.create_cell_data`, which takes a shuffled import's order and reads the IDs a block at a time, and charge it with `cell_table_write_bytes` before the destination exists; `writers/_store.write_metadata_column` writes a column the same way, and `metadata_column_write_bytes` states what it holds.
- `merge/` combines assays and datasets without importing `DataStore` during normal module loading.
- `composite/` presents selected source counts through an ordinary `DataStore` without copying them. It is an adapter: only the storage opener imports it, lazily, and core reads reach it only through the `storage/virtual_arrays.py` seam. `create.py` reuses merge alignment, metadata, and storage preparation. Its count pass hands segments of each source's selected cells, each within one stored shard of the source, to `stream_shards`, as many at once as `admitted_worker_split` admits within the budget, and reads each through `run_array_read`, the store check of `read_selection`, so segments of sources on stores that work on any event loop are read and summarized at once; each cell's summary goes to its composite row (`CountSummary.update_rows`). `store.py` is the virtual Zarr store that implements the seam, `reader.py` reads selections from the source matrices, `streams.py` holds the feature streams, which batch adjacent feature groups into one source read, and `source_cache.py` keeps remote source objects on local disk. These four modules import foundation modules only. Assays and pipeline stages use their existing array interfaces.

Readers parse, writers materialize, and merge combines.
Format-specific code belongs in a module named for that format.

### Orchestration

`DataStore` remains the primary workflow API.
Its analysis namespaces bind the existing scoped operations in `datastore._operations`.
`DataStore.zw` opens a workspace group once, as the root group is opened once: its members are
read from the store on each access, and CyteArc writes the workspace attributes through it or, after
writing them through another handle (a derived assay's type, a discarded pending assay), opens it
again.
`datastore.namespaces` owns these small accessors, and `datastore.artifact_accessor` owns saved
result access and discovery. Public names do not replace persisted operation names, parameters,
or input keys. The namespace boundary does not change computation or artifact reuse.
Its public class chain is kept for compatibility:

```text
BaseDataStore
  -> GraphDataStore
    -> MappingDatastore
      -> DataStore
```

Method implementations are grouped by responsibility under `datastore._operations`:

```text
graph
embeddings
clustering
trajectory
mapping
mapping_reference
quality_control
ambient
cell_calling
features
integration_metrics
presentation
regulons
perturbation_guides
perturbation_effects
perturbation_mixscape
perturbation_associations
perturbation_profiles
clones
lineage_barcodes
recorder_alleles
phylogeny
repertoire
variants
```

`ambient` binds the ambient RNA methods of `ds.qc`: it streams counts, persists soup profiles and
contamination estimates, and writes corrected assays, while `quality_control/ambient.py` owns the
computation, after SoupX (Young and Behjati, 2020).

Shared helpers under the same package include `enrichment_store`, `paris_persistence`, `perturbation_store`, which holds the label, read, reference, memory budget, and status helpers that the five `perturbation_*` operation modules share, `cell_samples`, which groups the selected cells into samples by their label in one cell column, charging the read to the caller's memory ledger, for the perturbation operations and hashtag demultiplexing, `record_tables`, which stores a `RecordTable` of `metadata/records.py` under a prefix, such as the contigs and lineage barcode molecules of an artifact, and reads it back, and `statistical_store`, which owns the layout, reuse check, writer, and reader of stored statistical-test results. `cell_groups` groups the cells of a cell-aligned artifact for the summaries that count within groups: the combinations of the labels of cell metadata columns, of a cell-label artifact, and of the labels that the artifact keeps apart, coded once in natural order, refusing a key column named twice, and counting the grouping's diagnostics, the measured cells without a clone, the cells with a clone but no group, and the groups; it charges what it reads and builds to the caller's memory ledger, beside what the caller holds there. The summaries' tables name each group, and their records hold the groups' labels apart in `group_keys`, which `clones/groups.group_key_table` builds, so a key column may take any name. `clone_artifacts` plans the `clones` artifact with the per-cell arrays that its source adds, states what saving it holds from the writer's own cost, charges it to the operation's memory ledger before it writes anything, and writes and logs it for every operation that saves clones, with the operation's diagnostics and its own, `cellsWithClone` and `largestCloneShare`, so clone import, clones from a cell column, barcode clones, clones called from variants, allele clones and the clones of a phylogeny's cut share one artifact contract. `clone_steps` holds the steps that the clone operations repeat, each charged to the operation's ledger: integer codes read whole as int64, the IDs of a cell-aligned artifact's cells, the labels of clones ranked by size, and the words for an import's files; it also tells from a lineage barcode import's saved counts whether its rows of selected cells give none of them a barcode, in words that the barcode import's warning and the clone summaries' refusal of clones called from such barcodes share.
Operation mixins have no runtime inheritance from datastore facades, no `__init__`, and no runtime imports of sibling operation mixins.
`TYPE_CHECKING` imports of siblings are allowed.
Reusable algorithms must be placed in their domain package before being exposed through a datastore method.

`datastore.pipeline_accessor` exposes the pipeline recipes `rna`, `atac`, `adt`, `multimodal`, and `perturbation`. Each recipe method is thin: it passes its keywords to a resolver in `datastore._pipeline.recipes`, one module per recipe (`rna.py`, `atac.py`, `adt.py`, `multimodal.py`, and `perturbation.py`, with the steps that the single-modality recipes share in `common.py`). A resolver checks the call against the store without writing anything and returns a `RecipePlan`: the recorded recipe name, the assay, the label, the configuration that the run records, and every stage in order as a `PlannedStage`. It checks the keywords, the columns and cells, the stage combinations, and every stage setting with the check that the stage's method runs on it before it reads anything, so a setting that the method refuses raises the method's message, after the stage's name, before the run starts; limits that depend on the data are checked by each stage's method when the stage runs. A planned stage without an action is recorded as skipped, and its `on_skip` hook gives later stages the inputs that they would have read from it. `_pipeline/stages.py` builds the stages that several recipes share, from the input snapshot and filtering through highly variable genes, normalization, PCA, Harmony, the graph, the embeddings, Leiden, Paris, cluster selection, and membership strength to doublets and markers. The perturbation recipe runs the RNA recipe's stages from filtering to Harmony, so a run with an RNA run's cells and settings reuses that run's artifacts, and adds one stage per `DataStore.perturbation` method. The input snapshot freezes each group of cell columns that a stage reads apart, the QC columns of filtering in `cell_snapshot` and the others in `capture_snapshot`, `harmony_snapshot`, `doublet_sample_snapshot`, and `column_snapshot`, so that a column one stage reads never enters the provenance of another stage's result. `_pipeline/settings.py` checks each stage keyword against the keywords of the stage's method, and its settings with the settings function that the method calls, which the method's domain module holds, such as `doublet_settings` of `quality_control/doublets.py`, `ann_index_settings` of `neighbors/index.py`, and the `*_settings` functions of `perturbation/`, and `_pipeline/filtering.py` resolves and applies QC filtering. Each recipe module also holds `recorded_call`, which turns the configuration that its runs record back into its keywords for `PipelineRun.settings`, with the shared inverses `cells_argument` of `_pipeline/stages.py` and `filtering_argument` of `_pipeline/filtering.py`, so a recipe that changes what it records changes its `recorded_call` beside it. A stage recorded under its keyword's name in `config["stages"]` passes through `recorded_call` unchanged, so a new stage or stage setting needs no change there. A run recorded before a keyword or setting existed leaves it out of its settings, and the recipe gives it its default, so a new keyword's default must reproduce what runs did without it, such as `False` for a new optional stage. The normalization `method` is the exception: `recorded_settings` gives a run recorded without it the normalizer that its saved normalized values record, which `recorded_normalizer` of `_pipeline/normalizers.py` reads. A new recipe adds a resolver module and a `recorded_call`, and reuses the rest.

One generic executor, `_pipeline/executor.py`, runs every plan. Every stage reads the normalizer from its assay's `normMethod`, so a plan's `normalizers` names the normalizer that the run applies to each assay, which `_pipeline/normalizers.py` resolves from the `normalization` `method` setting, and the executor and the planner make it the assay's `normMethod` while the stages run and give the session's back however they end. The executor creates the run record, passes a `RunState` that holds the refs of the stages that ran so far from stage to stage, and completes the run with its outputs and the frozen cell and feature fields that `_pipeline/fields.py` builds from them. The ledger, `_pipeline/ledger.py`, runs one stage at a time in plan order on the calling thread, and each stage record is terminal before the next stage starts. A record holds the stage's artifact-plan receipts, wall time, sampled memory, and the warnings that CyteArc logged or issued while it ran, and a completed stage's record also holds a summary that `_pipeline/summaries.py` computes from the stage's artifacts and the diagnostics they saved, so a reused stage reports what a computed one would; an output of a kind without a summary of its own reports its saved diagnostics. `_pipeline/events.py` delivers each run's `PipelineEvent` values in order, on the run's thread, to its `callback` and to the listeners that `pipeline_listener` registered in the calling context. The event types name `datastore.pipeline_accessor`, where users import them, as their module, so they are documented and pickled there. While a stage runs, CyteArc's log records carry the run ID and stage, its progress bars forward throttled `stage_progress` events, and its Zarr reads and writes decode and encode on a pool of the store's workers, as [](zarr_internals.md) describes under "Memory controls". A `CancellationToken` passed as `cancel` requests shutdown on the run's shutdown token, so the run stops at its next shutdown checkpoint, as it does after a signal, records the run as interrupted, and raises `PipelineCancelled`. The ledger records the running stage as interrupted when the cancellation cut its work short, and as completed when its work had finished. The shutdown token keeps the first request and the first signal apart, so a signal after a cancellation does not escalate and takes its usual effect once the interrupted run is recorded.

The reusable bounded silhouette comparison lives in `metrics.cluster_selection`. Its datastore
adapter, `_pipeline/cluster_selection.py`, validates graph-coordinate lineage, scores the Leiden
candidates in the coordinates that built the graph (PCA, LSI, or Harmony coordinates, or
normalized values), and persists the immutable decision. `metrics.cluster_selection` is not part
of the public `cytearc.metrics` facade. `datastore.pipeline_run` exposes the narrow durable
`PipelineRun` handle and its frozen cell and feature views. Pipeline execution creates immutable
artifacts and a strict run/stage ledger under `pipeline/runs`; it does not write live metadata.
DataStore-owned plotting, marker loading, and export consume narrow frozen-run views. Completed
runs can be reopened by their immutable label or exact run ID.

`_pipeline/planning.py` answers `DataStore.pipeline.plan`, which reports what a resolved recipe would reuse and compute without executing it. It runs each stage's action inside `artifact_forecast_scope` of `storage/artifact_writer.py`, where `plan_artifact` reuses as it always does but, instead of planning an artifact to compute, raises `ArtifactComputationRequired` with the reason: no artifact of the operation, the closest one and the parameters and inputs in which it differs, which `nearest_stored_artifacts` of `storage/artifacts.py` finds, a superseding revision, an interrupted artifact, missing diagnostics, or a failed payload check. An operation therefore stops before it computes or writes anything, and the plan learns each reused stage's refs from the operation's own planning, with the identities and reuse checks that a run uses. A `PlannedStage` declares the run-state keys that its action or skip hook reads, `inputs`, and adds, `outputs`: artifact keys, `COORDINATES` and `FEATURE_NAMES` for those values of the `RunState`, and keys of its extras. The plan follows them to report a stage that reads what a computed stage would produce as waiting on that stage, without running it, and refuses an action that reads or adds an artifact key that it does not declare, so a new stage declares both. Each computed stage's estimate comes from the stage records of the latest earlier run of the same recipe and assay that computed the stage.

`datastore.trajectory_plan` answers `TrajectoryAccessor.plan`, which plans the trajectory calls made in its block. `datastore.namespaces` binds the trajectory calls that save results through `planned_call`, which runs each of them in the same `artifact_forecast_scope` while a plan is open, and returns the call's plan in place of a ref when it would compute; a call that takes such a plan is recorded as waiting on it, as `_pipeline/planning.py` records a stage that reads what an earlier stage would compute. The pipeline accessor refuses to run, rerun or resume a recipe while a forecast is active, since a run writes its records outside `plan_artifact`.

A recipe called with `run_until` and `PipelineAccessor.resume` run through the same executor. The executor pauses a run once the stage that `run_until` names has completed, with `pause_pipeline_run_record` of `storage/pipeline_runs.py`, which fails the run when another run has committed its requested label and otherwise closes the process's segment of the run record. `resume` rebuilds the plan from the recorded settings with the resolution that `plan` uses, and the executor replays each finished stage's action inside `artifact_forecast_scope`, as the planner runs it, and requires the refs that the stage's record names, so the replay restores the `RunState` without computing or writing anything. Only then does `resume_pipeline_run_record` claim the pause, with an append-only `set_if_not_exists` key for each pause, and the ledger starts at the first stage left to run. `PipelineAccessor.end_paused` ends a paused run that will not resume through `end_paused_pipeline_run_record`, which claims the pause with the same key and records the run as interrupted, so a resume and an end of one pause cannot both go ahead. The executor and `resume_pipeline_run_record` read the run record again before the replay and before the claim, and a record that holds more segments than the pause that the process read, or that is no longer paused, means that another process resumed or ended the run.

`_pipeline/description.py` answers `PipelineAccessor.describe`, which needs no store. It describes each stage keyword of a recipe's signature from what resolves the recipe: the settings of `STAGE_SETTINGS`, and the annotations and defaults of the public methods that `STAGE_METHODS` of `_pipeline/settings.py` names for each stage, the method that the stage runs first. It declares the few settings whose default the recipe sets itself, the keys that configure the recipe, such as the Leiden `partitions` of `DEFAULT_LEIDEN_PARTITIONS` and `MULTIMODAL_LEIDEN_PARTITIONS`, and the defaults that a recipe fits to its data or call, stated as rules, such as the ATAC recipe's `prevalent_peaks` `top_n`. A stage setting that no method of its stage takes and that declares nothing cannot be described, which `tests/test_pipeline_description.py` checks for every recipe.

A cell field may read an artifact of any assay, since every assay shares `cellData`; the cell view checks the artifact's recorded `cell_selection` against the run's. A feature field must belong to the run's assay, whose `featureData` the feature view covers. The executor opens both views on the record that it is about to complete, so a field that a view refuses fails the run at `finalize`, before `complete_pipeline_run_record` claims the label.

### Presentation

`plotting/` owns the reusable plotting APIs.
It has no import dependency on `datastore`.
The removed `cytearc.plots`, `cytearc.plotting._legacy`, and `DataStore.plot_*` APIs must not be restored.
New plots should return the established plotting result types, accept documented data contracts, and use narrow adapters instead of adding storage-path knowledge.
Figures of clones, receptors and variants that split cells by group take the groups from one store adapter, `_figure_groups`, over the grouping of the clone summaries in `datastore._operations.cell_groups`, so a figure groups cells by several columns, a label artifact and the labels its artifact keeps apart as the summaries do; a figure of a summary takes the record the summary returns rather than computing it again, and reads its groups' labels from the record's `group_keys`. Beside a table's own columns, a figure holds groups and fates as values, never as column names.
The figures of clones, immune receptors, lineage records and variants draw through the private charts of `plotting/_charts.py`, `draw_bars`, `draw_lines`, `draw_histograms`, `draw_matrix` and `draw_tree`, which draws a collapsed tree as one path of branches and one path of wedges for each color, so its memory grows by a few numbers for each node drawn, beside `capped_counts`, which bins counts for a bar chart, `log_values`, which labels a log axis of values that need not be whole, and `legend_of`, the legend of a side legend that a figure draws itself, and the palettes of their fixed vocabularies in `plotting/_style.py`; `variants.genotypes` draws its embedding panel through the categorical drawing and draw order of `plotting/embedding.py`; the charts return each legend with its scale for `_figure.finish_plot` to report, so `compose_results` can draw a legend that several figures share once; `plotting/_groups.py`'s `PlotGroups` gives each figure its groups and their colors, and `plotting/_clone_names.py` what the figure calls the clones and how it labels them, through the store's `_clone_figure_nouns` and `_clone_figure_labels`.

`DataStore.plots` is a thin, store-bound accessor over the canonical store-first functions in `cytearc.plotting`.
The accessor imports concrete plot implementations only when a method is called, so this convenience namespace does not reverse the dependency from plotting to datastore.

## Public facade policy

### Lazy and eager facades

The lazy facades in `cytearc`, `features` and its subpackages, `readers`, `writers`, `merge`, `utils`, `neighbors`, `clustering`, `embeddings`, `trajectory`, `regulons`, and `plotting` are architectural boundaries, not temporary deprecation shims.
Their documented 1.x exports preserve stable import paths and defer optional or expensive implementations until an export is accessed.
All of them use one private helper, `cytearc._facade`: an export wins over a same-named submodule, resolving an export never replaces a bound value, and only `readers`, `writers`, `merge`, and `utils` present the objects they own under the facade's `__module__`.
`cytebase` is a plain module that keeps the earlier public names of the example downloads, re-exported from `datasets`, through CyteArc 1.x.

The `assay`, `mapping`, `matrix`, `metadata`, `metrics`, and `quality_control` package initializers are eager domain facades.
API reference pages and public contract tests define which of their exports carry compatibility guarantees.

Reloading a lazy facade clears cached exports before resolving them again.
This keeps reload behavior deterministic for tests and interactive work.

Private facade exports used by repository tests are patch seams, not additions to the documented user API.
New production code should import its canonical implementation directly unless it intentionally needs a public patch seam.

### Invalidation policy

Operation revisions are the one explicit mechanism that stops CyteArc from reusing stored results.
`storage/operation_revisions.py` gives each operation that has revisions an append-only tuple
of them; an operation that is not listed is at revision 1. Planning records a revision in
provenance only when it is 2 or more, so an operation without revisions keeps its identities. A
stored artifact that differs from a request only in its revision is superseded: it is never
reused, it stays listable, loadable, and traceable, and lineage reports mark it `stale`. Changing
recorded parameters or inputs is not an invalidation mechanism. [](operation_revisions.md)
holds the decision ladder.

### Stored data and API contracts

CyteArc validates persisted data and public arguments against the following contracts:

- `AssayState` and `IncompatibleAnalysisStateError` are removed. A store containing
  `{assay}/state` is rejected on open and must be rebuilt. CyteArc never reads, migrates, or uses that
  group to choose a current result.
- The pipeline recipes `DataStore.pipeline.rna`, `atac`, `adt`, `multimodal`, and `perturbation` accept only their documented keywords and return a durable `PipelineRun`. Removed options and prior return values have no aliases or adapters.
- Feature selection, graph construction, embeddings, clusterings, scores, markers, mapping, and
  trajectory operations exchange exact `ArtifactRef` values. Consumers do not parse encoded
  metadata names, resolve an implicit latest result, or accept a live result column in place of an
  artifact.
- Analysis producers do not rewrite live `I` columns and do not insert clustering, UMAP, score, or
  marker columns. Callers use artifact loaders, frozen run views, and plotting adapters instead.
- Public result records use their current artifact-based constructors. Older positional layouts
  and field sets are unsupported.
- Pipeline run, stage, and label-claim records have exact fields. Within 1.x a release may only
  add fields and must still read records without them, so a run of any 1.x release reopens in
  every later 1.x release. A stage record's `summary` and `warnings` are such added fields:
  CyteArc writes them on every stage record and reads a stage record without them as one with no
  summary and no warnings.
- The recipes cluster their graph at every Leiden resolution in one `leiden` stage, and `run["leiden"]` holds the candidates as a tuple of `ArtifactRef` ordered by resolution, where each candidate had its own `leiden_<resolution>` stage, run output, and cell field. The run and stage records gain the optional field `outputLists` for an output of several artifacts, which CyteArc writes on every record; a record without it reads as one without such outputs, so runs of earlier releases reopen, report, plot, and export with the stage, output, and field names they recorded, and have no `leiden` output. A new run's cells hold only the saved `clusters`, so its export carries no other candidate, and `snapshot_columns` still cannot use the `leiden_<resolution>` names. The Leiden artifacts keep their identities, so a new run reuses the candidates of an earlier run; the cluster-selection decision now keys its candidates by resolution, such as `"1.0"`, where it used their output names, so it is computed once again. The candidates are ordered by resolution whatever order `partitions` gives, and a run with `leiden=False` records the `leiden` stage as skipped.
- A recipe or `rerun` given `run_until` pauses its run after that stage, and `PipelineAccessor.resume` runs the rest under the same run ID in any process that opens the store. A paused run's record holds the status `paused` and the optional field `segments`, which CyteArc writes only on a run that paused, so the records of other runs keep their shape; earlier releases skip and refuse a record with `segments`. A resume claims its pause with an append-only key below `pipeline/runs/.resume-claims`.
- Pipeline stages run strictly in sequence. UMAP no longer runs on a worker thread beside the
  Leiden, Paris, cluster-selection, and membership-strength stages; outputs and artifact
  identities are unchanged. Durable stage records now attribute wall time and sampled memory to
  one stage at a time, and starting a stage while an earlier stage of its run is incomplete
  raises `ValueError`. Pipeline callbacks receive an enabled stage's `stage_started` and terminal
  event before the next stage starts; earlier, UMAP's `stage_completed` arrived after the events
  of those stages, with or without a worker thread. Earlier run records whose stage windows
  overlap still read. `cytearc.utils.background` is removed.
- Pipeline recipes replace `DataStore.pipeline.run()` in a documented break within 1.x:
  `pipeline.run` and its `params` mapping are removed without an alias. `pipeline.rna`,
  `pipeline.atac`, and `pipeline.adt` each analyze one modality, and `pipeline.multimodal`
  integrates completed runs of the same cells. Their runs record the recipe names `"rna"`,
  `"atac"`, `"adt"`, and `"multimodal"`, where runs of earlier releases record
  `"basic_rna_analysis"`. Each stage has its own keyword, whose settings are the keywords of the
  stage's method. An optional stage (`cell_calling`, `hashing`, `filtering`, `cell_cycle`, `umap`,
  `tsne`, `leiden`, `paris`, and `doublets`) takes `False`, `True`, or a mapping of settings; a
  stage that always runs, such as `hvg` or `pca`, takes `None` or a mapping and raises `TypeError`
  for a bool; and `harmony` is `None`, `False`, or a mapping with `batch_columns`. The shortcut
  arguments become settings: `hvg_count=n` is `hvg={"top_n": n}`, `pca_dims=n` is
  `pca={"dims": n}`, `neighbors_k=n` is `neighbors={"k": n}`, and `harmony_batch_columns=columns`
  is `harmony={"batch_columns": columns}`. A `params` section is its stage keyword, and
  `params={"species": s}` is `species=s`. `cells` replaces `cell_key` and takes a boolean cell
  column, a datastore cell-selection artifact, or a completed run, whose `analysis_cell_selection`
  becomes the new run's cells as the same ref. Cells given as a selection or a run are not filtered
  again unless `filtering` asks, or an RNA run calls cells or demultiplexes hashtags, which filters
  the cells that those stages keep; an ADT run filters only when asked. Paris is off by default
  (`paris=True` runs it). The RNA stage order gains `cell_calling` and `hashing` after
  `input_snapshot`; like `membership_strength` and `tsne`, they are recorded as skipped unless
  requested. The other RNA stages and their outputs are unchanged, and so are their artifact
  identities in a run without Harmony or snapshot columns, which reuses every artifact of an earlier
  run with the same settings; the next entry describes runs with them. A run's `config` records
  `cells`, `snapshotColumns`, `species`, and the resolved settings of each stage keyword under
  `stages`, in place of the earlier `cellKey`, per-option, and `params` keys. A refusal of
  unmeasured cells names the operation `pipeline.rna`, `pipeline.atac`, or `pipeline.adt` and the
  `cells` remedy.
- A pipeline run's input snapshot freezes each group of cell columns apart. Its `cell_snapshot`
  holds the cell names and the QC columns that filtering reads, and `capture_snapshot`,
  `harmony_snapshot`, `doublet_sample_snapshot`, and `column_snapshot` hold the capture column of
  per-capture cell calling, the Harmony batch columns, the doublet sample columns, and the
  `snapshot_columns`, each written only when the run uses it. Earlier, the cell snapshot also held
  the Harmony batch columns and the snapshot columns, and filtering and the Harmony fit recorded it
  as an input, as per-capture cell calling, new with the recipes, did for its capture column. A run
  with Harmony, snapshot columns, or per-capture cell calling therefore gets new identities for its
  filtered cells and its Harmony fit, and for every artifact computed from them; a per-capture run
  also gets new identities for its capture calls. Where an earlier run with the same settings
  stored the former identities, the first such run computes these artifacts again once; nothing is
  migrated, and the earlier artifacts stay listable and loadable. Runs without Harmony, snapshot
  columns, or per-capture cell calling keep their identities. Runs that differ only in their
  Harmony batch columns or snapshot columns now share their filtered cells and every artifact that
  does not depend on that difference, and per-capture cell calls no longer change with the
  filtering or snapshot settings.
- Pipeline recipes check every stage setting before a run record exists, with the settings function that the stage's method runs, such as `doublet_settings` or `ann_index_settings`, and refuse a value that the method refuses with the method's message after the stage's name. They also check what depends on the store or on other settings: a capture label for every input cell of per-capture cell calling, refusing a missing value or a NaN in a float column; an RNA run's `pca` `dims` below its `hvg` `top_n`, and an ADT run's below its panel's antibodies; an ATAC run's `prevalent_peaks` `top_n` below the assay's number of peaks, and `lsi` `dims` with the first component that `skip_first` leaves out at most `top_n`; and, for `multimodal(method="snn")`, source runs built with one `neighbors` `k`. Such a call raises `TypeError` or `ValueError` and writes nothing, where its stage would otherwise fail after the earlier stages with a failed run recorded, and only limits that depend on the data, such as memory budgets, still fail their stage; `pipeline.run()` failed in its PCA stage when the PCA dimensions were not below the HVG count. An ATAC run's `prevalent_peaks` `top_n` defaults to `min(10000, peaks - 1)`, and its configuration records the resolved `top_n`.
- Pipeline events are reworked. A `PipelineEvent` carries the run ID, recipe, label, stage, stage
  ordinal, number of stages, and time and, as its kind needs, the stage's progress, metrics,
  summary, outputs, reused output keys, warnings, or error; `to_dict()` returns its JSON values.
  The kinds `run_started`, `stage_progress`, `stage_skipped`, `run_completed`, and `run_failed` are
  added, and `pipeline_interrupted` is renamed `run_interrupted`. A run delivers its events to its
  `callback` and to the listeners that `cytearc.pipeline_listener` registers for the runs started
  in its context, and logs and ignores their exceptions. While a stage runs, CyteArc's progress bars
  send `stage_progress` events, even when `configure_output(progress=False)` hides them, at most
  one every 0.25 seconds for each bar besides its first update and the one that reaches its total.
  `configure_output(stdlib=True)` sends CyteArc's log records to the standard-library logger
  `cytearc`, keeping the module, file, line, and function of the call that logged each record and
  loguru's level name, and a record logged during a stage carries `cytearc_run_id` and
  `cytearc_stage`; `configure_output(stdlib=False)` restores stdout or the file that
  `set_verbosity` chose. A
  recipe's `cancel` takes a `cytearc.CancellationToken`. Cancelling the token from any thread stops
  the run at its next checkpoint, records the run as interrupted with the interruption kind
  `"cancelled"`, and raises `cytearc.PipelineCancelled`. The stage that was running is recorded as
  interrupted when the cancellation cut its work short, and as completed when its work had
  finished. A token cancelled before a run starts raises before anything is written, and a signal
  never cancels a token. A signal that arrives after a cancellation does not escalate; only a
  second signal does. The run stops at its next checkpoint and records the first request's kind,
  `"cancelled"`, and once that is written the signal takes its usual effect: its prior handler runs
  or it is raised again, so with the default handlers the call raises `KeyboardInterrupt` or the
  process terminates in place of `PipelineCancelled`.
- `run_interrupted` and `PipelineCancelled.stage` name a stage only when the interruption cut that
  stage's work short. An interruption that a stage notices just after its work finished records the
  stage as completed and emits its `stage_completed`, and then `run_interrupted` with no stage, as
  an interruption between two stages or while a skipped stage is recorded does; `PipelineCancelled`
  then has `stage` None. `run_failed` always names a stage: the stage that failed, or `finalize`
  when completing the run record failed. Callbacks and listeners run in a copy of the caller's
  context, taken before the run's shutdown and cancellation scopes, so a pending stop never
  interrupts the CyteArc work that a callback does.
- Stage records gain the optional fields `summary`, the diagnostics of a completed stage, and
  `warnings`, the warnings logged or issued while the stage ran, at most 50 of at most 512
  characters each. `run.report()` adds `summary["warnings"]`, one entry with its stage for each
  warning, and the markdown report adds a Warnings column and a Diagnostics section. Runs of
  earlier releases still open, report, plot, and export with the recipe name, configuration, and
  stage order that they recorded. Cluster selection also scores LSI coordinates. Run exports handle
  ATAC runs, whose LSI coordinates and their Harmony correction export as `obsm["X_lsi"]` and
  `obsm["X_lsi_harmony"]`, and ADT runs. `matrix="normed"` exports a run's normalized values over
  its feature selection: the highly variable genes of an RNA run, the prevalent peaks of an ATAC
  run, or the panel of an ADT run. A multimodal run exports the raw counts of its first run's assay
  and has no normalized values to export.
- Mapping references and query projections use only their current exact-lineage contracts.
- Label transfer is a saved artifact. `get_target_classes` and `get_target_label_evidence` are
  removed. `mapping.transfer_labels` freezes the reference labels it reads, from a reference column or a
  reference cell-label artifact, into the query datastore as a `reference_labels` artifact and saves
  a `label_transfer` artifact; `mapping.load_label_transfer` loads it without the reference. An abstention is
  a missing label with an `abstentionReason` rather than an `na_val` string, `max_distance` applies
  to the saved labels, and `target_subset` is removed. Evidence renames `isUnknown` to `abstained`
  and adds `candidateLabel` and `nearestDistance`. It no longer repeats the projection's
  `featureCoverage` and `queryScaledDispersion` on every row; read them from
  `mapping.load_result(...).diagnostics`. Conformal sets come from
  `LabelTransferResult.prediction_sets` instead of a `predictionSet` column. `mapping_evidence`,
  `mapping_confusion`, and `mapping_calibration` take the transfer ref instead of a projection,
  reference, and threshold. `mapping_calibration` keeps the transfer's saved rules except the one
  on the swept metric, and without a `chosen_threshold` it marks that rule's own threshold.
  `mapping_confusion` names the abstention column with `abstention_label`. `mapping_score` takes `reference_labels` in place of
  `reference_class_group`. `ExternalArtifactRef` gains `anchor_assay` for an artifact of
  another datastore that is not scoped to the assay its dataset fingerprint describes.
- Integration label metrics are split by input contract. `integration.compute_clisi` and
  `integration.compute_graph_connectivity` use the keyword `annotation_column` for imported cell metadata;
  `clusters.compute_concordance(first, second, metric=...)` compares exact clustering artifacts.
  Their former `label_colname` keywords and column- or array-based concordance inputs are
  unsupported.
- `DataStore.regulons.grn` writes an assay-scoped `grn_adjacencies` artifact with operation `run_grn_inference`: parallel `tf_index`, `target_index`, `importance`, and `correlation` arrays (one row per link with positive importance), a `regulator_index` array of the factors offered to every target, and the method, layout, cell, feature, and regulator digests as attributes. It models raw counts, and `early_stopping` records which out-of-bag improvement ended each fit. `regulons.load_grn` returns a `GrnResult` and checks the cell and regulator digests. `regulons/boosting.py` fits each target in one compiled kernel without the GIL, so `nthreads` threads fit targets at once on one float32 copy of the regulators, each regulator's values in a row of their own, and one copy of each regulator's cells above its lowest value, sorted once by value. A split's gains are sums over those cells, so no node is sorted. The kernel makes scikit-learn 1.9.1's random draws, from a generator of each fit's own, and follows its rules, except that splits that tie go to the regulator drawn first: a split's gain is the squared error that it removes, and gains within 1e-10 of the node's squared error tie. The memory check charges the expression, the regulators and their cells, the links and the fit of each thread (`grn_fit_bytes`); `nthreads` stays an execution setting.
- `DataStore.perturbation.import_guide_calls` writes an assay-scoped, cell-aligned `guide_calls` artifact with operation `import_guide_calls`, whose identity holds the cell selection, the dataset fingerprint, a fingerprint of the guide IDs, the call file's fingerprint, which is the SHA-256 of its bytes, the barcode prefix, and the barcode suffix and pattern, recorded only when given, so imports without them keep their identities. Its canonical `values` label each cell with its one called guide, `"Negative"`, or `"Multiple"`; `n_guides`, `top_guide`, `top_umi`, `top_fraction` and `total_umi` describe each cell's guides; the two-dimensional `guide_codes` and `guide_umis` hold each cell's called guides, padded to the largest number of calls, which planning leaves open with a `None` dimension; and `guides`, one row per guide and not cell-aligned, holds the guide IDs, which a reuse validator checks as `cell_calling` checks `ambient`. The identity records an empty `barcode_prefix` as None, so the two imports reuse each other. Its diagnostics are the join's, which reuse requires: the barcodes that match no cell of the store, which a warning names, and those of cells outside the selection, which a log message names; a reused import reports both again. The import refuses selected cells that one call file cannot reach with the check that the perturbation recipe runs, `_require_call_file_cells` of `datastore._operations.perturbation_guides`. Before it parses the file, `readers.cellranger.protospacer_calls_size` counts the file's rows, `|` separators and bytes in one streamed pass, and the import charges each step to one ledger before it allocates: the guide IDs and the selected cells' positions and IDs as read, the parse of the file and what it parsed, the called guides' positions, the join, which charges its own lookup and its pass over the store's cell IDs beside the matching of the file's barcodes, the padded calls, whose width the most calls of one row bound, the count stream and the save. `perturbation.load_guide_calls` returns a `GuideCalls` record.
- `DataStore.clones.import_clones` writes a datastore-scoped, cell-aligned `clones` artifact with operation `import_clones` from `CloneImportArguments`, whose identity holds the cell selection, `multiple`, and one record per file in canonical order: its format and the columns it reads, the SHA-256 of its bytes and of a matrix's cell and clone lists, its barcode prefix, suffix and pattern, and the namespace of its clone labels, so paths are not part of the identity. `DataStore.clones.from_column` writes the same kind with operation `import_clones_from_column` from `CloneColumnArguments`, whose identity holds the cell selection, the column and a fingerprint of the selected cells' labels. Both store the canonical `values`, each cell's clone label, the int32 `codes` of the clones by rank, -1 for none, the int64 `clone_size`, and `clone_ids` and `clone_sizes`, one row per clone and not cell-aligned, which a reuse validator checks; an import of a source with probabilities adds `clone_probability`. Its diagnostics, the join's, the clone writer's, `fileRows`, `rowsPerFile` and `cellsInSeveralClones`, are required for reuse with the `n_clones` attribute, and hold what its warnings name, barcodes of no cell of the store, files without a row and files whose rows give the selected cells they name no clone, so a reused import gives them again; revision 2 added `rowsPerFile`, so an import of revision 1 is imported anew. `clones.load_clones` returns a `Clones` record; `clones.export_clones`, and the summaries where they find no measured cell with a clone, refuse clones whose import gave no selected cell a clone from its files, or whose cells `multiple="drop"` all left out, through `_require_file_clones`.
- `DataStore.clones.expansion` writes a datastore-scoped, cell-aligned `clonal_expansion` artifact with operation `measure_clonal_expansion` from `ClonalExpansionArguments`, whose identity holds the clones, the label artifact of the groups, the cells measured (the cell selection given, or the clones' cells), the `group_by` columns with the fingerprint of each measured cell's group, and the bounds, of which exactly one kind is recorded. It stores the canonical `values`, each cell's category, the int64 `group_clone_size`, the float64 `group_clone_frequency` and the int32 `group_codes`, with the `labels`, `group_keys` and `key_columns` attributes that reuse requires. `clones.load_expansion` returns a `ClonalExpansion` record; `clones.diversity` and `clones.rarefaction` save nothing.
- `DataStore.clones.fate_bias` writes a datastore-scoped, cell-aligned `clone_fate_bias` artifact with operation `measure_clone_fate_bias` from `CloneFateBiasArguments`, whose identity holds the clones, the label artifact of the fates, the early cells as its `cell_selection`, the late cells, and the `group_by` columns with the fingerprint of each late cell's fate. It stores the canonical `values`, each early cell's dominant fate, the int32 `codes` and `fate_codes`, the int64 `n_late_cells` and the float64 `fractions`, one column per fate, and, not cell-aligned, `clone_codes`, `clone_early_cells`, `clone_fate_cells`, `clone_p_values` and `clone_q_values`, one row per clone with late cells, and `fate_cells`, one row per fate, which a reuse validator checks, with the `group_keys` and `key_columns` attributes that reuse requires. `clones.load_fate_bias` returns a `CloneFateBias` record; `clones.coupling` saves nothing.
- `DataStore.repertoire.import_receptors` writes a datastore-scoped, cell-aligned `immune_receptors` artifact with operation `import_immune_receptors` from `ImmuneReceptorImportArguments`, whose identity holds the cell selection, `productive_only`, and one record per contig file in canonical order: its format, the SHA-256 of its bytes and its barcode prefix, suffix and pattern, so paths are not part of the identity. Its canonical `values` hold each cell's receptor type, and `receptor_subtype`, `chain_pairing`, `multichain`, `n_vj`, `n_vdj` and `n_contigs` the other per-cell values; `chain_slots`, one row per cell and four columns, holds the contig in each chain slot, and the `contig_*` arrays, one row per contig or per distinct text value, are not cell-aligned. Its `fields` attribute, which a reuse validator checks against the stored arrays, and its diagnostics, the join's, `fileContigs`, `contigsPerFile`, `unmatchedContigs` and `cellsWithChain`, are required for reuse, so a reused import gives its warnings about unmatched barcodes and about files without a contig again. `repertoire.load_receptors` returns an `ImmuneReceptors` record, and the calls that read contigs refuse receptors whose import read no contig through `_require_file_contigs`, after `_receptor_group` opens them.
- `DataStore.clones.barcode_clones` writes a datastore-scoped, cell-aligned `clones` artifact with operation `call_barcode_clones` from `BarcodeCloneArguments`, whose identity holds the `lineage_barcodes` artifact, the fingerprint of each barcoded cell's `within` labels, the fingerprint of the allowlist's sorted distinct barcodes, and the resolved rules: the preset, `min_reads`, `max_distance`, `metric`, `min_umis`, `min_fraction`, `barcodes_per_cell`, `method`, `similarity`, one number or the pair within and across libraries, `inclusive`, `prune`, `doublets`, `min_size`, `within` and `trex_rules`. Its cell selection is the barcodes'. It stores the arrays of every `clones` artifact, with `n_barcodes` and `doublet`, and the `n_clones`, `library_units` and `diagnostics` attributes that reuse requires, the diagnostics counting what each rule removed; `load_clones` reads `diagnostics` into the `Clones` record, whose field stays empty for other clone sources. When it gives no cell a clone, the clone summaries and `export_clones` read the diagnostics of its `lineage_barcodes` artifact to refuse it, naming the cause when the barcodes give no selected cell a barcode.
- `DataStore.clones.allele_clones` writes a datastore-scoped, cell-aligned `clones` artifact with operation `call_allele_clones` from `AlleleCloneArguments`, whose identity holds the `lineage_alleles` artifact, the fingerprint of each edited cell's `within` labels, the fingerprint of each character's bank, its sorted alleles with their frequencies and samples, or None when the frequencies come from the cells, and the rules: `method`, `max_frequency`, `max_samples`, `max_alleles`, `fdr` for `method="p_clonal"` only, and `within`. Its cell selection is the alleles'. It stores the arrays of every `clones` artifact, with `n_alleles`, and the `n_clones`, `bank_coverage` and `diagnostics` attributes that reuse requires, the diagnostics counting what each rule removed.
- `DataStore.clones.import_alleles` writes a datastore-scoped, cell-aligned `lineage_alleles` artifact with operation `import_recorder_alleles` from `RecorderAlleleImportArguments`, whose identity holds the cell selection and one record per allele file in canonical order: its format, its one integration or the slots of its shorter integrations, the columns it reads, the SHA-256 of its bytes, or of every file of a `.zarr` store, and of the files read beside it, and its barcode prefix, suffix and pattern. Paths are not part of the identity. Its canonical `n_edits` and `n_integrations` and `n_records` are the per-cell values; the `record_*` arrays, one row per site of an allele row, or per distinct integration, site or allele, are not cell-aligned. Its `fields` and `states` attributes, which a reuse validator checks against the stored arrays, `files` and its diagnostics, the join's, `fileRows`, `rowsPerFile`, `unmatchedRows`, `slotsBeyondLength` and `rowsWithoutIntegration`, are required for reuse, so a reused import gives its warnings again. `clones.load_alleles` returns a `LineageAlleles` record, and `clones.export_characters` writes a character matrix and saves nothing.
- `DataStore.clones.import_barcodes` writes a datastore-scoped, cell-aligned `lineage_barcodes` artifact with operation `import_lineage_barcodes` from `LineageBarcodeImportArguments`, whose identity holds the cell selection and one record per barcode file in canonical order: its format, the level of its rows, the columns it reads and its library, the SHA-256 of its bytes and its barcode prefix, suffix and pattern; or, with `from_assay`, one record of the assay's name, library, dataset fingerprint and feature IDs. Paths are not part of the identity. Its canonical `n_barcodes` and `n_umis`, `n_reads` and `n_records` are the per-cell values; the `record_*` arrays, one row per molecule or pair, or per distinct barcode or UMI, are not cell-aligned. Its `fields` attribute, which a reuse validator checks against the stored arrays, `libraries` and its diagnostics, the join's, `fileRows`, `rowsPerFile`, `unmatchedRows` and `emptyRows`, are required for reuse, so a reused import gives its warnings about unmatched barcodes and, for files, about files without a row and files whose rows give no selected cell a barcode again. `clones.load_barcodes` returns a `LineageBarcodes` record.
- `DataStore.variants.import_counts` writes a datastore-scoped, cell-aligned `variant_counts` artifact with operation `import_variant_counts` from `VariantCountImportArguments`, whose identity holds the cell selection, the count unit, `swap_strands`, and one record per source in canonical order: its format, the SHA-256 of each file it reads by role, its barcode prefix, suffix and pattern, and what the reader notes about it, such as the strands it swapped or the variants that a Tapestri or DAb-seq import adds to the passing ones, counted and named by the SHA-256 of their names, so paths, and how `include_variants` names the variants, are not part of the identity. Its canonical `mean_depth`, `n_covered_sites` and `listed` hold a row per cell; its sites, alleles, depth, counts and calls are long arrays that a reuse validator checks, with offsets of `n_cells + 1` rows that give each cell's rows. Reuse also requires the `format`, `count_unit`, `depth_definition`, `count_fields` and `contigs` attributes and the import's barcode counts, so a reused import warns as the first one did. `variants.load_counts` returns a `VariantCounts` record.
- `DataStore.variants.informative` writes a datastore-scoped `variant_selection` artifact with operation `select_informative_variants` from `VariantSelectionArguments`, whose identity holds the counts, the cell selection given as `cell_selection` or None, the preset, each threshold as resolved from the preset and the arguments, and the sorted mask names. It holds one row per variant that a chosen cell shows, which a reuse validator checks for equal lengths: `variant_alleles`, `informative`, `masked` and the statistics, those of strands and qualities only for counts that hold them. Statistics stream the depth and count rows of the chosen cells in bands that `_variant_bands` reads together, so memory follows the alleles rather than the cells. `variants.load_informative` returns a `VariantSelection` record, whose preset, thresholds and masks come from those provenance parameters, their one home. `DataStore.variants.frequency_clones` writes a `clones` artifact with operation `call_frequency_clones` from `FrequencyCloneArguments`, whose identity holds the counts' cell selection, the selection, the fingerprint of the `within` columns' labels, `n_neighbors`, `resolution`, `within`, and the fixed Leiden seed and pruning of the shared-neighbor graph; it reads the counts that the selection scored. It holds the informative variants' allele frequencies of the scored cells in memory, checked against the budget, and writes the `clones` arrays through `datastore._operations.clone_artifacts`, the allowed operation helper that plans and writes the artifact for every clone source. `DataStore.variants.genotypes` writes a datastore-scoped, cell-aligned `variant_genotypes` artifact with operation `call_variant_genotypes` from `VariantGenotypeArguments`, whose identity holds the counts' cell selection, the counts, the method, the genotyped sites, their alleles and the method's rules as resolved, which `variants.load_genotypes` reads back as the record's `method` and `rules`. It reads the counts' depth, counts or calls in bands of cells through `_variant_bands` and appends each band's calls, sorted by cell, to long arrays that `call_offsets` delimits. `DataStore.variants.genotype_clones` writes a `clones` artifact with operation `call_genotype_clones` from `GenotypeCloneArguments`, whose identity holds the genotypes' cell selection, the genotypes, the chosen sites, the `within` columns with the fingerprint of their labels, the method and, for `"likelihood"`, its rules and the priors and error caps of its model, or, for `"exact"`, the fixed settings of `clones.calling.set_clones`; it reads the calls in bands into packed bits, codes the `within` groups through `datastore._operations.cell_groups`, calls `variants.genotype_clones._likelihood_clones` on each group or `set_clones` on every cell, and writes through `clone_artifacts`. `_likelihood_clones` records a search that stops splitting at `MAX_CLONES` clones without the warning that `likelihood_clones` logs for its direct callers; the operation saves the capped searches as the `cappedSearches` and `cellsInCappedSearches` diagnostics and warns from them when it computes or reuses the clones.
- `DataStore.clones.import_phylogeny` writes a datastore-scoped `cell_phylogeny` artifact with operation `import_phylogeny` from `PhylogenyImportArguments`, whose identity holds the cell selection, `time_unit`, and one record per tree file in canonical order: its format, the SHA-256 of its bytes (of every file below a Zarr store's directory, each with its path), its barcode prefix, suffix and pattern, and the name its trees take from the file's name, so paths are not part of the identity. The artifact is not cell-aligned: it holds one row per node, the trees in the natural order of their names and each in preorder, with the int64 `parent` (-1 for a root), the float64 `time` (NaN where unknown), the text `names` and the int64 `cells` (the selected cell that a leaf names, as its position in the selection, -1 for none); and one row per tree with `tree_names`, `tree_unique_names` (whether every node of the tree has a name of its own), `tree_earliest_leaf_time` and `tree_latest_leaf_time`, and `tree_offsets`, where each tree's nodes start, with the end. Its `time_unit`, `n_trees`, `n_nodes` and `n_leaves` attributes describe the forest beside its diagnostics, the join's, `cellsInNoTree`, `unnamedLeaves` and `leafTimeSpread`, which reuse requires with `time_unit`, and a reuse validator checks that the node arrays and the tree arrays agree. `DataStore.clones.phylogeny_clones` writes a `clones` artifact with operation `cut_phylogeny_clones` from `PhylogenyCloneArguments`, whose inputs are the phylogeny and its cell selection and whose parameters are `time` and `depth`, one of them None, with the arrays of imported clones, the `n_clones` and `time_unit` attributes, and the clone writer's diagnostics with `cellsBeforeCut`, from which it warns when it cuts and when it reuses a cut. `clones.load_phylogeny` returns a `CellPhylogeny` record. `DataStore.plots.phylogeny` draws a cut through the store's `_phylogeny_figure`, which finds the phylogeny and the cut in the clones' provenance, reads the node arrays and the clones' codes, collapses them through `clones.phylogeny.collapse_phylogeny` and checks the drawing's bytes, which `plotting/phylogenies.py` states, all on one memory ledger.
- `DataStore.perturbation.call_guides` calls guides from the counts of the guide assay and plans both of its artifacts before it reads any count. The fitted methods, `poisson_gaussian` and `gaussian`, plan an assay-scoped `guide_thresholds` artifact with operation `fit_guide_thresholds` from `GuideThresholdArguments`, whose inputs are the cell selection, the dataset fingerprint, the guide-ID fingerprint and the fingerprint of each selected cell's sample (None without `sample_column`), and whose parameters are `method` and `sample_columns`. The `guide_thresholds` artifact is not cell-aligned: it holds the samples x guides arrays `status`, `threshold`, `n_umi_cells`, `max_umi`, `iterations` and the fitted parameters of the method, `n_cells` for each sample, the guide IDs in `guides`, and each guide's histogram in each sample as `histogram_offsets`, `histogram_counts` and `histogram_cells`; its `samples` and `status_names` attributes name the rows and the status codes, and a reuse validator checks the guides and that the offsets end at the length of the histograms. The calls are a `guide_calls` artifact with operation `call_guides` from `GuideCallArguments` and the arrays of an imported one. The inputs of the calls are the cell selection, the dataset and guide-ID fingerprints, and the `guide_thresholds` artifact, None for `fixed` and `top_guide`; their parameters are `method`, the resolved `min_umi` and, for `top_guide` only, the resolved `fraction_threshold`. `min_umi` and `fraction_threshold` belong to the calls, so another value plans new calls on the same fits. The calls save their diagnostics: `guideFits`; `fitsCallingNoCell`, the fits whose status is not `"fitted"`; `fitsNoCells`, `fitsTooSparse`, `fitsNoFit` and `fitsNoPositive`, those of each such status; and `fitCallingNoCellExamples`, up to five of them, all read from the statuses of the fits that the calls computed or reused, and None and empty for `fixed` and `top_guide`; and `cellsWithCall` and `cellsWithSeveralGuides`. The fits save none, so new calls reuse saved fits. After the plan, computed or reused, the calls warn through `warn_diagnostics` of fits that call no cell and, with `gaussian`, of a majority of called cells with several guides. `metadata.selection.sample_codes`, moved there from the doublet operation, groups the selected cells into samples by their labels and fingerprints each cell's sample for `qc.doublets` and `call_guides`. The fits run on the store's `nthreads` Numba threads, and Numba's previous thread count is restored afterwards. The histograms hold the dense counts, a buffer of the larger counts and 32 bytes for each distinct count, as `perturbation.histograms.histogram_bytes` counts them, and the distinct counts are known only once the counts are read. `call_guides` charges each step to one ledger: the guide IDs, the selected cells' positions, their samples as `metadata.selection.sample_codes` numbers them, and before the first read the least that the histograms hold beside a block of the rows of a stored chunk of counts. The counts then stream in such blocks, the histograms take the rest and charge the ledger as they grow, and `guide_count_histograms` raises `HistogramMemoryError`, the ledger's `MemoryBudgetError` with the distinct counts that the histograms hold, dense and larger, before an allocation would take more; `call_guides` then names the budget at which the histograms get those bytes, or, when a merge stops them while rows remain, the error's `estimated_needed_bytes`. Each sample has histograms of its own, so each sample's distinct counts, dense and larger, are scaled from its rows read to its cells, with at most `DENSE_COUNTS` dense counts per histogram, and a sample not read yet takes the counts of the sample read most, scaled up only where it has more cells than those rows; at those counts the estimate is the larger of what a later merge holds, the buffer and 32 bytes per larger count, and what the assembly holds. The distinct counts and the estimate are computed only when the ledger refuses. A rerun at that budget gets past the histograms unless the cells read later hold more distinct counts per cell than those read, as a deeper-sequenced sample stored after the others can. The last merge of the larger counts also checks the assembly after it, so that one refusal names what both need. The calling pass is charged before it reads a count: each cell's detected guides, the assay's `nFeatures` cell column, bound its calls and the padded width under `fixed` and the fitted methods, whose fits count the calls, and `top_guide` makes at most one call per cell. The fits are saved once the calls that they make, their padding and their save have passed the budget, so that a refused call writes nothing. `perturbation.load_guide_thresholds` returns a `GuideThresholds` record, read through the calls or from the `guide_thresholds` artifact.
- `DataStore.perturbation.labels` labels the cells of a `guide_calls` artifact by the genes that their called guides target and writes an assay-scoped, cell-aligned `perturbation_labels` artifact with operation `label_perturbations` from `PerturbationLabelArguments`. Its inputs are the cell selection of the calls, the `guide_calls` artifact, and a fingerprint of every guide's target in assay order, resolved from `target_column` and `targets`, so the identity follows the resolved targets rather than how they were given; its parameters are the controls, sorted without repeats, and the policy. Its canonical `values` hold each cell's label: `"Negative"`, `"control"`, the gene, or `"Multiple"`, which `policy="combinations"` replaces with the genes joined by `"+"`. `guide_label` copies the labels of the calls; `is_control` and `n_targets` describe each cell's targets; and the two-dimensional `target_codes` holds each cell's genes as positions in `targets`, ascending and padded with -1 to the largest number of genes, which planning leaves open with a `None` dimension. `targets` (the distinct target names, sorted, controls included), `target_is_control` and `guide_target_codes` (each guide's position in `targets`, or -1) are not cell-aligned, and a reuse validator checks the shapes of `targets` and `guide_target_codes`. A target that is not a control and equals `"control"`, `"Negative"` or `"Multiple"`, or under `"combinations"` holds `"+"`, a control that no guide has, and a called guide without a target raise `ValueError`, and nothing is written; a control target may take a reserved name or hold `"+"`, since control targets never become labels. Labeling charges each step to one ledger before it allocates: the guide IDs and the target column as read, the calls' guide codes and the flags that check their targets, what `perturbation.labels.label_memory_bytes` counts for the labels, with joined labels as long as `longest_label` allows, the calls' labels and the write of the artifact. Labeling reads the calls and the guide assay's target column, not the counts, so it does not check assay membership. `perturbation.load_labels` returns a `PerturbationLabels` record.
- `DataStore.perturbation.efficiency` compares each target gene of a `perturbation_labels` artifact, or with `by="guide"` each guide's target gene, between the cells that carry the perturbation alone and the `"control"` cells, and writes a `perturbation_efficiency` artifact with operation `measure_perturbation_efficiency` from `PerturbationEfficiencyArguments`, scoped to the expression assay `from_assay` rather than to the guide assay of the labels. Its inputs are the labels, the dataset fingerprint of the expression assay, and a fingerprint of each row's name beside the ID of the feature matched to its target, so the identity follows the matches rather than `id_column`; its parameter is `by`. A target matches the feature whose ID its guides give in `id_column`, when they give one ID and the expression assay's feature IDs are unique, and otherwise the one feature whose name equals the target. The artifact is not cell-aligned. It holds one row per target that is not a control, in the sorted order of the labels' `targets`, or one row per guide of such a target, in assay order: `names`, `targets`, `features` (the matched feature ID, empty without one), `status` (positions in its `status_names` attribute), `n_cells`, `n_control_cells`, and the floating-point `mean_umi`, `control_mean_umi`, `mean_expression`, `control_mean_expression`, `remaining_fraction`, `log2_fold_change`, `p_value` and `adjusted_p_value`. Its `by` attribute names the rows, and reuse requires the names, status, count and floating-point arrays with one entry per row and the same `status_names` and `by`. The compared cells are found a block of labeled cells at a time, so that only their arrays grow with the cells, and only their matched genes are read, through `assay.normalization.feature_value_blocks`, after one memory check that covers the whole call: the reads of the feature columns, finding the compared cells, the counts gathered beside one block of the count stream, as `ChunkedArray.stream_bytes` counts it, and what `perturbation.efficiency.efficiency_memory_bytes` counts for the comparison. Each cell is scaled to the median library size of the compared cells that hold a UMI. Labels without a control cell, and compared cells without a UMI of the expression assay, raise `ValueError`, and nothing is written; a row whose target matches no feature keeps the status `"no_feature"`. The table saves its diagnostics, `rowsWithoutFeature` and up to five of those rows in `rowWithoutFeatureExamples`, which the identity determines, since its fingerprint records each row's match, and warns from them when measured and when reused. `perturbation.load_efficiency` returns a `PerturbationEfficiency` record. `efficiency` and `edistance` read the rows and the compared cells through the same helpers, `_label_rows` and `_compared_cells` of `perturbation_store`, which reads each cell's row from its first target code, or by guide from its first guide code in the calls, a block of cells at a time.
- `DataStore.perturbation.edistance` measures, for each target of a `perturbation_labels` artifact or with `by="guide"` each guide, the E-distance between the cells that carry the perturbation alone and the `"control"` cells in a coordinate artifact of a kind in `graph.feature_projection.NATIVE_COORDINATE_KINDS`, and writes a `perturbation_edistance` artifact with operation `measure_edistance` from `PerturbationEDistanceArguments`, scoped to the assay of the coordinates. Its inputs are the labels and the coordinates; its parameters are `by`, `n_permutations` and `random_seed`. The compared cells of the labels are found in the cell selection of the coordinates, and those without coordinates are left out and counted in a log message. The artifact is not cell-aligned. It holds one row per target that is not a control, or per guide of such a target, in the order that efficiency uses: `names`, `targets`, `status` (positions in its `status_names` attribute), `n_cells`, `n_control_cells`, and the floating-point `edistance`, `p_value` and `adjusted_p_value`. Its `by` attribute names the rows, and reuse requires the status, count and floating-point arrays with one entry per row and the same `status_names` and `by`. The compared cells are found a block of labeled cells at a time and placed among the cells of the coordinates a block of their selection at a time, so that only their arrays grow with the cells, and only their coordinates are read, as float64 and one chunk of rows at a time. One memory check comes before that read and takes the largest of what checking the cell order of imported coordinates holds, a band of the cell IDs as read and as selected; what finding and placing the compared cells holds; what reading holds, 8 bytes for each compared cell and dimension, 17 bytes for each compared cell, and the chunk that one read holds as `metadata.rows.array_row_selection_parts` counts it; and what the measurement holds, 16 bytes for each compared cell and dimension, 41 bytes for each compared cell and 128 bytes for each row, plus, for each thread that tests a row, and no more threads than rows are tested, one block of at most `n_permutations` permutations of the smaller group of the largest row, up to 8 MiB or one permutation when that is larger, and 9 bytes for each control cell. Each thread fills its block again for each block of permutations, takes the next row when it finishes one, and writes the row's results into the table, so that nothing else grows with the rows. Labels without a control cell, and fewer than two control cells with coordinates, raise `ValueError`, and nothing is written. Each row draws its permutations from a generator seeded with `random_seed` and the row, so the table does not depend on `nthreads`. `perturbation.load_edistance` returns a `PerturbationEDistance` record.
- `DataStore.perturbation.signature` computes Mixscape's perturbation signature of every cell of a coordinate artifact against its nearest `"control"` cells of a `perturbation_labels` artifact, and writes an assay-scoped `perturbation_signature` artifact with operation `compute_perturbation_signature` from `PerturbationSignatureArguments`, scoped to the assay of `features`, which default to the feature selection in the coordinates' lineage. Its inputs are the labels, the coordinates, the feature selection, the dataset fingerprint of the expression assay, the fingerprint of each cell's sample (None without `sample_column`) and, as for cell data, the coordinates' cell selection; its parameters are `dims`, `n_neighbors`, `sample_columns` and `scale_factor`. It holds `values`, a float32 cells x features array written in row bands by `storage.sharding.write_dense_from_row_batches`; `neighbors`, each cell's nearest controls as positions among its cells; `is_control`; `samples`, codes into its `sample_names` attribute; and `features`, the physical feature indices, which a reuse validator checks with the sample names. The neighbors are found within each sample over the first `dims` coordinates, in blocks of cells that `perturbation.signature.nearest_controls` sizes from the memory left, as `nearest_control_bytes` counts them; the controls' scaled counts are held in memory, and every cell's raw counts of the features are streamed through `assay.normalization.feature_value_blocks` beside the writer's band of at most 8 MiB, the height of the stored row bands. The memory check covers the largest step: the coordinates as read, the search with blocks of one cell, the control cells' read, every cell's read beside the writer's band, and the neighbors as written; each read counts one block of a stored chunk of rows with its decode, as `ChunkedArray.stream_bytes` does. The kind is not listed in `CELL_VALUE_NAMES`, so cell readers refuse it. `perturbation.load_signature` reads the values a stored row band at a time, every feature of it, and its memory check covers the values read, one band and the IDs of the cells and their neighbors as text in the frames; it returns a `PerturbationSignature` record.
- `DataStore.perturbation.mixscape` writes a cell-aligned `mixscape_classes` artifact with operation `run_mixscape` from `MixscapeArguments`, scoped to the signature's assay and aligned to the signature's cell selection. Its inputs are the signature, the dataset fingerprint of the assay and the fingerprint of each cell's split (None without `split_column`); its parameters are `split_columns`, `min_de_genes`, `min_cells`, `logfc_threshold`, `min_fraction`, `p_value_cutoff`, `scale`, `max_iterations` and `perturbation_type`. Each cell's label and single target come from the signature's labels. One streamed pass over bands of every feature, for the cells of the targets and the control groups, finds the DE genes: in each band, each group's sums of normalized counts and detected cells give each target and split's tested genes, which the Wilcoxon tests then compare in the same band with the control cells of the split, whose sorted values serve every target of the split. The signatures of DE genes outside the signature's features are computed from its stored neighbors. The per-cell arrays are `values`, `global_class`, `posterior`, `score` and `splits`, with `split_names` and `status_names` attributes; the per-row arrays, one row per target and split ordered by target, are `targets`, `row_splits`, `status`, `n_cells`, `n_ko`, `n_de_genes`, `iterations`, `converged`, the mixture's `control_mean`, `control_sd`, `perturbed_mean`, `perturbed_sd` and `perturbed_weight`, and the DE genes as `de_offsets` into `de_features`, which a reuse validator checks with the split names. The first memory check covers one feature's values, the control cells' sorted values, the groups' sums and the read of its counts beside the cells' labels, classes and neighbors, and the classes as written; the DE pass reads bands of features that leave room for their read. Each batch of targets is checked before its read: its float32 signatures, read a stored row band at a time, one DE gene outside the signature's features with its values, signatures and read, and its largest classification. `perturbation.load_mixscape` returns a `MixscapeResult` record.
- `DataStore.perturbation.associations` writes a `perturbation_associations` artifact with operation `test_perturbation_associations` from `PerturbationAssociationArguments`, scoped to the expression assay. Its inputs are the labels, the dataset fingerprint of the assay, the feature selection of trans pairs, fingerprints of explicit pairs and positive controls as target and feature IDs, and the fingerprints of each tested cell's sample and covariates (None without them); its parameters are `integration`, `moi`, the `resampling` resolved from None, `side`, `n_resamples`, `stage_threshold`, `approximation`, `min_nonzero`, the requested `n_calibration_pairs`, `alpha`, `seed`, `sample_columns` and `covariate_columns`. At low MOI the tested cells are the control cells of the labels, then the cells that carry each tested target, or with `integration="singleton"` each guide, alone. One streamed pass over the tested features, every feature of the assay when a calibration check runs, counts each feature's cells with counts in each tested row, each control guide and the other control cells, from which every pair's QC follows; the counts are held as float32 for the tests when they fit half the memory left and leave room for a feature's read, and otherwise read again in bands, and the reads leave room for the held counts; the bands of both passes leave room for their read. The memory check covers each labeled and tested cell's arrays, the treatment cells of every group, the QC counts, every pair's arrays, with at most as many calibration pairs as requested or as the discovery pairs, each thread's buffers of one pair's fit, one group's random sets of the largest round, and twice the second round's statistics, which a working copy no larger than them joins, or one feature's read when that is larger; the counts and the inputs of the tests are released before the tables are written. Only the control cells' guide labels are read, as guide codes. The artifact is not cell-aligned: it holds one row per pair, the discovery, then the calibration, then the positive-control pairs, with `sets`, `groups` (the pair's group of treatment cells), `features`, `n_cells`, `n_control_cells`, `n_nonzero_cells`, `n_nonzero_control_cells`, `pass_qc`, `significant`, `stage` and the floating-point `z`, `p_value`, `adjusted_p_value`, `log2_fold_change`, `se_log2_fold_change`, `skew_location`, `skew_scale` and `skew_shape`; one row per group, the tested rows and then the calibration groups, with `group_targets` and `group_guides`, so that each name is stored once; and `set_names` and `calibration_group_size` attributes. Its diagnostics are `calibrationStatus` (`"checked"`, `"off"`, or why no check ran), `controlGuides`, `calibrationGrade`, `falseDiscoveries`, `negativeControlPairs`, and `rowsWithoutStatistic` and `calibrationGroupsWithoutStatistic` (the tested rows and calibration groups whose pairs pass QC without a statistic, with `stage` 0) with up to five of each in `rowWithoutStatisticExamples` and `calibrationGroupWithoutStatisticExamples`; the tests warn from them through `warn_diagnostics` when computed and when reused, and `load_associations` and the stage summary read the grade, the false discoveries and the status from them. The identity records the positive pairs, which a table of the same pairs shares with `positive_controls="targets"`, so the targets without a feature for a positive control are not a diagnostic: the call names them in a warning after its checks and before it plans. Every group draws its random sets from a generator keyed by `seed`, the group and the round, so the tests do not depend on `nthreads` or the memory budget. With `moi="high"`, every labeled cell is tested: each tested row's group holds the cells whose `target_codes` hold its target, or whose called `guide_codes` hold its guide, and each calibration group the cells that carry any of its control guides, from the control guides called in any labeled cell; `perturbation.high_moi.code_counts` counts each code's cells before the memory check and `cells_by_code` places them after it, both from the stored codes a chunk at a time; the covariates add the guide assay's `_nFeatures` and `_nCounts`, which its dataset fingerprint covers through the labels' calls. One streamed pass counts, with `perturbation.high_moi.nonzero_group_counts`, each row's expressing cells over the features of its pairs and each calibration group's over every feature, and each pair's comparison cells are the total less the group's. The groups of the tested pairs keep their codes for `complement_tests`, which takes bands of genes sized by the memory left beside each labeled cell's arrays, the groups, every pair's arrays, each thread's conditional sets and copy of a group's genes, and twice the second round's statistics, or, while a band's counts are read, their read; the counts are held as float32 when they fit half of it and leave room for a feature's read. The memory check also covers, in place of the tests' share, the groups' placement: one stored chunk of codes as stored, decoded and read, the control guides' cells, and the merge of one calibration group's guides. `perturbation.load_associations` returns a `PerturbationAssociations` record, with the `moi` and `resampling` of the parameters.
- `DataStore.perturbation.profiles` writes a `perturbation_profiles` artifact with operation `compute_perturbation_profiles` from `PerturbationProfileArguments`, scoped to the assay of its feature selection. Its inputs are the labels, a `perturbation_labels` or `mixscape_classes` artifact, the feature selection, the dataset fingerprint of the assay, the fingerprint of the sample of each cell it reads (None for one sample), and the fingerprint of each profiled row's masked target feature (None without masking); its parameters are `by`, `min_cells`, `mask_targets` and `sample_columns`. The rows are the targets that are not controls, or with `by="guide"` every guide with a target, control guides included; with Mixscape classes, only the knocked-out cells of a row that is not a control guide count, among the cells of the classes. Each cell's depth is the `<assay>_nCounts` row sum of its stored counts. The control cells and then the cells of the profiled rows are read in bands of features whose float64 sums and moments, with the read of their counts, fit the memory budget beside the float32 profiles and each sample's control statistics, and the memory check covers a band of one feature; a sample with fewer than 2 control cells is refused. The artifact is not cell-aligned: it holds `values` (rows x features, float32), `perturbations`, `targets`, `is_control`, `n_cells` and `masked_features` (the assay position of each row's masked feature, -1 for none) for the profiled rows, `left_out`, `left_out_targets` and `left_out_n_cells` for the rows under `min_cells`, `features` (assay positions), `n_zero_sd`, `n_control_cells`, `control_mean` and `control_sd` (samples x features), and a `sample_names` attribute. Its diagnostics are `leftOutPerturbations`, the rows under `min_cells`, and up to five of them with their cells in `leftOutPerturbationExamples`, from which the profiles warn when computed and when reused. `perturbation.load_profiles` returns a `PerturbationProfiles` record.
- `DataStore.perturbation.cluster` writes a `perturbation_clusters` artifact with operation `cluster_perturbations` from `PerturbationClusterArguments`, scoped to the assay of the profiles. Its inputs are the profiles and the fingerprint of the clustered names (None when every profile is clustered, named or not); its parameters are `metric`, `min_cluster_size`, `min_samples`, `selection` and `seed`. The memory check covers the float32 profiles read, 4 P F bytes for P perturbations in F features, and the peak of `perturbation.clusters.cluster_memory_bytes`, the largest of 16 P² + 16 P F bytes while the distances are computed, 36 P² + 8 P F while HDBSCAN and the linkage run, and 8 P² + 56 P F + 384 F while the layout's PCA runs, the last term for four float64 matrices of F x 12 from scikit-learn's randomized solver; the last is the largest once F exceeds about 7P/12. The artifact holds `perturbations`, `cluster`, `probability`, `order` (positions in leaf order) and `embedding` (rows x 2, float32). `perturbation.load_clusters` computes the distances again from the recorded profiles and returns a `PerturbationClusters` record.
- `DataStore.pipeline.perturbation` records runs of the recipe `"perturbation"`, whose `assay` is the RNA assay and whose cells were measured by the RNA and the guide assay, as the operation `pipeline.perturbation` checks. It adds no artifact kind: its stages call `DataStore.perturbation.call_guides` or `import_guide_calls`, `labels`, `efficiency`, `edistance`, `signature`, `mixscape`, `associations`, `profiles` and `cluster` with the run's refs and settings, so they record the provenance of those calls, and the stages before them are the RNA recipe's. Its outputs are those of the RNA recipe's head with `guide_thresholds`, `guide_calls`, `perturbation_labels`, `efficiency`, `edistance`, `signature`, `mixscape`, `associations`, `profiles` and `perturbation_clusters`; its `config` adds `guideAssay` and `profileLabels`, the output whose cells the profiles average. Its cell view holds `guide_call`, the `values` of the guide calls, and `perturbation_label` and `is_control`, the `values` and `is_control` of the labels, which belong to the guide assay and record the run's analysis cell selection, beside Mixscape's `mixscape_class` and `mixscape_posterior`; the recipe reserves all five names from `snapshot_columns`. Its stage summaries read the per-row tables whole and the per-cell and per-pair arrays in bounded blocks.
- `enrichment_scores` artifacts gain the `chromvar` method, written by `scores.chromvar` with
  operation `run_chromvar` on an ATAC assay. Its `scores` are chromVAR z-scores and may hold NaN
  for a cell that expects fewer than one fragment in a set; a `deviations` array of the same
  shape holds the bias-corrected deviations, and `background_index` (selected peaks by
  iterations, physical indices) holds the drawn background peaks. `gc_digest` records the GC
  content of the selected peaks as an input. `scores.load` accepts ATAC assays for this method,
  and `EnrichmentResult.deviations` is set only for it. WAGGR and AUCell artifacts are
  unchanged.
- Derived assays are published atomically. `add_grouped_assay` and `add_melded_assay` stage the
  assay under a `cytearc:pending_assay` marker and remove what they created when an error stops them.
  Counts written by `create_zarr_count_assay` carry `complete=False` until they are finalized. A
  pending group left by a hard kill, an interruption, or a failed publication write blocks its name
  in every workspace, and repack refuses it, until `DataStore.discard_interrupted_assay` removes it.
- Ambient RNA results are artifacts and a derived assay. `qc.ambient_profile` writes an
  assay-scoped `ambient_profile` artifact (operation `estimate_ambient_profile`) of the summed
  `counts` and the `fraction` of each feature over its empty droplets, which records the dataset
  fingerprint and either the `empty_droplets` selection or the `total_counts` range.
  `qc.ambient_contamination` writes a cell-aligned `ambient_contamination` artifact (operation
  `estimate_ambient_contamination`) whose `values` are each cell's contamination fraction, with
  per-gene-set evidence arrays and the global, gene-set, and cluster estimates as attributes.
  `qc.correct_ambient` publishes a derived RNA assay with `countsT` through the derived-assay
  transaction, which can now write a membership mask: the assay measures only the estimated cells,
  and its attributes record the source assay, both artifacts, and the `random_seed` of its
  rounding. Each gene's removal is rounded at random by systematic sampling, with one draw per cell
  keyed by the seed and the cell's row in the store, so the counts do not depend on the row bands
  and another seed gives another assay identity. Nothing earlier changes.
- Mounted targets resolve their source's artifacts read only. A mount lists, loads, traces, and
  reuses the complete artifacts of its identity-checked source after its own, so a recipe that matches saved
  provenance reuses the source's results instead of recomputing them, and labels and embeddings
  imported into the source, such as the CyteBase `X_umap`, are visible on the mount. Nothing is
  migrated because no record changes: `ArtifactRef` stays a location-free name with a random ID,
  provenance and run records are unchanged, and `ExternalArtifactRef` stays the cross-dataset
  identity. Every write goes to the target, and a write inside a source artifact group raises
  `PermissionError`. Pipeline runs and their labels stay per store. The `matrixSource` top level is
  exact (`location`, `workspace`, `assays`), so a mount record with any other field fails to open
  and asks for a fresh target. `repack_zarr` reads a mount through the same namespace and writes a
  self-contained store. A read-only open of an unprepared store, such as the source that
  `mount_datastore` opens, asks for one writable open instead of a rebuild. `local_cache` follows
  the store that holds the normalized artifact rather than the datastore location, so a local mount
  stages a normalized artifact that it reuses from a remote source and never one that the target
  holds; staging on stores that are not mounts is unchanged.
- A mount opens its source with `source_storage_options`, which `mount_datastore`, `DataStore`, and `repack_store` take, and with the target's `storage_options` when they are None, as every mount did before. The `matrixSource` record holds no options and keeps its shape. A composite's `source_storage_options` map each source's name to its options, and a name that matches no source, as a mount's options would, is refused before any source opens.
- A mount and a composite record a source in the directory that holds them, or below it, by its path relative to that directory, when both are local or both are URLs of one scheme and host, and any other source by its absolute path or URL. `record_source_location` and `resolve_source_location` in `storage/stores.py` hold the rule. Opening resolves a relative location against the directory of the path or URL that the store is opened from, which `resolve_matrix_source` and `open_composite` take as `location`, so a directory of stores can be moved, copied, or served from a bucket. The records keep their shape and the identity checks still refuse a source with other content. `mount_datastore`, `create_composite` and `create_matrix_source` record relative locations by default, `relative_sources=True`, from the release after 1.4.0, which is the first release that resolves them. An earlier release resolves a relative location against its working directory, so it finds such a source only when run from the directory that holds the store. `relative_sources=False` records every source by its absolute path or URL, as 1.4.0 did by default.
- `create_composite` writes to any destination that the store layer opens, a local path, a URL with `storage_options`, or a Zarr store, and gives its new arrays the storage profile of that destination, as other writers do; a destination that holds anything raises `FileExistsError`. `source_column`, `dataset` by default, names the cell column of source names and is checked as `DataStoreMerge` checks its own. The composite record keeps its shape.
- Public cell filters apply the pipeline filtering rules. `qc.filter` and `qc.auto_filter`
  exclude rows whose metric is missing and raise on missing sample labels among active cells,
  non-finite metrics used for automatic bounds, invalid bounds, duplicate attributes, and empty
  inputs or results. Selections over masked metadata columns record
  `missing_mask_fingerprints`; identities on unmasked stores are unchanged. Earlier selections
  over masked columns remain valid artifacts and must be recomputed.
- Cell-aligned artifact readers carry the linked missing mask. `select_cells`, groupings used by
  statistical testing and distribution plots, and integration metrics exclude or reject missing
  labels, and `qc.doublets` rejects clusterings with missing labels. These readers,
  trajectory cell-data inputs, and pipeline filtering accept only the canonical
  `__cytearc_missing__<name>` mask link.
- Readers show rows that a linked missing mask flags as missing. `MetaData.to_pandas_dataframe`
  and `head`, `get_cell_vals`, live `to_anndata` and `to_h5ad`, and plots show them as missing:
  numeric values become float64 NaN, and in H5AD files booleans become nullable booleans and text
  gets a missing category. `MetaData.fetch` and `fetch_all` stay raw. `compare.compute_bulk` leaves masked
  cells out of every group, dot and matrix plots report `dropped_group_cells`, and
  `cluster_connectivity` rejects masked inputs.
- `markers.search`, `clusters.membership_strength`, `clusters.relabel_by_overlap`, `imputation.compute_imputed` of a metadata
  column, and `silhouette_scoring` of a metadata column reject masked inputs before any reuse or
  write, so results from unmasked inputs keep their identities. `clusters.membership_strength` and
  `clusters.relabel_by_overlap` accept only categorical label kinds.
- `DataStore.snapshot_cluster_labels(labels, cell_selection=...)` freezes a cell metadata column, or a cell-label artifact read for a subset of its cell selection, into a datastore-scoped `cluster_labels` artifact with operation `snapshot_cluster_labels`. Floating-point labels that are whole numbers within the int64 range, such as the float64 ids that pandas writes for integer ids with missing values, are stored as int64; other floating-point labels raise `TypeError`, and missing, masked, and blank labels raise `ValueError`. Text is stored at the width of the selected labels, and integer and boolean labels keep their dtype. The identity records `source_column` as a parameter or `source_labels` as an input, the cell selection, and the `values_fingerprint` of the stored labels, and a snapshot is reused only while its payload holds exactly those labels. A new snapshot's `values` array keeps the categories that `label_categories` reads from the source, as the `levels`, `ordered` and `display` attributes that `recorded_categories` reads, which `write_cell_data_artifact` writes through `array_attributes`: a column's attributes, a categorical column's categories and `ordered` flag beside its `display`, or a label artifact's attributes, with whole-number float categories as int64, other float categories left out, and none for a source of more than `MAX_STORED_CATEGORIES` (10,000) categories, the cap of the H5AD import. They are no part of the identity, so a reused snapshot keeps the categories it was made with, and one of an earlier release keeps none. The missing-label errors of `markers.search`, `clusters.membership_strength`, and `clusters.relabel_by_overlap` name this method and the cell selection that each consumer needs, and so does the blank-label error of `markers.search`.
- Query projections record the input `query_dataset_fingerprint`, which replaces
  `selected_expression_fingerprint`. A query cell with no counts in any shared reference feature
  is uninformative. The diagnostic `zeroNormCellCount` is renamed `uninformativeCellCount`, and
  `queryScaledDispersion` uses shared features only. Older projections fail to load with a
  request to rerun `mapping.run`.
- `mapping.run(feature_key="names")` matches query features to the reference features by exact name, reading the reference features' names from the reference assay at the reference's feature selection. It refuses a reference whose features share a name, naming their IDs, and sums query features that share a name, as `DataStoreMerge(feature_key="names")` does. The projection and its `select_mapping_overlap` selection record `feature_key` only when it is `"names"`, so projections that match by ID keep their identities, and `featureCoverage` counts the reference features that some query feature matches.
- Mann-Whitney uses the exact permutation null when the two groups can be formed in at most
  100,000 ways. Its statistical-test artifacts record `p_value_policy`, and results carry
  `p_value_method`; identities of other tests are unchanged. Saved Mann-Whitney results without
  `p_value_method` fail to load with a request to recompute. A `StudyDesign`
  pairing column applies only to the paired Wilcoxon test.
- densMAP embeddings symmetrize neighbor distances.
- `embeddings.umap` records float parameters as floats and integer parameters as Python integers, so
  `min_dist=1` and `min_dist=1.0` identify the same embedding. The defaults `min_dist=1` and
  `negative_sample_rate=5` were recorded as integers, so every saved UMAP embedding recomputes on
  its next run. Numeric parameters reject booleans and non-finite values, `umap_dims`, `n_epochs`,
  and `random_seed` must be integers, and `parallel` and `use_density_map` must be booleans.
- Clustering inputs are canonical and strict. `clusters.leiden` records resolutions as finite
  positive floats and requires a non-negative integer `random_seed`. Paris is never refitted
  silently: a reused hierarchy that cannot be read raises
  `ArtifactResolutionError(code="corrupt_payload")`, hierarchies missing required arrays or
  attributes and cuts whose diagnostics do not match the schema are not reused, and
  `clusters.load_paris` rejects such cuts with the same error. A
  fixed Paris cut needs `n_clusters` of 1 or at least the number of connected components; merges
  tied at the cut height are applied in hierarchy order, so exactly `n_clusters` clusters are
  returned. Clustering and doublet entry points reject graph
  references that are not connectivity maps or integrated graphs.
- Leiden clustering defaults to CyteArc's own backend, `"cytearc"`, in `clusters.leiden`,
  `cytearc.clustering.leiden_membership`, the pipeline's Leiden stages, gene programs, and the
  profiling `leidenBackend`. igraph and leidenalg are no longer dependencies of CyteArc, in no
  extra either: users who want `backend="igraph"` or `"leidenalg"` install the GPL packages
  themselves, and asking for those backends without them raises `ImportError` that says so.
  `LeidenArguments.backend` gains `"cytearc"`, and the
  backend stays part of the artifact identity: a default call records `backend="cytearc"` and
  computes new labels instead of reusing an artifact recorded with `"igraph"`. Such artifacts stay
  valid and are reused by calls that pass `backend="igraph"`, without the packages. No operation
  revision is needed, because the GPL backends compute what they did before. `leiden_membership`
  gains a keyword-only `nthreads`, which `clusters.leiden` sets to the datastore's `nthreads`; the
  thread count is an execution option, not part of any identity, and the native labels do not
  depend on it. Native labels are numbered from 1 by decreasing cluster size.
- `markers.load` returns string `group_id` values in plot category order (numeric labels first in
  numeric order) and raises for an unknown group. `markers.export_csv` uses the same column
  order. Only plain decimal labels are numeric, so plots no longer read `"1_10"` as 110; other
  labels sort naturally, with digit runs before text and case-only ties broken by the exact text.
- `scores.waggr` and `scores.aucell` take `ambiguous_targets="drop"` and record
  `dropped_ambiguous_targets`. Enrichment artifacts without `layout` or
  `dropped_ambiguous_targets` fail to load.
- `cytearc.metrics.silhouette_scoring` and `process_cluster` take no positional `ann_obj` and no
  `data_is_reduced` keyword. `silhouette_scoring` requires the keyword-only `distance_metric` and
  compares rows as given.
- `trajectory.fate` takes `direction`, a per-cell score of the cells of `graph` that directs the walk in place of `pseudotime`: a cell-aligned artifact of real values, or a pandas Series indexed by cell ID that it aligns to the graph's cells and saves as a `metadata_snapshot` of operation `snapshot_fate_direction`. A map directed by a score records the inputs `connectivity_map`, `direction`, `sink_labels` and `cell_selection`, which `trajectory.artifacts.FATE_DIRECTION_INPUTS` names; a map directed by a pseudotime records what it recorded before, so it keeps its identity, and the loader accepts either set. `pseudotime` and `sink_labels` default to None, `sink_labels` is still required, and `FateMappingResult` gains `direction`, None for a map directed by a pseudotime, while its `pseudotime` is None for a map directed by a score.
- `trajectory.pseudotime` takes `solver_tol` and `max_iterations`, the tolerance and iteration bound of its solve, and records each only when set; the loader accepts a record with or without them. A solve that reaches `max_iterations` raises `PseudotimeConvergenceError`, a `RuntimeError` with the cells, operator products and bounds of the solve, and the solve's products advance a progress bar and an INFO record every 30 seconds. `component_policy="sources"` scores the component that holds the most source cells, and a source or sink label without cells in the selected cells or in the scored component raises `SourceSinkLabelsError`, a `ValueError` with `missing_sources`, `missing_sinks`, `missing_from` and `component_sizes`, from `pseudotime`, its loader and `fate`. `PseudotimeScoreResult` gains `component`, each cell's connected component numbered by decreasing size, and `component_sizes`, which the loader computes from the stored graph, so no stored data changes. `cytearc.trajectory.select_pseudotime_component` lists the sizes largest first.
- `trajectory.pseudotime` takes `method` and records it. The default, `"untruncated"`, applies the pseudoinverse of the random-walk graph Laplacian to the source-sink vector over all of its modes, which `cytearc.trajectory.pba_potential` solves by conjugate gradients on the symmetric Laplacian, by MINRES before 1.6.0; `solver_tol` is then the residual that stops the solve, relative to its solution, and `max_iterations` bounds its iterations. `"truncated"` keeps the potential of the smallest singular modes that earlier releases computed, and `svds` takes the bounds as `tol` and `maxiter`. `n_singular_vals` and `random_seed` apply only to `"truncated"` and are recorded only with it; they default to None, which it reads as 30 and 4444, and a call that sets either without it raises. The new default is revision 2 of `run_pseudotime_scoring`, scoped to pseudotimes that do not record `method="truncated"`. Pseudotimes saved before record no method, which the loader reads as truncated: a default call computes them anew and lineage marks them stale, while pseudotimes that record `"truncated"` stayed current until revision 3. `PseudotimeConvergenceError` takes keyword fields, gains `method` and, for the untruncated solve, `relative_residual`, and holds None in the fields of the other solve.
- `trajectory.pseudotime` and `trajectory.lineage_tree` take `cells`, a cell selection within the graph's cells, which becomes the result's `cell_selection` input, so a call without it, or with the graph's own selection, records what it recorded before and reuses every saved result. The pseudotime scores the subgraph that those cells induce and numbers that subgraph's components, and its loader and `fate` take that subgraph again. Labels may hold the graph's cells or the result's, and so may the coordinates of `curves` and `lineage_tree`, which read only the result's rows. A lineage tree records no graph, so its loader takes labels and coordinates of any cells that include its own. `curves_in_layout` and the lineage plots take a layout that holds the trajectory's cells and may hold more, through `cytearc.trajectory.curves.layout_rows`.
- `cytearc.neighbors.diffusion_operator` is removed; it formed a powered operator with no memory
  bound. `bounded_diffusion_operator` is the only powered builder, and
  `neighbors.diffusion.transition_matrix` returns the graph-sized single step. The removal
  changes no doublet score and no diffusion or pipeline artifact identity.
- Assays are no longer `DataStore` instance attributes. `ds.<name>` resolves an assay only when no
  `DataStore` attribute has that name and the name does not start with an underscore;
  `get_assay(name)` returns any assay. Assays named like members, such as `cells` or
  `zarr_mode`, no longer break opening or replace the member.
- Producers that cannot reuse a saved result raise `PermissionError` on a read-only store before computing or writing. This covers every artifact producer, including marker search, `clusters.relabel_by_overlap`, membership strength, cell filters and selections, graph, embedding, trajectory, and mapping producers, and derived assays. Leiden, Paris, UMAP, and t-SNE refuse before they read the graph. `features.universe`, `features.snapshot`, `features.detected`, `features.hvgs`, `features.prevalent_peaks`, `scores.cell_cycle`, `scores.potency`, `mapping.build_reference`, and `mapping.run` plan first, so a read-only store returns a result that it holds; a feature summary that must be computed is refused before the counts are read, and `scores.potency` refuses before it downloads its network. `mapping.build_reference` raises this `PermissionError` where it raised `ValueError` before planning, and `mapping.run` raises it where it raised `ValueError`. WAGGR, AUCell, chromVAR, and `regulons.grn` still refuse a read-only store before planning.
- Public arguments are validated before any artifact is written: `graph.load(use_k=...)`,
  `reduction.lsi` `skip_first` and `rand_state`, `reduction.custom` loadings, `reduction.harmony`
  parameters, `integration.modalities(chunk_size=...)`, `features.hvgs` keywords, and `embeddings.umap` array
  initializations.
- Normalization arithmetic is independent of the count storage dtype. Library-size, CLR, and
  TF-IDF calculations use float64 for integer and floating-point counts. Persisted normalized
  values and the library-size values ranked by marker search are rounded once to float32;
  marker search ranks values of other normalizations unrounded. Library sizes, subset totals,
  TF-IDF term totals, and feature percentages accumulate in float64.
  `Assay.score_features(log_transform=True)` takes logarithms in float64, including for assays
  without a normalization. Sums over cells combine partial sums of stored row blocks or `countsT`
  cell bands, so their last float64 bits can depend on count layout.
  `compare.compute_bulk` and synthetic doublet counts add integer counts in an integer dtype and
  floating-point counts in float64. RNA normalization maps a zero library total to 1, so a
  zero-count cell normalizes to zero.
- Grouped assays store counts, and rebuilding a store copies those values. Recompute a grouped
  assay with `add_grouped_assay` under a new `assay_label`. A grouped assay containing NaN cannot
  pass the count writers, including a data-only repack; re-import its source and build the assay
  there.
- Pseudotime markers and aggregations compute streamed library-size values in float64. Statistical
  tests compare the fingerprints of their input values for reuse. `invalidate_cache=True` forces
  recomputation.
- Library-size marker search ranks raw counts of every storage dtype with one zero-aware kernel,
  with or without `renormalize_subset`. The kernel validates its input while reading it: a
  negative or non-finite normalized value of a tested feature, or a negative or non-finite total
  of a selected cell, raises `ValueError` naming the feature or totals before anything is written.
  Cell totals come from `<assay>_nCounts`, or from the tested features with
  `renormalize_subset=True`. Rank statistics use float64 group sizes, and the two groups of a
  two-group search have equal p-values. Library-size statistics use float64 values rounded once
  to float32.
  `cytearc.features.find_markers_by_rank` returns a `RankMarkerResult` of the sorted group ids, their
  sizes, the ascending feature index, and the features-by-groups rank statistics instead of one
  DataFrame per group, and raises `IndexError` for a cell or feature index past the end of `countsT`
  instead of ranking an unwritten column as a cell. A `RankMarkerResult` requires at least two
  groups, at least one of them tested (at least two cells, and at least two other cells, as a
  saved marker table needs), and at least one feature; its `table` method gives the ranked table
  of one tested group, with the string `group_id`, that a saved marker table reads back. Feature-stream plans charge what Zarr holds while it reads a band
  (`ArrayGeometry.readBytes`) and the streams' band indices, and size read-group destinations by the
  selected cells, so tight budgets admit fewer reads in flight and budgets that fitted only
  uncharged read buffers raise `MemoryError`. The marker search also reserves its result, the stored
  tables its writers finish, and kernel scratch. Read-group streams process one group at a time in
  order while the next is read, or with `orderedCompute=False` up to the policy's compute workers
  each process one group while one more is read, in completion order. The band reads of the groups
  in flight share the requested read width, `StorageIoPolicy(readWorkers=...)` or eight reads per
  worker, which `WorkShape.maxUnitsInFlight` lets the planner split into inner reads, and an
  execution report names the cause in `reductionReason` when memory or the band count leaves fewer
  reads in flight. The library-size kernel uses as many threads as `nthreads`, which now caps them,
  and the budget admit: it splits the features of one group over the threads of one compute worker,
  or, when groups are too narrow to keep those threads busy, ranks whole groups at once with one
  serial kernel each. It reserves scratch for every kernel call that can run, so marker memory grows
  with the threads only as far as the budget allows, and a search that cannot rank one group with
  one thread raises `MemoryError` naming the bytes it needs. `map_feature_read_groups` loses its
  `extraItemsize` argument, and its `orderedCompute` argument defaults to `True`.
- `find_markers_by_regression`, which `trajectory.markers` calls, scales the regressor and
  each feature's values by a power of two below one in magnitude before it sums them. Pearson r does
  not depend on that exact scale, so ordinary inputs give bit-identical results, but a regressor or
  feature values whose squared deviations overflowed float64 (magnitudes above about 1e150 to 1e154,
  depending on the number of cells) now give their correlation instead of r = 0 with p = 1, or NaN,
  and a regressor whose squared deviations underflowed (below about 1e-160) is tested instead of
  reported as untested. Two-cell searches report r of exactly 1 or -1 instead of a least-squares
  value that could round below one. Pseudotime marker identities are unchanged. It treats a feature
  as constant, and untested, when its values span at most float64 epsilon times their largest
  magnitude; the rule was an absolute span of epsilon.
- Row-block streams over a sharded array reserve what Zarr holds while it reads a block: a shard-level copy of the selection, the compressed bytes of every chunk the block touches in a shard, charged at the bound of their encoded size, the one chunk decoded at a time, and the allowance of a read in flight beside it, next to the block and the output of its first operation. Each later operation of a chain holds the previous output beside its own, and a block reserves the larger of these steps, so row blocks of CLR and TF-IDF values, which hold two float64 outputs at once, reserve 16 bytes per value of uint8 or uint16 counts instead of 10 or 12. Library-size scaling takes `log1p` in place within its own operation, so row blocks of log-normalized RNA values hold one float64 output beside the read of their counts, 10 to 12 bytes per value of uint16 counts instead of 16, and give the values that logging in a second operation gave. Normalization writes, row-block streams, and reductions over such values therefore run fewer blocks at once and raise `MemoryError` where only the smaller reservation fitted; single operations, and chains over counts of 32 bits or more, reserve what they did. `ArrayGeometry.readBytes` takes the number of chunks decoded at once and charges an unsharded read its result and each chunk it decodes at once as stored and decoded, and a read of either kind what `ArrayGeometry.heldDecodeBytes` counts, the allowance of a read in flight, and where Zarr's opt-in `FusedCodecPipeline` decodes on a pool of its own one previous decoded chunk for each decode under way, as `wholeReadBytes` and `bandReadBytes` charge the same read, so row-block streams over normalized data, the local staging copy of normalized data, and copies of cell and feature columns reserve about twice the decoded chunk for each decode, run fewer blocks at once, and raise `MemoryError` where only the decoded chunk fitted. `plan_feature_stream` sizes the feature blocks of a sharded array by the same read. Normalization, PCA, LSI, graph construction, quality control, export, subset, materialization, melding, and merge plan or size their row blocks with these bytes, so a budget admits fewer blocks at once and raises `MemoryError` where only the uncharged read buffers fitted; outputs and identities are unchanged. A row-block stream keeps no block after it yields it, feature streams drop their own references to a unit before they release its reservation, and no thread of CyteArc's pools, the storage runner's or the codec pools that Zarr's reads decode on, keeps a call or its result once the call has returned it. HVG feature statistics reserve the selected cells' inverse totals, the outputs, every band's partial statistics, and each compute worker's band scratch, and no longer keep the totals beside their inverses. `compare.compute_bulk` means that stream normalized row blocks reserve their group sums and divide them in place.
- Sparse count imports that write several assays from one source, such as Cell Ranger, MTX, and H5AD
  files with antibody or peak features, no longer raise `MemoryError` when a band of a wider assay
  arrives while bands of a narrower assay are pending and every band fits on its own. The writer
  writes the longest run of pending bands that fits, so the earlier bands are written first.
- Storage operations run outside an event loop no longer chain their errors to a `RuntimeError: no
  running event loop`, and a storage read that its own I/O loop cancels raises one `CancelledError`
  instead of a group of two. `cytearc.storage.async_execution.ensure_zarr_host_ceiling` loses its
  `maxWorkers` argument, which nothing passed, and the `write_counts_t` metrics drop
  `sourceRepeatedDecodeCount` and `sourceRepeatedDecodeBytes`, which paired count layouts always
  left at 0 because every `countsT` shard holds whole `counts` chunks.
- When anything but its block stream's stop cancels the task of a read through `read_selection` on Zarr's event loop, the read raises `asyncio.CancelledError`, as a read on its own event loop does, instead of `concurrent.futures.CancelledError`, and an error that a read raises itself keeps its class. Reads run on Zarr's loop for fsspec's HTTP and S3 file systems and from any thread that already runs an event loop, such as a Jupyter cell's. Zarr's own synchronous calls, such as `array[...]`, `get_orthogonal_selection`, metadata reads and every write, still raise `concurrent.futures.CancelledError` when they are cancelled, and CyteArc now treats that class as an interruption, as it treats `asyncio.CancelledError`: on every path a cancelled run ends interrupted, with interruption kind `asyncio_cancelled`, instead of failed, the artifact or derived assay being written stays, marked incomplete or pending, instead of being deleted, a cancelled read of a stored neighbor or connectivity payload is no longer reported as a corrupt payload, and a cancelled write of a store's preparation claim stops the open instead of preparing the store without the claim. `except Exception` no longer catches a cancelled `read_selection`, and code that reads synchronously in a task on a running event loop now has that task cancelled: an `asyncio.TaskGroup` ends without an error and without the task's remaining work, where it raised an `ExceptionGroup` of `concurrent.futures.CancelledError`.
- ATAC `normed` no longer leaves its fitted TF-IDF state (`n_term_per_doc`, `n_docs`,
  `n_docs_per_term`) on the assay after the call, and RNA `normed` never changes `normMethod`.
  A `DataStore` is not designed for concurrent use from several threads.
- Count storage dtype: each assay's counts are stored unsigned, in the narrowest of uint8, uint16,
  uint32, and uint64 that holds the assay's largest value, exactly when every canonical
  (duplicate-summed) value of the assay is a non-negative integer. Other counts keep their source
  dtype: float32 or float64, or the signed integer dtype of a source with negative values. float16
  is not a count storage dtype; count writers reject it, and H5AD imports read float16 sources as
  float32. `cytearc.storage.count_dtype` holds the one policy, and `cytearc.utils.count_values` the
  value scans that readers and writers share; a scan takes the group of each feature and returns one
  range per group. Every import applies the policy to every encoding: H5AD, 10x HDF5 and Matrix
  Market (`CrToZarr` and `MtxToZarr`), CSV, `SparseToZarr`, and `SeuratToZarr`. Integral float,
  signed, and wider unsigned sources, unsorted or duplicate coordinates, CSC, and dense matrices
  therefore store the same dtype and content fingerprint at any memory budget, and 10x HDF5 and
  Matrix Market imports, which stored uint32, and Seurat imports, which kept float64, store the
  narrowest unsigned dtype of each assay. Imports that split one source matrix into assays (10x HDF5
  and Matrix Market feature types, H5AD `assay_split_key`) resolve each assay's dtype from its own
  features, so an assay's dtype and identity do not depend on the other assays of the source: an
  antibody, guide, or ATAC assay stores its own narrowest dtype beside RNA counts that need a wider
  one, and integral assays stay unsigned beside an assay with fractional or negative values. The
  count dtype arguments are removed: `CrToZarr` and `MtxToZarr` `dtype`, `MtxReader` `dtype` and its
  `consume` `dtype`, `CSVtoZarr` `dtype`, `SparseToZarr` `matrix_dtype`, and `DataStoreMerge`
  `dtype` (merge manifests no longer record it); `create_zarr_count_assay`,
  `create_empty_zarr_count_assay`, and `DerivedAssayTransaction.create_counts` require the dtype.
  `CrReader` subclasses implement `matrix_dtype` and `count_value_ranges(maxBytes,
  featureGroups=None)`, which returns the range of each group of features over the selected cells,
  and `H5adReader` has the same method. `MtxReader` scans the matrix once at construction for every
  orientation and filter mode, which replaces its coordinate-order probe, and keeps the largest
  count of each feature; it reads the file once more only when it dropped cells and an import splits
  its features into several assays. Its batches hold the counts of the kept cells in the narrowest
  unsigned dtype that holds them. `H5adReader` loses its `dtype` argument and its `matrixDtype`,
  `storageDtype`, and `infer_storage_dtype` members, and `H5adToZarr.storageDtype` becomes
  `storageDtypes`, the dtype of each imported assay; `consume` yields `sourceMatrixDtype` values for
  every encoding, except that the converted rows of a CSC integer source hold their duplicate-summed
  values in int64 or uint64 (`consumeDtype`), so duplicate sums past a narrow source dtype import as
  they do from CSR. Seurat count sources compressed over features, transposed, or stitched from
  Assay5 layers keep the duplicate coordinates of a cell in the source dtype, as sources compressed
  over cells do, and the writer sums them in 64 bits: such duplicates no longer raise OverflowError,
  and Assay5 duplicates whose sum exceeds a narrow source dtype, which were stored wrapped, store
  their sums. Subset and repack keep the source dtype, because they rebuild an existing dataset
  whose identity and copied artifacts must stay valid. Merges store the common type of the source
  count dtypes, widened when features summed by name could overflow it, instead of float64 for
  differing dtypes, and reject integer sources without a common integer dtype; an assay without
  features in any source stores uint8 instead of uint32. Derived assays (grouped and melded) keep
  their float64 values. Dense writers (CSV and dense Seurat counts) no longer cast batches before
  the checked cast, so a count that the stored dtype cannot hold raises OverflowError instead of
  wrapping. The CyteBase build no longer forces the source dtype, and its records drop
  `storageDtypePolicy`. Count matrices hold finite values: every count writer, including subset,
  merge, repack, and derived assays, rejects NaN and infinity, and the H5AD, 10x HDF5, Matrix
  Market, CSV, sparse, and Seurat imports read every value and reject them before they create the
  destination. Stores whose counts contain NaN or infinity cannot be subset, merged, or repacked,
  even with `--data-only`; re-import their sources. Negative values stay storable.
- `H5adToZarr` scans a matrix of about 67 million stored values or more for its value ranges in spawned processes, each over its own rows, or columns of a CSC matrix: as many as the import's workers, at most `io.readWorkers`, and as the budget holds a whole scan window of about 75 MB and the longest row or column in each. `H5adReader.count_value_ranges` takes `processes`, and each window runs `scan_file_window` of `readers/_h5ad_values.py`, which imports only the scan, so the processes start in about half a second. `CountValueRange.merge` combines ranges in any order, and a range keeps no `maximum` once a value is fractional or negative, where it kept the largest value of the blocks read before, so a range does not depend on where the scan's blocks end. The ranges, storage dtypes, the row counts of a dense matrix and the index order of CSR rows are the same for any number of processes.
- Operations trust that prepared counts and artifacts do not change during a call. Writing to
  prepared data in place is outside the contract and is not detected.
- Minimum versions rise to scipy 1.15, statsmodels 0.14.5 (earlier releases fail to import
  with scipy 1.16), threadpoolctl 3.5 (earlier releases cannot see the OpenBLAS in NumPy and
  SciPy wheels, so BLAS thread limits had no effect), and huggingface-hub 2.0.
- Count layout: plans whose countsT chunks fell below half the chunk target (awkward cell counts
  such as primes) now use whole-target chunks, so stores written with those plans fail layout replay
  and must be re-imported. Count assays require Zarr format 3. Every count writer admits its layout
  against `mem_budget` before it creates its destination: `H5adToZarr`, `CrToZarr` and
  `MtxToZarr`, `CSVtoZarr`, `SparseToZarr`, `SeuratToZarr`, `SubsetZarr`, `subset_assay_zarr`,
  `repack_zarr`, `DataStoreMerge`, and `add_grouped_assay`. The imports write the default layout
  unless they are given a `policy`, as before, and a layout that does not fit raises MemoryError
  naming the largest halving of it, with `unitBytes` and `chunkBytes` halved together, that fits.
  That error is a `CountLayoutMemoryError`, which holds the halving as `fittingPolicy`, and an import given `policy="fit"` writes the halving instead of refusing. Every import writer reports the layout it wrote as its `policy` attribute.
  The other writers, which wrote the default layout at every budget, now halve the default
  `unitBytes` and `chunkBytes` together until the counts write and the countsT transpose fit, and
  a write that does not fit with one-row count shards, or with its explicit `policy`, raises
  MemoryError before the destination exists. Sparse writers admit their sparse band writes and
  dense writers their dense row bands. Writers that choose their source batches (the sparse
  imports, the Seurat imports, and merge) admit batches of one destination row band, the batch
  their write starts from, so a layout never starves the write to narrower batches; only one-row
  shards get one-row batches. `add_melded_assay` keeps sizing its shards to
  the melding band that fits `mem_budget`. The writers raise from their constructors, and
  `DataStoreMerge` from `plan`, instead of from `dump`; `SeuratToZarr` construction also prepares
  every selected source and reads its counts once, so source preparation errors surface there.
  `CrToZarr` and `MtxToZarr` take `lines_in_mem` in the constructor, and `dump` no longer accepts
  it, so the fit reserves the Matrix Market parse buffer that the write of a file sorted by cell
  uses and a smaller buffer fits a smaller budget; a feature-major file's parse is admitted on its
  own, before the write, as the contract on Matrix Market parse charges below records. An explicit `dump(batch_size=...)` reads at most one destination row band
  per batch, so it can no longer exceed what the fit admitted. Writers that write their assays one
  at a time (Seurat, subset, repack, and merge) admit each assay on its own. The fitted or named
  layout depends only on the budget, the data, the dtypes, and for Matrix Market imports of files
  sorted by cell `lines_in_mem`, never on the worker count. A resumed merge keeps the layout persisted with its completed counts, so a
  budget change between attempts cannot block it, and fits the layout of the counts it rewrites.
  Sparse imports admit the producer's buffering and the band writes as separate phases, so budgets
  that the summed plan refused now import. `write_counts_t`, `finalize_writer_counts_t`,
  `finalize_writer_counts_t_many`, and the merge writer's `write_assay_counts_t` lose their `policy`
  argument and replay the persisted layout. A `repack_zarr` that fails after it creates its
  destination removes it, so a failed copy, such as an unreadable label claim copied last, no longer
  leaves a store that opens without all its data. Identity does not depend on the layout: content,
  counts, and dataset fingerprints are unchanged, and only the layout fingerprint in
  `cytearc:countMatrixLayout` differs. Existing stores are never rewritten and keep their dtype,
  layout, and identity. A re-import can store a different dtype and therefore get different counts
  and dataset fingerprints and new artifact ids; mounts and mapping references bound to a replaced
  store fail closed.
- `SubsetZarr` loses `overwrite_cell_data`. The parameter had no effect: the constructor always opens the destination empty, so a subset never found cell data to keep or replace. Passing it now raises TypeError. Explicit cells are named by `cell_ids`, which must be distinct cell IDs of the store, at least one; invalid IDs raise ValueError, and one string or values that are not one-dimensional raise TypeError, before the destination is created or overwritten. A `cell_key` that selects no cells still writes a subset without cells. `subset_assay_zarr` requires one-dimensional distinct in-range integers in `cells_idx` and `feat_idx`, raising IndexError, ValueError, or TypeError, and requires at least one feature, before it creates `out_grp`; it wrapped negative indices and repeated duplicates before. The docstrings of `H5adToZarr.dump`, `CrToZarr.dump` (and `MtxToZarr.dump`), `SparseToZarr`, and `CSVtoZarr.dump` no longer list an AssertionError for a row-count mismatch, because that check could not fail. The shard writers raise ValueError for a count stream with more or fewer rows than the destination, or for a batch of another width. A CSV file that changes after the reader's pass reports this ValueError, which `CSVtoZarr.dump` now documents.
- Stored contracts are strict. ANN indexes carry their complete metadata record including
  `byte_length`; `graph.neighbors` requires recorded `ann_ef` and `ann_parallel`; mapping references
  require `ann_ef`; building and loading a Symphony mapping reference require recorded Harmony
  `batch_levels`, `batch_columns`, and `harmony_parameters`. HVG selections record
  `blacklist_fingerprint` and, for adaptive binning, `variance_estimator` and `variance_quantile`.
  Statistical-test artifacts missing any recorded attribute fail to load. Earlier artifacts without
  these records fail to load or are rebuilt.
- A metadata column stores its values, or a categorical column's codes beside its categories ({ref}`categorical columns <categorical_columns>`). `MetaData._get_array` hands a categorical column out as a `CategoricalColumn` that reads as its labels, so every read of a column, and every reader that plans from a column's dtype and chunks, sees the labels of either layout without knowing it. The ledger reads of `metadata/rows.py` read the codes and charge the codes, the categories and the labels they return, and `read_rows_bytes` states that charge for the checks that plan a read of selected cells. `metadata_column_fingerprint`, run snapshots and their column fingerprints decode a categorical column at the dtype of a text column of the same labels, so fingerprints and artifact identities do not change with the layout; `metadata_column_stamp` stamps codes and categories as stored. `MetaData.insert` writes the categorical layout for pandas categorical values, and `MetaData.fetch_categorical` reads any column as a pandas `Categorical`. `read_categorical_rows` and `read_metadata_label_rows` of `metadata/rows.py` read a categorical column's rows as a `Categorical` of their codes, and `resolve_cell_column` and `resolve_grouping` do with `categorical=True`; `valid_category_mask`, `category_codes` and `sample_codes` take such a `Categorical` and work through its codes and categories, with the results of its labels. `cell_groups`, `read_cell_samples` and `compare.compute_bulk` read a categorical column so, and plots decode the codes of the plotted cells alone. Live exports read a categorical column through `MetaData.fetch_categorical`, and an `H5adColumn` of `writers/export` carries it as a pandas `Categorical`, which `to_anndata` returns and `to_h5ad` writes as an AnnData categorical of the same codes and categories; a text column exports its labels, and a run export the labels that its snapshots froze. Subset, repack and mount keep the layout; a merge writes labels as values. `H5adToZarr` writes each categorical of `obs` and `var` in the categorical layout by default, `categorical_columns=True`, through `writers/_store.write_categorical_column`: `metadata/encoding.stored_categorical_codes` types every category as `stored_categorical_values` types the labels of the rows, from the categories that rows hold, and each assay of a split from its own codes, and `replace_metadata_column` writes them in the import's storage profile. The codes keep the `levels`, `ordered` and `display` attributes of the column of labels, so labels, attributes, fingerprints and identities equal those of an import with `categorical_columns=False`, whose stored tables do not change. A categorical of more than 10,000 categories, or whose categories `stored_categorical_codes` refuses with `UnstorableCategoriesError`, a `ValueError` raised before anything is written, is stored as the column of labels that `categorical_columns=False` stores, with a warning that names the column, its table and the reason. Other imports write values. `SeuratToZarr` keeps its label columns because a Seurat factor stores its labels at the width of its widest level, used or not, so the categorical layout would change the run-snapshot fingerprints of an import whose widest level no cell holds. CyteArc 1.4.0 is the first release that reads the layout. An earlier release refuses a table that holds a categorical column, since `storage/categorical.stored_categories` gives every categories array a length other than its table's row count, with a reserved entry, recorded as `padded`, when the categories number exactly the rows, and `storage/copy` gives a copy the entry for the rows it holds.
- Metadata copies, column clearing, and run snapshots accept only the canonical
  `__cytearc_missing__<name>` link and reject multi-dimensional columns. Copies and snapshots store
  text as unicode and text fingerprints decode bytes as UTF-8, so identities over byte-string
  columns change. `MetaData.columns` lists `I`, `ids`, `names`, then the other columns sorted.
  `MetaData.sift`, `multi_sift`, and covariate partitions treat masked rows as missing, and `insert`
  stores an explicit `fill_value` as a real value without a mask (see the partial-insert entry
  below). `MetaData.get_index_by` matches values that are not text by their text and always returns
  int64 indices. `MetaData.insert` rejects names that are empty, `.` or `..`, contain `/` or `\`,
  because Zarr would nest them into groups, or start with the `__cytearc_missing__` mask prefix;
  `reset_key` and `update_key` apply the same rule. A lookup of a name with a separator suggests the
  `_` spelling that imports store, and a lookup of an empty, `.` or `..` name raises `KeyError`. A
  cell or feature table that holds such a nested group from an earlier import raises an error that
  asks for the source to be re-imported on every read, write, and drop of that name; stores are not
  migrated.
- Storage operations raise a single task failure as itself and a cooperative shutdown as
  `ShutdownRequested`, not as an exception group. A pipeline stage whose exception group holds
  `KeyboardInterrupt` or `ShutdownRequested` is recorded as interrupted and raises that
  interruption. CyteArc keeps no process-wide execution report history; collect reports with
  `execution_report_scope`.
- Recorded artifact inputs have one strict reader, `ArtifactStatus.input_ref(name)`. A missing or
  malformed input raises `ArtifactResolutionError(code="corrupt_payload")` naming the owning kind
  and input, in mapping references and projections, graph lineage, trajectory and
  cluster-selection inputs, plots, and pipeline run records. Query projections validate
  `cell_selection` with the stored-selection validator, and connectivity-map payloads follow the
  neighbor dimension rules, so `n_cells` above 2**32 - 1 is rejected.
- A failed or interrupted artifact write deletes its incomplete slot when the failure comes before
  the write that marks the artifact complete, so `artifacts.list` no longer shows orphaned
  incomplete artifacts after an error; once that publication write is issued nothing is deleted.
  `ProjectionWriter.abort` deletes an unfinished projection before its publication write. Starting
  any artifact on a read-only store raises `PermissionError` before writing, so `reduction.harmony` and
  `trajectory.pseudotime(ss_vec=...)` no longer surface the Zarr read-only `ValueError`.
- Gene families: `cytearc.features.gene_families` is the one registry of name-based families, and
  `ribosomal` always means RPS, RPL, MRPS, and MRPL. `DEFAULT_PERCENT_PATTERNS` moves there from
  `cytearc.assay.classification`, and newly prepared stores record the ribosomal percentage pattern
  as `^RPS|^RPL|^MRPS|^MRPL`. Genes, percentage values, and the HVG blacklist are unchanged.
  Feature identity requires a digit after a registry ID prefix, as `prefix_species` does, so IDs
  of other Ensembl species such as chicken `ENSGALG` are no longer release-drift misses.
- `ChunkedArray` follows NumPy broadcasting: a one-dimensional operand aligns with columns and
  rows are scaled with an `(n_rows, 1)` operand. Scalar keys, other axes, ufunc keywords other
  than `dtype`, and arithmetic between two ChunkedArrays raise; zero-row reductions return NumPy
  shapes.
- `reduction.pca` fits exactly with the Gram solver up to 4096 features, for every block layout,
  and with a randomized block Krylov solver above, which records `solver="randomized"`.
  IncrementalPCA and the `incremental_block_rows` parameter are removed, and revision 2 of
  `run_pca` marks the IncrementalPCA fits that recorded it as stale. PCA artifacts store the
  `variance` and `variance_ratio` of their `dims` components, which `show_elbow_plot` reads
  for a reused fit. Reuse does not require them, so an artifact of an earlier release is
  still reused, and its elbow plot is replaced by a warning.
  Embedding initialization seeds its PCA and keeps rarely used streamed k-means centroids.
  Default cell-cycle genes use CENPU, PIMREG, and JPT1 (mouse Cenpu, Pimreg, Jpt1); parameter
  tuning's native doublet graphs use the candidate ANN seed.
- Integer arguments share one validator: NumPy integers are accepted, integer-like objects such as
  0-d arrays are rejected, and messages read `<name> must be an integer` or `<name> must be at least
  N`. It also validates `DataStore(min_features_per_cell=...)` and `FeatureRef(value, by="index")`.
- Paris fits raise each merge to at least its child heights, so hierarchies of tied graphs
  validate, and straight and fixed cuts number equal-size clusters by hierarchy node order.
  `clusters.load_paris` rejects cuts that do not name their hierarchy.
- Inputs are validated before any lookup or write. Graph flags accept only booleans (NumPy booleans included). `markers.search` rejects blank labels. `clusters.relabel_by_overlap` suffixes continue past `z` (`aa`, `ab`) and colliding names raise. `select_cells` raises when no cell is retained. `compare.compute_bulk` and integration metrics leave out or reject NaN, None, blank, and masked labels. Doublet, cell-cycle, prevalent-peak, membership, and statistical-testing arguments are checked first, and two-group tests reject `comparisons` that reverse the resolved group order. `mapping.run` rejects `query_batches` values that share text, such as `1` and `"1"`, and treats nested store locations as one store. `get_cell_vals` clipping covers every real numeric column. A stored `defaultAssay` must name an assay.
- Validation corrections that change only which error is raised, never a result or an artifact
  identity: `trajectory.pseudotime` compares the graph's recorded cell count with its stored cell
  selection, as `imputation.diffusion` does, and `cytearc.trajectory.select_pseudotime_component`
  checks that the graph is square with one row per selected cell, so mismatches raise
  `ValueError` instead of `IndexError`. `trajectory.markers` raises `ValueError` when a
  correlation is not finite (a raw pseudotime near the float64 limit) instead of writing an
  unloadable table. `select_cells` raises `ValueError` for an `include` integer beyond the
  float64 range on a floating artifact, instead of `OverflowError`. `integration.modalities` raises
  `ValueError` for sources over different cell selections, whatever their sizes, instead of
  reporting a healthy source as `corrupt_payload`. `graph.neighbors` refuses exactly 2**32 cells,
  which graph payloads cannot hold. `CYTEARC_ZARR_PROFILE` accepts only `fast_local` and `cloud`;
  any other non-empty value, such as `Cloud`, raises `ValueError` instead of being ignored.
- Feature selections must select at least one feature, and every reader applies that one rule. For a
  stored selection that selects none, including the feature universe of an assay without features,
  `DataStore.features.resolve` and every operation that takes a feature selection raise
  `ArtifactResolutionError` (a `ValueError`) with code `corrupt_payload`: `Feature selection must
  select at least one feature`. Before, such a selection resolved and its index read back empty, and
  `scores.waggr`, `scores.aucell`, `markers.search`, `trajectory.markers`,
  `trajectory.aggregation`, `features.normalize`, and `qc.feature_percentage` each raised their
  own error. No CyteArc producer writes such a selection, so only records written or edited outside
  CyteArc are affected. `features.hvgs` and `features.detected` no longer read a reused selection
  back to check it: a reused record that was emptied outside CyteArc is returned, and its consumers
  refuse it. Results and artifact identities do not change.
- `scores.waggr` raises the same `ValueError`s with clearer messages. A selected cell total that is
  negative or not finite now reads `<assay>_nCounts holds negative or non-finite totals of selected
  cells; library-size normalization requires finite non-negative counts`; before, it said only that
  the normalization scalars must be finite. An RNA assay whose `sf` is `None` now reads `WAGGR
  requires a finite positive size factor` instead of claiming a non-default normalization. Results
  and artifact identities do not change.
- `reduction.lsi` with the streaming solver reduces its block so that both the fit and the coordinate
  write fit the memory budget; budgets that logged a reduction and then raised `MemoryError` finish
  with smaller blocks. The block size is an execution option, so identities do not change. A
  parallel UMAP layout runs on `min(nthreads, NUMBA_NUM_THREADS)` Numba threads even when the
  calling thread had fewer, a serial one on one thread, and `Assay.score_features` no longer warns
  for an empty CLR cell selection.
- `DataStoreMerge` refuses destinations that alias, contain, or lie inside a source or that
  already hold content, and creates destinations with mode "w-". Source names cannot contain
  `__`. `overwrite=True` refuses destinations with a prepared assay and clears `defaultAssay`.
  Manifests require `sourceCountFingerprints`; without them, restart with `overwrite=True`.
  Differing unordered cell-column `levels` are unioned; other differing
  attributes are dropped with a warning.
- `DataStoreMerge` records, for each merged assay, the type that every source declares, so `HTO`
  stays `HTO`, `GeneActivity` stays `GeneActivity`, and `CRISPR` stays `CRISPR`; sources that
  declare different types for one assay raise `ValueError` before anything is written. Merged ADT
  and ATAC assays therefore open as `ADTassay` and `ATACassay` and keep CLR and TF-IDF
  normalization. The manifest requires `assayTypes`; without it, restart with `overwrite=True`.
  `plan()` reports a destination whose prepared assay has incomplete counts as
  blocked (`canDump=False`, "A damaged prepared assay requires a fresh destination"), the refusal
  that `dump()` already raised, instead of planning a resume. A merged matrix group counts as
  complete only when its `complete` attribute is `true`, as every other merge component does.
- Imports: H5AD import stores missing categorical, nullable, and string values under linked
  masks and keeps nullable booleans as booleans. `inspect_h5ad` reads group-encoded AnnData
  indexes and prefers an ID column such as `gene_ids`, and reads a one-element `uns` text dataset
  as its element; `H5adReader` reads the index named by `_index`. H5AD sparse matrices need an encoding and a stored shape. H5AD, CSV, and Cell
  Ranger readers reject missing or repeated identifiers. CSV import types values over every row
  and rejects missing or negative counts. Matrix Market BED sidecars give `chrom:start-end`
  Peaks, and feature references are left-joined. Cell Ranger HDF5 reads `matrix` and rejects
  several genome groups. Import writers accept `assay_type`. RDS parsing rejects malformed
  character vectors and xz payloads that need more than 256 MiB of decoder memory.
- Reader edge corrections: `CSVReader` raises `ValueError` for a file without count columns, where
  every column is the ID column or is listed in `cell_data_cols` or `skip_cols`, instead of
  importing an assay without features that `DataStore` cannot open, and it copies `pandas_kwargs`
  instead of adding its `read_csv` settings, such as `chunksize`, to the caller's dictionary.
  `CrH5Reader.matrix_dtype` is the stored dtype in native byte order, with float16 read as float32
  as `H5adReader` reads it, and `consume` yields that dtype, so float16 and big-endian 10x HDF5
  counts import (integral counts unsigned, other counts float32 or the native float dtype) instead
  of failing in SciPy after the destination was created. `H5adReader.sourceMatrixDtype` is likewise
  the stored dtype in native byte order, with float16 read as float32, so an H5AD file whose `X` is
  big-endian (sparse `data` in CSR or CSC, or a dense matrix) imports with the count storage dtype
  instead of failing in SciPy after the destination was created. `CrReader._read_dataset(key)` takes
  a required key and returns a list: the base reader no longer accepts None from it, which no
  shipped reader returned, so the unreachable fallback from missing feature names to feature IDs and
  its warning are removed. A Matrix Market cell sidecar emptied after `inspect_mtx` raises the
  cell-count mismatch error (`Cell sidecar has 0 rows, expected N`) instead of `Cell sidecar must
  contain at least one column`.
- CSV rows have the header's field count: `CSVReader` counts the fields of every row at construction
  and raises ValueError naming the line (`CSV line 3 has 4 fields, but line 1 has 3`) for a row with
  more or fewer fields than the header, or than the first row of a file without one. pandas reads
  the file in chunks of `batch_size` rows and compares a row only with the row before it in the same
  chunk, so a row that started a chunk lost its extra fields, a short row was padded with missing
  values, and a header without a field for the row names, as R `write.table` writes it, made pandas
  take the first column as an implicit index and drop the cell names; each of these files used to
  import without an error. The check reads the text that `read_csv` opens, with the same
  decompression, encoding, and byte order mark handling, after `skip_rows` rows and without blank
  lines, and splits rows with `sep` and the `quotechar`, `quoting`, `doublequote`, `escapechar`, and
  `skipinitialspace` settings of `pandas_kwargs`. `sep` must be one character, so a
  regular-expression separator such as `\s+` raises ValueError, and `pandas_kwargs` cannot set
  `comment`, `dialect`, or `lineterminator`. The check reads the file once more at construction,
  about 16 percent of the reader's pandas pass. `CSVReader` raises KeyError for `skip_cols` names
  that are not CSV columns, as it does for `cell_data_cols`. `CSVtoZarr` no longer compares the
  reader's cell IDs with its row count, because a `CSVReader` returns one ID per row. `MtxReader`
  loses `cell_metadata_path`, which had no effect: the reader extracted the named file from a ZIP
  archive but never read it; passing it raises TypeError, and `MtxCandidate.cellMetadataPath` stays
  as the inspection report of a Parse candidate's cell metadata file. `CrH5Reader` raises ValueError
  (`filtering_cutoff cannot be negative`) for a negative `filtering_cutoff` before it opens the
  file, as `MtxReader` does, whether or not `is_filtered` is set; an unfiltered read used to keep
  every barcode with such a cutoff.
- H5AD geometry: `H5adReader` checks the matrix geometry when it is constructed, before a writer
  opens its destination. The matrix must be two-dimensional, a sparse group needs a stored shape
  even when `obs` and `var` are present, its `indptr` must have one entry more than the rows (CSR)
  or columns (CSC) of that shape, and the shape must equal the `obs` and `var` lengths; an absent
  table takes the matrix's length. Such files used to import with the rows past `obs` dropped or an
  empty feature for each extra `var` row, or failed after the destination existed. Dense `consume`
  rejects a `batch_size` below one, as sparse `consume` does. An `obs` or `var` stored as a dataset
  without fields reads as a table without columns, as `inspect_h5ad` reads it, and cell IDs that are
  not text, such as an integer `cell_ids_key` column, import with embeddings.
- Matrix Market coordinates may come in any order. `MtxReader` and `CrDirReader` read cell-major
  and feature-major files as before. Any other order, such as the descending features within each
  barcode that Cell Ranger 1 and 2 write, used to raise `ValueError` (`coordinates are neither
  cell-major nor feature-major`); it now sets `coordinateOrder` to `"unordered"`, and construction
  reads the file once more to write the entries of each kept cell to temporary rows under
  `temp_dir`, sorted by feature with duplicate coordinates summed wherever they appear, which an
  import then reads. The totals, and so the filtering cutoff, are exact in any order, and the
  entries of each cell and the largest counts, and so `max_window_nnz` and the count dtype, come
  from the summed rows, so such a file stores the counts, dtype, and fingerprints of the same
  matrix in sorted order. The rows hold each count in a dtype that holds the largest kept total,
  which bounds every sum. They take `temporaryDiskBytes` of disk, which construction checks, and
  the end of an import or `close` removes them, as does the garbage collection of a reader that is
  never closed. A later import sorts the file again and raises `ValueError`, `RuntimeError`, or
  `OverflowError` when the file holds a different number of entries than at construction, when a
  kept cell holds a different number of entries or of distinct features, or when a count exceeds
  the largest one that construction found. Other changes, such as a lower count, import as the
  file now holds them, as the sorted paths import them. `CrDirReader` gains `temp_dir`.
- `MtxReader`, `CrDirReader`, `CrH5Reader`, and `H5adReader` take a keyword-only
  `duplicate_feature_ids`. The default `"error"` rejects repeated feature IDs, as before, with a
  message that names the option. `"make_unique"` keeps the first occurrence of each ID and
  renames each later one, in file order and across assays, by appending `-1`, `-2`, and so on,
  skipping a name that is already an ID, and logs a warning with the number of renamed IDs; an
  antibody that repeats the ID of an earlier gene becomes, for example, `CD4-1`. Feature names
  are not changed, so an H5AD file without a feature name column takes the names from the IDs it
  holds; a Matrix Market feature reference matches the IDs of the feature sidecar; and repeated
  cell IDs still raise. `H5adReader.from_inspect` passes the option to the reader, and
  `H5adReader` caches the resolved IDs, so it warns once per reader.
- Metadata column names: H5AD readers and inspection list dataframe columns from
  `column-order` and resolve each listed name as an HDF5 path, so columns that old AnnData
  versions nested under `/` are imported instead of skipped. Tables without `column-order`
  still list their direct children, and a nested index named by `_index` resolves either way.
  `H5adReader` rejects a `column-order` attribute that does not hold names when it is
  constructed, before a writer opens its destination. Every import writer stores a source cell or feature column
  whose name contains `/` or `\` under the name with `_` in their place, and logs the rename.
  Source names that are already valid keep their name; a renamed column whose name is taken
  gets the first free `_2`, `_3`, and so on, in source order. Reserved names are checked after
  renaming. Matrix Market feature-reference columns with separators are renamed instead of
  rejected. `inspect_h5ad` sees such columns, and `uns/batch_condition` columns map to stored
  names. CyteBase `obs_summary` uses stored names while `h5ad_keys` keeps source names. The
  original name is not recorded in the store, and `to_h5ad` exports the stored names.
  `DataStoreMerge` rejects a `source_column` or
  `prepend_text` with a separator or the mask prefix, at construction and again when planning,
  and run snapshots and stored selections treat `\` like `/` and name the `_` spelling. H5AD
  listing keeps a nested group visible when resolved names do not cover all of it, so the reader
  reports it, and leaves datasets with more than one dimension out of the planned names. A 10x
  feature-reference column that is empty for every feature is not planned.
- Seurat: `SeuratReader` and `inspect_seurat` resolve sidecars only inside `sidecar_root` (default:
  the `.rds` directory), and stream sources need it for sidecar-backed layers. Counts containing R
  `NA` raise `missing_count_value`. Dimnames and LogMap identifiers override names stored in
  sidecars. Factor metadata keeps empty levels. Transposed BPCells nodes, MergeFragments peak
  counts, and RegionSelect boundaries follow BPCells, so re-imported counts can differ. TileMatrix
  `fragments` mode counts each tile that holds one of a fragment's insertions, at `start` and `end -
  1`, so a fragment whose insertions fall in two tiles of one range counts in both instead of only
  the first; stores imported from such matrices must be re-imported. HDF5 sidecars in H5AD layout
  need `encoding-type` or `h5sparse_format` and take axis names only from the index named by
  `_index`; other HDF5 sparse groups ignore `sparse_layout` and `layout` attributes.
- Seurat partial imports: metadata columns decode one at a time, so a column that cannot be
  decoded (a list or matrix column, an empty or repeated name) is left out with a
  `skipped_metadata_column` notice, and `SeuratReader(cell_metadata=...)` includes or excludes
  columns by name; a column named in an include list must decode. `integer64` columns import as
  64-bit integers and `Date` and `POSIXct` columns as ISO 8601 text; `as.character()` of doubles
  (a `deferred_string`) is formatted with 15 significant digits as R does. Row names, Dimnames,
  and list names may be ALTREP. A legacy assay with an empty `counts` slot, such as
  `IntegrateData`'s `integrated` assay, reports `counts_layer_missing`. With the default
  selection, `SeuratToZarr` skips assays and reductions that cannot be imported, with
  `skipped_assay` and `skipped_reduction` notices, and takes `default_assay`, which an active
  assay that is not imported requires; an active `SCTAssay` gives way to the assay of raw counts
  that its models were fitted to. A reduction needs its `assay.used` only for loadings: without
  it, the coordinates import under the default assay without loadings. Reductions of some cells,
  or of the cells in another order, align by name over a cell selection of their cells, and
  Assay5 cells may follow any order. A reduction is a display embedding when it has two or three
  columns and its key names UMAP or t-SNE (or it is named `umap`, `tsne`, or `t-sne`), or as
  `reduction_roles` maps it. The RDS parser rejects attributes that are not a pairlist with
  `RdsFormatError`, reads small values through its read-ahead window, scans character vectors in
  bulk, and hashes compressed input while it decompresses it.
- Exports: `to_h5ad` writes AnnData 0.2.0 encodings and omits `_index` from `column-order`;
  `to_mtx(compress=True)` adds a feature-type column.
- Plotting: `dotplot` and `matrixplot` pool only features of one assay that share an explicit
  label and raise for other shared labels; `matrixplot` orders groups like `dotplot`.
  `marker_heatmap` clusters unclipped z-scores. Continuous color limits follow one policy across
  plots, category scales show only observed categories, `compose_results` keeps panel and raster
  colorbars and honors log scales, and plot functions close the figures they created when they
  raise. `distribution` reports a missing pair value with the `compare.test` message. Default
  category colors range over every value of the colored column or label artifact, so subsets keep
  their colors. Embeddings draw categories and unsorted continuous colors in a seeded shuffle
  (`seed=0`, `None` keeps stored order) and sort feature colors high on top; they settle layout
  without rendering points, and on-data labels move at most about one label height and stay
  nearest their own cluster.
- `cytearc.agent`, the bounded single-RNA agent workflow, is removed together with the `agent`
  extra and its pydantic-ai dependency. AI-assisted analyses call the public API, guided by the
  skills in `skills/`. CyteArc neither reads nor migrates the run directories and the
  `agent_results` groups that earlier releases wrote, and writer destinations no longer count
  `agent_results` among the groups that CyteArc writes.
- Removed public API: `cytearc.system_call`, `cytearc.get_log_level`, `cytearc.GffReader`,
  `cytearc.coordinate_melding`, `cytearc.utils.iter_column_blocks`, `cytearc.utils.rss_peak_tracker`,
  `cytearc.matrix.Block`, `ChunkedArray.blocks`, `map_blocks`, `dot`, `std`, `chunks`, and
  `nthreads`, `Assay.to_raw_sparse`, `Assay.mean_features`, `cytearc.assay.rna_assay_type_names`,
  `MetaData.mount_location`, `unmount_location`, `remove_trend`, and `insert(location=)`,
  `cytearc.cytebase.Repository.list_files` and `open_zarr`, `DataStore.set_default_assay`,
  `last_execution_report`, `calibrate_label_transfer_threshold`, `metric_lisi`, and
  `load_metric_lisi` (use `cytearc.metrics.compute_lisi`), `cytearc.clustering.balanced_cut`,
  `BalancedCut`, and `paris_dendrogram`, `cytearc.neighbors.wnn_integration`,
  `cytearc.embeddings.run_harmony` (use `fit_harmony` or `DataStore.reduction.harmony`),
  `cytearc.metrics.compute_simpson`, `knn_to_csr_matrix`, and `report_technical_nesting`,
  `cytearc.mapping.array_hash`, `array_store_hash`, and `conformal_prediction_sets`,
  `MappingReference.fetch_layout`, `cytearc.quality_control.write_doublet_target_zarr`,
  `cytearc.readers.get_file_handle` and `read_file`, `H5adReader.open_clone`,
  `LoomReader` and `LoomToZarr` (Loom import, including agent ingest; convert Loom files to
  H5AD first), import-result `artifactRefs`, `cytearc.writers.bed_to_sparse_array`,
  `create_cell_data`, `load_count_store`, and `load_zarr`, `cytearc.utils.load_zarr` (use
  `cytearc.load_zarr`), `storage.parallel.map_shards`, `cytearc.plotting.collect_legends`,
  `FeatureSummary`, and `register_theme`, `recipes.run_plot_recipe`, `PlotOutput.step_name` and
  `written_path`, `PlotRecipeResult.results`, several `SeuratReader` members, the parameter
  tuning handoff, Pareto, WNN, and refinement exports, `AgentRunConfig.thinkingOffProfile`, and
  `AgentOrchestrator.initialize_request`.
- Pipeline records keep at most 512 characters of an error or interruption message and end a longer
  one with `...`. An interruption with a longer message now ends the run as interrupted instead of
  raising `ValueError`.
- Pipeline signal handling never waits for a lock, so a second signal cannot deadlock a run.
- A pipeline stage setting means exactly what the same keyword means on the stage's method, and an
  omitted setting takes that method's default, except where a recipe fits it to its data: an ADT
  run's `pca` `dims` defaults to one fewer than its panel's antibodies, at most the PCA default, an
  ATAC run's `prevalent_peaks` `top_n` to at most one fewer than the assay's peaks, and with Harmony
  an RNA run's `doublets` `sample_column` to the Harmony batch columns. Non-finite settings raise
  before a run record is created.
- Pipeline t-SNE settings get the checks of `embeddings.tsne` when the recipe is resolved, before a run
  record exists. A missing `sgtsnepi` only logs a warning there, because a stored embedding can be
  reused without it.
- Several processes may write one store at once: analysis calls and runs write only their own artifacts and run records, and the calls that rewrite shared state, such as table edits, assay changes and `artifacts.prune_incomplete(dry_run=False)`, need the store to themselves ([Several processes on one store](../concepts/provenance.md#several-processes-on-one-store)).
- Importers no longer delete their destination (`cytearc.storage.destinations`). They and
  `SubsetZarr` raise `FileExistsError` for a destination that holds any key, and `ValueError` for a
  local destination inside a Zarr store or a destination whose root group is an assay group. Each
  importer gains `overwrite: bool = False`, which replaces only a CyteArc store that no `DataStore`
  has opened, as `SubsetZarr(overwrite_existing_file=True)` now does; a prepared store and content
  that CyteArc did not write are never replaced. A subset source is prepared, so
  `overwrite_existing_file=True` no longer deletes it through another path or store object.
- Local paths reach Zarr as `pathlib.Path`, so names that hold `#`, `?`, or `;` open as written.
- `SubsetZarr` raises `ValueError` before it writes anything unless all its assays come from one
  `DataStore`. It compared only their numbers of cells, so assays of two datastores of one size
  were accepted and the subset paired one dataset's cell IDs with the other's counts.
- `SubsetZarr`, `DataStoreMerge`, `mount_datastore`, and `repack_store` refuse a source store that
  holds a pending derived assay before they write anything.
- `subset_assay_zarr` never replaces anything in its store: an `out_grp` that overlaps `in_grp`
  raises `ValueError`, and an existing `out_grp` raises `FileExistsError`.
- `to_h5ad` writes a temporary file in the target's directory and moves it over the target once
  complete, so a failed export leaves an earlier file of the same name intact.
- Replacing a metadata column (`MetaData.insert(..., overwrite=True)`, `update_key`, `reset_key`)
  encodes the new values first and restores the previous column on any failure or interruption. Text
  that is not valid UTF-8 raises `ValueError`.
- `MetaData.insert` records missing values in the column's missing mask instead of inventing them:
  its `fill_value` default changes from `np.nan` to `None`. An explicit `fill_value` must fit the
  column's dtype exactly, or `ValueError` is raised before the store changes. `I`, `ids`, and
  `names` never hold missing values.
- Per-cell values reach a store only keyed by cell ID, in every store, a breaking change within 1.x: a store's cells need not be in the order of values computed elsewhere, as a merge reorders them, and positional values landed on the wrong cells without an error. `MetaData.insert` and `update_key` on the cell table take a pandas Series whose index holds the cell IDs of every row or of the rows that `key` selects, and raise `TypeError` for arrays, lists, tuples, pandas arrays, a bare `pd.Categorical`, and a Series with a `RangeIndex`. `DataStore.reduction.import_coordinates` takes only a DataFrame indexed by cell ID, and `SubsetZarr` replaces `cell_idx` with `cell_ids` and keeps store order, whatever order the IDs come in. Each refusal names the call and shows the fix, `pandas.Series(values, index=ds.cells.fetch_all("ids"))` or its DataFrame form. The per-cell inputs of computations and plots follow the same rule and leave out values of other cells: the `initialization` DataFrame of `embeddings.umap`, `tsne` and `localmap`, `trajectory.pseudotime(ss_vec=)`, `trajectory.fate(direction=)`, the `query_batches` DataFrame of `mapping.run`, the `target_groups` of `mapping.compute_scores`, `plots.mapping_score` and `plots.mapping_evidence`, the `known_labels` of `plots.mapping_confusion` and `plots.mapping_calibration`, `LabelTransferResult.label_vote_shares`, whose record gains the `cell_ids` of its cells, and the `point_sizes` of `plots.embedding`. Feature tables keep positional values, because feature order does not change, and `subset_assay_zarr` and `write_renorm_subset_to_zarr` keep taking store rows.
- Every import writes its cells in a uniformly random order by default, `shuffle_cells=True` with `shuffle_seed=0`, a breaking change within 1.x, so that any contiguous slice of a store is a random sample of its cells. Each cell keeps its row in the file in the protected int64 cell column `sourceRow`, the cell table records the seed in `cellOrder`, and exports write the cells in the file's order by default, `cell_order="source"` ({ref}`cell order <cell_order>`). `shuffle_cells=False` keeps the file's order and writes neither `sourceRow` nor `cellOrder`; the {ref}`cell order <cell_order>` page lists how its store still differs from the one that CyteArc 1.4.0 writes. A file imported again with the shuffle gets a store in another order, so its dataset fingerprint differs from the store that an earlier release imported. Stores imported before keep their order, hold no `sourceRow` and export in stored order, which is their file's order.
- `MetaData.multi_sift` raises `TypeError` for a string `columns`, `lows`, or `highs` (a string
  `columns` was split into characters), and `ValueError` when the columns and bounds differ in
  number.
- `CSVtoZarr` requires one `cellDataDtypes` entry for each `cellDataCols` column and raises
  `ValueError` otherwise; unpaired columns used to be dropped silently.
- Assay types are strict presets: `RNA`, `ATAC`, `ADT`, `HTO`, `CRISPR`, `ANTIGEN`, `CUSTOM`,
  `GeneActivity`, `GeneScores`, `URNA`, or `Assay`. `DataStore(assay_types=...)` raises `ValueError`
  for an unknown key or value, and a read-only open whose explicit type differs from the recorded
  one raises `ValueError` naming the remedy (open once with `zarr_mode='r+'`). Each assay exposes
  its resolved type as `Assay.assayType`.
- `DataStore.summary()` reports each assay's resolved type (`Assay.assayType`) instead of the raw
  `assayTypes` record.
- `DataStore(min_features_per_cell=...)` must be an integer of at least -1. A writable open keeps
  `I`, with a warning, when the filter would remove at least half of the active cells; the earlier
  guard compared the threshold with the median, so an ADT panel of ten features lost every cell.
  Derived assays no longer filter `I`. A writable open prepares assays and records `assayTypes`
  and `defaultAssay`; only the first writable open of a store filters `I`, and it records the
  threshold in the cell table. A read-only open writes nothing.
- `mount_datastore` checks its forwarded `DataStore` options before it creates the target, and
  deletes a target whose first open fails, so the mount can be retried.
- `DataStoreMerge` keeps per-cell assay membership: the merged `<assay>_I` is False for the cells
  whose source lacks the assay.
- Membership survives export and import. `to_h5ad` and `to_anndata` without `run` declare the
  exported assay's `<assay>_I` in `uns["cytearc"]["assayMembership"]`, and `H5adToZarr` restores it.
  Import writers skip, with a warning, other source columns named `<assay>_I`.
- Membership columns are protected: `MetaData.insert`, `update_key`, and `reset_key` refuse
  `<assay>_I` of any assay, and `drop` refuses a column that records membership. `add_grouped_assay`
  and `add_melded_assay` copy the source assay's membership to the new assay.
- Seurat imports with `assay_layers` record a cell that only an unselected layer holds as unmeasured
  (False in `<assay>_I`).
- Analysis fails closed on cells that an assay did not measure (`<assay>_I` False): every operation
  that reads an assay's values raises `UnmeasuredCellsError`, a `ValueError` that names the counts
  and the remedy, before it plans or writes. Build analyses over a selection from
  `select_measured_cells`.
- `DataStore.select_measured_cells(assay, *, cell_selection=None)` keeps the cells of a selection
  that an assay measured, and returns the selection itself when the assay measured every cell.
- Display reads show unmeasured cells as missing: their feature values are NaN, normalization is
  fitted over measured cells only, embedding plots draw them in `missing_color`, and summary plots
  leave them out of every statistic and of `n_cells`.
- Plots of feature values record `provenance.extras["unmeasured_cells"]` when an assay did not
  measure some plotted cells, and an embedding color without any value records None in
  `extras["color_limits"]` and draws no colorbar unless its scale sets limits.
- Quality-control filters treat `<assay>_nCounts`, `<assay>_nFeatures`, and the assay's percentage
  columns as reads of that assay, so `qc.auto_filter`, `qc.filter`, and pipeline filtering
  refuse unmeasured cells with `UnmeasuredCellsError`. Earlier, their zero metrics set the MAD
  bounds.
- `compare.compute_bulk` checks only the cells that it reads. A metadata grouping without `cell_selection`
  reads the live `I` cells without a snapshot, so `compare.compute_bulk` writes nothing.
- An operation checks its arguments and assay type before membership, and both before the
  `PermissionError` of a read-only store.
- Exports that cannot declare membership refuse unmeasured cells: `to_mtx`, and `to_anndata` layers
  of an assay other than the exported one. `to_h5ad` and `to_anndata` without layers declare
  membership.
- `cytearc.metadata.selection.CELL_VALUE_NAMES` names the canonical per-cell array of every
  cell-aligned artifact kind and replaces `GROUPING_VALUE_NAMES`. Readers no longer fall back to a
  `values` array, and other kinds raise `ValueError`. `select_cells` accepts `pseudotime` artifacts.
- `DataStore.artifacts.load_values(ref, *, value=None, cell_selection=None, cell_ids=True)` returns a `cytearc.metadata.CellValues` (values, cell ids, and missing mask) for any cell-aligned artifact. The read is checked against the memory budget before anything is read. `cell_ids=False` leaves the cell ids out of the read and of that check, so `CellValues.cell_ids` is None and `to_pandas` raises `ValueError`; the lineage tree plot reads its labels this way.
- `select_cells` reads its values through the reader of `artifacts.load_values`, so its refusals take
  that reader's messages, and the read is checked against the memory budget.
- `FeatureRef` checks `value` against `by`: an index must be an integer and a name or id must be
  text, else `TypeError`. `1.9`, `True`, and `"2"` no longer select features.
- `clip_fraction` of `get_cell_vals` and of embedding plots must be at least 0 and less than 0.5,
  checked before any value is read. `cytearc.rescale_array` requires `frac` greater than 0.5 and at
  most 1.
- `DataStore.to_anndata` raises `ImportError` when `anndata` is not installed, instead of logging an
  error and returning None. `to_h5ad` does not need `anndata`.
- `to_anndata(run=run, matrix="normed")` and `to_h5ad(..., run=run, matrix="normed")` export the
  run's stored `normalized` artifact over its feature selection, such as the highly variable
  features of an RNA run: the values that the run's reduction read. Before, a run export normalized
  again over the whole feature universe and never matched the run.
- One streaming H5AD writer (`cytearc.writers.export`) writes every export with h5py block by block
  and converts dense blocks to CSR in bounded steps, so no complete matrix is held. Live export
  files are unchanged.
- Run exports decide their categoricals themselves: repeated or missing text becomes a categorical
  with naturally ordered categories, so `to_anndata(run=...)` and the H5AD file agree. Run-export
  files differ from those that AnnData wrote before: `X` is compressed with int64 indexes, text is
  `string-array`, and empty groups are not written.
- Artifact provenance gains an optional `revision`, an integer of at least 2; revision 1 is recorded
  by omission, so no existing identity changes until an operation gains a revision
  ([](operation_revisions.md)). A superseded artifact is not reused, and planning logs `Recomputing
  <operation>: ...`. `ArtifactStatus` gains `revision`, `current_revision`, `is_current`, and
  `superseded_by`, and lineage reports mark superseded artifacts `stale`.
- Producers check the arrays that must hold only finite values as they write them
  (`cytearc.storage.finite_values`): normalized data, reductions, batch corrections, embeddings,
  neighbor distances, and graph weights. A non-finite value raises `NonFiniteArtifactError`, a
  `ValueError` that names the operation, the array, and the row, and nothing is published.
- Reuse never checks for non-finite values: an artifact is reused when its provenance matches.
  To recompute a normalized artifact that holds NaN, pass `invalidate_cache=True`.
- Normalized data is held to the finite-value contract: a NaN from a custom normalizer, or the
  `log1p` of a count below -1, raises `NonFiniteArtifactError` from `features.normalize` instead of
  being stored. The public `cytearc.writers.chunked_to_zarr` and `write_renorm_subset_to_zarr` do not
  check.
- Saved normalization applies the configured normalizer: with `norm_dummy` or a custom RNA
  normalizer, `renormalize_subset=True` no longer stores library-size values.
- `log_transform` means `log1p` of the configured normalizer's output, in float64, on every path. A
  normalizer applies only the flags that it supports (`applicable_normalization_flags`), and
  defaults turn flags on only for the RNA library-size normalizers (`default_normalization_flags`).
- `log_transform=True` with CLR, `norm_lib_size_log`, or an ATAC normalizer, and `renormalize_subset=True` with CLR, `norm_dummy`, or an ADT or generic assay, raise `ValueError`. To plot the logged stored values of any assay, its counts or the values of an assay imported from normalized values, use `NormalizationSpec(source="raw", transform="log1p")`.
- Every library-size path divides by one definition,
  `cytearc.assay.normalization.library_size_divisors`: a zero total becomes 1, and a negative or
  non-finite total raises `ValueError` naming its source before any result is saved. Results for
  valid totals are unchanged.
- `scores.aucell` and query projections accept bool count stores, and query projections reject complex
  counts with `TypeError`.
- `ChunkedArray.mean` accumulates in float64 on every axis, and variances merge per-block moments,
  so a constant feature's variance is exactly zero.
- Connectivity weights follow umap-learn: each cell's kernel is fitted with the cell itself at
  distance zero, so rows sum to `bandwidth * log2(k + 1)`.
- UMAP identities record only machine-independent settings. `nthreads` controls execution, and
  `symmetric_graph` and `graph_upper_only` accept only booleans.
- ANN thread counts control execution; `ann_parallel` identifies a parallel index. A serial index is
  still built on one thread, while `graph.neighbors` queries any index on the datastore's
  `nthreads`, which never changes the neighbors.
- `embeddings/umap.py` drives the layout's epochs with a loop adapted from umap-learn's `optimize_layout_euclidean`. A serial layout runs umap-learn's epoch function compiled with the same options and Numba's `nogil`, cached like umap-learn's kernels, so other Python threads run during an epoch and the layout is umap-learn's to the bit. `qc.doublets` simulates its samples one at a time and scores as many at once as the workers and the memory budget hold, each charged its points, index, and the larger of its index's build and a query block of at most 4,096 points. A simulation plans its steps as it would alone and waits for each to fit beside the samples being scored, and each index is built on one thread: a sample of `_INDEX_SPLIT_POINTS` points or more is indexed in `_INDEX_PARTS` parts, point `i` in part `i mod _INDEX_PARTS`, so each part holds cells and simulated doublets of every stretch of the sample, built at once on the sample's threads from contiguous copies of their rows, which the build is charged, searched to the depth that they share and merged by each candidate's uint64 key of distance and position, so the artifacts do not depend on `nthreads`, and `DoubletIndexSettings` takes no `parallel`.
- `graph.ann_index` defaults to `ann_m=24`, `ann_efc=200`, and `ann_ef=200` (before, 48, 50, and 50). An `ef_construction` below `2 * M` built indices whose searches missed every true neighbor of some cells between well-separated clusters, 4.5% of 200,000 clustered cells (recall 0.916). On about 1,000,000 cells (Tabula Sapiens and a lupus PBMC atlas at 21 and 50 PCs, and a clustered mixture), the earlier defaults gave recall@11 of 0.896 to 0.991, with up to 0.92% of cells without a true neighbor. The new defaults keep recall@11 and recall@30 at or above 0.995 and such cells below 0.05% on four of the five sets, and reach recall@30 of 0.988 on 50-PC PBMCs, whose remaining misses lie within 1% of the exact k-th distance. The search depth of 200 is the larger gain on homogeneous cells; `ann_m` 24 matched 32 there and builds faster in less memory. The serial build takes about three times as long as with the earlier defaults. Defaults record their own values, so default graphs, and the pipeline's, get new identities, and explicit settings keep theirs. The index's `ann_ef` (default 200) is the smallest default search depth of its queries; it never changes the index. `graph.neighbors` takes `ann_ef`, by default `max(index ann_ef, 2 * k)`, never fewer than `k + 1`. Its identity records the depth it used as the parameter `ann_ef` only when that differs from `max(index ann_ef, k + 1)`, the depth of the index's own `ann_ef` as hnswlib applies it, which every earlier query searched. This is the one canonical rule: a neighbors artifact without `ann_ef` searched its index's depth. An earlier neighbors artifact whose depth is unchanged, such as a default query of `k` up to 25 on an index of `ann_ef` 50, or up to 100 on one of 200, therefore keeps its identity; it is reused, on a read-only store too, when it holds the query's diagnostics. An explicit `ann_ef` equal to that depth names the same artifact. A query whose depth grew, such as `k` of 30 at depth 60, records the depth and is computed again from the same index. Mapping projections still query with the index's `ann_ef`. A query saves the percentage of cells that it found among their own neighbors as its `selfHitRate` diagnostic, and a rate below 99.5% warns each time the query is computed or reused.
- `embeddings.umap` forms the fuzzy union of the graph itself, so `symmetric_graph=True`, which
  united an already symmetrized graph a second time (each weight `w` became `2w - w**2`), and
  `graph_upper_only=True`, which left the union unchanged, raise `ValueError`. UMAP embeddings
  saved with `symmetric_graph=True` stay loadable but can no longer be requested; recompute them
  without the flag. `clusters.leiden`, `embeddings.tsne`, and the pipeline's `leiden` and `tsne`
  settings refuse `graph_upper_only=True` without `symmetric_graph=True`, which loaded the graph
  unchanged under a second identity. No accepted request computes anything new, so neither change
  needs an operation revision.
- `graph.ann_index` and `embeddings.initialization` accept `rand_state=0`.
- `embeddings.umap` and `embeddings.tsne` check that an initialization reference is an
  assay-scoped `embedding_initialization` before they read the graph, and name
  `embeddings.initialization`; they read the initialization before the graph.
- SNN integration refuses connectivity maps of different `k` before it plans or loads any of them,
  naming the remedy; before, it failed after loading them.
- densMAP over equal local radii adds no density term and returns the UMAP layout of the same seed
  instead of NaN coordinates; a non-finite radius raises `ValueError`.
- t-SNE has one backend, the optional `sgtsnepi` package, and `embeddings.tsne` never runs an `sgtsne`
  executable. `temp_file_loc`, `parallel`, and `nthreads` are removed, so t-SNE identities change
  and earlier embeddings are recomputed. `export_knn_to_mtx` is removed.
- `embeddings.tsne` validates its numeric settings before it reads the graph and records `lambda_scale` and
  `box_h` as floats.
- `embeddings.tsne` raises `ImportError` naming the `tsne` extra when `sgtsnepi` is missing (wheels exist
  for Linux x86_64 and for macOS 26 or newer on arm64). Reusing an existing embedding needs no
  backend.
- `pca={"dims": 0}` builds an RNA run's graph on the normalized artifact instead of an identity
  reduction, so the run has no `pca` output and no reduction artifact. It needs `doublets=False`,
  no `harmony`, and no other PCA settings; otherwise the recipe raises `ValueError` before the run
  starts.
- Harmony: a cluster whose cells cancel keeps a zero centroid instead of NaN, `fit_harmony` raises
  `ValueError` for non-finite results, and `batch_levels` follows design order.
- `clusters.membership_strength` stores the fraction of a cell's graph neighbors that carry the cell's
  own label.
- Marker `fold_change` is `mean / mean_rest`: `+inf` for a feature that no other cell expresses,
  and NaN when both means are 0 or either is negative. `load_marker_table` refuses tables without
  `fold_change_policy`.
- `features.hvgs` and the RNA recipe's `hvg` settings check every option before anything is
  written: `min_cells` an integer of at least 0, `top_n` and `n_bins` integers of at least 1,
  `lowess_frac` from 0 to 1, `keep_bounds` a boolean, and `bin_strategy` `"adaptive"` or
  `"fixed"`. Floats such as `min_cells=20.0` now raise.
- `features.hvgs` takes `flavor` (`"cytearc"`, the earlier method and default; `"seurat_v3"`; `"pearson_residuals"`) and `batch`, a cell column that it snapshots or a label artifact, and combines batches by the number of batches in which a gene is highly variable, then its median rank. Selections of the cytearc flavor over all selected cells keep their provenance; the other flavors and batch-aware selections record `cell_selection`, `dataset_fingerprint`, `feature_snapshot`, and `batch` inputs, record `flavor` and its options only for the new flavors, and store `mean_nonzero`, `detected`, and with batches `batch_count` and `median_batch_rank`. `min_mean`, `max_mean`, `min_var`, and `max_var` filter candidates before `top_n`; before, a finite `min_var` ignored `top_n` and `max_var` applied after the cut. `min_cells` defaults to None: the cube root of the number of selected cells rounded up and at least 20, or for a selection of fewer than 381 cells 5% of them rounded up and at least 5, and `max_cells` None excludes genes detected in more than 99.5% of them, recorded as the resolved integers. Before, the default `min_cells` was 1% of the selected cells from 3 to 20, and earlier still the bounds were 20 and `n_selected - 20`. Defaults record their resolved values, so a default selection of fewer than 1,901 or more than 8,000 cells records a new `min_cells` and is computed again. The gene-family blacklist spares CCN1 to CCN6 (`^CCN[A-Z]`) and matches the current histone symbols. `select_hvgs` revision 2 covers selections with a finite variance bound, with `min_cells` 20 (every selection with the earlier default bounds), or with the earlier default blacklist. Revision 3 covers every selection: selections save the `selectedDetectionRatio` diagnostic, which a selection of an earlier revision reads as None ({ref}`diagnostics_added_after_a_release`), so the next call computes a saved selection again, with the same genes for the parameters it records. Batch-aware selections of the cytearc flavor score each batch's values under the assay's normalizer and size factor and record them as `normalization_method` and `size_factor`, as cytearc selections that leave out unmeasured genes do; revision 4 covers the batch-aware cytearc selections that record no normalizer, so a call under any normalizer computes them again and lineage shows them stale. `norm_pearson_residuals` is an RNA normalizer that takes only `renormalize_subset`.
- `features.prevalent_peaks` keeps the peaks whose prevalence ties at the `top_n` cutoff in feature order, and selections keep their identities ({ref}`stable_identity_result_changes`).
- `compare.compute_bulk(aggr_type="mean")` on RNA divides each cell by its library-size divisor, as `normed`
  does, which is 1 for a cell without counts. Before, such a cell made its group NaN, which was
  returned as zeros. `compare.compute_bulk` no longer replaces NaN with 0 and raises `ValueError` for a
  non-finite mean or sum. Recompute saved bulk tables of groups that hold cells without counts.
- A stored statistical-test result is reused only when it records every attribute that the request
  determines, `sample_by`, `pair_by`, and `summary_scope` included.
- Doublet simulation meets its heterotypic fraction (`simulate_doublet_pairs` loses `max_tries`),
  and `qc.doublets` raises `ValueError` when every selected cell has one cluster label and
  `heterotypic_fraction` is above 0.
- `qc.doublets` follows Scrublet (revision 2 of `run_doublet_detection`, for every artifact). Each
  sample of the new `sample_column` simulates doublets from its own cells, every cell by default
  (`cluster_sample_fraction=1.0`, `max_cells_per_cluster=None`), and scores its cells and doublets
  on an hnswlib index of the sample's PCA rows and doublets only, with the graph's ANN settings.
  The former pool of 5% of each cluster, at most 100 cells, reused every parent dozens of times
  and made rare clusters parent as many doublets as common ones. The artifact keeps the doublet
  probability in `values` and adds `raw_scores`, `predicted_doublets`, `simulated_scores`,
  `simulated_parents`, and a `samples` attribute with each sample's threshold, its method, calls,
  and estimated doublet rate; `CELL_VALUE_NAMES` lists `raw_scores` and the label array
  `predicted_doublets`, which `select_cells(value=...)` reads. Provenance records
  `sample_columns`, `expected_doublet_rate`, and `threshold` parameters and the
  `sample_assignments_fingerprint` input; `save_k` is recorded as the neighbors used, at most the
  largest sample's cells minus 1, so larger requests share one artifact. Defaults change:
  `simulation_ratio=2.0`, `heterotypic_fraction=0.0`, `save_k=30`, `smoothing_t=0` (0 is now
  allowed and keeps each cell's score), and `normalize_scores=False`; smoothing and scaling change
  `values` only. Doublets whose parents have ten or fewer features are scored like the others,
  and a doublet's library size for unrenormalized references is the sum of its parents'
  `<assay>_nCounts`. A Harmony-corrected graph is accepted with `sample_column`, and its samples
  are scored on the PCA it corrected. The RNA recipe scores a Harmony run within its batches on
  the corrected graph, without the former `doublet_graph` stage and its `uncorrected_*`
  artifacts, freezes the sample labels as the input stage's `doublet_sample_snapshot`, records
  `doubletSampleColumns` in its configuration, and adds the frozen cell field
  `predicted_doublet`. `select_cells` gains `value`, recorded only when it names another array
  than the canonical one, so existing selections keep their identities.
- `lisi_batch_mixing_score` ignores declared categories that no cell has, so labels from one
  observed batch raise `ValueError` instead of returning NaN or 1.0.
- `mapping_calibration` counts every cell with a known label in its coverage, cells without evidence
  included. Provenance records `n_without_evidence`.
- Harmony, WNN, and SNN check their memory need against the datastore budget before they read
  coordinates or graphs, and raise `MemoryError` naming the bytes needed.
- `graph.ann_index` and `graph.neighbors` check the hnswlib index against the memory budget before
  they build or load it. An index without a recorded `ann_m` raises `ValueError` asking to re-run
  `graph.ann_index`.
- Leiden clustering, UMAP, t-SNE, and `graph.connectivity` check the graph or neighbor matrices
  they load, and what they compute beside them, against the memory budget before they read them,
  and raise `MemoryError` naming the bytes, the cells, the edges, and the limit. The estimates
  live in the domain packages (`neighbors.graph.graph_load_memory` and
  `connectivity_peak_bytes`, `embeddings.umap.umap_peak_bytes`,
  `clustering.leiden.native_leiden_peak_bytes`, `embeddings.sgtsne.sgtsne_input_bytes`); the
  native Leiden estimate leaves out the per-worker scratch that a hub raises, and the t-SNE one
  the working memory of `sgtsnepi`.
- The trajectory loaders of a pseudotime and of a fate map's direction score, and the calls that score a pseudotime or a fate map, check their graph's load against the memory budget before they read it, beside what their caller holds and the numbering of the graph's components (`trajectory.pseudotime.component_numbering_bytes`) or the scoring (`trajectory.pseudotime.pseudotime_working_bytes`), so every trajectory call that reads a graph refuses before it reads it; `imputation.diffusion`, potency smoothing (`trajectory.potency.smoothing_bytes`) and `graph.load` do too. They read source and sink labels, vectors, IDs and direction scores first through charged reads, and keep the listed labels as codes (`trajectory.artifacts.listed_labels`). `trajectory.membership.membership_bytes` states what `lineage_membership` holds with its inputs, and `membership_load_bytes` what loading a saved membership holds; the calls size them from their records and pass them to the graph's check as its least, so one refusal names a budget that runs them, as `fate` passes `trajectory.fate.fate_mapping_bytes`, what mapping its fates holds. The curves' loader keeps the fate map's inputs that it validated, so `lineage_membership`, `load_lineage_membership` and `branch_cells` load the graph once. The loaders of saved feature analyses, `load_markers`, `load_aggregation`, `load_lineage_markers`, `load_drivers` and `load_lineage_aggregation`, size what checking and reading their saved table of every feature holds from its stored arrays (`trajectory.artifacts.marker_load_bytes`, `aggregation_load_bytes`, `lineage_statistics_load_bytes`, `lineage_aggregation_load_bytes`) and pass it to their graph's check as its least, which names the saved table where it needs more, as `plots.pseudotime_heatmap` and `plots.lineage_heatmap` add what drawing holds (`plotting.heatmaps.pseudotime_heatmap_bytes`, `plotting.lineages.lineage_heatmap_bytes`); the calls that compute them charge the check of a complete saved result (`marker_check_bytes` and the others) before they read it to reuse it.
- A Matrix Market import charges each parse of its file where the parse runs, at what `readers._matrix_market.matrix_market_parse_bytes` counts: pandas' reader buffers, the floats that pandas before 3.0 keeps for each chunk, and each line of a chunk, never more lines than the file declares. The producer of a file sorted by cell holds its parse beside its batches. A feature-major file, and an unordered file whose sorted rows a release removed, are parsed into rows before the counts write, so their producer copies batches out of those rows and is charged no parse; `CrToZarr` admits that sorting on its own (`MtxReader._sparse_import_preparation_bytes`) before it creates the destination and again before it prepares the rows, and a shuffled import before it reads the cells. The construction of a reader still sorts an unordered file's rows unchecked, before any budget exists.
- `run_cluster_selection` reads its sampled coordinates under the memory budget and raises
  `MemoryError` before reading when they do not fit.
- Dotplot size legends draw `SizeScale.areas` exactly, without the 180 pt² cap, and composite size
  legends show the child's 25% to 100% entries.
- `cluster_tree` keeps constant fill values (a fill of 5 has limits 5 to 6) and draws a single text,
  categorical, or boolean value as one category instead of a colorbar.
- Dot plot and matrix plot tables name their grouping columns by role (`group`, `subgroup`,
  `sample`), so `group_by` keys named like summary columns work. With `standardize="feature"`,
  `mean` keeps the raw means and a new `zscore` column holds the plotted values. The
  `tables["matrix"]` of `matrixplot` and `marker_heatmap` is indexed by `feature`, with one column
  per `group`.
- With `run=`, `DataStore.plots.embedding` colors by frozen cell fields, run outputs as
  `ArtifactRef`, or genes with an explicit `normalization=`, and `facet_by`, `subset_by`,
  `Highlight`, and `DensityOverlay` take frozen fields. Run plots record the run in
  `provenance.extras["run"]`.
- `matrixplot` and `marker_heatmap` validate `cluster_method` and `cluster_metric` before they read
  any data; `centroid`, `median`, and `ward` require `cluster_metric='euclidean'` and raise
  `ValueError` otherwise.
- CyteArc's warnings point at the caller's own line (`cytearc.utils.warnings.warn`), so a warning filter
  that matches a CyteArc `module` no longer matches them; filter by message or category instead.
- CyteArc imports on Windows: no module imports a POSIX-only module when it loads.
  `cytearc.utils.process_rss_mb` returns None where `/proc` is absent, and pipeline stages there
  record no RSS samples.
- The wheel is pure Python: the `sgtsne` executable, `bin/`, and `setup.py` are gone, and `sgtsnepi`
  is the optional `tsne` extra. The Docker image installs only the `extra` extra; build it with
  `--extra tsne` for t-SNE.
- A GitHub release uploads to PyPI only after the test and documentation workflows, the build, and a
  wheel smoke check pass on the tagged commit.
- Ensembl GFF3 file names whose assembly contains dots are recognized, so fly and rat references
  download again.
- A Seurat matrix specification that holds a mapping where a vector belongs raises
  `MatrixSourceError` naming the slot, instead of `KeyError`.
- Profiling fixtures name ribosomal features, so their files and checksums change; prepare fixtures
  under a new `datasetPrefixUri`.
- A forced profiling `createStore` job deletes its store prefix before it downloads; an unforced one refuses any non-empty destination. The stage imports in the file's order and does not measure the shuffle that imports apply by default, as `profiling/AGENTS.md` describes.
- Harmony is CyteArc's implementation of Harmony2: k-means++ seeding, a stabilized diversity
  penalty, a dynamic ridge penalty of `ridge_alpha` times each batch level's expected mass in a
  cluster, and batch pruning. `harmony_params` and the `fit_harmony` keywords rename `nclust` to
  `n_clusters`, `max_iter_kmeans` to `max_iter_cluster`, and `lamb` to `ridge_penalty`, remove
  `cluster_fn`, and add `ridge_alpha` and `prune_threshold`. The datastore calls
  `validate_harmony_parameters` before it reads data, and the pipeline when it resolves its recipe,
  before it creates a run record; it raises `ValueError` for an earlier key, naming its
  replacement or why it was removed, and `fit_harmony` raises `TypeError` for it.
  `max_iter_harmony` must be at least 1 and `ridge_penalty` positive. `HarmonyResult.ridge` is
  replaced by `ridge_penalty` and `active_levels`, both clusters by batch levels.
  `harmony_peak_bytes` takes `n_cells`, `dims`, `n_clusters`, `column_levels`, and the keywords
  `n_combinations` and `block_size`, without `nthreads`; the second parameter of
  `harmony_cluster_count` is `n_clusters`. These two and `validate_harmony_parameters` are public
  in `cytearc.embeddings.harmony`. The `Harmony` class (in `cytearc.embeddings` and
  `cytearc.embeddings.harmony`), `moe_correct_ridge`, `safe_entropy`, and `ClusterFn` are removed.
- `batch_correction` artifacts replace the `ridge` array with `ridge_penalty` (float64) and
  `active_levels` (bool), both clusters by batch levels, and add the `fit_parameters` attribute.
  Reuse requires both arrays, so a correction saved by the earlier implementation is never reused
  but stays loadable, and the next request recomputes the correction and everything built on it.
  The arrays and attributes that Symphony mapping references copy are unchanged, so references
  built from either implementation load and map without a compatibility branch.
- `qc.hto_demultiplexing` and `cytearc.quality_control.hto_demux` take a keyword-only
  `positive_quantile`, Seurat's `positive.quantile`, with the default 0.99: a real number, not a
  boolean, strictly between 0 and 1. Each HTO's negative-binomial cutoff is that quantile of its
  background fit. `hto_identity` artifacts already recorded the fixed 0.99 as
  `method.cutoff.quantile`, and the quantile is recorded there, so artifacts of the default keep
  their identities and are reused without a compatibility branch, while each other quantile has
  its own artifact. `qc.hto_demultiplexing` checks the quantile before it reads the selection.
- HTO demultiplexing assigns a singlet the one tag that its negative-binomial cutoff calls positive, not the tag with the highest CLR value, which in unbalanced pools could be a tag called negative. `hto_identity` artifacts gain the diagnostic arrays `max_id`, `second_id` (labels), and `margin` (float64), which `artifacts.load_values` reads with `value=`. This is revision 2 of `run_hto_demultiplexing` for every artifact; the method record keeps its fields, `singlet_assignment` included, so revision 1 artifacts are superseded matches that are logged and recomputed. The HTOs whose positive calls overlap their background, where fewer than half of the positive cells exceed the count that the background fit exceeds with probability `(1 - positive_quantile) ** 3`, are saved as the `overlappingHtos` diagnostic, each counted in every sample where it overlaps, with up to five named with their sample in `overlappingHtoExamples`, and a warning names them each time the identities are computed or reused.
- A background cluster of only zero counts, or a fit whose cutoff is 0, calls every nonzero count of its HTO positive. That cutoff stands only for counts without ambient tags: no background cluster holds counts of its HTO in most of its cells, and at most half of the cells hold counts of more than one HTO, as doublets do. Otherwise every HTO with a cutoff of 0 is refused in one `ValueError` that names them, the evidence of ambient tags and the remedy, since such an HTO is unused in the cells of its background, as when pools of cells use different hashtags. This is revision 3 of `run_hto_demultiplexing`, for every artifact.
- `qc.hto_demultiplexing` takes `sample_column`, the cell column of each cell's sample, read through `datastore._operations.cell_samples` and charged to the operation's ledger; each sample is demultiplexed on its own, as a call on its cells would be, and the artifact records the column as a parameter and the fingerprint of the cells' samples as the input `sample_assignments_fingerprint`, both only when given. Errors from a sample's demultiplexing name the sample. It also takes `hashtags`, the hashtag IDs to demultiplex, as one list or, beside `sample_column`, as a mapping from each sample's label to its own, which must name every sample of the selected cells and no other, checked against the assay's IDs after the selection is read and before the counts are. The artifact records them in the assay's order, and only when given, so calls without them keep their identities. Hashtags without a count in the selected cells are left out, with an INFO log, instead of refused, and a selection in which no chosen hashtag has a count is refused. The `samples` attribute of an `hto_identity` artifact lists, for each sample, its `label` (None without `sample_column`), its cells, the hashtags demultiplexed, each one's integer cutoff, and those left out as `withoutCounts`; reuse requires the attribute, with a label in every entry, and the write checks it. The `rna` recipe's `hashing` stage takes `hashtags` and `sample_column` and checks them before the run.
- `qc.auto_filter` takes `metric_policies`, the MAD policy of named metrics: `transform`
  (`log1p` or `identity`) and `bound_direction` (`two_sided`, `upper`, or the new `lower`).
  Default policies follow what CyteArc wrote: `<assay>_nCounts` and `<assay>_nFeatures` are
  counts, an assay's `percentFeatures` columns and `quality_metric` artifacts of
  `run_feature_percentage` are percentages. Other metrics keep the name rule of earlier releases,
  with a warning. Default calls record the policies and bounds they recorded before, so their
  results and identities are unchanged; a percentage artifact whose name the rule did not
  recognize, such as `percentHb`, now records an upper bound only, a different identity. Only a
  percentage keeps its upper bound within 0 to 100, so an explicit raw upper bound of another
  metric is not cut to 100. Automatic filtering warns when its bounds remove more than half of the
  selected cells, and the MAD bounds of a log1p metric warn when they miss a second population,
  as empty droplets of a raw droplet matrix cause; provenance records neither warning.
- A writable open that skips its `min_features_per_cell` filter because at least half of the
  active cells would go issues a `UserWarning` that names a small antibody panel and a raw droplet
  matrix as causes, instead of only logging it.
- `qc.filter` checks bound types against the column before it reads metadata: a numeric or
  boolean column takes numbers, a text column text, and other columns no bounds. A mismatch raises
  `TypeError` naming the column instead of a NumPy comparison error. Bounds stay exclusive unless
  `keep_bounds=True`, unlike scanpy's `filter_cells`.
- Cell-cycle scoring and `Assay.score_features` count a repeated target feature once, at its first position. The recorded `s_gene_indices` and `g2m_gene_indices` keep the repeats, and revision 2 of `run_cell_cycle_scoring` applies only to scores that record a repeated index. Revision 3 applies only to unlogged scores of one S gene and one G2M gene, whose Pearson residuals were wrong in a merge of sources that measured different genes. Other scores keep their identities and results. A default gene that its symbol misses matches its previous HGNC symbol, from `cytearc.quality_control.cell_cycle_previous_symbols`, and the artifact records such matches as the `gene_aliases` parameter, which is omitted when empty. Matched aliases change the recorded indices, so they change identities without a revision. S and G2M scores read their genes and controls in one pass, from `countsT` when its bands touch fewer chunk bytes, with bit-identical results.
- `qc.feature_percentage` reads only the selected features and divides by the prepared
  `<assay>_nCounts` instead of summing every count of each cell (see
  {ref}`stable_identity_result_changes`).
- H5AD categoricals keep their categories: `H5adToZarr` stores `levels`, `ordered`, and, for cell
  columns, a categorical `display` with the colors of `uns["<column>_colors"]` on each imported
  categorical column of at most 10,000 categories and on imported cluster labels. Exports write
  such a column as that categorical, with its colors in `uns`. Earlier imports stored plain values
  and are not migrated; they export as before.
- A dataframe index that is neither the ID nor the name column no longer imports as a column named
  `_index`: it is left out when it repeats the IDs or names, and imports as `source_index`
  otherwise. Exports rename a store's `_index` column to `source_index` and a column whose name the
  export already uses to `<name>_2`, with a warning, instead of raising; stores are not changed.
- `inspect_h5ad` ranks count matrices by conventional name (`raw/X`, `layers/counts`,
  `layers/raw_counts`, then `X`, `layers/spliced`, others, and `unspliced` and `ambiguous` last),
  then by estimated total, samples up to 32 windows of 1,024 values across a matrix to decide
  whether it holds counts, which must be finite, non-negative, and whole, and warns when several
  matrices hold counts. It never takes a floating-point column as cell IDs, and when the obs
  index repeats IDs it says so and names `duplicate_cell_ids="make_unique"`, a new keyword of
  `H5adReader`. A missing feature name takes the feature ID.
- `embedding_roles` accepts `"coordinates"`, which imports an `obsm` array as `imported_coordinates`, and `DataStore.reduction.import_coordinates` imports a DataFrame aligned by cell ID, recording an optional `source` record in its parameters. `write_imported_coordinates` records `source` only when given, so Seurat and earlier imported coordinates keep their identities.
- `to_anndata` and `to_h5ad` take `cell_selection`, `obsm`, `obs`, `graph`, and `dtype`. Run
  exports write label fields with a categorical display (`clusters`, `leiden_*`, `paris`,
  `cell_cycle_phase`) as categoricals of string labels in natural order, with the display colors,
  where they wrote numbers before, and add the run's PCA as `obsm["X_pca"]` with `varm["PCs"]`
  (an ATAC run's LSI as `obsm["X_lsi"]`).
  Raw `uint8` and `uint16` counts export as `float32` unless `dtype` names another dtype.
- `to_mtx` writes a feature-type column without compression too, one type per assay, formats
  integer counts with NumPy, and compresses its three files with gzip level 6; the matrix text is unchanged.
- `CSVReader` reads its ID column as the text that the file holds, `NA` included, and rejects an empty or blank ID, and a count column whose name is missing or blank or reads as the same text as another's, such as `10` and `"10"`. It rejects bytes that the file's encoding, UTF-8 unless `pandas_kwargs` names one, cannot decode, with a `ValueError` that names the first line that holds them, an `encoding_errors` of `surrogateescape` or `surrogatepass`, which can keep such bytes as text that UTF-8 cannot encode, column names in `names` of bytes that are not UTF-8, and `pandas_kwargs` that set what the reader sets from its own arguments, such as `sep`, `header`, `skiprows`, `chunksize` and `index_col`, or a converter for the ID column. `SparseToZarr` rejects missing or repeated cell and feature IDs and converts COO, CSC, and dense input to CSR.
- `run_marker_search` is at operation revision 2, so marker tables of earlier releases are
  recomputed rather than reused. Tables store their statistics at full float64 precision instead
  of rounding them to five decimals, which kept one or two significant digits of ATAC TF-IDF
  means. `MARKER_STAT_COLUMNS` ends with `neg_log10_p_value`, `-log10` of the p-value, taken in log
  space for the normal approximation so that it neither underflows nor ties where `p_value` reaches
  0. A group that can be split from the other cells in at most 100,000 ways gets exact p-values
  from the permutation null of its rank sum, ties included, by the counting kernel that the exact
  Mann-Whitney test of `compare.test` shares; slots record that policy as `p_value_policy`. A group
  of fewer than two cells, or with fewer than two other cells, is skipped with a warning naming it
  instead of failing the search; the slot records each skipped group's cell count in
  `skipped_groups`, its cells stay in the rest of every tested group, and `markers.load` gives it
  no rows. `RankMarkerResult` gains `exact_p_values`, `tested_group_ids`, and
  `skipped_group_ids`.
- Marker tables of revision 1 stay loadable under an explicit read policy. A slot without
  `p_value_policy` must store exactly `MARKER_REVISION_1_STAT_COLUMNS`, the columns before
  `neg_log10_p_value`, and record no `skipped_groups`. `load_marker_table`, `markers.load`,
  `markers.export_csv`, and `marker_heatmap` read it with the five-decimal statistics and the
  asymptotic p-values it stored; `MarkerSlot.p_value_policy` reports
  `MARKER_REVISION_1_P_VALUE_POLICY`, `"asymptotic_tie_and_continuity_corrected"`, which
  `markers.load` logs, and `neg_log10_p_value` is derived as `-log10(p_value)`, `+inf` where the
  p-value underflowed to 0, before the filters and `sort_by` apply. The reuse validator rejects
  that layout, so `markers.search` recomputes such a table at revision 2 on a writable store and
  never reuses it, even under current provenance. Any other slot without `p_value_policy`, and any
  table without `fold_change_policy`, raises `ValueError`.
- A marker table names the child group of each tested group by the group's label, as earlier releases did, while every label can name one (`can_name_marker_group`). A table with a label that cannot, one that is empty or contains `/`, `\` or a NUL character, `.`, `..`, a Zarr metadata document (`zarr.json`, `.zattrs`, `.zgroup`, `.zarray`, `.zmetadata`) or the name of one of the slot's arrays, stores its groups by code beside the labels in its `group_labels` attribute and records skipped groups by code in `skipped_group_codes` ({ref}`marker tables <marker_tables>`). `MarkerSlot.groups` maps the label of each tested group to its child group in either layout, and `markers.load`, `markers.export_csv`, `marker_heatmap`, the reuse check of `markers.search` and the run summary read labels through it. The layout adds no operation revision: a table whose labels can all name child groups is written byte for byte as before and is reused as before, and earlier releases refused the other labels before they searched, so no stored table changes its meaning or stops being reused. Other labels that start with a dot, such as `.x`, keep the label layout, so an earlier release reads their tables. Earlier releases stored the Zarr v2 documents `.zattrs`, `.zgroup`, `.zarray` and `.zmetadata` by label in a Zarr v3 store; this release stores them by code, and still reads and reuses those tables.
- `markers.load` and `markers.export_csv` filter by default on `frac_exp >= 0.2`, `auc >= 0.6`,
  and `p_value_adjusted <= 0.05`; `min_score` defaults to `None` because the score falls with the
  number of groups and is capped by a group's size, and `None` disables any filter. They read the
  slot's metadata and feature index once for all groups, and `sort_by` orders rows by `"score"`,
  `"auc"`, `"fold_change"`, or `"p_value"` with deterministic ties, as
  `cytearc.features.sort_marker_results(table, sort_by)` does.
- `compare.compute_bulk` leaves out bulk columns without cells, which it returned as zeros, keeps
  them as NaN with `remove_empty_columns=False`, and reports the cells of each column in the
  `columns` table of its record. It raises for a `pseudo_reps` below 1, which it treated as 1, and for an unknown
  `feature_label`, which fell back to positions.
- `compare.test` validates and encodes its design once per call, through `prepare_group_comparison`, instead of once per key; `compare_group_distributions` gives each array the same result, bit for bit. A design without `sample_by` warns that it treats each cell as an independent observation: `compare.test` gives the warning before it reuses or computes its result, so a reused result warns as a computed one does, and prepares its design with `_warn_cell_level=False`, while both functions warn their direct callers.
- `read_gmt` drops a UTF-8 byte order mark. `create_bed_from_coord_ids` parses ids with
  `parse_coordinate_ids`, so chromosome names may contain `:` and other id forms raise
  `ValueError` naming the id. `binary_search` raises `ValueError` for ranges that are not sorted by
  start, for which it returned wrong overlaps.
- `qc.call_cells` calls cells in an unfiltered droplet matrix with EmptyDrops (Lun et al. 2019,
  Genome Biology 20:63), implemented from the paper and its supplementary materials. It writes an
  assay-scoped `cell_calling` artifact with operation `run_cell_calling` (parameters `lower`,
  `retain`, `n_iter`, `alpha`, and `random_seed`, recorded as requested, so None stands for the
  knee and the estimated precision; inputs `cell_selection` and `dataset_fingerprint`), whose
  arrays hold `total`, `log_probability`, `p_value`, `fdr`, and `limited` for each barcode (NaN
  and False at or below `lower`) and the feature-length `ambient` profile, and whose attributes
  hold the resolved `retain`, `knee`,
  `inflection`, `alpha` (None for the multinomial), and `n_ambient`. Reuse requires these
  attributes and the ambient profile. `cell_calling` is a cell-aligned kind whose canonical array
  is `fdr`. The called cells are a `cell_selection` with operation `call_cells`, parameter `fdr`,
  and inputs `cell_calling` and `prior_cell_selection`; its default barcodes are a
  `select_all_cells` selection of every row, narrowed by `select_measured_cells`. Random draws are
  counter-based SplitMix64 streams keyed by the seed and the iteration, so p-values do not depend
  on the thread count. `write_cell_data_artifact` gains `attributes`, stored before publication.
  The warning of a writable open that keeps `I` because `min_features_per_cell` would remove at
  least half of the active cells now points to `qc.call_cells` for unfiltered droplet matrices.
- Calls that take features tell apart features that share a name by their IDs. `imputation.compute_imputed` takes `FeatureRef` values beside names and resolves features through `resolve_feature_batch`, as plots and `compare.test` do: a name that several features share raises `ValueError` naming their IDs, where it imputed their mean, which `FeatureRef(value=name, reduction="mean")` now asks for, and a feature that the assay does not hold raises `KeyError` instead of `ValueError`. The refusal of `resolve_feature_batch` names the features' IDs. `markers.load` adds `feature_id`, the ID that the marker table froze, after `feature_name`. `plotting.lineage_trends` takes `FeatureRef` values in `features`, and `lineage_heatmap` and `pseudotime_heatmap` take them in `show_features`. These plots find features among the aggregation's retained features through `resolve_feature_rows` of `features/values.py`, and a name that several retained features share raises `ValueError` naming their IDs, where `lineage_trends` drew the first of them and the heatmaps labeled the last.
- `compare.compute_bulk` returns a `BulkProfiles` record of `features/aggregation.py` instead of a frame or a tuple of frames, in one step and without an adapter: `profiles`, the frame it returned; `columns`, each bulk column's `n_cells` as int64; and, with `count_detected=True`, which replaces `return_fraction=True`, `detected`, the int64 number of each column's cells whose raw count of each feature is above zero, from which `detected_fraction` derives the share that it returned as floats. `return_n_cells` is removed. A bulk column is labeled by its group label, or by a MultiIndex of the levels `group`, `subgroup` and `replicate` that the call uses, where its name joined the labels with `_` and `_Rep1`, so labels that joined into one name, which it refused, give distinct columns, and numeric labels stay numbers where `1.0` became the text `"1.0"`. `regulons.profiles` indexes its rows by the same group labels. `artifacts.load_values` takes a `CellField` beside an artifact and reads the column over a `cell_selection`, which it then requires, with its linked missing mask, through `resolve_cell_column` of `metadata/selection.py`, the read of a metadata grouping in `resolve_grouping` too; the read is charged against the memory budget as an artifact's values are.
- `DataStore.trajectory.curves_in_layout(curves, layout, *, lineages=None, df=None)` returns lineage curves drawn in a two-dimensional layout as a table of `lineage`, the sink label, `point`, `x` and `y`, which `plots.lineage_curves` draws under the text of the labels, and saves nothing. `cytearc.trajectory.build_cluster_tree(coordinates, labels, *, root=None, ends=None)` returns the tree that `trajectory.lineage_tree` saves, as a `cytearc.trajectory.ClusterTree` of the fields of `LineageTreeResult` without its artifacts. Both join the trajectory facade's 1.x exports, while the building blocks of `trajectory/lineage_tree.py`, among them the index-based `SpanningTree` that was named `ClusterTree`, stay internal. On a store opened read-only, `lineage_tree` refuses to save a tree with a `PermissionError` that says why and names `build_cluster_tree`.
- `DataStore.trajectory.lineage_membership(curves, *, band=0.5, distance_score=5.0, n_bins=10)` writes a `lineage_membership` artifact, scoped as its curves, with operation `call_lineage_membership` from `LineageMembershipArguments`, whose identity holds the curves, their cell selection and the rule's `band`, `distance_score` and `n_bins`. It is cell-aligned: its canonical `values` name the lineage each cell follows, `"shared"` or `"none"`, beside `members`, cells by lineages, and `valid`; it also stores `distance_limits`, lineages by bins, and for every pair of lineages in order `branch_pairs`, `branch_pseudotime`, `branch_progress` and `branch_cells`, the counts of shared and parted cells. `load_lineage_membership` returns a `LineageMembershipResult`, which joins the trajectory facade's 1.x exports, and `trajectory.branch_cells(membership, lineages, *, window=0.2)` writes a `cell_selection` with operation `select_branch_cells` whose inputs are the membership and its cell selection. `cytearc/trajectory/membership.py` holds the rule and the branch points, which never touch storage.
- `DataStore.trajectory.states(graph, direction, *, n_states, labels=None, cells_per_state=30, beta=10.0, max_iterations=None)` writes a `trajectory_states` artifact, scoped as its graph, with operation `find_trajectory_states` from `TrajectoryStatesArguments`, whose identity holds the graph, the direction, as an artifact or as the `snapshot_fate_direction` snapshot that `fate` saves of a Series, the graph's cell selection, `n_states`, `cells_per_state` and `beta`, and, only when set, `labels` and `max_iterations`. It is cell-aligned over the graph's cells: its canonical `values` name the state whose most likely cells a cell is among, missing elsewhere through a linked mask, beside `memberships`, cells by states, NaN outside the searched cells, and `valid`; one row per state it stores `state_names`, `roles`, `coarse_transitions`, `cell_share`, `walk_share`, `direction` and `cells`, and the `eigenvalues` as real and imaginary columns, with the diagnostics `searchedCells`, `cellsLeftOut`, `terminalStates`, `statesShortOfCells`, `crispness`, `crispnessOptimization` and `boundaryGap`, from which it warns; `crispnessOptimization` is `"converged"`, or `"stopped_at_limit"` when Nelder-Mead used all of its trials before converging. `load_states` returns a `TrajectoryStatesResult`, which joins the trajectory facade's 1.x exports, and `fate(sink_labels=states, sinks=...)` reads the artifact's labels as any label artifact's.
- `regulons.regulon_specificity` and `regulons.connection_specificity` compute through the blockwise kernels of `DataStore.regulons.specificity` and `DataStore.regulons.connection_specificity`, so their specificity scores equal earlier releases' up to rounding, about 1e-15, and their connection specificity indices equal them except where rounding moves a correlation across a pair's threshold. `connection_specificity` refuses a `margin` that is not a finite real number, and issues no NumPy warning for a regulon of constant activity, which still correlates 0. `regulon_specificity` refuses a missing or blank label with `ValueError` naming how many cells lack one, as `DataStore.regulons.specificity` does, where earlier releases scored None as a group of its own, gave NaN and a missing categorical value an all-NaN row, and failed on `pd.NA` with `TypeError`.
- These functions refuse with `ValueError` labels that would group otherwise than their text, `str(label)`, reads: values that would form one label but print differently, such as `1`, `1.0` and `True`, which earlier releases took for one label, and values that print alike but would form separate labels, such as `1` and `"1"`, or `np.float32(0.1)` and `0.1`, which they kept apart: `regulons.regulon_specificity`; the batch columns of `embeddings.fit_harmony`, and so of `DataStore.reduction.harmony`; the `query_batches` of `DataStore.mapping.run`; `metrics.cramers_v`, `directional_mapping`, `eta_squared` and `coefficient_estimability`, and so `association_pair` and `report_confounding`; `metrics.label_concordance_score`, `graph_connectivity`, `compute_lisi`, `ilisi_knn`, `clisi_knn`, `lisi_batch_mixing_score`, `silhouette_scoring`, `evaluate_cluster_separability`, `calculate_knn_cluster_similarity` and `calculate_weighted_cluster_similarity`; and `trajectory.build_cluster_tree`, `make_source_sink_vector` and `validate_source_sink_labels`. Labels of several types that print as they compare, such as `"a"` beside `1`, keep their groups, `0.0` and `-0.0` form one label, and a list's labels keep their own types where NumPy would cast them to one. `utils.arguments.require_labels_match_their_text` holds the rule.
- `PipelineAccessor.describe(recipe)`, also `ds.pipeline.describe(recipe)`, returns a `RecipeDescription` of the recipe's stage keywords: for each, a `StageDescription` of whether it runs when omitted, or the rule that decides, the public methods that it passes its settings to, and a `SettingDescription` of each setting's name, method, annotation, default, the rule of a default that the recipe fits, and whether a mapping must give it, with `to_dict()` for JSON values. `cytearc.quality_control` exports `match_gene_names`, which matches the cell cycle stage's gene lists to feature names, and its `GeneMatch` record.
- `PipelineAccessor.rerun(run, *, label, callback, cancel, **overrides)` runs a run's recipe with the keywords that `PipelineRun.settings()` returns, every keyword of the recipe but `label`, `callback`, and `cancel` as the run recorded them, with an override mapping merged into a stage's recorded mapping key by key and any other override replacing the run's value. `PipelineAccessor.plan` takes a run in place of a recipe's name. `PipelineRun.settings()` raises `ValueError` for a run whose recipe this release lacks, and for one whose recorded keywords differ from its recipe's keywords in this release.
- `qc.doublets` scores ATAC assays. `_simulate_sample` maps each block of summed parent counts through a `DoubletProjection` of `quality_control/doublets.py`: `PcaDoubletProjection` normalizes an RNA assay's doublets by library size and projects them through the graph's mapping reference, as before, so RNA scores and artifact identities are unchanged, and `LsiDoubletProjection` weights an ATAC assay's doublets by TF-IDF, each peak's document frequency that of the graph's cells, and multiplies the sparse rows by the LSI loadings. A session that normalizes with `norm_tf_idf` reads the document frequencies from the cells' feature summary, which prevalent peaks saves, and another session counts them in one pass, since its summary would count other values. An ATAC graph must be built on a `run_lsi` reduction of `norm_tf_idf` values, and `qc.doublets` refuses another before it plans anything; each sample is scored by Euclidean distances in the LSI, whatever the graph's metric. A sample whose automatic threshold leaves fewer than 1% of its simulated doublets above it gives a `DiagnosticWarning`, read from the saved `samples` attribute, so saved scores of either assay give it too and are still reused; since revision 3 `doublet_threshold` replaces a minimum that leaves fewer than `THRESHOLD_SIDE_SHARE` of the simulated doublets on a side with Otsu's threshold. Since revision 4, scoped to scores with an automatic threshold, `doublet_threshold` takes the minimum only where its estimated doublet rate is at most `THRESHOLD_MAX_DOUBLET_RATE`, then Otsu's threshold under the same bound, and otherwise returns None and `"none"`: the sample's calls are none by construction, and its record holds `thresholdMethod` `"none"` and `threshold` None. Such samples give a `DiagnosticWarning` of their own, whose diagnostic `noThresholdSamples` counts them, and the doublet stage's summary shows each sample's `thresholdMethod`. The `atac` recipe gains the `doublets` stage, off by default, which `_pipeline/stages.py` now builds for both recipes, with the sample columns that `resolve_doublet_samples` of `recipes/common.py` resolves; its runs record `stages.doublets` and `doubletSampleColumns`, and runs recorded without them replay with the stage off.
- Doublet scoring and mapping references take the values of every built-in RNA normalizer and PCAs without feature scaling. `assay/normalization.py` splits each built-in normalizer into a fit, what it takes from the cells it normalizes (`LibrarySizeFit`, `PearsonResidualFit`, `ClrFit`, `TfIdfFit` and `PassthroughFit`), and an `apply` that `normed` runs lazily and `normalize_rows` runs on rows that are not stored cells, simulated doublets and query cells; `normalize_reference_counts` is gone, and `builtin_normalizer` finds the built-in normalizer that provenance records, which the pipeline's lookup of a run's normalizer also reads. Each fit's `columns` gives its fit of some features, for a query that lacks reference genes. Normalized artifacts save no fit. A mapping reference fits Pearson residuals' or CLR's numbers from the counts of its cells with `fit_normalization`, the function that normalized them, when it is written, and saves them in the array that the fit class's `array_name` names, `pearson_feature_fractions` or `clr_feature_scales`, beside its PCA arrays; `fitted_array_name` of `mapping/features.py` says which a reference holds, and those arrays enter its payload fingerprint and model digest only when present, so library-size references keep both. `reference_normalization` of `mapping/features.py` gives the fit of a loaded reference to mapping and doublet scoring, and a query of a Pearson residual or CLR reference must hold counts. A reference of a PCA without feature scaling holds in `feature_means` and `feature_scales` the statistics that scaling would have used, from the normalized artifact's `feature_sum` and `feature_m2` through `feature_scaling_statistics`, its model projects with `feature_scaling=False`, centering only, and its projections record `algorithmVariant` `pca`. A reference of `norm_dummy` maps only a query whose assay holds counts when its own does. The RNA recipe refuses doublet scoring only for custom normalizers.
- `trajectory.aggregation` and `trajectory.lineage_aggregation` take each feature's `n_neighbors` nearest features in the graph that forms the modules by distances summed over the bins in order, the earlier of two equally near features first, where an hnswlib search found approximate neighbors whose level draws depend on the C++ standard library, so the same profiles give the same modules on every platform. `trajectory/feature_dynamics.py`'s `nearest_feature_profiles` picks each feature's `n_neighbors + max(n_neighbors, 8)` nearest by distances that BLAS computes from the profiles' products, ranks them by those sums, and also ranks every feature whose distance from BLAS lies within the bound on rounding of the `n_neighbors`-th sum, the bound of `perturbation.signature.nearest_controls` split between the two profiles of each pair, so the neighbors are those that summing every distance gives; profiles whose squared norms near the largest float, and searches that would leave no profile out, sum every distance. Each of `nthreads` threads multiplies its share of a block's columns on one BLAS thread before the Numba kernel runs on as many, so BLAS's threads never spin beside the kernel's. The search runs over blocks of features, between which it reports progress and honors a shutdown request, and the memory budget of both calls counts what it holds. Modules whose features' median peaks tie are numbered in the order of the cut, the larger first, and `knn_clustering` takes the profiles as an array and the distance as `space`. `ann_params` takes `space`, the distance; the search settings `ef_construction`, `M`, `random_seed`, `ef`, `num_threads` and `max_elements` had no effect and were left out with one `FutureWarning` in 1.6.0, and raise `ValueError` from 1.7.0 on, as any other name does, and an artifact records `ann_params` as its `space` and `dim`. Records of modules saved with the search settings still load. Revision 3 of `run_pseudotime_aggregation` and revision 2 of `run_lineage_aggregation` apply to every artifact, so modules saved by earlier releases still load and are computed anew.
- `cytearc.trajectory.compute_pseudotime(graph, *, method="untruncated", source_sink=None, sources=None, sinks=None, ss_vec=None, ...)` returns the pseudotime that `DataStore.trajectory.pseudotime` saves, from a symmetric `scipy.sparse.csr_matrix` and labels or values read by position, and joins the trajectory facade's 1.x exports. scarf computes its pseudotimes with it, so `tests/test_compute_pseudotime.py` holds the truncated potential to scores that scarf 0.32.5 saved. `make_source_sink_vector`, and so `trajectory.pseudotime`, takes labels that make every cell a source or a sink when as many are sources as sinks, which earlier releases refused. It also scores an `ss_vec` that does not sum to zero over the scored component, with a warning that gives its sum there, and refuses one that is constant there; earlier releases refused the first. Revision 3 of `run_pseudotime_scoring` applies, among others, to every pseudotime that records `method="truncated"`: the truncated potential now sums the graph's weights in float64, where sums in float32 could score weakly joined parts in the reverse order and refuse small components, and on a component of at most `n_singular_vals + 1` cells it keeps every mode but the largest, one more than before. `choose_scored_component` logs one warning of the component sizes, at most ten different ones, with the number of cells left unscored, and `solve_pseudotime` one of a reduced `n_singular_vals`, only when it solves, not when an artifact is reused or forecast.
- `cytearc.trajectory.pba_potential`, and so `trajectory.pseudotime` and `compute_pseudotime` with the untruncated method, solves by conjugate gradients in place of MINRES, after it gives the Laplacian's null mode the eigenvalue 1, which makes the matrix positive definite. MINRES shrinks the residual, which hardly shows an error across a weak link, so graphs whose parts are joined only by weak links could get a reversed potential without an error, and so could graphs that it solves in a few steps, such as a cell joined to every other cell. Conjugate gradients shrinks the energy of the error, where a potential that is wrong across a weak link stands out. `pba_potential` also bounds the relative error of each solution, by its residual over the smallest eigenvalue that the solve meets, and raises `ValueError` above 0.03; its docstring names the errors that the bound misses. The scores of other graphs change by less than 1e-9. A pseudotime that an earlier release saved at the default tolerance records nothing that tells a wrong one apart, so no revision applies and a call with the same arguments still reuses it. A set `solver_tol` gives scores much nearer to the default ones than before, so revision 3 of `run_pseudotime_scoring` applies to every pseudotime that records one. `max_iterations` defaults to ten iterations per cell, from five.
- `cytearc.trajectory.compute_fate_probabilities(graph, *, pseudotime, sink_labels, sinks, beta=10.0, solver_tol=1e-6, max_iterations=1000)` returns the probabilities that `DataStore.trajectory.fate` saves, as float32 with a column per sink, from a symmetric `scipy.sparse.csr_matrix` and values read by position, and joins the trajectory facade's 1.x exports. Cells without a pseudotime, and those of components without a sink, get NaN.
- `trajectory.fate` takes `solver_tol` as the most that a probability may be off, where it bounded the Bellman residual of each solved sink column before, and raises `RuntimeError` when it cannot show that. The bound comes from the expected number of steps of the walk, `T`: a step lowers `log(1 + T)` by at least `1 / (1 + T)` in the mean, so equations that are off by at most `e / (1 + T)` leave each probability off by at most `e log(1 + T)`. The solve corrects pieces of cells in place of bins of the pseudotime, since cells of one bin can lie in groups that few links join, which one correction for the bin cannot tell apart. Up to eight cells grow into a piece over strong links. The flows between the pieces make up a walk with at most half as many cells, which the same solver takes piece by piece in turn, until at most 500 cells are left. Elimination then solves that last walk. It subtracts nothing, so it is exact for a walk of any length. `run_fate_mapping` gains revision 2, for maps of two sinks or more.

Compatibility exists only where a current public facade or an explicit file-schema test says it does. There are no silent migrations, implicit compatibility branches, or forwarding shims for retired internal modules. Incompatible stores and artifacts fail with an actionable error. What CyteArc reads of the stores that earlier releases wrote, and the tests of stores that CyteArc 1.4.0 wrote that hold it, is in {ref}`stores written by other releases <stores_written_by_other_releases>`.
- `cytearc.regulons.compute_aucell(counts, *, gene_names, net, tmin=5, n_up=None, tie_seed=0, ambiguous_targets="drop", nthreads=1)` returns the scores that `DataStore.scores.aucell` saves, as a float32 table with a row per cell and a column per set, from one array of cells by genes or an iterable of them, and joins the 1.x exports of `cytearc.regulons`. scarf scores its regulons with it.
- `prepare_network`, and so `scores.waggr`, `scores.aucell` and `scores.chromvar`, matches a target to the feature of the same name before those whose names differ from it only in case. Earlier releases took genes that differ only in case, such as Drosophila's `dl` and `Dl`, for one ambiguous target and dropped its edges. The network digest holds the retained edges, so saved scores of other networks stay current. `tmin`, `n_up` and `tie_seed` also take NumPy integers, and a `tmin` that is no integer raises `TypeError`, where it raised `ValueError`.
- `infer_grn` and `regulons.grn` fit their targets with `regulons/boosting.py` on threads, where earlier releases ran scikit-learn's `GradientBoostingRegressor` with two early-stopping monitors in worker processes after two seconds. Links change once for every user, much less than another random seed changes them: the kernel gives splits that tie to the factor drawn first, where scikit-learn lets rounding choose. Networks that earlier releases saved are reused ({ref}`stable_identity_result_changes`), and `invalidate_cache=True` infers them again. `grn_process_bytes` is gone, a script that calls either needs no main guard and no writable `/dev/shm`, and artifacts no longer record `sklearn_version`; those that do still load.
- `infer_grn` refuses one text for `gene_names`, `tf_names` or `targets` and a sparse matrix for `expression` with `TypeError`, `compute_aucell` refuses sparse counts, `modules_from_adjacencies` refuses an importance that is NaN or infinite, `connection_specificity` and `ds.regulons.connection_specificity` refuse activity that is NaN or infinite and name its regulon, where earlier releases correlated such a regulon 0 with every other, and `prune_modules` refuses a database that skips every module by `maxMissingFraction`, naming genes of both, where earlier releases returned an empty table, and logs how many modules a database skips otherwise. `prune_modules` looks the best annotation of each factor and motif up in a dictionary.
- `cytearc.regulons.rank_genes_by_motifs(genome, genes, motifs, path, *, upstream=500, downstream=100, background="subject", pseudocount=0.8, nthreads=1)` writes a ranking database of each motif's best log-odds score near each gene's start, whose genes of equal score share their mean rank, as `features/genomic/motifs.py`'s `best_motif_scores` scores sequences, and joins the 1.x exports of `cytearc.regulons`. `match_motifs` takes its background from `background_frequencies`, which the ranking shares.
- `cytearc.regulons.coexpression_links(profiles, *, parameters=GeneProgramParameters(), block_size=2048)` returns the links between genes that `gene_programs` partitions, each pair once as `gene_1`, `gene_2` and `correlation`, from the function that `gene_programs` links its genes with. `cytearc.regulons.closest_programs(profiles, programs, *, candidates=None, parameters=GeneProgramParameters())` returns, for every gene of the profiles, the program that holds it, the one it follows most closely with the correlation, and a `status` that says why it is in none. Both join the 1.x exports of `cytearc.regulons`, and refuse profiles that are not finite. `gene_programs` now skips every gene that has one value in all samples, where the rounding of its mean could pass for variation before, so that genes constant at a value such as 0.1 formed a program.
- `DataStore.clusters.metacells(graph, *, cells_per_metacell=30, max_metacells=6000, random_seed=4444, invalidate_cache=False)` writes a `cluster_labels` artifact, scoped as its graph, with operation `find_metacells` from `MetacellArguments`. `clustering/metacells.py` clusters the graph with the native Leiden backend at a few resolutions, steps through them by how many times finer the groups are than asked for, and keeps the clustering whose median size, or whose number at the limit, comes nearest. The artifact's diagnostics hold the `resolution`, the number of `metacells` and `medianCells`, and a call warns from them when the groups are more than 1.25 times finer or coarser than asked for.
- `DataStore.regulons.profiles` takes `size_factor`, the total that each group's counts are scaled to before `log1p`: a million by default, as before, or `"median"` for the groups' median total, which makes the 1 that `log1p` adds worth about one count.
- `DataStore.regulons.varying_genes(groups, *, fdr=0.01, min_cell_fraction=0.01, from_assay=None, cell_selection=None)` returns a table of each gene's `cell_fraction`, `p_value`, `adjusted_p_value` and `varies`, and saves nothing. `features/group_variation.py` sums, over the groups, the products of every two cells' differences from the counts that their totals predict, each group's over the variance that its cells' totals and the gene's burstiness give it. Leaving out the cells' own squares centers the sum at zero whatever the noise. The counts of a cell deeper than three times the median are scaled down to that depth, because a few deep cells would otherwise set the expectation, the noise and the result of every group that holds one. The p-value takes a chi-squared distribution that matches the sum's mean, variance and skewness, and the skewness of rare large counts only raises it. Of about 3,000 genes without a pattern that were planted among the real ones, a plain analysis of variance kept 1,501 in the lung cells and 1,635 in Tabula Sapiens, where plates stand beside droplets, and this test 26 in each. The test reads groups as `compare.compute_bulk` does, through `_bulk_group_labels`, which takes a memory ledger for it.
- `GeneProgramParameters(maxProgramCorrelation=None)` finds the number of gene programs from the profiles. `gene_programs` then searches with `find_modules` of `clustering/profile_modules.py`, as `trajectory.aggregation(n_clusters="auto")` does, on the 100 leading components of the profiles where there are more samples, which took 7 s in place of 100 s for 20,465 genes over 1,590 metacells. The search needs 2% of the genes in each program, and no fewer than `minSize`, which `find_modules` takes as `min_size`. `_with_small_programs` finds smaller ones in what is left of each gene's profile without the mean of its program's other genes: Leiden groups the genes whose remainders correlate by the least membership or more, and a gene moves to its group where it follows the group's other genes more closely than those of its program. Modularity hides small groups among many links, so the resolution is four times the share of the genes that have one, and 1 at least: a fixed 1 left the early response genes of lung cells in a group of 2,679 genes, and a fixed 4 broke up a program of 15 genes among 10,000 without links. Programs then lose the genes that follow them weakly, the two most alike are joined while their averages correlate above the limit, and those with fewer genes than `minSize` are left out. The search takes the genes in the order of their profiles' skewness, so neither their place nor their names, scale or level matter, and `nthreads`, which joins the arguments of `gene_programs`, sets the threads of the search. Without `maxProgramCorrelation`, `gene_programs` returns the programs of earlier releases.
- `trajectory.aggregation` and `trajectory.lineage_aggregation` refuse the search settings of `ann_params` with `ValueError`, as 1.6.0 announced.
- `trajectory.aggregation(..., n_clusters="auto", max_module_correlation=None)` finds the number of modules with `trajectory/feature_modules.py`, among the features that `trajectory/feature_changes.py` finds to change. `profile_evidence` holds the variance of a feature's binned profile against the variance that noise would give the bins if the feature had the same expected value in every cell, by an F test. Half the squared difference between neighbors in pseudotime is the noise of a cell. `profile_noise` sums it over the cells of each bin beside each streamed block, so the test reads the store no second time. After the last block, features seen in about as many cells, 200 or more, give the noise level of each bin's cells together, since a feature without a count in a stretch of few counts shows no noise there. `profile_weights` holds the cells' weights in the smoothed bins, which turn the levels into the covariance of the bins, and the degrees of freedom match its first three moments. `distinct_modules` runs 15 seeded searches with `find_modules` of `clustering/profile_modules.py`. Each averages the kept profiles into 200 small groups and adds modules one at a time, each where it lowers the scatter about the averages most, for as long as one fits: no two averages correlate above the limit, and every module holds 2% of the profiles, five at least. The most modules that still fit once all profiles have settled are the search's result, and the search that agrees best with the others by the adjusted Rand index gives the modules. The profiles are drawn by their rank among all, so the order of the features does not matter. Features whose profiles vary no more than noise are saved as not valid, like those that `min_exp` leaves out. The parameters `n_clusters` "auto", `n_neighbours` None, `ann_params` {} and `max_module_correlation` are recorded for these modules only, so aggregations with a number keep their identity, results and revision, and `n_neighbors=None` there means 11. An aggregation with `n_clusters="auto"` saves the five arrays of `trajectory.artifacts.CHANGE_STATISTICS`, a value for each selected feature: the mean expression, both p-values, the log2 fold change and the pseudotime of the peak. `profile_changes` computes the p-values and the fold changes from what `profile_noise` summed; the peak is that of the returned profile. `PseudotimeAggregationResult.table` adds each feature's status and module, which `valid_features` and `feature_clusters` hold already. No release saved such an aggregation without these arrays, so they take no revision; the loader refuses one that a development version saved and names the call that saves it anew.
- `trajectory.markers(..., method="any_shape")` and `trajectory.lineage_markers(..., method="any_shape")` save which features change in any way, with the arrays of `trajectory.artifacts.CHANGE_STATISTICS` in place of `r_value` and the p-values of a correlation. `MARKER_SEARCHES` and `LINEAGE_MARKER_SEARCHES` hold what each method records among its parameters and the arrays that it saves. A correlation records what it did before there was a method, so its earlier results are found and read as before, and the loaders tell the methods apart by the recorded `association_method`. The markers of one order come from the test of `trajectory.aggregation(n_clusters="auto")` at that call's default bins and a window of 200 cells, or a tenth of the cells if that is fewer, over the features that at least `min_cells` cells express. Along lineages, `trajectory/lineage_changes.py` reads every feature once: `stream_lineage_noise` keeps for each the sums over its cells that `lineage_evidence` tests, among them the noise of each cell against the cell before it in the lineages that it may belong to. `lineage_weights` turns the fate map into the cells' weights in the bins of every lineage, into the pairs of bins that share a cell, and so its noise, and into what the cells of other lineages bring into each profile, which it estimates from the profiles in five rounds. It puts cells of equal pseudotime in a seeded random order, because neighbors in the store often come from one sample. In each bin the lineage's own value may lie anywhere between the measured one and the one without what others bring in, and `_least_scatter` finds the least scatter that these ranges allow about one level. `lineage_evidence` tests it twice, with all bins alike and with each bin counted by its precision, and combines the two p-values by their harmonic mean. The size of a change comes from the profile whose bins are each drawn toward the mean by their own noise. All lineages of the fate map take part in these, requested or not, and every feature whose values differ takes part in the noise levels, tested or not, so the results of a lineage do not depend on what else is requested. `status` is not saved: the loaders derive it from the adjusted p-values and `CHANGING_PROFILE_FDR`.
- `trajectory.lineage_aggregation(..., n_clusters="auto", max_module_correlation=None)` finds the number of modules with `distinct_modules` from the features' standardized profiles along all lineages, joined into one row each, among the features that change along at least one lineage. `stream_lineage_noise` fills the smoothed profiles as it sums what the test needs, so the store is read once, and the profiles, the means and the bins' pseudotime are those of an aggregation with a number, except that cells of equal pseudotime are taken in a random order. The features that `min_exp` keeps and whose profiles vary are tested along every lineage, where `lineage_markers` goes by `min_cells`; a feature that both test has the same p-value in both when `n_bins` and `smoothing` are the defaults. Such an aggregation saves the arrays of `CHANGE_STATISTICS`, a value for each selected feature along each lineage, and its check recomputes from them which features change, as `valid_features` holds. The parameters are recorded as for `trajectory.aggregation`, so aggregations with a number keep their identity, results and revision.

## Placement rules

Use these rules when adding code:

1. Put Zarr mechanics in `storage`, blockwise matrix behavior in `matrix`, and generic operational helpers in `utils`.
2. Keep metadata and assay focused on table access, normalization, and persistence.
3. Put reusable computation in a concrete domain package.
4. Keep domain packages independent of datastore and plotting.
5. Use a named storage adapter when a domain persists an artifact.
6. Put parsing in readers, materialization in writers, and combination in merge.
7. Keep plotting free of datastore imports and use narrow adapters for new storage-backed inputs.
8. Add compatibility only at an existing public facade.
9. Use a concrete biological or computational package name.
   Do not introduce catch-all packages such as `core` or `analysis`.
10. Record a change to what an operation computes as an `OperationRevision` in
    `storage/operation_revisions.py` ([](operation_revisions.md)), with a test of the revision;
    never change recorded parameters to invalidate results.

Architecture boundaries are enforced in `tests/test_import_architecture.py`.
Public imports, result records, facade behavior, and wheel contents have separate contract tests.

## Accepted and deferred decisions

### Accepted

- The datastore class chain remains for public compatibility.
- Same-path package facades remain part of the public architecture.
- A small set of domain modules has narrow storage dependencies for persisted artifacts.
- Marker statistics, statistical-test design, bulk aggregation, and genomic feature construction
  live under `features`.
- Pseudotime-specific feature aggregation and module clustering live under `trajectory.feature_dynamics`, the test of which features change along one order of cells under `trajectory.feature_changes`, and the same test along the lineages of a fate map under `trajectory.lineage_changes`. The search for the number of modules is shared with gene programs, under `clustering.profile_modules`.
- `metadata` remains a root data-model package because assays and datastore orchestration both depend on it.
- Unified plotting uses a datastore adapter instead of reading Zarr paths.
- Arrays that a store computes are read through `storage/virtual_arrays.py` only. A virtual array
  may supply its own feature streams, which keep the contract of `storage.feature_stream` and are
  built from its public stream building blocks; composite streams batch reads there instead of
  adding composite cases to the core streams.
- Store-backed plotting is available through the lazy `DataStore.plots` accessor without moving implementation ownership out of `plotting`.
- Old flat compatibility modules remain deleted.
- Operation revisions are the only explicit invalidation mechanism; reuse stays exact on canonical
  provenance, and superseded artifacts remain inspectable.
- D8: `assayTypes` values are semantic labels, such as `RNA`, `ADT`, `HTO`, or `GeneActivity`,
  each naming the preset class that the store declares for an assay. CyteArc records no second type
  attribute, such as a modality or a measurement technology, beside them.
- D11: pipeline recipes share one protocol. A recipe resolves its call against the store into a
  `RecipePlan` of `PlannedStage` values without writing anything, and one generic executor and
  ledger run every plan, with stages that several recipes share. The `rna`, `atac`, `adt`,
  `multimodal`, and `perturbation` recipes implement it.
- D12: an assay group's `normalizedValues` attribute records values normalized before import. It describes the stored values rather than the assay's type, so it sits beside D8's labels. Imports undo logs, so the stored values are always linear and `normMethod` does not depend on the record; steps that need counts read it through `Assay.require_counts`.

### Deferred

Deferred to a later structural phase:

- The graph and mapping operation modules remain large.
  Splitting them requires a separate behavioral and performance gate.
- `metadata` and `assay` retain established convenience methods, with their domain imports deferred to call time.
- Function-local cycles inside `assay` and `readers` remain accepted because there are no module-load cycles.
- Heatmap plotting still reads Zarr-backed values from duck-typed store and assay inputs.
  Replacing those reads requires a separate plotting adapter design.
- D5 pure open: deferred to 2.0. A writable open still prepares assays, records `assayTypes`
  and `defaultAssay`, and, the first time only, filters `I` by `min_features_per_cell` and records
  the threshold, because the destination contract decides what `overwrite=True` may replace by
  whether a store is prepared. The 2.0 plan is an explicit `prepare_store` that writers call, with
  `min_features_per_cell` replaced by recorded cell selections.
- D7 per-cell panels wait until an operation consumes them.
- D9 persisted ATAC TF-IDF state waits for an ATAC mapping reference, which can recompute it from
  what the normalized artifact records.
- D10 WNN sources keyed by artifact reference wait for a 1.x design; `select_measured_cells`
  already gives one selection that every assay measured.

### Rejected

- A vague `core` or `analysis` package.
- Restoring forwarding modules for retired private import paths.
- Restoring legacy plotting modules or datastore plotting methods.
- Moving storage-aware algorithms into datastore orchestration.

## Implementation references

Read [](zarr_internals.md) for the on-disk implementation boundary and the public API reference for current contracts.
Use [](contributing.md) for the test, documentation, and review workflow before making a change.
