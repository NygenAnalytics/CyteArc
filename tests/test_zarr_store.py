import os
import re
import types

from pathlib import Path
from typing import Any

import numpy as np
import pytest
import zarr
from scipy.sparse import csr_matrix
from zarr.storage import MemoryStore

from cytearc.matrix.chunked import ChunkedArray
from cytearc.storage.arrays import (
    create_metadata_column,
    create_numeric_array,
    create_zarr_dataset,
)
from cytearc.storage.artifacts import fingerprint_stored_strings
from cytearc.storage.budget import ResourceBudget
from cytearc.storage.copy import (
    copy_metadata_array,
    copy_zarr_array,
    copy_zarr_group_tree,
    stage_normed_array,
)
from cytearc.storage.layout import (
    ZarrArraySpec,
    _CODEC_MAX_BYTES,
    count_array_spec,
    get_compressors,
    normalize_chunks,
    normed_array_spec,
    row_sharded_array_spec,
)
from cytearc.storage.profiles import (
    is_local_zarr_path,
    is_remote_zarr_location,
    resolve_storage_profile,
)
from cytearc.storage.count_matrix import (
    persist_count_matrix_plan,
    plan_count_matrix_pair,
)
from cytearc.storage.schema import create_zarr_count_assay
from cytearc.storage.sharding import (
    accumulate_sparse_to_shards,
    sparse_producer_peak_bytes,
    write_dense_from_row_batches,
    write_dense_in_shard_rows,
    write_counts_t,
)
from cytearc.storage.stores import (
    MountedArtifactStore,
    has_atomic_conditional_writes,
    is_remote_datastore,
    load_zarr,
    make_store,
    open_store,
)
from cytearc.storage.types import array_metadata_shards
from tests.memory_helpers import HandedArrays, held_within_charge, traced_reruns
from tests.store_probes import RecordingStore


class _ColumnReadStore(RecordingStore):
    async def get(self, key, prototype, byte_range=None):
        if "/c/" not in key:
            return await super().get(key, prototype, byte_range)
        return await self._tracked(
            "column_chunk",
            key,
            lambda: super(_ColumnReadStore, self).get(key, prototype, byte_range),
        )


def _planned_counts(group: zarr.Group, values: np.ndarray, name: str = "counts"):
    plan = plan_count_matrix_pair(values.shape[0], values.shape[1], values.dtype)
    counts = group.create_array(
        name,
        shape=plan.counts.shape,
        chunks=plan.counts.chunks,
        shards=plan.counts.shards,
        dtype=values.dtype,
        fill_value=0,
        overwrite=True,
    )
    if values.size:
        counts[:] = values
    persist_count_matrix_plan(group, plan)
    persist_count_matrix_plan(counts, plan)
    from tests.storage_helpers import finalize_test_counts

    finalize_test_counts(counts)
    return counts


def test_location_classification_is_pure():
    memory = MemoryStore()
    assert is_remote_zarr_location("s3://bucket/path")
    assert is_remote_zarr_location("gs://bucket/path")
    assert not is_remote_zarr_location("/tmp/data.zarr")
    assert is_local_zarr_path("/tmp/data.zarr")
    assert not is_local_zarr_path("s3://bucket/path")
    assert not is_local_zarr_path(memory)
    assert resolve_storage_profile("s3://bucket/path") == "cloud"
    assert resolve_storage_profile("/tmp/data.zarr") == "fast_local"
    assert resolve_storage_profile("s3://bucket/path", "fast_local") == "fast_local"


def test_load_zarr_forwards_storage_options(monkeypatch):
    captured = {}

    def fake_make_store(location, storage_options=None, read_only=False):
        captured.update(
            location=location,
            storageOptions=storage_options,
            readOnly=read_only,
        )
        store = MemoryStore()
        zarr.open_group(store=store, mode="w")
        return store

    monkeypatch.setattr("cytearc.storage.stores.make_store", fake_make_store)
    load_zarr(
        "s3://bucket/path",
        mode="r",
        storage_options={"secret_access_key": "secret"},
    )
    assert captured == {
        "location": "s3://bucket/path",
        "storageOptions": {"secret_access_key": "secret"},
        "readOnly": True,
    }


def test_store_opening_and_remote_detection(tmp_path):
    path = str(tmp_path / "data.zarr")
    assert make_store(path) == path
    memory = MemoryStore()
    assert make_store(memory) is memory

    root = open_store(path, mode="w")
    root.create_group("group")
    assert "group" in open_store(path, mode="r")

    memory_root = zarr.open_group(store=memory, mode="w")
    values = memory_root.create_array("values", shape=(4,), dtype="i4")
    assert not is_remote_datastore(None, memory_root)
    assert not is_remote_datastore("", values)
    assert is_remote_datastore("s3://bucket/path", memory_root)


def test_remote_store_uses_obstore_without_mutating_profile(monkeypatch):
    class FakeObstore:
        pass

    class FakeObjectStore:
        def __init__(self, store, read_only=False):
            self.store = store
            self.read_only = read_only

    fake_module = types.ModuleType("obstore.store")
    fake_module.from_url = lambda url, **kwargs: FakeObstore()
    monkeypatch.setitem(__import__("sys").modules, "obstore.store", fake_module)
    monkeypatch.setattr("zarr.storage.ObjectStore", FakeObjectStore)

    store = make_store("s3://bucket/path", read_only=True)
    assert isinstance(store, FakeObjectStore)
    assert store.read_only is True
    assert resolve_storage_profile("/tmp/data.zarr") == "fast_local"


def test_remote_store_retries_for_three_minutes_unless_overridden(monkeypatch):
    from datetime import timedelta

    calls = []
    fake_module = types.ModuleType("obstore.store")
    fake_module.from_url = lambda url, **kwargs: calls.append(kwargs)
    monkeypatch.setitem(__import__("sys").modules, "obstore.store", fake_module)
    monkeypatch.setattr("zarr.storage.ObjectStore", lambda store, read_only: store)

    make_store("s3://bucket/path", storage_options={"region": "auto"})
    make_store("s3://bucket/path", storage_options={"retry_config": {"max_retries": 1}})

    assert calls[0]["region"] == "auto"
    assert calls[0]["retry_config"]["retry_timeout"] == timedelta(minutes=3)
    assert calls[0]["retry_config"]["max_retries"] > 10
    assert calls[1]["retry_config"] == {"max_retries": 1}


def test_hugging_face_store_uses_shared_reader(monkeypatch):
    sentinel = object()
    captured = {}

    def from_url(url, *, storage_options=None, read_only=False):
        captured.update(
            url=url,
            storageOptions=storage_options,
            readOnly=read_only,
        )
        return sentinel

    monkeypatch.setattr("cytearc.storage.huggingface.HfReadStore.from_url", from_url)

    store = make_store(
        "hf://buckets/Nygen/cytebase/demo/data.zarr",
        storage_options={"token": False},
        read_only=True,
    )

    assert store is sentinel
    assert captured == {
        "url": "hf://buckets/Nygen/cytebase/demo/data.zarr",
        "storageOptions": {"token": False},
        "readOnly": True,
    }


def test_atomic_conditional_writes_are_those_of_local_memory_and_object_stores(
    tmp_path, hub_offline
):
    from obstore.store import MemoryStore as ObstoreMemoryStore
    from zarr.storage import FsspecStore, LocalStore, LoggingStore, ObjectStore
    from zarr.storage import ZipStore

    from cytearc.storage.huggingface import HfReadStore

    memory = MemoryStore()
    local = LocalStore(tmp_path / "local.zarr")
    fsspec = FsspecStore.from_url(f"memory://cytearc-claims/{tmp_path.name}")
    # Opening a Hugging Face store sends no request.
    bucket = HfReadStore.from_url(
        "hf://buckets/test/cytearc/data.zarr", storage_options={"token": False}
    )
    archive = ZipStore(tmp_path / "claims.zip", mode="w")
    # Zarr's local store creates a file exclusively, its memory store sets a
    # key in one dictionary operation and its object store puts with
    # mode="create"; the others look a key up and then write it, or, as a zip
    # file does, guard the write in one process only.
    atomic = {
        "memory": memory,
        "local": local,
        "object": ObjectStore(ObstoreMemoryStore()),
        "logged memory": LoggingStore(memory),
        "mount of a local target": MountedArtifactStore(local, fsspec, ["artifacts"]),
    }
    unguarded = {
        "fsspec": fsspec,
        "logged fsspec": LoggingStore(fsspec),
        "Hugging Face bucket": bucket,
        "zip": archive,
        "mount of a bucket target": MountedArtifactStore(bucket, local, ["artifacts"]),
    }
    try:
        assert {
            name: has_atomic_conditional_writes(s) for name, s in atomic.items()
        } == {name: True for name in atomic}
        assert {
            name: has_atomic_conditional_writes(s) for name, s in unguarded.items()
        } == {name: False for name in unguarded}
    finally:
        fsspec.close()
        bucket.close()
        # zarr 3.2.0 ZipStore.close() requires _lock, which exists only after open.
        if getattr(archive, "_is_open", False):
            archive.close()


def test_count_plan_uses_paired_rotate_once_geometry():
    from cytearc.storage.count_matrix import plan_count_matrix_pair

    spec = count_array_spec(250_000, 45_525, "uint16", profile="cloud")
    paired = plan_count_matrix_pair(250_000, 45_525, "uint16", profile="cloud")
    assert spec == paired.counts
    assert spec.shards is not None
    assert spec.shards[1] >= 45_525
    assert spec.shards[0] % spec.chunks[0] == 0
    assert spec.shards[1] % spec.chunks[1] == 0
    # The pair rotates once: a countsT shard holds whole counts chunks, so a
    # transpose decodes each source chunk once.
    assert paired.countsT.shards[0] == spec.chunks[1]
    assert paired.countsT.shards[1] % spec.chunks[0] == 0


@pytest.mark.parametrize(
    ("n_features", "dtype"),
    [
        (101, "uint8"),
        (997, "float64"),
        (45_524, "uint16"),
    ],
)
def test_count_plan_alignment_and_byte_limits_are_shape_independent(
    n_features,
    dtype,
):
    spec = count_array_spec(10_000, n_features, dtype, profile="cloud")
    assert spec.shards is not None
    assert spec.shards[1] >= n_features
    assert all(
        shard % chunk == 0
        for shard, chunk in zip(spec.shards, spec.chunks, strict=True)
    )


def test_count_plan_does_not_depend_on_process_resource_environment(monkeypatch):
    kwargs = {"profile": "cloud"}
    monkeypatch.setenv("CYTEARC_MEM_BUDGET", "1G")
    monkeypatch.setenv("CYTEARC_WORKERS", "1")
    small_machine = count_array_spec(10_000, 997, "uint16", **kwargs)
    monkeypatch.setenv("CYTEARC_MEM_BUDGET", "64G")
    monkeypatch.setenv("CYTEARC_WORKERS", "32")
    large_machine = count_array_spec(10_000, 997, "uint16", **kwargs)
    assert small_machine == large_machine


def test_count_plan_respects_codec_limit_and_small_dimensions():
    spec = count_array_spec(
        3,
        7,
        "float64",
        profile="fast_local",
    )
    assert all(
        chunk <= size for chunk, size in zip(spec.chunks, spec.shape, strict=True)
    )
    assert np.prod(spec.chunks) * 8 <= _CODEC_MAX_BYTES


def test_numeric_array_adapts_codecs_to_zarr_format():
    from cytearc.storage.count_matrix import CountMatrixPolicy

    spec = count_array_spec(
        8,
        4,
        "uint16",
        profile="cloud",
        policy=CountMatrixPolicy(unitBytes=32, chunkBytes=16),
    )
    for zarr_format in (2, 3):
        root = zarr.open_group(
            store=MemoryStore(),
            mode="w",
            zarr_format=zarr_format,
        )
        array = create_numeric_array(root, "counts", spec)
        values = np.arange(32, dtype=np.uint16).reshape(8, 4)
        array[:] = values
        np.testing.assert_array_equal(array[:], values)
        if zarr_format == 2:
            assert array_metadata_shards(array) is None
        else:
            assert array_metadata_shards(array) == spec.shards


@pytest.mark.parametrize(
    ("shape", "chunks", "shards"),
    [
        # A shard extent that is not a whole number of chunks.
        ((10, 9), (4, 4), (10, 9)),
        # A chunk clamped to a narrower shape leaves the shard misaligned.
        ((10, 3), (4, 8), (8, 8)),
        # A shard smaller than its own chunk.
        ((10, 8), (4, 8), (2, 8)),
    ],
)
def test_numeric_array_rejects_a_shard_that_is_not_whole_chunks(shape, chunks, shards):
    root = zarr.open_group(store=MemoryStore(), mode="w")
    spec = ZarrArraySpec(
        shape=shape,
        chunks=chunks,
        shards=shards,
        dtype="uint16",
        compressors=get_compressors("fast_local"),
        fillValue=0,
    )
    with pytest.raises(ValueError, match="whole chunks"):
        create_numeric_array(root, "counts", spec)


@pytest.mark.parametrize("empty", [False, True])
def test_count_assays_require_zarr_v3(empty: bool) -> None:
    from cytearc.storage.schema import create_empty_zarr_count_assay

    root = zarr.open_group(store=MemoryStore(), mode="w", zarr_format=2)
    with pytest.raises(ValueError, match="Zarr format 3"):
        if empty:
            create_empty_zarr_count_assay(
                root, "RNA", None, 3, 4, "U10", "U10", np.uint8
            )
        else:
            create_zarr_count_assay(root, "RNA", None, 8, ["f0"], ["g0"], np.uint8)


def test_normed_plan_respects_codec_limit():
    spec = normed_array_spec(
        10_000_000,
        2_000,
        profile="cloud",
    )
    assert spec.shards is None
    # Full-width rows of 8,000 bytes fill the 128 MiB chunk target.
    assert spec.chunks == ((128 * 1024**2) // 8_000, 2_000) == (16_777, 2_000)
    assert spec.dtype == "float32"
    assert spec.fillValue == 0.0
    assert spec.compressors == get_compressors("cloud")
    assert normed_array_spec(3, 2_000, profile="cloud").chunks == (3, 2_000)
    assert normed_array_spec(
        100, 10, profile="fast_local", targetChunkBytes=120
    ).chunks == (3, 10)


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        ({"nFeats": 2**29}, "One full-width row requires 2147483648 bytes"),
        ({"targetChunkBytes": 0}, "Chunk target must be positive"),
    ],
)
def test_normed_plan_rejects_rows_past_the_codec_and_empty_targets(arguments, message):
    with pytest.raises(ValueError, match=message):
        normed_array_spec(**{"nCells": 10, "nFeats": 4, **arguments}, profile="cloud")


@pytest.mark.parametrize(
    ("shape", "dtype", "options", "message"),
    [
        ((), np.float32, {}, "require at least one dimension"),
        ((-1, 4), np.float32, {}, "dimensions cannot be negative"),
        ((10, 4), np.float32, {"band_rows": 0}, "band_rows must be positive"),
        ((10, 0), np.float32, {}, "One full-width row requires 0 bytes"),
        ((10, 2**28), np.float64, {}, "One full-width row requires 2147483648 bytes"),
        (
            (10, 4),
            np.float32,
            {"target_chunk_bytes": 0},
            "Chunk target must be positive",
        ),
    ],
)
def test_row_sharded_plan_rejects_unplannable_arrays(shape, dtype, options, message):
    with pytest.raises(ValueError, match=message):
        row_sharded_array_spec(
            shape, dtype, profile="cloud", **{"band_rows": 5, **options}
        )


def test_normalize_chunks_maps_one_size_to_the_first_axis():
    assert normalize_chunks(4, (10,)) == (4,)
    assert normalize_chunks(40, (10, 3)) == (10, 3)
    assert normalize_chunks((4, 8), (10, 3)) == (4, 3)
    assert normalize_chunks((0,), (0,)) == (1,)
    with pytest.raises(
        ValueError, match=r"Cannot map chunks \(2, 3\) to array shape \(4,\)"
    ):
        normalize_chunks((2, 3), (4,))
    # A scalar shape has no axis to take the size.
    with pytest.raises(
        ValueError, match=r"Cannot map chunks \(4,\) to array shape \(\)"
    ):
        normalize_chunks(4, ())


def test_row_sharded_plan_uses_full_width_divisible_chunks():
    spec = row_sharded_array_spec(
        (10_000_000, 100),
        np.float32,
        profile="cloud",
        band_rows=1_000_000,
    )

    assert spec.shards == (1_000_000, 100)
    # Rows of 400 bytes put 335,544 rows in the 128 MiB target, and 250,000
    # is the divisor of the 1,000,000-row shard closest to it.
    assert spec.chunks == (250_000, 100)
    assert np.prod(spec.chunks) * np.dtype(spec.dtype).itemsize <= 128 * 1024**2


def test_row_sharded_plan_uses_band_chunks_for_zarr_v2():
    spec = row_sharded_array_spec(
        (12, 3),
        np.uint32,
        profile="fast_local",
        band_rows=5,
        zarr_format=2,
    )

    assert spec.shards is None
    assert spec.chunks == (5, 3)


def test_row_sharded_plan_avoids_tiny_chunks_for_twice_prime_rows():
    # 999_958 rows have only the divisors 1, 2, 499_979, and 999_958.
    rows = 2 * 499_979
    spec = row_sharded_array_spec(
        (rows, 168), np.float32, profile="cloud", band_rows=rows
    )
    target_rows = (128 * 1024**2) // (168 * 4)

    assert 2 * spec.chunks[0] >= target_rows
    assert spec.shards[0] % spec.chunks[0] == 0
    assert np.prod(spec.chunks) * 4 <= 128 * 1024**2


def test_metadata_columns_accept_empty_values():
    root = zarr.open_group(store=MemoryStore(), mode="w")
    mask = create_metadata_column(root, "mask", data=np.array([], dtype=bool))
    ids = create_metadata_column(root, "ids", dtype="U3", shape=0)

    assert mask.shape == ids.shape == (0,)
    assert mask.chunks == ids.chunks == (1,)
    with pytest.raises(ValueError, match="shape is required when data is None"):
        create_metadata_column(root, "unsized", dtype="U3")
    assert "unsized" not in root


def test_zarr_dataset_and_numeric_array_check_their_chunk_layout():
    root = zarr.open_group(store=MemoryStore(), mode="w")
    vector = create_zarr_dataset(root, "vector", chunks=4, dtype="f8", shape=(10,))
    matrix = create_zarr_dataset(root, "matrix", chunks=4, dtype="u2", shape=(10, 3))
    assert vector.chunks == (4,)
    assert matrix.chunks == (4, 3)
    assert matrix.dtype == np.dtype(np.uint16)

    spec = ZarrArraySpec(
        shape=(8, 4),
        chunks=(2, 2),
        shards=(4,),
        dtype="uint16",
        compressors=get_compressors("fast_local"),
    )
    with pytest.raises(
        ValueError, match=r"Array shards \(4,\) do not match chunks \(2, 2\)"
    ):
        create_numeric_array(root, "counts", spec)
    assert "counts" not in root


def test_copy_group_tree_recurses_with_top_level_exclusions_and_row_order():
    source = zarr.open_group(store=MemoryStore(), mode="w")
    source.create_array("ids", data=np.array(["a", "b", "c"]))
    source.create_array("skip", data=np.arange(3))
    nested = source.create_group("nested")
    nested.create_array("skip", data=np.array([10, 20, 30]))
    nested.create_array("score", data=np.array([0.5, 1.5, 2.5]))
    target = zarr.open_group(store=MemoryStore(), mode="w")

    copy_zarr_group_tree(
        source, target, exclude_members={"skip"}, row_indices=np.array([2, 0])
    )

    # Exclusions apply to the source's own members, and every copied column
    # follows the requested rows, nested ones included.
    assert sorted(target.array_keys()) == ["ids"]
    np.testing.assert_array_equal(target["ids"][:], ["c", "a"])
    assert sorted(target["nested"].array_keys()) == ["score", "skip"]
    np.testing.assert_array_equal(target["nested/skip"][:], [30, 10])
    np.testing.assert_array_equal(target["nested/score"][:], [2.5, 0.5])


def test_copy_metadata_array_drops_presentation_attributes():
    source = zarr.open_group(store=MemoryStore(), mode="w")
    names = source.create_array("names", data=np.array(["Gene 1", "G2"]))
    names.attrs.update({"display": {"label": "Name"}, "levels": ["G2", "Gene 1"]})
    target = zarr.open_group(store=MemoryStore(), mode="w")

    copied = copy_metadata_array(names, target, "feature_names")

    assert copied.path == "feature_names"
    assert copied.attrs.asdict() == {}
    np.testing.assert_array_equal(copied[:], ["Gene 1", "G2"])
    assert np.dtype(copied.dtype) == np.dtype("U6")
    # The source keeps its attributes.
    assert names.attrs["display"] == {"label": "Name"}


@pytest.mark.parametrize(
    ("n_rows", "width", "chunk_rows"),
    [(2, 6, 2), (150_000, 3, 100_000)],
    ids=["two-names", "more-rows-than-a-chunk-holds"],
)
def test_copy_metadata_array_chunks_the_copy_as_a_table_column(
    n_rows: int, width: int, chunk_rows: int
) -> None:
    # A feature analysis freezes its assay's feature names and IDs this way:
    # a chunk holds at most 100,000 rows and no more rows than the column
    # has, where it held 100,000 rows whatever the column's length.
    source = zarr.open_group(store=MemoryStore(), mode="w")
    names = source.create_array(
        "names",
        data=np.asarray([f"{row:0{width}d}"[-width:] for row in range(n_rows)]),
    )
    target = zarr.open_group(store=MemoryStore(), mode="w")

    copied = copy_metadata_array(names, target, "feature_names")

    assert copied.chunks == (chunk_rows,)
    assert copied[:].tolist() == names[:].tolist()


@pytest.mark.parametrize("dtype", ["f8", "U8", "S8", "T"])
@pytest.mark.parametrize("selected_rows", [False, True])
@pytest.mark.parametrize("resources", [None, ResourceBudget(64 * 1024**2, 4)])
def test_metadata_copy_overlaps_full_fixed_width_chunk_reads(
    dtype, selected_rows, resources
):
    store = RecordingStore(delay=0.01)
    source = zarr.open_group(store=store, mode="w")
    values = (
        np.arange(1, 25, dtype=dtype)
        if dtype == "f8"
        else np.asarray([f"cell{i}" for i in range(24)], dtype=dtype)
    )
    column = source.create_array("values", data=values, chunks=(4,))
    column.attrs["display"] = {"label": "Values"}
    target = zarr.open_group(store=MemoryStore(), mode="w")
    rows = np.arange(23, -1, -1) if selected_rows else None
    store.reset()

    # A real store delays reads to expose overlap without testing elapsed time.
    with zarr.config.set({"async.concurrency": 4}):
        copy_zarr_group_tree(source, target, row_indices=rows, resources=resources)

    if not selected_rows and dtype in {"f8", "U8"}:
        assert store.max_in_flight_for("get") > 1
    else:
        assert store.max_in_flight_for("get") == 1
    expected = values.astype("U8") if dtype == "S8" else values
    np.testing.assert_array_equal(
        target["values"][:], expected if rows is None else expected[rows]
    )
    assert target["values"].attrs["display"] == {"label": "Values"}


def test_copying_selected_rows_of_variable_width_text_keeps_their_strings(
    monkeypatch,
) -> None:
    # IDs of 9 to 40 characters, some beyond ASCII, which another tool wrote
    # as variable-width text. Zarr's selection of scattered rows of such text
    # crashes NumPy 2.1 and returns other strings on NumPy 2.2 to 2.3.1, so
    # the copy must not reach it.
    values = np.asarray(
        [
            f"cell{index:05d}" + ("é" if index % 5 == 0 else "") + "x" * (index % 31)
            for index in range(300)
        ]
    )
    source = zarr.open_group(store=MemoryStore(), mode="w")
    source.create_array(
        "ids", data=values.astype(np.dtypes.StringDType()), chunks=(40,)
    )
    orthogonal = zarr.Array.get_orthogonal_selection

    def sliced(self, selection, *args, **kwargs):
        parts = selection if isinstance(selection, tuple) else (selection,)
        assert all(isinstance(part, slice) for part in parts), (
            "Zarr selected scattered rows of variable-width text"
        )
        return orthogonal(self, selection, *args, **kwargs)

    monkeypatch.setattr(zarr.Array, "get_orthogonal_selection", sliced)
    rows = np.concatenate(
        (np.arange(299, 200, -3), np.sort(np.random.default_rng(2).choice(200, 60)))
    )
    target = zarr.open_group(store=MemoryStore(), mode="w")

    copy_zarr_group_tree(source, target, row_indices=rows)

    # The copy keeps the rows' strings, as fixed-width text of the longest.
    assert target["ids"][:].tolist() == values[rows].tolist()
    assert target["ids"].dtype == np.dtype(f"U{max(map(len, values[rows]))}")


@pytest.mark.parametrize(
    ("resources", "expected_overlap"),
    [
        (None, 1),
        (ResourceBudget(64 * 1024**2, 4), 4),
        (ResourceBudget(2 * 1024**2, 4), 1),
        (ResourceBudget(64 * 1024**2, 1), 1),
    ],
)
def test_metadata_copy_overlaps_columns_within_budget(
    resources, expected_overlap, monkeypatch
):
    import asyncio

    store = _ColumnReadStore()
    source = zarr.open_group(store=store, mode="w")
    values = np.arange(12, dtype=np.float64)
    missing = np.arange(12) % 3 == 0
    for name in ("a", "b", "c", "d"):
        source.create_array(name, data=values, chunks=(12,))
    source.create_array("__cytearc_missing__a", data=missing, chunks=(12,))
    source["a"].attrs.update(
        {"missing_mask": "__cytearc_missing__a", "display": {"label": "A"}}
    )
    store.reset()
    target = zarr.open_group(store=MemoryStore(), mode="w")
    original_get = MemoryStore.get
    reached_overlap = asyncio.Event()
    reads_started = 0

    async def gated_get(self, key, prototype, byte_range=None):
        nonlocal reads_started
        if self is store and "/c/" in key:
            reads_started += 1
            if reads_started == expected_overlap:
                reached_overlap.set()
            await asyncio.wait_for(reached_overlap.wait(), timeout=10)
        return await original_get(self, key, prototype, byte_range)

    monkeypatch.setattr(MemoryStore, "get", gated_get)

    copy_zarr_group_tree(source, target, resources=resources)

    assert store.max_in_flight_for("column_chunk") == expected_overlap
    for name in ("a", "b", "c", "d"):
        np.testing.assert_array_equal(target[name][:], values)
    np.testing.assert_array_equal(target["__cytearc_missing__a"][:], missing)
    assert target["a"].attrs["missing_mask"] == "__cytearc_missing__a"
    assert target["a"].attrs["display"] == {"label": "A"}


def test_metadata_copy_shrinks_read_bands_to_fit_budget():
    store = _ColumnReadStore(delay=0.001)
    source = zarr.open_group(store=store, mode="w")
    values = np.arange(100_000, dtype=np.float64)
    source.create_array("values", data=values, chunks=(10_000,))
    store.reset()
    target = zarr.open_group(store=MemoryStore(), mode="w")

    # A block of one chunk reads two chunks of 80,000 bytes, each held as
    # stored and decoded, 160,000 + 625 + 1,024 bytes, and holds its values
    # twice and a destination chunk of 100,000 rows twice. The budget holds
    # that block and not a block of two chunks, which reads three.
    one_chunk = 80_000 + 2 * 161_649 + 2 * 80_000 + 2 * 800_000
    two_chunks = 160_000 + 3 * 161_649 + 2 * 160_000 + 2 * 800_000
    budget = (one_chunk + two_chunks) // 2
    copy_zarr_group_tree(source, target, resources=ResourceBudget(budget, 4))

    assert store.max_in_flight_for("column_chunk") == 1
    assert len([op for op in store.ops if op[0] == "column_chunk"]) == 10
    np.testing.assert_array_equal(target["values"][:], values)


def test_metadata_copy_rejects_infeasible_budget_before_reading_columns():
    store = _ColumnReadStore()
    source = zarr.open_group(store=store, mode="w")
    source.create_array("values", data=np.arange(12, dtype=np.float64), chunks=(12,))
    store.reset()
    target = zarr.open_group(store=MemoryStore(), mode="w")

    with pytest.raises(
        MemoryError, match="one chunk of metadata column 'values' needs"
    ):
        copy_zarr_group_tree(source, target, resources=ResourceBudget(1024**2, 4))

    assert not [op for op in store.ops if op[0] == "column_chunk"]
    assert list(target.members()) == []


@pytest.mark.parametrize("dtype", ["f8", "U3"])
def test_empty_metadata_copy_needs_no_payload_memory(dtype):
    store = RecordingStore()
    source = zarr.group(store=store)
    values = np.empty(0, dtype=dtype)
    source.create_array("values", data=values, chunks=(4,))
    source["values"].attrs["description"] = "Empty values"
    target = zarr.group(store=MemoryStore())
    store.reset()

    copy_zarr_group_tree(source, target, resources=ResourceBudget(1, 4))

    np.testing.assert_array_equal(target["values"][:], values)
    assert target["values"].dtype == values.dtype
    assert target["values"].attrs["description"] == "Empty values"
    assert not [op for op in store.ops if op[0] == "get" and "/c/" in op[1]]


@pytest.mark.parametrize("metadata_path", ["cellData", "RNA/featureData"])
@pytest.mark.parametrize("selected_rows", [False, True])
def test_hf_metadata_copy_reuses_one_listing(
    tmp_path, monkeypatch, hub_offline, metadata_path, selected_rows
):
    from huggingface_hub import BucketFile, HfFileSystem
    from zarr.storage import FsspecStore

    from tests.fixtures_hub import FakeHub

    hub = FakeHub(tmp_path / "hub")
    bucket_id = "tests/metadata"
    root = zarr.open_group(str(hub.path("data.zarr", bucket_id)), mode="w")
    metadata = root.create_group(metadata_path)
    values = np.arange(1, 25, dtype=np.int64)
    metadata.create_array("values", data=values, chunks=(4,))
    root.create_array("counts", data=np.ones((4, 3)), chunks=(2, 3))
    root.create_group("artifacts").create_array("payload", data=values)
    fs = HfFileSystem(token=False, skip_instance_cache=True)
    fs._bucket_exists_cache[bucket_id] = (True, None)

    def list_tree(bucket_id, prefix=None, *, recursive=False):
        entries = hub.list_bucket_tree(bucket_id, prefix, recursive=recursive)
        return [
            entry for entry in entries if not recursive or isinstance(entry, BucketFile)
        ]

    def open_file(path, mode="rb", **options):
        # Keep HF's real directory-cache lookup, serving actual Zarr bytes locally.
        # From huggingface_hub 2.5.0, the lookup asks the bucket about a key
        # that the cached listing lacks, such as the Zarr 2 keys that Zarr
        # looks for when it opens a group.
        fs.info(path)
        resolved = fs.resolve_path(path)
        return hub.path(resolved.path, resolved.bucket_id).open(mode)

    monkeypatch.setattr(fs._api, "list_bucket_tree", list_tree)
    monkeypatch.setattr(fs._api, "get_bucket_paths_info", hub.get_bucket_paths_info)
    monkeypatch.setattr(fs, "_open", open_file)
    store = FsspecStore.from_mapper(
        fs.get_mapper(f"hf://buckets/{bucket_id}/data.zarr"), read_only=True
    )
    source = zarr.open_group(store=store, path=metadata_path, mode="r")
    fs.dircache.clear()
    hub.calls.clear()
    target = zarr.group(store=MemoryStore())
    rows = np.array([23, 1, 7]) if selected_rows else None

    copy_zarr_group_tree(source, target, row_indices=rows)

    np.testing.assert_array_equal(
        target["values"][:], values if rows is None else values[rows]
    )
    prefix = f"data.zarr/{metadata_path}"
    # Every key that the copy reads is in a listing, so it looks up none.
    assert [call for call in hub.calls if call[0] != "list_bucket_tree"] == []
    assert all(
        call[2] == prefix or call[2].startswith(prefix + "/") for call in hub.calls
    )
    if selected_rows:
        assert all(not call[3] for call in hub.calls)
    else:
        assert hub.calls == [("list_bucket_tree", bucket_id, prefix, True, None)]


def test_copy_group_tree_rejects_multidimensional_metadata():
    source = zarr.open_group(store=MemoryStore(), mode="w")
    source.create_array("pairs", data=np.arange(6).reshape(3, 2))
    target = zarr.open_group(store=MemoryStore(), mode="w")

    with pytest.raises(ValueError, match="one-dimensional"):
        copy_zarr_group_tree(source, target, row_indices=np.array([2, 0]))
    assert "pairs" not in target


def test_row_sharded_plan_avoids_unit_chunks_for_irregular_rows():
    spec = row_sharded_array_spec(
        (500_009, 100),
        np.float32,
        profile="cloud",
        band_rows=1_000_000,
    )

    assert spec.shards == (500_009, 100)
    assert spec.chunks[0] > 1
    assert spec.shards[0] % spec.chunks[0] == 0


def test_row_sharded_plan_caps_zarr_v2_chunk_bytes():
    spec = row_sharded_array_spec(
        (300_000_000, 2),
        np.uint32,
        profile="cloud",
        band_rows=300_000_000,
        zarr_format=2,
    )

    assert spec.shards is None
    assert np.prod(spec.chunks) * np.dtype(spec.dtype).itemsize <= _CODEC_MAX_BYTES


def test_flat_connectivity_shards_align_to_one_million_cells():
    k = 50
    spec = row_sharded_array_spec(
        (10_000_000 * k, 2),
        np.uint32,
        profile="cloud",
        band_rows=1_000_000 * k,
    )

    assert spec.shards == (1_000_000 * k, 2)


def test_dense_row_batches_flush_at_shard_boundaries():
    root = zarr.open_group(store=MemoryStore(), mode="w")
    destination = root.create_array(
        "counts",
        shape=(7, 3),
        chunks=(2, 3),
        shards=(4, 3),
        dtype=np.uint16,
        fill_value=0,
    )
    expected = np.arange(21, dtype=np.int64).reshape(7, 3)
    rows = write_dense_from_row_batches(
        destination,
        iter([expected[:1], expected[1:5], expected[5:]]),
        dtype=np.uint16,
        resources=ResourceBudget(1024**2, 4),
    )
    assert rows == 7
    np.testing.assert_array_equal(destination[:], expected.astype(np.uint16))


@pytest.mark.parametrize("writers", [1, 4])
@pytest.mark.parametrize(
    "batch_rows",
    [100, 30, 250],
    ids=["a band a batch", "bands across batches", "batches across bands"],
)
def test_a_dense_write_frees_each_written_band_before_its_source_makes_the_next_batch(
    monkeypatch, writers, batch_rows
):
    from cytearc.storage import sharding
    from cytearc.storage.execution import execution_report_scope

    root = zarr.open_group(store=MemoryStore(), mode="w")
    # Six bands of 100 rows.
    destination = root.create_array(
        "values", shape=(600, 40), chunks=(50, 40), shards=(100, 40), dtype=np.float64
    )
    expected = np.repeat(np.arange(600, dtype=np.float64)[:, None], 40, axis=1)
    handed = HandedArrays()
    write = sharding.write_dense_bands

    def watched(item):
        handed.hand(item.band.values)
        return item

    def watched_write(writes, **options):
        # map hands each write on and keeps none of them.
        return write(map(watched, writes), **options)

    def batches():
        for start in range(0, 600, batch_rows):
            # The source makes each batch once the bands handed so far are
            # freed: a write holds its band until it ends, and with 4 writers
            # runs beside the source. A band that the producer keeps stays
            # alive while the source waits.
            handed.wait_until_freed()
            yield expected[start : start + batch_rows].copy()

    monkeypatch.setattr(sharding, "write_dense_bands", watched_write)
    with execution_report_scope() as reports:
        rows = write_dense_from_row_batches(
            destination, batches(), resources=ResourceBudget(1024**3, writers)
        )
    assert rows == 600
    np.testing.assert_array_equal(destination[:], expected)
    (report,) = reports
    assert report.actualWriteWorkers == writers
    assert len(handed) == 6
    # Every band handed to a write was freed before the source made a batch.
    assert handed.freed == [True] * -(-600 // batch_rows)


@pytest.mark.parametrize(
    ("value", "message"),
    [
        (300, "exceed the destination dtype"),
        (-1, "exceed the destination dtype"),
        (2.5, "cannot be represented"),
    ],
)
def test_dense_row_batches_reject_values_an_integer_dtype_cannot_hold(value, message):
    root = zarr.open_group(store=MemoryStore(), mode="w")
    destination = root.create_array(
        "counts", shape=(4, 2), chunks=(2, 2), shards=(4, 2), dtype=np.uint8
    )
    batch = np.array([[1, 2], [3, 4], [5, value], [7, 8]])
    with pytest.raises(OverflowError, match=message):
        write_dense_from_row_batches(
            destination,
            iter([batch]),
            resources=ResourceBudget(1024**2, 1),
        )
    # A count the dtype holds is written unchanged.
    batch[2, 1] = 255
    write_dense_from_row_batches(
        destination, iter([batch]), resources=ResourceBudget(1024**2, 1)
    )
    np.testing.assert_array_equal(destination[:], batch.astype(np.uint8))


def _sharded(root: zarr.Group, name: str, shape, shard_rows: int, dtype=np.uint16):
    return root.create_array(
        name,
        shape=shape,
        chunks=(shard_rows, shape[1]),
        shards=(shard_rows, shape[1]),
        dtype=dtype,
        fill_value=0,
    )


@pytest.mark.parametrize(
    ("window", "bands"),
    [
        ((0, 10), [(0, 4), (4, 8), (8, 10)]),
        ((4, 10), [(4, 8), (8, 10)]),
        # A window that starts inside a shard ends its first band at the next
        # shard boundary.
        ((2, 7), [(2, 4), (4, 7)]),
        ((3, 3), []),
    ],
)
def test_dense_band_buffer_hands_over_each_band_with_its_last_row(window, bands):
    from cytearc.storage.sharding import DenseBandBuffer

    root = zarr.open_group(store=MemoryStore(), mode="w")
    destination = _sharded(root, "counts", (10, 3), 4)
    values = np.arange(30, dtype=np.int64).reshape(10, 3)
    start, end = window
    buffer = DenseBandBuffer(destination, startRow=start, endRow=end)
    handed = []
    # Batches of one, four and the remaining rows cross band boundaries.
    for batch_start, batch_end in ((start, start + 1), (start + 1, start + 5)):
        batch = values[batch_start : min(batch_end, end)]
        handed.extend(buffer.add(batch))
    handed.extend(buffer.add(values[min(start + 5, end) : end]))
    buffer.finish()
    assert [(band.start, band.end) for band in handed] == bands
    for band in handed:
        assert band.values.dtype == np.uint16
        np.testing.assert_array_equal(band.values, values[band.start : band.end])
    # No partly filled band stays behind once the window is complete.
    assert buffer.residentBytes == 0


def test_dense_band_buffer_refuses_rows_that_do_not_fit_its_window():
    from cytearc.storage.sharding import DenseBandBuffer

    root = zarr.open_group(store=MemoryStore(), mode="w")
    destination = _sharded(root, "counts", (6, 2), 4, dtype=np.uint8)
    with pytest.raises(ValueError, match="outside the destination"):
        DenseBandBuffer(destination, startRow=4, endRow=7)
    buffer = DenseBandBuffer(destination, startRow=0, endRow=5)
    with pytest.raises(ValueError, match="invalid shape"):
        list(buffer.add(np.ones((1, 3))))
    with pytest.raises(ValueError, match="more rows than its destination"):
        list(buffer.add(np.ones((6, 2))))
    # A partly filled band is held until its last row arrives.
    assert list(buffer.add(np.ones((2, 2)))) == []
    assert buffer.residentBytes == 4 * 2
    with pytest.raises(ValueError, match="contains 2 rows, expected 5"):
        buffer.finish()
    with pytest.raises(OverflowError, match="exceed the destination dtype"):
        list(buffer.add(np.full((1, 2), 256)))
    spec = ZarrArraySpec(
        shape=(6, 2), chunks=(4, 2), shards=(4, 2), dtype=np.float32, compressors=()
    )
    with pytest.raises(TypeError, match="destination array"):
        DenseBandBuffer(spec, finiteOperation="score")


def test_dense_band_buffer_names_the_row_of_a_non_finite_value():
    from cytearc.storage.finite_values import NonFiniteArtifactError
    from cytearc.storage.sharding import DenseBandBuffer

    root = zarr.open_group(store=MemoryStore(), mode="w")
    destination = _sharded(root, "scores", (8, 2), 4, dtype=np.float32)
    values = np.ones((8, 2))
    # A float64 value past float32's range becomes infinite when stored.
    values[6, 1] = 1e300
    buffer = DenseBandBuffer(
        destination, startRow=4, endRow=8, finiteOperation="score_cells"
    )
    with pytest.raises(NonFiniteArtifactError, match="score_cells") as refused:
        list(buffer.add(values[4:8]))
    # The row counts from the start of the destination, not of the window.
    assert (refused.value.array, refused.value.row) == ("scores", 6)


@pytest.mark.parametrize("finite", [False, True], ids=["counts", "checked scores"])
def test_dense_band_buffer_holds_one_band_beside_its_batch(finite):
    import gc
    import tracemalloc

    from cytearc.storage.sharding import DenseBandBuffer

    dtype = np.dtype(np.float32 if finite else np.uint8)
    root = zarr.open_group(store=MemoryStore(), mode="w")
    destination = _sharded(root, "values", (10_000, 100), 1_000, dtype=dtype)
    values = np.ones((10_000, 100), dtype=dtype)
    buffer = DenseBandBuffer(
        destination, finiteOperation="score_cells" if finite else None
    )
    handed = 0
    gc.collect()
    tracemalloc.start()
    try:
        before, _ = tracemalloc.get_traced_memory()
        # Batches of 300 rows cross the boundary of every band of 1,000, and
        # the consumer lets go of each band as soon as it is handed over.
        for start in range(0, 10_000, 300):
            for band in buffer.add(values[start : start + 300]):
                handed += 1
                del band
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    buffer.finish()
    assert handed == 10

    # The batches are views of the source. Beside one, the buffer holds the
    # band it fills, 1,000 rows of 100 values, and the rows of the batch that
    # it casts or checks; a band that it kept after handing it over would add
    # another band.
    band_bytes = 1_000 * 100 * dtype.itemsize
    batch_bytes = 300 * 100 * dtype.itemsize
    assert peak - before <= band_bytes + batch_bytes + 16 * 1024


def test_dense_bands_of_several_destinations_write_in_any_order():
    from cytearc.storage.execution import execution_report_scope
    from cytearc.storage.identity import CountSummary
    from cytearc.storage.sharding import (
        DenseRowBand,
        DenseWriteBand,
        plan_dense_band_writes,
        write_dense_bands,
    )

    root = zarr.open_group(store=MemoryStore(), mode="w")
    wide = _sharded(root, "wide", (6, 4), 3)
    narrow = _sharded(root, "narrow", (6, 1), 6)
    values = np.arange(1, 25, dtype=np.uint16).reshape(6, 4)
    column = np.arange(6, dtype=np.uint16).reshape(6, 1)
    writes = [
        DenseWriteBand(wide, DenseRowBand(3, 6, values[3:])),
        DenseWriteBand(narrow, DenseRowBand(0, 6, column)),
        DenseWriteBand(wide, DenseRowBand(0, 3, values[:3])),
    ]
    summaries = {wide.path: CountSummary(wide), narrow.path: CountSummary(narrow)}
    plan = plan_dense_band_writes((wide, narrow), ResourceBudget(1024**2, 2), 3)
    with execution_report_scope() as reports:
        rows = write_dense_bands(iter(writes), plan=plan, countSummaries=summaries)
    assert rows == 6 + 6
    np.testing.assert_array_equal(wide[:], values)
    np.testing.assert_array_equal(narrow[:], column)
    assert [report.unitKind for report in reports] == ["denseRowBand"]
    assert reports[0].unitsCompleted == 3
    # Each summary covers its whole array, so each gives a fingerprint.
    assert summaries[wide.path].hexdigest() != summaries[narrow.path].hexdigest()


def test_dense_band_plans_of_several_destinations_hold_the_largest_band():
    from cytearc.storage.sharding import (
        dense_counts_admission,
        filling_band_bytes,
        plan_dense_band_writes,
        plan_dense_write,
    )

    root = zarr.open_group(store=MemoryStore(), mode="w")
    wide = _sharded(root, "wide", (100, 50), 10)
    narrow = _sharded(root, "narrow", (100, 3), 100)
    single = _sharded(root, "single", (100, 1), 25)
    # Bands of 10 x 50, 100 x 3 and 25 x 1 uint16 values hold 1,000, 600 and
    # 50 bytes. A producer fills every band but the smallest beside a write.
    wide_band, narrow_band = 1_000, 600
    assert filling_band_bytes((wide,)) == 0
    assert filling_band_bytes((wide, narrow)) == wide_band
    assert filling_band_bytes((wide, narrow, single)) == wide_band + narrow_band

    budget = ResourceBudget(1024**2, 1)
    assert plan_dense_band_writes((wide,), budget, 3, residentBytes=7) == (
        plan_dense_write(wide, budget, 3, residentBytes=7)
    )
    with pytest.raises(ValueError, match="At least one"):
        plan_dense_band_writes((), budget, 1)

    def needed(admit) -> int:
        with pytest.raises(MemoryError) as refused:
            admit(ResourceBudget(1_000, 1))
        return refused.value.needed_bytes

    alone = needed(lambda resources: plan_dense_write(wide, resources, 1))
    # The wide band needs the most, so a unit of both destinations holds it.
    assert (
        needed(lambda resources: plan_dense_band_writes((wide, narrow), resources, 1))
        == alone
    )
    # A layout fit of both also holds the partly filled band of the other
    # destination, the wide band, beside the write.
    specs = tuple(
        ZarrArraySpec(
            shape=array.shape,
            chunks=array.chunks,
            shards=array.shards,
            dtype=array.dtype,
            compressors=(),
        )
        for array in (wide, narrow)
    )
    admit = dense_counts_admission(0)
    assert needed(lambda resources: admit(specs, resources)) == alone + wide_band
    assert needed(lambda resources: admit(specs[:1], resources)) == alone


def test_dense_shard_summaries_are_merged_incrementally():
    root = zarr.open_group(store=MemoryStore(), mode="w")
    destination = root.create_array(
        "values",
        shape=(100, 3),
        chunks=(10, 3),
        dtype=np.float32,
    )
    values = np.arange(300, dtype=np.float32).reshape(100, 3)
    merge_count = 0

    def summarize(block):
        return (
            block.sum(axis=0, dtype=np.float64),
            np.square(block, dtype=np.float64).sum(axis=0),
        )

    def merge(accumulated, current):
        nonlocal merge_count
        merge_count += 1
        accumulated[0][:] += current[0]
        accumulated[1][:] += current[1]
        return accumulated

    summary = write_dense_in_shard_rows(
        destination,
        lambda start, end: values[start:end],
        summarize=summarize,
        merge_summary=merge,
    )

    assert merge_count == 9
    np.testing.assert_allclose(summary[0], values.sum(axis=0, dtype=np.float64))
    np.testing.assert_allclose(
        summary[1],
        np.square(values, dtype=np.float64).sum(axis=0),
    )


def test_sparse_batches_write_complete_shards():
    root = zarr.open_group(store=MemoryStore(), mode="w")
    destination = root.create_array(
        "counts",
        shape=(12, 3),
        chunks=(2, 3),
        shards=(4, 3),
        dtype=np.uint16,
        fill_value=0,
    )
    expected = np.arange(36, dtype=np.uint16).reshape(12, 3)
    expected[4:8] = 0
    batches = (
        csr_matrix(expected[start : start + 5]) for start in range(0, len(expected), 5)
    )
    rows = accumulate_sparse_to_shards(
        destination,
        batches,
        resources=ResourceBudget(1024**2, 4),
        producerReserveBytes=sparse_producer_peak_bytes(27, 15, 2),
    )
    assert rows == len(expected)
    np.testing.assert_array_equal(destination[:], expected)


@pytest.mark.parametrize(
    ("dtype", "duplicates"),
    [
        (np.uint16, True),
        (np.int32, True),
        (np.float32, False),
        (np.float32, True),
        (np.float64, True),
    ],
)
def test_canonical_sparse_batches_match_source_order_sums(dtype, duplicates):
    from scipy.sparse import coo_matrix

    from cytearc.utils.arrays import canonicalize_sparse

    rng = np.random.default_rng(5)
    shape = (300, 40)
    if duplicates:
        row = rng.integers(0, shape[0], 20_000)
        column = rng.integers(0, shape[1], 20_000)
    else:
        cells = rng.choice(shape[0] * shape[1], 5_000, replace=False)
        row, column = np.divmod(cells, shape[1])
    data = (rng.random(row.size) * 50).astype(dtype)
    if np.dtype(dtype).kind == "f":
        # Fractional duplicates make float sums depend on their order.
        data += np.asarray(0.1, dtype=dtype)
    expected = coo_matrix(
        (
            data.astype(np.int64) if np.dtype(dtype).kind in "iu" else data,
            (row, column),
        ),
        shape=shape,
    )
    expected.sum_duplicates()

    canonical = canonicalize_sparse(coo_matrix((data, (row, column)), shape=shape))
    assert canonical.has_canonical_format
    np.testing.assert_array_equal(canonical.row, expected.row)
    np.testing.assert_array_equal(canonical.col, expected.col)
    np.testing.assert_array_equal(canonical.data, expected.data)


@pytest.mark.parametrize(
    ("dtype", "values"),
    [
        (np.uint8, np.array([200, 100], dtype=np.uint8)),
        (bool, np.array([True, True], dtype=bool)),
    ],
)
def test_sparse_duplicate_sum_rejects_destination_overflow(dtype, values):
    from scipy.sparse import coo_matrix

    root = zarr.open_group(store=MemoryStore(), mode="w")
    destination = root.create_array(
        "counts",
        shape=(1, 1),
        chunks=(1, 1),
        shards=(1, 1),
        dtype=dtype,
        fill_value=0,
    )
    batch = coo_matrix(
        (values, (np.array([0, 0]), np.array([0, 0]))),
        shape=(1, 1),
    )

    with pytest.raises(OverflowError, match="destination dtype"):
        accumulate_sparse_to_shards(
            destination,
            iter([batch]),
            resources=ResourceBudget(1024**2, 1),
            producerReserveBytes=sparse_producer_peak_bytes(
                2,
                2,
                values.itemsize,
            ),
        )


def test_empty_sparse_bands_clear_existing_values():
    root = zarr.open_group(store=MemoryStore(), mode="w")
    destination = root.create_array(
        "counts",
        shape=(8, 3),
        chunks=(2, 3),
        shards=(4, 3),
        dtype=np.uint16,
        fill_value=0,
    )
    destination[:] = np.arange(1, 25, dtype=np.uint16).reshape(8, 3)

    rows = accumulate_sparse_to_shards(
        destination,
        iter([csr_matrix((3, 3)), csr_matrix((5, 3))]),
        resources=ResourceBudget(1024**2, 4),
        producerReserveBytes=0,
    )

    assert rows == 8
    np.testing.assert_array_equal(
        destination[:],
        np.zeros((8, 3), dtype=np.uint16),
    )


def test_complete_sparse_bands_put_each_shard_once_without_get():
    store = RecordingStore()
    root = zarr.open_group(store=store, mode="w")
    destination = root.create_array(
        "counts",
        shape=(12, 3),
        chunks=(2, 3),
        shards=(4, 3),
        dtype=np.uint16,
        fill_value=0,
    )
    expected = np.arange(1, 37, dtype=np.uint16).reshape(12, 3)
    store.reset()

    accumulate_sparse_to_shards(
        destination,
        (csr_matrix(expected[start : start + 5]) for start in range(0, 12, 5)),
        resources=ResourceBudget(1024**2, 4),
        producerReserveBytes=sparse_producer_peak_bytes(27, 15, 2),
    )

    operations = store.chunk_ops("counts/c/")
    assert not [key for kind, key in operations if kind == "get"]
    written = [key for kind, key in operations if kind == "set"]
    assert len(written) == len(set(written)) == 3


def test_sparse_band_writes_respect_memory_admission():
    store = RecordingStore(delay=0.01)
    root = zarr.open_group(store=store, mode="w")
    destination = root.create_array(
        "counts",
        shape=(12, 3),
        chunks=(2, 3),
        shards=(4, 3),
        dtype=np.uint16,
        fill_value=0,
    )
    expected = np.arange(1, 37, dtype=np.uint16).reshape(12, 3)
    store.reset()

    accumulate_sparse_to_shards(
        destination,
        (csr_matrix(expected[start : start + 5]) for start in range(0, 12, 5)),
        resources=ResourceBudget(9_000, 4),
        producerReserveBytes=sparse_producer_peak_bytes(27, 15, 2),
    )

    assert store.max_in_flight_for("set") == 1
    np.testing.assert_array_equal(destination[:], expected)


def test_sparse_writer_releases_completed_band_before_reading_more():
    import gc
    import weakref

    from cytearc.storage.sharding import (
        SparseRowBand,
        SparseWriteBand,
        write_sparse_bands,
    )

    root = zarr.open_group(store=MemoryStore(), mode="w")
    destination = root.create_array(
        "counts",
        shape=(8, 3),
        chunks=(2, 3),
        shards=(4, 3),
        dtype=np.uint16,
        fill_value=0,
    )
    expected = np.arange(1, 25, dtype=np.uint16).reshape(8, 3)

    def writes():
        for start in (0, 4):
            row = np.repeat(np.arange(4, dtype=np.int64), 3)
            row_ref = weakref.ref(row)
            yield SparseWriteBand(
                destination=destination,
                band=SparseRowBand(
                    start=start,
                    end=start + 4,
                    nColumns=3,
                    row=row,
                    column=np.tile(np.arange(3, dtype=np.int64), 4),
                    data=expected[start : start + 4].ravel(),
                    dtype=np.uint16,
                ),
            )
            del row
            gc.collect()
            assert row_ref() is None

    write_sparse_bands(
        writes(),
        resources=ResourceBudget(7_000, 4),
    )
    np.testing.assert_array_equal(destination[:], expected)


def test_sparse_writer_admits_row_chunks_and_retained_producer_bytes():
    from cytearc.storage.sharding import (
        SparseRowBand,
        SparseWriteBand,
        write_sparse_bands,
    )

    root = zarr.open_group(store=MemoryStore(), mode="w")
    row_chunked = root.create_array(
        "row_chunked",
        shape=(4, 3),
        chunks=(2, 3),
        shards=(4, 3),
        dtype=np.uint16,
        fill_value=0,
    )

    def empty_write(destination, producer_bytes=0):
        return SparseWriteBand(
            destination=destination,
            band=SparseRowBand(
                start=0,
                end=4,
                nColumns=3,
                row=np.array([], dtype=np.int64),
                column=np.array([], dtype=np.int64),
                data=np.array([], dtype=np.uint16),
                dtype=np.uint16,
            ),
            producerBytes=producer_bytes,
        )

    with pytest.raises(MemoryError):
        write_sparse_bands(
            iter([empty_write(row_chunked)]),
            resources=ResourceBudget(5_000, 4),
        )

    destination = root.create_array(
        "producer",
        shape=(4, 3),
        chunks=(4, 3),
        shards=(4, 3),
        dtype=np.uint16,
        fill_value=0,
    )
    write = empty_write(destination, producer_bytes=5_000)

    with pytest.raises(MemoryError):
        write_sparse_bands(
            iter([write]),
            resources=ResourceBudget(7_000, 4),
        )

    pulled = False

    def writes():
        nonlocal pulled
        pulled = True
        yield write

    with pytest.raises(MemoryError, match="Sparse producer"):
        write_sparse_bands(
            writes(),
            resources=ResourceBudget(7_000, 4),
            producerReserveBytes=7_001,
        )
    assert pulled is False


def test_padded_shard_geometry_stays_readable_and_transposable():
    root = zarr.open_group(store=MemoryStore(), mode="w")
    expected = np.arange(1, 71, dtype=np.uint16).reshape(10, 7)
    counts = _planned_counts(root, expected)
    resources = ResourceBudget(1024**2, 4)

    rows = write_dense_from_row_batches(
        counts,
        iter([expected[:4], expected[4:]]),
        resources=resources,
    )
    assert rows == 10
    np.testing.assert_array_equal(counts[:], expected)
    np.testing.assert_array_equal(
        ChunkedArray(counts, resources=resources).compute(),
        expected,
    )

    counts_t = write_counts_t(counts, root, resources=resources)
    assert counts_t is not None
    assert counts_t.attrs["complete"] is True
    np.testing.assert_array_equal(counts_t[:], expected.T)


def test_write_counts_t_works_inside_running_event_loop():
    import asyncio

    root = zarr.open_group(store=MemoryStore(), mode="w")
    expected = np.arange(12, dtype=np.uint16).reshape(4, 3)
    counts = _planned_counts(root, expected)

    async def invoke():
        return write_counts_t(
            counts,
            root,
            resources=ResourceBudget(1024**2, 2),
        )

    counts_t = asyncio.run(invoke())
    assert counts_t is not None
    assert counts_t.attrs["complete"] is True
    np.testing.assert_array_equal(counts_t[:], expected.T)


def test_empty_dense_and_transpose_writes_need_no_task_memory():
    from scipy.sparse import coo_matrix

    root = zarr.open_group(store=MemoryStore(), mode="w")
    empty = np.zeros((0, 3), dtype=np.uint8)
    counts = _planned_counts(root, empty)
    resources = ResourceBudget(1, 4)

    assert write_dense_from_row_batches(counts, iter(()), resources=resources) == 0
    counts_t = write_counts_t(counts, root, resources=resources)
    assert counts_t is not None
    assert counts_t.shape == (3, 0)
    assert counts_t.attrs["complete"] is True

    sparse_counts = root.create_array(
        "sparse_counts",
        shape=(0, 3),
        chunks=(1, 3),
        shards=(1, 3),
        dtype=np.uint8,
        fill_value=0,
    )
    rows = accumulate_sparse_to_shards(
        sparse_counts,
        iter([coo_matrix((0, 3), dtype=np.uint8)]),
        resources=resources,
        producerReserveBytes=1024,
    )
    assert rows == 0


def test_copy_array_and_metadata_tree(tmp_path):
    source_root = zarr.open_group(str(tmp_path / "source.zarr"), mode="w")
    spec = normed_array_spec(64, 8, profile="fast_local")
    source = create_numeric_array(source_root, "data", spec)
    expected = np.random.default_rng(0).random((64, 8), dtype=np.float32)
    source[:] = expected

    target_root = zarr.open_group(str(tmp_path / "target.zarr"), mode="w")
    target = create_numeric_array(target_root, "data", spec)
    copy_zarr_array(
        source,
        target,
        resources=ResourceBudget(1024**2, 2),
    )
    np.testing.assert_allclose(target[:], expected)

    metadata = source_root.create_group("metadata")
    score = metadata.create_array("score", data=np.array([1.0, 2.0, 3.0]))
    score.attrs["display"] = {"label": "Score"}
    copied_metadata = target_root.create_group("metadata")
    copy_zarr_group_tree(metadata, copied_metadata)
    np.testing.assert_array_equal(copied_metadata["score"][:], score[:])
    assert copied_metadata["score"].attrs["display"] == {"label": "Score"}


def _recorded_producer_bytes(monkeypatch):
    """Record the producer bytes that each copy plans with at one read at a time.

    The copies below write unsharded destinations, one chunk a band, so the
    write and its producer read one chunk at a time.
    """
    import cytearc.storage.copy as copy_module

    recorded = []
    write = copy_module.write_dense_in_shard_rows

    def recording(*args, **kwargs):
        recorded.append(kwargs["producerBytes"](1))
        return write(*args, **kwargs)

    monkeypatch.setattr(copy_module, "write_dense_in_shard_rows", recording)
    return recorded


def _staging_target(path, shape: tuple[int, int]) -> zarr.Array:
    """Make an empty array as a local copy of normalized values is staged."""
    root = zarr.open_group(path, mode="w", use_consolidated=False)
    spec = normed_array_spec(shape[0], shape[1], profile="fast_local")
    return create_numeric_array(root, "data", spec)


def test_copying_an_unsharded_array_reserves_its_chunk_as_stored_and_decoded(
    tmp_path, monkeypatch
):
    recorded = _recorded_producer_bytes(monkeypatch)
    source_root = zarr.open_group(str(tmp_path / "source.zarr"), mode="w")
    source = create_numeric_array(
        source_root,
        "data",
        normed_array_spec(64, 8, profile="fast_local", targetChunkBytes=16 * 8 * 4),
    )
    assert source.chunks == (16, 8)
    expected = np.random.default_rng(1).random((64, 8), dtype=np.float32)
    source[:] = expected
    target = _staging_target(tmp_path / "staged", (64, 8))

    copy_zarr_array(source, target, resources=ResourceBudget(1024**2, 1))

    # Each read decodes one 512-byte chunk beside its compressed bytes, at
    # most 512 + 512 // 128 + 1,024 bytes, and the objects of Zarr's read of
    # the band's four chunks: 32 KiB, 4 KiB for each chunk and 16 KiB for the
    # decode, beside what reading the chunk's file holds.
    (charge,) = recorded
    assert charge >= 512 + 512 + 4 + 1_024 + 32_768 + 4 * 4_096 + 16_384
    np.testing.assert_array_equal(target[:], expected)


@pytest.mark.parametrize("held", [False, True], ids=["error dropped", "error held"])
@pytest.mark.parametrize("failing", ["read", "write"])
def test_a_copy_whose_band_fails_frees_the_band(tmp_path, monkeypatch, failing, held):
    import gc
    import time
    import tracemalloc

    from zarr.storage import LocalStore

    # Two bands of 2,000 rows by 500 uint16 values, 2 MB each, of which the
    # second band's source shard cannot be read, or its target shard written.
    root = zarr.open_group(store=LocalStore(str(tmp_path)), mode="w")
    values = np.arange(4_000 * 500, dtype=np.uint16).reshape(4_000, 500)
    source = root.create_array(
        "source", data=values, chunks=(1_000, 500), shards=(2_000, 500)
    )
    target = root.create_array(
        "target",
        shape=values.shape,
        dtype=values.dtype,
        chunks=(1_000, 500),
        shards=(2_000, 500),
    )
    get, set_ = LocalStore.get, LocalStore.set

    async def failing_get(self, key, prototype, byte_range=None):
        if key == "source/c/1/0":
            raise OSError(f"the store could not read {key}")
        return await get(self, key, prototype, byte_range)

    async def failing_set(self, key, value):
        if key == "target/c/1/0":
            raise OSError(f"the store could not write {key}")
        return await set_(self, key, value)

    if failing == "read":
        monkeypatch.setattr(LocalStore, "get", failing_get)
    else:
        monkeypatch.setattr(LocalStore, "set", failing_set)

    def failed_copy() -> tuple[list[BaseException], int]:
        kept: list[BaseException] = []
        gc.disable()
        try:
            try:
                copy_zarr_array(
                    source, target, resources=ResourceBudget(256 * 1024**2, 1)
                )
            except OSError as error:
                if held:
                    kept.append(error)
            # The failed band holds its 2 MB values, read or about to be
            # written. With the collector off, only reference counting frees
            # them, once the copy's threads have let go.
            deadline = time.monotonic() + 10
            while (traced := tracemalloc.get_traced_memory()[0]) >= 500_000:
                if time.monotonic() > deadline:
                    break
                time.sleep(0.02)
        finally:
            gc.enable()
        return kept, traced

    # A failed copy first, untraced, starts the pools that every copy shares
    # and makes the first calls of every function that the traced one runs.
    ((kept, traced),) = traced_reruns(failed_copy)
    assert traced < 500_000
    if held:
        [error] = kept
        assert "the store could not" in repr(error)


def test_copying_a_sharded_array_reserves_its_shard_read(tmp_path, monkeypatch):
    recorded = _recorded_producer_bytes(monkeypatch)
    source_root = zarr.open_group(str(tmp_path / "source.zarr"), mode="w")
    source = create_numeric_array(
        source_root,
        "data",
        row_sharded_array_spec(
            (64, 8),
            np.float32,
            profile="fast_local",
            band_rows=32,
            target_chunk_bytes=8 * 8 * 4,
        ),
    )
    assert (source.shards, source.chunks) == ((32, 8), (8, 8))
    expected = np.random.default_rng(2).random((64, 8), dtype=np.float32)
    source[:] = expected
    target = _staging_target(tmp_path / "staged", (64, 8))
    assert target.chunks == (64, 8)

    copy_zarr_array(source, target, resources=ResourceBudget(1024**2, 1))

    # A band of all 64 rows fills Zarr's 2,048-byte shard-level copy of them,
    # holds the compressed bytes of the four 256-byte chunks of a shard, each
    # at most 256 + 256 // 128 + 1,024 bytes, and decodes one chunk at a time
    # beside the objects of Zarr's read: 32 KiB, 4 KiB for each of the four
    # chunks and 16 KiB for the decode, and what reading the shard's file
    # holds. The band spans the source's two shards, read one at a time, and
    # the task that Zarr makes for the second holds the objects of a chunk,
    # 4 KiB, while it reads the first.
    (charge,) = recorded
    assert charge >= (
        2_048 + 4 * (256 + 2 + 1_024) + 256 + 32_768 + 4 * 4_096 + 16_384 + 4_096
    )
    np.testing.assert_array_equal(target[:], expected)


def test_a_copy_from_larger_chunks_reserves_what_each_band_read_holds(
    tmp_path, monkeypatch
):
    import tracemalloc

    recorded = _recorded_producer_bytes(monkeypatch)
    # Each band of the destination's 16-row chunks reads an 8 MiB source
    # chunk of random bits, which do not compress, so the read holds the
    # chunk twice, decoded and as stored, beside its 256 KiB band. At this
    # size the bound on the stored bytes also covers the few kilobytes that
    # Zarr's own bookkeeping holds during a read.
    source_root = zarr.open_group(str(tmp_path / "source.zarr"), mode="w")
    source = create_numeric_array(
        source_root,
        "data",
        normed_array_spec(
            512, 4_096, profile="fast_local", targetChunkBytes=8 * 1024**2
        ),
    )
    bits = np.random.default_rng(3).integers(
        0, 1 << 32, size=(512, 4_096), dtype=np.uint32
    )
    source[:] = bits.view(np.float32)
    target_root = zarr.open_group(str(tmp_path / "target.zarr"), mode="w")
    target = create_numeric_array(
        target_root,
        "data",
        normed_array_spec(
            512, 4_096, profile="fast_local", targetChunkBytes=16 * 4_096 * 4
        ),
    )
    assert (source.chunks, target.chunks) == ((512, 4_096), (16, 4_096))

    # An untraced read of another band makes the first calls of the traced one.
    np.asarray(source[0:16, :])
    tracemalloc.start()
    try:
        base, _ = tracemalloc.get_traced_memory()
        band = np.asarray(source[16:32, :])
        _current, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    copy_zarr_array(source, target, resources=ResourceBudget(1024**3, 1))

    # The plan charges the band itself apart, and the read's other bytes,
    # the chunk twice, as the producer's.
    (producer,) = recorded
    assert band.nbytes == 16 * 4_096 * 4
    assert peak - base > band.nbytes + 2 * 8 * 1024**2
    assert held_within_charge(peak - base, producer + band.nbytes)
    np.testing.assert_array_equal(target[:].view(np.uint32), bits)


def test_copy_zarr_array_rejects_shape_and_rank_mismatch(tmp_path):
    source_root = zarr.open_group(str(tmp_path / "source.zarr"), mode="w")
    target_root = zarr.open_group(str(tmp_path / "target.zarr"), mode="w")
    source = create_numeric_array(
        source_root,
        "data",
        normed_array_spec(8, 4, profile="fast_local"),
    )
    mismatched = create_numeric_array(
        target_root,
        "data",
        normed_array_spec(8, 3, profile="fast_local"),
    )
    with pytest.raises(ValueError, match="Shape mismatch"):
        copy_zarr_array(source, mismatched)

    vector = source_root.create_array("vector", data=np.arange(8, dtype=np.float32))
    vector_target = target_root.create_array(
        "vector",
        data=np.zeros(8, dtype=np.float32),
    )
    with pytest.raises(ValueError, match="only supports 2D"):
        copy_zarr_array(vector, vector_target)


def test_copy_group_tree_resolves_byte_string_metadata(tmp_path):
    source_root = zarr.open_group(str(tmp_path / "source.zarr"), mode="w")
    target_root = zarr.open_group(str(tmp_path / "target.zarr"), mode="w")
    metadata = source_root.create_group("metadata")
    labels = np.array([b"alpha", b"beta-gamma", b"x"])
    column = metadata.create_array("labels", data=labels)
    column.attrs["display"] = {"label": "Labels"}
    assert np.dtype(column.dtype).kind == "S"

    copied = target_root.create_group("metadata")
    copy_zarr_group_tree(metadata, copied)

    np.testing.assert_array_equal(
        np.asarray(copied["labels"][:]).astype(str),
        ["alpha", "beta-gamma", "x"],
    )
    assert copied["labels"].attrs["display"] == {"label": "Labels"}
    assert np.dtype(copied["labels"].dtype).kind == "U"
    assert np.dtype(copied["labels"].dtype).itemsize // 4 >= len("beta-gamma")
    assert fingerprint_stored_strings(column) == fingerprint_stored_strings(
        copied["labels"]
    )


def test_copy_group_tree_preserves_padded_byte_string_fingerprint(tmp_path):
    source_root = zarr.open_group(
        str(tmp_path / "padded-source.zarr"),
        mode="w",
        zarr_format=2,
    )
    target_root = zarr.open_group(
        str(tmp_path / "padded-target.zarr"),
        mode="w",
        zarr_format=2,
    )
    metadata = source_root.create_group("metadata")
    source = metadata.create_array(
        "labels",
        data=np.array([b"a", b"bb"], dtype="S10"),
    )

    copied = target_root.create_group("metadata")
    copy_zarr_group_tree(metadata, copied)

    assert np.dtype(copied["labels"].dtype) == np.dtype("U10")
    assert fingerprint_stored_strings(source) == fingerprint_stored_strings(
        copied["labels"]
    )


def _normalized_source(path, shape: tuple[int, int], seed: int = 0) -> zarr.Array:
    root = zarr.open_group(path, mode="w", use_consolidated=False)
    source = create_numeric_array(
        root,
        "data",
        normed_array_spec(shape[0], shape[1], profile="fast_local"),
    )
    source[:] = np.random.default_rng(seed).random(shape, dtype=np.float32)
    return source


def test_a_staged_copy_is_placed_whole_and_read_by_later_calls(tmp_path, monkeypatch):
    import cytearc.storage.copy as copy_module

    source = _normalized_source(tmp_path / "source.zarr", (32, 4))
    cache = tmp_path / "cache" / "artifact"
    staged = stage_normed_array(str(cache / "normed.zarr"), source)
    np.testing.assert_array_equal(staged[:], source[:])
    # The copy was made beside its place and moved there once complete.
    assert sorted(path.name for path in cache.iterdir()) == ["normed.zarr"]
    assert staged.attrs["complete"] is True

    def refuse(*args, **kwargs):
        raise AssertionError("a placed copy is read, not copied again")

    monkeypatch.setattr(copy_module, "copy_zarr_array", refuse)
    again = stage_normed_array(str(cache / "normed.zarr"), source)
    np.testing.assert_array_equal(again[:], source[:])


def test_a_copy_that_another_process_places_first_is_read_instead(
    tmp_path, monkeypatch
):
    import cytearc.storage.copy as copy_module

    source = _normalized_source(tmp_path / "source.zarr", (32, 4))
    # Another process's copy, of other values so that the test tells it from
    # this call's own, is placed while this call copies.
    other = _normalized_source(tmp_path / "other.zarr", (32, 4), seed=1)
    cache = tmp_path / "cache" / "artifact"
    copy = copy_module.copy_zarr_array

    def copy_while_another_process_places_its_copy(src, dst, **kwargs):
        copy(src, dst, **kwargs)
        monkeypatch.setattr(copy_module, "copy_zarr_array", copy)
        stage_normed_array(str(cache / "normed.zarr"), other)

    monkeypatch.setattr(
        copy_module, "copy_zarr_array", copy_while_another_process_places_its_copy
    )
    staged = stage_normed_array(str(cache / "normed.zarr"), source)
    np.testing.assert_array_equal(staged[:], other[:])
    # This call's own copy is removed.
    assert sorted(path.name for path in cache.iterdir()) == ["normed.zarr"]


def test_a_copy_is_complete_before_it_is_renamed_into_place(tmp_path, monkeypatch):
    import cytearc.storage.copy as copy_module

    source = _normalized_source(tmp_path / "source.zarr", (32, 4))
    cache = tmp_path / "cache" / "artifact" / "normed.zarr"
    rename = os.rename
    renamed = []

    def check_then_rename(folder, target):
        # A process that reads the place once the rename lands finds a whole copy.
        copy = zarr.open_array(Path(folder) / "data", mode="r")
        assert copy.attrs["complete"] is True
        np.testing.assert_array_equal(copy[:], source[:])
        renamed.append((Path(folder).parent, target))
        rename(folder, target)

    monkeypatch.setattr(copy_module.os, "rename", check_then_rename)
    staged = stage_normed_array(str(cache), source)
    assert renamed == [(cache.parent, str(cache))]
    np.testing.assert_array_equal(staged[:], source[:])


def _busy(winerror: int) -> PermissionError:
    error = PermissionError(13, "The process cannot access the file")
    # Windows sets winerror on the errors that its file functions raise.
    error.winerror = winerror
    return error


def test_a_rename_that_windows_refuses_while_a_file_is_held_is_tried_again(
    tmp_path, monkeypatch
):
    import cytearc.storage.copy as copy_module

    source = _normalized_source(tmp_path / "source.zarr", (32, 4))
    cache = tmp_path / "cache" / "artifact" / "normed.zarr"
    rename = os.rename
    refusals = [_busy(32), _busy(5)]
    waits = []

    def rename_once_free(folder, target):
        if refusals:
            raise refusals.pop(0)
        rename(folder, target)

    monkeypatch.setattr(copy_module.os, "rename", rename_once_free)
    monkeypatch.setattr(copy_module.time, "sleep", waits.append)
    staged = stage_normed_array(str(cache), source)
    np.testing.assert_array_equal(staged[:], source[:])
    assert waits == [0.01, 0.05]
    assert sorted(path.name for path in cache.parent.iterdir()) == ["normed.zarr"]


def test_a_rename_that_windows_keeps_refusing_raises_its_error(tmp_path, monkeypatch):
    import cytearc.storage.copy as copy_module

    source = _normalized_source(tmp_path / "source.zarr", (32, 4))
    cache = tmp_path / "cache" / "artifact" / "normed.zarr"
    attempts = []

    def refuse(folder, target):
        attempts.append(target)
        raise _busy(5)

    monkeypatch.setattr(copy_module.os, "rename", refuse)
    monkeypatch.setattr(copy_module.time, "sleep", lambda seconds: None)
    with pytest.raises(PermissionError) as refused:
        stage_normed_array(str(cache), source)
    assert refused.value.winerror == 5
    # Five tries after the delays and one more, all at the copy's place.
    assert attempts == [str(cache)] * 6
    assert list(cache.parent.iterdir()) == []


def test_a_failed_staging_leaves_nothing_in_the_cache(tmp_path, monkeypatch):
    import cytearc.storage.copy as copy_module

    source = _normalized_source(tmp_path / "source.zarr", (32, 4))
    cache = tmp_path / "cache" / "artifact"

    def fail(*args, **kwargs):
        raise OSError("the store could not be read")

    monkeypatch.setattr(copy_module, "copy_zarr_array", fail)
    with pytest.raises(OSError, match="the store could not be read"):
        stage_normed_array(str(cache / "normed.zarr"), source)
    assert list(cache.iterdir()) == []
    monkeypatch.undo()
    staged = stage_normed_array(str(cache / "normed.zarr"), source)
    np.testing.assert_array_equal(staged[:], source[:])


def test_a_place_that_other_files_hold_raises_the_rename_error_and_keeps_them(
    tmp_path, monkeypatch
):
    import errno

    import cytearc.storage.copy as copy_module

    source = _normalized_source(tmp_path / "source.zarr", (32, 4))
    cache = tmp_path / "cache" / "artifact" / "normed.zarr"
    cache.mkdir(parents=True)
    (cache / "notes.txt").write_text("kept")
    waits = []
    monkeypatch.setattr(copy_module.time, "sleep", waits.append)
    # The folder holds no copy, so the call stages one, whose rename fails at
    # once: only the errors of a file that Windows holds are tried again.
    with pytest.raises(OSError) as refused:
        stage_normed_array(str(cache), source)
    assert refused.value.errno in (errno.ENOTEMPTY, errno.EEXIST)
    assert waits == []
    assert sorted(path.name for path in cache.parent.iterdir()) == ["normed.zarr"]
    assert [path.name for path in cache.iterdir()] == ["notes.txt"]


@pytest.mark.parametrize("left", ["incomplete", "another shape", "no array"])
def test_a_copy_that_an_earlier_release_left_incomplete_is_refused(tmp_path, left):
    source = _normalized_source(tmp_path / "source.zarr", (32, 4))
    cache = tmp_path / "cache" / "artifact" / "normed.zarr"
    # Earlier releases staged in place, so an interrupted staging left its
    # copy there, unfinished.
    if left == "no array":
        zarr.open_group(cache, mode="w", use_consolidated=False)
    else:
        held = _staging_target(cache, (32, 4) if left == "incomplete" else (16, 4))
        if left == "another shape":
            held.attrs["complete"] = True
    before = sorted(str(path) for path in cache.rglob("*"))
    with pytest.raises(
        RuntimeError,
        match=rf"^The local cache folder {re.escape(str(cache))} holds an incomplete copy",
    ):
        stage_normed_array(str(cache), source)
    assert sorted(str(path) for path in cache.rglob("*")) == before
    assert sorted(path.name for path in cache.parent.iterdir()) == ["normed.zarr"]


def test_remote_store_requires_obstore(monkeypatch):
    import builtins

    real_import = builtins.__import__

    def reject_obstore(name, *args, **kwargs):
        if name in {"obstore", "obstore.store"}:
            raise ImportError("missing obstore")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", reject_obstore)
    with pytest.raises(ImportError, match="obstore"):
        make_store("s3://bucket/path")


@pytest.mark.parametrize(
    "resident,producer,result",
    [(0, 0, 0), (40_000, 0, 0), (0, 40_000, 0), (0, 0, 40_000)],
)
def test_dense_writer_reserves_encoding_and_retained_memory_before_production(
    resident, producer, result
):
    from cytearc.storage.sharding import plan_dense_write

    root = zarr.open_group(store=MemoryStore(), mode="w")
    destination = root.create_array(
        "dense", shape=(100, 100), chunks=(10, 100), shards=(100, 100), dtype="f8"
    )
    called = []
    budget = ResourceBudget(100_000, 1)
    with pytest.raises(MemoryError):
        write_dense_in_shard_rows(
            destination,
            lambda start, end: called.append((start, end)),
            resources=budget,
            residentBytes=resident,
            producerBytes=producer,
            resultBytes=result,
        )
    assert called == []
    plan = plan_dense_write(
        destination,
        ResourceBudget(1_000_000, 1),
        1,
        residentBytes=resident,
        producerBytes=producer,
        resultBytes=result,
    )
    assert plan.reservedBytes >= 240_000 + resident + producer + 2 * result
    assert not np.any(destination[:])


def test_a_dense_write_prices_its_producers_read_at_each_concurrency_it_may_run_at():
    from cytearc.storage.sharding import plan_dense_band_writes, plan_dense_write

    root = zarr.open_group(store=MemoryStore(), mode="w")
    destination = root.create_array(
        "dense", shape=(100, 100), chunks=(10, 100), shards=(100, 100), dtype="f8"
    )
    narrow = root.create_array(
        "narrow", shape=(100, 10), chunks=(10, 10), shards=(100, 10), dtype="f8"
    )
    # A band of 80,000 bytes in ten chunks of 8,000: the write holds the band,
    # its encoded chunks and the shard assembled from them, each chunk at most
    # 8,000 + 62 + 1,024 bytes, the shard's index of 1,184 bytes, and a
    # decoded chunk for each of its inner reads.
    writing = 80_000 + 2 * 10 * 9_086 + 1_184
    budget = ResourceBudget(600_000, 1)
    # A producer of 100,000 bytes at every concurrency plans as that number of
    # bytes does: one task beside ten inner reads.
    fixed = plan_dense_write(destination, budget, 1, producerBytes=100_000)
    assert (fixed.ioConcurrency, fixed.reservedBytes) == (
        10,
        100_000 + writing + 10 * 8_000,
    )
    assert (
        plan_dense_write(
            destination, budget, 1, producerBytes=lambda _concurrency: 100_000
        )
        == fixed
    )

    # A producer that reads Zarr in the task holds 100,000 bytes for each read
    # it runs at once. At ten, its read beside the band, 1,080,000 bytes, does
    # not fit; at four, 480,000 bytes beside four inner reads do, as its read
    # takes the place of what the write holds once the read has ended. The
    # plan before priced it at one read and ran ten.
    def growing(concurrency: int) -> int:
        return 100_000 * concurrency

    planned = plan_dense_write(destination, budget, 1, producerBytes=growing)
    assert (planned.ioConcurrency, planned.reservedBytes) == (
        4,
        80_000 + growing(4) + 4 * 8_000,
    )
    roomy = plan_dense_write(
        destination, ResourceBudget(2_000_000, 1), 1, producerBytes=growing
    )
    assert (roomy.ioConcurrency, roomy.reservedBytes) == (
        10,
        80_000 + growing(10) + 10 * 8_000,
    )
    # A plan of several destinations prices it the same way.
    together = plan_dense_band_writes(
        (destination, narrow), budget, 1, producerBytes=growing
    )
    assert (together.ioConcurrency, together.reservedBytes) == (
        planned.ioConcurrency,
        planned.reservedBytes,
    )

    # Of two plans that run as many reads at once, the one with more tasks:
    # two tasks of four reads, 2 x 512,000 bytes, rather than one of eight.
    rows = root.create_array(
        "rows", shape=(200, 100), chunks=(10, 100), shards=(100, 100), dtype="f8"
    )
    shared = plan_dense_write(
        rows, ResourceBudget(1_030_000, 2), 2, producerBytes=growing
    )
    assert (
        shared.ioConcurrency,
        min(shared.computeWorkers, shared.writeWorkers),
        shared.reservedBytes,
    ) == (4, 2, 2 * (80_000 + growing(4) + 4 * 8_000))

    # A budget that holds no task at one read refuses as the number does.
    def needed(producer: Any) -> int:
        with pytest.raises(MemoryError) as refused:
            plan_dense_write(
                destination, ResourceBudget(370_000, 1), 1, producerBytes=producer
            )
        return refused.value.needed_bytes

    assert needed(growing) == needed(100_000) == 100_000 + writing + 8_000


def test_dense_write_plan_from_a_specification_matches_the_created_array():
    from cytearc.storage.layout import row_sharded_array_spec
    from cytearc.storage.sharding import plan_dense_write

    spec = row_sharded_array_spec(
        (1_000, 21),
        np.float32,
        profile="fast_local",
        band_rows=1_000,
        fill_value=0.0,
    )
    destination = create_numeric_array(
        zarr.open_group(store=MemoryStore(), mode="w"),
        "data",
        spec,
    )
    budget = ResourceBudget(1_000_000, 1)

    planned = plan_dense_write(spec, budget, 1, residentBytes=50_000)

    assert planned == plan_dense_write(destination, budget, 1, residentBytes=50_000)
    with pytest.raises(MemoryError):
        plan_dense_write(spec, ResourceBudget(60_000, 1), 1, residentBytes=50_000)


def test_dense_mirror_budget_includes_its_larger_encoding_buffers():
    from cytearc.storage.sharding import plan_dense_write

    root = zarr.open_group(store=MemoryStore(), mode="w")
    primary = root.create_array(
        "primary", shape=(100, 100), chunks=(10, 100), shards=(100, 100), dtype="f4"
    )
    mirror = root.create_array(
        "mirror", shape=(100, 100), chunks=(100, 100), dtype="f8"
    )
    budget = ResourceBudget(1_000_000, 1)
    plain = plan_dense_write(primary, budget, 1)
    mirrored = plan_dense_write(primary, budget, 1, mirror=mirror)
    assert mirrored.reservedBytes > plain.reservedBytes
    calls = []
    with pytest.raises(MemoryError):
        write_dense_in_shard_rows(
            primary,
            lambda start, end: calls.append((start, end)),
            also_write_to=mirror,
            resources=ResourceBudget(plain.reservedBytes, 1),
        )
    assert calls == []
