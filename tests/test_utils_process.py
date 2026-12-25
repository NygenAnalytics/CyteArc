"""Behavioral tests for process helpers."""

import importlib.util
import json
import os
import io
import re
import subprocess
import sys
import textwrap
import threading
import time
from collections.abc import Sequence
from pathlib import Path

import pytest

import cytearc.utils.process as process_module
from cytearc.utils.process import (
    HIGH_WATER,
    NETWORK,
    THREADS,
    TRACE_POINT_LIMIT,
    ProcessReaders,
    ResourceSample,
    process_rss_mb,
    read_process_tree_rss_bytes,
    rss_text,
    sample_process_resources,
    suppress_native_output,
)
from tests.memory_helpers import needs_proc_resident_memory


def _scripted(
    readings: Sequence[ResourceSample | Exception],
    *,
    high_water: Sequence[int] = (),
    rss_unavailable_reason: str | None = None,
) -> ProcessReaders:
    """Readers that return ``readings`` in turn, raising the exceptions among them."""
    pending = iter(readings)
    marks = iter(high_water)

    def sample() -> ResourceSample:
        reading = next(pending)
        if isinstance(reading, Exception):
            raise reading
        return reading

    return ProcessReaders(
        sample=sample,
        high_water_bytes=(lambda: next(marks)) if high_water else None,
        rss_unavailable_reason=rss_unavailable_reason,
        unavailable={} if high_water else {HIGH_WATER: "the test reads no mark"},
    )


def _fake_proc_root(tmp_path: Path, status: bytes) -> Path:
    proc_root = tmp_path / "proc"
    (proc_root / "self").mkdir(parents=True)
    (proc_root / "self" / "status").write_bytes(status)
    return proc_root


def test_process_rss_mb_reads_proc_status(tmp_path, monkeypatch):
    # A process name truncated inside a multibyte character is not UTF-8.
    proc_root = _fake_proc_root(tmp_path, b"Name:\tpy\xe6\x97\nVmRSS:\t2048 kB\n")
    monkeypatch.setattr(process_module, "_PROC_ROOT", proc_root)
    assert process_rss_mb() == pytest.approx(2.0)
    assert rss_text() == "2 MiB"


@pytest.mark.parametrize("status", [None, b"Name:\tpython\nVmSize:\t2048 kB\n"])
def test_process_rss_mb_is_none_without_proc_vmrss(tmp_path, monkeypatch, status):
    # macOS and Windows have no /proc. CyteArc reports nothing rather than the
    # peak resident size from getrusage, which macOS reports in bytes.
    proc_root = (
        tmp_path / "missing" if status is None else _fake_proc_root(tmp_path, status)
    )
    monkeypatch.setattr(process_module, "_PROC_ROOT", proc_root)
    assert process_rss_mb() is None
    assert rss_text() == "n/a"


@needs_proc_resident_memory
def test_process_rss_mb_reports_current_resident_memory_on_linux():
    rss = process_rss_mb()
    assert rss is not None and rss > 0
    amount, unit = rss_text().split(" ")
    assert unit == "MiB" and int(amount) > 0


def test_rna_feature_stats_log_rss_without_proc(tmp_path, monkeypatch):
    import numpy as np

    from cytearc.assay import RNAassay
    from cytearc.metadata import MetaData
    from cytearc.utils.logging import logger
    from tests.test_counts_t import _memory_root, _write_small_assay

    root = _memory_root()
    values = np.array([[4, 0, 1], [3, 2, 1], [0, 5, 1]], dtype=np.uint32)
    _write_small_assay(root, workspace=None, values=values)
    cells = MetaData(root["cellData"])
    cells.insert("RNA_nCounts", values.sum(axis=1).astype(np.float64), overwrite=True)
    assay = RNAassay(root, "RNA", cells, workspace=None, nthreads=1)
    assay.sf = 1000
    monkeypatch.setattr(process_module, "_PROC_ROOT", tmp_path / "missing")
    messages: list[str] = []
    sink = logger.add(lambda message: messages.append(message), level="DEBUG")
    try:
        assay._streaming_feature_stats(np.arange(3), np.arange(3))
    finally:
        logger.remove(sink)

    bands = [message for message in messages if "feature stats band" in message]
    # The three cells and three features are one stored chunk, read as one band.
    assert len(bands) == 1, bands
    assert re.search(
        r"\(RNA\) feature stats band 0:3 cells 0:3: "
        r"read \d+\.\ds compute \d+\.\ds rss n/a$",
        bands[0].rstrip(),
    ), bands


def test_sampler_without_proc_samples_cpu_and_names_what_it_cannot_read(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(process_module, "_PROC_ROOT", tmp_path / "missing")
    started: list[str] = []
    real_start = threading.Thread.start

    def recording_start(thread: threading.Thread) -> None:
        started.append(thread.name)
        real_start(thread)

    monkeypatch.setattr(threading.Thread, "start", recording_start)
    with sample_process_resources(interval_seconds=0.01) as measurement:
        burned = time.process_time() + 0.05
        while time.process_time() < burned:
            pass
        during = measurement()
    final = measurement()

    # The thread samples CPU time even where nothing else can be read.
    assert "cytearc-resource-sampler" in started
    for observed in (during, final):
        assert (observed.baseline_bytes, observed.peak_bytes) == (None, None)
        assert observed.incremental_peak_bytes is None
        assert (observed.sample_count, observed.sampling_error_count) == (0, 0)
        assert observed.sample_interval_seconds == 0.01
        assert observed.unavailable_reason == (
            "process-tree RSS requires the Linux /proc filesystem"
        )
        assert observed.unavailable[THREADS] == (
            "OS thread counts require the Linux /proc filesystem"
        )
        assert observed.unavailable[NETWORK] == (
            "network counters require the Linux /proc filesystem"
        )
        assert observed.threads_peak is None
        assert (observed.network_rx_bytes, observed.network_tx_bytes) == (None, None)
        trace = observed.trace
        assert (trace.rss_bytes, trace.threads) == (None, None)
        assert (trace.network_rx_bytes, trace.network_tx_bytes) == (None, None)
    # Where the process clock counts 10 ms ticks, the burn can span exactly
    # 0.05 s, and the difference of two readings rounds just below it: to
    # 0.04999999999999982 early in a run, or 0.04999999999995 once the worker's
    # CPU time and its ended children's reach hundreds of seconds.
    assert final.cpu_seconds >= 0.05 - 1e-9
    assert len(final.trace.seconds) >= 2
    assert final.trace.cpu_seconds[-1] == round(final.cpu_seconds, 3)


def test_sampler_reads_the_patched_proc_root(tmp_path, monkeypatch):
    proc_root = _fake_proc_root(tmp_path, b"PPid:\t1\nVmRSS:\t4 kB\n")
    pid_status = proc_root / str(os.getpid()) / "status"
    pid_status.parent.mkdir()
    pid_status.write_bytes(b"PPid:\t1\nVmRSS:\t8 kB\n")
    monkeypatch.setattr(process_module, "_PROC_ROOT", proc_root)

    with sample_process_resources(interval_seconds=3600.0) as measurement:
        pass

    final = measurement()
    assert (final.baseline_bytes, final.peak_bytes) == (8 * 1024, 8 * 1024)
    assert (final.sample_count, final.sampling_error_count) == (2, 0)
    assert final.unavailable_reason is None
    assert final.trace.rss_bytes == (8 * 1024, 8 * 1024)
    # The fake status names no thread count, and the fake root no network file.
    assert final.unavailable[THREADS] == "the /proc status file reports no thread count"
    assert final.unavailable[NETWORK] == (
        f"{proc_root / str(os.getpid()) / 'net' / 'dev'} cannot be read as network "
        "counters"
    )


def test_process_tree_rss_sums_only_root_and_descendants(tmp_path: Path) -> None:
    proc_root = tmp_path / "proc"
    statuses = {
        100: "PPid:\t1\nVmRSS:\t10 kB\n",
        101: "PPid:\t100\nVmRSS:\t20 kB\n",
        102: "PPid:\t101\nVmRSS:\t30 kB\n",
        200: "PPid:\t1\nVmRSS:\t999 kB\n",
    }
    for pid, contents in statuses.items():
        directory = proc_root / str(pid)
        directory.mkdir(parents=True)
        (directory / "status").write_text(contents)

    assert read_process_tree_rss_bytes(100, proc_root=proc_root) == 60 * 1024


def _write_proc_tree(
    proc_root: Path,
    processes: dict[int, tuple[int, str | None, dict[int, list[int]]]],
) -> None:
    """Write status and per-thread children files of fake processes.

    Each process maps to its parent, its VmRSS line (None for a process, such
    as a zombie, that reports none), and the children of each of its threads.
    """
    for pid, (parent, rss, threads) in processes.items():
        directory = proc_root / str(pid)
        (directory / "task").mkdir(parents=True)
        status = f"Name:\tp{pid}\nPPid:\t{parent}\n" + ("" if rss is None else rss)
        (directory / "status").write_text(status)
        for tid, children in threads.items():
            (directory / "task" / str(tid)).mkdir()
            listed = "".join(f"{child} " for child in children)
            (directory / "task" / str(tid) / "children").write_text(listed)


_PROC_TREES = {
    "chain": {
        100: (1, "VmRSS:\t10 kB\n", {100: [101]}),
        101: (100, "VmRSS:\t20 kB\n", {101: [102]}),
        102: (101, "VmRSS:\t30 kB\n", {102: []}),
        200: (1, "VmRSS:\t999 kB\n", {200: [201]}),
        201: (200, "VmRSS:\t5 kB\n", {201: []}),
    },
    # Children forked by different threads are listed by those threads.
    "threads": {
        100: (1, "VmRSS:\t1 mB\n", {100: [101], 105: [102, 103], 106: []}),
        101: (100, "VmRSS:\t2 kB\n", {101: []}),
        102: (100, "VmRSS:\t3 kB\n", {102: [104]}),
        103: (100, None, {103: []}),
        104: (102, "VmRSS:\t4 kB\n", {104: []}),
        300: (1, "VmRSS:\t7 kB\n", {300: []}),
    },
    "leaf_root": {
        100: (1, "VmRSS:\t6 kB\n", {100: []}),
        101: (1, "VmRSS:\t9 kB\n", {101: []}),
    },
    "no_measurement": {
        100: (1, None, {100: [101]}),
        101: (100, None, {101: []}),
    },
    # gVisor, which runs Modal's containers, lists every thread of a child
    # process among the children, and each thread's status reports its whole
    # process: threads 102 and 103 belong to process 101, thread 103 started
    # process 110, and thread 111 belongs to it.
    "sandbox_threads": {
        100: (
            1,
            "Tgid:\t100\nVmRSS:\t10 kB\nThreads:\t2\n",
            {100: [101, 102, 103], 104: []},
        ),
        **{
            pid: (
                100,
                "Tgid:\t101\nVmRSS:\t20 kB\nThreads:\t3\n",
                {101: [], 102: [], 103: [110, 111]},
            )
            for pid in (101, 102, 103)
        },
        **{
            pid: (101, "Tgid:\t110\nVmRSS:\t30 kB\nThreads:\t2\n", {110: [], 111: []})
            for pid in (110, 111)
        },
        200: (1, "Tgid:\t200\nVmRSS:\t999 kB\nThreads:\t1\n", {200: []}),
    },
}


@pytest.mark.parametrize("name", sorted(_PROC_TREES))
def test_process_tree_walk_finds_what_the_parent_scan_finds(
    tmp_path: Path, name: str
) -> None:
    proc_root = tmp_path / "proc"
    _write_proc_tree(proc_root, _PROC_TREES[name])

    walked = read_process_tree_rss_bytes(100, proc_root=proc_root)
    scanned = read_process_tree_rss_bytes(
        100,
        proc_root=proc_root,
        list_pids=process_module._default_list_pids,
    )
    assert walked == scanned
    assert process_module._tree_pids_by_children(proc_root, 100) == (
        process_module._tree_pids_by_scan(
            proc_root,
            100,
            {},
            process_module._default_list_pids,
            process_module._default_read_text,
        )
    )


def test_process_tree_walk_reads_only_the_tree(tmp_path: Path, monkeypatch) -> None:
    proc_root = tmp_path / "proc"
    _write_proc_tree(proc_root, _PROC_TREES["threads"])
    read: list[str] = []

    def read_text(path: Path) -> str:
        read.append(path.parent.name)
        return path.read_text()

    def no_listing(_root: Path) -> list[int]:
        raise AssertionError("the walk must not list every process")

    monkeypatch.setattr(process_module, "_default_list_pids", no_listing)
    total = read_process_tree_rss_bytes(100, proc_root=proc_root, read_text=read_text)

    assert total == 1024**2 + (2 + 3 + 4) * 1024
    assert sorted(read) == ["100", "101", "102", "103", "104"]


def test_process_tree_counts_each_process_once_when_its_threads_are_listed(
    tmp_path: Path, monkeypatch
) -> None:
    proc_root = tmp_path / "proc"
    _write_proc_tree(proc_root, _PROC_TREES["sandbox_threads"])
    listed_by: list[str] = []
    read_bytes = process_module._read_bytes

    def recording_read_bytes(path: Path) -> bytes:
        if path.name == "children":
            listed_by.append(path.parents[2].name)
        return read_bytes(path)

    monkeypatch.setattr(process_module, "_read_bytes", recording_read_bytes)
    walked = process_module._read_process_tree(100, proc_root=proc_root)
    children_files = set(listed_by)
    scanned = process_module._read_process_tree(
        100, proc_root=proc_root, list_pids=process_module._default_list_pids
    )

    # The root and processes 101 and 110 count once each, 10 + 20 + 30 kB and
    # 2 + 3 + 2 threads; adding every listed thread would give 130 kB and 15.
    assert walked == scanned
    assert walked is not None
    assert (walked.rss_bytes, walked.threads) == (60 * 1024, 7)
    assert process_module._tree_pids_by_children(proc_root, 100) == {100, 101, 110}
    # The walk reads the children files of processes only, so its cost
    # follows the processes rather than each thread's copy of the listing.
    assert children_files == {"100", "101", "110"}


def test_process_tree_reaches_a_process_through_a_listed_thread_alone(
    tmp_path: Path,
) -> None:
    proc_root = tmp_path / "proc"
    tree = dict(_PROC_TREES["sandbox_threads"])
    # The root's children file names only thread 103 of process 101.
    tree[100] = (1, "Tgid:\t100\nVmRSS:\t10 kB\nThreads:\t2\n", {100: [103]})
    _write_proc_tree(proc_root, tree)

    assert process_module._tree_pids_by_children(proc_root, 100) == {100, 101, 110}
    assert read_process_tree_rss_bytes(100, proc_root=proc_root) == 60 * 1024


def test_process_tree_walk_ends_when_listed_threads_name_the_root_or_each_other(
    tmp_path: Path,
) -> None:
    proc_root = tmp_path / "proc"
    _write_proc_tree(
        proc_root,
        {
            # The root's own thread 104 is listed among its children, and IDs
            # 101 and 102 each name the other as their process.
            100: (1, "Tgid:\t100\nVmRSS:\t10 kB\n", {100: [104, 101, 102]}),
            104: (1, "Tgid:\t100\nVmRSS:\t10 kB\n", {100: [], 104: []}),
            101: (100, "Tgid:\t102\nVmRSS:\t20 kB\n", {101: []}),
            102: (100, "Tgid:\t101\nVmRSS:\t30 kB\n", {102: []}),
        },
    )

    assert process_module._tree_pids_by_children(proc_root, 100) == {100}
    assert read_process_tree_rss_bytes(100, proc_root=proc_root) == 10 * 1024
    assert (
        read_process_tree_rss_bytes(
            100, proc_root=proc_root, list_pids=process_module._default_list_pids
        )
        == 10 * 1024
    )


def test_process_tree_counts_each_descendant_cpu_time_once(
    tmp_path: Path, monkeypatch
) -> None:
    proc_root = tmp_path / "proc"
    _write_proc_tree(proc_root, _PROC_TREES["sandbox_threads"])
    # A thread's stat file, like its status, reports its whole process.
    for pid, ticks in {101: 300, 102: 300, 103: 300, 110: 50, 111: 50}.items():
        stat = f"{pid} (p) S 1 1 1 0 -1 0 0 0 0 0 {ticks} 0 0 0 20 0"
        (proc_root / str(pid) / "stat").write_text(stat)
    monkeypatch.setattr(process_module, "_clock_ticks_per_second", lambda: 100)

    reading = process_module._read_process_tree(
        100, proc_root=proc_root, descendant_cpu=True
    )

    # 3.5 s for processes 101 and 110; adding each listed thread would give 10 s.
    assert reading is not None
    assert reading.descendant_cpu_seconds == pytest.approx((300 + 50) / 100)


def test_sampler_counts_a_child_once_when_its_threads_are_listed(
    tmp_path: Path, monkeypatch
) -> None:
    root = os.getpid()
    child, thread = root + 1, root + 2
    child_status = f"Tgid:\t{child}\nVmRSS:\t40 kB\nThreads:\t2\n"
    proc_root = tmp_path / "proc"
    _write_proc_tree(
        proc_root,
        {
            root: (
                1,
                f"Tgid:\t{root}\nVmRSS:\t8 kB\nThreads:\t2\n",
                {root: [child, thread]},
            ),
            child: (root, child_status, {child: [], thread: []}),
            thread: (root, child_status, {child: [], thread: []}),
        },
    )
    monkeypatch.setattr(process_module, "_PROC_ROOT", proc_root)
    monkeypatch.setattr(process_module, "_has_child_processes", lambda: True)

    with sample_process_resources(interval_seconds=3600.0) as measurement:
        pass

    # What a pipeline run's report records: 8 + 40 kB and 2 + 2 threads, where
    # counting the listed thread as a process would give 88 kB and 6 threads.
    final = measurement()
    assert final.peak_bytes == 48 * 1024
    assert final.threads_peak == 4


def test_process_tree_walk_skips_processes_and_threads_that_exited(
    tmp_path: Path,
) -> None:
    proc_root = tmp_path / "proc"
    _write_proc_tree(
        proc_root,
        {
            100: (1, "VmRSS:\t10 kB\n", {100: [101, 102, 100]}),
            101: (100, "VmRSS:\t20 kB\n", {101: []}),
        },
    )
    # A thread that exited after the listing leaves no directory to read.
    (proc_root / "100" / "task" / "107").write_text("")
    # A children file that cannot be read as text is passed over.
    (proc_root / "101" / "task" / "108" / "children").mkdir(parents=True)

    # Process 102 exited: it has no status and no threads, and the root's own
    # PID among its children does not loop.
    assert read_process_tree_rss_bytes(100, proc_root=proc_root) == 30 * 1024
    assert process_module._tree_pids_by_children(proc_root, 100) == {100, 101, 102}


def test_process_tree_rss_is_unavailable_when_processes_cannot_be_listed(
    tmp_path: Path,
) -> None:
    proc_root = tmp_path / "proc"
    _write_proc_tree(proc_root, _PROC_TREES["leaf_root"])

    def listing(_root: Path) -> list[int]:
        raise PermissionError("no /proc listing")

    # The root's status can be read, so only the failed listing leaves the
    # tree unmeasured.
    assert (
        read_process_tree_rss_bytes(
            100, proc_root=proc_root, list_pids=process_module._default_list_pids
        )
        == 6 * 1024
    )
    assert (
        read_process_tree_rss_bytes(100, proc_root=proc_root, list_pids=listing) is None
    )


def test_process_tree_falls_back_to_the_parent_scan_without_children_files(
    tmp_path: Path,
) -> None:
    proc_root = tmp_path / "proc"
    _write_proc_tree(proc_root, _PROC_TREES["chain"])
    # A kernel without CONFIG_PROC_CHILDREN lists threads without the file.
    (proc_root / "100" / "task" / "100" / "children").unlink()

    assert process_module._tree_pids_by_children(proc_root, 100) is None
    assert read_process_tree_rss_bytes(100, proc_root=proc_root) == 60 * 1024


@pytest.mark.parametrize("listed", [b"101 x ", b"\xff101 "], ids=["text", "binary"])
def test_process_tree_falls_back_to_the_parent_scan_for_unreadable_lists(
    tmp_path: Path, listed: bytes
) -> None:
    proc_root = tmp_path / "proc"
    _write_proc_tree(proc_root, _PROC_TREES["chain"])
    (proc_root / "100" / "task" / "100" / "children").write_bytes(listed)

    assert process_module._tree_pids_by_children(proc_root, 100) is None
    assert read_process_tree_rss_bytes(100, proc_root=proc_root) == 60 * 1024


@pytest.mark.skipif(sys.platform != "linux", reason="Linux lists children in /proc")
def test_process_tree_walk_matches_the_parent_scan_on_this_host() -> None:
    import subprocess

    code = (
        "import subprocess, sys, time\n"
        "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
        "print(child.pid, flush=True)\n"
        "time.sleep(60)\n"
    )
    processes = [
        subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE),
        subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"]),
    ]
    try:
        assert processes[0].stdout is not None
        grandchild = int(processes[0].stdout.readline())
        proc_root = Path("/proc")
        walked = process_module._tree_pids_by_children(proc_root, os.getpid())
        scanned = process_module._tree_pids_by_scan(
            proc_root,
            os.getpid(),
            {},
            process_module._default_list_pids,
            process_module._default_read_text,
        )
        assert walked is not None
        assert {os.getpid(), grandchild, *(p.pid for p in processes)} <= walked
        assert walked == scanned
    finally:
        for process in processes:
            process.kill()
            process.wait()


def test_process_tree_rss_skips_malformed_status_lines() -> None:
    statuses = {
        100: "Name:\tpython\nno separator here\nPPid:\t1\nVmRSS:\t10 kB\n",
        # A parent that is not a number and an unreadable amount are ignored.
        101: "PPid:\tnot-a-pid\nVmRSS:\tlots kB\n",
        102: "PPid:\t100\nVmRSS:\t2 mB\nVmRSS:\n",
        103: "PPid:\t100\nVmRSS:\t5 pages\n",
    }

    def read_text(path: Path) -> str:
        return statuses[int(path.parent.name)]

    total = read_process_tree_rss_bytes(
        100, read_text=read_text, list_pids=lambda _root: list(statuses)
    )
    # 10 kB of the root and 2 MiB of its child; 103 reports no known unit.
    assert total == 10 * 1024 + 2 * 1024**2
    assert (
        read_process_tree_rss_bytes(
            101, read_text=read_text, list_pids=lambda _root: list(statuses)
        )
        is None
    )


def test_process_tree_rss_survives_cycles_and_unreadable_roots() -> None:
    # Each process names the other as its parent, as a recycled PID can.
    statuses = {
        100: "PPid:\t101\nVmRSS:\t1 kB\n",
        101: "PPid:\t100\nVmRSS:\t2 kB\n",
    }

    def read_text(path: Path) -> str:
        pid = int(path.parent.name)
        if pid not in statuses:
            raise OSError("process exited")
        return statuses[pid]

    def listing(_root: Path) -> list[int]:
        return [100, 101]

    assert (
        read_process_tree_rss_bytes(100, read_text=read_text, list_pids=listing)
        == 3 * 1024
    )
    # A root that exited has no record, so nothing is measured.
    assert (
        read_process_tree_rss_bytes(555, read_text=read_text, list_pids=listing) is None
    )
    for invalid in (0, -4, True, "100"):
        assert (
            read_process_tree_rss_bytes(invalid, read_text=read_text, list_pids=listing)  # type: ignore[arg-type]
            is None
        )


def test_sampler_reports_unavailable_rss_when_no_reading_holds_it() -> None:
    # The sampling interval outlasts the test, so exactly the first and the
    # closing samples are taken.
    readers = _scripted([ResourceSample(1.0), ResourceSample(1.5)])
    with sample_process_resources(
        interval_seconds=3600.0, readers=readers
    ) as measurement:
        observed = measurement()

    assert observed.baseline_bytes is None
    assert observed.peak_bytes is None
    assert observed.incremental_peak_bytes is None
    assert observed.sample_count == observed.sampling_error_count == 1
    assert observed.sample_interval_seconds == 3600.0
    assert observed.unavailable_reason == "process-tree RSS is unavailable"
    final = measurement()
    assert final.sample_count == final.sampling_error_count == 2
    assert final.trace.rss_bytes == (None, None)


def test_sampler_preserves_baseline_and_sampled_peak() -> None:
    readers = _scripted(
        [ResourceSample(1.0, rss_bytes=100), ResourceSample(2.0, rss_bytes=140)]
    )
    with sample_process_resources(
        interval_seconds=3600.0, readers=readers
    ) as measurement:
        first = measurement()
        assert first.baseline_bytes == 100
        assert first.peak_bytes == 100

    final = measurement()
    assert final.baseline_bytes == 100
    assert final.peak_bytes == 140
    assert final.incremental_peak_bytes == 40
    assert (final.sample_count, final.sampling_error_count) == (2, 0)
    assert final.unavailable_reason is None


@pytest.mark.parametrize("bad_reading", [None, -1, True])
def test_sampler_counts_invalid_rss_readings(bad_reading) -> None:
    readers = _scripted(
        [ResourceSample(1.0, rss_bytes=bad_reading), ResourceSample(2.0, rss_bytes=300)]
    )
    with sample_process_resources(
        interval_seconds=3600.0, readers=readers
    ) as measurement:
        pass

    final = measurement()
    # The invalid first reading leaves the baseline to the next valid one.
    assert (final.sample_count, final.sampling_error_count) == (2, 1)
    assert (final.baseline_bytes, final.peak_bytes) == (300, 300)
    assert final.incremental_peak_bytes == 0
    assert final.trace.rss_bytes == (None, 300)


def test_sampler_counts_a_reading_that_raises_and_keeps_the_others() -> None:
    readers = _scripted(
        [ResourceSample(1.0, rss_bytes=300), RuntimeError("proc unavailable")]
    )
    with sample_process_resources(
        interval_seconds=3600.0, readers=readers
    ) as measurement:
        pass

    final = measurement()
    assert (final.sample_count, final.sampling_error_count) == (2, 1)
    assert (final.baseline_bytes, final.peak_bytes) == (300, 300)
    # The failed closing sample adds no point.
    assert (final.trace.seconds, final.cpu_seconds) == ((0.0,), 0.0)


def test_sampler_raises_when_the_reading_that_opens_it_fails() -> None:
    readers = _scripted([RuntimeError("no process clock")])
    with pytest.raises(RuntimeError, match="^no process clock$"):
        with sample_process_resources(readers=readers):
            pass


@pytest.mark.parametrize("interval", [0.0, -1.0])
def test_sampler_requires_a_positive_interval(interval) -> None:
    with pytest.raises(ValueError, match="interval_seconds must be positive"):
        with sample_process_resources(interval_seconds=interval):
            pass


def test_sampler_counts_cpu_threads_network_and_high_water_between_its_readings() -> (
    None
):
    readers = _scripted(
        [
            ResourceSample(10.0, 100, 4, network_rx_bytes=1_000, network_tx_bytes=50),
            ResourceSample(12.5, 140, 9, network_rx_bytes=4_000, network_tx_bytes=80),
        ],
        high_water=(1_000, 5_000),
    )
    with sample_process_resources(
        interval_seconds=3600.0, readers=readers
    ) as measurement:
        pass

    final = measurement()
    assert final.cpu_seconds == 2.5
    assert final.threads_peak == 9
    assert (final.network_rx_bytes, final.network_tx_bytes) == (3_000, 30)
    assert (final.high_water_start_bytes, final.high_water_end_bytes) == (1_000, 5_000)
    assert final.unavailable == {}
    trace = final.trace
    assert trace.cpu_seconds == (0.0, 2.5)
    assert (trace.rss_bytes, trace.threads) == ((100, 140), (4, 9))
    assert (trace.network_rx_bytes, trace.network_tx_bytes) == ((0, 3_000), (0, 30))


def test_a_peak_mark_that_raises_leaves_the_window_without_one() -> None:
    def failing_mark() -> int:
        raise OSError("getrusage failed")

    readers = ProcessReaders(
        sample=lambda: ResourceSample(1.0, threads=2),
        high_water_bytes=failing_mark,
        rss_unavailable_reason="the test reads no RSS",
        unavailable={NETWORK: "the test reads no network counters"},
    )
    with sample_process_resources(
        interval_seconds=3600.0, readers=readers
    ) as measurement:
        during = measurement()

    final = measurement()
    for observed in (during, final):
        assert observed.unavailable == {
            NETWORK: "the test reads no network counters",
            HIGH_WATER: "getrusage could not read the peak RSS",
        }
        assert observed.high_water_start_bytes is None
        assert observed.high_water_end_bytes is None
        assert observed.threads_peak == 2


def test_a_window_without_a_recorded_sample_has_nothing_to_measure() -> None:
    window = process_module._ResourceWindow(
        ProcessReaders(sample=lambda: ResourceSample(0.0)), 0.1
    )
    with pytest.raises(RuntimeError, match="^A resource window holds no sample yet$"):
        window.measurement()
    # A reading that raised counts as a failed RSS sample but adds no point.
    window.record(None, 0.0)
    with pytest.raises(RuntimeError, match="^A resource window holds no sample yet$"):
        window.measurement()
    window.record(ResourceSample(2.0, rss_bytes=50), 0.3)

    final = window.measurement()
    assert (final.sample_count, final.sampling_error_count) == (2, 1)
    assert (final.trace.seconds, final.trace.rss_bytes) == ((0.0,), (50,))


def test_a_platform_without_getrusage_samples_cpu_and_names_the_missing_peak(
    tmp_path, monkeypatch
):
    # Windows has neither /proc nor the resource module.
    monkeypatch.setattr(process_module, "_PROC_ROOT", tmp_path / "missing")
    monkeypatch.setitem(sys.modules, "resource", None)
    monkeypatch.setattr(process_module.time, "process_time", lambda: 5.0)
    reason = "the peak RSS requires getrusage, which this platform does not provide"

    readers = process_module.default_process_readers()

    assert readers.high_water_bytes is None
    assert readers.unavailable[HIGH_WATER] == reason
    # Children that ended add no CPU time where nothing counts them.
    assert readers.sample() == ResourceSample(5.0)
    with sample_process_resources(interval_seconds=3600.0) as measurement:
        pass
    final = measurement()
    assert final.unavailable[HIGH_WATER] == reason
    assert (final.high_water_start_bytes, final.high_water_end_bytes) == (None, None)
    assert final.cpu_seconds == 0.0
    assert final.trace.cpu_seconds == (0.0, 0.0)


@pytest.mark.parametrize("waitid", ["missing", "failing", "no children"])
def test_a_sampler_that_cannot_rule_out_children_walks_the_process_tree(
    tmp_path, monkeypatch, waitid
):
    pid = os.getpid()
    child = pid + 1
    proc_root = tmp_path / "proc"
    _write_proc_tree(
        proc_root,
        {
            pid: (1, "Threads:\t3\nVmRSS:\t8 kB\n", {pid: [child]}),
            child: (pid, "Threads:\t1\nVmRSS:\t4 kB\n", {child: []}),
        },
    )
    ticks = process_module._clock_ticks_per_second()
    # The child's user and system ticks, and those of the children it waited
    # for: three seconds of CPU time.
    (proc_root / str(child) / "stat").write_text(
        f"{child} (child) S {pid} 0 0 0 -1 0 0 0 0 0 {ticks} {ticks} {ticks} 0 20 0"
    )
    monkeypatch.setattr(process_module, "_PROC_ROOT", proc_root)
    monkeypatch.setitem(sys.modules, "resource", None)
    monkeypatch.setattr(process_module.time, "process_time", lambda: 5.0)
    if waitid == "missing":
        # Windows has no os.waitid.
        monkeypatch.delattr(os, "waitid")
    else:
        error = ChildProcessError if waitid == "no children" else PermissionError

        def refuse(*_args: object) -> None:
            raise error("waitid")

        monkeypatch.setattr(os, "waitid", refuse)

    sample = process_module.default_process_readers().sample()

    if waitid == "no children":
        # The process's own status holds the tree's RSS and threads.
        assert sample == ResourceSample(5.0, 8 * 1024, 3)
    else:
        assert sample == ResourceSample(8.0, 12 * 1024, 4)


def test_default_readers_take_network_counters_from_a_readable_proc_file(
    tmp_path, monkeypatch
):
    pid = os.getpid()
    proc_root = tmp_path / "proc"
    _write_proc_tree(proc_root, {pid: (1, "Threads:\t3\nVmRSS:\t8 kB\n", {pid: []})})
    (proc_root / str(pid) / "net").mkdir()
    (proc_root / str(pid) / "net" / "dev").write_text(
        "Inter-|   Receive                                                |  "
        "Transmit\n face |bytes    packets errs drop fifo frame compressed "
        "multicast|bytes    packets errs drop fifo colls carrier compressed\n"
        "    lo: 50 1 0 0 0 0 0 0 50 1 0 0 0 0 0 0\n"
        "  eth0: 700 2 0 0 0 0 0 0 90 3 0 0 0 0 0 0\n"
    )
    monkeypatch.setattr(process_module, "_PROC_ROOT", proc_root)
    monkeypatch.setitem(sys.modules, "resource", None)
    monkeypatch.setattr(process_module.time, "process_time", lambda: 5.0)

    def no_children(*_args: object) -> None:
        raise ChildProcessError("waitid")

    monkeypatch.setattr(os, "waitid", no_children)

    readers = process_module.default_process_readers()

    # Threads and network counters are read; only the peak RSS, which needs
    # getrusage, is unavailable.
    assert set(readers.unavailable) == {HIGH_WATER}
    # Loopback is left out of the network bytes.
    assert readers.sample() == ResourceSample(5.0, 8 * 1024, 3, 700, 90)


def test_network_counters_that_fall_leave_the_window_without_network_bytes() -> None:
    readers = _scripted(
        [
            ResourceSample(1.0, 10, 2, network_rx_bytes=500, network_tx_bytes=5),
            ResourceSample(2.0, 10, 2, network_rx_bytes=100, network_tx_bytes=9),
        ]
    )
    with sample_process_resources(
        interval_seconds=3600.0, readers=readers
    ) as measurement:
        pass

    final = measurement()
    assert (final.network_rx_bytes, final.network_tx_bytes) == (None, None)
    assert final.unavailable[NETWORK] == (
        "the network counters decreased during the window, as when an interface "
        "goes away"
    )
    assert (final.trace.network_rx_bytes, final.trace.network_tx_bytes) == (None, None)


# The samples that a trace of 200 keeps under the rule that a full trace keeps
# its first point and the second point of each later pair: the oldest samples
# end up 32 apart and the newest one apart. After 97 samples the same rule
# keeps 0, 4, ..., 64 and 66, 68, ..., 96.
_KEPT_OF_200 = (
    (0, 32, 64, 80, 96, 104, 112, 120, 128)
    + tuple(range(132, 160, 4))
    + tuple(range(160, 192, 2))
    + tuple(range(192, 200))
)


def test_a_trace_of_200_samples_keeps_real_samples_with_exact_counts_and_maxima() -> (
    None
):
    rss = [(sample * 37) % 101 for sample in range(200)]
    threads = [1 + (sample * 13) % 17 for sample in range(200)]
    readers = ProcessReaders(sample=lambda: ResourceSample(0.0))
    window = process_module._ResourceWindow(readers, 0.1)
    for sample in range(200):
        window.record(
            ResourceSample(
                cpu_seconds=100 + 0.25 * sample,
                rss_bytes=rss[sample],
                threads=threads[sample],
                network_rx_bytes=10**6 + 1_000 * sample,
                network_tx_bytes=7 * sample,
            ),
            0.1 * sample,
        )
    window.close(None)
    final = window.measurement()
    trace = final.trace

    assert len(_KEPT_OF_200) == 40 <= TRACE_POINT_LIMIT
    assert trace.seconds == tuple(round(0.1 * sample, 3) for sample in _KEPT_OF_200)
    assert trace.cpu_seconds == tuple(0.25 * sample for sample in _KEPT_OF_200)
    assert trace.network_rx_bytes == tuple(1_000 * sample for sample in _KEPT_OF_200)
    assert trace.network_tx_bytes == tuple(7 * sample for sample in _KEPT_OF_200)
    # Each point holds the largest RSS and thread count since the one before.
    spans = list(zip((-1, *_KEPT_OF_200), _KEPT_OF_200))
    assert trace.rss_bytes == tuple(max(rss[a + 1 : b + 1]) for a, b in spans)
    assert trace.threads == tuple(max(threads[a + 1 : b + 1]) for a, b in spans)
    assert (final.cpu_seconds, final.network_rx_bytes) == (0.25 * 199, 199_000)
    assert (final.peak_bytes, final.threads_peak) == (max(rss), max(threads))


def test_a_trace_of_97_samples_keeps_the_hand_derived_samples() -> None:
    window = process_module._ResourceWindow(
        ProcessReaders(sample=lambda: ResourceSample(0.0)), 0.1
    )
    for sample in range(97):
        window.record(ResourceSample(cpu_seconds=float(sample)), 0.1 * sample)
    window.close(None)

    kept = window.measurement().trace.cpu_seconds
    assert kept == tuple(map(float, (*range(0, 65, 4), *range(66, 97, 2))))


def test_a_sample_after_the_window_closed_is_left_out_and_times_never_fall() -> None:
    window = process_module._ResourceWindow(
        ProcessReaders(sample=lambda: ResourceSample(0.0)), 0.1
    )
    window.record(ResourceSample(1.0, threads=2), 0.0)
    window.record(ResourceSample(2.0, threads=3), 0.5)
    # Timed by another thread before the previous sample was recorded.
    window.record(ResourceSample(3.0, threads=4), 0.4)
    window.close(None)
    # From a sampling thread that outlived its join.
    window.record(ResourceSample(9.0, threads=50), 0.9)

    final = window.measurement()
    assert final.trace.seconds == (0.0, 0.5, 0.5)
    assert (final.cpu_seconds, final.threads_peak) == (2.0, 4)


def test_a_delayed_sample_leaves_one_long_interval_and_exact_totals() -> None:
    calls: list[int] = []

    def sample() -> ResourceSample:
        call = len(calls)
        calls.append(call)
        if call == 2:
            # As when a call that holds the GIL keeps the sampler waiting.
            time.sleep(0.4)
        return ResourceSample(
            float(call), threads=3, network_rx_bytes=10 * call, network_tx_bytes=call
        )

    readers = ProcessReaders(
        sample=sample,
        rss_unavailable_reason="the test reads no RSS",
        unavailable={HIGH_WATER: "the test reads no mark"},
    )
    with sample_process_resources(
        interval_seconds=0.01, readers=readers
    ) as measurement:
        deadline = time.monotonic() + 30
        while len(calls) < 6 and time.monotonic() < deadline:
            time.sleep(0.01)

    final = measurement()
    last = len(calls) - 1
    intervals = [b - a for a, b in zip(final.trace.seconds, final.trace.seconds[1:])]
    assert max(intervals) >= 0.4
    assert (final.cpu_seconds, final.network_rx_bytes) == (float(last), 10 * last)
    assert final.trace.cpu_seconds[-1] == float(last)


def test_proc_files_parse_into_threads_cpu_ticks_and_network_bytes() -> None:
    status = "Name:\tpython\nPPid:\t1\nThreads:\t12\nVmRSS:\t2048 kB\n"
    assert process_module._parse_proc_status(status) == (1, 2 * 1024**2, 12, None)
    # Tgid names the process that a thread belongs to; no process has ID 0.
    assert (
        process_module._parse_proc_status(f"Tgid:\t40\n{status}").thread_group_id == 40
    )
    for tgid in ("0", "-3", "x"):
        parsed = process_module._parse_proc_status(f"Tgid:\t{tgid}\n{status}")
        assert parsed.thread_group_id is None
    # The command name may hold spaces and parentheses; fields 14 to 17 are
    # the process's user and system ticks and those of children it waited for.
    stat = "1234 (py (x) y) S 1 1234 1234 0 -1 4194560 100 0 0 0 250 50 7 3 20 0"
    assert process_module._parse_proc_stat_cpu_ticks(stat) == 310
    assert process_module._parse_proc_stat_cpu_ticks("1234 (py) S 1 2 3") is None
    # A tick count that is not a non-negative integer leaves the ticks unread.
    for ticks in ("250 x 7 3", "250 50 -7 3"):
        malformed = f"1234 (py) S 1 1234 1234 0 -1 4194560 100 0 0 0 {ticks} 20 0"
        assert process_module._parse_proc_stat_cpu_ticks(malformed) is None
    header = (
        "Inter-|   Receive                                                |  "
        "Transmit\n face |bytes    packets errs drop fifo frame compressed "
        "multicast|bytes    packets errs drop fifo colls carrier compressed\n"
    )
    linux = header + (
        "    lo: 1234567     100    0    0    0     0          0         0  "
        "1234567     100    0    0    0     0       0          0\n"
        "  eth0: 9876543210 12345    0    0    0     0          0         0 "
        "123456789   6789    0    0    0     0       0          0\n"
        "  eth1:4294967296      1    0    0    0     0          0         0       "
        "20       2    0    0    0     0       0          0\n"
    )
    # Modal's gVisor sandbox writes the same layout.
    gvisor = header + (
        "    lo:       0       0    0    0    0     0          0         0        "
        "0       0    0    0    0     0       0          0\n"
        "  eth0:     552       6    0    0    0     0          0         0        "
        "0       0    0    0    0     0       0          0\n"
    )
    assert process_module._parse_net_dev(linux) == (
        9_876_543_210 + 4_294_967_296,
        123_456_789 + 20,
    )
    assert process_module._parse_net_dev(gvisor) == (552, 0)
    # A line that names no interface is passed over.
    assert process_module._parse_net_dev(
        header + "\n  eth0: 7 0 0 0 0 0 0 0 9 0 0 0 0 0 0 0\n"
    ) == (7, 9)
    assert process_module._parse_net_dev("eth0: 1 2 3\n") is None
    assert process_module._parse_net_dev(header + "  eth0: 1 2 3\n") is None
    assert process_module._parse_net_dev(header + "  eth0: x 0 0 0 0 0 0 0 0\n") is None


@pytest.mark.skipif(sys.platform != "linux", reason="Linux lists children in /proc")
def test_sampler_adds_a_child_that_a_worker_thread_started() -> None:
    code = (
        "import threading, time\n"
        "held = b'x' * (50 * 2**20)\n"
        "stop = threading.Event()\n"
        "for _ in range(3):\n"
        "    threading.Thread(target=stop.wait, daemon=True).start()\n"
        "until = time.process_time() + 0.4\n"
        "while time.process_time() < until:\n"
        "    pass\n"
        "print(time.process_time(), flush=True)\n"
        "time.sleep(60)\n"
    )
    started: dict[str, subprocess.Popen[str]] = {}

    def start() -> None:
        started["child"] = subprocess.Popen(
            [sys.executable, "-c", code], stdout=subprocess.PIPE, text=True
        )

    try:
        with sample_process_resources(interval_seconds=0.05) as measurement:
            # The CPU time of this process, all its threads, inside the
            # window. Other threads of a busy test worker may spend some, so
            # the tree's total must hold this and the child's on top of it.
            own_before = time.process_time()
            starter = threading.Thread(target=start)
            starter.start()
            starter.join()
            child = started["child"]
            assert child.stdout is not None
            child_cpu = float(child.stdout.readline())
            own = time.process_time() - own_before
            # The window closes while the child still lives, so only the walk
            # of the process tree can count its CPU time.
        own_threads = process_module._parse_proc_status(
            Path(f"/proc/{os.getpid()}/status").read_text()
        ).threads
    finally:
        for process in started.values():
            process.kill()
            process.wait()

    final = measurement()
    # A walk that missed the child would count this process's time alone.
    assert final.cpu_seconds >= own + child_cpu - 0.02
    assert final.baseline_bytes is not None and final.peak_bytes is not None
    assert final.peak_bytes >= final.baseline_bytes + 45 * 2**20
    assert own_threads is not None and final.threads_peak is not None
    assert final.threads_peak >= own_threads + 4


@pytest.mark.skipif(sys.platform != "linux", reason="Linux lists children in /proc")
def test_a_sample_without_children_opens_no_task_file_at_any_thread_count() -> None:
    # A fresh process has no child that another test left behind.
    code = textwrap.dedent(
        """
        import json, os, subprocess, sys, threading
        import cytearc.utils.process as process

        opened = []
        real_open = os.open

        def counting_open(path, *args, **kwargs):
            opened.append(os.fspath(path))
            return real_open(path, *args, **kwargs)

        stop = threading.Event()
        for _ in range(64):
            threading.Thread(target=stop.wait, daemon=True).start()
        readers = process.default_process_readers()
        os.open = counting_open
        for _ in range(5):
            readers.sample()
        alone = sum("/task/" in path for path in opened)
        child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
        opened.clear()
        readers.sample()
        with_child = sum("/task/" in path for path in opened)
        child.kill()
        child.wait()
        print(json.dumps({"alone": alone, "withChild": with_child}))
        """
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        timeout=120,
        check=True,
    )
    counts = json.loads(result.stdout.strip().splitlines()[-1])
    assert counts["alone"] == 0
    # With a child, a sample walks the children files of all 65 threads, so
    # the count above would have seen a walk.
    assert counts["withChild"] >= 65


@pytest.mark.skipif(
    importlib.util.find_spec("resource") is None, reason="getrusage is missing"
)
def test_the_high_water_mark_keeps_a_peak_inside_a_call_that_holds_the_gil() -> None:
    # On Linux a process starts with the mark of the process that started it,
    # so a test worker's child would inherit the worker's peak. The probe runs
    # as the grandchild of the worker, started by a small process.
    code = textwrap.dedent(
        """
        import json
        import numpy as np
        from scipy.linalg import blas
        from cytearc.utils.process import sample_process_resources

        values = np.asfortranarray(np.ones((4, 7_000)))
        with sample_process_resources(interval_seconds=0.01) as measurement:
            # dsyrk holds the GIL while it allocates its 392 MB result and
            # fills half of it, and the result is freed at once.
            result = blas.dsyrk(1.0, values, trans=1)
            del result
        final = measurement()
        print(json.dumps([final.high_water_start_bytes, final.high_water_end_bytes]))
        """
    )
    launcher = (
        "import subprocess, sys\n"
        f"probe = subprocess.run([sys.executable, '-c', {code!r}], "
        "capture_output=True, text=True)\n"
        "sys.stdout.write(probe.stdout)\n"
        "sys.stderr.write(probe.stderr)\n"
        "sys.exit(probe.returncode)\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", launcher],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr
    start, end = json.loads(result.stdout.strip().splitlines()[-1])
    assert end - start >= 150 * 10**6


def _standard_descriptors() -> dict[int, tuple[int, int]]:
    """Return the device and inode behind standard output and error."""
    return {fd: (os.fstat(fd).st_dev, os.fstat(fd).st_ino) for fd in (1, 2)}


def _null_descriptors() -> dict[int, tuple[int, int]]:
    """Return what ``_standard_descriptors`` reports while both are discarded."""
    status = os.stat(os.devnull)
    return {fd: (status.st_dev, status.st_ino) for fd in (1, 2)}


def test_suppress_native_output_discards_descriptor_writes_and_restores(capfd):
    import ctypes

    libc = ctypes.CDLL(None)
    before = _standard_descriptors()
    # capfd replaces sys.stdout, so the original streams exercise the flushes
    # that keep buffered text on the correct side of the redirection.
    stdout = sys.__stdout__
    stderr = sys.__stderr__
    assert stdout is not None and stderr is not None
    stdout.write("python-before\n")

    with suppress_native_output():
        assert _standard_descriptors() == _null_descriptors()
        stdout.write("python-inside\n")
        stderr.write("python-error-inside\n")
        libc.printf(b"native-inside\n")
        os.write(1, b"descriptor-inside\n")
        os.write(2, b"descriptor-error-inside\n")

    assert _standard_descriptors() == before
    with open(os.devnull, "w") as later:
        assert later.fileno() > 2
    os.write(1, b"descriptor-after\n")
    captured = capfd.readouterr()
    assert captured.out == "python-before\ndescriptor-after\n"
    assert captured.err == ""


def test_suppress_native_output_restores_descriptors_after_errors(capfd):
    before = _standard_descriptors()

    with pytest.raises(RuntimeError, match="native failure"):
        with suppress_native_output():
            os.write(2, b"hidden\n")
            raise RuntimeError("native failure")

    assert _standard_descriptors() == before
    os.write(2, b"visible\n")
    assert capfd.readouterr().err == "visible\n"


@pytest.mark.parametrize("missing_libc", [False, True])
def test_suppress_native_output_handles_closed_streams(
    capfd, monkeypatch, missing_libc
):
    import ctypes

    stream = io.TextIOWrapper(io.BytesIO())
    stream.close()
    before = _standard_descriptors()

    def unavailable_libc(*_args):
        raise OSError("C standard library unavailable")

    with monkeypatch.context() as patch:
        patch.setattr(sys, "stdout", stream)
        patch.setattr(sys, "stderr", stream)
        patch.setattr(sys, "__stdout__", None)
        patch.setattr(sys, "__stderr__", None)
        if missing_libc:
            patch.setattr(ctypes, "CDLL", unavailable_libc)
        with suppress_native_output():
            assert _standard_descriptors() == _null_descriptors()
            os.write(1, b"hidden\n")
            os.write(2, b"hidden error\n")

    assert _standard_descriptors() == before
    os.write(1, b"visible\n")
    os.write(2, b"visible error\n")
    captured = capfd.readouterr()
    assert captured.out == "visible\n"
    assert captured.err == "visible error\n"


@pytest.mark.parametrize(
    ("n_points", "kept"),
    [
        # The first point stays and each later pair merges into its later
        # point; a point left without a pair stays as it is.
        (5, [0, 2, 4]),
        (6, [0, 2, 4, 5]),
    ],
)
def test_merging_a_trace_keeps_the_first_point_and_the_later_of_each_pair(
    n_points, kept
) -> None:
    rss = [7, 3, 9, 2, 1, 4]
    threads = [1, 5, 2, None, 6, 3]
    points = [
        process_module._Point(
            seconds=float(index),
            cpu_seconds=10.0 * index,
            rss_bytes=rss[index],
            threads=threads[index],
            network_rx_bytes=None,
            network_tx_bytes=index,
        )
        for index in range(n_points)
    ]
    merged = process_module._merge_trace(points)
    assert [point.seconds for point in merged] == kept
    assert [point.cpu_seconds for point in merged] == [10.0 * i for i in kept]
    # A merged point takes the larger RSS and thread count of its pair.
    assert [point.rss_bytes for point in merged] == [7, 9, 2, 4][: len(kept)]
    assert [point.threads for point in merged] == [1, 5, 6, 3][: len(kept)]
