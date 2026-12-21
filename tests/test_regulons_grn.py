import subprocess
import sys
import threading
import tracemalloc
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from cytearc.regulons import boosting, grn
from cytearc.regulons.grn import GRNBOOST2_PARAMETERS, GrnParameters, infer_grn
from tests.memory_helpers import held_within_charge

_FAST = GrnParameters(maxStages=200, earlyStopWindow=10)
# Counts of 30 factors and 12 other genes in 250 cells of the 1k PBMC CITE-seq
# fixture, and the importances that scikit-learn 1.9.1 gave each factor for
# each of 15 targets, fitted as CyteArc 1.6.0 fitted them, with
# GradientBoostingRegressor and an early-stopping monitor.
_SCIKIT_LEARN = (
    Path(__file__).parent / "data" / "networks" / "scikit_learn_1_9_1_links.npz"
)


def _reference() -> dict[str, np.ndarray]:
    with np.load(_SCIKIT_LEARN) as stored:
        return {key: stored[key] for key in stored.files}


def _normalized(counts: np.ndarray) -> np.ndarray:
    """log1p of counts per 10,000, as the reference fits read them."""
    totals = np.maximum(counts.sum(axis=1, keepdims=True), 1)
    return np.log1p(counts / totals * 1e4).astype(np.float32)


def _expression(seed: int = 0, n_cells: int = 120) -> tuple[np.ndarray, list[str]]:
    rng = np.random.default_rng(seed)
    tfs = rng.poisson(2.0, size=(n_cells, 4)).astype(np.float32)
    targets = np.column_stack(
        [
            tfs[:, 0] * 2 + rng.poisson(0.5, n_cells),
            tfs[:, 1] + tfs[:, 2] + rng.poisson(0.5, n_cells),
            rng.poisson(1.0, n_cells),
            np.zeros(n_cells),
        ]
    ).astype(np.float32)
    names = ["TF0", "TF1", "TF2", "TF3", "G0", "G1", "G2", "Gconst"]
    return np.hstack([tfs, targets]), names


def test_grnboost2_defaults_match_arboreto():
    assert GRNBOOST2_PARAMETERS.regressor_kwargs() == {
        "learning_rate": 0.01,
        "n_estimators": 5000,
        "max_features": 0.1,
        "subsample": 0.9,
    }
    assert GRNBOOST2_PARAMETERS.earlyStopWindow == 25
    assert GRNBOOST2_PARAMETERS.earlyStopping == "stage"


@pytest.mark.parametrize("form", ["raw", "log"])
@pytest.mark.parametrize("rule", ["stage", "consecutive"])
def test_links_are_those_of_scikit_learn_1_9(form, rule):
    reference = _reference()
    counts = reference["counts"]
    names = reference["names"].tolist()
    expression = counts.astype(np.float32) if form == "raw" else _normalized(counts)
    targets = [names[row] for row in reference["targets"]]

    links = infer_grn(
        expression,
        names,
        names[:30],
        targets=targets,
        seed=7,
        parameters=GrnParameters(earlyStopping=rule),
    )

    expected = reference[f"{form}_{rule}"]
    for target, importances in zip(targets, expected, strict=True):
        found = links[links["target"] == target].set_index("TF")["importance"]
        observed = found.reindex(names[:30], fill_value=0.0).to_numpy()
        # The same factors, and importances that sum to the same stages.
        np.testing.assert_array_equal(observed, importances, err_msg=target)
    # Weak targets stop at the first window, and other fits run longer.
    stages = np.round(expected.sum(axis=1))
    assert stages.min() == 25 and stages.max() > 25


@pytest.mark.parametrize("seed", [0, 2**32 - 1])
def test_the_smallest_and_largest_seeds_draw_as_scikit_learn(seed):
    reference = _reference()
    counts = reference["counts"]
    names = reference["names"].tolist()
    targets = [names[row] for row in reference["targets"][:5]]

    links = infer_grn(counts, names, names[:30], targets=targets, seed=seed)

    for target, importances in zip(
        targets, reference[f"raw_stage_seed_{seed}"], strict=True
    ):
        found = links[links["target"] == target].set_index("TF")["importance"]
        observed = found.reindex(names[:30], fill_value=0.0).to_numpy()
        np.testing.assert_array_equal(observed, importances, err_msg=target)


@pytest.mark.parametrize("form", ["raw", "log"])
def test_factors_known_constant_keep_their_order_as_in_scikit_learn(form):
    # 300 factors of the fixture's 400 cells, many detected in a few cells
    # only, so a node's children know more constant factors than its sibling.
    reference = _reference()
    counts, totals = reference["many_counts"], reference["many_totals"]
    values = counts.astype(np.float32)
    if form == "log":
        values = np.log1p(counts / np.maximum(totals, 1)[:, None] * 1e4)
    names = [f"F{index}" for index in range(300)]
    names += [f"T{index}" for index in range(counts.shape[1] - 300)]

    links = infer_grn(
        values.astype(np.float32), names, names[:300], targets=names[300:], seed=0
    )

    for target, importances in zip(
        names[300:], reference[f"many_{form}_stage"], strict=True
    ):
        found = links[links["target"] == target].set_index("TF")["importance"]
        observed = found.reindex(names[:300], fill_value=0.0).to_numpy()
        np.testing.assert_array_equal(
            observed, np.where(importances > 0, importances, 0.0), err_msg=target
        )


def test_values_closer_than_1e_7_are_one_value_as_in_scikit_learn():
    # Eight made-up factors whose values differ by less than 1e-7 in some
    # cells, four of them below zero, and four targets that follow them over
    # 570 to 1,237 stages.
    reference = _reference()
    values = reference["near_values"]
    names = [f"F{index}" for index in range(8)] + [f"T{index}" for index in range(4)]
    gaps = np.diff(np.unique(values[:, 0]))
    assert gaps.min() < 1e-7 and values[:, 4:8].min() < 0

    links = infer_grn(values, names, names[:8], targets=names[8:], seed=11)

    for target, importances in zip(names[8:], reference["near_stage"], strict=True):
        found = links[links["target"] == target].set_index("TF")["importance"]
        observed = found.reindex(names[:8], fill_value=0.0).to_numpy()
        np.testing.assert_array_equal(observed, importances, err_msg=target)
    assert np.round(reference["near_stage"].sum(axis=1)).min() > 500


# Values of 64 cells whose sort exhausts its depth on a part of 16 cells, which
# a heap sort then orders, in pairs of equal values.
_HEAP_SORTED = [
    22, 3, 58, 27, 44, 6, 39, 5, 49, 39, 9, 45, 57, 33, 2, 41,
    4, 10, 33, 46, 14, 47, 63, 55, 23, 62, 1, 19, 61, 26, 11, 16,
    48, 53, 37, 35, 18, 60, 7, 29, 0, 31, 43, 51, 24, 20, 59, 15,
    52, 37, 29, 31, 12, 27, 36, 41, 25, 17, 13, 8, 54, 50, 56, 21,
]  # fmt: skip
# The order of the cells after scikit-learn 1.9.1's sort of those values,
# from sklearn.utils._sorting._py_simultaneous_sort.
_SCIKIT_LEARN_ORDER = [
    40, 26, 14, 1, 16, 7, 5, 38, 59, 10, 17, 30, 52, 58, 20, 47,
    31, 57, 36, 27, 45, 63, 0, 24, 44, 56, 29, 3, 53, 50, 39, 51,
    41, 13, 18, 35, 54, 49, 34, 9, 6, 15, 55, 42, 4, 11, 19, 21,
    32, 8, 61, 43, 48, 33, 60, 23, 62, 12, 2, 46, 37, 28, 25, 22,
]  # fmt: skip


def test_a_sort_that_ends_in_a_heap_sort_orders_ties_as_scikit_learn():
    row = np.array(_HEAP_SORTED, dtype=np.float32)
    cells = np.arange(len(row), dtype=np.uint32)

    boosting._sort_cells(row, cells)

    assert cells.tolist() == _SCIKIT_LEARN_ORDER
    # Equal values do not keep the order of their cells.
    assert cells.tolist() != np.argsort(row, kind="stable").tolist()


# Counts of 100 cells, zero in 36 of them, the first, middle and last among
# them, so that the first pivot is zero. The partition around it leaves the
# other cells in the order of _HEAP_SORTED, whose sort exhausts its depth.
_DETECTED_HEAP_SORTED = [
    0, 0, 0, 0, 0, 22, 0, 57, 32, 0, 21, 52, 44, 0, 32, 19, 36, 0, 38, 0,
    54, 63, 0, 56, 0, 15, 5, 42, 34, 58, 46, 10, 50, 40, 59, 0, 0, 23, 4, 0,
    28, 45, 7, 0, 6, 0, 40, 0, 0, 0, 0, 3, 0, 0, 11, 34, 47, 0, 48, 64,
    0, 24, 0, 2, 20, 62, 27, 12, 17, 49, 0, 0, 0, 0, 61, 8, 30, 1, 0, 0,
    0, 25, 0, 60, 16, 53, 38, 30, 0, 13, 28, 37, 42, 26, 18, 14, 9, 55, 51, 0,
]  # fmt: skip
# The order of the cells after scikit-learn 1.9.1's sort of those counts.
_DETECTED_SCIKIT_LEARN_ORDER = [
    0, 1, 2, 3, 4, 99, 6, 88, 82, 9, 80, 79, 78, 13, 73, 72, 71, 17, 70, 19,
    62, 60, 22, 57, 24, 53, 52, 50, 49, 48, 47, 45, 43, 39, 36, 35, 77, 63, 51, 38,
    26, 44, 42, 75, 96, 31, 54, 67, 89, 95, 25, 84, 68, 94, 15, 64, 10, 5, 37, 61,
    81, 93, 66, 40, 90, 76, 87, 8, 14, 55, 28, 16, 91, 86, 18, 46, 33, 27, 92, 12,
    41, 30, 56, 58, 69, 32, 98, 11, 85, 20, 97, 23, 7, 29, 34, 83, 74, 65, 21, 59,
]  # fmt: skip


def test_detected_cells_that_end_in_a_heap_sort_keep_scikit_learns_order():
    row = np.array(_DETECTED_HEAP_SORTED, dtype=np.float32)
    lowest, _, above = boosting.factor_cells(row[None, :])
    full = np.arange(len(row), dtype=np.uint32)
    few = full.copy()
    where = np.arange(len(row), dtype=np.uint32)
    marks = np.zeros(2, dtype=np.uint64)

    boosting._sort_cells(row, full)
    first = boosting._sort_few_above_lowest(row, lowest[0], above, few, where, 0, marks)

    assert full.tolist() == few.tolist() == _DETECTED_SCIKIT_LEARN_ORDER
    assert first == 36
    assert full.tolist() != np.argsort(row, kind="stable").tolist()


@pytest.mark.parametrize("lowest", [0.0, -1.5])
def test_skipping_cells_at_the_lowest_value_keeps_the_order_of_a_full_sort(lowest):
    rng = np.random.default_rng(int(-lowest * 10))
    n_cells = 3000
    for trial in range(40):
        # Few distinct values above the lowest, as counts have.
        density = (0.002, 0.02, 0.1, 0.2)[trial % 4]
        row = np.full(n_cells, lowest, dtype=np.float32)
        detected = rng.random(n_cells) < density
        row[detected] = lowest + rng.integers(1, 4, size=detected.sum())
        lowest_value, starts, above = boosting.factor_cells(row[None, :])
        in_bag = np.sort(rng.choice(n_cells, int(0.9 * n_cells), replace=False))
        start = int(rng.integers(0, 200))
        size = int(rng.integers(16, 2500))
        chosen = rng.permutation(in_bag)[:size]
        # The kernel skips cells only when the median of the first, middle and
        # last cells, the first pivot, is the lowest value, as here.
        lows = chosen[row[chosen] == lowest][:3]
        others = chosen[~np.isin(chosen, lows)]
        node = np.insert(others, [0, size // 2 - 1, size - 3], lows)
        assert (row[node[[0, size // 2, size - 1]]] == lowest).all()
        where = np.full(n_cells, 2**32 - 1, dtype=np.uint32)
        where[node] = start + np.arange(len(node))
        marks = np.zeros((n_cells + 63) // 64, dtype=np.uint64)

        full = node.astype(np.uint32)
        boosting._sort_cells(row, full)
        few = node.astype(np.uint32)
        first = boosting._sort_few_above_lowest(
            row, lowest_value[0], above, few, where, start, marks
        )

        np.testing.assert_array_equal(few, full)
        assert first == np.sum(row[node] == lowest)
        np.testing.assert_array_equal(where[few], start + np.arange(len(few)))
        assert not marks.any()


def test_grn_leaves_each_factor_out_of_its_own_model():
    expression, names = _expression()

    links = infer_grn(
        expression, names, names[:4], targets=["TF1"], seed=1, parameters=_FAST
    )
    # A lone factor has no other factor to predict it from.
    alone = infer_grn(
        expression, names, ["TF1"], targets=["TF1"], seed=1, parameters=_FAST
    )

    # Every other factor predicts TF1, and TF1 does not predict itself.
    assert sorted(links["TF"]) == ["TF0", "TF2", "TF3"]
    assert links["target"].tolist() == ["TF1"] * 3
    assert alone.empty
    assert list(alone.columns) == list(links.columns)


def test_grn_finds_the_simulated_regulators():
    expression, names = _expression(n_cells=400)

    links = infer_grn(expression, names, names[:4], seed=0, parameters=_FAST)

    top = links.sort_values("importance", ascending=False).groupby("target").head(1)
    best = dict(zip(top["target"], top["TF"]))
    assert best["G0"] == "TF0"
    assert best["G1"] in {"TF1", "TF2"}
    # A constant target has no links.
    assert "Gconst" not in set(links["target"])


def test_grn_is_independent_of_thread_count_and_sorted(monkeypatch):
    reference = _reference()
    names = reference["names"].tolist()
    expression = _normalized(reference["counts"])
    threads: set[str] = set()
    fit = boosting.fit_boosted_trees

    def recorded(*args):
        threads.add(threading.current_thread().name)
        return fit(*args)

    monkeypatch.setattr(grn, "fit_boosted_trees", recorded)
    serial = infer_grn(expression, names, names[:30], seed=5, nthreads=1)

    assert len(threads) == 1
    for nthreads in (2, 8):
        threads.clear()
        threaded = infer_grn(expression, names, names[:30], seed=5, nthreads=nthreads)
        pd.testing.assert_frame_equal(serial, threaded)
        assert 1 < len(threads) <= nthreads
    assert serial["importance"].is_monotonic_decreasing
    assert (serial["importance"] > 0).all()
    assert serial["target"].nunique() == len(names)


def test_grn_reports_progress():
    expression, names = _expression()
    seen: list[tuple[int, int]] = []

    infer_grn(
        expression,
        names,
        names[:4],
        targets=["G0", "G2"],
        seed=0,
        parameters=_FAST,
        progress=lambda done, total: seen.append((done, total)),
    )

    assert seen == [(1, 2), (2, 2)]


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"tf_names": ["nope"]}, "None of tf_names"),
        ({"targets": ["missing"]}, "not expression columns"),
        ({"seed": -1}, "seed"),
        # The regressors take scikit-learn's random states, 0 to 2**32 - 1.
        ({"seed": 2**32}, "^seed must be at most 4294967295$"),
        ({"nthreads": 0}, "nthreads"),
        ({"gene_names": ["a"] * 8}, "unique"),
        ({"gene_names": ["a", "b"]}, "align"),
        ({"expression": np.zeros(8)}, "cells-by-genes"),
        ({"expression": np.ones((3, 8), dtype=complex)}, "real-valued"),
        ({"expression": np.full((3, 8), np.nan)}, "finite"),
        ({"expression": np.ones((1, 8))}, "two cells"),
    ],
)
def test_grn_rejects_invalid_requests(kwargs, message):
    expression, names = _expression()
    arguments = {
        "expression": expression,
        "gene_names": names,
        "tf_names": names[:4],
        "seed": 0,
    }
    arguments.update(kwargs)

    with pytest.raises(ValueError, match=message):
        infer_grn(**arguments)


@pytest.mark.parametrize("argument", ["gene_names", "tf_names", "targets"])
def test_grn_refuses_one_text_for_a_list_of_names(argument):
    expression, names = _expression()
    arguments = {"gene_names": names, "tf_names": names[:4], "targets": names[4:]}
    # One letter is a gene name of its own, so a text would read as names.
    arguments[argument] = "TF0"

    with pytest.raises(TypeError, match=f"{argument} must be a sequence of names, not"):
        infer_grn(expression, seed=0, parameters=_FAST, **arguments)


def test_grn_refuses_a_sparse_matrix_with_what_to_pass():
    from scipy.sparse import csr_matrix

    expression, names = _expression()

    with pytest.raises(TypeError, match="not a sparse csr_matrix.*expression.toarray"):
        infer_grn(csr_matrix(expression), names, names[:4], seed=0)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        (
            {"subsample": 1.0},
            r"subsample must be in \(0, 1\) so out-of-bag early stopping applies",
        ),
        ({"maxFeatures": 0.0}, r"maxFeatures must be in \(0, 1\]"),
        ({"earlyStopWindow": 0}, "earlyStopWindow must be at least 1"),
        ({"learningRate": 0.0}, r"learningRate must be in \(0, 1\]"),
        ({"earlyStopping": "never"}, "earlyStopping must be 'stage' or 'consecutive'"),
    ],
)
def test_grn_parameters_reject_invalid_settings(kwargs, message):
    with pytest.raises(ValueError, match=message):
        GrnParameters(**kwargs)


def test_infer_grn_reports_the_pearson_correlation_of_each_link():
    expression, names = _expression(5)

    links = infer_grn(expression, names, names[:4], seed=0, parameters=_FAST)

    with np.errstate(invalid="ignore", divide="ignore"):
        correlation = np.corrcoef(expression.astype(np.float64).T)
    position = {name: index for index, name in enumerate(names)}
    expected = [
        correlation[position[tf], position[target]]
        for tf, target in zip(links["TF"], links["target"], strict=True)
    ]
    assert list(links.columns) == ["TF", "target", "importance", "correlation"]
    np.testing.assert_allclose(links["correlation"], expected)


def test_a_script_without_a_main_guard_fits_on_threads_without_processes(tmp_path):
    # A process or a semaphore of multiprocessing, which needs a writable
    # /dev/shm, would fail, and the script calls infer_grn outside any main
    # guard.
    script = tmp_path / "script.py"
    script.write_text("""
import multiprocessing.process
import multiprocessing.synchronize


def refuse(*_args, **_kwargs):
    raise AssertionError("multiprocessing was used")


multiprocessing.process.BaseProcess.start = refuse
multiprocessing.synchronize.SemLock.__init__ = refuse
import numpy as np

from cytearc.regulons import infer_grn

rng = np.random.default_rng(0)
factors = rng.poisson(1.0, size=(200, 6)).astype(np.float32)
targets = factors[:, :3] + rng.poisson(1.0, size=(200, 3))
expression = np.hstack([factors, targets])
names = [f"TF{index}" for index in range(6)] + ["A", "B", "C"]
links = [infer_grn(expression, names, names[:6], seed=3, nthreads=n) for n in (1, 3)]
print(len(links[0]), links[0].equals(links[1]))
""")
    result = subprocess.run(
        [sys.executable, str(script)], check=True, capture_output=True, text=True
    )

    count, equal = result.stdout.split()
    assert int(count) > 0 and equal == "True"


def test_a_shutdown_request_stops_the_fits():
    from cytearc.utils.shutdown import ShutdownRequested, ShutdownToken, shutdown_scope

    rng = np.random.default_rng(11)
    factors = rng.poisson(2.0, size=(100, 4)).astype(np.float32)
    targets = factors[:, :1] + rng.poisson(1.0, size=(100, 20))
    expression = np.hstack([factors, targets]).astype(np.float32)
    names = [f"TF{index}" for index in range(4)] + [f"G{index}" for index in range(20)]
    done: list[int] = []

    with shutdown_scope(ShutdownToken()) as token:

        def stop(completed: int, _total: int) -> None:
            done.append(completed)
            token.request(reason="stop GRN inference")

        with pytest.raises(ShutdownRequested, match="stop GRN inference"):
            infer_grn(
                expression,
                names,
                names[:4],
                seed=0,
                parameters=_FAST,
                nthreads=2,
                progress=stop,
            )

    assert done == [1]
    assert not [t for t in threading.enumerate() if t.name.startswith("cytearc-grn")]


def test_an_error_on_the_calling_thread_stops_the_running_fits(monkeypatch):
    expression, names = _expression(4, n_cells=200)
    flags: list[np.ndarray] = []
    fit = boosting.fit_boosted_trees

    def recorded(*args):
        flags.append(args[-1])
        return fit(*args)

    def fail(_done: int, _total: int) -> None:
        raise RuntimeError("the caller failed")

    monkeypatch.setattr(grn, "fit_boosted_trees", recorded)
    with pytest.raises(RuntimeError, match="the caller failed"):
        infer_grn(expression, names, names[:4], seed=0, nthreads=2, progress=fail)

    # Every fit shares the flag that stops it, which the error set.
    assert flags and all(flag is flags[0] for flag in flags)
    assert flags[0][0]


def test_a_fit_asked_to_stop_returns_at_its_next_stage():
    rng = np.random.default_rng(2)
    factors = rng.poisson(1.0, size=(3, 50)).astype(np.float32)
    target = factors[0] + rng.poisson(1.0, size=50)
    detected = boosting.factor_cells(factors)

    def fit(stop: bool) -> tuple[np.ndarray, np.ndarray]:
        cancel = np.full(1, stop)
        return grn._fit_links(
            factors,
            detected,
            np.arange(3),
            None,
            target,
            GRNBOOST2_PARAMETERS,
            1,
            cancel,
        )

    assert fit(False)[1].sum() > 25
    assert len(fit(True)[1]) == 0


def test_a_fit_holds_what_grn_fit_bytes_charges():
    # Numba allocates its arrays through Python's allocator, which traces.
    rng = np.random.default_rng(5)
    n_cells, n_factors, max_stages = 60_000, 10, 3
    factors = rng.poisson(0.3, size=(n_factors, n_cells)).astype(np.float32)
    detected = boosting.factor_cells(factors)
    # A column of a float32 matrix, which the fit copies as float64.
    target = (factors[0] * 2 + rng.poisson(0.5, size=n_cells)).astype(np.float32)
    parameters = GrnParameters(maxStages=max_stages, earlyStopWindow=max_stages)
    cancel = np.zeros(1, dtype=bool)

    def fit() -> tuple[np.ndarray, np.ndarray]:
        return grn._fit_links(
            factors,
            detected,
            np.arange(n_factors),
            None,
            np.asarray(target, dtype=np.float64),
            parameters,
            0,
            cancel,
        )

    # The kernels compile before the fit is traced.
    fit()
    tracemalloc.start()
    try:
        before = tracemalloc.get_traced_memory()[0]
        tracemalloc.reset_peak()
        codes, importances = fit()
        held = tracemalloc.get_traced_memory()[1] - before
    finally:
        tracemalloc.stop()

    assert len(codes) > 0 and importances.sum() == pytest.approx(max_stages)
    charged = grn.grn_fit_bytes(n_cells, n_factors, max_stages)
    assert held_within_charge(held, charged)
    # Without one of its three float64 vectors, the charge would be too small.
    assert not held_within_charge(held, charged - 8 * n_cells)
