import subprocess
import sys
import threading
import time
import tracemalloc
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from cytearc.regulons import boosting, grn
from cytearc.regulons.grn import GRNBOOST2_PARAMETERS, GrnParameters, infer_grn
from tests.memory_helpers import held_within_charge

_FAST = GrnParameters(maxStages=200, earlyStopWindow=10)
# Counts of 300 factors and 32 other genes in 400 cells of the 1k PBMC CITE-seq
# fixture, the total counts of those cells, and the importances that
# scikit-learn 1.9.1 gave each factor for 40 targets, 8 of them factors, fitted
# as CyteArc 1.6.0 fitted them, with GradientBoostingRegressor and an
# early-stopping monitor.
_SCIKIT_LEARN = (
    Path(__file__).parent / "data" / "networks" / "scikit_learn_1_9_1_links.npz"
)


def _reference() -> dict[str, np.ndarray]:
    with np.load(_SCIKIT_LEARN) as stored:
        return {key: stored[key] for key in stored.files}


def _values(form: str) -> tuple[np.ndarray, list[str]]:
    """The fixture's counts, as they are or as log1p of counts per 10,000."""
    reference = _reference()
    counts = reference["counts"].astype(np.float32)
    if form == "log":
        totals = np.maximum(reference["totals"], 1)[:, None]
        counts = np.log1p(counts / totals * 1e4).astype(np.float32)
    return counts, reference["names"].tolist()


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
    assert GRNBOOST2_PARAMETERS == GrnParameters(
        learningRate=0.01,
        maxStages=5000,
        maxFeatures=0.1,
        subsample=0.9,
        earlyStopWindow=25,
        earlyStopping="stage",
    )


class _ScikitLearnDraws:
    """The factors that scikit-learn's splitter tries at the nodes of one tree.

    It draws them from an array of all factors by XorShift numbers that start
    at the tree's seed. It moves those it finds constant in a node to the front
    of the array, where the node's children know them.
    """

    def __init__(self, seed: int, n_factors: int) -> None:
        self.state = seed
        self.factors = list(range(n_factors))
        self.constant = [0] * n_factors

    def _number(self, low: int, high: int) -> int:
        state = self.state or 1
        state ^= (state << 13) & 0xFFFFFFFF
        state ^= state >> 17
        state ^= (state << 5) & 0xFFFFFFFF
        self.state = state
        return low + state % 2**31 % (high - low)

    def node(
        self, known: int, n_draws: int, is_constant: Callable[[int], bool]
    ) -> tuple[list[int], int]:
        """Return the factors that a node tries, and how many its children know."""
        factors, tried = self.factors, []
        remaining, n_constant = len(factors), known
        visited = found = skipped = 0
        while remaining > n_constant and (
            visited < n_draws or visited <= found + skipped
        ):
            visited += 1
            place = self._number(skipped, remaining - found)
            if place < known:
                factors[skipped], factors[place] = factors[place], factors[skipped]
                skipped += 1
                continue
            place += found
            if is_constant(factors[place]):
                front = n_constant
                factors[front], factors[place] = factors[place], factors[front]
                found += 1
                n_constant += 1
                continue
            remaining -= 1
            factors[remaining], factors[place] = factors[place], factors[remaining]
            tried.append(factors[remaining])
        factors[:known] = self.constant[:known]
        self.constant[known:n_constant] = factors[known:n_constant]
        return tried, n_constant


def _exact_fit(
    factors: np.ndarray, target: list[float], parameters: GrnParameters, seed: int
) -> tuple[np.ndarray, int]:
    """Fit one target as GRNBoost2 is defined, with every sum and gain exact.

    ``factors`` are cells by factors, without the target's own. Returns each
    factor's importance and the stages.
    """
    n_cells, n_factors = factors.shape
    n_draws = max(1, int(parameters.maxFeatures * n_factors))
    n_in_bag = max(1, int(parameters.subsample * n_cells))
    random = np.random.RandomState(seed)
    rate = Fraction(parameters.learningRate)
    # scikit-learn's bounds: values this close are one, and a node whose
    # variance is at most this is a leaf.
    same_value, no_variance = np.float32(1e-7), Fraction(2) ** -52
    residual = [Fraction(t) - sum(map(Fraction, target)) / n_cells for t in target]
    importance = [Fraction(0)] * n_factors
    improvements: list[Fraction] = []
    after = Fraction(0)
    for stage in range(1, parameters.maxStages + 1):
        bag: list[int] = []
        for cell, draw in enumerate(random.uniform(size=n_cells)):
            if draw * (n_cells - cell) < n_in_bag - len(bag):
                bag.append(cell)
        out = sorted(set(range(n_cells)) - set(bag))
        draws = _ScikitLearnDraws(
            int(random.randint(np.iinfo(np.int32).max)), n_factors
        )
        before, previous = sum(residual[c] ** 2 for c in out), after
        leaves: list[tuple[list[int], Fraction]] = []

        def grow(cells: list[int], reached: list[int], depth: int, known: int) -> None:
            # ``cells`` are the node's in the bag, and ``reached`` all of them.
            total, size, best = sum(residual[c] for c in cells), len(cells), None
            error = sum(residual[c] ** 2 for c in cells) - total**2 / size
            if depth < 3 and error > size * no_variance:

                def is_constant(factor: int) -> bool:
                    values = [factors[c, factor] for c in cells]
                    return max(values) <= min(values) + same_value

                tried, known = draws.node(known, n_draws, is_constant)
                for factor in tried:
                    by_value = sorted(cells, key=lambda c: factors[c, factor])
                    left = Fraction(0)
                    for n_left in range(1, size):
                        left += residual[by_value[n_left - 1]]
                        below = factors[by_value[n_left - 1], factor]
                        above = factors[by_value[n_left], factor]
                        if above <= below + same_value:
                            continue
                        gain = left**2 / n_left + (total - left) ** 2 / (size - n_left)
                        # The factor drawn first wins a tie, by its lowest split.
                        if best is None or gain > best[0]:
                            best = gain, factor, (float(below) + float(above)) / 2
            if best is None:
                leaves.append((reached, total / size))
                return
            gain, factor, threshold = best
            importance[factor] += gain - total**2 / size
            left_of = {c: float(factors[c, factor]) <= threshold for c in reached}
            for side in (True, False):
                grow(
                    [c for c in cells if left_of[c] is side],
                    [c for c in reached if left_of[c] is side],
                    depth + 1,
                    known,
                )

        grow(bag, list(range(n_cells)), 0, 0)
        for cells, value in leaves:
            for cell in cells:
                residual[cell] -= rate * value
        after = sum(residual[c] ** 2 for c in out)
        if parameters.earlyStopping == "stage" or stage == 1:
            improvements.append(before - after)
        else:
            improvements.append(previous - after)
        window = parameters.earlyStopWindow
        if stage >= window and sum(improvements[-window:]) < 0:
            break
    total = sum(importance)
    return np.array(
        [float(i / total * stage) if total else 0.0 for i in importance]
    ), stage


def _near_values(seed: int) -> np.ndarray:
    """Eight factors with values closer than 1e-7, and two targets that follow them.

    Values step by 0.1, and up to three nudges of 4e-8 make some of them runs
    of near values that span more than 1e-7. A few are 5e-7 higher.
    """
    rng = np.random.default_rng(seed)
    steps = 0.1 * rng.poisson(0.8, size=(300, 8)) - 0.3 * (np.arange(8) >= 4)
    nudges = 4e-8 * rng.integers(0, 4, size=(300, 8))
    values = steps + nudges + 5e-7 * (rng.random((300, 8)) < 0.1)
    followers = [values[:, 0] + values[:, 5], 3 * values[:, 2]]
    targets = [f + rng.normal(0, 0.05, 300) for f in followers]
    return np.column_stack([values, *targets]).astype(np.float32)


@pytest.mark.parametrize("form", ["raw", "log", "near"])
def test_links_are_those_of_an_exact_fit_of_the_definition(form):
    if form == "near":
        values, n_factors = _near_values(3), 8
        gaps = np.diff(np.unique(values[:, 0]).astype(np.float64))
        assert (gaps < 1e-7).any() and ((gaps > 1e-7) & (gaps < 1e-6)).any()
    else:
        values, n_factors = _values(form)[0], 300
    names = [f"G{column}" for column in range(values.shape[1])]
    rng = np.random.default_rng(["raw", "log", "near"].index(form))
    stopped = links_found = 0
    for trial in range(16):
        cells = np.sort(
            rng.choice(len(values), int(rng.integers(8, 80)), replace=False)
        )
        varying = np.flatnonzero(np.ptp(values[cells], axis=0) > 0)
        # Every fourth target is itself a factor.
        pool = varying[varying < n_factors] if trial % 4 == 0 else varying
        target = int(rng.choice(pool))
        factors = rng.choice(
            n_factors, min(n_factors, int(rng.integers(2, 20))), replace=False
        )
        if target < n_factors:
            factors = np.union1d(factors, [target])
        others = [int(f) for f in np.sort(factors) if f != target]
        parameters = GrnParameters(
            maxStages=int(rng.integers(5, 60)),
            earlyStopWindow=int(rng.integers(2, 15)),
            maxFeatures=float(rng.choice([0.1, 0.3, 1.0])),
            subsample=float(rng.choice([0.5, 0.9])),
            learningRate=float(rng.choice([0.01, 0.1])),
            earlyStopping=str(rng.choice(["stage", "consecutive"])),
        )
        seed = [0, 2**32 - 1][trial] if trial < 2 else int(rng.integers(2**32))

        links = infer_grn(
            values[cells],
            names,
            [names[factor] for factor in factors],
            targets=[names[target]],
            seed=seed,
            parameters=parameters,
        )
        expected, stages = _exact_fit(
            values[np.ix_(cells, others)],
            values[cells, target].astype(np.float64).tolist(),
            parameters,
            seed,
        )

        found = links.set_index("TF")["importance"]
        assert set(found.index) <= {names[factor] for factor in others}
        observed = found.reindex([names[f] for f in others], fill_value=0.0).to_numpy()
        message = f"trial {trial}: target {target}, factors {others}, {parameters}"
        np.testing.assert_allclose(
            observed, expected, rtol=0, atol=1e-9 * expected.max(), err_msg=message
        )
        # Importances sum to the stages.
        assert round(observed.sum()) == (stages if expected.any() else 0), message
        stopped += stages < parameters.maxStages
        links_found += len(links)
    # Some fits stop early, and most find links.
    assert stopped > 3 and links_found > 30


@pytest.mark.parametrize(
    ("counts", "target", "seed", "importances"),
    [
        # In the bag are the cells with targets 0, 1, 1 and 0. Parting a 1 or a
        # 0 from the others gains the same, and factor 1, drawn first, parts
        # the 1, which lowers the error by 3 * 1 / 4 * (2 / 3)**2 = 1/3. Then
        # factor 0 parts a 0: 2 * 1 / 3 * (1 / 2)**2 = 1/6.
        (
            [[0, 0], [0, 0], [0, 2], [1, 0], [1, 0]],
            [0, 1, 1, 2, 0],
            3162,
            [1 / 3, 2 / 3],
        ),
        # In the bag are targets 1, 2, 2 and 1. Factor 1 parts either 1 for the
        # same gain, and its lower split wins, which lowers the error by
        # 1 * 3 / 4 * (2 / 3)**2 = 1/3. Then factor 0 parts the other 1 from
        # the 2s: 1 * 2 / 3 * 1**2 = 2/3.
        (
            [[0, 2], [1, 1], [2, 4], [1, 0], [0, 0]],
            [1, 2, 2, 1, 0],
            6561,
            [2 / 3, 1 / 3],
        ),
        # In the bag are targets 1, 0, 2, 1 and 1, and every split leaves a
        # mean of 1 on both sides, so there are no links. Sums in the order of
        # each factor's values make the sides differ by rounding.
        (
            [[0, 2], [1, 3], [0, 0], [0, 0], [0, 1], [0, 2]],
            [0, 1, 0, 2, 1, 1],
            8173,
            [0, 0],
        ),
    ],
)
def test_ties_that_rounding_would_settle_follow_the_definition(
    counts, target, seed, importances
):
    values = np.column_stack([counts, target]).astype(np.float32)
    parameters = GrnParameters(maxStages=1, maxFeatures=1.0)

    links = infer_grn(
        values,
        ["F0", "F1", "T"],
        ["F0", "F1"],
        targets=["T"],
        seed=seed,
        parameters=parameters,
    )

    found = links.set_index("TF")["importance"].reindex(["F0", "F1"], fill_value=0.0)
    np.testing.assert_allclose(found, importances, rtol=1e-12)


@pytest.mark.parametrize(
    ("form", "rule", "seed", "correlation", "strongest", "stages"),
    [
        ("raw", "stage", 2**31 + 7, 0.99, 0.9, 0.6),
        ("log", "stage", 7, 0.97, 0.8, 0.75),
        ("raw", "consecutive", 7, 0.99, 0.9, 0.9),
    ],
)
def test_links_agree_with_those_of_scikit_learn(
    form, rule, seed, correlation, strongest, stages
):
    # The links differ from scikit-learn's only where splits tie. The limits
    # lie between this fit, whose importances correlate at 0.998, 0.988 and
    # 0.997, and fits broken on purpose: a wrong gain, another seed or one factor
    # more for each split stays below 0.95, and a stopping window one stage short
    # leaves at most 45% of the targets with equal stages. Smaller mistakes, such
    # as constant factors that are drawn again, show only in the exact fit above.
    values, names = _values(form)
    reference = _reference()
    targets = reference["targets"].tolist()
    expected = reference[f"{form}_{rule}"].astype(np.float64)

    links = infer_grn(
        values,
        names,
        names[:300],
        targets=[names[target] for target in targets],
        seed=seed,
        parameters=GrnParameters(earlyStopping=rule),
        nthreads=4,
    )

    observed = np.zeros_like(expected)
    for row, target in enumerate(targets):
        found = links[links["target"] == names[target]].set_index("TF")["importance"]
        observed[row] = found.reindex(names[:300], fill_value=0.0).to_numpy()
    # A target that is a factor has no link from itself, nor in the reference.
    own = [(row, target) for row, target in enumerate(targets) if target < 300]
    assert len(own) == 8
    assert not any(
        observed[row, target] or expected[row, target] for row, target in own
    )
    others = np.ones(expected.shape, dtype=bool)
    others[tuple(np.transpose(own))] = False
    assert np.corrcoef(observed[others], expected[others])[0, 1] > correlation
    assert np.mean(observed.argmax(axis=1) == expected.argmax(axis=1)) >= strongest
    same_stages = np.round(observed.sum(axis=1)) == np.round(expected.sum(axis=1))
    assert same_stages.mean() >= stages


def test_grn_leaves_each_factor_out_of_its_own_model():
    expression, names = _expression()

    # A target named twice is fitted once.
    links = infer_grn(
        expression, names, names[:4], targets=["TF1", "TF1"], seed=1, parameters=_FAST
    )
    # A lone factor has no other factor to predict it from.
    alone = infer_grn(
        expression, names, ["TF1"], targets=["TF1"], seed=1, parameters=_FAST
    )

    # No target gives no links either.
    none = infer_grn(expression, names, names[:4], targets=[], seed=1)

    # Every other factor predicts TF1, and TF1 does not predict itself.
    assert sorted(links["TF"]) == ["TF0", "TF2", "TF3"]
    assert links["target"].tolist() == ["TF1"] * 3
    assert alone.empty and none.empty
    assert list(alone.columns) == list(none.columns) == list(links.columns)


def test_a_target_of_no_variance_to_scikit_learn_has_no_links():
    # scikit-learn makes a leaf of a node whose variance is at most float64's
    # epsilon, 2.2e-16. Counts times 1e-9 vary less, and counts times 1e-8 more.
    expression, names = _expression(n_cells=200)
    links = {}
    for scale in (1e-9, 1e-8):
        scaled = expression.astype(np.float64)
        scaled[:, names.index("G0")] *= scale
        links[scale] = infer_grn(
            scaled, names, names[:4], targets=["G0"], seed=0, parameters=_FAST
        )

    assert links[1e-9].empty
    assert links[1e-8]["TF"].iloc[0] == "TF0"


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
    values, names = _values("log")
    expression, names = values[:, :60], names[:60]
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
    # Two factors that predict only each other have the importance of all
    # stages, 3, so the names of the targets order their links.
    pair = infer_grn(
        expression,
        names,
        names[:2],
        targets=names[:2],
        seed=5,
        parameters=GrnParameters(maxStages=3, earlyStopWindow=3),
    )
    assert pair["importance"].tolist() == [3.0, 3.0]
    assert pair["target"].tolist() == sorted(names[:2])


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
        # float32 holds the factors, and would hold these values as infinity.
        ({"expression": np.full((3, 8), 1e39)}, "range of float32"),
        ({"expression": np.full((3, 8), -1e39)}, "range of float32"),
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


def test_an_interrupt_while_targets_are_handed_over_stops_the_fits(monkeypatch):
    expression, names = _expression(4, n_cells=200)
    flags: list[np.ndarray] = []
    handed: list[tuple] = []
    fitting = threading.Event()
    fit = boosting.fit_boosted_trees

    def recorded(*args):
        flags.append(args[-1])
        fitting.set()
        return fit(*args)

    class Interrupted(ThreadPoolExecutor):
        def submit(self, fn, /, *args, **kwargs):
            # Ctrl-C arrives with the second target, while the first is fitted.
            if handed:
                assert fitting.wait(timeout=60)
                raise KeyboardInterrupt
            handed.append(args)
            return super().submit(fn, *args, **kwargs)

    monkeypatch.setattr(grn, "fit_boosted_trees", recorded)
    monkeypatch.setattr(grn, "ThreadPoolExecutor", Interrupted)
    with pytest.raises(KeyboardInterrupt):
        infer_grn(expression, names, names[:4], seed=0, nthreads=2)

    # The fit in progress was asked to stop.
    assert len(flags) == 1 and flags[0][0]


def test_the_cells_of_a_factor_are_sorted_by_value_and_then_by_cell():
    rng = np.random.default_rng(6)
    factors = rng.integers(0, 4, size=(3, 500)).astype(np.float32)

    lowest, starts, cells = boosting.sort_factor_cells(factors)

    for factor, row in enumerate(factors):
        expected = sorted(
            np.flatnonzero(row > row.min()), key=lambda cell: (-row[cell], cell)
        )
        assert lowest[factor] == row.min()
        assert cells[starts[factor] : starts[factor + 1]].tolist() == expected


def test_sorting_the_factors_leaves_other_threads_running():
    # Dense values, whose sort takes long, as normalized values can have.
    factors = np.random.default_rng(0).normal(size=(120, 30_000)).astype(np.float32)
    gaps, done = [], threading.Event()

    def heartbeat() -> None:
        last = time.perf_counter()
        while not done.is_set():
            time.sleep(0.001)
            now = time.perf_counter()
            gaps.append(now - last)
            last = now

    beating = threading.Thread(target=heartbeat)
    beating.start()
    start = time.perf_counter()
    boosting.sort_factor_cells(factors)
    sorting = time.perf_counter() - start
    done.set()
    beating.join()

    # A sort that holds the GIL throughout silences the heartbeat for all of it.
    assert max(gaps) < sorting / 2


def test_a_running_fit_stops_when_another_thread_asks():
    rng = np.random.default_rng(2)
    factors = rng.poisson(1.0, size=(3, 50)).astype(np.float32)
    target = factors[0] + rng.poisson(1.0, size=50)
    sorted_cells = boosting.sort_factor_cells(factors)
    random = grn._legacy_generator(1)

    def fit(max_stages: int, cancel: np.ndarray) -> int:
        # A window as long as the fit never ends it early.
        return boosting.fit_boosted_trees(
            factors,
            sorted_cells,
            np.arange(3),
            target,
            *(0.01, max_stages, 0.1, 0.9, max_stages, True),
            random,
            cancel,
        )[1]

    def drawn() -> int:
        return random.bit_generator.state["state"]["pos"]

    # The kernel compiles, and a fit asked to stop before it starts has no stage.
    assert fit(1, np.zeros(1, dtype=bool)) == 1
    assert fit(1, np.ones(1, dtype=bool)) == 0
    cancel, before = np.zeros(1, dtype=bool), drawn()
    with ThreadPoolExecutor(1) as pool:
        running = pool.submit(fit, 1_000_000, cancel)
        # The fit is in a stage once it draws. This thread goes on only while
        # the fit holds no GIL.
        while drawn() == before and not running.done():
            time.sleep(0.001)
        cancel[0] = True
        stages = running.result()

    assert 0 < stages < 1_000_000


def test_the_fits_hold_what_grn_fit_bytes_charges():
    # Numba allocates its arrays through Python's allocator, which traces.
    # Every cell but one is above each factor's lowest value, so the sorted
    # cells take as much as the factors' values. One target is a factor.
    rng = np.random.default_rng(5)
    n_cells, n_factors = 20_000, 8
    factors = rng.normal(size=(n_cells, n_factors))
    target = 2 * factors[:, 0] + rng.normal(size=n_cells)
    matrix = np.column_stack([factors, target]).astype(np.float32)
    names = [f"G{column}" for column in range(n_factors + 1)]
    parameters = GrnParameters(maxStages=3, earlyStopWindow=3)

    def fit() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        return grn._grn_links(
            matrix,
            names,
            np.arange(n_factors),
            np.array([0, n_factors]),
            seed=0,
            parameters=parameters,
            nthreads=1,
            progress=None,
        )

    # The kernels compile before the fits are traced. One thread fits both
    # targets in turn: how far fits on two threads overlap depends on the load.
    fit()
    tracemalloc.start()
    try:
        before = tracemalloc.get_traced_memory()[0]
        tracemalloc.reset_peak()
        _, targets, importances = fit()
        held = tracemalloc.get_traced_memory()[1] - before
    finally:
        tracemalloc.stop()

    assert set(targets) == {0, n_factors}
    assert importances.sum() == pytest.approx(2 * parameters.maxStages)
    charged = grn.grn_fit_bytes(n_cells, n_factors, nthreads=1)
    assert held_within_charge(held, charged)
    # The charge would be too small without what it adds for each thread, or
    # without the sorted cells, which are 4 bytes for each cell and factor.
    per_thread = grn.grn_fit_bytes(n_cells, n_factors, nthreads=2) - charged
    assert not held_within_charge(held, charged - per_thread)
    assert not held_within_charge(held, charged - 4 * n_cells * n_factors)
    # The third argument was max_stages in CyteArc 1.6.0.
    with pytest.raises(TypeError, match="positional arguments"):
        grn.grn_fit_bytes(n_cells, n_factors, parameters.maxStages)
