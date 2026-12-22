import inspect
import re
import subprocess
import sys
import weakref
from pathlib import Path

import numba
import numpy as np
import pandas as pd
import pytest
from scipy.sparse import csr_matrix

from cytearc.datastore.namespaces import ScoresAccessor
from cytearc.regulons import compute_aucell

GENES = np.arange(1, 397)
NAMES = [f"G{gene}" for gene in GENES]
N_CELLS = 20


def cells_without_ties() -> np.ndarray:
    """Counts of 20 cells, each with the values 1 to 396 in an order of its own."""
    # Multiplying by a number below the prime 397 reorders 1 to 396.
    return np.array([GENES * (cell + 2) % 397 for cell in range(N_CELLS)])


def gene_sets() -> pd.DataFrame:
    """Eight sets of 2 to 200 genes, two of them the extremes of the first cell."""
    first = cells_without_ties()[0]
    sets = {
        f"S{k}": GENES[GENES * GENES * (k + 3) % 397 < size]
        for k, size in enumerate((2, 5, 12, 30, 80, 200))
    }
    sets["highest in cell 0"] = GENES[first > 396 - 12]
    sets["lowest in cell 0"] = GENES[first <= 12]
    return pd.DataFrame(
        [(name, f"G{gene}") for name, genes in sets.items() for gene in genes],
        columns=["source", "target"],
    )


def scores_by_definition(
    counts: np.ndarray, net: pd.DataFrame, n_up: int, tie_seed: int
) -> pd.DataFrame:
    """Count each set's genes among the 1, 2, ... n_up - 1 highest of each cell."""
    order = np.random.default_rng(tie_seed).permutation(counts.shape[1])
    columns = {}
    for name, rows in sorted(net.groupby("source").groups.items()):
        members = np.isin(NAMES, net.loc[rows, "target"])
        areas = []
        for cell in counts:
            # Python's sort is stable, so genes of equal count keep their order.
            ranked = sorted(order, key=lambda gene: -cell[gene])[: n_up - 1]
            areas.append(np.cumsum(members[ranked]).sum())
        largest = np.minimum(np.arange(1, n_up), members.sum()).sum()
        columns[name] = np.array(areas) / largest
    return pd.DataFrame(columns).astype(np.float32)


def test_scores_equal_those_of_bioconductor():
    # Bioconductor breaks ties at random, so the cells have none.
    path = Path(__file__).parent / "data" / "aucell" / "bioconductor_1_32_0_scores.csv"
    reference = pd.read_csv(path)
    assert sorted(reference["n_up"].unique()) == [20, 60, 300]

    for n_up, expected in reference.groupby("n_up"):
        scores = compute_aucell(
            cells_without_ties(), gene_names=NAMES, net=gene_sets(), tmin=1, n_up=n_up
        )
        assert scores.dtypes.eq(np.float32).all()
        assert scores.columns.tolist() == sorted(set(gene_sets()["source"]))
        pd.testing.assert_frame_equal(
            scores,
            expected[scores.columns].reset_index(drop=True),
            check_dtype=False,
            rtol=0,
            atol=3e-8,
        )


def test_tied_genes_are_ranked_in_one_seeded_order():
    rng = np.random.default_rng(1)
    # Few distinct counts, most of them zero, as in a droplet experiment.
    counts = rng.poisson(0.4, size=(12, 396))
    counts[3] = 0
    for n_up, tie_seed in ((20, 0), (20, 1), (200, 0), (396, 5)):
        scores = compute_aucell(
            counts,
            gene_names=NAMES,
            net=gene_sets(),
            tmin=1,
            n_up=n_up,
            tie_seed=tie_seed,
        )
        expected = scores_by_definition(counts, gene_sets(), n_up, tie_seed)
        # A cell without counts has no ranking and scores zero.
        expected.loc[3] = 0
        pd.testing.assert_frame_equal(scores, expected, check_exact=True)


def test_defaults_rank_among_5_percent_of_the_genes_and_leave_out_small_sets():
    scores = compute_aucell(cells_without_ties(), gene_names=NAMES, net=gene_sets())

    # 5% of 396 genes, rounded up, and at least five genes.
    expected = scores_by_definition(cells_without_ties(), gene_sets(), 20, 0)
    assert "S0" not in scores
    pd.testing.assert_frame_equal(scores, expected.drop(columns="S0"))


def test_scores_depend_on_neither_the_blocks_nor_the_type_of_the_counts():
    counts = np.random.default_rng(2).poisson(0.6, size=(17, 396))
    arguments = {"gene_names": NAMES, "net": gene_sets(), "tie_seed": 3}
    whole = compute_aucell(counts, **arguments)

    for sizes in ([17], [5, 0, 12], [1] * 17):
        blocks = np.split(counts, np.cumsum(sizes)[:-1])
        pd.testing.assert_frame_equal(
            compute_aucell(iter(blocks), **arguments), whole, check_exact=True
        )
    scaled = counts / 7
    for values in (
        counts.astype(np.uint8),
        counts.astype(np.float32),
        np.asfortranarray(counts),
        np.log1p(scaled),
        pd.DataFrame(counts).to_numpy(),
    ):
        pd.testing.assert_frame_equal(
            compute_aucell(values, **arguments), whole, check_exact=True
        )


def test_one_block_is_held_at_a_time():
    alive: list[weakref.ref] = []
    most_alive = 0

    def blocks():
        nonlocal most_alive
        for seed in range(4):
            most_alive = max(most_alive, sum(block() is not None for block in alive))
            block = np.random.default_rng(seed).poisson(1.0, size=(3, 396))
            alive.append(weakref.ref(block))
            yield block
            del block

    scores = compute_aucell(blocks(), gene_names=NAMES, net=gene_sets())

    assert len(scores) == 12
    assert len(alive) == 4
    assert most_alive == 0


def test_threads_change_no_score_and_the_callers_count_is_kept(monkeypatch):
    from cytearc.features.enrichment import aucell

    counts = np.random.default_rng(4).poisson(0.5, size=(40, 396))
    arguments = {"gene_names": NAMES, "net": gene_sets()}
    used = []
    score = aucell.score_aucell_block

    def counted(*args, **kwargs):
        used.append(numba.get_num_threads())
        return score(*args, **kwargs)

    monkeypatch.setattr(aucell, "score_aucell_block", counted)
    before = numba.get_num_threads()
    one = compute_aucell(counts, **arguments)
    two = compute_aucell(counts, nthreads=2, **arguments)

    pd.testing.assert_frame_equal(one, two, check_exact=True)
    assert used == [1, min(2, numba.config.NUMBA_NUM_THREADS)]
    assert numba.get_num_threads() == before


def test_genes_that_differ_only_in_case_stay_apart():
    # Drosophila has the factors dorsal, dl, and Delta, Dl.
    names = ["dl", "Dl", *NAMES]
    net = pd.DataFrame(
        {"source": ["lower", "upper", "other"], "target": ["dl", "Dl", "g7"]}
    )
    counts = np.zeros((2, len(names)))
    counts[0, 0] = counts[1, 1] = 5
    counts[:, names.index("G7")] = 9

    scores = compute_aucell(counts, gene_names=names, net=net, tmin=1, n_up=3)

    # A single gene scores 1 at the first rank and 1/2 at the second of two.
    assert scores.to_dict("list") == {
        "lower": [0.5, 0.0],
        "other": [1.0, 1.0],
        "upper": [0.0, 0.5],
    }


def test_numpy_integers_are_accepted():
    counts, net = cells_without_ties(), gene_sets()
    expected = compute_aucell(
        counts, gene_names=NAMES, net=net, tmin=6, n_up=30, tie_seed=2, nthreads=1
    )
    scores = compute_aucell(
        counts,
        gene_names=np.array(NAMES),
        net=net,
        tmin=np.int64(6),
        n_up=np.int32(30),
        tie_seed=np.uint8(2),
        nthreads=np.int16(1),
    )
    pd.testing.assert_frame_equal(scores, expected, check_exact=True)


@pytest.mark.parametrize(
    ("change", "error", "message"),
    [
        ({"tmin": 0}, ValueError, "tmin must be at least 1"),
        ({"tmin": 2.5}, TypeError, "tmin must be an integer"),
        ({"tmin": 500}, ValueError, "tmin=500"),
        ({"n_up": True}, TypeError, "n_up must be an integer"),
        ({"n_up": 397}, ValueError, "at most 396, got 397"),
        ({"tie_seed": -1}, ValueError, "tie_seed must be at least 0"),
        ({"nthreads": 0}, ValueError, "nthreads must be at least 1"),
        ({"gene_names": "G1"}, ValueError, "one name for each column"),
        ({"gene_names": NAMES[:-1]}, ValueError, "each of the 395 gene_names"),
        ({"gene_names": ["G1", *NAMES[:-1]]}, ValueError, "multiple active"),
        ({"counts": np.ones(396)}, ValueError, r"an array of shape \(396,\)"),
        ({"counts": [[1.0] * 396]}, TypeError, "iterable of them, not of a list"),
        (
            {"counts": csr_matrix(np.ones((2, 396)))},
            TypeError,
            "counts must be dense, not a sparse csr_matrix: with rows = counts",
        ),
        ({"counts": np.full((1, 396), np.nan)}, ValueError, "must be finite"),
        ({"counts": np.empty((0, 396))}, ValueError, "counts holds no cells"),
        ({"counts": iter([])}, ValueError, "counts holds no cells"),
    ],
)
def test_unusable_arguments_are_refused(change, error, message):
    arguments = {
        "counts": cells_without_ties(),
        "gene_names": NAMES,
        "net": gene_sets(),
        "ambiguous_targets": "error",
    } | change
    with pytest.raises(error, match=message):
        compute_aucell(arguments.pop("counts"), **arguments)


@pytest.mark.parametrize("form", ["bsr", "coo", "csc", "csr", "dia", "dok", "lil"])
def test_the_advice_for_sparse_counts_scores_every_sparse_format(form):
    dense, net = cells_without_ties(), gene_sets()
    counts = csr_matrix(dense).asformat(form)
    with pytest.raises(TypeError) as refused:
        compute_aucell(counts, gene_names=NAMES, net=net)
    advice = re.fullmatch(
        r"counts must be dense, .*: with rows = counts\.tocsr\(\), pass its cells in "
        r"dense blocks, such as (\(rows\[.*)",
        str(refused.value),
    )

    blocks = eval(advice[1], {"rows": counts.tocsr()})

    pd.testing.assert_frame_equal(
        compute_aucell(blocks, gene_names=NAMES, net=net),
        compute_aucell(dense, gene_names=NAMES, net=net),
    )


def test_the_defaults_are_those_of_the_stored_scores():
    stored = inspect.signature(ScoresAccessor.aucell).parameters
    of_arrays = inspect.signature(compute_aucell).parameters

    shared = [name for name in of_arrays if name in stored]
    assert {"tmin", "n_up", "tie_seed", "ambiguous_targets"} <= set(shared)
    for name in set(shared) - {"net", "nthreads"}:
        assert of_arrays[name].default == stored[name].default, name


def test_a_cell_without_counts_scores_0_for_every_set():
    counts = np.zeros((2, 396))
    counts[1] = cells_without_ties()[0]

    scores = compute_aucell(counts, gene_names=NAMES, net=gene_sets(), n_up=200)

    # By the order of ties alone, the first cell would score above 0.
    assert (scores.iloc[0] == 0).all() and (scores.iloc[1] > 0).any()


def test_scoring_cells_loads_no_storage_package():
    code = """
import sys

import numpy as np
import pandas as pd

STORAGE = {"zarr", "numcodecs", "fsspec", "obstore", "huggingface_hub"}


def loaded():
    return sorted(STORAGE & {name.split(".")[0] for name in sys.modules})


from cytearc.regulons import compute_aucell

print("import", loaded())
net = pd.DataFrame({"source": ["A", "A"], "target": ["x", "y"]})
compute_aucell(np.eye(3), gene_names=["x", "y", "z"], net=net, tmin=2)
print("call", loaded())
import cytearc.features.enrichment.results

print("results", loaded())
"""
    result = subprocess.run(
        [sys.executable, "-c", code], check=True, capture_output=True, text=True
    )

    lines = [line for line in result.stdout.splitlines() if re.search(r"\[.*\]$", line)]
    assert lines[:2] == ["import []", "call []"]
    # The stored scores do load Zarr, so the check sees a package that loads.
    assert lines[2].startswith("results [") and "'zarr'" in lines[2]
