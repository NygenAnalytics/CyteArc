import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.spatial.distance import jensenshannon
from scipy.stats import fisher_exact
from sklearn.metrics import adjusted_rand_score

from cytearc import clustering
from cytearc.regulons import programs as programs_module
from cytearc.regulons.programs import (
    GENE_STATUSES,
    GeneProgramParameters,
    closest_programs,
    coexpression_links,
    gene_programs,
    program_regulators,
    program_scores,
    set_overlaps,
)
from cytearc.regulons.specificity import (
    activity_correlation,
    connection_specificity,
    regulon_modules,
    regulon_specificity,
)
from tests.perturbation_helpers import use_python_kernels
from tests.regulon_helpers import csi_by_definition, rss_by_definition


def _planted(seed=0, n_samples=200, per_program=25):
    rng = np.random.default_rng(seed)
    factors = rng.normal(size=(n_samples, 3))
    blocks = []
    truth = []
    for program in range(3):
        loadings = rng.uniform(0.7, 1.3, size=per_program)
        blocks.append(
            factors[:, [program]] * loadings
            + rng.normal(0, 0.5, (n_samples, per_program))
        )
        truth += [program] * per_program
    noise = rng.normal(size=(n_samples, 30))
    values = np.hstack(blocks + [noise])
    names = [f"G{i}" for i in range(values.shape[1])]
    return pd.DataFrame(values, columns=names), names, np.asarray(truth), factors


def test_gene_programs_recover_planted_programs():
    profiles, names, truth, factors = _planted()

    programs = gene_programs(
        profiles, parameters=GeneProgramParameters(nNeighbors=10, minSize=10)
    )

    assigned = programs.set_index("target")["source"]
    planted = [name for name in names[: len(truth)]]
    found = assigned.reindex(planted).fillna("none").to_numpy()
    assert adjusted_rand_score(truth, found) > 0.9
    # Uncorrelated genes stay unassigned.
    assert not set(programs["target"]) & set(names[len(truth) :])
    assert programs["source"].nunique() == 3
    assert programs["membership"].min() > 0.5
    scores = program_scores(profiles, programs)
    assert scores.index.equals(profiles.index)
    best = scores.corrwith(pd.Series(factors[:, 0])).abs().max()
    assert best > 0.95


def test_gene_programs_find_none_in_noise_at_metacell_scale():
    # Few samples make chance correlations strong; nearest-neighbor graphs of
    # noise genes must still not pass as programs.
    for samples in (30, 50, 120):
        profiles = np.random.default_rng(samples).standard_normal((samples, 1500))
        programs = gene_programs(
            pd.DataFrame(profiles, columns=[f"G{i}" for i in range(1500)])
        )
        assert programs.empty


@pytest.mark.parametrize(
    ("profiles", "limit", "message"),
    [
        (pd.DataFrame(np.ones((5, 2)), columns=["a", "a"]), None, "unique"),
        (pd.DataFrame(np.ones((5, 2)), columns=["a", "a"]), 0.85, "unique"),
        (pd.DataFrame(np.ones((3, 2)), columns=["a", "b"]), None, "four samples"),
        (pd.DataFrame(np.ones((3, 2)), columns=["a", "b"]), 0.85, "four samples"),
        # Constant genes are skipped, which leaves none to link.
        (pd.DataFrame(np.ones((5, 2)), columns=["a", "b"]), None, "varying genes"),
    ],
)
def test_gene_programs_validates_inputs(profiles, limit, message):
    parameters = GeneProgramParameters(maxProgramCorrelation=limit)
    with pytest.raises(ValueError, match=message):
        gene_programs(profiles, parameters=parameters)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"nNeighbors": 0}, "nNeighbors"),
        ({"minCorrelation": 1.0}, "minCorrelation"),
        ({"minMembership": 1.0}, "minMembership"),
        ({"alpha": 0.0}, "alpha"),
        ({"resolution": 0.0}, "resolution"),
        ({"maxProgramCorrelation": 0.0}, "maxProgramCorrelation"),
        ({"maxProgramCorrelation": 1.0}, "maxProgramCorrelation"),
        ({"maxProgramCorrelation": float("nan")}, "maxProgramCorrelation"),
    ],
)
def test_gene_program_parameters_reject_invalid_settings(kwargs, message):
    with pytest.raises(ValueError, match=message):
        GeneProgramParameters(**kwargs)


def _reference_profiles():
    """Sixty samples of 140 genes that follow five factors, whose programs CyteArc 1.9.0 saved."""
    # RandomState keeps its stream across NumPy releases.
    rng = np.random.RandomState(11)
    factors = rng.standard_normal((60, 5))
    loadings = np.zeros((5, 140))
    planted = (
        (0, 40, 0.5),
        (40, 70, 0.6),
        (70, 90, 0.7),
        (90, 102, 0.8),
        (102, 108, 0.9),
    )
    for program, (start, stop, lowest) in enumerate(planted):
        loadings[program, start:stop] = np.linspace(0.95, lowest, stop - start)
    # Genes between two programs, and one that is the same everywhere.
    loadings[0, 40:44] = 0.5
    values = factors @ loadings + rng.standard_normal((60, 140)) * 0.6
    values[:, 139] = 2.0
    return pd.DataFrame(np.round(values, 6), columns=[f"G{i}" for i in range(140)])


@pytest.mark.parametrize(
    ("run", "parameters"),
    [
        ("default", GeneProgramParameters()),
        # Fine settings split the planted programs, so every link counts.
        ("fine", GeneProgramParameters(resolution=2.5, nNeighbors=6, minSize=4)),
    ],
)
def test_gene_programs_equal_those_of_earlier_releases(run, parameters):
    saved = pd.read_csv(Path(__file__).parent / "data/gene_programs/programs_1_9_0.csv")
    saved = saved[saved["run"] == run].drop(columns="run").reset_index(drop=True)

    programs = gene_programs(_reference_profiles(), parameters=parameters)

    pd.testing.assert_frame_equal(
        programs.astype({"source": "str", "target": "str"}),
        saved.astype({"source": "str", "target": "str"}),
        rtol=0,
        atol=1e-9,
    )


def test_gene_programs_skip_constant_genes_whatever_their_value():
    # The mean of a column of 0.1 is not 0.1 in binary, which leaves rounding.
    rng = np.random.default_rng(0)
    profiles = pd.DataFrame(rng.normal(size=(117, 60))).add_prefix("G")
    for index in range(15):
        profiles[f"constant{index}"] = 0.1

    assert gene_programs(profiles).empty
    links = coexpression_links(profiles)
    assert not links["gene_1"].str.startswith("constant").any()
    assert not links["gene_2"].str.startswith("constant").any()


# As many programs as have distinct average profiles

_DISTINCT = GeneProgramParameters(maxProgramCorrelation=0.85)


def _planted_counts(sizes, n_samples=120, unprogrammed=0, seed=0):
    """Return log profiles of simulated counts, and the program of each gene.

    The genes of a program follow one activity over the groups of cells, each
    by its own degree and from its own level, and -1 marks those of none.
    """
    rng = np.random.default_rng(seed)
    truth = np.repeat(np.arange(len(sizes) + 1), [*sizes, unprogrammed])
    truth = rng.permutation(np.where(truth < len(sizes), truth, -1))
    activities = rng.normal(size=(n_samples, len(sizes)))
    degrees = np.where(truth >= 0, rng.uniform(0.3, 0.8, len(truth)), 0.0)
    levels = activities[:, truth] * degrees
    levels += rng.normal(0, 0.15, size=levels.shape)
    levels += np.log(20) + rng.normal(-0.72, 1.2, len(truth))
    depths = rng.lognormal(0, 0.4, size=(n_samples, 1))
    counts = rng.poisson(np.exp(levels) * depths)
    names = [f"G{index}" for index in range(len(truth))]
    return pd.DataFrame(np.log1p(counts / depths), columns=names), pd.Series(
        truth, index=names
    )


@pytest.mark.parametrize(
    ("sizes", "n_samples", "unprogrammed"),
    [
        ([20] * 4, 60, 0),
        ([60] * 5, 200, 0),
        ([200, 100, 50, 30, 20], 120, 50),
        ([300] * 6 + [40], 120, 200),
        # 2% of the genes are 60, four times the smallest program.
        ([900, 800, 700, 585, 15], 120, 0),
        # Few samples, in which genes also correlate by chance.
        ([900, 800, 700, 585, 15], 60, 0),
        pytest.param(
            [1500, 1200, 1000, 1500, 900, 1100, 800, 1985, 15],
            120,
            0,
            marks=pytest.mark.slow,
        ),
        pytest.param(
            [3000, 2500, 2000, 60, 40, 30, 25, 20, 20, 15, 15],
            300,
            2000,
            marks=pytest.mark.slow,
        ),
    ],
)
def test_as_many_programs_are_found_as_were_planted(sizes, n_samples, unprogrammed):
    profiles, truth = _planted_counts(sizes, n_samples, unprogrammed, seed=2)

    programs = gene_programs(profiles, parameters=_DISTINCT, nthreads=2)

    planted = truth[programs["target"]].to_numpy()
    found = pd.crosstab(programs["source"], planted)
    assert len(found) == len(sizes)
    # Each holds most genes of one planted program, and no others.
    assert ((found > 0).sum(axis=1) == 1).all()
    assert sorted(found.columns) == list(range(len(sizes)))
    assert (found.max() >= 0.8 * np.asarray(sizes)).all()
    numbered = programs["source"].value_counts().loc[programs["source"].unique()]
    assert list(numbered.index) == [f"P{rank}" for rank in range(1, len(sizes) + 1)]
    assert numbered.is_monotonic_decreasing


@pytest.mark.parametrize(
    ("n_samples", "n_genes"), [(12, 300), (40, 1500), (150, 100), (200, 1000)]
)
def test_noise_holds_no_distinct_programs(n_samples, n_genes):
    noise = np.random.default_rng(n_samples).normal(size=(n_samples, n_genes))

    programs = gene_programs(pd.DataFrame(noise).add_prefix("G"), parameters=_DISTINCT)

    assert programs.empty
    assert list(programs.columns) == ["source", "target", "membership"]


def _gradual_profiles():
    """Genes that turn evenly from one factor to the next, without any gaps."""
    rng = np.random.default_rng(3)
    angles = np.linspace(0, np.pi, 600)
    factors = rng.normal(size=(150, 2))
    values = np.outer(factors[:, 0], np.cos(angles))
    values += np.outer(factors[:, 1], np.sin(angles))
    values += 0.3 * rng.normal(size=values.shape)
    return pd.DataFrame(values).add_prefix("G")


@pytest.mark.parametrize("shape", ["separate", "gradual"])
def test_distinct_programs_ignore_the_order_of_the_genes_and_the_threads(shape):
    if shape == "separate":
        profiles, _ = _planted_counts([400, 300, 200, 85, 15], unprogrammed=100)
    else:
        # Where the search starts decides where one program ends and the next
        # begins.
        profiles = _gradual_profiles()
    # Two genes that no comparison of values tells apart.
    profiles["copy"] = profiles["G0"]
    expected = gene_programs(profiles, parameters=_DISTINCT)

    rng = np.random.default_rng(1)
    for nthreads in (1, 2, 4):
        shuffled = profiles[rng.permutation(profiles.columns)]
        programs = gene_programs(shuffled, parameters=_DISTINCT, nthreads=nthreads)
        pd.testing.assert_frame_equal(programs, expected, check_exact=True)


def test_distinct_programs_ignore_the_names_of_the_genes():
    profiles = _gradual_profiles()
    expected = gene_programs(profiles, parameters=_DISTINCT)
    names = np.random.default_rng(1).permutation(profiles.columns)

    programs = gene_programs(profiles.set_axis(names, axis=1), parameters=_DISTINCT)

    programs["target"] = programs["target"].map(
        dict(zip(names, profiles.columns, strict=True))
    )
    pd.testing.assert_frame_equal(programs, expected, check_exact=True)


def test_distinct_programs_ignore_how_the_profiles_are_stored():
    profiles = _gradual_profiles()
    by_row, by_column = (
        pd.DataFrame(
            np.array(profiles, order=order),
            index=profiles.index,
            columns=profiles.columns,
            copy=False,
        )
        for order in ("C", "F")
    )
    assert by_row.to_numpy().flags.c_contiguous
    assert by_column.to_numpy().flags.f_contiguous

    pd.testing.assert_frame_equal(
        gene_programs(by_row, parameters=_DISTINCT),
        gene_programs(by_column, parameters=_DISTINCT),
        check_exact=True,
    )


@pytest.mark.parametrize("change", ["scale and level", "samples", "rounding"])
def test_distinct_programs_ignore_what_correlations_ignore(change):
    profiles = _gradual_profiles()
    expected = gene_programs(profiles, parameters=_DISTINCT)
    rng = np.random.default_rng(2)
    # Standardized profiles all have the same sum and the same variance.
    changed = (profiles - profiles.mean()) / profiles.std()
    if change == "scale and level":
        changed = changed * rng.uniform(0.1, 10, 600) + rng.normal(0, 5, 600)
    elif change == "samples":
        changed = changed.iloc[rng.permutation(150)]
    else:
        changed = changed * (1 + 1e-13 * rng.normal(size=changed.shape))

    programs = gene_programs(changed, parameters=_DISTINCT)

    pd.testing.assert_frame_equal(programs, expected)


def _memberships_by_definition(profiles, programs):
    """Correlate each gene with the mean standardized profile of its program's others."""
    memberships = []
    for _, genes in programs.groupby("source", sort=False)["target"]:
        shapes = ((profiles - profiles.mean()) / profiles.std())[genes].to_numpy()
        for own in range(shapes.shape[1]):
            others = np.delete(shapes, own, axis=1).mean(axis=1)
            memberships.append(np.corrcoef(shapes[:, own], others)[0, 1])
    return memberships


def _average_correlations(profiles, programs):
    shapes = (profiles - profiles.mean()) / profiles.std()
    averages = [
        shapes[genes].mean(axis=1) for _, genes in programs.groupby("source")["target"]
    ]
    correlations = np.corrcoef(averages)
    return correlations[np.triu_indices(len(averages), 1)]


def test_the_limit_sets_how_alike_programs_may_be():
    profiles = _gradual_profiles()

    counts, most_alike = [], []
    for limit in (0.3, 0.7, 0.95):
        # Links to all 600 genes cannot be made, so no small programs are added.
        parameters = GeneProgramParameters(maxProgramCorrelation=limit, nNeighbors=600)
        programs = gene_programs(profiles, parameters=parameters)
        counts.append(programs["source"].nunique())
        most_alike.append(_average_correlations(profiles, programs).max())
        # Genes that follow two joined programs weakly have left them.
        np.testing.assert_allclose(
            programs["membership"], _memberships_by_definition(profiles, programs)
        )

    assert counts[0] < counts[1] < counts[2]
    # Without gaps between the genes, programs are added up to the limit.
    assert most_alike[0] <= 0.3 < most_alike[1] <= 0.7
    assert 0.85 < most_alike[2] <= 0.95


# A module that no gene follows has no average to compare.
@pytest.mark.filterwarnings("error::RuntimeWarning")
@pytest.mark.parametrize("unprogrammed", [50, 8])
def test_members_follow_the_other_genes_of_their_program(unprogrammed):
    # Fifty genes of no program form a module that no gene follows, and eight
    # are spread over the others, whose averages they must not change.
    profiles, truth = _planted_counts([200, 100, 50, 30, 20], 120, unprogrammed, seed=4)

    programs = gene_programs(profiles, parameters=_DISTINCT)

    assert (truth[programs["target"]] >= 0).all()
    for _, program in programs.groupby("source"):
        assert program["membership"].is_monotonic_decreasing
    np.testing.assert_allclose(
        programs["membership"], _memberships_by_definition(profiles, programs)
    )
    # The least that 408 genes over 120 samples ask for.
    assert programs["membership"].min() >= np.tanh(3.66 / np.sqrt(117))
    status = closest_programs(profiles, programs, parameters=_DISTINCT)
    grouped = status[status["status"] == "grouped"].set_index("gene")
    np.testing.assert_allclose(
        grouped.loc[programs["target"], "correlation"], programs["membership"]
    )


def _shared_factor_profiles(shared):
    """Two programs of 300 genes, 30 of each also following a third factor by ``shared``."""
    rng = np.random.default_rng(5)
    factors = rng.normal(size=(200, 3))
    own = np.repeat([0, 1], 300)
    values = factors[:, own] + 0.3 * rng.normal(size=(200, 600))
    follows = np.r_[0:30, 300:330]
    values[:, follows] += shared * factors[:, [2]]
    return pd.DataFrame(values).add_prefix("G"), follows


@pytest.mark.parametrize(("shared", "count"), [(0.6, 2), (3.0, 3)])
def test_genes_leave_their_program_for_one_that_they_follow_more_closely(shared, count):
    profiles, follows = _shared_factor_profiles(shared)

    programs = gene_programs(profiles, parameters=_DISTINCT)

    # What the genes of two programs share is a program of its own only where
    # it shapes their profiles more than their programs do.
    assert programs["source"].nunique() == count
    sets = programs.groupby("source")["target"].apply(frozenset).tolist()
    assert (frozenset(f"G{index}" for index in follows) in sets) == (count == 3)


def test_genes_join_a_small_program_for_what_their_own_leaves_unexplained():
    # Forty genes follow the large program weakly, and hold a little of what the
    # genes of the small one share beyond it.
    rng = np.random.default_rng(2)
    factors = np.linalg.qr(rng.normal(size=(150, 2)))[0] * np.sqrt(150)
    shares = np.repeat([[0.8, 0], [0.6, 0.6], [0.35, 0.25]], [3000, 15, 40], axis=0)
    noise = rng.normal(size=(150, 3055)) * np.sqrt(1 - (shares**2).sum(axis=1))
    profiles = pd.DataFrame(factors @ shares.T + noise).add_prefix("G")

    programs = gene_programs(profiles, parameters=_DISTINCT)

    large, small = (group for _, group in programs.groupby("source")["target"])
    assert (
        {f"G{i}" for i in range(3000, 3015)} < set(small) < set(profiles.columns[3000:])
    )
    values = (profiles - profiles.mean()) / profiles.std()
    average = values[large].mean(axis=1)
    beyond = values[small].sub(
        np.outer(average, average @ values[small]) / (average @ average)
    )
    beyond /= beyond.std()
    shared = [
        beyond[gene].corr(beyond.drop(columns=gene).mean(axis=1)) for gene in small
    ]
    # The least that 3,055 genes over 150 samples ask for.
    assert min(shared) >= np.tanh(4.154 / np.sqrt(147)) - 0.005


@pytest.mark.parametrize("seed", [1, 2])
def test_genes_alike_to_a_program_join_it_when_too_few_for_their_own(seed):
    # The search groups nine genes that follow the large program with nine weak
    # ones, so that their average is distinct. The weak ones follow no program,
    # and without them the nine are too few for one and alike to the large one.
    rng = np.random.default_rng(seed)
    factors = np.linalg.qr(rng.normal(size=(200, 2)))[0] * np.sqrt(200)
    shares = np.repeat([[0.9, 0], [0.87, 0.42], [0, 0.25]], [100, 9, 9], axis=0)
    noise = rng.normal(size=(200, 118)) * np.sqrt(1 - (shares**2).sum(axis=1))
    profiles = pd.DataFrame(factors @ shares.T + noise).add_prefix("G")

    programs = gene_programs(profiles, parameters=_DISTINCT)

    assert programs["source"].unique().tolist() == ["P1"]
    assert set(programs["target"]) == set(profiles.columns[:109])


def _profiles_with_pathways(seed):
    """Three large programs, and the genes of a small one among those of the first.

    Each gene also follows one of twelve pathways that run across the three
    programs, so what its program leaves of it is linked to other genes.
    """
    rng = np.random.default_rng(seed)
    factors, pathways = rng.normal(size=(200, 3)), rng.normal(size=(200, 12))
    values = factors[:, np.arange(1500) % 3]
    values = values + 0.4 * pathways[:, rng.integers(0, 12, 1500)]
    values += 0.5 * rng.normal(size=values.shape)
    small = np.arange(0, 42, 3)
    values[:, small] = factors[:, [0]] + 0.5 * pathways[:, [0]]
    values[:, small] += 0.7 * rng.normal(size=(200, 1))
    values[:, small] += 0.3 * rng.normal(size=(200, 14))
    return pd.DataFrame(values).add_prefix("G"), frozenset(f"G{i}" for i in small)


@pytest.mark.parametrize("seed", [6, 7])
def test_a_small_program_is_found_where_every_gene_is_linked(seed):
    profiles, small = _profiles_with_pathways(seed)

    programs = gene_programs(profiles, parameters=_DISTINCT)

    sets = programs.groupby("source")["target"].apply(frozenset).tolist()
    assert len(sets) == 4
    assert small in sets
    # Its genes follow the large program too, but are in one program only.
    assert programs["target"].is_unique


@pytest.mark.parametrize(
    ("shared", "min_size", "sizes"),
    [
        (0.0, 6, [300, 294, 6]),
        (0.0, 7, [300, 300]),
        # Six more genes are linked to the six, but follow the large program more
        # closely, which leaves too few.
        (0.2, 10, [300, 300]),
    ],
)
def test_genes_too_few_for_a_program_stay_in_the_larger_one(shared, min_size, sizes):
    rng = np.random.default_rng(5)
    factors = rng.normal(size=(200, 3))
    values = factors[:, np.repeat([0, 1], 300)] + 0.3 * rng.normal(size=(200, 600))
    values[:, :6] += 1.5 * factors[:, [2]]
    values[:, 6:12] += shared * factors[:, [2]]
    profiles = pd.DataFrame(values).add_prefix("G")
    parameters = GeneProgramParameters(maxProgramCorrelation=0.85, minSize=min_size)

    programs = gene_programs(profiles, parameters=parameters)

    assert programs["source"].value_counts().tolist() == sizes


def test_the_search_for_small_programs_takes_the_seed_and_the_neighbors(monkeypatch):
    partition = clustering.leiden_membership
    calls = []

    def recorded(graph, resolution, seed, **options):
        calls.append((graph, seed))
        return partition(graph, resolution, seed, **options)

    monkeypatch.setattr(clustering, "leiden_membership", recorded)
    profiles, _ = _profiles_with_pathways(6)

    for n_neighbors, seed in ((2, 5), (40, 6)):
        parameters = GeneProgramParameters(
            maxProgramCorrelation=0.85, nNeighbors=n_neighbors, seed=seed
        )
        gene_programs(profiles, parameters=parameters)

    (few, first), (many, second) = calls
    assert (first, second) == (5, 6)
    # Every gene has a link, which counts once for each of its two genes.
    assert 1500 <= few.nnz <= 2 * 2 * 1500 < many.nnz <= 2 * 40 * 1500


@pytest.mark.parametrize(("limit", "sizes"), [(0.85, [1037]), (0.95, [1022, 18])])
def test_a_small_program_that_is_too_alike_joins_the_other(limit, sizes):
    rng = np.random.default_rng(6)
    factors = rng.normal(size=(200, 2))
    values = factors[:, [0]] + 0.3 * rng.normal(size=(200, 1040))
    # The average of the first eighteen genes correlates by 0.9 with that of the
    # others, which three of the eighteen do not follow.
    values[:, :15] += 0.45 * factors[:, [1]]
    values[:, 15:18] += 0.6 * factors[:, [1]] - 0.9 * factors[:, [0]]
    profiles = pd.DataFrame(values).add_prefix("G")

    parameters = GeneProgramParameters(maxProgramCorrelation=limit)
    programs = gene_programs(profiles, parameters=parameters)

    assert programs["source"].value_counts().tolist() == sizes
    weak = programs["target"].isin(["G15", "G16", "G17"])
    assert weak.sum() == (3 if len(sizes) == 2 else 0)
    # Memberships do not count the genes that left the joined program.
    np.testing.assert_allclose(
        programs["membership"], _memberships_by_definition(profiles, programs)
    )


def test_a_program_is_not_split_into_halves_below_the_least_size():
    rng = np.random.default_rng(0)
    factors = rng.normal(size=(120, 4))
    values = factors[:, np.repeat([0, 1, 2], [140, 140, 16])]
    # The sixteen genes of the third program lean to two sides, eight to each.
    values[:, 280:] += 0.3 * factors[:, [3]] * np.tile([1, -1], 8)
    values += 0.4 * rng.normal(size=values.shape)

    programs = gene_programs(pd.DataFrame(values).add_prefix("G"), parameters=_DISTINCT)

    assert programs["source"].value_counts().tolist() == [140, 140, 16]


@pytest.mark.parametrize(
    ("settings", "least"),
    [
        ({"minMembership": 0.7}, 0.7),
        # The normal quantile of 1e-9 / 300 is 6.86.
        ({"alpha": 1e-9}, np.tanh(6.86 / np.sqrt(117))),
    ],
)
def test_distinct_programs_hold_the_genes_that_follow_them_closely(settings, least):
    profiles, _ = _planted_counts([140, 100, 60], n_samples=120)
    parameters = GeneProgramParameters(maxProgramCorrelation=0.85, **settings)
    loose = gene_programs(profiles, parameters=_DISTINCT)

    strict = gene_programs(profiles, parameters=parameters)

    assert strict["source"].nunique() == loose["source"].nunique() == 3
    assert loose["membership"].min() < least <= strict["membership"].min()
    # The genes that were left out follow even their closest program too weakly.
    # A few just reach the least, now that weaker genes have left the program.
    fit = closest_programs(profiles, strict, parameters=parameters)
    left_out = fit.loc[fit["status"] != "grouped", "correlation"]
    assert len(left_out) == 300 - len(strict)
    assert left_out.max() < least + 0.01


def test_no_gene_follows_a_program_perfectly():
    profiles, _ = _planted_counts([40, 30], n_samples=80)

    # So small a level asks for a correlation that rounds to one.
    parameters = GeneProgramParameters(maxProgramCorrelation=0.85, alpha=1e-300)

    assert gene_programs(profiles, parameters=parameters).empty


def test_distinct_programs_of_few_genes():
    profiles, _ = _planted_counts([12], n_samples=80)

    programs = gene_programs(profiles, parameters=_DISTINCT)

    assert set(programs["target"]) == set(profiles.columns)
    assert (programs["source"] == "P1").all()
    # Fewer genes than a program holds, or none that varies.
    assert gene_programs(profiles.iloc[:, :9], parameters=_DISTINCT).empty
    assert gene_programs(profiles * 0.0, parameters=_DISTINCT).empty


def test_distinct_programs_skip_constant_genes_and_refuse_missing_values():
    profiles, _ = _planted_counts([40, 30], n_samples=80)
    expected = gene_programs(profiles, parameters=_DISTINCT)
    # The weakest gene would not follow its program closely enough among 5,070.
    assert expected["membership"].min() < np.tanh(4.27 / np.sqrt(77))

    constant = pd.DataFrame(0.1, index=profiles.index, columns=range(5000))
    constant = constant.add_prefix("constant")
    with_constant = pd.concat(
        [profiles.iloc[:, :3], constant, profiles.iloc[:, 3:]], axis=1
    )

    programs = gene_programs(with_constant, parameters=_DISTINCT)
    pd.testing.assert_frame_equal(programs, expected)
    profiles.loc[0, "G5"] = np.nan
    with pytest.raises(ValueError, match="G5"):
        gene_programs(profiles, parameters=_DISTINCT)


@pytest.mark.parametrize(
    ("n_samples", "n_genes"), [(40, 200), (100, 200), (300, 60), (300, 2000)]
)
def test_reduced_profiles_keep_the_distances_between_genes(n_samples, n_genes):
    rng = np.random.default_rng(7)
    # Sixty factors without noise, which a hundred components hold.
    values = rng.normal(size=(n_samples, 60)) @ rng.normal(size=(60, n_genes))
    unit, _ = programs_module._standardize(values)

    reduced = programs_module._leading_coordinates(unit)

    assert reduced.shape[1] <= 101
    np.testing.assert_allclose(reduced.sum(axis=1), 0.0, atol=1e-9)
    np.testing.assert_allclose(
        reduced[:50] @ reduced[:50].T / n_samples,
        np.corrcoef(values[:, :50], rowvar=False),
        atol=1e-9,
    )


def _links_by_definition(profiles, n_neighbors, least):
    """Rank every correlation of every gene, one gene at a time."""
    correlation = profiles.corr().to_numpy()
    names = list(profiles.columns)
    links = {}
    for gene in range(len(names)):
        others = [other for other in range(len(names)) if other != gene]
        others.sort(key=lambda other: -correlation[gene, other])
        for other in others[:n_neighbors]:
            if correlation[gene, other] >= least:
                pair = (names[min(gene, other)], names[max(gene, other)])
                links[pair] = correlation[gene, other]
    return links


@pytest.mark.parametrize(("n_neighbors", "least"), [(15, 0.2), (3, 0.0), (8, 0.55)])
@pytest.mark.parametrize("block_size", [1, 7, 2048])
def test_coexpression_links_join_each_gene_to_its_most_correlated(
    n_neighbors, least, block_size
):
    profiles = _planted(seed=3, n_samples=40, per_program=12)[0]
    expected = _links_by_definition(profiles, n_neighbors, least)

    links = coexpression_links(
        profiles,
        parameters=GeneProgramParameters(nNeighbors=n_neighbors, minCorrelation=least),
        block_size=block_size,
    )

    assert list(links.columns) == ["gene_1", "gene_2", "correlation"]
    pairs = list(zip(links["gene_1"], links["gene_2"], strict=True))
    # Each pair is listed once, its genes in the order of the profiles.
    assert len(set(pairs)) == len(pairs)
    assert set(pairs) == set(expected)
    np.testing.assert_allclose(
        links["correlation"], [expected[pair] for pair in pairs], rtol=1e-12
    )
    assert links["correlation"].is_monotonic_decreasing


def test_coexpression_links_hold_the_graph_that_gene_programs_partitions():
    from scipy.sparse import coo_matrix

    from cytearc.clustering import leiden_membership

    profiles = _reference_profiles()
    parameters = GeneProgramParameters(resolution=2.5, nNeighbors=6, minSize=4)
    position = {gene: index for index, gene in enumerate(profiles.columns)}

    links = coexpression_links(profiles, parameters=parameters)
    first = links["gene_1"].map(position).to_numpy(dtype=np.int64)
    second = links["gene_2"].map(position).to_numpy(dtype=np.int64)
    graph = coo_matrix((links["correlation"], (first, second)), shape=(139, 139))
    labels = leiden_membership((graph + graph.T).tocsr(), 2.5, 0)

    # Each program is one community of the links, without its weakest genes.
    programs = gene_programs(profiles, parameters=parameters)
    for _, program in programs.groupby("source"):
        community = {labels[position[gene]] for gene in program["target"]}
        assert len(community) == 1
    assert programs["source"].nunique() == 11


def test_coexpression_links_can_be_none():
    rng = np.random.default_rng(0)
    profiles = pd.DataFrame(rng.normal(size=(200, 30))).add_prefix("G")

    links = coexpression_links(
        profiles, parameters=GeneProgramParameters(minCorrelation=0.9)
    )

    assert links.empty
    assert list(links.columns) == ["gene_1", "gene_2", "correlation"]


def _program_table(**genes):
    return pd.DataFrame(
        [(program, gene) for program, held in genes.items() for gene in held],
        columns=["source", "target"],
    )


def test_closest_programs_look_up_every_gene():
    profiles, names, truth, _ = _planted(seed=5)
    parameters = GeneProgramParameters(nNeighbors=10)
    profiles["flat"] = 0.1
    # A gene that the programs are found without, though it follows the first.
    given = [gene for gene in names if gene != "G0"]
    programs = gene_programs(profiles[given], parameters=parameters)

    fit = closest_programs(
        profiles, programs, candidates=given, parameters=parameters
    ).set_index("gene")

    assert list(fit.index) == list(profiles.columns)
    assert list(fit.columns) == ["program", "closest_program", "correlation", "status"]
    held = programs.set_index("target")
    grouped = fit.loc[held.index]
    assert (grouped["status"] == "grouped").all()
    assert grouped["program"].tolist() == held["source"].tolist()
    # Each planted gene follows its own program, about as closely as
    # gene_programs found, which judged the genes before it dropped weak ones.
    assert len(held) == len(truth) - 1
    assert grouped["closest_program"].tolist() == held["source"].tolist()
    np.testing.assert_allclose(grouped["correlation"], held["membership"], atol=0.01)
    # The gene left out follows the program of the genes planted with it.
    assert fit.loc["G0", "status"] == "not_candidate"
    assert pd.isna(fit.loc["G0", "program"])
    assert fit.loc["G0", "closest_program"] == held.loc["G1", "source"]
    assert fit.loc["G0", "correlation"] > 0.8
    assert fit.loc["flat", "status"] == "constant"
    assert fit.loc["flat", ["program", "closest_program", "correlation"]].isna().all()
    noise = fit.loc[names[len(truth) :]]
    assert (noise["status"] == "weak").all()
    assert noise["program"].isna().all()
    # Genes of no program correlate with the scores that program_scores gives.
    scores = program_scores(profiles, programs)
    for gene, row in noise.iterrows():
        expected = scores.corrwith(profiles[gene])
        assert row["closest_program"] == expected.idxmax()
        assert row["correlation"] == pytest.approx(expected.max())


def test_closest_programs_leave_a_gene_out_of_its_own_program():
    rng = np.random.default_rng(8)
    profiles = pd.DataFrame(rng.normal(size=(30, 6)), columns=list("abcdef"))
    programs = _program_table(P1=["a", "b", "c"], P2=["d", "e"])
    standard = (profiles - profiles.mean()) / profiles.std()

    fit = closest_programs(profiles, programs).set_index("gene")

    for gene in profiles.columns:
        expected = {}
        for program, members in programs.groupby("source")["target"]:
            others = [member for member in members if member != gene]
            expected[program] = np.corrcoef(
                profiles[gene], standard[others].mean(axis=1)
            )[0, 1]
        best = max(expected, key=expected.get)
        assert fit.loc[gene, "closest_program"] == best
        assert fit.loc[gene, "correlation"] == pytest.approx(expected[best])


def test_closest_programs_say_which_genes_a_program_missed():
    signal = np.random.default_rng(2).normal(size=(40, 2))
    profiles = pd.DataFrame(
        {f"a{i}": signal[:, 0] + 0.01 * i * signal[:, 1] for i in range(5)}
    )
    profiles["b"] = signal[:, 1]
    programs = _program_table(P1=["a0", "a1", "a2", "a3"])

    fit = closest_programs(profiles, programs).set_index("gene")

    assert fit.loc["a4", "status"] == "missed"
    assert fit.loc["a4", "closest_program"] == "P1"
    assert fit.loc["b", "status"] == "weak"
    # A stricter least membership turns the same fit into a weak one.
    strict = GeneProgramParameters(minMembership=0.9999999)
    fit = closest_programs(profiles, programs, parameters=strict).set_index("gene")
    assert fit.loc["a4", "status"] == "weak"


def test_closest_programs_ask_the_least_membership_of_gene_programs():
    # With ten samples, chance alone reaches 0.3, and alpha sets the limit:
    # the correlation whose Fisher z is the normal quantile of alpha over the
    # number of candidates, over the root of seven.
    from scipy.stats import norm

    rng = np.random.default_rng(4)
    direction, other = np.linalg.qr(
        np.column_stack([np.ones(10), rng.normal(size=(10, 2))])
    )[0][:, 1:].T
    limit = np.tanh(norm.isf(0.05 / 6) / np.sqrt(7))
    assert limit > 0.3

    def follows(correlation):
        return correlation * direction + np.sqrt(1 - correlation**2) * other

    profiles = pd.DataFrame(
        {
            "a": direction,
            "b": 2 * direction,
            "above": follows(limit + 1e-6),
            "below": follows(limit - 1e-6),
            "noise": other,
            "flat": np.ones(10),
            "anti": -other,
        }
    )
    programs = _program_table(P1=["a", "b"])

    # Constant genes do not count towards the candidates, six of which vary.
    fit = closest_programs(profiles, programs).set_index("gene")
    assert fit["status"].to_dict() == {
        "a": "grouped",
        "b": "grouped",
        "above": "missed",
        "below": "weak",
        "noise": "weak",
        "flat": "constant",
        "anti": "weak",
    }
    # With fewer candidates the same correlation is less likely by chance.
    fit = closest_programs(
        profiles, programs, candidates=["a", "b", "below"]
    ).set_index("gene")
    assert fit.loc["below", "status"] == "missed"
    assert fit.loc["above", "status"] == "not_candidate"


def test_closest_programs_take_programs_without_a_profile():
    signal = np.random.default_rng(6).normal(size=12)
    profiles = pd.DataFrame(
        {"up": signal, "down": -signal, "lone": signal**2, "flat": 1.0, "other": signal}
    )
    # Two genes that cancel, a gene alone, and a constant gene.
    programs = _program_table(P1=["up", "down"], P2=["lone"], P3=["flat"])

    fit = closest_programs(profiles, programs).set_index("gene")

    # Nothing follows P1 or P3, which have no profile, except the two genes of
    # P1, each compared with the other; and P2 holds no gene beside its own.
    assert fit["closest_program"].fillna("none").to_dict() == {
        "up": "P2",
        "down": "P2",
        "lone": "none",
        "flat": "none",
        "other": "P2",
    }
    assert (fit.loc[["up", "down", "lone", "flat"], "status"] == "grouped").all()
    alone = closest_programs(
        profiles[["up", "down"]], _program_table(P1=["up", "down"])
    )
    np.testing.assert_allclose(alone["correlation"], [-1.0, -1.0])


def test_closest_programs_without_programs_find_none():
    profiles = _planted(seed=1, n_samples=20, per_program=5)[0]
    strict = GeneProgramParameters(minMembership=0.99)
    programs = gene_programs(profiles, parameters=strict)
    assert programs.empty

    fit = closest_programs(profiles, programs, parameters=strict)

    assert (fit["status"] == "weak").all()
    assert fit[["program", "closest_program", "correlation"]].isna().all().all()
    # With no candidate that varies, there is no least membership to reach.
    fit = closest_programs(profiles, programs, candidates=[])
    assert (fit["status"] == "not_candidate").all()


def test_closest_programs_do_not_depend_on_the_order_of_genes():
    profiles = _reference_profiles()
    programs = gene_programs(profiles)
    shuffled = np.random.default_rng(0).permutation(profiles.shape[1])

    fit = closest_programs(profiles, programs).set_index("gene")
    moved = closest_programs(
        profiles.iloc[:, shuffled], programs.sample(frac=1, random_state=0)
    ).set_index("gene")

    pd.testing.assert_frame_equal(moved.loc[fit.index], fit, rtol=1e-12)
    assert set(fit["status"]) <= set(GENE_STATUSES)


@pytest.mark.parametrize(
    ("columns", "message"),
    [
        (["a", "a", "b", "c", "d"], "unique"),
        (["a", "b", "c", "d", "gap"], "finite values.*: 'gap'$"),
    ],
)
@pytest.mark.parametrize("call", ["links", "closest"])
def test_links_and_closest_programs_refuse_unusable_profiles(call, columns, message):
    values = np.random.default_rng(0).normal(size=(8, 5))
    values[3, 4] = np.nan if columns[4] == "gap" else 0.0
    profiles = pd.DataFrame(values, columns=columns)
    parameters = GeneProgramParameters(nNeighbors=2)

    def run(table):
        if call == "links":
            return coexpression_links(table, parameters=parameters)
        return closest_programs(table, _program_table(P1=["b", "c"]))

    with pytest.raises(ValueError, match=message):
        run(profiles)
    with pytest.raises(ValueError, match="four samples"):
        run(profiles.iloc[:3])


def test_coexpression_links_refuse_too_few_genes_and_empty_blocks():
    profiles = pd.DataFrame(np.random.default_rng(0).normal(size=(8, 5)))
    with pytest.raises(ValueError, match="more varying genes than nNeighbors"):
        coexpression_links(profiles)
    with pytest.raises(ValueError, match="block_size"):
        coexpression_links(
            profiles, parameters=GeneProgramParameters(nNeighbors=2), block_size=0
        )


@pytest.mark.parametrize(
    ("programs", "candidates", "error", "message"),
    [
        (_program_table(P1=["a", "b"], P2=["b"]), None, ValueError, "repeats 'b'$"),
        (_program_table(P1=["a", "x"]), None, ValueError, "^profiles must.*lacks 'x'$"),
        (
            _program_table(P1=["a", "b"]),
            ["a", "c"],
            ValueError,
            "^candidates must hold the genes of programs; it lacks 'b'$",
        ),
        (
            _program_table(P1=["a"]),
            ["a", "y"],
            ValueError,
            "^profiles must hold the genes of candidates; it lacks 'y'$",
        ),
        (_program_table(P1=["a"]), "a", TypeError, "candidates must be a sequence"),
        (pd.DataFrame({"target": ["a"]}), None, ValueError, "source and target"),
    ],
)
def test_closest_programs_refuse_genes_they_cannot_place(
    programs, candidates, error, message
):
    profiles = pd.DataFrame(
        np.random.default_rng(0).normal(size=(8, 3)), columns=list("abc")
    )
    with pytest.raises(error, match=message):
        closest_programs(profiles, programs, candidates=candidates)


def test_program_regulators_nominate_annotated_factors(tmp_path):
    pl = pytest.importorskip("polars")
    from cytearc.regulons.databases import RankingDatabase

    rng = np.random.default_rng(1)
    genes = [f"G{i}" for i in range(500)]
    rankings = np.vstack([rng.permutation(500) for _ in range(40)])
    program_genes = [f"G{i}" for i in range(20)]
    top = rng.permutation(30)[:20]
    rankings[5] = np.concatenate(
        [top, rng.permutation(np.setdiff1d(np.arange(500), top))]
    )
    columns = {
        gene: rankings[:, index].astype(np.int32) for index, gene in enumerate(genes)
    }
    columns["motifs"] = [f"m{i}" for i in range(40)]
    path = tmp_path / "db.genes_vs_motifs.rankings.feather"
    pl.DataFrame(columns).write_ipc(path, compression="zstd")
    annotations = pd.DataFrame(
        {
            "motif": ["m5", "m5", "m9"],
            "TF": ["SPI1", "SPIB", "PAX5"],
            "category": ["direct", "similarity", "direct"],
        }
    )
    # P2 has a single ranked gene, too few to test.
    programs = pd.DataFrame(
        {"source": ["P1"] * 20 + ["P2"], "target": program_genes + ["G300"]}
    )
    # SPI1's expression follows the program; SPIB is not profiled.
    signal = rng.normal(size=12)
    profiles = pd.DataFrame(
        {gene: signal + rng.normal(0, 0.1, 12) for gene in program_genes}
        | {"SPI1": signal}
    )

    regulators = program_regulators(
        programs, RankingDatabase(path), annotations, rank_threshold=200
    )
    checked = program_regulators(
        programs,
        RankingDatabase(path),
        annotations,
        rank_threshold=200,
        profiles=profiles,
    ).set_index("TF")
    direct = program_regulators(
        programs,
        RankingDatabase(path),
        annotations,
        rank_threshold=200,
        categories=["direct"],
    )
    orthology = program_regulators(
        programs,
        RankingDatabase(path),
        annotations,
        rank_threshold=200,
        categories=["orthology"],
    )

    assert regulators[["TF", "motif", "category"]].values.tolist() == [
        ["SPI1", "m5", "direct"],
        ["SPIB", "m5", "similarity"],
    ]
    assert direct["TF"].tolist() == ["SPI1"]
    # m5 is enriched, but no orthology annotation names a factor for it.
    assert orthology.empty
    assert (regulators["NES"] >= 3).all()
    assert "correlation" not in regulators
    assert checked.loc["SPI1", "correlation"] > 0.9
    assert np.isnan(checked.loc["SPIB", "correlation"])


def test_set_overlaps_match_fisher_exact():
    universe = [f"G{i}" for i in range(100)]
    queries = pd.DataFrame({"source": ["P1"] * 20, "target": universe[:20]})
    references = pd.DataFrame(
        {
            "source": ["SPI1(+)"] * 15 + ["PAX5(+)"] * 10,
            "target": universe[10:25] + universe[50:60],
        }
    )

    overlaps = set_overlaps(queries, references, universe).set_index("reference")

    for reference, members in (
        ("SPI1(+)", set(universe[10:25])),
        ("PAX5(+)", set(universe[50:60])),
    ):
        a = len(set(universe[:20]) & members)
        table = [[a, 20 - a], [len(members) - a, 100 - 20 - len(members) + a]]
        assert overlaps.loc[reference, "overlap"] == a
        assert overlaps.loc[reference, "p_value"] == pytest.approx(
            fisher_exact(table, alternative="greater").pvalue
        )
        assert overlaps.loc[reference, "odds_ratio"] == pytest.approx(
            fisher_exact(table).statistic
        )
    assert overlaps["q_value"].notna().all()
    # A reference covering the universe has an empty margin: no odds ratio.
    whole = pd.DataFrame({"source": "all", "target": universe})
    assert np.isnan(set_overlaps(queries, whole, universe)["odds_ratio"].iloc[0])


def test_regulon_specificity_matches_pyscenic():
    rng = np.random.default_rng(2)
    activity = pd.DataFrame(
        rng.uniform(0, 1, size=(30, 3)), columns=["A(+)", "B(+)", "C(+)"]
    )
    labels = np.repeat(["T", "B", "NK"], 10)
    activity.iloc[:10, 0] += 2.0

    rss = regulon_specificity(activity, labels)

    assert rss.index.tolist() == ["T", "B", "NK"]
    for group in ("T", "B", "NK"):
        for regulon in activity.columns:
            values = activity[regulon].to_numpy()
            onehot = (labels == group).astype(int)
            expected = 1.0 - jensenshannon(values / values.sum(), onehot / onehot.sum())
            assert rss.loc[group, regulon] == pytest.approx(expected)
    assert rss["A(+)"].idxmax() == "T"


@pytest.mark.parametrize(
    ("values", "labels", "message"),
    [
        ([[1.0], [2.0]], ["T"], "align"),
        # One label for every cell, or a table of labels, aligns with no row.
        ([[1.0], [2.0]], "TB", "align"),
        ([[1.0], [2.0]], [["T"], ["B"]], "align"),
        ([[1.0], [-2.0]], ["T", "B"], "non-negative"),
    ],
)
def test_regulon_specificity_rejects_invalid_inputs(values, labels, message):
    with pytest.raises(ValueError, match=message):
        regulon_specificity(pd.DataFrame(values), labels)


@pytest.mark.parametrize(
    ("labels", "unlabeled"),
    [
        (["a", "a", "b", "b", None], 1),
        (["a", "a", "b", "b", np.nan], 1),
        # Two NaN objects that are not the same object, and a float array.
        (["a", np.float32("nan"), "b", "b", float("nan")], 2),
        (np.asarray([1.0, np.nan, 2.0, 2.0, np.nan]), 2),
        (["a", "a", "b", "b", pd.NA], 1),
        (pd.Series(["a", "a", "b", None, "b"], dtype="string"), 1),
        (["a", "a", "b", "b", pd.NaT], 1),
        (pd.Categorical(["a", "a", None, "b", "b"]), 1),
        # Blank and whitespace text names no group, as a category or a value.
        (pd.Categorical(["a", "a", "", "b", "b"]), 1),
        (["a", "a", "b", "b", ""], 1),
        (np.asarray(["a", "  ", "b", "\t", "b"]), 2),
        ([None] * 5, 5),
        ([np.nan] * 5, 5),
        (pd.Categorical([None] * 5, categories=["a"]), 5),
        # A missing label is named before labels that print otherwise than
        # they compare, so NaN among labels is never a label.
        ([1, 1.0, True, "1", None], 1),
        ([np.float32(0.1), 0.1, 0.1, np.nan, 2.0], 1),
    ],
)
def test_regulon_specificity_refuses_cells_without_a_label(labels, unlabeled):
    activity = pd.DataFrame(
        {"X": [2.0, 2.0, 0.0, 0.0, 1.0], "Y": [0.0, 1.0, 3.0, 0.0, 1.0]}
    )

    with pytest.raises(
        ValueError,
        match=f"labels holds no label for {unlabeled} of the 5 cells to score; "
        "pass the activity and labels of the labeled cells",
    ):
        regulon_specificity(activity, labels)


@pytest.mark.parametrize(
    ("labels", "groups"),
    [
        (["a", "a", "b", "b"], ["a", "b"]),
        (np.asarray(["b", "b", "a", "a"]), ["b", "a"]),
        # Unused categories name no group, and the groups follow the cells.
        (pd.Categorical(["a", "a", "b", "b"], categories=["b", "z", "a"]), ["a", "b"]),
        # A Series aligns with the activity by position, not by its index.
        (pd.Series(["a", "a", "b", "b"], index=[3, 2, 1, 0]), ["a", "b"]),
        (pd.Series(["a", "a", "b", "b"], dtype="string"), ["a", "b"]),
        # Labels that read as false, or spell a missing value, are labels.
        ([0, 0, 1, 1], [0, 1]),
        ([False, False, True, True], [False, True]),
        (["nan", "nan", "None", "None"], ["nan", "None"]),
        (np.asarray([0.0, 0.0, 1.5, 1.5]), [0.0, 1.5]),
        # A NumPy scalar equals and prints as its Python value, so equal
        # labels form one group.
        ([1, np.int64(1), np.uint8(2), 2], [1, 2]),
        ([np.True_, True, False, np.False_], [True, False]),
        (["a", np.str_("a"), np.str_("b"), "b"], ["a", "b"]),
        ([1.5, np.float64(1.5), np.float32(2.0), 2.0], [1.5, 2.0]),
        # Labels of several types that print as they compare.
        (["a", "a", 1, 1], ["a", 1]),
        ([1, 1, 2.5, 2.5], [1, 2.5]),
        # 0.0 and -0.0 compare equal and form one group.
        (np.asarray([0.0, -0.0, 1.5, 1.5]), [0.0, 1.5]),
        (["a", "a", -0.0, 0.0], ["a", -0.0]),
        ([True, True, 2, 2], [True, 2]),
        ([b"a", b"a", "a", "a"], [b"a", "a"]),
        # Nullable and categorical columns.
        (pd.Series([1, 1, 2, 2], dtype="Int64"), [1, 2]),
        (pd.Series([True, True, False, False], dtype="boolean"), [True, False]),
        (pd.Categorical([1, 1, 2, 2]), [1, 2]),
        (pd.Categorical(["a", "a", 1, 1], categories=["a", 1, "1"]), ["a", 1]),
        (np.asarray([b"a", b"a", b"b", b"b"]), [b"a", b"b"]),
        (
            pd.to_datetime(["2020-01-01", "2020-01-01", "2020-01-02", "2020-01-02"]),
            [pd.Timestamp("2020-01-01"), pd.Timestamp("2020-01-02")],
        ),
    ],
)
def test_regulon_specificity_scores_every_kind_of_label_alike(labels, groups):
    activity = pd.DataFrame({"X": [2.0, 2.0, 0.0, 0.0], "Y": [1.0, 1.0, 1.0, 1.0]})

    rss = regulon_specificity(activity, labels)

    # The scores derived by hand in
    # test_regulon_specificity_gives_the_scores_derived_by_hand: X is active
    # only, and evenly, in the first two cells' group, and none of its
    # activity is in the last two cells.
    even = 1 - np.sqrt(0.75 * np.log(4 / 3))
    assert rss.index.tolist() == groups and rss.index.name == "group"
    assert rss.columns.tolist() == ["X", "Y"]
    np.testing.assert_allclose(
        rss.to_numpy(),
        [[1.0, even], [1 - np.sqrt(np.log(2)), even]],
        rtol=0,
        atol=1e-15,
    )


@pytest.mark.parametrize(
    ("labels", "found"),
    [
        # Python takes 1, 1.0 and True for one label...
        (
            [1, 1, 1.0, 1.0, True, True],
            "values that would form one label but print differently, such as 1, "
            "1.0 and True",
        ),
        # ...and keeps 1 and "1" apart, though they print alike.
        (
            [1, 1, "1", "1", 2, 2],
            "values that print alike but would form separate labels, such as 1 and '1'",
        ),
        (
            [np.float32(0.1)] * 2 + [0.1] * 2 + [0.5] * 2,
            "values that print alike but would form separate labels, such as "
            "np.float32(0.1) and 0.1",
        ),
        (
            pd.Categorical(["a", "a", 1, 1, "1", "1"], categories=["a", 1, "1"]),
            "values that print alike but would form separate labels, such as 1 and '1'",
        ),
    ],
)
def test_regulon_specificity_refuses_labels_that_print_otherwise_than_they_compare(
    labels, found
):
    activity = pd.DataFrame(
        {"X": [2.0, 2.0, 0.0, 0.0, 1.0, 1.0], "Y": [0.0, 1.0, 3.0, 0.0, 1.0, 2.0]}
    )

    with pytest.raises(
        ValueError,
        match=re.escape(
            f"labels holds {found}; convert them to text, or to one type, first"
        ),
    ):
        regulon_specificity(activity, labels)


@pytest.mark.parametrize(
    ("labels", "names"),
    [
        (["a", "a", -0.0, 0.0], ["a", "-0.0"]),
        (["a", "a", 0.0, -0.0], ["a", "0.0"]),
        (np.asarray([-0.0, 0.0, 1.5, 1.5]), ["-0.0", "1.5"]),
    ],
)
def test_regulon_specificity_names_a_group_of_zeros_by_its_first_label(labels, names):
    activity = pd.DataFrame({"X": [2.0, 2.0, 0.0, 0.0], "Y": [1.0, 1.0, 1.0, 1.0]})

    rss = regulon_specificity(activity, labels)

    # 0.0 and -0.0 compare equal, so only their text tells which names the group.
    assert [str(group) for group in rss.index] == names


def test_numpy_and_python_labels_that_print_alike_score_as_one_group():
    rng = np.random.default_rng(7)
    values = rng.uniform(0, 1, size=(60, 3))
    codes = rng.integers(0, 3, size=60)
    as_numpy = rng.random(60) < 0.5
    # The scores of the groups' definition, with each group named by text.
    expected = rss_by_definition(values, np.asarray(["g7", "g3", "g5"])[codes])

    for names, numpy_type in (
        ([7, 3, 5], np.int64),
        ([7.5, 3.5, 5.5], np.float32),
        (["7", "3", "5"], np.str_),
    ):
        labels = [
            numpy_type(names[code]) if numpy else names[code]
            for code, numpy in zip(codes, as_numpy, strict=True)
        ]
        rss = regulon_specificity(pd.DataFrame(values), labels)

        assert [str(group) for group in rss.index] == [
            str(names[code]) for code in dict.fromkeys(codes.tolist())
        ]
        np.testing.assert_allclose(
            rss.to_numpy(), expected.to_numpy(), rtol=0, atol=1e-12
        )


@pytest.mark.parametrize("cell", [0, 499], ids=["first block", "last block"])
@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_connection_specificity_refuses_activity_that_is_not_finite(value, cell):
    rng = np.random.default_rng(0)
    activity = pd.DataFrame(rng.random((500, 4)), columns=["A", "B", "C", "D"])
    activity.loc[cell, "C"] = value

    # A NaN once correlated the regulon 0 with every other.
    with pytest.raises(ValueError, match="The activity of 'C' is NaN or infinite"):
        connection_specificity(activity)
    with pytest.raises(ValueError, match="The activity of 'C' is NaN or infinite"):
        activity_correlation(
            [activity.iloc[:250].to_numpy(), activity.iloc[250:].to_numpy()],
            list(activity.columns),
        )


def test_connection_specificity_and_modules():
    rng = np.random.default_rng(3)
    base = rng.normal(size=(300, 2))
    activity = pd.DataFrame(
        np.column_stack(
            [base[:, 0] + rng.normal(0, 0.3, 300) for _ in range(4)]
            + [base[:, 1] + rng.normal(0, 0.3, 300) for _ in range(4)]
        ),
        columns=[f"R{i}" for i in range(8)],
    )

    csi = connection_specificity(activity)

    correlation = np.corrcoef(activity.to_numpy().T)
    for a in range(8):
        for b in range(8):
            r = correlation[a, b] - 0.05
            expected = np.mean(
                [(correlation[a, k] < r) and (correlation[b, k] < r) for k in range(8)]
            )
            assert csi.iloc[a, b] == pytest.approx(expected)
    modules = regulon_modules(csi, 2)
    assert modules.iloc[:4].nunique() == 1 and modules.iloc[4:].nunique() == 1
    assert modules.iloc[0] != modules.iloc[4]
    # Ward linkage needs two regulons; a lone regulon forms module 1.
    lone = regulon_modules(csi.iloc[:1, :1], 2)
    assert lone.tolist() == [1] and lone.name == modules.name == "module"


def _passes(values: np.ndarray, rows: int):
    """Return a callable that makes one pass over ``values`` in blocks of ``rows`` rows."""
    return lambda: (
        values[start : start + rows] for start in range(0, len(values), rows)
    )


@pytest.mark.parametrize(
    ("n_cells", "n_regulons", "n_groups", "python_kernels"),
    [
        (200, 6, 4, False),
        (1500, 25, 40, False),
        (60, 3, 60, False),
        (200, 6, 4, True),
    ],
)
def test_specificity_scores_sum_any_blocks_of_cells_into_the_pyscenic_scores(
    monkeypatch, n_cells, n_regulons, n_groups, python_kernels
):
    from cytearc.regulons import specificity
    from cytearc.regulons.specificity import specificity_scores

    if python_kernels:
        use_python_kernels(monkeypatch, specificity)
    rng = np.random.default_rng(n_cells)
    values = rng.uniform(0, 0.4, size=(n_cells, n_regulons)).astype(np.float32)
    # A regulon without activity, one active in three cells, and a group of
    # one cell.
    values[:, :2] = 0.0
    values[rng.choice(n_cells, 3, replace=False), 1] = 0.7
    labels = np.asarray([f"g{code}" for code in rng.integers(0, n_groups, n_cells)])
    labels[0] = "lone"
    expected = rss_by_definition(values, labels)
    codes = pd.Index(expected.index).get_indexer(labels)

    for rows in (1, 7, 64, n_cells):
        scores = specificity_scores(
            _passes(values, rows), codes, len(expected), n_regulons
        )
        np.testing.assert_allclose(scores, expected.to_numpy(), rtol=0, atol=1e-12)
    assert np.isnan(scores[:, 0]).all()
    assert not np.isnan(scores[:, 1:]).any()


@pytest.mark.parametrize("python_kernels", [False, True])
def test_regulon_specificity_gives_the_scores_derived_by_hand(
    monkeypatch, python_kernels
):
    from cytearc.regulons import specificity

    if python_kernels:
        use_python_kernels(monkeypatch, specificity)
    activity = pd.DataFrame({"X": [2.0, 2.0, 0.0, 0.0], "Y": [1.0, 1.0, 1.0, 1.0]})

    rss = regulon_specificity(activity, ["a", "a", "b", "b"])

    # X is active only, and evenly, in group a, and none of its activity is
    # in b's cells, so the divergence from b is ln 2.
    assert rss.loc["a", "X"] == 1.0
    assert rss.loc["b", "X"] == pytest.approx(1 - np.sqrt(np.log(2)), abs=1e-15)
    # Even activity puts 1/4 on each cell against 1/2 on each of the group's
    # two, a divergence of 3/4 ln(4/3).
    even = 1 - np.sqrt(0.75 * np.log(4 / 3))
    assert rss["Y"].tolist() == pytest.approx([even, even], abs=1e-15)


@pytest.mark.parametrize("size", [3, 7, 29])
@pytest.mark.parametrize("value", [0.1, 1 / 3, 0.987, 1e-5])
def test_a_regulon_active_only_and_evenly_in_a_group_scores_one(size, value):
    # The activity of each cell over the total and the group's 1 / size can
    # differ in their last bits; none of the regulon's activity lies outside
    # the group, so its divergence holds no rounding of the other groups.
    values = np.zeros((size + 5, 1), dtype=np.float32)
    values[:size, 0] = value
    labels = ["in"] * size + ["out"] * 5

    rss = regulon_specificity(pd.DataFrame(values), labels)

    assert rss.loc["in", 0] == 1.0
    assert rss.loc["out", 0] == pytest.approx(1 - np.sqrt(np.log(2)), abs=1e-12)


@pytest.mark.parametrize("python_kernels", [False, True])
def test_in_memory_specificity_reads_its_table_a_block_of_rows_at_a_time(
    monkeypatch, python_kernels
):
    from cytearc.regulons import specificity

    if python_kernels:
        use_python_kernels(monkeypatch, specificity)
    rng = np.random.default_rng(5)
    values = rng.integers(0, 9, size=(101, 5))
    labels = np.asarray(["A", "B", "C"] * 33 + ["B", "C"], dtype=object)
    # Blocks of three rows of five regulons, beside the default of one.
    monkeypatch.setattr(specificity, "_TABLE_BLOCK_BYTES", 8 * 5 * 3)
    reads: list[int] = []
    add_totals = specificity._add_totals

    def counted(block, totals):
        reads.append(len(block))
        return add_totals(block, totals)

    monkeypatch.setattr(specificity, "_add_totals", counted)
    activity = pd.DataFrame(values, columns=list("VWXYZ"))

    rss = regulon_specificity(activity, labels)
    csi = connection_specificity(activity)

    assert reads == [3] * 33 + [2]
    expected = rss_by_definition(values, labels)
    assert rss.index.tolist() == ["A", "B", "C"]
    assert not rss.isna().any(axis=None)
    np.testing.assert_allclose(rss.to_numpy(), expected.to_numpy(), atol=1e-12)
    np.testing.assert_array_equal(csi.to_numpy(), csi_by_definition(values))


def test_the_specificity_sums_let_each_block_go_before_the_next_is_read():
    import weakref

    from cytearc.regulons.specificity import activity_correlation, specificity_scores

    still_held: list[int] = []

    def blocks(values: np.ndarray):
        # A stream that notes each block that is still alive when the next is
        # asked for, which a stream of large blocks would hold twice over.
        previous = None
        for start in range(0, len(values), 4):
            if previous is not None and previous() is not None:
                still_held.append(start)
            block = np.array(values[start : start + 4])
            previous = weakref.ref(block)
            yield block
            del block

    values = np.random.default_rng(6).uniform(size=(30, 5))
    codes = np.arange(30) % 3

    specificity_scores(lambda: blocks(values), codes, 3, 5)
    activity_correlation(blocks(values), list("ABCDE"))

    assert still_held == []


@pytest.mark.parametrize("rows", [1, 5, 97, 5000])
def test_activity_correlation_merges_blocks_without_cancelling_large_sums(rows):
    from cytearc.regulons.specificity import activity_correlation

    rng = np.random.default_rng(3)
    # Activity far from 0 beside its spread, where a correlation from sums of
    # squares and products loses all but about two of its digits.
    values = 1e4 + rng.normal(scale=1e-2, size=(5000, 6))
    values[:, 2] = values[:, 0] + rng.normal(scale=1e-3, size=5000)
    values[:, 5] = 3.0
    with np.errstate(divide="ignore", invalid="ignore"):
        reference = np.corrcoef(values.T)

    correlation = activity_correlation(
        (values[start : start + rows] for start in range(0, len(values), rows)),
        list("ABCDEF"),
    )

    np.testing.assert_allclose(
        correlation[:5, :5], reference[:5, :5], rtol=0, atol=1e-9
    )
    # A regulon of constant activity correlates 0 with every regulon.
    assert not correlation[5].any() and not correlation[:, 5].any()


def test_activity_correlation_skips_blocks_without_cells():
    from cytearc.regulons.specificity import activity_correlation

    values = np.random.default_rng(9).normal(size=(40, 4))
    empty = np.empty((0, 4))
    # A block without cells has NaN means, which would turn every sum NaN if
    # it were merged after another block.
    blocks = [empty, values[:13], empty, values[13:], empty]

    correlation = activity_correlation(iter(blocks), list("ABCD"))

    np.testing.assert_allclose(correlation, np.corrcoef(values.T), rtol=0, atol=1e-12)


@pytest.mark.parametrize("python_kernels", [False, True])
@pytest.mark.parametrize("margin", [0.0, 0.05, 0.3])
def test_connection_specificity_counts_the_regulons_below_each_pair(
    monkeypatch, margin, python_kernels
):
    from cytearc.regulons import specificity

    if python_kernels:
        use_python_kernels(monkeypatch, specificity)
    rng = np.random.default_rng(4)
    base = rng.normal(size=(400, 3))
    values = np.column_stack(
        [base[:, k % 3] + rng.normal(0, 0.5 + k / 10, 400) for k in range(12)]
    )
    values[:, 11] = 1.0
    activity = pd.DataFrame(values, columns=[f"R{k}" for k in range(12)])

    csi = connection_specificity(activity, margin=margin)

    np.testing.assert_array_equal(csi.to_numpy(), csi_by_definition(values, margin))
    assert csi.index.tolist() == csi.columns.tolist() == list(activity.columns)


@pytest.mark.parametrize("python_kernels", [False, True])
@pytest.mark.parametrize("value", [-0.5, np.nan, np.inf])
def test_specificity_scores_refuse_negative_or_non_finite_activity(
    monkeypatch, value, python_kernels
):
    from cytearc.regulons import specificity
    from cytearc.regulons.specificity import specificity_scores

    if python_kernels:
        use_python_kernels(monkeypatch, specificity)
    values = np.asarray([[1.0, 2.0], [3.0, value]])

    with pytest.raises(ValueError, match="AUCs must be finite and non-negative"):
        specificity_scores(_passes(values, 1), np.asarray([0, 1]), 2, 2, name="AUCs")


def test_specificity_scores_check_their_codes_and_blocks():
    from cytearc.regulons.specificity import specificity_scores

    values = np.ones((3, 2))
    with pytest.raises(ValueError, match="codes must name groups from 0 to 1"):
        specificity_scores(_passes(values, 2), np.asarray([0, 2, 1]), 2, 2)
    with pytest.raises(ValueError, match="codes must name groups from 0 to 1"):
        specificity_scores(_passes(values, 2), np.asarray([[0, 1, 1]]), 2, 2)
    # Every cell is in a group: a negative code, as -1 once marked a cell in
    # none, is refused before any block is read.
    for code in (-1, -2):
        with pytest.raises(ValueError, match="negative"):
            specificity_scores(None, np.asarray([0, code, 1]), 2, 2)
    with pytest.raises(ValueError, match="must hold 3 columns"):
        specificity_scores(_passes(values, 2), np.asarray([0, 1, 1]), 2, 3)
    with pytest.raises(ValueError, match="activity holds 3 rows for 4 cells"):
        specificity_scores(_passes(values, 2), np.asarray([0, 1, 1, 0]), 2, 2)
    # A second pass must read the rows of the first.
    passes = iter([values, np.ones((4, 2))])
    with pytest.raises(ValueError, match="more rows than its 3 cells"):
        specificity_scores(lambda: [next(passes)], np.asarray([0, 1, 1]), 2, 2)
    passes = iter([values, np.ones((2, 2))])
    with pytest.raises(ValueError, match="activity holds 2 rows for 3 cells"):
        specificity_scores(lambda: [next(passes)], np.asarray([0, 1, 1]), 2, 2)


def test_connection_specificity_checks_its_margin_and_shapes():
    from cytearc.regulons.specificity import (
        activity_correlation,
        connection_specificity_from_correlation,
    )

    activity = pd.DataFrame(np.eye(3))
    with pytest.raises(ValueError, match="margin must be finite"):
        connection_specificity(activity, margin=np.nan)
    with pytest.raises(TypeError, match="margin must be a real number"):
        connection_specificity(activity, margin=True)
    with pytest.raises(ValueError, match="cells-by-regulons"):
        connection_specificity(pd.Series([1.0, 2.0]))
    with pytest.raises(ValueError, match="square"):
        connection_specificity_from_correlation(np.zeros((2, 3)), 0.05)
    with pytest.raises(ValueError, match="must hold 2 columns"):
        activity_correlation([np.zeros((2, 3))], ["A", "B"])
