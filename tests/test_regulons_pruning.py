import numpy as np
import pandas as pd
import pytest

pl = pytest.importorskip("polars")

from cytearc.regulons.databases import RankingDatabase  # noqa: E402
from cytearc.regulons.modules import (  # noqa: E402
    ModuleParameters,
    modules_from_adjacencies,
)
from cytearc.regulons.pruning import (  # noqa: E402
    PruningParameters,
    prune_modules,
    regulons_from_motifs,
)
from cytearc.utils.logging import logger  # noqa: E402


def _adjacencies() -> pd.DataFrame:
    rng = np.random.default_rng(1)
    rows = []
    for tf in ("TFA", "TFB", "TFC"):
        for gene in range(40):
            rows.append(
                (
                    tf,
                    f"G{gene}",
                    float(rng.uniform(0.1, 10.0)),
                    float(rng.uniform(-0.5, 0.5)),
                )
            )
    frame = pd.DataFrame(rows, columns=["TF", "target", "importance", "correlation"])
    return frame.sort_values(
        "importance", ascending=False, kind="mergesort"
    ).reset_index(drop=True)


def _pyscenic_modules(
    adjacencies,
    thresholds=(0.75, 0.90),
    top_targets=(50,),
    top_regulators=(5, 10, 50),
    min_genes=20,
):
    """pySCENIC 0.12.1 ``modules_from_adjacencies`` rules, written with pandas."""
    links = adjacencies.copy()
    links["regulation"] = (links["correlation"] > 0.03).astype(int) - (
        links["correlation"] < -0.03
    ).astype(int)
    cutoffs = list(links["importance"].quantile(list(thresholds)))
    activating = links[links["regulation"] > 0]
    modules = {}

    def add(context, frame):
        for tf, group in frame.groupby("TF"):
            genes = dict(zip(group["target"], group["importance"]))
            genes[tf] = 1.0
            if len(genes) >= min_genes:
                modules[(tf, context)] = genes

    for fraction, cutoff in zip(thresholds, cutoffs):
        add(f"weight>{fraction * 100}%", activating[activating["importance"] > cutoff])

    def largest(frame, by, n):
        groups = [group.nlargest(n, "importance") for _, group in frame.groupby(by)]
        return pd.concat(groups) if groups else frame.iloc[:0]

    for n in top_targets:
        add(f"top{n}", largest(activating, "TF", n))
    for n in top_regulators:
        add(f"top{n}perTarget", largest(activating, "target", n))
    return modules


def test_modules_follow_pyscenic_rules():
    adjacencies = _adjacencies()

    modules = modules_from_adjacencies(adjacencies)

    expected = _pyscenic_modules(adjacencies)
    observed = {
        (tf, context): dict(zip(group["target"], group["weight"]))
        for (tf, context), group in modules.groupby(["TF", "context"])
    }
    assert observed == expected
    assert set(modules["direction"]) == {"activating"}
    # Threshold modules here hold fewer than 20 genes, so only the top families remain.
    assert set(modules["context"]) == {
        "top50",
        "top5perTarget",
        "top10perTarget",
        "top50perTarget",
    }
    relaxed = modules_from_adjacencies(
        adjacencies, parameters=ModuleParameters(minGenes=2)
    )
    assert {"weight>75.0%", "weight>90.0%"} <= set(relaxed["context"])


def test_modules_can_include_repressing_links_and_respect_min_genes():
    adjacencies = _adjacencies()

    both = modules_from_adjacencies(
        adjacencies, parameters=ModuleParameters(keepOnlyActivating=False, minGenes=5)
    )

    assert set(both["direction"]) == {"activating", "repressing"}
    sizes = both.groupby("source").size()
    assert sizes.min() >= 5
    with pytest.raises(ValueError, match="repeats"):
        modules_from_adjacencies(pd.concat([adjacencies, adjacencies.iloc[:1]]))


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"thresholds": (1.5,)}, r"quantiles in \[0, 1\]"),
        ({"topRegulators": (5, 5)}, "topRegulators must not repeat"),
        ({"rhoThreshold": 0.0}, "rhoThreshold must be positive"),
    ],
)
def test_module_parameters_reject_invalid_rules(changes, message):
    with pytest.raises(ValueError, match=message):
        ModuleParameters(**changes)


@pytest.mark.parametrize("value", [np.nan, np.inf])
def test_modules_from_adjacencies_refuses_an_importance_that_is_not_finite(value):
    adjacencies = _adjacencies()
    adjacencies.loc[7, "importance"] = value

    with pytest.raises(ValueError) as refused:
        modules_from_adjacencies(adjacencies)

    link = adjacencies.loc[7]
    assert str(refused.value).startswith(
        "adjacencies holds 1 importances that are NaN or infinite, such as that "
        f"of {link['TF']} for {link['target']}"
    )


def test_modules_from_adjacencies_requires_link_columns():
    with pytest.raises(ValueError, match=r"lacks columns \['correlation'\]"):
        modules_from_adjacencies(_adjacencies().drop(columns="correlation"))


def test_modules_from_adjacencies_skips_rules_and_directions_without_links():
    adjacencies = _adjacencies()

    # No link is repressing or above the largest importance.
    modules = modules_from_adjacencies(
        adjacencies.assign(correlation=1.0),
        parameters=ModuleParameters(thresholds=(1.0,), keepOnlyActivating=False),
    )
    # No link passes the correlation threshold.
    uncorrelated = modules_from_adjacencies(adjacencies.assign(correlation=0.0))

    assert set(modules["direction"]) == {"activating"}
    assert "weight>100.0%" not in set(modules["context"])
    assert uncorrelated.empty
    assert uncorrelated.columns.tolist() == modules.columns.tolist()


def _database(path, rankings, genes, motifs):
    columns = {
        gene: rankings[:, index].astype(np.int32) for index, gene in enumerate(genes)
    }
    columns["motifs"] = motifs
    pl.DataFrame(columns).write_ipc(path, compression="zstd")
    return RankingDatabase(path)


def _reference_prune(
    module_genes,
    module_weights,
    tf,
    rankings,
    genes,
    motifs,
    total,
    annotated,
    rank_threshold,
    auc_threshold,
    nes_threshold,
):
    """pySCENIC pruning with each leading edge taken from its own motif."""
    present = [gene for gene in sorted(module_genes) if gene in genes]
    if (len(module_genes) - len(present)) / len(module_genes) >= 0.2:
        return {}
    columns = [genes.index(gene) for gene in present]
    ranks = rankings[:, columns]
    k = int(round(auc_threshold * total))
    aucs = np.array([np.maximum(0, k - 1 - row).sum() for row in ranks]) / (
        k * len(present)
    )
    nes = (aucs - aucs.mean()) / aucs.std()
    curves = np.array(
        [
            np.cumsum(np.bincount(row, minlength=total + 1)[:rank_threshold])
            for row in ranks
        ]
    ).astype(float)
    envelope = curves.mean(axis=0) + 2.0 * curves.std(axis=0)
    result = {}
    for index in np.flatnonzero(nes >= nes_threshold):
        if (tf, motifs[index]) not in annotated:
            continue
        rank_at_max = int(np.argmax(curves[index] - envelope))
        order = np.argsort(ranks[index])
        result[motifs[index]] = [
            (present[i], module_weights[present[i]])
            for i in order
            if ranks[index, i] <= rank_at_max
        ]
    return result


def test_prune_modules_matches_reference(tmp_path):
    rng = np.random.default_rng(5)
    total = 600
    genes = [f"G{index}" for index in range(total)]
    motifs = [f"m{index}" for index in range(80)]
    rankings = np.vstack([rng.permutation(total) for _ in motifs])
    module_genes = [f"G{index}" for index in range(30)] + ["NOTINDB"]
    # Plant enrichment for two annotated motifs and one unannotated motif:
    # module genes G0..G29 take ranks among the top 40.
    for motif in (3, 7, 11):
        top = rng.permutation(40)[:30]
        rest = rng.permutation(np.setdiff1d(np.arange(total), top))
        rankings[motif] = np.concatenate([top, rest])
    database = _database(tmp_path / "db.feather", rankings, genes, motifs)
    weights = {gene: float(rng.uniform(1, 5)) for gene in module_genes}
    weights["G0"] = 1.0
    modules = pd.DataFrame(
        {
            "source": "G0|activating|top50",
            "TF": "G0",
            "direction": "activating",
            "context": "top50",
            "target": module_genes,
            "weight": [weights[gene] for gene in module_genes],
        }
    )
    annotations = pd.DataFrame(
        {
            "motif": ["m3", "m7", "m7"],
            "TF": ["G0", "G0", "G0"],
            "motif_similarity_qvalue": [0.0, 0.0005, 0.0],
            "orthologous_identity": [1.0, 1.0, 1.0],
            "description": [
                "gene is directly annotated",
                "similar",
                "gene is directly annotated",
            ],
        }
    )
    parameters = PruningParameters(
        rankThreshold=200, aucThreshold=0.05, nesThreshold=3.0
    )

    result = prune_modules(
        modules, [database], annotations, parameters=parameters, nthreads=2
    )

    expected = _reference_prune(
        module_genes,
        weights,
        "G0",
        rankings,
        genes,
        motifs,
        total,
        {("G0", "m3"), ("G0", "m7")},
        200,
        0.05,
        3.0,
    )
    assert set(result["motif"]) == set(expected) == {"m3", "m7"}
    for _, row in result.iterrows():
        assert (
            list(zip(row["targets"], row["target_weights"])) == expected[row["motif"]]
        )
    # The best annotation per (TF, motif) has the smallest q-value.
    m7 = result.set_index("motif").loc["m7"]
    assert m7["motif_similarity_qvalue"] == 0.0
    assert m7["annotation"] == "gene is directly annotated"

    regulons = regulons_from_motifs(result)
    assert set(regulons["source"]) == {"G0(+)"}
    merged = {}
    for edge in expected.values():
        for gene, weight in edge:
            merged[gene] = max(weight, merged.get(gene, 0.0))
    assert dict(zip(regulons["target"], regulons["weight"])) == merged


def test_prune_modules_skips_modules_missing_from_the_database(tmp_path):
    rng = np.random.default_rng(2)
    total = 600
    genes = [f"G{index}" for index in range(total)]
    rankings = np.vstack([rng.permutation(total) for _ in range(80)])
    # m3 ranks G0..G23 among its top 30, so it is enriched for the module.
    top = rng.permutation(30)[:24]
    rest = rng.permutation(np.setdiff1d(np.arange(total), top))
    rankings[3] = np.concatenate([top, rest])
    database = _database(
        tmp_path / "db.feather", rankings, genes, [f"m{index}" for index in range(80)]
    )
    annotations = pd.DataFrame(
        {
            "motif": ["m3"],
            "TF": ["G0"],
            "motif_similarity_qvalue": [0.0],
            "orthologous_identity": [1.0],
            "description": ["d"],
        }
    )

    def prune(n_missing):
        targets = genes[:24] + [f"X{index}" for index in range(n_missing)]
        modules = pd.DataFrame(
            {
                "source": "M",
                "TF": "G0",
                "direction": "activating",
                "context": "top50",
                "target": targets,
                "weight": 1.0,
            }
        )
        return prune_modules(
            modules,
            [database],
            annotations,
            parameters=PruningParameters(rankThreshold=100),
        )

    # The motif is found while under a fifth of the module is missing, and
    # the module is skipped from exactly a fifth, as pySCENIC does.
    assert prune(5)["motif"].tolist() == ["m3"]
    with pytest.raises(ValueError, match="ranks 24 of the 30 genes of the modules"):
        prune(6)


def test_prune_modules_refuses_a_database_that_names_genes_otherwise(tmp_path):
    rng = np.random.default_rng(4)
    genes = [f"G{index}" for index in range(600)]
    database = _database(
        tmp_path / "db.feather",
        np.vstack([rng.permutation(600) for _ in range(10)]),
        genes,
        [f"m{index}" for index in range(10)],
    )
    annotations = pd.DataFrame(
        {
            "motif": ["m3"],
            "TF": ["G0"],
            "motif_similarity_qvalue": [0.0],
            "orthologous_identity": [1.0],
            "description": ["d"],
        }
    )

    def prune(targets):
        modules = pd.DataFrame(
            {
                "source": "M",
                "TF": targets[0],
                "direction": "activating",
                "context": "top50",
                "target": targets,
                "weight": 1.0,
            }
        )
        return prune_modules(
            modules,
            [database],
            annotations,
            parameters=PruningParameters(rankThreshold=100),
        )

    # Gene ids where the database names symbols: one of 31 genes is ranked.
    named_by_id = ["G0"] + [f"ENSG{index:011d}" for index in range(30)]
    with pytest.raises(ValueError) as refused:
        prune(named_by_id)
    message = str(refused.value)
    assert "db.feather ranks 1 of the 31 genes of the modules" in message
    assert "'G0', 'G1', 'G2'" in message
    assert "'ENSG00000000000', 'ENSG00000000001', 'ENSG00000000002'" in message
    # A database that ranks four fifths of a module's genes skips it too.
    most = genes[:24] + [f"X{index}" for index in range(6)]
    with pytest.raises(ValueError, match="'X0', 'X1', 'X2'; pass a database"):
        prune(most)


def test_prune_modules_prunes_the_modules_that_a_database_ranks(tmp_path):
    # Modules and a database for each of two species, whose gene names differ.
    rng = np.random.default_rng(2)
    genes = {name: [f"{name}{index}" for index in range(600)] for name in "HM"}
    databases = []
    for name, names in genes.items():
        rankings = np.vstack([rng.permutation(600) for _ in range(80)])
        # m3 ranks the module's 24 genes among its top 30.
        top = rng.permutation(30)[:24]
        rest = rng.permutation(np.setdiff1d(np.arange(600), top))
        rankings[3] = np.concatenate([top, rest])
        path = tmp_path / f"{name}.feather"
        databases.append(_database(path, rankings, names, [f"m{i}" for i in range(80)]))
    annotations = pd.concat(
        [_ANNOTATIONS.assign(motif="m3", TF=f"{name}0") for name in genes]
    )

    def modules(*members: list[str]) -> pd.DataFrame:
        return pd.concat(
            pd.DataFrame(
                {
                    "source": f"{targets[0]} module",
                    "TF": targets[0],
                    "direction": "activating",
                    "context": "top50",
                    "target": targets,
                    "weight": 1.0,
                }
            )
            for targets in members
        )

    messages: list[str] = []
    sink = logger.add(lambda m: messages.append(m.record["message"]), level="INFO")
    try:
        both = prune_modules(
            modules(genes["H"][:24], genes["M"][:24], genes["M"][24:48]),
            databases,
            annotations,
            parameters=PruningParameters(rankThreshold=100),
        )
        # 40% of the genes ranked, which maxMissingFraction allows.
        few = prune_modules(
            modules(genes["H"][:24] + [f"X{index}" for index in range(36)]),
            databases[:1],
            annotations,
            parameters=PruningParameters(rankThreshold=100, maxMissingFraction=0.7),
        )
    finally:
        logger.remove(sink)

    assert dict(zip(both["TF"], both["database"], strict=True)) == {
        "H0": "H.feather",
        "M0": "M.feather",
    }
    assert few["TF"].tolist() == ["H0"]
    # Each database says how many modules it skips, once.
    assert messages == [
        f"{name}.feather skips {skipped} of the 3 modules, 20% or more of whose "
        "genes it does not rank"
        for name, skipped in (("H", 2), ("M", 1))
    ]


def test_prune_modules_takes_each_motifs_best_annotation_without_a_warning(tmp_path):
    import warnings

    rng = np.random.default_rng(7)
    genes = [f"G{index}" for index in range(300)]
    rankings = np.vstack([rng.permutation(300) for _ in range(40)])
    for motif in (5, 9):
        rankings[motif] = np.concatenate(
            [rng.permutation(25), 25 + rng.permutation(275)]
        )
    database = _database(
        tmp_path / "db.feather", rankings, genes, [f"m{index}" for index in range(40)]
    )
    # Annotations out of the order of their factors and motifs, as a .tbl
    # file sorted by q-value holds them.
    annotations = pd.DataFrame(
        {
            "motif": ["m9", "m5", "m9", "m1", "m5"],
            "TF": ["G0", "G0", "G7", "G0", "G0"],
            "motif_similarity_qvalue": [0.0, 0.001, 0.0, 0.0, 0.0],
            "orthologous_identity": [1.0, 1.0, 1.0, 1.0, 0.5],
            "description": ["a", "b", "c", "d", "e"],
        }
    )
    modules = pd.DataFrame(
        {
            "source": "M",
            "TF": "G0",
            "direction": "activating",
            "context": "top50",
            "target": genes[:25],
            "weight": 1.0,
        }
    )

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        motifs = prune_modules(
            modules,
            [database],
            annotations,
            parameters=PruningParameters(rankThreshold=100),
        )

    # Each motif takes its best annotation: m5 the identity of 0.5 at q 0.
    found = motifs.set_index("motif")
    assert sorted(found.index) == ["m5", "m9"]
    assert found.loc["m5", "annotation"] == "e"
    assert found.loc["m9", "annotation"] == "a"


def _ten_motif_database(path):
    """Motif m0 ranks genes G0..G3 first; the other nine rank them last."""
    rankings = np.tile(np.arange(20)[::-1], (10, 1))
    rankings[0] = np.arange(20)
    genes = [f"G{index}" for index in range(20)]
    return _database(path, rankings, genes, [f"m{index}" for index in range(10)])


_MODULE = pd.DataFrame(
    {
        "source": "M",
        "TF": "G0",
        "direction": "activating",
        "context": "top50",
        "target": ["G0", "G1", "G2", "G3"],
        "weight": 1.0,
    }
)
_ANNOTATIONS = pd.DataFrame(
    {
        "motif": ["m0"],
        "TF": ["G0"],
        "motif_similarity_qvalue": [0.0],
        "orthologous_identity": [1.0],
        "description": ["gene is directly annotated"],
    }
)
# m0 is the only motif that recovers the module, with an NES of 3.
_PARAMETERS = PruningParameters(rankThreshold=10, aucThreshold=0.5, nesThreshold=2.0)


@pytest.mark.parametrize("name", ["aucThreshold", "maxMissingFraction"])
@pytest.mark.parametrize("value", [0.0, 1.5])
def test_pruning_parameters_reject_fractions_outside_the_unit_interval(name, value):
    with pytest.raises(ValueError, match=rf"{name} must be in \(0, 1\]"):
        PruningParameters(**{name: value})


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"databases": []}, "At least one ranking database"),
        (
            {"annotations": _ANNOTATIONS.drop(columns="description")},
            "read_motif_annotations",
        ),
        ({"modules": _MODULE.drop(columns="context")}, r"lacks columns \['context'\]"),
        ({"modules": pd.concat([_MODULE, _MODULE])}, "repeats a gene"),
        (
            {"parameters": PruningParameters(rankThreshold=20, aucThreshold=0.5)},
            "below the 20 ranked features",
        ),
        (
            {"parameters": PruningParameters(rankThreshold=5, aucThreshold=0.5)},
            "AUC covers more ranks than rankThreshold",
        ),
    ],
)
def test_prune_modules_rejects_invalid_inputs(tmp_path, overrides, message):
    arguments = {
        "modules": _MODULE,
        "databases": [_ten_motif_database(tmp_path / "db.feather")],
        "annotations": _ANNOTATIONS,
        "parameters": _PARAMETERS,
    }

    with pytest.raises(ValueError, match=message):
        prune_modules(**(arguments | overrides))


@pytest.mark.parametrize("nthreads", [1, 2])
def test_prune_modules_reports_progress_after_each_module_and_database(
    tmp_path, nthreads
):
    database = _ten_motif_database(tmp_path / "db.feather")
    calls = []

    result = prune_modules(
        pd.concat([_MODULE, _MODULE.assign(source="N")]),
        [database, database],
        _ANNOTATIONS,
        parameters=_PARAMETERS,
        nthreads=nthreads,
        progress=lambda done, total: calls.append((done, total)),
    )

    assert calls == [(1, 4), (2, 4), (3, 4), (4, 4)]
    assert result["module"].tolist() == ["M", "N", "M", "N"]


@pytest.mark.parametrize(
    ("annotated_tf", "nes_threshold"),
    [
        # m0 is enriched but annotated to another factor.
        ("OTHER", 2.0),
        # No motif reaches the NES threshold.
        ("G0", 4.0),
    ],
)
def test_prune_modules_needs_an_enriched_motif_annotated_to_the_factor(
    tmp_path, annotated_tf, nes_threshold
):
    database = _ten_motif_database(tmp_path / "db.feather")
    annotations = _ANNOTATIONS.assign(TF=annotated_tf)
    parameters = PruningParameters(
        rankThreshold=10, aucThreshold=0.5, nesThreshold=nes_threshold
    )

    result = prune_modules(_MODULE, [database], annotations, parameters=parameters)
    # Links that form no module leave nothing to prune either.
    none = prune_modules(_MODULE[:0], [database], annotations, parameters=parameters)

    assert result.empty and none.empty
    assert list(none.columns) == list(result.columns)


def test_regulons_from_motifs_requires_leading_edge_columns():
    with pytest.raises(
        ValueError, match=r"lacks columns \['target_weights', 'targets'\]"
    ):
        regulons_from_motifs(pd.DataFrame(columns=["TF", "direction"]))
