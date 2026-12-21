import numpy as np
import pandas as pd
import pytest

pl = pytest.importorskip("polars")

from cytearc.features.genomic.motifs import (  # noqa: E402
    Motif,
    best_motif_scores,
    match_motifs,
)
from cytearc.features.genomic.sequence import IndexedFasta  # noqa: E402
from cytearc.regulons import rank_genes_by_motifs  # noqa: E402
from cytearc.regulons.databases import RankingDatabase  # noqa: E402
from cytearc.utils.logging import logger  # noqa: E402

BASES = "ACGT"


def _genome(tmp_path) -> tuple[str, dict[str, str]]:
    """Three made-up chromosomes with runs of N, and two windows of one sequence."""
    rng = np.random.default_rng(3)
    chromosomes = {
        name: "".join(rng.choice(list(BASES), size=length))
        for name, length in (("chrA", 3000), ("chrB", 1500), ("chrC", 700))
    }
    a = list(chromosomes["chrA"])
    # g8 and g9 share the 600 bases of their windows, so they score alike.
    a[200:800] = a[1000:1600] = list(chromosomes["chrB"][100:700])
    # An N in the window of g5, and a window of g7 that is N throughout.
    a[1630:1634] = "NNNN"
    a[2300:2900] = "N" * 600
    chromosomes["chrA"] = "".join(a)
    path = tmp_path / "genome.fa"
    path.write_text("".join(f">{n}\n{s}\n" for n, s in chromosomes.items()))
    return str(path), chromosomes


def _genes() -> pd.DataFrame:
    rows = [
        # name, chrom, start, end, strand
        ("g1", "chrA", 1500, 1900, "+"),
        ("g2", "chrA", 1100, 1700, "-"),
        ("g3", "chrA", 120, 400, "+"),  # its window starts before the chromosome
        ("g4", "chrB", 1000, 1450, "-"),  # its window ends after the chromosome
        ("g5", "chrA", 1700, 2000, "+"),
        ("dup", "chrA", 2000, 2200, "+"),
        ("dup", "chrB", 600, 900, "-"),
        ("g6", "chrZ", 100, 300, "+"),  # on a chromosome the genome lacks
        ("g7", "chrA", 2800, 2850, "+"),
        ("g8", "chrA", 700, 900, "+"),
        ("g9", "chrA", 1500, 1600, "+"),
        ("g10", "chrC", 650, 690, "-"),
    ]
    frame = pd.DataFrame(rows, columns=["gene_name", "chrom", "start", "end", "strand"])
    return frame.assign(gene_id=frame["gene_name"], gene_type="protein_coding")


def _motifs() -> list[Motif]:
    rng = np.random.default_rng(8)
    return [
        Motif(f"MA{index:04d}.1", f"TF{index}", rng.gamma(0.6, 4.0, size=(width, 4)))
        for index, width in enumerate((5, 7, 9, 12))
    ]


def _window(chromosomes, chrom, start, end, strand, upstream, downstream) -> str:
    """The bases from upstream before a gene's start to downstream after, within its chromosome."""
    site = start if strand == "+" else end - 1
    first = site - upstream if strand == "+" else site - downstream + 1
    length = len(chromosomes[chrom])
    return chromosomes[chrom][
        max(first, 0) : min(first + upstream + downstream, length)
    ]


def _log_odds(counts: np.ndarray, background: np.ndarray, pseudocount: float):
    smoothed = counts + pseudocount * background
    return np.log2(smoothed / smoothed.sum(axis=1, keepdims=True) / background)


def _best_score(sequence: str, matrix: np.ndarray) -> float:
    """The best score of any stretch without an N, on either strand."""
    complement = {"A": "T", "C": "G", "G": "C", "T": "A"}
    best = -np.inf
    width = len(matrix)
    for position in range(len(sequence) - width + 1):
        stretch = sequence[position : position + width]
        if "N" in stretch:
            continue
        reverse = "".join(complement[base] for base in reversed(stretch))
        for strand in (stretch, reverse):
            score = sum(matrix[i, BASES.index(b)] for i, b in enumerate(strand))
            best = max(best, score)
    return best


def _expected_ranks(chromosomes, genes, motifs, *, upstream, downstream, tie_seed):
    kept = genes[genes["chrom"].isin(chromosomes)]
    windows = [
        _window(chromosomes, c, s, e, st, upstream, downstream)
        for c, s, e, st in zip(kept.chrom, kept.start, kept.end, kept.strand)
    ]
    pooled = "".join(windows)
    background = np.array([pooled.count(base) for base in BASES], dtype=float)
    background /= background.sum()
    names = list(dict.fromkeys(kept["gene_name"]))
    # The names in the order in which names of equal score are ranked.
    permutation = np.random.default_rng(tie_seed).permutation(len(names))
    tie_order = {names[index]: place for place, index in enumerate(permutation)}
    ranks = np.empty((len(motifs), len(names)), dtype=np.int64)
    for row, motif in enumerate(motifs):
        matrix = _log_odds(motif.counts, background, 0.8)
        score = dict.fromkeys(names, -np.inf)
        for name, window in zip(kept["gene_name"], windows, strict=True):
            score[name] = max(score[name], _best_score(window, matrix))
        order = sorted(names, key=lambda name: (-score[name], tie_order[name]))
        for rank, name in enumerate(order):
            ranks[row, names.index(name)] = rank
    return names, ranks


def test_genes_rank_as_the_definition_ranks_them(tmp_path):
    path, chromosomes = _genome(tmp_path)
    genes, motifs = _genes(), _motifs()
    messages: list[str] = []
    sink = logger.add(lambda m: messages.append(m.record["message"]), level="WARNING")
    try:
        with IndexedFasta(path) as genome:
            database = rank_genes_by_motifs(
                genome, genes, motifs, tmp_path / "ranks.feather", tie_seed=4
            )
    finally:
        logger.remove(sink)

    names, expected = _expected_ranks(
        chromosomes, genes, motifs, upstream=500, downstream=100, tie_seed=4
    )
    found, ranks = database.ranks(names)
    assert isinstance(database, RankingDatabase)
    assert database.rowNames.tolist() == [motif.motifId for motif in motifs]
    assert sorted(found.tolist()) == sorted(names) and "g6" not in database
    np.testing.assert_array_equal(ranks, expected[:, [names.index(n) for n in found]])
    assert messages == [
        "Leaving out 1 genes on chromosomes that the genome does not hold: 'chrZ'"
    ]
    # The window of N ranks last for every motif, and g8 and g9 tie.
    assert (expected[:, names.index("g7")] == len(names) - 1).all()


@pytest.mark.parametrize("strand", ["+", "-"])
@pytest.mark.parametrize("edge", ["first", "last"])
def test_a_window_holds_exactly_the_bases_around_the_start(tmp_path, strand, edge):
    # A motif that only GGGGGG matches fully, in a genome of A. Gene "near"
    # has it on the first or the last base of its window, or one base beyond;
    # gene "full" has it inside its window, and gene "none" lacks it.
    motif = Motif("MA0001.1", "G6", np.tile([0.0, 0.0, 10.0, 0.0], (6, 1)))
    # A database ranks two motifs or more; the other matches none of these.
    other = Motif("MA0002.1", "C6", np.tile([0.0, 10.0, 0.0, 0.0], (6, 1)))
    upstream, downstream, site = 40, 20, 300
    first = site - upstream if strand == "+" else site - downstream + 1
    last = first + upstream + downstream - 1

    def ranks_of_near(shift: int) -> set[int]:
        bases = ["A"] * 700
        start = first - shift if edge == "first" else last - 5 + shift
        bases[start : start + 6] = "GGGGGG"
        bases[480:486] = "GGGGGG"
        fasta = tmp_path / f"genome_{shift}.fa"
        fasta.write_text(">chr1\n" + "".join(bases) + "\n")
        genes = pd.DataFrame(
            {
                "chrom": "chr1",
                "start": [site if strand == "+" else site - 50, 500, 620],
                "end": [site + 50 if strand == "+" else site + 1, 550, 660],
                "strand": [strand, "+", "+"],
                "gene_name": ["near", "full", "none"],
            }
        )
        ranks = set()
        with IndexedFasta(fasta) as genome:
            for tie_seed in range(6):
                database = rank_genes_by_motifs(
                    genome,
                    genes,
                    [motif, other],
                    tmp_path / f"r_{shift}_{tie_seed}.feather",
                    upstream=upstream,
                    downstream=downstream,
                    background="even",
                    tie_seed=tie_seed,
                )
                found, values = database.ranks(["near"])
                ranks.add(int(values[0, 0]))
        return ranks

    # Inside the window, "near" ties with "full" and ranks first for some
    # seeds; one base beyond, its match is cut and it always ranks second.
    assert ranks_of_near(0) == {0, 1}
    assert ranks_of_near(1) == {1}


def test_ties_follow_the_seed_and_threads_change_no_rank(tmp_path):
    path, _ = _genome(tmp_path)
    genes, motifs = _genes(), _motifs()
    names = list(dict.fromkeys(genes.loc[genes["chrom"] != "chrZ", "gene_name"]))

    def ranks(tie_seed: int, nthreads: int) -> np.ndarray:
        with IndexedFasta(path) as genome:
            database = rank_genes_by_motifs(
                genome,
                genes,
                motifs,
                tmp_path / f"{tie_seed}_{nthreads}.feather",
                tie_seed=tie_seed,
                nthreads=nthreads,
            )
        found, values = database.ranks(names)
        return values[:, [found.tolist().index(name) for name in names]]

    np.testing.assert_array_equal(ranks(0, 1), ranks(0, 2))
    # g8 and g9 share their window, so the seed's order of the gene names
    # decides which of them ranks first for every motif.
    first = []
    for tie_seed in range(4):
        order = np.argsort(np.random.default_rng(tie_seed).permutation(len(names)))
        g8_first = order[names.index("g8")] < order[names.index("g9")]
        seeded = ranks(tie_seed, 1)
        g8, g9 = seeded[:, names.index("g8")], seeded[:, names.index("g9")]
        assert ((g8 < g9) == g8_first).all()
        first.append(g8_first)
    assert any(first) and not all(first)


def test_best_scores_find_what_match_motifs_matches(tmp_path):
    # match_motifs, which follows motifmatchr, finds a match exactly where the
    # best score reaches its threshold, on an even background whose strands
    # share a threshold.
    path, chromosomes = _genome(tmp_path)
    motifs = _motifs()
    rng = np.random.default_rng(1)
    starts = rng.integers(0, 2900, size=200)
    regions = [f"chrA:{start}-{start + int(rng.integers(5, 100))}" for start in starts]
    with IndexedFasta(path) as genome:
        found = match_motifs(regions, genome, motifs, p_value=2e-3, background="even")
        sequences = [
            genome.encode(
                "chrA", int(r.split(":")[1].split("-")[0]), int(r.split("-")[1])
            )
            for r in regions
        ]
    from cytearc.features.genomic.motifs import log_odds_matrix, score_threshold

    matrices = [
        log_odds_matrix(m.counts, np.full(4, 0.25), pseudocount=0.8) for m in motifs
    ]
    thresholds = [score_threshold(m, np.full(4, 0.25), 2e-3) for m in matrices]
    best = best_motif_scores(sequences, matrices)

    matched = set(zip(found["source"], found["target"], strict=True))
    for column, motif in enumerate(motifs):
        for row, region in enumerate(regions):
            assert ((motif.motifId, region) in matched) == (
                best[row, column] >= thresholds[column]
            )
    assert 20 < len(matched) < 600


def test_a_module_with_a_motif_near_its_genes_starts_is_pruned_to_them(tmp_path):
    from cytearc.regulons import motif_annotations, prune_modules
    from cytearc.regulons.pruning import PruningParameters

    rng = np.random.default_rng(6)
    motifs = [
        Motif(f"MA{index:04d}.1", f"F{index}", rng.gamma(0.5, 3.0, size=(10, 4)))
        for index in range(30)
    ]
    consensus = "".join(BASES[i] for i in motifs[0].counts.argmax(axis=1))
    # 300 genes 2 kb apart on one strand; the first 30 carry the motif's
    # consensus 50 bases before their start.
    sequence = list(rng.choice(list(BASES), size=300 * 2000 + 1000))
    for gene in range(30):
        start = 1000 + 2000 * gene
        sequence[start - 50 : start - 40] = list(consensus)
    fasta = tmp_path / "genome.fa"
    fasta.write_text(">chr1\n" + "".join(sequence) + "\n")
    genes = pd.DataFrame(
        {
            "chrom": "chr1",
            "start": 1000 + 2000 * np.arange(300),
            "end": 1500 + 2000 * np.arange(300),
            "strand": "+",
            "gene_name": [f"G{index}" for index in range(300)],
        }
    )
    with IndexedFasta(fasta) as genome:
        database = rank_genes_by_motifs(genome, genes, motifs, tmp_path / "r.feather")
    annotations = motif_annotations(motifs).assign(TF="G0")
    module_genes = [f"G{index}" for index in range(0, 40)]
    modules = pd.DataFrame(
        {
            "source": "M",
            "TF": "G0",
            "direction": "activating",
            "context": "top50",
            "target": module_genes,
            "weight": 1.0,
        }
    )

    pruned = prune_modules(
        modules,
        [database],
        annotations,
        parameters=PruningParameters(rankThreshold=150, aucThreshold=0.1),
    )

    assert pruned["motif"].tolist() == ["MA0000.1"]
    targets = set(pruned["targets"].iloc[0])
    assert len(targets) >= 25 and targets <= {f"G{index}" for index in range(30)}


def test_best_scores_need_motif_matrices():
    with pytest.raises(ValueError, match="At least one motif matrix is required"):
        best_motif_scores([np.zeros(8, dtype=np.uint8)], [])
    with pytest.raises(ValueError, match=r"non-empty \(width, 4\) matrix"):
        best_motif_scores([np.zeros(8, dtype=np.uint8)], [np.zeros((3, 3))])
    # A sequence shorter than the motif, or of N alone, has no window.
    short = best_motif_scores(
        [np.zeros(2, dtype=np.uint8), np.full(9, 4, np.uint8)], [np.zeros((3, 4))]
    )
    assert np.isneginf(short).all()


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"genes": "chroms"}, "No chromosome of the genes, such as '1'"),
        ({"genes": "reserved"}, "A gene may not be named 'motifs'"),
        ({"upstream": 0, "downstream": 0}, "window of no bases"),
        ({"upstream": -1}, "upstream must be at least 0"),
        ({"motifs": []}, "at least two motifs, with unique IDs"),
        ({"motifs": "one"}, "at least two motifs, with unique IDs"),
        ({"motifs": "twice"}, "at least two motifs, with unique IDs"),
        ({"genes": "columns"}, r"genes lacks columns \['strand'\]"),
        ({"background": "uneven"}, "background must be 'subject', 'even'"),
    ],
)
def test_unusable_arguments_are_refused(tmp_path, change, message):
    path, _ = _genome(tmp_path)
    genes, motifs = _genes(), _motifs()
    if change.get("genes") == "chroms":
        genes = genes.assign(
            chrom=genes["chrom"]
            .str.removeprefix("chr")
            .map({"A": "1", "B": "2", "C": "3", "Z": "4"})
        )
    elif change.get("genes") == "reserved":
        genes.loc[0, "gene_name"] = "motifs"
    elif change.get("genes") == "columns":
        genes = genes.drop(columns="strand")
    if change.get("motifs") == "twice":
        motifs = motifs[:1] * 2
    elif change.get("motifs") == "one":
        motifs = motifs[:1]
    elif "motifs" in change:
        motifs = change["motifs"]
    options = {
        key: value for key, value in change.items() if key not in ("genes", "motifs")
    }
    with IndexedFasta(path) as genome, pytest.raises(ValueError, match=message):
        rank_genes_by_motifs(genome, genes, motifs, tmp_path / "r.feather", **options)
