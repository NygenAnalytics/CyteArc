import numpy as np
import pandas as pd
import pytest

pl = pytest.importorskip("polars")

from cytearc.features.genomic.motifs import (  # noqa: E402
    Motif,
    best_motif_scores,
    log_odds_matrix,
    match_motifs,
)
from cytearc.features.genomic.sequence import IndexedFasta  # noqa: E402
from cytearc.regulons import databases, rank_genes_by_motifs  # noqa: E402
from cytearc.regulons.databases import RankingDatabase  # noqa: E402
from cytearc.utils.logging import logger  # noqa: E402

BASES = "ACGT"


def _genome(tmp_path) -> tuple[str, dict[str, str]]:
    """Three made-up chromosomes with runs of N, whose bases outside the windows are A."""
    rng = np.random.default_rng(3)
    chromosomes = {
        name: "".join(rng.choice(list(BASES), size=length))
        for name, length in (("chrA", 3000), ("chrB", 1500), ("chrC", 700))
    }
    a = list(chromosomes["chrA"])
    # The windows of g8 and g9 hold the same bases, so they score alike.
    a[200:800] = a[1000:1600]
    # An N in the windows of g2 and g5, and windows of g7 and g11 of N alone.
    a[1630:1634] = "NNNN"
    a[2300:2900] = "N" * 600
    for start, stop in ((800, 1000), (2200, 2300), (2900, 3000)):
        a[start:stop] = "A" * (stop - start)
    chromosomes["chrA"] = "".join(a)
    chromosomes["chrB"] = "A" * 800 + chromosomes["chrB"][800:]
    chromosomes["chrC"] = "A" * 600 + chromosomes["chrC"][600:]
    path = tmp_path / "genome.fa"
    path.write_text("".join(f">{n}\n{s}\n" for n, s in chromosomes.items()))
    return str(path), chromosomes


def _genes() -> pd.DataFrame:
    """Genes, and the bases of each window from 500 before to 100 after its start."""
    rows = [
        # name, chrom, start, end, strand, first and last base of the window
        ("g1", "chrA", 1500, 1900, "+", 1000, 1600),
        ("g2", "chrA", 1100, 1700, "-", 1600, 2200),
        ("g3", "chrA", 120, 400, "+", 0, 220),  # starts before the chromosome
        ("g4", "chrB", 1000, 1450, "-", 1350, 1500),  # ends after the chromosome
        ("g5", "chrA", 1700, 2000, "+", 1200, 1800),
        ("dup", "chrA", 2000, 2200, "+", 1500, 2100),
        ("dup", "chrB", 600, 900, "-", 800, 1400),
        ("g6", "chrZ", 100, 300, "+", 0, 0),  # on a chromosome the genome lacks
        ("g7", "chrA", 2800, 2850, "+", 2300, 2900),
        ("g8", "chrA", 700, 900, "+", 200, 800),
        ("g9", "chrA", 1500, 1600, "+", 1000, 1600),
        ("g10", "chrC", 650, 700, "-", 600, 700),  # starts at the last base
        ("g11", "chrA", 2800, 2810, "+", 2300, 2900),
    ]
    columns = ["gene_name", "chrom", "start", "end", "strand", "from", "to"]
    frame = pd.DataFrame(rows, columns=columns)
    return frame.assign(gene_id=frame["gene_name"], gene_type="protein_coding")


def _motifs() -> list[Motif]:
    rng = np.random.default_rng(8)
    return [
        Motif(f"MA{index:04d}.1", f"TF{index}", rng.gamma(0.6, 4.0, size=(width, 4)))
        for index, width in enumerate((5, 7, 9, 12))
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


def _expected_ranks(chromosomes, genes, motifs, *, pseudocount):
    kept = genes[genes["chrom"].isin(chromosomes)]
    windows = [
        chromosomes[chrom][start:stop]
        for chrom, start, stop in zip(kept.chrom, kept["from"], kept.to, strict=True)
    ]
    pooled = "".join(windows)
    background = np.array([pooled.count(base) for base in BASES], dtype=float)
    background /= background.sum()
    names = list(dict.fromkeys(kept["gene_name"]))
    ranks = np.empty((len(motifs), len(names)), dtype=np.int64)
    for row, motif in enumerate(motifs):
        matrix = _log_odds(motif.counts, background, pseudocount)
        score = dict.fromkeys(names, -np.inf)
        for name, window in zip(kept["gene_name"], windows, strict=True):
            score[name] = max(score[name], round(_best_score(window, matrix), 9))
        # Names of equal score take the middle of the places that they fill.
        for name in names:
            better = sum(score[other] > score[name] for other in names)
            alike = sum(score[other] == score[name] for other in names)
            ranks[row, names.index(name)] = (2 * better + alike - 1) // 2
    return names, ranks


def test_genes_rank_as_the_definition_ranks_them(tmp_path, monkeypatch):
    # Four motifs in blocks of three, so a block of its own holds the last.
    monkeypatch.setattr(databases, "_MOTIFS_PER_BLOCK", 3)
    path, chromosomes = _genome(tmp_path)
    genes, motifs = _genes(), _motifs()
    messages: list[str] = []
    sink = logger.add(lambda m: messages.append(m.record["message"]), level="WARNING")
    try:
        with IndexedFasta(path) as genome:
            database = rank_genes_by_motifs(
                genome, genes, motifs, tmp_path / "ranks.feather", pseudocount=0.3
            )
    finally:
        logger.remove(sink)

    names, expected = _expected_ranks(chromosomes, genes, motifs, pseudocount=0.3)
    found, ranks = database.ranks(names)
    assert isinstance(database, RankingDatabase)
    assert database.rowNames.tolist() == [motif.motifId for motif in motifs]
    assert sorted(found.tolist()) == sorted(names) and "g6" not in database
    np.testing.assert_array_equal(ranks, expected[:, [names.index(n) for n in found]])
    assert set(pl.read_ipc_schema(tmp_path / "ranks.feather").values()) == {
        pl.Int32,
        pl.String,
    }
    assert messages == [
        "Leaving out 1 genes on chromosomes that the genome does not hold: 'chrZ'"
    ]
    # g1, g8 and g9 have windows of the same bases, and g7 and g11 of N alone.
    of = dict(zip(names, expected.T, strict=True))
    assert (of["g1"] == of["g8"]).all() and (of["g1"] == of["g9"]).all()
    assert (of["g7"] == len(names) - 2).all() and (of["g11"] == of["g7"]).all()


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

    def rank_of_near(shift: int) -> int:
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
        with IndexedFasta(fasta) as genome:
            database = rank_genes_by_motifs(
                genome,
                genes,
                [motif, other],
                tmp_path / f"r_{shift}.feather",
                upstream=upstream,
                downstream=downstream,
                background="even",
            )
        return int(database.ranks(["near"])[1][0, 0])

    # Inside the window, "near" ties with "full" for ranks 0 and 1, whose mean
    # rounds down to 0. One base beyond, its match is cut and it ranks second.
    assert rank_of_near(0) == 0
    assert rank_of_near(1) == 1


def test_threads_change_no_rank(tmp_path, monkeypatch):
    path, _ = _genome(tmp_path)
    monkeypatch.chdir(tmp_path)

    def ranks(nthreads: int) -> tuple[np.ndarray, np.ndarray]:
        with IndexedFasta(path) as genome:
            # A file name without a folder goes to the working folder.
            database = rank_genes_by_motifs(
                genome, _genes(), _motifs(), f"{nthreads}.feather", nthreads=nthreads
            )
        return database.ranks(list(database.featureNames))

    one, two = ranks(1), ranks(2)

    assert one[0].tolist() == two[0].tolist()
    np.testing.assert_array_equal(one[1], two[1])


def test_scores_that_only_rounding_parts_share_a_rank(tmp_path):
    # AAA and CCC add the same three scores in another order, whose sums in
    # float64 differ in the last bit. A window of N has no stretch to score.
    counts = np.array([[2, 38, 0, 0], [3, 3, 17, 17], [38, 2, 0, 0]], dtype=float)
    matrix = log_odds_matrix(counts, np.full(4, 0.25), pseudocount=0.8)
    in_order = [matrix[0, base] + matrix[1, base] + matrix[2, base] for base in (0, 1)]
    assert in_order[0] != in_order[1] and abs(in_order[0] - in_order[1]) < 1e-12
    fasta = tmp_path / "genome.fa"
    fasta.write_text(f">chr1\n{'A' * 100}{'C' * 100}{'N' * 100}\n")
    genes = pd.DataFrame(
        {
            "chrom": "chr1",
            "start": [50, 150, 250],
            "end": [60, 160, 260],
            "strand": "+",
            "gene_name": ["of A", "of C", "of N"],
        }
    )
    other = Motif("MA0002.1", "other", np.full((3, 4), 10.0))

    with IndexedFasta(fasta) as genome:
        database = rank_genes_by_motifs(
            genome,
            genes,
            [Motif("MA0001.1", "three", counts), other],
            tmp_path / "ranks.feather",
            upstream=20,
            downstream=10,
            background="even",
        )
    names, ranks = database.ranks(["of A", "of C", "of N"])

    # Places 0 and 1 share their mean, 0.5, rounded down.
    assert dict(zip(names.tolist(), ranks[0].tolist(), strict=True)) == {
        "of A": 0,
        "of C": 0,
        "of N": 2,
    }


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
    from cytearc.features.genomic.motifs import score_threshold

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


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"genes": "chroms"}, "No chromosome is named in both the regions .*'1'"),
        ({"genes": "none"}, "genes holds no genes"),
        ({"genes": "unnamed"}, "1 genes without a gene_name, such as one on chrB"),
        (
            {"genes": "past the end"},
            "Gene 'g10' starts at base 701 of chrC, which has 700 bases in the genome",
        ),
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
    elif change.get("genes") == "none":
        genes = genes[:0]
    elif change.get("genes") == "unnamed":
        genes.loc[3, "gene_name"] = np.nan
    elif change.get("genes") == "past the end":
        genes.loc[11, ["start", "end", "strand"]] = [700, 740, "+"]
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


@pytest.mark.parametrize("path", ["no such folder/ranks.feather", "~/ranks.feather"])
def test_a_path_in_no_folder_is_refused_before_the_scan(tmp_path, monkeypatch, path):
    from cytearc.features.genomic import motifs

    def scan(*_args):
        raise AssertionError("the genome was scanned")

    monkeypatch.setattr(motifs, "best_motif_scores", scan)
    monkeypatch.chdir(tmp_path)
    fasta, _ = _genome(tmp_path)

    with (
        IndexedFasta(fasta) as genome,
        pytest.raises(FileNotFoundError, match="which does not exist"),
    ):
        rank_genes_by_motifs(genome, _genes(), _motifs(), path)
