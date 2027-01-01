"""Co-regulated gene programs: genes that rise and fall together as a unit.

Programs are found from expression alone, so they need no chromatin data:
genes are standardized across independent samples (metacells or pseudobulk
groups, each from its own cells), each gene is linked to the genes it
correlates with most, and the gene graph is partitioned with the Leiden
algorithm, or as many programs are found as have distinct average profiles.
The links can be drawn as a network, and every measured gene can be looked up
by the program that it follows most closely. Motif enrichment of each
program's genes then nominates the transcription factors that may drive it,
and overlap tests relate programs to regulons.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix, csr_matrix, triu

from ..utils.arguments import integer_argument, names_argument, quoted_examples

from .cistarget import enrich_signature
from .databases import RankingDatabase

__all__ = [
    "GENE_STATUSES",
    "GeneProgramParameters",
    "closest_programs",
    "coexpression_links",
    "gene_programs",
    "program_regulators",
    "program_scores",
    "set_overlaps",
]

#: What ``closest_programs`` says of each gene: it is in a program; it has the
#: same value in every sample; the programs were found without it; it follows
#: no program closely enough; or it follows one closely enough, but the search
#: left it out.
GENE_STATUSES = ("grouped", "constant", "not_candidate", "weak", "missed")

# The leading components of the samples on which programs are searched for.
_COMPONENTS = 100

# The Leiden resolution that finds the groups of small programs when every gene
# is linked. It falls in proportion to the share of genes that are, down to 1.
_SMALL_RESOLUTION = 4.0


@dataclass(frozen=True, slots=True)
class GeneProgramParameters:
    """Settings of gene-program discovery.

    Attributes:
        nNeighbors: Most correlated genes linked to each gene.
        minCorrelation: Links need at least this Pearson correlation.
        resolution: Leiden resolution of the gene graph.
        minMembership: Genes correlating less than this with the mean profile
            of their program's other genes are left unassigned.
        alpha: A screen against chance groupings: a gene's membership must
            also exceed the correlation that is significantly positive at this
            family-wise level over all genes (one-sided Fisher z, Bonferroni)
            for that many independent samples. It assumes independent samples
            and ignores that each program was chosen from the same
            correlations, so it is a filter, not a calibrated test of the
            programs.
        minSize: Programs with fewer genes are left unassigned.
        seed: Leiden random seed.
        maxProgramCorrelation: The highest Pearson correlation between the
            average profiles of two programs, between 0 and 1. It finds the
            number of programs from the profiles, as ``gene_programs``
            describes, and uses neither ``resolution`` nor ``minCorrelation``.
            A lower limit gives fewer, broader programs. None, the default,
            partitions the graph.
    """

    nNeighbors: int = 15
    minCorrelation: float = 0.2
    resolution: float = 1.0
    minMembership: float = 0.3
    alpha: float = 0.05
    minSize: int = 10
    seed: int = 0
    maxProgramCorrelation: float | None = None

    def __post_init__(self) -> None:
        integer_argument(self.nNeighbors, "nNeighbors", minimum=1)
        integer_argument(self.minSize, "minSize", minimum=2)
        integer_argument(self.seed, "seed", minimum=0)
        # Negative links would give the modularity graph negative weights.
        if not 0 <= self.minCorrelation < 1:
            raise ValueError("minCorrelation must lie in [0, 1)")
        if not -1 <= self.minMembership < 1:
            raise ValueError("minMembership must lie in [-1, 1)")
        if not 0 < self.alpha < 1:
            raise ValueError("alpha must lie in (0, 1)")
        if not self.resolution > 0:
            raise ValueError("resolution must be positive")
        if self.maxProgramCorrelation is not None and not (
            0 < self.maxProgramCorrelation < 1
        ):
            raise ValueError("maxProgramCorrelation must lie in (0, 1)")


def _standardize(profiles: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    values = np.asarray(profiles, dtype=np.float64)
    centered = values - values.mean(axis=0)
    norms = np.sqrt((centered * centered).sum(axis=0))
    # Rounding of the mean can leave a constant gene a norm above zero.
    varying = (norms > 0) & (np.ptp(values, axis=0) > 0)
    return centered[:, varying] / norms[varying], varying


def _gene_names(profiles: pd.DataFrame) -> np.ndarray:
    """Return the gene of each column of a table of at least four samples."""
    names: np.ndarray = profiles.columns.to_numpy(dtype=object).astype(str)
    if len(profiles) < 4:
        raise ValueError("Programs need at least four samples")
    if len(set(names)) != len(names):
        raise ValueError("Profile columns must name unique genes")
    return names


def _finite_values(profiles: pd.DataFrame) -> np.ndarray:
    values: np.ndarray = profiles.to_numpy(dtype=np.float64)
    infinite = np.flatnonzero(~np.isfinite(values).all(axis=0))
    if len(infinite):
        raise ValueError(
            "profiles must hold finite values, which these genes do not: "
            + quoted_examples(profiles.columns[infinite])
        )
    return values


def _require_genes(genes: pd.Index, held: pd.Index, argument: str, holder: str) -> None:
    """Raise unless ``held``, the genes of ``holder``, has every gene of ``argument``."""
    lacking = genes[~genes.isin(held)]
    if len(lacking):
        raise ValueError(
            f"{holder} must hold the genes of {argument}; it lacks "
            + quoted_examples(lacking)
        )


def _least_membership(
    parameters: GeneProgramParameters, n_genes: int, n_samples: int
) -> float:
    """Return the correlation that a gene needs with its program's other genes."""
    from scipy.stats import norm

    # One-sided Fisher z critical correlation, Bonferroni-corrected over genes.
    z = norm.isf(parameters.alpha / n_genes)
    return max(parameters.minMembership, float(np.tanh(z / np.sqrt(n_samples - 3))))


def _link_graph(
    unit: np.ndarray, k: int, min_correlation: float, block_size: int
) -> csr_matrix:
    """Link each gene to the ``k`` genes it correlates with most, as a symmetric graph.

    ``unit`` holds standardized profiles, samples by genes, and ``block_size``
    genes are compared with all others at once.
    """
    n_genes = unit.shape[1]
    if n_genes <= k:
        raise ValueError("Programs need more varying genes than nNeighbors")
    block_size = integer_argument(block_size, "block_size", minimum=1)
    rows: list[np.ndarray] = []
    columns: list[np.ndarray] = []
    weights: list[np.ndarray] = []
    for start in range(0, n_genes, block_size):
        stop = min(start + block_size, n_genes)
        block = unit[:, start:stop].T @ unit
        block[np.arange(stop - start), np.arange(start, stop)] = -np.inf
        nearest = np.argpartition(-block, k, axis=1)[:, :k]
        values = np.take_along_axis(block, nearest, axis=1)
        keep = values >= min_correlation
        rows.append(np.repeat(np.arange(start, stop), k)[keep.reshape(-1)])
        columns.append(nearest.reshape(-1)[keep.reshape(-1)])
        weights.append(values.reshape(-1)[keep.reshape(-1)])
    graph = coo_matrix(
        (np.concatenate(weights), (np.concatenate(rows), np.concatenate(columns))),
        shape=(n_genes, n_genes),
    ).tocsr()
    graph = graph.maximum(graph.T).tocsr()
    graph.eliminate_zeros()
    return graph


def _others_correlation(unit: np.ndarray) -> np.ndarray:
    """Correlate each gene with the mean of the other genes of ``unit``.

    A mean that included the gene would correlate with it by chance alone.
    """
    total = unit.sum(axis=1)
    dots = unit.T @ total
    with np.errstate(divide="ignore", invalid="ignore"):
        correlation: np.ndarray = (dots - 1) / np.sqrt(total @ total - 2 * dots + 1)
    return correlation


def _beyond_the_others(unit: np.ndarray) -> np.ndarray:
    """Return what is left of each gene's profile without the mean of the other genes."""
    others = unit.sum(axis=1, keepdims=True) - unit
    others /= np.maximum(np.linalg.norm(others, axis=0), 1e-12)
    left = unit - others * (unit * others).sum(axis=0)
    return np.asarray(left / np.maximum(np.linalg.norm(left, axis=0), 1e-12))


def _leading_coordinates(unit: np.ndarray) -> np.ndarray:
    """Return coordinates of the genes between which distances are as between their profiles.

    More than ``_COMPONENTS`` samples are reduced to that many leading
    components, which hold all but noise of single genes, so that searching
    thousands of samples costs as much as searching a hundred.
    """
    from scipy.linalg import eigh, helmert

    n_samples, n_genes = unit.shape
    if n_samples <= _COMPONENTS:
        return np.asarray(unit.T * np.sqrt(n_samples), order="C")
    fewer_genes = n_genes < n_samples
    gram = unit.T @ unit if fewer_genes else unit @ unit.T
    last = len(gram) - 1
    values, vectors = eigh(gram, subset_by_index=(max(0, last + 1 - _COMPONENTS), last))
    if fewer_genes:
        scores = vectors * np.sqrt(np.maximum(values, 0.0))
    else:
        scores = unit.T @ vectors
    # The search takes profiles that add up to zero. Turned into one dimension
    # more, the scores do, and their distances stay.
    turn = helmert(scores.shape[1] + 1)
    return np.asarray(scores @ turn * np.sqrt(n_samples), order="C")


def _kept(genes: np.ndarray, follow: Callable[[np.ndarray], np.ndarray]) -> np.ndarray:
    """Drop the genes that do not follow the others, until all that are left do."""
    while len(genes) and not (close := follow(genes)).all():
        genes = genes[close]
    return genes


def _distinct_programs(
    unit: np.ndarray,
    parameters: GeneProgramParameters,
    least: float,
    block_size: int,
    nthreads: int,
) -> list[np.ndarray]:
    """Group genes into programs for as long as one fits whose average is distinct."""
    from ..clustering.profile_modules import find_modules

    limit = parameters.maxProgramCorrelation
    assert limit is not None
    modules = find_modules(
        _leading_coordinates(unit),
        limit,
        min_size=parameters.minSize,
        order=np.arange(unit.shape[1]),
        nthreads=nthreads,
        description="Finding gene programs",
    )
    programs = [np.flatnonzero(modules == number) for number in np.unique(modules)]
    if unit.shape[1] > parameters.nNeighbors:
        programs = _with_small_programs(
            unit, programs, parameters, least, block_size, nthreads
        )

    def members(genes: np.ndarray) -> np.ndarray:
        return _kept(genes, lambda genes: _others_correlation(unit[:, genes]) >= least)

    programs = [members(genes) for genes in programs]
    while True:
        programs = [genes for genes in programs if len(genes) >= parameters.minSize]
        if len(programs) < 2:
            return programs
        alike = np.corrcoef([unit[:, genes].mean(axis=1) for genes in programs])
        np.fill_diagonal(alike, -1.0)
        first, second = sorted(np.unravel_index(np.argmax(alike), alike.shape))
        if alike[first, second] <= limit:
            return programs
        programs[first] = members(np.union1d(programs[first], programs.pop(second)))


def _with_small_programs(
    unit: np.ndarray,
    programs: list[np.ndarray],
    parameters: GeneProgramParameters,
    least: float,
    block_size: int,
    nthreads: int,
) -> list[np.ndarray]:
    """Add the programs that are too small for the search to ``programs``.

    The search needs 2% of the genes in each program, so among many genes it
    spreads the genes of a small one over others. They still correlate with
    each other in what those programs leave unexplained. Genes that are linked
    by such correlations form groups, and a gene moves to its group where it
    follows the group's other genes more closely than those of its program.
    """
    from ..clustering import leiden_membership

    unexplained = np.empty_like(unit)
    followed = np.empty(unit.shape[1])
    for genes in programs:
        unexplained[:, genes] = _beyond_the_others(unit[:, genes])
        followed[genes] = _others_correlation(unit[:, genes])
    links = _link_graph(unexplained, parameters.nNeighbors, least, block_size)
    # The more genes are linked, the more Leiden hides small groups in large ones.
    linked = np.count_nonzero(np.diff(links.indptr)) / len(followed)
    groups = leiden_membership(
        links, max(1.0, _SMALL_RESOLUTION * linked), parameters.seed, nthreads=nthreads
    )

    def follow(genes: np.ndarray) -> np.ndarray:
        closer: np.ndarray = _others_correlation(unit[:, genes]) > followed[genes]
        return closer & (_others_correlation(unexplained[:, genes]) >= least)

    small = [
        _kept(np.flatnonzero(groups == number), follow)
        for number in np.flatnonzero(np.bincount(groups) >= parameters.minSize)
    ]
    small = [genes for genes in small if len(genes) >= parameters.minSize]
    moved = np.concatenate([*small, np.empty(0, dtype=np.intp)])
    return [np.setdiff1d(genes, moved) for genes in programs] + small


def gene_programs(
    profiles: pd.DataFrame,
    *,
    parameters: GeneProgramParameters = GeneProgramParameters(),
    block_size: int = 2048,
    nthreads: int = 1,
) -> pd.DataFrame:
    """Group genes into co-regulated programs.

    By default, each gene is linked to the genes it correlates with most, and
    the programs are the Leiden partition of these links, whose number
    depends on ``parameters.resolution``.

    With ``parameters.maxProgramCorrelation``, the profiles set the number.
    Programs are added one at a time, each where it brings the genes closest
    to their programs' averages, for as long as one fits: no two averages
    correlate above the limit, and each program holds at least 2% of the genes.
    Smaller programs, down to ``minSize`` genes, are then found among genes
    that still correlate with each other beyond what their programs explain,
    and that follow each other more closely than their programs. The same genes
    give the same programs in any order. Gene programs shade into each other,
    so the number says how many averages are no more alike than the limit, not
    how many separate programs exist.

    ``coexpression_links`` returns the links between genes, and
    ``closest_programs`` the program that each gene follows most closely, with
    the reason why a gene is in none.

    Args:
        profiles: Samples-by-genes expression named by gene, over independent
            samples such as the metacell or pseudobulk profiles of
            ``ds.regulons.profiles``, where ``size_factor="median"`` keeps
            genes with few counts steady. Smoothed or overlapping cells share
            their counts, which inflates every correlation and admits chance
            programs. Constant genes are skipped.
        parameters: Discovery settings.
        block_size: Genes whose correlations are computed at once.
        nthreads: Threads of the search that ``maxProgramCorrelation`` asks
            for. The programs do not depend on it.

    Returns:
        One row per assigned gene with ``source`` (the program, ``P1`` the
        largest), ``target`` (the gene), and ``membership``, the gene's
        Pearson correlation with the mean standardized profile of its
        program's other genes; rows sort by program, then decreasing
        membership.

    Raises:
        ValueError: If ``profiles`` holds fewer than four samples or a gene
            twice. Without ``maxProgramCorrelation``, also if no more genes
            vary than ``nNeighbors``; with it, also if a value is not finite.
    """
    names = _gene_names(profiles)
    nthreads = integer_argument(nthreads, "nthreads", minimum=1)
    if parameters.maxProgramCorrelation is None:
        from ..clustering import leiden_membership

        unit, varying = _standardize(profiles.to_numpy(dtype=np.float64))
        names = names[varying]
        graph = _link_graph(
            unit, parameters.nNeighbors, parameters.minCorrelation, block_size
        )
        labels = leiden_membership(graph, parameters.resolution, parameters.seed)
        groups = [np.flatnonzero(labels == label) for label in np.unique(labels)]
        least = _least_membership(parameters, len(names), len(profiles))
    else:
        # Rows in one piece add up alike in any order of the columns.
        unit, varying = _standardize(np.ascontiguousarray(_finite_values(profiles)))
        names = names[varying]
        # The search starts from genes in the order of their skewness, which
        # depends on neither their names nor their place, scale or level.
        order = np.lexsort((names, (unit * unit * unit).sum(axis=0)))
        unit, names = np.take(unit, order, axis=1), names[order]
        groups = []
        if len(names) >= parameters.minSize:
            least = _least_membership(parameters, len(names), len(profiles))
            groups = _distinct_programs(unit, parameters, least, block_size, nthreads)
    candidates = []
    for members in groups:
        if len(members) < parameters.minSize:
            continue
        membership = _others_correlation(unit[:, members])
        coherent = membership >= least
        if coherent.sum() >= parameters.minSize:
            candidates.append((members[coherent], membership[coherent]))
    candidates.sort(key=lambda item: (-len(item[0]), int(item[0][0])))
    frames = []
    for rank, (members, membership) in enumerate(candidates, start=1):
        frame = pd.DataFrame(
            {"source": f"P{rank}", "target": names[members], "membership": membership}
        ).sort_values("membership", ascending=False, kind="mergesort")
        frames.append(frame)
    if not frames:
        return pd.DataFrame({"source": [], "target": [], "membership": []})
    return pd.concat(frames, ignore_index=True)


def coexpression_links(
    profiles: pd.DataFrame,
    *,
    parameters: GeneProgramParameters = GeneProgramParameters(),
    block_size: int = 2048,
) -> pd.DataFrame:
    """Return the links between each gene and the genes it correlates with most.

    Each gene is linked to the ``nNeighbors`` genes it correlates with most,
    as far as they reach ``minCorrelation``. A gene can have more links, since
    other genes link to it too. ``gene_programs`` partitions these links by
    default. With ``maxProgramCorrelation`` it finds the programs from the
    profiles instead, and the links show which of their genes are most alike.

    Args:
        profiles: Samples-by-genes expression named by gene, as
            ``gene_programs`` takes it. Constant genes have no links.
        parameters: Discovery settings, of which ``nNeighbors`` and
            ``minCorrelation`` choose the links.
        block_size: Genes whose correlations are computed at once.

    Returns:
        One row per pair of linked genes: ``gene_1`` and ``gene_2``, in the
        order of the columns of ``profiles``, and ``correlation``, their
        Pearson correlation. Rows sort by decreasing correlation.

    Raises:
        ValueError: If ``profiles`` holds fewer than four samples, a gene
            twice, values that are not finite, or no more varying genes than
            ``nNeighbors``.
    """
    names = _gene_names(profiles)
    unit, varying = _standardize(_finite_values(profiles))
    names = names[varying]
    graph = _link_graph(
        unit, parameters.nNeighbors, parameters.minCorrelation, block_size
    )
    links = triu(graph, k=1).tocoo()
    order = np.lexsort((links.col, links.row, -links.data))
    return pd.DataFrame(
        {
            "gene_1": pd.array(names[links.row[order]], dtype="string"),
            "gene_2": pd.array(names[links.col[order]], dtype="string"),
            "correlation": links.data[order],
        }
    )


def closest_programs(
    profiles: pd.DataFrame,
    programs: pd.DataFrame,
    *,
    candidates: Sequence[str] | np.ndarray | None = None,
    parameters: GeneProgramParameters = GeneProgramParameters(),
) -> pd.DataFrame:
    """Return the program that each gene follows most closely.

    The table holds every gene of ``profiles``, also genes that the programs
    were found without, and says why a gene is in no program.

    Args:
        profiles: Samples-by-genes expression named by gene, over the samples
            that the programs were found in. It can hold more genes than
            ``gene_programs`` was given.
        programs: Output of ``gene_programs``, or any ``source``/``target``
            table that holds each gene once.
        candidates: The genes that ``gene_programs`` was given, when
            ``profiles`` holds more. Omitted, they are all genes of
            ``profiles``.
        parameters: The settings that ``gene_programs`` was given, of which
            ``minMembership`` and ``alpha`` set how closely a gene must follow
            a program.

    Returns:
        One row per gene, in the order of ``profiles``, with ``gene``;
        ``program``, the program that holds it; ``closest_program``, the one
        that it correlates with most; ``correlation``, its Pearson correlation
        with the mean standardized profile of that program's genes, itself
        left out; and ``status``. The status is ``"grouped"`` for a gene in a
        program and otherwise says why it is in none: ``"constant"``, it has
        the same value in every sample; ``"not_candidate"``, the programs were
        found without it; ``"weak"``, it follows no program closely enough; or
        ``"missed"``, it follows one closely enough, but the search left it
        out. The search compares a gene with the group of genes that it placed
        it in, which can hold genes that the final program does not.
        ``program`` and ``closest_program`` are missing where there is none.

    Raises:
        TypeError: If ``candidates`` is one text.
        ValueError: If ``profiles`` holds fewer than four samples, a gene
            twice or values that are not finite; if ``programs`` holds a gene
            twice; or if a gene of ``programs`` is missing from ``profiles``
            or ``candidates``, or a candidate from ``profiles``.
    """
    names = _gene_names(profiles)
    unit, varying = _standardize(_finite_values(profiles))
    if not {"source", "target"} <= set(programs.columns):
        raise ValueError("programs needs source and target columns")
    genes = pd.Index(names)
    targets = pd.Index(programs["target"].to_numpy(dtype=object).astype(str))
    repeated = targets[targets.duplicated()].unique()
    if len(repeated):
        raise ValueError(
            "programs must hold each gene once; it repeats " + quoted_examples(repeated)
        )
    _require_genes(targets, genes, "programs", "profiles")
    candidate = np.ones(len(names), dtype=bool)
    if candidates is not None:
        given = pd.Index(names_argument(candidates, "candidates"))
        _require_genes(given, genes, "candidates", "profiles")
        _require_genes(targets, given, "programs", "candidates")
        candidate = genes.isin(given)
    codes, labels = pd.factorize(programs["source"].to_numpy(dtype=object).astype(str))
    program = np.full(len(names), -1, dtype=np.int64)
    program[genes.get_indexer(targets)] = codes
    correlation = np.full((len(names), len(labels)), np.nan)
    for code in range(len(labels)):
        inside = program[varying] == code
        total = unit[:, inside].sum(axis=1)
        # Leave each gene of the program out of the sum it is compared with.
        dots = unit.T @ total
        squares = total @ total - (2 * dots - 1) * inside
        # A sum that is only rounding, as of genes that cancel, has no profile.
        defined = squares > 1e-12 * inside.sum() ** 2
        correlation[np.flatnonzero(varying)[defined], code] = np.clip(
            (dots - inside)[defined] / np.sqrt(squares[defined]), -1, 1
        )
    closest = np.full(len(names), -1, dtype=np.int64)
    best = np.full(len(names), np.nan)
    followed = np.flatnonzero(np.isfinite(correlation).any(axis=1))
    if len(followed):
        closest[followed] = np.nanargmax(correlation[followed], axis=1)
        best[followed] = correlation[followed, closest[followed]]
    tested = int((candidate & varying).sum())
    close = np.zeros(len(names), dtype=bool)
    if tested:
        close = best >= _least_membership(parameters, tested, len(profiles))
    grouped, constant, not_candidate, weak, missed = GENE_STATUSES
    status = np.select(
        [program >= 0, ~varying, ~candidate, close],
        [grouped, constant, not_candidate, missed],
        default=weak,
    )
    # The code -1, of a gene without a program, reads the missing value.
    label = np.append(labels.astype(object), pd.NA)
    return pd.DataFrame(
        {
            "gene": pd.array(names, dtype="string"),
            "program": pd.array(label[program], dtype="string"),
            "closest_program": pd.array(label[closest], dtype="string"),
            "correlation": best,
            "status": pd.array(status, dtype="string"),
        }
    )


def program_scores(profiles: pd.DataFrame, programs: pd.DataFrame) -> pd.DataFrame:
    """Mean standardized profile of each program's genes in each sample.

    Args:
        profiles: Samples-by-genes values named by gene.
        programs: Output of ``gene_programs``.

    Returns:
        A samples-by-programs DataFrame indexed like ``profiles``.
    """
    names = profiles.columns.to_numpy(dtype=object).astype(str)
    values = profiles.to_numpy(dtype=np.float64)
    centered = values - values.mean(axis=0)
    spread = centered.std(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        z = centered / np.where(spread > 0, spread, np.nan)
    position = {name: index for index, name in enumerate(names)}
    result = {}
    for program, group in programs.groupby("source", sort=False):
        index = [position[gene] for gene in group["target"] if gene in position]
        result[program] = np.nanmean(z[:, index], axis=1) if index else np.nan
    return pd.DataFrame(result, index=profiles.index)


def program_regulators(
    programs: pd.DataFrame,
    database: RankingDatabase,
    annotations: pd.DataFrame,
    *,
    rank_threshold: int = 5000,
    auc_threshold: float = 0.05,
    nes_threshold: float = 3.0,
    categories: Sequence[str] | None = None,
    profiles: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Nominate the transcription factors whose motifs explain each program.

    Each program's genes are tested with cisTarget against a gene-based
    ranking database, as pySCENIC tests modules, and enriched motifs are
    assigned to factors by the annotation table. A large program enriches
    many weak motifs. The 200 genes that follow it most closely, which
    ``programs.groupby("source").head(200)`` keeps, name known factors more
    often than all its genes do. Pass ``profiles`` to check that each factor's
    own expression follows its program.

    Args:
        programs: Output of ``gene_programs`` (any ``source``/``target`` table).
        database: Gene-based ranking database.
        annotations: Output of ``read_motif_annotations``.
        rank_threshold, auc_threshold, nes_threshold: cisTarget settings.
        categories: Annotation categories to accept; all when omitted.
        profiles: Samples-by-genes expression named by gene, such as metacell
            profiles.

    Returns:
        One row per program, enriched motif, and annotated factor: ``program``,
        ``TF``, ``motif``, ``NES``, ``AUC``, ``n_targets`` (leading-edge
        genes), and ``category``, sorted by program and decreasing NES. With
        ``profiles``, ``correlation`` is the Pearson correlation of the
        factor's expression with the program's ``program_scores`` across
        samples, NaN for a factor without a varying profile.
    """
    table = annotations
    if categories is not None:
        table = table.loc[table["category"].isin(list(categories))]
    by_motif = table.groupby("motif")
    rows = []
    for program, group in programs.groupby("source", sort=False):
        genes, ranks = database.ranks(group["target"])
        if len(genes) < 2:
            continue
        result = enrich_signature(
            ranks,
            database.rowNames,
            genes,
            database.total,
            rank_threshold=min(rank_threshold, database.total - 1),
            auc_threshold=auc_threshold,
            nes_threshold=nes_threshold,
        )
        for motif, auc, nes, _rank, n_targets in result.table.itertuples(index=False):
            if motif not in by_motif.groups:
                continue
            for tf, category in (
                by_motif.get_group(motif)[["TF", "category"]]
                .drop_duplicates()
                .itertuples(index=False)
            ):
                rows.append((program, tf, motif, nes, auc, n_targets, category))
    columns = ["program", "TF", "motif", "NES", "AUC", "n_targets", "category"]
    frame = pd.DataFrame.from_records(rows, columns=columns)
    if profiles is not None:
        scores = program_scores(profiles, programs)
        with np.errstate(invalid="ignore", divide="ignore"):
            frame["correlation"] = [
                profiles[tf].corr(scores[program]) if tf in profiles.columns else np.nan
                for program, tf in zip(frame["program"], frame["TF"], strict=True)
            ]
    return frame.sort_values(
        ["program", "NES", "TF"], ascending=[True, False, True], kind="mergesort"
    ).reset_index(drop=True)


def set_overlaps(
    queries: pd.DataFrame,
    references: pd.DataFrame,
    universe: Sequence[str] | np.ndarray,
) -> pd.DataFrame:
    """Test every query set for overlap with every reference set.

    Args:
        queries: ``source`` (set) and ``target`` (gene) columns, such as
            programs.
        references: ``source`` and ``target`` columns, such as regulons.
        universe: Genes that could have been in any set.

    Returns:
        ``query``, ``reference``, ``overlap``, ``expected``, ``odds_ratio``,
        one-sided hypergeometric ``p_value``, and Benjamini-Hochberg ``q_value``
        across all tests.
    """
    from scipy.stats import hypergeom

    from ..features.statistical import adjust_pvalues

    genes = set(np.asarray(universe, dtype=object).astype(str))
    total = len(genes)
    query_sets = {
        str(name): set(group["target"].astype(str)) & genes
        for name, group in queries.groupby("source")
    }
    reference_sets = {
        str(name): set(group["target"].astype(str)) & genes
        for name, group in references.groupby("source")
    }
    rows = []
    for query, members in query_sets.items():
        for reference, targets in reference_sets.items():
            overlap = len(members & targets)
            expected = len(members) * len(targets) / total if total else np.nan
            p_value = float(
                hypergeom.sf(overlap - 1, total, len(targets), len(members))
            )
            a = overlap
            b = len(members) - overlap
            c = len(targets) - overlap
            d = total - len(members) - len(targets) + overlap
            # As scipy's fisher_exact: undefined when a margin is empty.
            if 0 in (a + b, c + d, a + c, b + d):
                odds = np.nan
            else:
                odds = (a * d) / (b * c) if b * c > 0 else np.inf
            rows.append((query, reference, overlap, expected, odds, p_value))
    frame = pd.DataFrame.from_records(
        rows,
        columns=["query", "reference", "overlap", "expected", "odds_ratio", "p_value"],
    )
    frame["q_value"] = (
        adjust_pvalues(frame["p_value"].to_numpy(), method="fdr_bh")
        if len(frame)
        else []
    )
    return frame
