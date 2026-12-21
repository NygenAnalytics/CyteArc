"""cisTarget ranking databases and motif-to-transcription-factor annotations."""

import os
import re
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import pandas as pd

from ..metadata.records import MISSING_TEXT, parse_numbers
from ..utils.arguments import float_argument, integer_argument, quoted_examples
from ..utils.delimited import require_columns, text_chunks, text_layout
from ..utils.logging import logger
from ..utils.numba import numba_threads

if TYPE_CHECKING:
    from ..features.genomic.motifs import Motif
    from ..features.genomic.sequence import IndexedFasta

__all__ = [
    "RankingDatabase",
    "motif_annotations",
    "rank_genes_by_motifs",
    "read_motif_annotations",
]

# Motifs whose scores of every gene rank_genes_by_motifs holds at once.
_MOTIFS_PER_BLOCK = 64

#: Names that a cisTarget rankings database gives its column of motifs or tracks.
INDEX_COLUMNS = ("motifs", "tracks")

#: ``.tbl`` columns that annotation filtering and pruning read. The header
#: names the first ``#motif_id``; its ``#`` is not part of the name.
ANNOTATION_COLUMNS = (
    "motif_id",
    "gene_name",
    "motif_similarity_qvalue",
    "orthologous_identity",
    "description",
)
# Rows of an annotation table parsed at a time.
_ANNOTATION_CHUNK_ROWS = 100_000


def _polars() -> Any:
    try:
        import polars
    except ImportError as exc:
        raise ImportError(
            "Reading cisTarget databases needs polars; install cytearc[regulons]"
        ) from exc
    return polars


class RankingDatabase:
    """A cisTarget rankings database read column by column.

    A database is a Feather version 2 (Arrow IPC) file whose rows are motifs
    or tracks and whose columns are ranked features, genes or regions, plus
    one index column naming the rows. Each value is the zero-based rank of a
    feature in that motif's ranking of all ``total`` features. Only the
    columns of requested features are read and decompressed, so databases far
    larger than memory can be queried.

    Args:
        path: Database file, such as
            ``hg38_10kbp_up_10kbp_down_full_tx_v10_clust.genes_vs_motifs.rankings.feather``.
        name: Display name; the file name when omitted.
    """

    def __init__(
        self, path: str | os.PathLike[str], *, name: str | None = None
    ) -> None:
        polars = _polars()
        self.path = Path(path)
        if not self.path.is_file():
            raise FileNotFoundError(f"Ranking database {self.path} does not exist")
        with open(self.path, "rb") as handle:
            header = handle.read(6)
            handle.seek(-6, os.SEEK_END)
            footer = handle.read(6)
        if header != b"ARROW1" or footer != b"ARROW1":
            raise ValueError(
                f"{self.path.name} is not a Feather version 2 file; convert legacy "
                "Feather version 1 databases first"
            )
        self.name = name or self.path.name
        schema = polars.read_ipc_schema(self.path)
        names = list(schema)
        index = [column for column in names if column in INDEX_COLUMNS]
        if len(index) != 1:
            raise ValueError(
                f"{self.path.name} must have exactly one index column named one of "
                f"{INDEX_COLUMNS}, found {index}"
            )
        self.indexColumn = index[0]
        self.featureNames: tuple[str, ...] = tuple(
            column for column in names if column != self.indexColumn
        )
        # A scores database holds floats beside its rankings; ranks are integers.
        if not all(schema[name].is_integer() for name in self.featureNames):
            raise ValueError(
                f"{self.path.name} holds non-integer values; pass a rankings "
                "database, not a scores database"
            )
        self._position = {name: index for index, name in enumerate(self.featureNames)}
        index_frame = polars.read_ipc(self.path, columns=[self.indexColumn])
        self.rowNames = np.asarray(
            index_frame.get_column(self.indexColumn).to_list(), dtype=object
        ).astype(str)
        if len(self.rowNames) < 2:
            raise ValueError(f"{self.path.name} must rank at least two motifs")

    @property
    def total(self) -> int:
        """Number of ranked features."""
        return len(self.featureNames)

    def __contains__(self, feature: object) -> bool:
        return feature in self._position

    def __repr__(self) -> str:
        return (
            f"RankingDatabase({self.name!r}, rows={len(self.rowNames)}, "
            f"features={self.total})"
        )

    def ranks(self, features: Iterable[str]) -> tuple[np.ndarray, np.ndarray]:
        """Read the ranks of the features that the database ranks.

        Args:
            features: Feature names; names the database does not rank are
                skipped, as ctxcore does.

        Returns:
            The found feature names in database column order, and their
            ``(rows, found)`` int32 ranks.
        """
        polars = _polars()
        wanted = {str(feature) for feature in features}
        found = sorted(
            (self._position[name] for name in wanted if name in self._position)
        )
        names = np.asarray([self.featureNames[index] for index in found], dtype=object)
        ranks = np.empty((len(self.rowNames), len(found)), dtype=np.int32)
        if len(found) == 0:
            return names.astype(str), ranks
        frame = polars.read_ipc(self.path, columns=names.tolist())
        if frame.height != len(self.rowNames):
            raise ValueError(f"{self.path.name} returned misaligned rank columns")
        for index, name in enumerate(names):
            ranks[:, index] = frame.get_column(name).to_numpy()
        if np.any(ranks < 0) or np.any(ranks >= self.total + 1):
            raise ValueError(f"{self.path.name} holds ranks outside 0..{self.total}")
        return names.astype(str), ranks


def rank_genes_by_motifs(
    genome: "IndexedFasta",
    genes: pd.DataFrame,
    motifs: Sequence["Motif"],
    path: str | os.PathLike[str],
    *,
    upstream: int = 500,
    downstream: int = 100,
    background: Literal["subject", "even"] | Sequence[float] | np.ndarray = "subject",
    pseudocount: float = 0.8,
    nthreads: int = 1,
) -> RankingDatabase:
    """Rank genes by how well each motif matches near their start, as a cisTarget database.

    A gene's window holds the ``upstream`` bases before its start and the
    ``downstream`` bases from its start on, on its strand and within its
    chromosome. Its score for a motif is the motif's best log-odds score on
    either strand of a stretch of the window as wide as the motif that holds
    no N or other ambiguity code, and a gene without one scores lowest. The
    log-odds are those of ``match_motifs``, against the ``background``. A gene
    name that several genes share, such as a gene of the pseudoautosomal
    regions of X and Y, takes its best score of all their windows.

    Each motif ranks the gene names by decreasing score. Names whose scores
    are equal to 9 decimals share their mean rank, rounded down to a whole
    number, as those without a stretch to score do, so the ranks do not depend
    on chance. The zero-based ranks go to a Feather file with a row for each
    motif, named in a ``motifs`` column, and a column for each gene name, which
    ``RankingDatabase`` reads and ``prune_modules`` takes. Writing it needs
    polars, of the ``regulons`` extra. Genes on chromosomes that the genome
    does not hold are left out, with a warning that names the chromosomes.

    Args:
        genome: Genome of the genes.
        genes: Genes with ``chrom``, ``start``, ``end``, ``strand`` and
            ``gene_name`` columns, such as ``read_gene_annotation`` returns.
        motifs: Two motifs or more to rank by, such as ``read_jaspar_motifs``
            returns.
        path: Feather file to write.
        upstream: Bases before a gene's start in its window.
        downstream: Bases from a gene's start on in its window.
        background: ``"subject"`` uses the pooled base frequencies of the
            windows, ``"even"`` uses 0.25 each, or pass four frequencies.
        pseudocount: Total pseudocount per motif position, split by the
            background.
        nthreads: Threads that score the windows. The ranks do not depend
            on it.

    Returns:
        The written database.

    Raises:
        ImportError: If polars is not installed.
        FileNotFoundError: If the folder of ``path`` does not exist.
        ValueError: If an argument cannot be ranked by, such as genes on
            none of the genome's chromosomes, or genes without a name or past
            the end of their chromosome; the message names it.
    """
    from scipy.stats import rankdata

    from ..features.genomic.annotation import (
        shared_chromosomes,
        transcription_start_sites,
    )
    from ..features.genomic.motifs import (
        background_frequencies,
        best_motif_scores,
        log_odds_matrix,
    )

    polars = _polars()
    folder = os.path.dirname(os.fspath(path))
    if folder and not os.path.isdir(folder):
        raise FileNotFoundError(
            f"path is in the folder {folder!r}, which does not exist"
        )
    upstream = integer_argument(upstream, "upstream", minimum=0)
    downstream = integer_argument(downstream, "downstream", minimum=0)
    if upstream + downstream == 0:
        raise ValueError("upstream and downstream leave a window of no bases")
    pseudocount = float_argument(pseudocount, "pseudocount")
    nthreads = integer_argument(nthreads, "nthreads", minimum=1)
    motif_ids = [motif.motifId for motif in motifs]
    # A database scores each motif against the others, so it ranks two or more.
    if len(set(motif_ids)) < max(2, len(motif_ids)):
        raise ValueError("motifs must hold at least two motifs, with unique IDs")
    missing = {"chrom", "start", "end", "strand", "gene_name"} - set(genes.columns)
    if missing:
        raise ValueError(f"genes lacks columns {sorted(missing)}")
    if genes.empty:
        raise ValueError("genes holds no genes")
    unnamed = genes[genes["gene_name"].isna()]
    if len(unnamed):
        raise ValueError(
            f"genes holds {len(unnamed):,} genes without a gene_name, such as one "
            f"on {unnamed['chrom'].iloc[0]} from base {unnamed['start'].iloc[0]:,}; "
            "name them, for example by their gene_id, or leave them out"
        )
    chromosomes = genes["chrom"].astype(str)
    shared_chromosomes(
        chromosomes.to_numpy(), np.asarray(genome.names, dtype=object), "the genome"
    )
    held = chromosomes.isin(genome.names)
    if not held.all():
        logger.warning(
            f"Leaving out {int((~held).sum())} genes on chromosomes that the genome "
            f"does not hold: {quoted_examples(sorted(set(chromosomes[~held])))}"
        )
    kept = genes.loc[held.to_numpy()]
    chroms = chromosomes[held].tolist()
    lengths = np.array([genome.length(chrom) for chrom in chroms])
    sites = transcription_start_sites(kept)
    past = np.flatnonzero(sites >= lengths)
    if len(past):
        first = past[0]
        raise ValueError(
            f"Gene {kept['gene_name'].iloc[first]!r} starts at base "
            f"{sites[first] + 1:,} of {chroms[first]}, which has "
            f"{lengths[first]:,} bases in the genome; the annotation and the "
            "genome are of different assemblies"
        )
    starts = np.where(
        kept["strand"].to_numpy() == "+", sites - upstream, sites - downstream + 1
    )
    stops = np.minimum(starts + upstream + downstream, lengths)
    sequences = [
        genome.encode(chrom, start, stop)
        for chrom, start, stop in zip(
            chroms, np.maximum(starts, 0).tolist(), stops.tolist(), strict=True
        )
    ]
    frequencies = background_frequencies(background, sequences)
    matrices = [
        log_odds_matrix(motif.counts, frequencies, pseudocount=pseudocount)
        for motif in motifs
    ]
    codes, gene_names = pd.factorize(kept["gene_name"].astype(str))
    ranks = np.empty((len(gene_names), len(motifs)), dtype=np.int32)
    for first in range(0, len(motifs), _MOTIFS_PER_BLOCK):
        with numba_threads(nthreads):
            scores = best_motif_scores(
                sequences, matrices[first : first + _MOTIFS_PER_BLOCK]
            )
        by_name = np.full((len(gene_names), scores.shape[1]), -np.inf)
        np.maximum.at(by_name, codes, scores)
        # Rounding makes equal the scores that the order of their sums parts.
        ranks[:, first : first + _MOTIFS_PER_BLOCK] = (
            rankdata(-np.round(by_name, 9), axis=0) - 1
        )
    genes_by_motifs = map(polars.Series, map(str, gene_names), ranks)
    frame = polars.DataFrame([*genes_by_motifs, polars.Series("motifs", motif_ids)])
    frame.write_ipc(path, compression="zstd")
    return RankingDatabase(path)


def _annotation_category(description: pd.Series) -> pd.Series:
    """Classify ``.tbl`` descriptions as direct, similarity, orthology, or both."""
    text = description.fillna("").astype(str)
    similar = text.str.contains("similar")
    orthologous = text.str.contains("orthologous")
    category = pd.Series("other", index=description.index, dtype=object)
    category[text == "gene is directly annotated"] = "direct"
    category[similar & ~orthologous] = "similarity"
    category[~similar & orthologous] = "orthology"
    category[similar & orthologous] = "similarity_and_orthology"
    return category


def read_motif_annotations(
    path: str | os.PathLike[str],
    *,
    motif_similarity_fdr: float = 0.001,
    orthologous_identity_threshold: float = 0.0,
    categories: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Read a cisTarget motif-to-TF annotation table (``.tbl``).

    Rows whose motif similarity q-value exceeds ``motif_similarity_fdr`` or
    whose orthologous identity is below ``orthologous_identity_threshold``
    are dropped, as pySCENIC does.

    Args:
        path: Annotation table, such as ``motifs-v10nr_clust-nr.hgnc-m0.001-o0.0.tbl``.
        motif_similarity_fdr: Largest motif similarity q-value kept.
        orthologous_identity_threshold: Smallest orthologous identity kept.
        categories: Keep only these annotation categories: ``"direct"``,
            ``"similarity"``, ``"orthology"``, and ``"similarity_and_orthology"``.

    Returns:
        A DataFrame with ``motif``, ``TF``, ``motif_similarity_qvalue``,
        ``orthologous_identity``, ``description``, and ``category`` columns.

    Raises:
        ValueError: If a category is unknown, the table lacks an annotation
            column, a row holds fewer or more fields than the header names,
            or a q-value or identity is not a number; the message names the
            file and the line.
    """
    if categories is not None:
        unknown = set(categories) - {
            "direct",
            "similarity",
            "orthology",
            "similarity_and_orthology",
        }
        if unknown:
            raise ValueError(f"Unknown annotation categories: {sorted(unknown)}")
    table, lines = _annotation_rows(os.fspath(path))
    for column in ("motif_similarity_qvalue", "orthologous_identity"):
        table[column] = parse_numbers(table[column], name=column, lines=lines)
    missing = table["description"].isin(MISSING_TEXT)
    table["description"] = table["description"].where(~missing, np.nan)
    table = table.rename(columns={"motif_id": "motif", "gene_name": "TF"})
    table = table.loc[
        (table["motif_similarity_qvalue"] <= motif_similarity_fdr)
        & (table["orthologous_identity"] >= orthologous_identity_threshold)
    ].copy()
    table["category"] = _annotation_category(table["description"])
    if categories is not None:
        table = table.loc[table["category"].isin(list(categories))]
    return table.reset_index(drop=True)


def _annotation_rows(path: str) -> tuple[pd.DataFrame, np.ndarray]:
    """Read the annotation columns of a ``.tbl`` as text, with each row's file line.

    Every row must hold as many fields as the header names; the first row of
    another width is refused, naming its line. cisTarget tables quote
    nothing, so a quote in a description is text.
    """
    layout = text_layout(
        path, what="a motif annotation table", quoted=False, allow_row_names=False
    )
    require_columns(layout, ANNOTATION_COLUMNS)
    positions = [layout.names.index(name) for name in ANNOTATION_COLUMNS]
    lines: list[np.ndarray] = []
    parts: list[pd.DataFrame] = []
    for chunk_lines, chunk in text_chunks(
        layout, _ANNOTATION_CHUNK_ROWS, columns=positions
    ):
        lines.append(chunk_lines)
        parts.append(chunk)
    table = pd.DataFrame(
        {
            name: np.concatenate(
                [part[position].to_numpy(dtype=object) for part in parts]
                or [np.empty(0, dtype=object)]
            )
            for name, position in zip(ANNOTATION_COLUMNS, positions, strict=True)
        }
    )
    return table, np.concatenate(lines or [np.empty(0, dtype=np.int64)])


def motif_annotations(motifs: Sequence["Motif"]) -> pd.DataFrame:
    """Annotate each motif to the factors that its name lists.

    JASPAR and MEME names list one factor or a dimer such as ``FOS::JUN``,
    sometimes with a variant suffix such as ``(var.2)``. Each listed factor is
    a direct annotation, upper-cased like human gene symbols; recase ``TF``
    for other species.

    Args:
        motifs: Motifs such as ``read_jaspar_motifs`` returns.

    Returns:
        The columns of ``read_motif_annotations``: ``motif`` (the motif ID),
        ``TF``, ``motif_similarity_qvalue`` (0), ``orthologous_identity`` (1),
        ``description``, and ``category`` (``"direct"``).
    """
    rows = [
        (motif.motifId, factor)
        for motif in motifs
        for factor in dict.fromkeys(
            re.sub(r"\(var\.\d+\)", "", part).strip().upper()
            for part in motif.name.split("::")
        )
        if factor
    ]
    table = pd.DataFrame.from_records(rows, columns=["motif", "TF"])
    table["motif_similarity_qvalue"] = 0.0
    table["orthologous_identity"] = 1.0
    table["description"] = "gene is directly annotated"
    table["category"] = "direct"
    return table
