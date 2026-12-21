"""Transcription-factor to target importance by stochastic gradient boosting."""

from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd

from ..utils.arguments import RANDOM_STATE_MAX, integer_argument
from ..utils.shutdown import shutdown_checkpoint
from .boosting import fit_boosted_trees, sort_factor_cells

__all__ = [
    "GRNBOOST2_PARAMETERS",
    "GrnParameters",
    "grn_fit_bytes",
    "infer_grn",
]


@dataclass(frozen=True, slots=True)
class GrnParameters:
    """Settings of the per-target gradient boosting regressor.

    The defaults are those of arboreto's GRNBoost2 (``SGBM_KWARGS`` with an
    out-of-bag early-stopping window of 25 rounds), the regressor that
    pySCENIC runs.

    Attributes:
        learningRate: Shrinkage of each boosting stage.
        maxStages: Upper bound on boosting stages; early stopping usually ends
            a fit much sooner.
        maxFeatures: Fraction of the transcription factors drawn at each split.
        subsample: Fraction of cells drawn for each stage. Must be below 1,
            because early stopping reads the out-of-bag improvement.
        earlyStopWindow: Stop once the mean out-of-bag improvement over this
            many most recent stages is negative.
        earlyStopping: How a stage's out-of-bag improvement is measured.
            ``"stage"`` compares the loss of the stage's out-of-bag cells
            before and after the stage, as GRNBoost2 was published and as
            arboreto computes it with scikit-learn before 1.3, which the
            pySCENIC 0.12.1 container uses. ``"consecutive"`` subtracts the
            out-of-bag losses of consecutive stages, which are measured on
            different cells, as arboreto computes it with scikit-learn 1.3 and
            later.
    """

    learningRate: float = 0.01
    maxStages: int = 5000
    maxFeatures: float = 0.1
    subsample: float = 0.9
    earlyStopWindow: int = 25
    earlyStopping: Literal["stage", "consecutive"] = "stage"

    def __post_init__(self) -> None:
        if not 0 < self.learningRate <= 1:
            raise ValueError("learningRate must be in (0, 1]")
        integer_argument(self.maxStages, "maxStages", minimum=1)
        if not 0 < self.maxFeatures <= 1:
            raise ValueError("maxFeatures must be in (0, 1]")
        if not 0 < self.subsample < 1:
            raise ValueError(
                "subsample must be in (0, 1) so out-of-bag early stopping applies"
            )
        integer_argument(self.earlyStopWindow, "earlyStopWindow", minimum=1)
        if self.earlyStopping not in ("stage", "consecutive"):
            raise ValueError("earlyStopping must be 'stage' or 'consecutive'")

    def regressor_kwargs(self) -> dict[str, float | int]:
        """Keyword arguments for ``sklearn.ensemble.GradientBoostingRegressor``.

        With them, scikit-learn grows the trees that ``infer_grn`` grows,
        except where it lets rounding choose between splits.
        """
        return {
            "learning_rate": float(self.learningRate),
            "n_estimators": int(self.maxStages),
            "max_features": float(self.maxFeatures),
            "subsample": float(self.subsample),
        }


#: GRNBoost2 defaults (arboreto 0.1.6 ``SGBM_KWARGS`` and its early-stopping window).
GRNBOOST2_PARAMETERS = GrnParameters()


def infer_grn(
    expression: np.ndarray,
    gene_names: Sequence[str],
    tf_names: Sequence[str],
    *,
    targets: Sequence[str] | None = None,
    seed: int,
    parameters: GrnParameters = GRNBOOST2_PARAMETERS,
    nthreads: int = 1,
    progress: Callable[[int, int], None] | None = None,
) -> pd.DataFrame:
    """Score how well each transcription factor predicts each target gene.

    For every target gene, a stochastic gradient boosting regressor predicts
    its expression from the expression of the transcription factors, leaving
    the target out when it is a factor itself, and each factor's importance
    is recorded. This reproduces arboreto's GRNBoost2 as pySCENIC runs it:
    the same regressor settings, the same seed for every target, factors in
    expression column order, scikit-learn's random draws, and importances
    scaled by the stages fitted. The regressor is compiled, and gives splits
    that tie, as splits on factors detected in the same cells do, to the factor
    drawn first, where scikit-learn lets rounding choose. The links therefore
    differ from arboreto's with any scikit-learn release, much less than those
    of two seeds differ. A target with constant expression, and a target that
    is the only factor, have no links.

    Args:
        expression: Cells-by-genes matrix. SCENIC uses raw counts.
        gene_names: Names of the expression columns; must be unique.
        tf_names: Candidate regulators. Names absent from ``gene_names`` are
            ignored.
        targets: Target genes to model, by default every gene.
        seed: Random state given to every target's regressor.
        parameters: Regressor settings; GRNBoost2 defaults when omitted.
        nthreads: The most targets fitted at once, each on a thread, which
            share one copy of the factors' expression. The links do not depend
            on ``nthreads``.
        progress: Optional ``callback(done, total)`` after each target, on the
            calling thread.

    Returns:
        A DataFrame with ``TF``, ``target``, ``importance``, and
        ``correlation`` (Pearson, across cells) columns, one row per positive
        importance, sorted by decreasing
        importance, then by target and factor name for a deterministic order.
        pySCENIC splits modules into activating and repressing links by the
        correlation.

    Raises:
        TypeError: If ``expression`` is a sparse matrix, or a list of names is
            one text, which would read as its letters.
        ValueError: If an argument cannot be fitted; the message names it.
    """
    from scipy.sparse import issparse

    if issparse(expression):
        raise TypeError(
            "expression must be a dense array of cells by genes, not a sparse "
            f"{type(expression).__name__}: the fits read every value, so pass "
            "expression.toarray() of the cells and genes to model"
        )
    gene_names, tf_names = (
        _names(gene_names, "gene_names"),
        _names(tf_names, "tf_names"),
    )
    if targets is not None:
        targets = _names(targets, "targets")
    matrix = np.asarray(expression)
    if matrix.ndim != 2:
        raise ValueError("expression must be a cells-by-genes matrix")
    if not np.issubdtype(matrix.dtype, np.number) or np.issubdtype(
        matrix.dtype, np.complexfloating
    ):
        raise ValueError("expression must be real-valued")
    # A sum is non-finite exactly when a value is, without a mask of the matrix.
    if not np.isfinite(matrix.sum(dtype=np.float64)):
        raise ValueError("expression must be finite")
    names = list(gene_names)
    if len(names) != matrix.shape[1]:
        raise ValueError("gene_names must align with the expression columns")
    if len(set(names)) != len(names):
        raise ValueError("gene_names must be unique")
    seed = integer_argument(seed, "seed", minimum=0, maximum=RANDOM_STATE_MAX)
    nthreads = integer_argument(nthreads, "nthreads", minimum=1)
    if matrix.shape[0] < 2:
        raise ValueError("At least two cells are required")
    tf_set = set(tf_names)
    tf_columns = [index for index, name in enumerate(names) if name in tf_set]
    if not tf_columns:
        raise ValueError("None of tf_names is an expression column")
    position = {name: index for index, name in enumerate(names)}
    if targets is None:
        target_columns = list(range(len(names)))
    else:
        missing = [name for name in targets if name not in position]
        if missing:
            raise ValueError(f"Targets are not expression columns: {missing[:5]}")
        target_columns = list(dict.fromkeys(position[name] for name in targets))
    tf_codes, target_codes, importance = _grn_links(
        matrix,
        names,
        np.asarray(tf_columns, dtype=np.int64),
        np.asarray(target_columns, dtype=np.int64),
        seed=seed,
        parameters=parameters,
        nthreads=nthreads,
        progress=progress,
    )
    labels = np.asarray(names, dtype=object)
    return pd.DataFrame(
        {
            "TF": labels[tf_codes],
            "target": labels[target_codes],
            "importance": importance,
            "correlation": _pair_correlations(matrix, tf_codes, target_codes),
        }
    ).astype({"TF": "str", "target": "str"})


def _names(names: Sequence[str], argument: str) -> list[str]:
    """Return names as texts, refusing one text, which would read as its letters."""
    if isinstance(names, str | bytes):
        raise TypeError(
            f"{argument} must be a sequence of names, not the text {names!r}; "
            f"pass [{names!r}] for one name"
        )
    return [str(name) for name in names]


def grn_fit_bytes(
    n_cells: int, n_regulators: int, max_stages: int, nthreads: int
) -> int:
    """Estimate the bytes that fitting targets on ``nthreads`` threads holds.

    They come on top of the expression. The threads share one float32 copy of
    the regulators' values and, as uint32, each regulator's cells above its
    lowest value, at most all of them. The fit on each thread holds the
    target, its residuals and its predictions as float64, the node of each
    cell and the cells in the bag, two orders and a float64 importance of the
    regulators, and the improvement of each of up to ``max_stages`` stages.

    Raises:
        TypeError: If an argument is not an integer.
        ValueError: If an argument is below its minimum.
    """
    cells = integer_argument(n_cells, "n_cells", minimum=1)
    regulators = integer_argument(n_regulators, "n_regulators", minimum=1)
    stages = integer_argument(max_stages, "max_stages", minimum=1)
    threads = integer_argument(nthreads, "nthreads", minimum=1)
    # Beside its cells, a regulator has a lowest value and a start.
    shared = (8 * cells + 12) * regulators
    fit = 29 * cells + 16 * regulators + 8 * stages
    return shared + threads * fit


def _fit_links(
    factors: np.ndarray,
    sorted_cells: tuple[np.ndarray, np.ndarray, np.ndarray],
    tf_columns: np.ndarray,
    own: int | None,
    target: np.ndarray,
    parameters: GrnParameters,
    seed: int,
    cancel: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return the factor columns and arboreto's importances of one target's links.

    ``own`` is the target's position among the factors, or None when it is
    not one, and the factor never predicts itself. An importance is the
    factor's share of the squared error that the splits remove, as
    scikit-learn's normalized impurity importance is, times the stages fitted.
    """
    importances, stages = fit_boosted_trees(
        factors,
        sorted_cells,
        -1 if own is None else own,
        target,
        float(target.mean()),
        parameters.learningRate,
        parameters.maxStages,
        parameters.maxFeatures,
        parameters.subsample,
        parameters.earlyStopWindow,
        parameters.earlyStopping == "stage",
        seed,
        cancel,
    )
    # Trees without a split that lowers the error leave no importances.
    total = importances.sum()
    if total > 0:
        importances = importances / total * stages
    codes = tf_columns if own is None else np.delete(tf_columns, own)
    keep = importances > 0
    return codes[keep], importances[keep]


def _grn_links(
    matrix: np.ndarray,
    names: Sequence[str],
    tf_columns: np.ndarray,
    target_columns: np.ndarray,
    *,
    seed: int,
    parameters: GrnParameters,
    nthreads: int,
    progress: Callable[[int, int], None] | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the factor and target columns and importances of every link.

    Targets are fitted on up to ``nthreads`` threads, which read one copy of
    the factors. Every target's regressor has the same seed, so the links do
    not depend on ``nthreads``. An exception or a shutdown request on the
    calling thread stops the fits at their next stage. Links are sorted by
    decreasing importance, then by target and factor name.
    """
    # Each factor's values lie together, as the fits read them.
    factors = np.asfortranarray(matrix[:, tf_columns], dtype=np.float32).T
    sorted_cells = sort_factor_cells(factors)
    own_position = {column: index for index, column in enumerate(tf_columns.tolist())}
    columns = target_columns.tolist()
    results: list[tuple[np.ndarray, np.ndarray] | None] = [None] * len(columns)
    cancel = np.zeros(1, dtype=np.bool_)

    def fit(column: int) -> tuple[np.ndarray, np.ndarray] | None:
        target = np.asarray(matrix[:, column], dtype=np.float64)
        own = own_position.get(column)
        # A constant target and a lone factor, which no other factor can
        # predict, have no links.
        if np.all(target == target[0]) or (own is not None and len(tf_columns) == 1):
            return None
        return _fit_links(
            factors, sorted_cells, tf_columns, own, target, parameters, seed, cancel
        )

    with ThreadPoolExecutor(nthreads, thread_name_prefix="cytearc-grn") as pool:
        futures = {
            pool.submit(fit, column): position
            for position, column in enumerate(columns)
        }
        try:
            for done, future in enumerate(as_completed(futures), start=1):
                results[futures[future]] = future.result()
                if progress is not None:
                    progress(done, len(columns))
                shutdown_checkpoint()
        finally:
            # Stop the fits still running, whose links are not wanted, and
            # those not started.
            cancel[0] = True
            for future in futures:
                future.cancel()
    fitted = [(column, result) for column, result in zip(columns, results) if result]
    if not fitted:
        return (np.empty(0, np.int64), np.empty(0, np.int64), np.empty(0, np.float64))
    tf_codes = np.concatenate([codes for _, (codes, _) in fitted])
    importance = np.concatenate([values for _, (_, values) in fitted])
    target_codes = np.repeat(
        [column for column, _ in fitted], [len(values) for _, (_, values) in fitted]
    )
    name_rank = np.argsort(np.argsort(np.asarray(names, dtype=object), kind="stable"))
    order = np.lexsort((name_rank[tf_codes], name_rank[target_codes], -importance))
    return tf_codes[order], target_codes[order], importance[order]


def _pair_correlations(
    matrix: np.ndarray, tf_index: np.ndarray, target_index: np.ndarray
) -> np.ndarray:
    """Pearson correlation of each pair of expression columns."""
    result = np.full(len(tf_index), np.nan, dtype=np.float64)
    if len(tf_index) == 0:
        return result

    def standardized(columns: np.ndarray) -> np.ndarray:
        values = np.asarray(matrix[:, columns], dtype=np.float64)
        values = values - values.mean(axis=0)
        norms = np.sqrt((values * values).sum(axis=0))
        with np.errstate(invalid="ignore", divide="ignore"):
            # A constant column has no correlation; NaN propagates to its pairs.
            return values / np.where(norms > 0, norms, np.nan)

    tfs, tf_local = np.unique(tf_index, return_inverse=True)
    targets, target_local = np.unique(target_index, return_inverse=True)
    tf_values = standardized(tfs)
    # Bound the standardized target block to the size of the factor block.
    chunk = max(1, min(len(targets), max(len(tfs), 256)))
    for start in range(0, len(targets), chunk):
        stop = min(start + chunk, len(targets))
        block = tf_values.T @ standardized(targets[start:stop])
        rows = np.flatnonzero((target_local >= start) & (target_local < stop))
        values = block[tf_local[rows], target_local[rows] - start]
        result[rows] = np.clip(values, -1.0, 1.0)
    return result
