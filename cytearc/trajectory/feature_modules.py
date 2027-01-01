"""Feature modules whose number follows from the profiles along pseudotime.

``clustering.profile_modules`` adds modules one at a time, for as long as one
fits that holds enough features and whose average does not correlate with
another's above a limit.
"""

import numpy as np

from ..clustering.profile_modules import (
    find_modules,
    find_modules_bytes,
    standardized_shapes,
)
from .feature_changes import MIN_PROFILE_BINS
from .feature_dynamics import number_modules_by_peak

__all__ = [
    "distinct_modules",
    "distinct_modules_bytes",
]


def distinct_modules_bytes(n_profiles: int, n_bins: int) -> int:
    """Return the bytes that :func:`distinct_modules` holds beside the profiles.

    These are the standardized copy of the profiles, and what finding the
    modules holds beside it.
    """
    shapes = max(0, int(n_profiles)) * max(0, int(n_bins)) * 8
    return shapes + find_modules_bytes(n_profiles, n_bins)


def distinct_modules(
    profiles: np.ndarray, max_correlation: float, nthreads: int = 1
) -> np.ndarray:
    """Group profiles by shape into as many modules as have distinct averages.

    Each profile is standardized over its bins, so only its shape counts, and
    :func:`~cytearc.clustering.profile_modules.find_modules` adds modules for
    as long as one fits whose average correlates with no other above
    ``max_correlation``. The same profiles give the same modules in any order
    and for any ``nthreads``.

    Args:
        profiles: The features' profiles, features by bins, finite.
        max_correlation: The highest Pearson correlation between the averages
            of two modules, between 0 and 1.
        nthreads: The threads that compare profiles.

    Returns:
        Each feature's module, numbered from 1 by the median bin of its
        features' peaks, and modules whose medians tie by size, the larger
        first.

    Raises:
        ValueError: If ``profiles`` is not a finite matrix of at least one
            feature and three bins.
    """
    values = np.ascontiguousarray(profiles, dtype=np.float64)
    if values.ndim != 2 or not len(values) or values.shape[1] < MIN_PROFILE_BINS:
        raise ValueError(
            "profiles must be a matrix of at least one feature and "
            f"{MIN_PROFILE_BINS} bins; its shape is {values.shape}"
        )
    if not np.isfinite(values).all():
        raise ValueError("Feature profiles must be finite")
    modules = find_modules(
        standardized_shapes(values),
        max_correlation,
        nthreads=nthreads,
        description="Grouping feature profiles",
    )
    return number_modules_by_peak(values, modules)
