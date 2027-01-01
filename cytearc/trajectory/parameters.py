"""Shared parameter resolution for trajectory algorithms and artifacts."""

from collections.abc import Mapping
from typing import Any

import numpy as np

from ..utils.arguments import RANDOM_STATE_MAX, bool_argument, integer_argument


# The distance between two feature profiles that the neighbor graph of the
# feature modules uses, and its default.
AGGREGATION_ANN_DEFAULTS: tuple[tuple[str, str | int], ...] = (("space", "l2"),)
AGGREGATION_ANN_STATIC_PARAMETER_NAMES = frozenset(
    name for name, _value in AGGREGATION_ANN_DEFAULTS
)
AGGREGATION_ANN_DERIVED_PARAMETER_NAMES = frozenset({"dim"})
# The settings of the HNSW search that found approximate feature neighbors
# until exact neighbors replaced it. The records of the modules saved before
# then hold them, and a call that passes one is refused.
AGGREGATION_HNSW_PARAMETER_NAMES = frozenset(
    {"ef_construction", "M", "random_seed", "ef", "num_threads", "max_elements"}
)
# The names that a call's ann_params may hold.
AGGREGATION_ANN_CALL_PARAMETER_NAMES = (
    AGGREGATION_ANN_STATIC_PARAMETER_NAMES | AGGREGATION_ANN_DERIVED_PARAMETER_NAMES
)
# The names that the ann_params of a record of the modules may hold.
AGGREGATION_ANN_PARAMETER_NAMES = (
    AGGREGATION_ANN_CALL_PARAMETER_NAMES | AGGREGATION_HNSW_PARAMETER_NAMES
)
# The neighbors of each feature in the graph of the feature modules, and the
# highest correlation between the averages of two modules that
# n_clusters="auto" finds, when a call leaves them unset.
AGGREGATION_NEIGHBORS = 11
MAX_MODULE_CORRELATION = 0.85
# The potentials that a pseudotime records as its method. A record without a
# method comes from a release before 1.4.0, which computed the truncated one.
PSEUDOTIME_METHODS = ("untruncated", "truncated")
# The parameters that every pseudotime records.
PSEUDOTIME_PARAMETERS = frozenset(
    {"sources", "sinks", "min_max_norm_ptime", "component_policy"}
)
# The parameters of the truncated potential, which a record holds with the
# method "truncated" or with no method.
PSEUDOTIME_TRUNCATED_PARAMETERS = frozenset({"n_singular_vals", "random_seed"})
# The solver bounds that a pseudotime records only when its call set them.
PSEUDOTIME_SOLVER_PARAMETERS = frozenset({"solver_tol", "max_iterations"})
# The parameters that every fate map records.
FATE_PARAMETERS = frozenset({"sinks", "beta", "solver_tol", "max_iterations"})
# The singular modes and start-vector seed of the truncated potential when a
# call leaves them unset, the defaults of releases before 1.4.0.
_TRUNCATED_MODES = 30
_TRUNCATED_SEED = 4444


def requested_ann_params(ann_params: Mapping[str, Any] | None) -> dict[str, Any]:
    """Return the ``ann_params`` of a call, which name the distance between profiles.

    Raises:
        TypeError: If ``ann_params`` is neither a mapping nor None.
        ValueError: If it names a parameter other than the distance, such as a
            setting of the approximate search that feature modules ran before
            they found exact neighbors.
    """
    if ann_params is None:
        return {}
    if not isinstance(ann_params, Mapping):
        raise TypeError("ann_params must be a mapping or None")
    unknown = sorted(
        str(name)
        for name in ann_params
        if name not in AGGREGATION_ANN_CALL_PARAMETER_NAMES
    )
    if unknown:
        raise ValueError(
            "ann_params contains unsupported parameters: "
            + ", ".join(repr(name) for name in unknown)
            + "; it takes 'space', the distance between profiles: 'l2', 'ip' or "
            "'cosine', and no settings of a search, which is exact"
        )
    return dict(ann_params)


def resolve_aggregation_ann_params(
    ann_params: Mapping[str, Any] | None,
    *,
    dim: int,
) -> dict[str, Any]:
    """Resolve the distance between feature profiles before artifact planning."""
    resolved: dict[str, Any] = dict(AGGREGATION_ANN_DEFAULTS)
    resolved.update(requested_ann_params(ann_params))
    if "dim" in resolved and resolved["dim"] != dim:
        raise ValueError("ann_params.dim must match the effective bin count")
    resolved["dim"] = dim
    return resolved


def aggregation_module_settings(
    *,
    n_clusters: object,
    n_neighbors: object,
    ann_params: Mapping[str, Any] | None,
    max_module_correlation: object,
) -> dict[str, Any]:
    """Return the settings of an aggregation's modules, along pseudotime or along lineages, as its record holds them.

    A number of modules cuts a graph of each feature's ``n_neighbors``
    nearest features, 11 when None, by the distance that ``ann_params``
    names. ``"auto"`` finds the number by ``max_module_correlation``, 0.85
    when None, and uses neither a graph nor its distance. A setting of the
    other way is refused rather than ignored.

    Raises:
        TypeError: If ``n_clusters`` is neither an integer nor text, or
            another setting has the wrong type.
        ValueError: If ``n_clusters`` is text other than ``"auto"``, a setting
            is out of range, or it belongs to the other way.
    """
    if not isinstance(n_clusters, str):
        if max_module_correlation is not None:
            raise ValueError(
                "max_module_correlation is only valid when n_clusters='auto'"
            )
        if isinstance(n_clusters, bool | np.bool_) or not isinstance(
            n_clusters, int | np.integer
        ):
            raise TypeError("n_clusters must be an integer or 'auto'")
        return {
            "n_clusters": n_clusters,
            "n_neighbours": integer_argument(
                AGGREGATION_NEIGHBORS if n_neighbors is None else n_neighbors,
                "n_neighbors",
                minimum=1,
            ),
            "ann_params": requested_ann_params(ann_params),
        }
    if n_clusters != "auto":
        raise ValueError(f"n_clusters must be an integer or 'auto', not {n_clusters!r}")
    for name, value in (("n_neighbors", n_neighbors), ("ann_params", ann_params)):
        if value is not None:
            raise ValueError(
                f"{name} is only valid when n_clusters is a number, because "
                "n_clusters='auto' builds no neighbor graph"
            )
    return {
        "n_clusters": "auto",
        "n_neighbours": None,
        "ann_params": {},
        "max_module_correlation": module_correlation(
            MAX_MODULE_CORRELATION
            if max_module_correlation is None
            else max_module_correlation
        ),
    }


def module_correlation(value: object) -> float:
    """Return the highest correlation of two modules' averages, between 0 and 1."""
    return real_parameter(
        value,
        "max_module_correlation",
        minimum=0.0,
        maximum=1.0,
        minimum_open=True,
        maximum_open=True,
    )


def require_exact_record_keys(
    values: Mapping[str, Any],
    expected: frozenset[str],
    label: str,
) -> None:
    if set(values) != expected:
        raise ValueError(f"{label} does not match its persisted contract")


def real_parameter(
    value: Any,
    name: str,
    *,
    minimum: float | None = None,
    maximum: float | None = None,
    minimum_open: bool = False,
    maximum_open: bool = False,
) -> float:
    if isinstance(value, bool | np.bool_) or not isinstance(
        value,
        int | float | np.integer | np.floating,
    ):
        raise TypeError(f"{name} must be a real number")
    try:
        resolved = float(value)
    except OverflowError:
        # A JSON integer beyond the float range is not a finite real.
        raise ValueError(f"{name} must be finite") from None
    if not np.isfinite(resolved):
        raise ValueError(f"{name} must be finite")
    if minimum is not None and (
        resolved < minimum or (minimum_open and resolved == minimum)
    ):
        qualifier = "greater than" if minimum_open else "at least"
        raise ValueError(f"{name} must be {qualifier} {minimum}")
    if maximum is not None and (
        resolved > maximum or (maximum_open and resolved == maximum)
    ):
        qualifier = "less than" if maximum_open else "at most"
        raise ValueError(f"{name} must be {qualifier} {maximum}")
    return resolved


def label_parameters(
    values: Any,
    name: str,
    *,
    required: bool,
) -> tuple[Any, ...]:
    if not isinstance(values, list | tuple):
        raise TypeError(f"{name} must be a list")
    labels: list[Any] = []
    for value in values:
        label = value.item() if isinstance(value, np.generic) else value
        if isinstance(label, float) and not np.isfinite(label):
            raise ValueError(f"{name} must contain finite scalar labels")
        if not isinstance(label, str | bool | int | float):
            raise TypeError(f"{name} must contain scalar labels")
        if any(bool(label == existing) for existing in labels):
            raise ValueError(f"{name} must not contain duplicate labels")
        labels.append(label)
    if required and not labels:
        raise ValueError(f"{name} must contain at least one label")
    return tuple(labels)


def pseudotime_method(value: Any) -> str:
    """Return a pseudotime's method, ``"untruncated"`` or ``"truncated"``."""
    if not isinstance(value, str) or value not in PSEUDOTIME_METHODS:
        raise ValueError("method must be 'untruncated' or 'truncated'")
    return value


def pseudotime_parameter_names(parameters: Mapping[str, Any]) -> frozenset[str]:
    """Return the parameter names that a pseudotime with ``parameters`` records.

    A record names its method, and holds the parameters of the truncated
    potential with the method ``"truncated"`` or, from a release before
    1.4.0, without a method.
    """
    names = PSEUDOTIME_PARAMETERS | (PSEUDOTIME_SOLVER_PARAMETERS & parameters.keys())
    if "method" in parameters:
        names |= {"method"}
        if parameters["method"] != "truncated":
            return names
    return names | PSEUDOTIME_TRUNCATED_PARAMETERS


def validate_pseudotime_parameters(parameters: Mapping[str, Any]) -> dict[str, Any]:
    """Validate a pseudotime's parameters, recorded or requested.

    ``method`` is ``"truncated"`` for a record without one. ``n_singular_vals``
    and ``random_seed`` are None for the untruncated potential, and
    ``solver_tol`` and ``max_iterations`` are None when absent, as a record
    leaves them out unless its call set them.
    """
    require_exact_record_keys(
        parameters, pseudotime_parameter_names(parameters), "Pseudotime parameters"
    )
    method = pseudotime_method(parameters.get("method", "truncated"))
    truncated = method == "truncated"
    sources = label_parameters(parameters["sources"], "sources", required=False)
    sinks = label_parameters(parameters["sinks"], "sinks", required=False)
    shared = [source for source in sources if any(bool(source == s) for s in sinks)]
    if shared:
        raise ValueError(
            f"sources and sinks must be disjoint, but both hold {shared}; leave each "
            "label in one of them"
        )
    component_policy = parameters["component_policy"]
    if component_policy not in {"largest", "sources", "error"}:
        raise ValueError("component_policy must be 'largest', 'sources' or 'error'")
    solver_tol = None
    if "solver_tol" in parameters:
        solver_tol = real_parameter(
            parameters["solver_tol"],
            "solver_tol",
            minimum=0.0,
            maximum=1.0,
            minimum_open=True,
            maximum_open=True,
        )
    max_iterations = None
    if "max_iterations" in parameters:
        max_iterations = integer_argument(
            parameters["max_iterations"],
            "max_iterations",
            minimum=1,
        )
    return {
        "method": method,
        "n_singular_vals": integer_argument(
            parameters["n_singular_vals"],
            "n_singular_vals",
            minimum=2,
        )
        if truncated
        else None,
        "sources": sources,
        "sinks": sinks,
        "min_max_norm_ptime": bool_argument(
            parameters["min_max_norm_ptime"],
            "min_max_norm_ptime",
        ),
        "random_seed": integer_argument(
            parameters["random_seed"],
            "random_seed",
            minimum=0,
            maximum=RANDOM_STATE_MAX,
        )
        if truncated
        else None,
        "component_policy": component_policy,
        "solver_tol": solver_tol,
        "max_iterations": max_iterations,
    }


def validate_fate_parameters(parameters: Mapping[str, Any]) -> dict[str, Any]:
    require_exact_record_keys(parameters, FATE_PARAMETERS, "Fate-map parameters")
    return {
        "sinks": label_parameters(parameters["sinks"], "sinks", required=True),
        "beta": real_parameter(parameters["beta"], "beta", minimum=0.0),
        "solver_tol": real_parameter(
            parameters["solver_tol"],
            "solver_tol",
            minimum=0.0,
            maximum=1.0,
            minimum_open=True,
            maximum_open=True,
        ),
        "max_iterations": integer_argument(
            parameters["max_iterations"],
            "max_iterations",
            minimum=1,
        ),
    }


def resolve_pseudotime_parameters(
    *,
    method: str,
    n_singular_vals: int | None,
    source_sink: object | None,
    sources: list[Any] | None,
    sinks: list[Any] | None,
    ss_vec: object | None,
    min_max_norm_ptime: bool,
    random_seed: int | None,
    component_policy: str,
    solver_tol: float | None,
    max_iterations: int | None,
) -> dict[str, Any]:
    """Fill the defaults of a pseudotime call and validate its parameters.

    A call gives either ``source_sink``, the cells' labels, with the source or
    sink labels among them, or ``ss_vec``, the cells' values. Only which of
    the two it gives is checked here, not what they hold.
    """
    for name, labels in (("sources", sources), ("sinks", sinks)):
        if labels is not None and not isinstance(labels, list):
            raise TypeError(f"{name} must be a list")
    parameters: dict[str, Any] = {
        "method": pseudotime_method(method),
        "sources": [] if sources is None else sources,
        "sinks": [] if sinks is None else sinks,
        "min_max_norm_ptime": min_max_norm_ptime,
        "component_policy": component_policy,
    }
    if method == "truncated":
        parameters["n_singular_vals"] = (
            _TRUNCATED_MODES if n_singular_vals is None else n_singular_vals
        )
        parameters["random_seed"] = (
            _TRUNCATED_SEED if random_seed is None else random_seed
        )
    else:
        unused = [
            name
            for name, value in (
                ("n_singular_vals", n_singular_vals),
                ("random_seed", random_seed),
            )
            if value is not None
        ]
        if unused:
            verb, pronoun = ("apply", "them") if len(unused) > 1 else ("applies", "it")
            raise ValueError(
                f"{' and '.join(unused)} {verb} only to method='truncated'; "
                f"leave {pronoun} unset for the untruncated potential, or pass "
                "method='truncated' for the potential of the smallest "
                "singular modes"
            )
    # A record holds the solver's bounds only when the call sets them.
    if solver_tol is not None:
        parameters["solver_tol"] = solver_tol
    if max_iterations is not None:
        parameters["max_iterations"] = max_iterations
    validated = validate_pseudotime_parameters(parameters)

    names_labels = sources is not None or sinks is not None
    if ss_vec is not None:
        if source_sink is not None or names_labels:
            raise ValueError(
                "Provide either ss_vec or source_sink with source/sink labels, not both"
            )
    elif source_sink is None:
        if names_labels:
            raise ValueError(
                "source_sink is required when sources or sinks are provided: pass "
                "the cells' labels, which sources and sinks name"
            )
        raise ValueError(
            "Provide source/sink labels or a custom zero-sum ss_vec: pass "
            "source_sink, the cells' labels, and name those of the source cells in "
            "sources, those of the sink cells in sinks, or both; or pass ss_vec, "
            "the cells' values, negative for sources and positive for sinks"
        )
    elif not validated["sources"] and not validated["sinks"]:
        raise ValueError(
            "At least one source or sink label must be provided, in sources, in "
            "sinks, or in both"
        )
    return validated
