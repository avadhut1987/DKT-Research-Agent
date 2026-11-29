"""General-purpose dynamical-system specifications and finite-data diagnostics.

This module is deliberately model-agnostic. It never executes user-supplied source
code or evaluates mathematical strings. A system becomes executable only through
an explicitly implemented, trusted adapter. Diagnostics are finite-data evidence,
not proofs of asymptotic dynamical properties.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
import math
from typing import Any, Iterable, Mapping, Sequence

import numpy as np


SUPPORTED_KINDS = ("discrete_map", "continuous_flow", "hybrid", "quantum_map", "trajectory_data")
HIERARCHY_TESTS = (
    "birkhoff_ergodicity",
    "dense_exploration",
    "weak_mixing",
    "strong_mixing",
    "k_system",
    "bernoulli",
)


def _finite_json_value(value: Any, path: str = "value") -> None:
    if value is None or isinstance(value, (str, bool, int)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{path} must be finite.")
        return
    if isinstance(value, list):
        for index, item in enumerate(value):
            _finite_json_value(item, f"{path}[{index}]")
        return
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise ValueError(f"{path} keys must be strings.")
            _finite_json_value(item, f"{path}.{key}")
        return
    raise ValueError(f"{path} must contain JSON-compatible scalar, list, or object values.")


@dataclass(frozen=True)
class DynamicalSystemSpec:
    """A declarative description; equations are metadata, never eval'ed."""

    name: str
    kind: str
    state_variables: tuple[str, ...]
    equations: tuple[str, ...] = ()
    parameters: Mapping[str, Any] = field(default_factory=dict)
    state_bounds: tuple[tuple[float, float], ...] | None = None
    periodic_axes: tuple[int, ...] = ()
    invariant_measure: str | None = None
    source_url: str | None = None
    implementation: str | None = None

    @classmethod
    def from_mapping(cls, payload: Mapping[str, Any]) -> "DynamicalSystemSpec":
        if not isinstance(payload, Mapping):
            raise ValueError("A system specification must be a JSON object.")
        name = str(payload.get("name", "")).strip()
        kind = str(payload.get("kind", "")).strip()
        variables = payload.get("state_variables", ())
        equations = payload.get("equations", ())
        parameters = payload.get("parameters", {})
        bounds_raw = payload.get("state_bounds")
        periodic_raw = payload.get("periodic_axes", ())
        if not name:
            raise ValueError("System name is required.")
        if kind not in SUPPORTED_KINDS:
            raise ValueError(f"kind must be one of: {', '.join(SUPPORTED_KINDS)}.")
        if not isinstance(variables, (list, tuple)) or not variables:
            raise ValueError("state_variables must be a non-empty list of names.")
        variables = tuple(str(item).strip() for item in variables)
        if any(not item for item in variables) or len(set(variables)) != len(variables):
            raise ValueError("State-variable names must be non-empty and unique.")
        if not isinstance(equations, (list, tuple)):
            raise ValueError("equations must be a list of strings.")
        equations = tuple(str(item).strip() for item in equations if str(item).strip())
        if not isinstance(parameters, Mapping):
            raise ValueError("parameters must be a JSON object.")
        parameters = dict(parameters)
        _finite_json_value(parameters, "parameters")
        bounds = None
        if bounds_raw is not None:
            if not isinstance(bounds_raw, (list, tuple)) or len(bounds_raw) != len(variables):
                raise ValueError("state_bounds must provide one [minimum, maximum] pair per state variable.")
            parsed = []
            for index, pair in enumerate(bounds_raw):
                if not isinstance(pair, (list, tuple)) or len(pair) != 2:
                    raise ValueError(f"state_bounds[{index}] must be a [minimum, maximum] pair.")
                lo, hi = float(pair[0]), float(pair[1])
                if not math.isfinite(lo) or not math.isfinite(hi) or hi <= lo:
                    raise ValueError(f"state_bounds[{index}] must contain finite increasing bounds.")
                parsed.append((lo, hi))
            bounds = tuple(parsed)
        if not isinstance(periodic_raw, (list, tuple)):
            raise ValueError("periodic_axes must be a list of state-variable indices.")
        periodic = tuple(int(index) for index in periodic_raw)
        if len(set(periodic)) != len(periodic) or any(i < 0 or i >= len(variables) for i in periodic):
            raise ValueError("periodic_axes contains duplicate or out-of-range indices.")
        source_url = payload.get("source_url")
        if source_url is not None and not str(source_url).strip():
            source_url = None
        return cls(
            name=name,
            kind=kind,
            state_variables=variables,
            equations=equations,
            parameters=parameters,
            state_bounds=bounds,
            periodic_axes=periodic,
            invariant_measure=(str(payload["invariant_measure"]).strip()
                               if payload.get("invariant_measure") else None),
            source_url=str(source_url).strip() if source_url else None,
            implementation=(str(payload["implementation"]).strip()
                            if payload.get("implementation") else None),
        )

    def to_dict(self) -> dict[str, Any]:
        result = asdict(self)
        result["state_variables"] = list(self.state_variables)
        result["equations"] = list(self.equations)
        result["state_bounds"] = [list(pair) for pair in self.state_bounds] if self.state_bounds else None
        result["periodic_axes"] = list(self.periodic_axes)
        result["parameters"] = dict(self.parameters)
        return result


def parse_json_object(raw: str, *, field_name: str) -> dict[str, Any]:
    """Parse a JSON object with a useful validation message."""
    try:
        value = json.loads(raw or "{}")
    except json.JSONDecodeError as exc:
        raise ValueError(f"{field_name} is not valid JSON (line {exc.lineno}, column {exc.colno}).") from exc
    if not isinstance(value, dict):
        raise ValueError(f"{field_name} must be a JSON object.")
    _finite_json_value(value, field_name)
    return value


def assess_test_applicability(spec: DynamicalSystemSpec) -> dict[str, dict[str, Any]]:
    """Return prerequisites; do not equate missing metadata with a negative result."""
    has_measure = bool(spec.invariant_measure)
    has_bounds = spec.state_bounds is not None
    executable = bool(spec.implementation)
    common = "A finite numerical diagnostic cannot establish an asymptotic property."
    return {
        "birkhoff_ergodicity": {
            "status": "ready_for_data" if has_measure else "needs_invariant_measure",
            "requirements": ["measure-preserving dynamics", "invariant measure", "specified integrable observable", "ensemble or pointwise trajectory data"],
            "limitation": "Finite Birkhoff-average agreement is evidence for the tested observables and sampling protocol, not a proof of ergodicity. " + common,
        },
        "dense_exploration": {
            "status": "ready_for_data" if has_bounds else "needs_state_space_bounds",
            "requirements": ["trajectory data", "state-space metric", "bounded region or explicitly supplied reference domain"],
            "limitation": "Grid coverage is resolution- and time-dependent; finite data cannot prove topological density. " + common,
        },
        "weak_mixing": {
            "status": "needs_invariant_measure" if not has_measure else "requires_correlation_adapter",
            "requirements": ["measure-preserving dynamics", "invariant measure", "suitable observables", "long correlation records"],
            "limitation": "Finite Cesàro correlation trends are diagnostics for selected observables, not a proof of weak mixing. " + common,
        },
        "strong_mixing": {
            "status": "needs_invariant_measure" if not has_measure else "requires_partition_adapter",
            "requirements": ["measure-preserving dynamics", "invariant measure", "specified measurable partitions", "ensemble transition statistics"],
            "limitation": "Finite-partition alpha coefficients over finite lags do not prove strong mixing. " + common,
        },
        "k_system": {
            "status": "needs_invariant_measure" if not has_measure else "requires_entropy_adapter",
            "requirements": ["measure-preserving system", "Kolmogorov-Sinai entropy analysis", "generating partition or justified entropy method"],
            "limitation": "Positive finite-resolution entropy estimates alone do not establish the K property. " + common,
        },
        "bernoulli": {
            "status": "needs_invariant_measure" if not has_measure else "requires_symbolic_adapter",
            "requirements": ["measure-preserving system", "generating symbolic representation", "block-independence analysis"],
            "limitation": "Finite symbolic block statistics cannot prove measure-theoretic isomorphism to a Bernoulli shift. " + common,
        },
    }


def dense_exploration_diagnostic(
    trajectory: Sequence[Sequence[float]] | np.ndarray,
    bounds: Sequence[Sequence[float]],
    *,
    bins: int = 32,
    periodic_axes: Iterable[int] = (),
    checkpoints: int = 8,
) -> dict[str, Any]:
    """Estimate finite-resolution state-space coverage for a generic trajectory.

    Bounds define the reference region and the metric scaling. Periodic coordinates
    are wrapped into their supplied interval. Points outside non-periodic bounds
    are rejected rather than silently clipped.
    """
    points = np.asarray(trajectory, dtype=float)
    domain = np.asarray(bounds, dtype=float)
    if points.ndim != 2 or points.shape[0] < 2 or points.shape[1] < 1:
        raise ValueError("trajectory must have shape (n_samples, dimension), with at least two samples.")
    if not np.all(np.isfinite(points)):
        raise ValueError("trajectory contains non-finite values.")
    if domain.shape != (points.shape[1], 2) or not np.all(np.isfinite(domain)):
        raise ValueError("bounds must have shape (dimension, 2) with finite values.")
    widths = domain[:, 1] - domain[:, 0]
    if np.any(widths <= 0):
        raise ValueError("Every state-space upper bound must exceed its lower bound.")
    if isinstance(bins, bool) or not isinstance(bins, int) or not 2 <= bins <= 256:
        raise ValueError("bins must be an integer between 2 and 256.")
    if isinstance(checkpoints, bool) or not isinstance(checkpoints, int) or checkpoints < 2:
        raise ValueError("checkpoints must be an integer >= 2.")
    periodic = tuple(int(i) for i in periodic_axes)
    if len(set(periodic)) != len(periodic) or any(i < 0 or i >= points.shape[1] for i in periodic):
        raise ValueError("periodic_axes contains duplicate or out-of-range indices.")
    normalized = (points - domain[:, 0]) / widths
    for axis in periodic:
        normalized[:, axis] = np.mod(normalized[:, axis], 1.0)
    nonperiodic = [i for i in range(points.shape[1]) if i not in periodic]
    if nonperiodic and (np.any(normalized[:, nonperiodic] < 0) or np.any(normalized[:, nonperiodic] > 1)):
        raise ValueError("trajectory contains points outside the supplied non-periodic state-space bounds.")
    normalized = np.clip(normalized, 0.0, np.nextafter(1.0, 0.0))
    edges = [np.linspace(0.0, 1.0, bins + 1) for _ in range(points.shape[1])]
    counts, _ = np.histogramdd(normalized, bins=edges)
    occupied = int(np.count_nonzero(counts))
    total_cells = int(bins ** points.shape[1])
    sample_counts = np.unique(np.maximum(2, np.round(np.geomspace(2, len(points), min(checkpoints, len(points)))).astype(int)))
    coverage_curve = []
    for n in sample_counts:
        prefix_counts, _ = np.histogramdd(normalized[:n], bins=edges)
        coverage_curve.append({
            "samples": int(n),
            "occupied_cells": int(np.count_nonzero(prefix_counts)),
            "coverage_fraction": float(np.count_nonzero(prefix_counts) / total_cells),
        })
    return {
        "diagnostic": "finite_resolution_dense_exploration",
        "n_samples": int(len(points)),
        "dimension": int(points.shape[1]),
        "bins_per_dimension": bins,
        "reference_cells": total_cells,
        "occupied_cells": occupied,
        "coverage_fraction": float(occupied / total_cells),
        "unvisited_cells": int(total_cells - occupied),
        "periodic_axes": list(periodic),
        "coverage_curve": coverage_curve,
        "interpretation": (
            "This quantifies finite-resolution coverage of the supplied reference domain. "
            "It is not a proof that the trajectory is dense, nor a test of ergodicity."
        ),
    }


def hierarchy_relationships() -> dict[str, str]:
    """Return standard implications for invertible measure-preserving systems."""
    return {
        "bernoulli_to_k": "Bernoulli systems are K-systems.",
        "k_to_strong_mixing": "K-systems are strongly mixing.",
        "strong_to_weak_mixing": "Strong mixing implies weak mixing.",
        "weak_to_ergodic": "Weak mixing implies ergodicity.",
        "dense_exploration": "Dense orbit exploration is not an implication in this measure-theoretic hierarchy.",
        "caveat": "Use the hypotheses and definitions appropriate to the system class; these implications are not numerical classification rules.",
    }


def symbolize_trajectory(
    trajectory: Sequence[Sequence[float]] | np.ndarray,
    bounds: Sequence[Sequence[float]],
    *,
    bins_per_dimension: int = 2,
    periodic_axes: Iterable[int] = (),
) -> np.ndarray:
    """Map a numeric trajectory to a finite rectangular partition alphabet."""
    points = np.asarray(trajectory, dtype=float)
    domain = np.asarray(bounds, dtype=float)
    if points.ndim != 2 or points.shape[0] < 4:
        raise ValueError("trajectory must be a 2D array with at least four samples.")
    if domain.shape != (points.shape[1], 2) or not np.all(np.isfinite(domain)):
        raise ValueError("bounds must have shape (dimension, 2).")
    if not np.all(np.isfinite(points)):
        raise ValueError("trajectory contains non-finite values.")
    if isinstance(bins_per_dimension, bool) or not isinstance(bins_per_dimension, int) or not 2 <= bins_per_dimension <= 16:
        raise ValueError("bins_per_dimension must be an integer between 2 and 16.")
    widths = domain[:, 1] - domain[:, 0]
    if np.any(widths <= 0):
        raise ValueError("Every state-space upper bound must exceed its lower bound.")
    periodic = tuple(int(i) for i in periodic_axes)
    if any(i < 0 or i >= points.shape[1] for i in periodic):
        raise ValueError("periodic_axes contains an out-of-range index.")
    scaled = (points - domain[:, 0]) / widths
    for axis in periodic:
        scaled[:, axis] = np.mod(scaled[:, axis], 1.0)
    nonperiodic = [i for i in range(points.shape[1]) if i not in periodic]
    if nonperiodic and (np.any(scaled[:, nonperiodic] < 0) or np.any(scaled[:, nonperiodic] > 1)):
        raise ValueError("trajectory contains points outside the supplied partition bounds.")
    digits = np.floor(np.clip(scaled, 0, np.nextafter(1.0, 0.0)) * bins_per_dimension).astype(int)
    labels = np.zeros(len(points), dtype=np.int64)
    for axis in range(points.shape[1]):
        labels = labels * bins_per_dimension + digits[:, axis]
    return labels


def _block_entropy(symbols: np.ndarray, block_length: int) -> tuple[float, int]:
    if len(symbols) < block_length:
        return float("nan"), 0
    windows = np.lib.stride_tricks.sliding_window_view(symbols, block_length)
    _, counts = np.unique(windows, axis=0, return_counts=True)
    probabilities = counts / counts.sum()
    return float(-np.sum(probabilities * np.log2(probabilities))), int(len(windows))


def _mutual_information(x: np.ndarray, y: np.ndarray) -> float:
    pairs, counts = np.unique(np.column_stack((x, y)), axis=0, return_counts=True)
    del pairs
    joint = counts / counts.sum()
    _, x_counts = np.unique(x, return_counts=True)
    _, y_counts = np.unique(y, return_counts=True)
    px = x_counts / len(x)
    py = y_counts / len(y)
    # Contingency table reconstructed from the observed pairs.
    x_values, x_inverse = np.unique(x, return_inverse=True)
    y_values, y_inverse = np.unique(y, return_inverse=True)
    table = np.zeros((len(x_values), len(y_values)), dtype=float)
    np.add.at(table, (x_inverse, y_inverse), 1)
    pxy = table / len(x)
    expected = px[:, None] * py[None, :]
    mask = pxy > 0
    return float(np.sum(pxy[mask] * np.log2(pxy[mask] / expected[mask])))


def symbolic_hierarchy_diagnostic(
    symbols: Sequence[int] | np.ndarray,
    *,
    max_block_length: int = 6,
    max_lag: int = 20,
) -> dict[str, Any]:
    """Finite symbolic entropy and independence diagnostics for K/Bernoulli screens.

    These descriptive estimates do not establish a K-system or Bernoulli
    isomorphism. Results are sensitive to partition choice and sample size.
    """
    sequence = np.asarray(symbols)
    if sequence.ndim != 1 or len(sequence) < 32:
        raise ValueError("symbols must be a one-dimensional sequence with at least 32 entries.")
    if not np.issubdtype(sequence.dtype, np.integer):
        raise ValueError("symbols must contain integer partition labels.")
    if isinstance(max_block_length, bool) or not isinstance(max_block_length, int) or not 2 <= max_block_length <= 10:
        raise ValueError("max_block_length must be an integer between 2 and 10.")
    if isinstance(max_lag, bool) or not isinstance(max_lag, int) or not 1 <= max_lag <= 1000:
        raise ValueError("max_lag must be an integer between 1 and 1000.")
    alphabet, counts = np.unique(sequence, return_counts=True)
    p = counts / counts.sum()
    h1 = float(-np.sum(p * np.log2(p)))
    block_rows = []
    entropies = {}
    for length in range(1, max_block_length + 1):
        entropy, samples = _block_entropy(sequence, length)
        entropies[length] = entropy
        block_rows.append({
            "block_length": length,
            "block_entropy_bits": entropy,
            "overlapping_blocks": samples,
            "entropy_per_symbol_bits": entropy / length if np.isfinite(entropy) else None,
            "conditional_entropy_increment_bits": (
                entropy - entropies[length - 1]
                if length > 1 and np.isfinite(entropy) and np.isfinite(entropies[length - 1])
                else None
            ),
        })
    lag_rows = []
    for lag in range(1, min(max_lag, len(sequence) // 4) + 1):
        mi = _mutual_information(sequence[:-lag], sequence[lag:])
        lag_rows.append({
            "lag": lag,
            "symbol_mutual_information_bits": mi,
            "paired_samples": int(len(sequence) - lag),
        })
    return {
        "diagnostic": "finite_symbolic_entropy_and_independence_screen",
        "samples": int(len(sequence)),
        "alphabet_size_observed": int(len(alphabet)),
        "single_symbol_entropy_bits": h1,
        "block_entropies": block_rows,
        "lagged_mutual_information": lag_rows,
        "k_system_screen": {
            "status": "positive_entropy_estimate" if h1 > 0 else "zero_or_unresolved_entropy",
            "interpretation": "A positive finite-partition entropy estimate is not sufficient to establish the K property; complete positive entropy and an appropriate generating structure are mathematical requirements.",
        },
        "bernoulli_screen": {
            "status": "finite_independence_diagnostics_computed",
            "interpretation": "Small observed lagged mutual information and near-linear block entropy growth are finite-sample indicators only. Bernoulli behaviour requires a generating symbolic representation and independence of all relevant finite blocks; this computation cannot prove it.",
        },
        "limitations": [
            "Results depend on the chosen partition and finite sample length.",
            "Overlapping blocks are statistically dependent; naive confidence intervals are not supplied.",
            "Rare symbols and long blocks are poorly resolved at finite sample sizes.",
            "A single trajectory may not represent the invariant measure.",
        ],
    }
