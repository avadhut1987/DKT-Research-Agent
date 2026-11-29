"""Finite-data diagnostics for trajectories from arbitrary dynamical systems.

Every reported quantity is conditional on the supplied trajectory, sampling,
partition, observables, and finite observation window.  These routines do not
certify asymptotic ergodicity, mixing, K, or Bernoulli properties.
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np


def _autocorrelation(values: np.ndarray, max_lag: int) -> np.ndarray:
    centered = np.asarray(values, dtype=float) - float(np.mean(values))
    variance = float(np.mean(centered * centered))
    if variance <= np.finfo(float).eps:
        return np.ones(max_lag + 1, dtype=float)
    result = np.empty(max_lag + 1, dtype=float)
    for lag in range(max_lag + 1):
        result[lag] = float(np.mean(centered[:len(centered)-lag or None] *
                                    centered[lag:]) / variance)
    return result


def _finite_partition_alpha_proxy(labels: np.ndarray, lag: int, max_atoms: int = 8) -> dict[str, Any]:
    """Estimate dependence for unions of one-time partition atoms.

    This is not the full alpha-mixing coefficient based on past/future
    sigma-algebras. For large alphabets, the atom-pair maximum is a lower bound
    on the maximum over unions of the observed partition atoms.
    """
    left, right = labels[:-lag], labels[lag:]
    if len(left) == 0:
        return {"lag": int(lag), "estimate": None, "method": "insufficient data"}
    categories = np.unique(np.concatenate([left, right]))
    left_codes = np.searchsorted(categories, left)
    right_codes = np.searchsorted(categories, right)
    count = len(categories)
    joint = np.zeros((count, count), dtype=float)
    np.add.at(joint, (left_codes, right_codes), 1.0)
    joint /= len(left)
    delta = joint - np.outer(joint.sum(axis=1), joint.sum(axis=0))
    if count <= max_atoms:
        masks = np.asarray([
            [(mask >> bit) & 1 for bit in range(count)]
            for mask in range(1, 1 << count)
        ], dtype=float)
        estimate = float(np.max(np.abs(masks @ delta @ masks.T)))
        method = "exhaustive unions of observed one-time partition atoms"
    else:
        estimate = float(np.max(np.abs(delta)))
        method = "maximum atom-pair discrepancy (lower bound for atom unions)"
    return {
        "lag": int(lag),
        "estimate": estimate,
        "alphabet_size": int(count),
        "method": method,
        "scope": "one-time partition events only; not full past/future alpha mixing",
    }


def _block_entropy_diagnostics(labels: np.ndarray, max_block: int = 5) -> list[dict[str, Any]]:
    """Estimate finite symbolic block entropies and entropy-additivity gaps."""
    output = []
    if len(labels) < 2:
        return output
    h1 = None
    for block_length in range(1, min(max_block, len(labels)) + 1):
        windows = np.lib.stride_tricks.sliding_window_view(labels, block_length)
        _, counts = np.unique(windows, axis=0, return_counts=True)
        probabilities = counts / counts.sum()
        entropy = float(-np.sum(probabilities * np.log(probabilities)))
        if block_length == 1:
            h1 = entropy
        output.append({
            "block_length": int(block_length),
            "block_entropy_nats": entropy,
            "entropy_per_symbol_nats": entropy / block_length,
            "iid_additivity_defect_nats": (
                0.0 if block_length == 1 else
                float(block_length * h1 - entropy)
            ),
        })
    return output


def analyze_trajectory(
    trajectory: np.ndarray,
    *,
    max_lag: int = 100,
    bins: int = 20,
    bounds: Sequence[tuple[float, float]] | None = None,
    block_count: int = 8,
) -> dict[str, Any]:
    """Return descriptive Birkhoff, coverage, correlation, entropy and block tests."""
    data = np.asarray(trajectory, dtype=float)
    if data.ndim != 2 or data.shape[0] < 4 or data.shape[1] < 1:
        raise ValueError("trajectory must be a 2D array with >=4 samples.")
    if not np.all(np.isfinite(data)):
        raise ValueError("trajectory contains non-finite values.")
    if isinstance(bins, bool) or bins < 2:
        raise ValueError("bins must be an integer >= 2.")
    if isinstance(max_lag, bool) or max_lag < 1:
        raise ValueError("max_lag must be a positive integer.")
    max_lag = min(int(max_lag), data.shape[0] - 2)
    dimension = data.shape[1]

    observables = {}
    for axis in range(dimension):
        values = data[:, axis]
        checkpoints = sorted(set(max(2, int(n)) for n in
                                  np.geomspace(2, len(values), num=min(12, len(values)-1))))
        averages = [float(np.mean(values[:n])) for n in checkpoints]
        blocks = np.array_split(values, min(block_count, len(values)))
        block_means = [float(np.mean(block)) for block in blocks if len(block)]
        observables[f"x{axis + 1}"] = {
            "time_average": float(np.mean(values)),
            "running_average_checkpoints": [
                {"samples": n, "average": average}
                for n, average in zip(checkpoints, averages)
            ],
            "block_average_mean": float(np.mean(block_means)),
            "block_average_std": float(np.std(block_means, ddof=0)),
            "autocorrelation": _autocorrelation(values, max_lag).tolist(),
        }

    if bounds is None:
        limits = []
        for axis in range(dimension):
            lo = float(np.min(data[:, axis]))
            hi = float(np.max(data[:, axis]))
            if hi <= lo:
                # A fixed coordinate still occupies one finite-resolution cell.
                padding = max(abs(lo) * 1e-6, 1e-6)
                lo, hi = lo - padding, hi + padding
            limits.append((lo, hi))
        bounds_source = "observed trajectory extrema (descriptive only; degenerate axes padded locally)"
    else:
        if len(bounds) != dimension:
            raise ValueError("bounds must provide one (min,max) pair per dimension.")
        limits = [(float(lo), float(hi)) for lo, hi in bounds]
        if any(not np.isfinite(lo + hi) or hi <= lo for lo, hi in limits):
            raise ValueError("Each coverage bound must be finite with max > min.")
        bounds_source = "user-specified state-space bounds"

    normalized = np.column_stack([
        (data[:, i] - lo) / (hi - lo) for i, (lo, hi) in enumerate(limits)
    ])
    inside = np.all((normalized >= 0) & (normalized <= 1), axis=1)
    clipped = np.clip(normalized[inside], 0, 1)
    occupied = 0
    if len(clipped):
        indices = np.minimum((clipped * bins).astype(int), bins - 1)
        occupied = len(np.unique(indices, axis=0))
    total_cells = bins ** dimension
    coverage = occupied / total_cells
    coverage_growth = []
    checkpoint_indices = sorted(set(
        max(1, int(index)) for index in
        np.geomspace(1, len(data), num=min(12, len(data)))
    ))
    for sample_count in checkpoint_indices:
        prefix = normalized[:sample_count]
        prefix_inside = np.all((prefix >= 0) & (prefix <= 1), axis=1)
        prefix_points = np.clip(prefix[prefix_inside], 0, 1)
        if len(prefix_points):
            prefix_cells = np.minimum((prefix_points * bins).astype(int), bins - 1)
            prefix_occupied = len(np.unique(prefix_cells, axis=0))
        else:
            prefix_occupied = 0
        coverage_growth.append({
            "samples": int(sample_count),
            "occupied_partition_cells": int(prefix_occupied),
            "coverage_fraction": float(prefix_occupied / total_cells),
        })

    # Empirical partition entropy and block-independence diagnostics are
    # meaningful only relative to the selected finite partition.
    labels = np.full(len(data), -1, dtype=int)
    if len(clipped):
        symbols = np.minimum((clipped * bins).astype(int), bins - 1)
        _, inside_labels, counts = np.unique(
            symbols, axis=0, return_inverse=True, return_counts=True
        )
        labels[inside] = inside_labels
        outside_count = int(np.sum(~inside))
        if outside_count:
            labels[~inside] = len(counts)  # explicit outside-bounds partition atom
            counts = np.append(counts, outside_count)
        probabilities = counts / len(data)
        partition_entropy = float(-np.sum(probabilities * np.log(probabilities)))
        # Include the optional outside atom in the finite-partition entropy bound.
        partition_atom_count = total_cells + int(outside_count > 0)
        normalized_partition_entropy = (
            partition_entropy / np.log(partition_atom_count)
            if partition_atom_count > 1 else 0.0
        )
    else:
        labels[:] = 0  # all samples belong to the outside-bounds atom
        partition_entropy = 0.0
        normalized_partition_entropy = 0.0

    # Lagged finite-partition dependence proxy, not the full alpha coefficient.
    dependence = []
    alpha_proxy = []
    for lag in sorted(set([1, 2, 5, 10, max_lag])):
        if lag >= len(labels):
            continue
        left, right = labels[:-lag], labels[lag:]
        dependence.append({
            "lag": int(lag),
            "symbol_match_fraction": float(np.mean(left == right)),
        })
        alpha_proxy.append(_finite_partition_alpha_proxy(labels, lag))
    block_entropy = _block_entropy_diagnostics(labels)

    # Compare empirical adjacent block distributions using total-variation
    # distance. This is a finite-data stationarity/structure diagnostic.
    chunk_distributions = []
    symbol_count = int(np.max(labels) + 1) if len(labels) else 0
    for chunk in np.array_split(labels, min(block_count, max(1, len(labels)))):
        if len(chunk) and symbol_count:
            p = np.bincount(chunk, minlength=symbol_count).astype(float)
            p /= p.sum()
            chunk_distributions.append(p)
    block_tv = []
    for index in range(len(chunk_distributions) - 1):
        block_tv.append(float(0.5 * np.sum(np.abs(
            chunk_distributions[index] - chunk_distributions[index + 1]
        ))))

    return {
        "sample_count": int(len(data)),
        "dimension": int(dimension),
        "birkhoff_observable_diagnostics": observables,
        "dense_exploration": {
            "occupied_partition_cells": int(occupied),
            "total_partition_cells": int(total_cells),
            "coverage_fraction": float(coverage),
            "coverage_growth": coverage_growth,
            "samples_inside_bounds": int(np.sum(inside)),
            "samples_outside_bounds": int(len(data) - np.sum(inside)),
            "partition_bins_per_dimension": int(bins),
            "bounds": [{"minimum": lo, "maximum": hi} for lo, hi in limits],
            "bounds_source": bounds_source,
            "interpretation": (
                "Finite-resolution coverage only; increasing coverage does not "
                "prove that an orbit is mathematically dense."
            ),
        },
        "weak_mixing_indicators": {
            "cesaro_mean_squared_autocorrelation": {
                name: float(np.mean(np.square(values["autocorrelation"][1:])))
                for name, values in observables.items()
            },
            "interpretation": (
                "Finite-lag, finite-record observable diagnostic; not a proof "
                "of weak mixing."
            ),
        },
        "strong_mixing_indicators": {
            "finite_partition_symbol_match_fraction": dependence,
            "finite_partition_alpha_proxy": alpha_proxy,
            "interpretation": (
                "The reported dependence estimate concerns one-time events "
                "from a finite partition only; it is not the full alpha-mixing "
                "coefficient defined using past/future sigma-algebras."
            ),
        },
        "k_system_indicators": {
            "finite_partition_entropy_nats": partition_entropy,
            "normalized_partition_entropy": normalized_partition_entropy,
            "finite_symbolic_block_entropy": block_entropy,
            "adjacent_block_total_variation": block_tv,
            "interpretation": (
                "Finite-partition entropy and block-stability diagnostics do "
                "not establish the K-property or positive Kolmogorov-Sinai entropy."
            ),
        },
        "bernoulli_indicators": {
            "adjacent_block_total_variation": block_tv,
            "symbol_match_fraction_by_lag": dependence,
            "finite_symbolic_block_entropy": block_entropy,
            "interpretation": (
                "Finite symbolic dependence checks do not establish Bernoulli "
                "isomorphism or independence of all finite blocks."
            ),
        },
        "scientific_status": "NUMERICAL_DIAGNOSTICS_ONLY",
        "global_conclusion": (
            "No asymptotic ergodic-hierarchy property is certified by a finite "
            "single-trajectory record."
        ),
    }



def analyze_trajectory_ensemble(
    trajectories: np.ndarray,
    *,
    max_lag: int = 100,
    bins: int = 20,
    bounds: Sequence[tuple[float, float]] | None = None,
) -> dict[str, Any]:
    """Compare finite Birkhoff averages across independent initial conditions.

    The ensemble mean is an empirical reference from the supplied sample,
    not an independently established invariant-measure average.
    """
    data = np.asarray(trajectories, dtype=float)
    if data.ndim != 3 or data.shape[0] < 2 or data.shape[1] < 4:
        raise ValueError("trajectories must have shape (>=2 initial conditions, >=4 samples, dimension).")
    if not np.all(np.isfinite(data)):
        raise ValueError("trajectory ensemble contains non-finite values.")
    reports = [
        analyze_trajectory(path, max_lag=max_lag, bins=bins, bounds=bounds)
        for path in data
    ]
    dimension = data.shape[2]
    birkhoff = {}
    for axis in range(dimension):
        averages = np.mean(data[:, :, axis], axis=1)
        checkpoints = sorted(set(
            max(2, int(n)) for n in
            np.geomspace(2, data.shape[1], num=min(12, data.shape[1] - 1))
        ))
        spread = []
        for n in checkpoints:
            partial = np.mean(data[:, :n, axis], axis=1)
            spread.append({
                "samples_per_trajectory": int(n),
                "ensemble_mean": float(np.mean(partial)),
                "ensemble_standard_deviation": float(np.std(partial, ddof=0)),
            })
        birkhoff[f"x{axis + 1}"] = {
            "mean_of_trajectory_averages": float(np.mean(averages)),
            "standard_deviation_across_initial_conditions": float(np.std(averages, ddof=0)),
            "minimum_trajectory_average": float(np.min(averages)),
            "maximum_trajectory_average": float(np.max(averages)),
            "trajectory_averages": [float(value) for value in averages],
            "convergence_across_initial_conditions": spread,
            "reference_note": (
                "The ensemble mean is empirical for the supplied initial-condition "
                "sample; it is not an independently known invariant-measure average."
            ),
        }
    pooled = data.reshape(-1, dimension)
    pooled_report = analyze_trajectory(
        pooled, max_lag=max_lag, bins=bins, bounds=bounds
    )
    weak = {}
    for observable in birkhoff:
        curves = [
            np.asarray(report["birkhoff_observable_diagnostics"][observable]["autocorrelation"])
            for report in reports
        ]
        weak[observable] = np.mean(np.stack(curves), axis=0).tolist()
    return {
        "initial_condition_count": int(data.shape[0]),
        "samples_per_trajectory": int(data.shape[1]),
        "dimension": int(dimension),
        "birkhoff_ensemble_diagnostics": birkhoff,
        "dense_exploration_union": pooled_report["dense_exploration"],
        "weak_mixing_mean_autocorrelation": weak,
        "per_trajectory_finite_partition_diagnostics": [
            {
                "strong_mixing_indicators": report["strong_mixing_indicators"],
                "k_system_indicators": report["k_system_indicators"],
                "bernoulli_indicators": report["bernoulli_indicators"],
            }
            for report in reports
        ],
        "scientific_status": "NUMERICAL_DIAGNOSTICS_ONLY",
        "global_conclusion": (
            "A finite ensemble cannot establish almost-everywhere Birkhoff "
            "convergence or any asymptotic ergodic-hierarchy property."
        ),
    }
