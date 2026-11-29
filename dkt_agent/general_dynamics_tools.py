"""LangChain interface for user-defined dynamical systems."""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from langchain_core.tools import tool

from dkt_agent.dynamics import (
    DynamicalSystem,
    SystemDefinitionError,
    analyze_trajectory,
    analyze_trajectory_ensemble,
    generate_trajectory,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_ROOT / "results" / "general_dynamics"


@tool
def analyze_user_defined_dynamics(
    system_name: str,
    system_kind: str,
    state_variables_json: str,
    equations_json: str,
    parameters_json: str,
    initial_state_json: str,
    steps: int = 10000,
    dt: float = 0.01,
    max_lag: int = 200,
    bins: int = 20,
    bounds_json: str = "[]",
    state_space_note: str = "",
    topology_note: str = "",
    invariant_measure_note: str = "",
    reference_averages_json: str = "{}",
    source_url: str = "",
) -> str:
    """Generate and analyze a user-defined discrete map or continuous ODE.

    Supply state_variables_json and equations_json as JSON arrays of equal
    length, parameters_json as a JSON object, and initial_state_json as either
    one numeric state vector or an array of state vectors. Optional reference
    averages are supplied as a JSON object keyed by state-variable name.
    Each equation defines the next state coordinate for
    a map, or one vector-field component for a flow. Expressions use only
    approved arithmetic and elementary functions; arbitrary Python code is
    never executed. Numerical work must be explicitly requested or authorized.

    Returns finite-data Birkhoff, dense-coverage, correlation, finite-partition,
    K-indicator, and Bernoulli-indicator diagnostics, optional comparisons
    with user-supplied invariant-measure averages, plus saved CSV/JSON paths.
    """
    try:
        variables = json.loads(state_variables_json)
        equations = json.loads(equations_json)
        parameters = json.loads(parameters_json)
        initial = json.loads(initial_state_json)
        raw_bounds = json.loads(bounds_json or "[]")
        reference_averages = json.loads(reference_averages_json or "{}")
        if not isinstance(variables, list) or not isinstance(equations, list):
            raise ValueError("State variables and equations must be JSON arrays.")
        if not isinstance(parameters, dict) or not isinstance(initial, list):
            raise ValueError("Parameters must be a JSON object and initial state a JSON array.")
        if not isinstance(raw_bounds, list):
            raise ValueError("Bounds must be a JSON list of [minimum, maximum] pairs.")
        if not isinstance(reference_averages, dict):
            raise ValueError("Reference averages must be a JSON object keyed by state variable.")
        reference_averages = {str(key): float(value) for key, value in reference_averages.items()}
        if isinstance(steps, bool) or not 3 <= steps <= 200000:
            raise ValueError("steps must be between 3 and 200000.")
        if isinstance(max_lag, bool) or not 1 <= max_lag <= min(10000, steps):
            raise ValueError("max_lag must be between 1 and min(10000, steps).")
        if isinstance(bins, bool) or not 2 <= bins <= 100:
            raise ValueError("bins must be between 2 and 100.")
        if len(variables) > 8:
            raise ValueError("The declarative tool currently supports at most 8 state variables.")
        unknown_reference_names = set(reference_averages) - set(variables)
        if unknown_reference_names:
            raise ValueError(
                "Reference averages contain unknown state variables: "
                + ", ".join(sorted(unknown_reference_names))
            )
        bounds = [(float(pair[0]), float(pair[1])) for pair in raw_bounds] if raw_bounds else None
        system = DynamicalSystem(
            name=system_name,
            kind=system_kind,
            state_variables=tuple(str(item) for item in variables),
            equations=tuple(str(item) for item in equations),
            parameters={str(key): float(value) for key, value in parameters.items()},
            source="User-provided declarative equations",
            state_space_note=state_space_note,
            topology_note=topology_note,
            invariant_measure_note=invariant_measure_note,
            source_url=source_url,
        )
        if initial and isinstance(initial[0], list):
            initial_states = initial
        else:
            initial_states = [initial]
        if not 1 <= len(initial_states) <= 32:
            raise ValueError("Provide between 1 and 32 initial conditions.")
        trajectories = np.stack([
            generate_trajectory(system, state, int(steps), dt=float(dt))
            for state in initial_states
        ])
        report = (
            analyze_trajectory_ensemble(
                trajectories, max_lag=int(max_lag), bins=int(bins), bounds=bounds
            )
            if len(initial_states) > 1 else
            analyze_trajectory(
                trajectories[0], max_lag=int(max_lag), bins=int(bins), bounds=bounds
            )
        )
    except (ValueError, TypeError, KeyError, IndexError, json.JSONDecodeError,
            SystemDefinitionError, RuntimeError, FloatingPointError) as exc:
        return json.dumps({
            "status": "error",
            "error_type": type(exc).__name__,
            "message": str(exc),
        }, indent=2)

    reference_comparison = {}
    for index, variable in enumerate(system.state_variables):
        if variable not in reference_averages:
            continue
        key = f"x{index + 1}"
        if len(initial_states) > 1:
            measured = report["birkhoff_ensemble_diagnostics"][key]["mean_of_trajectory_averages"]
        else:
            measured = report["birkhoff_observable_diagnostics"][key]["time_average"]
        reference = reference_averages[variable]
        reference_comparison[variable] = {
            "reference_average": reference,
            "measured_average": measured,
            "absolute_difference": abs(measured - reference),
            "interpretation": (
                "Finite-trajectory comparison with a user-supplied reference average; "
                "validity depends on the stated invariant measure and assumptions."
            ),
        }
    report["coordinate_labels"] = {
        f"x{index + 1}": variable
        for index, variable in enumerate(system.state_variables)
    }
    report["birkhoff_reference_comparison"] = reference_comparison
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    safe_name = re.sub(r"[^a-zA-Z0-9_-]+", "_", system.name).strip("_")[:48] or "system"
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    run_dir = RESULTS_DIR / f"{safe_name}_{stamp}"
    run_dir.mkdir(parents=True, exist_ok=False)
    csv_path = run_dir / "trajectory.csv"
    json_path = run_dir / "analysis.json"
    columns = ["initial_condition", "sample", *system.state_variables]
    indexed = np.column_stack([
        np.repeat(np.arange(len(trajectories)), trajectories.shape[1]),
        np.tile(np.arange(trajectories.shape[1]), len(trajectories)),
        trajectories.reshape(-1, system.dimension),
    ])
    np.savetxt(
        csv_path, indexed, delimiter=",", header=",".join(columns),
        comments="", fmt=["%d", "%d", *["%.17g"] * system.dimension],
    )
    payload: dict[str, Any] = {
        "status": "success",
        "system": {
            "name": system.name,
            "kind": system.kind,
            "state_variables": list(system.state_variables),
            "equations": list(system.equations),
            "parameters": dict(system.parameters),
            "state_space_note": system.state_space_note,
            "topology_note": system.topology_note,
            "invariant_measure_note": system.invariant_measure_note,
            "reference_averages": reference_averages,
            "source_url": system.source_url,
            "initial_states": [[float(value) for value in state] for state in initial_states],
            "initial_condition_count": len(initial_states),
            "steps": int(steps),
            "dt": float(dt) if system.kind == "flow" else None,
        },
        "diagnostics": report,
        "artifacts": {"trajectory_csv": str(csv_path), "analysis_json": str(json_path)},
        "interpretation": (
            "Finite-data numerical diagnostics only. No asymptotic ergodic-hierarchy "
            "property is mathematically certified."
        ),
    }
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return json.dumps(payload, indent=2, ensure_ascii=False)
