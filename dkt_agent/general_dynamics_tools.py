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
) -> str:
    """Generate and analyze a user-defined discrete map or continuous ODE.

    Supply state_variables_json and equations_json as JSON arrays of equal
    length, parameters_json as a JSON object, and initial_state_json as a
    JSON numeric array. Each equation defines the next state coordinate for
    a map, or one vector-field component for a flow. Expressions use only
    approved arithmetic and elementary functions; arbitrary Python code is
    never executed. Numerical work must be explicitly requested or authorized.

    Returns finite-data Birkhoff, dense-coverage, correlation, finite-partition,
    K-indicator, and Bernoulli-indicator diagnostics, plus saved CSV/JSON paths.
    """
    try:
        variables = json.loads(state_variables_json)
        equations = json.loads(equations_json)
        parameters = json.loads(parameters_json)
        initial = json.loads(initial_state_json)
        raw_bounds = json.loads(bounds_json or "[]")
        if not isinstance(variables, list) or not isinstance(equations, list):
            raise ValueError("State variables and equations must be JSON arrays.")
        if not isinstance(parameters, dict) or not isinstance(initial, list):
            raise ValueError("Parameters must be a JSON object and initial state a JSON array.")
        if not isinstance(raw_bounds, list):
            raise ValueError("Bounds must be a JSON list of [minimum, maximum] pairs.")
        if isinstance(steps, bool) or not 1 <= steps <= 200000:
            raise ValueError("steps must be between 1 and 200000.")
        if isinstance(max_lag, bool) or not 1 <= max_lag <= min(10000, steps):
            raise ValueError("max_lag must be between 1 and min(10000, steps).")
        if isinstance(bins, bool) or not 2 <= bins <= 100:
            raise ValueError("bins must be between 2 and 100.")
        if len(variables) > 8:
            raise ValueError("The declarative tool currently supports at most 8 state variables.")
        bounds = [(float(pair[0]), float(pair[1])) for pair in raw_bounds] if raw_bounds else None
        system = DynamicalSystem(
            name=system_name,
            kind=system_kind,
            state_variables=tuple(str(item) for item in variables),
            equations=tuple(str(item) for item in equations),
            parameters={str(key): float(value) for key, value in parameters.items()},
            source="User-provided declarative equations",
        )
        trajectory = generate_trajectory(system, initial, int(steps), dt=float(dt))
        report = analyze_trajectory(
            trajectory, max_lag=int(max_lag), bins=int(bins), bounds=bounds
        )
    except (ValueError, TypeError, KeyError, IndexError, json.JSONDecodeError,
            SystemDefinitionError, RuntimeError, FloatingPointError) as exc:
        return json.dumps({
            "status": "error",
            "error_type": type(exc).__name__,
            "message": str(exc),
        }, indent=2)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    safe_name = re.sub(r"[^a-zA-Z0-9_-]+", "_", system.name).strip("_")[:48] or "system"
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir = RESULTS_DIR / f"{safe_name}_{stamp}"
    run_dir.mkdir(parents=True, exist_ok=False)
    csv_path = run_dir / "trajectory.csv"
    json_path = run_dir / "analysis.json"
    np.savetxt(
        csv_path, trajectory, delimiter=",",
        header=",".join(system.state_variables), comments="",
    )
    payload: dict[str, Any] = {
        "status": "success",
        "system": {
            "name": system.name,
            "kind": system.kind,
            "state_variables": list(system.state_variables),
            "equations": list(system.equations),
            "parameters": dict(system.parameters),
            "initial_state": [float(value) for value in initial],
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
