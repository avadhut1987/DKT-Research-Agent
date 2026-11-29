"""General dynamical-system tools exposed to the research agent.

User equations and source links are metadata only. This module does not execute
uploaded code, downloaded repositories, or mathematical strings.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from langchain_core.tools import tool

from dkt_agent.dynamical_systems import (
    DynamicalSystemSpec,
    assess_test_applicability,
    dense_exploration_diagnostic,
    hierarchy_relationships,
    parse_json_object,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_ROOT = (PROJECT_ROOT / "results").resolve()


@tool
def assess_dynamical_system(specification_json: str) -> str:
    """Validate a general dynamical-system specification and identify which
    Birkhoff, dense-exploration, weak-mixing, strong-mixing, K-system and
    Bernoulli investigations are applicable or need additional information.

    Pass a JSON object with name, kind, state_variables, equations, parameters,
    optional state_bounds, periodic_axes, invariant_measure, source_url and
    implementation. This tool assesses readiness; it does not execute equations
    or prove a dynamical property.
    """
    payload = parse_json_object(specification_json, field_name="specification")
    spec = DynamicalSystemSpec.from_mapping(payload)
    result = {
        "status": "validated",
        "system": spec.to_dict(),
        "test_readiness": assess_test_applicability(spec),
        "measure_theoretic_hierarchy": hierarchy_relationships(),
        "execution_policy": (
            "Equations and source code are not executed. Numerical simulation "
            "requires an explicitly reviewed, trusted system adapter or supplied trajectory data."
        ),
    }
    return json.dumps(result, indent=2, ensure_ascii=False)


@tool
def diagnose_dense_exploration_csv(
    trajectory_csv_path: str,
    state_columns_json: str,
    state_bounds_json: str,
    bins_per_dimension: int = 32,
    periodic_axes_json: str = "[]",
) -> str:
    """Measure finite-resolution dense-exploration coverage from any numeric
    trajectory CSV stored under results/. Specify state columns, one [min,max]
    bound per state coordinate, and optional periodic coordinate indices.
    This is a geometric coverage diagnostic, not a proof of topological density
    or ergodicity.
    """
    candidate = Path(trajectory_csv_path).expanduser().resolve()
    try:
        candidate.relative_to(RESULTS_ROOT)
    except ValueError as exc:
        raise ValueError("Trajectory CSV must be stored inside the project's results/ directory.") from exc
    if not candidate.is_file() or candidate.suffix.lower() != ".csv":
        raise ValueError("A readable CSV file under results/ is required.")
    try:
        columns = json.loads(state_columns_json)
        bounds = json.loads(state_bounds_json)
        periodic = json.loads(periodic_axes_json)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON input (line {exc.lineno}, column {exc.colno}).") from exc
    if not isinstance(columns, list) or not columns or not all(isinstance(c, str) for c in columns):
        raise ValueError("state_columns_json must be a JSON array of column names.")
    if not isinstance(periodic, list):
        raise ValueError("periodic_axes_json must be a JSON array of integer indices.")
    frame = pd.read_csv(candidate)
    missing = [column for column in columns if column not in frame.columns]
    if missing:
        raise ValueError(f"CSV is missing state columns: {missing}")
    points = frame[columns].apply(pd.to_numeric, errors="coerce").dropna().to_numpy(dtype=float)
    result = dense_exploration_diagnostic(
        points, bounds, bins=bins_per_dimension, periodic_axes=periodic
    )
    result["source_csv"] = str(candidate.relative_to(PROJECT_ROOT))
    result["state_columns"] = columns
    result["dropped_non_numeric_rows"] = int(len(frame) - len(points))
    return json.dumps(result, indent=2, ensure_ascii=False)


@tool
def diagnose_symbolic_hierarchy_csv(
    trajectory_csv_path: str,
    state_columns_json: str,
    state_bounds_json: str,
    bins_per_dimension: int = 2,
    periodic_axes_json: str = "[]",
    max_block_length: int = 6,
    max_lag: int = 20,
) -> str:
    """Compute finite symbolic block-entropy and lagged-independence diagnostics
    from a generic state-space trajectory CSV. The rectangular partition is
    specified by state columns, bounds and periodic coordinate indices. Outputs
    are K-system and Bernoulli evidence screens, never mathematical proofs.
    """
    from dkt_agent.dynamical_systems import symbolize_trajectory, symbolic_hierarchy_diagnostic

    candidate = Path(trajectory_csv_path).expanduser().resolve()
    try:
        candidate.relative_to(RESULTS_ROOT)
    except ValueError as exc:
        raise ValueError("Trajectory CSV must be stored inside the project's results/ directory.") from exc
    if not candidate.is_file() or candidate.suffix.lower() != ".csv":
        raise ValueError("A readable CSV file under results/ is required.")
    try:
        columns = json.loads(state_columns_json)
        bounds = json.loads(state_bounds_json)
        periodic = json.loads(periodic_axes_json)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON input (line {exc.lineno}, column {exc.colno}).") from exc
    if not isinstance(columns, list) or not columns or not all(isinstance(c, str) for c in columns):
        raise ValueError("state_columns_json must be a JSON array of column names.")
    if not isinstance(periodic, list):
        raise ValueError("periodic_axes_json must be a JSON array of integer indices.")
    frame = pd.read_csv(candidate)
    missing = [column for column in columns if column not in frame.columns]
    if missing:
        raise ValueError(f"CSV is missing state columns: {missing}")
    points = frame[columns].apply(pd.to_numeric, errors="coerce").dropna().to_numpy(dtype=float)
    symbols = symbolize_trajectory(
        points, bounds, bins_per_dimension=bins_per_dimension,
        periodic_axes=periodic,
    )
    result = symbolic_hierarchy_diagnostic(
        symbols, max_block_length=max_block_length, max_lag=max_lag
    )
    result["source_csv"] = str(candidate.relative_to(PROJECT_ROOT))
    result["state_columns"] = columns
    result["partition"] = {
        "kind": "equal-width rectangular partition",
        "bins_per_dimension": bins_per_dimension,
        "state_bounds": bounds,
        "periodic_axes": periodic,
    }
    result["dropped_non_numeric_rows"] = int(len(frame) - len(points))
    return json.dumps(result, indent=2, ensure_ascii=False)
