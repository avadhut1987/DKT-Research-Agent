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


@tool
def inspect_dynamical_system_source(source_url: str, max_chars: int = 20000) -> str:
    """Inspect a scholarly or source-code URL supplied for a dynamical system.

    Supports arXiv abstract/full-text records, DOI metadata via Crossref, and
    individual raw GitHub text files. Source code is returned as text only and
    is never executed. Arbitrary web hosts and binary files are not fetched.
    """
    import re
    from urllib.parse import quote, unquote, urlparse
    from urllib.request import Request, urlopen

    from dkt_agent.literature import read_arxiv_paper

    if not isinstance(source_url, str) or not source_url.strip():
        raise ValueError("A non-empty source URL is required.")
    if isinstance(max_chars, bool) or not isinstance(max_chars, int) or not 1000 <= max_chars <= 40000:
        raise ValueError("max_chars must be between 1000 and 40000.")
    parsed = urlparse(source_url.strip())
    if parsed.scheme != "https":
        raise ValueError("Only HTTPS source URLs are accepted.")

    host = (parsed.hostname or "").lower()
    path = unquote(parsed.path).strip("/")

    if host in {"arxiv.org", "www.arxiv.org"}:
        match = re.match(r"^(?:abs|html|pdf)/([^/?#]+)", path)
        if not match:
            raise ValueError("Use an arXiv abstract, HTML, or PDF URL.")
        arxiv_id = match.group(1).removesuffix(".pdf")
        result = read_arxiv_paper(arxiv_id, max_chars=max_chars)
        result["source_kind"] = "arXiv paper text"
        result["execution"] = "No source code is executed."
        return json.dumps(result, indent=2, ensure_ascii=False)

    if host in {"doi.org", "dx.doi.org"}:
        doi = path
        if not doi or not re.fullmatch(r"10\.\d{4,9}/[-._;()/:A-Z0-9]+", doi, flags=re.IGNORECASE):
            raise ValueError("The DOI URL does not contain a valid DOI identifier.")
        api_url = "https://api.crossref.org/works/" + quote(doi, safe="/")
        request = Request(api_url, headers={"User-Agent": "AgentAI-DynamicalSystems/1.0", "Accept": "application/json"})
        with urlopen(request, timeout=18) as response:
            metadata = json.loads(response.read(1_000_000).decode("utf-8"))
        item = metadata.get("message", {})
        abstract = re.sub(r"<[^>]+>", " ", item.get("abstract", "") or "")
        result = {
            "status": "metadata_retrieved",
            "source_kind": "DOI / Crossref metadata",
            "doi": doi,
            "title": item.get("title", []),
            "authors": item.get("author", []),
            "container_title": item.get("container-title", []),
            "published": item.get("published", {}),
            "publisher": item.get("publisher"),
            "abstract": " ".join(abstract.split())[:max_chars],
            "url": item.get("URL"),
            "limitations": [
                "Crossref metadata is not the article full text.",
                "Equations, assumptions and proofs must be checked in the primary publication.",
            ],
        }
        return json.dumps(result, indent=2, ensure_ascii=False)

    raw_url = None
    if host == "raw.githubusercontent.com":
        raw_url = source_url.strip()
    elif host == "github.com":
        match = re.match(r"^([^/]+)/([^/]+)/blob/([^/]+)/(.+)$", path)
        if match:
            owner, repository, branch, file_path = match.groups()
            raw_url = f"https://raw.githubusercontent.com/{owner}/{repository}/{branch}/{file_path}"
    if raw_url:
        request = Request(raw_url, headers={"User-Agent": "AgentAI-DynamicalSystems/1.0", "Accept": "text/plain"})
        with urlopen(request, timeout=18) as response:
            content_type = response.headers.get("Content-Type", "")
            raw = response.read(250_001)
        if len(raw) > 250_000:
            raise ValueError("Source file exceeds the 250 KB text-inspection limit.")
        if "text" not in content_type and "json" not in content_type and "octet-stream" not in content_type:
            raise ValueError(f"Unsupported source content type: {content_type or 'unknown'}.")
        text = raw.decode("utf-8", errors="replace")
        return json.dumps({
            "status": "source_text_retrieved",
            "source_kind": "GitHub source file",
            "url": raw_url,
            "characters_total": len(text),
            "truncated": len(text) > max_chars,
            "content": text[:max_chars],
            "execution": "Source code is displayed for inspection only; it is never executed.",
        }, indent=2, ensure_ascii=False)

    raise ValueError(
        "Unsupported source URL. Supported inputs are arXiv records, DOI links, "
        "and individual GitHub blob/raw text-file links."
    )


def _load_trajectory_ensemble_csv(
    trajectory_csv_path: str,
    trajectory_id_column: str,
    state_columns_json: str,
) -> tuple[list, list[str], int]:
    candidate = Path(trajectory_csv_path).expanduser().resolve()
    try:
        candidate.relative_to(RESULTS_ROOT)
    except ValueError as exc:
        raise ValueError("Trajectory CSV must be stored inside the project's results/ directory.") from exc
    if not candidate.is_file() or candidate.suffix.lower() != ".csv":
        raise ValueError("A readable CSV file under results/ is required.")
    try:
        columns = json.loads(state_columns_json)
    except json.JSONDecodeError as exc:
        raise ValueError(f"state_columns_json is invalid JSON at line {exc.lineno}.") from exc
    if not isinstance(columns, list) or not columns or not all(isinstance(c, str) for c in columns):
        raise ValueError("state_columns_json must be a non-empty JSON array of column names.")
    frame = pd.read_csv(candidate)
    if trajectory_id_column not in frame.columns:
        raise ValueError(f"CSV is missing trajectory identifier column: {trajectory_id_column}")
    missing = [column for column in columns if column not in frame.columns]
    if missing:
        raise ValueError(f"CSV is missing state columns: {missing}")
    trajectories = []
    dropped = 0
    for _, group in frame.groupby(trajectory_id_column, sort=False):
        numeric = group[columns].apply(pd.to_numeric, errors="coerce")
        dropped += int(numeric.isna().any(axis=1).sum())
        points = numeric.dropna().to_numpy(dtype=float)
        if len(points):
            trajectories.append(points)
    return trajectories, columns, dropped


def _parse_reference_means_json(raw: str, columns: list[str]) -> list[float]:
    try:
        values = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"reference_means_json is invalid JSON at line {exc.lineno}.") from exc
    if isinstance(values, dict):
        missing = [column for column in columns if column not in values]
        if missing:
            raise ValueError(f"Reference means are missing state coordinates: {missing}")
        values = [values[column] for column in columns]
    if not isinstance(values, list) or len(values) != len(columns):
        raise ValueError("reference_means_json must be an array or object with one value per state coordinate.")
    return [float(value) for value in values]


@tool
def diagnose_birkhoff_ensemble_csv(
    trajectory_csv_path: str,
    trajectory_id_column: str,
    state_columns_json: str,
    invariant_means_json: str,
    transient: int = 0,
    n_checkpoints: int = 8,
) -> str:
    """Compare generic-system Birkhoff averages across distinct initial-condition
    trajectories with supplied invariant-measure means. CSV must be stored under
    results/ and contain a trajectory ID column plus numeric state columns.
    """
    from dkt_agent.dynamical_systems import birkhoff_ensemble_diagnostic

    trajectories, columns, dropped = _load_trajectory_ensemble_csv(
        trajectory_csv_path, trajectory_id_column, state_columns_json
    )
    means = _parse_reference_means_json(invariant_means_json, columns)
    result = birkhoff_ensemble_diagnostic(
        trajectories, means, observable_names=columns,
        transient=transient, n_checkpoints=n_checkpoints,
    )
    result["dropped_non_numeric_rows"] = dropped
    result["trajectory_id_column"] = trajectory_id_column
    return json.dumps(result, indent=2, ensure_ascii=False)


@tool
def diagnose_weak_mixing_ensemble_csv(
    trajectory_csv_path: str,
    trajectory_id_column: str,
    state_columns_json: str,
    invariant_means_json: str,
    transient: int = 0,
    max_lag: int = 500,
) -> str:
    """Compute generic finite-record Cesaro means of squared autocorrelations
    for supplied coordinate observables and invariant-measure means. This is
    not a proof of weak mixing.
    """
    from dkt_agent.dynamical_systems import weak_mixing_ensemble_diagnostic

    trajectories, columns, dropped = _load_trajectory_ensemble_csv(
        trajectory_csv_path, trajectory_id_column, state_columns_json
    )
    means = _parse_reference_means_json(invariant_means_json, columns)
    result = weak_mixing_ensemble_diagnostic(
        trajectories, means, observable_names=columns,
        transient=transient, max_lag=max_lag,
    )
    result["dropped_non_numeric_rows"] = dropped
    result["trajectory_id_column"] = trajectory_id_column
    return json.dumps(result, indent=2, ensure_ascii=False)


@tool
def diagnose_strong_mixing_partition_csv(
    trajectory_csv_path: str,
    trajectory_id_column: str,
    state_columns_json: str,
    state_bounds_json: str,
    bins_per_dimension: int = 2,
    periodic_axes_json: str = "[]",
    transient: int = 0,
    max_lag: int = 64,
) -> str:
    """Estimate generic finite-partition alpha coefficients from an ensemble
    CSV. Requires state bounds and a finite partition of at most 16 cells.
    Results are finite-lag indicators, not a proof of strong mixing.
    """
    from dkt_agent.dynamical_systems import strong_mixing_partition_ensemble_diagnostic

    trajectories, columns, dropped = _load_trajectory_ensemble_csv(
        trajectory_csv_path, trajectory_id_column, state_columns_json
    )
    try:
        bounds = json.loads(state_bounds_json)
        periodic = json.loads(periodic_axes_json)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Partition JSON is invalid at line {exc.lineno}.") from exc
    if not isinstance(periodic, list):
        raise ValueError("periodic_axes_json must be a JSON array.")
    result = strong_mixing_partition_ensemble_diagnostic(
        trajectories, bounds, bins_per_dimension=bins_per_dimension,
        periodic_axes=periodic, transient=transient, max_lag=max_lag,
    )
    result["dropped_non_numeric_rows"] = dropped
    result["trajectory_id_column"] = trajectory_id_column
    result["state_columns"] = columns
    return json.dumps(result, indent=2, ensure_ascii=False)


@tool
def simulate_trusted_dynamical_system(
    adapter_identifier: str,
    initial_state_json: str,
    parameters_json: str = "{}",
    nsteps: int = 1000,
) -> str:
    """Run a registered, trusted general dynamical-system adapter and save its
    trajectory CSV under results/user_uploads/. This never executes user code.
    Available built-ins include standard_map, arnold_cat_map, logistic_map, tent_map,
    circle_map, harmonic_oscillator, lorenz_flow, rossler_flow and duffing_oscillator.
    Parameters and initial state are JSON.
    """
    import hashlib
    from dkt_agent.dynamical_system_adapters import simulate_registered_system

    try:
        initial_state = json.loads(initial_state_json)
        parameters = json.loads(parameters_json)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON input at line {exc.lineno}, column {exc.colno}.") from exc
    if not isinstance(initial_state, list) or not isinstance(parameters, dict):
        raise ValueError("initial_state_json must be an array and parameters_json must be an object.")
    result = simulate_registered_system(
        adapter_identifier, initial_state, parameters, nsteps=nsteps
    )
    trajectory = result.pop("trajectory")
    columns = [f"x{i}" for i in range(result["state_dimension"])]
    frame = pd.DataFrame(trajectory, columns=columns)
    frame.insert(0, "step", range(len(frame)))
    output_dir = RESULTS_ROOT / "user_uploads"
    output_dir.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(
        (adapter_identifier + json.dumps(result["initial_state"]) +
         json.dumps(result["parameters"], sort_keys=True) + str(nsteps)).encode("utf-8")
    ).hexdigest()[:16]
    output_path = output_dir / f"{adapter_identifier}_{digest}.csv"
    frame.to_csv(output_path, index=False)
    result["trajectory_csv"] = str(output_path.relative_to(PROJECT_ROOT))
    result["trajectory_rows"] = len(frame)
    result["state_columns"] = columns
    return json.dumps(result, indent=2, ensure_ascii=False)
