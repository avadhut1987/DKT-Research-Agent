"""General Dynamical Systems workspace.

The page accepts declarative equations for discrete maps and continuous flows.
It deliberately does not execute uploaded or pasted Python source code.
"""
from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st
from langchain_core.messages import HumanMessage

from dkt_agent.agent import build_agent
from dkt_agent.dynamics import (
    DynamicalSystem,
    SystemDefinitionError,
    analyze_trajectory,
    generate_trajectory,
)
from dkt_agent.dynamics.examples import SYSTEM_EXAMPLES

@st.cache_resource(show_spinner=False)
def get_research_agent():
    return build_agent()


st.title("General Dynamical Systems")
st.caption(
    "Investigate user-defined maps and flows with reproducible numerical "
    "diagnostics. DKT remains available in the main workspace."
)

with st.expander("How to define a system", expanded=False):
    st.markdown(
        r"""
        For a discrete map, enter one update equation per state variable:
        $$
        \mathbf{x}_{n+1}=\mathbf{F}(\mathbf{x}_n;\boldsymbol{\mu}).
        $$
        For a continuous-time system, enter one vector-field component per
        variable:
        $$
        \dot{\mathbf{x}}=\mathbf{f}(\mathbf{x};\boldsymbol{\mu}).
        $$
        Expressions support arithmetic, powers, `pi`, `e`, the time variable `t`
        (physical time for flows and the discrete step index for maps), and elementary
        functions such as `sin`, `cos`, `exp`, `log`, `sqrt`, and
        `abs`. Arbitrary Python code is not executed.
        """
    )
    st.markdown("**Examples**")
    st.code(
        "Standard map (theta, p; parameter K=0.9)\n"
        "(theta + p + K*sin(theta)) % (2*pi)\n"
        "p + K*sin(theta)\n\n"
        "Logistic map (x; parameter r=4)\n"
        "r*x*(1-x)",
        language="text",
    )

st.subheader("Import an existing model or trajectory")
uploaded = st.file_uploader(
    "Upload a trajectory CSV or source document",
    type=["csv", "py", "jl", "txt", "md"],
    help="CSV files can be analyzed directly. Source files are displayed for inspection and are never executed.",
    key="general_dynamics_upload",
)
if uploaded is not None:
    if uploaded.name.lower().endswith(".csv"):
        try:
            uploaded_frame = pd.read_csv(uploaded)
            numeric_columns = list(uploaded_frame.select_dtypes(include=[np.number]).columns)
            suggested = [name for name in numeric_columns if name.lower() not in {"step", "kick", "time", "t", "sample", "initial_condition"}]
            selected_columns = st.multiselect(
                "Select state-coordinate columns",
                numeric_columns,
                default=suggested,
                key="uploaded_trajectory_columns",
            )
            st.dataframe(uploaded_frame.head(12), width="stretch", hide_index=True)
            if st.button("Analyze uploaded trajectory", type="secondary", disabled=len(selected_columns) == 0):
                imported = uploaded_frame[selected_columns].dropna().to_numpy(dtype=float)
                try:
                    imported_report = analyze_trajectory(imported)
                    if {"X", "Y", "Z"}.issubset(selected_columns):
                        xyz_frame = uploaded_frame[["X", "Y", "Z"]].dropna()
                        xyz = xyz_frame.to_numpy(dtype=float)
                        norms = np.linalg.norm(xyz, axis=1)
                        if len(norms) and np.max(np.abs(norms - 1.0)) < 1e-3:
                            z = np.clip(xyz[:, 2], -1.0, 1.0)
                            phi = np.arctan2(xyz[:, 1], xyz[:, 0])
                            n_z, n_phi = 30, 60
                            z_bin = np.minimum(((z + 1.0) * 0.5 * n_z).astype(int), n_z - 1)
                            phi_bin = np.minimum((((phi + np.pi) / (2 * np.pi)) * n_phi).astype(int), n_phi - 1)
                            occupied = len(np.unique(np.column_stack([z_bin, phi_bin]), axis=0))
                            sphere_total = n_z * n_phi
                            growth = []
                            for count in sorted(set(max(1, int(value)) for value in np.geomspace(1, len(z), num=min(12, len(z))))):
                                cells = np.unique(np.column_stack([z_bin[:count], phi_bin[:count]]), axis=0)
                                growth.append({
                                    "samples": count,
                                    "occupied_cells": int(len(cells)),
                                    "coverage_fraction": float(len(cells) / sphere_total),
                                })
                            imported_report["spherical_dense_exploration"] = {
                                "partition": "equal-area coordinates (z, phi) on the unit sphere",
                                "n_z": n_z,
                                "n_phi": n_phi,
                                "occupied_cells": int(occupied),
                                "total_cells": int(sphere_total),
                                "coverage_fraction": float(occupied / sphere_total),
                                "coverage_growth": growth,
                                "maximum_norm_error": float(np.max(np.abs(norms - 1.0))),
                                "interpretation": "Finite-resolution spherical coverage; not proof of mathematical density.",
                            }
                    st.session_state["uploaded_dynamics_report"] = {
                        "filename": uploaded.name,
                        "columns": selected_columns,
                        "report": imported_report,
                    }
                except (ValueError, TypeError) as exc:
                    st.error(f"Could not analyze this trajectory: {exc}")
        except Exception as exc:
            st.error(f"Could not read the uploaded CSV: {exc}")
    else:
        try:
            source_text = uploaded.getvalue().decode("utf-8")
            st.caption("Source code/document preview — not executed.")
            st.code(source_text[:30000], language="python" if uploaded.name.endswith(".py") else "text")
            st.warning("Uploaded source is untrusted input. Remove API keys, passwords, and private credentials before analysis.")
            if st.button("Ask Agent AI to inspect this source (no code execution)", type="secondary"):
                prompt = (
                    "Perform static scientific inspection of the following user-provided source. "
                    "Do not execute it, do not run simulations, and do not call numerical tools. "
                    "Identify the evolution equations, state variables, parameters, state space, "
                    "time convention, and any stated invariant measure. Translate the model into "
                    "the declarative equation format supported by Agent AI. Explicitly flag ambiguity "
                    "and do not invent missing assumptions.\n\n"
                    "SOURCE FILE: " + uploaded.name + "\n\n" + source_text[:30000]
                )
                with st.spinner("Inspecting source text without executing it..."):
                    response = get_research_agent().invoke({
                        "messages": [HumanMessage(content=prompt)]
                    })
                final_message = response["messages"][-1]
                st.markdown(final_message.content if isinstance(final_message.content, str)
                            else str(final_message.content))
            st.info(
                "The extracted equations are a proposal. Verify the model conventions "
                "before entering them into the numerical workspace."
            )
        except UnicodeDecodeError:
            st.error("This source file is not valid UTF-8 text.")

uploaded_result = st.session_state.get("uploaded_dynamics_report")
if uploaded_result:
    st.markdown(f"**Imported trajectory:** {uploaded_result['filename']}")
    imported_report = uploaded_result["report"]
    st.caption("Selected coordinates: " + ", ".join(uploaded_result["columns"]))
    dense = imported_report["dense_exploration"]
    metric_columns = st.columns(3)
    metric_columns[0].metric("Samples", imported_report["sample_count"])
    metric_columns[1].metric("Occupied cells", dense["occupied_partition_cells"])
    metric_columns[2].metric("Finite-resolution coverage", f"{dense['coverage_fraction']:.3%}")
    sphere = imported_report.get("spherical_dense_exploration")
    if sphere:
        st.markdown("**Unit-sphere dense-exploration diagnostic**")
        sphere_columns = st.columns(3)
        sphere_columns[0].metric("Occupied equal-area cells", sphere["occupied_cells"])
        sphere_columns[1].metric("Total equal-area cells", sphere["total_cells"])
        sphere_columns[2].metric("Spherical coverage", f"{sphere['coverage_fraction']:.3%}")
        sphere_growth = pd.DataFrame(sphere["coverage_growth"])
        if not sphere_growth.empty:
            st.line_chart(sphere_growth.set_index("samples")[["coverage_fraction"]], height=200)
        st.caption(sphere["interpretation"])
    with st.expander("View uploaded-trajectory report (advanced JSON)"):
        st.code(
            json.dumps(imported_report, indent=2, ensure_ascii=False),
            language="json",
        )
    st.download_button(
        "Download uploaded-trajectory analysis JSON",
        data=json.dumps(imported_report, indent=2).encode("utf-8"),
        file_name="uploaded_trajectory_analysis.json",
        mime="application/json",
        key="uploaded_trajectory_json",
    )

st.subheader("Choose a starting model")
st.caption(
    "Select a reviewed example to prefill the equations, parameters and initial "
    "state. You can edit every field, or choose Custom to enter your own dynamics."
)
selected_example = st.selectbox(
    "Model template",
    list(SYSTEM_EXAMPLES),
    index=1,
    key="general_dynamics_example",
)
example = SYSTEM_EXAMPLES[selected_example]
preset_key = selected_example.lower().replace(" ", "_").replace("(", "").replace(")", "")

with st.form("general_dynamics_definition"):
    left, right = st.columns(2)
    with left:
        system_name = st.text_input(
            "System name", value=example["name"], key=f"system_name_{preset_key}"
        )
        system_kind = st.selectbox(
            "Evolution type", ["map", "flow"],
            index=0 if example["kind"] == "map" else 1,
            format_func=lambda value: "Discrete-time map" if value == "map"
            else "Continuous-time flow (ODE)",
            key=f"system_kind_{preset_key}",
        )
        variables_text = st.text_input(
            "State variables (comma-separated)",
            value=example["state_variables"],
            key=f"state_variables_{preset_key}",
        )
        equations_text = st.text_area(
            "Evolution equations (one per variable, in the same order)",
            value=example["equations"],
            height=130,
            key=f"equations_{preset_key}",
        )
    with right:
        parameter_values: dict[str, float] = {}
        if example["parameters"]:
            st.markdown("**Model parameters**")
            for parameter_name, parameter_value in example["parameters"].items():
                parameter_values[parameter_name] = st.number_input(
                    parameter_name,
                    value=float(parameter_value),
                    format="%.8g",
                    key=f"parameter_{preset_key}_{parameter_name}",
                )
        else:
            st.caption("This model has no adjustable scalar parameters.")
        initial_text = st.text_input(
            "Initial state (comma-separated)",
            value=example["initial_state"],
            key=f"initial_state_{preset_key}",
        )
        steps = st.number_input("Steps / sampled intervals", min_value=10,
                                max_value=200_000, value=10000, step=1000)
        dt = st.number_input(
            "ODE sample interval (flow only)", min_value=0.000001,
            max_value=100.0, value=float(example["dt"]), format="%.6g",
            key=f"dt_{preset_key}",
        )
        max_lag = st.number_input("Maximum correlation lag", min_value=1,
                                  max_value=10000, value=200, step=10)
        bins = st.number_input("Partition bins per coordinate", min_value=2,
                               max_value=100, value=20)
    with st.expander("Advanced numerical settings", expanded=False):
        st.caption("These optional settings use structured input. Leave them unchanged if you do not need them.")
        bounds_text = st.text_input(
            "State-space bounds (JSON list of [min, max] pairs)",
            value=example["bounds"],
            placeholder='For example: [[0, 1]] or [[-3.14, 3.14], [-5, 5]]',
            key=f"bounds_{preset_key}",
        )
        reference_averages_text = st.text_input(
            "Known invariant-measure averages (optional JSON object)",
            value="{}",
            placeholder='For example: {"x": 0, "y": 0}',
            key=f"reference_averages_{preset_key}",
        )
    state_space_note = st.text_input(
        "State space / domain", value=example["domain"],
        placeholder="e.g. cylinder, unit square, R^3",
        key=f"domain_{preset_key}",
    )
    topology_note = st.text_input(
        "State-space topology", value=example["topology"],
        placeholder="e.g. torus, sphere, Euclidean",
        key=f"topology_{preset_key}",
    )
    invariant_measure_note = st.text_input(
        "Invariant measure (if known; do not guess)",
        value=example["invariant_measure"],
        placeholder="e.g. normalized Lebesgue area, SRB measure, unknown",
        key=f"invariant_measure_{preset_key}",
    )
    source_url = st.text_input("Source paper / DOI / arXiv URL (optional)")
    submitted = st.form_submit_button("Generate trajectory and analyze", type="primary")

if submitted:
    try:
        variables = tuple(item.strip() for item in variables_text.split(",") if item.strip())
        equations = tuple(line.strip() for line in equations_text.splitlines() if line.strip())
        parameters = dict(parameter_values)
        reference_averages = json.loads(reference_averages_text or "{}")
        if not isinstance(parameters, dict):
            raise ValueError("Model parameters must be valid numeric values.")
        if not isinstance(reference_averages, dict):
            raise ValueError("Reference averages must be a JSON object.")
        initial = [float(item.strip()) for item in initial_text.split(",") if item.strip()]
        bounds: list[tuple[float, float]] | None = None
        if bounds_text.strip():
            parsed_bounds = json.loads(bounds_text)
            if not isinstance(parsed_bounds, list):
                raise ValueError("State-space bounds must be a JSON list.")
            bounds = [(float(pair[0]), float(pair[1])) for pair in parsed_bounds]
        system = DynamicalSystem(
            name=system_name,
            kind=system_kind,
            state_variables=variables,
            equations=equations,
            parameters={key: float(value) for key, value in parameters.items()},
            source="User-entered declarative equations",
            state_space_note=state_space_note,
            topology_note=topology_note,
            invariant_measure_note=invariant_measure_note,
            source_url=source_url,
        )
        with st.spinner("Generating trajectory and computing finite-data diagnostics..."):
            trajectory = generate_trajectory(
                system, initial, int(steps), dt=float(dt)
            )
            report = analyze_trajectory(
                trajectory, max_lag=int(max_lag), bins=int(bins), bounds=bounds
            )
            reference_comparison = {}
            for axis, variable in enumerate(system.state_variables):
                if variable in reference_averages:
                    key = f"x{axis + 1}"
                    measured = report["birkhoff_observable_diagnostics"][key]["time_average"]
                    reference = float(reference_averages[variable])
                    reference_comparison[variable] = {
                        "reference_average": reference,
                        "measured_average": measured,
                        "absolute_difference": abs(measured - reference),
                    }
            report["coordinate_labels"] = {
                f"x{axis + 1}": variable
                for axis, variable in enumerate(system.state_variables)
            }
            report["birkhoff_reference_comparison"] = reference_comparison
        st.session_state["general_dynamics_last_run"] = {
            "system": system,
            "trajectory": trajectory,
            "report": report,
        }
        st.success("Trajectory generated and diagnostics completed.")
    except (ValueError, TypeError, json.JSONDecodeError, SystemDefinitionError,
            RuntimeError, FloatingPointError) as exc:
        st.error(f"Could not run this system: {exc}")

run: dict[str, Any] | None = st.session_state.get("general_dynamics_last_run")
if run:
    system = run["system"]
    trajectory = run["trajectory"]
    report = run["report"]
    st.divider()
    st.subheader("System and numerical record")
    st.latex(
        r"\mathbf{x}_{n+1}=\mathbf{F}(\mathbf{x}_n)"
        if system.kind == "map"
        else r"\dot{\mathbf{x}}=\mathbf{f}(\mathbf{x})"
    )
    st.write(f"**{system.name}** · {system.kind} · dimension {system.dimension}")
    st.caption(
        f"State space: {system.state_space_note or 'not specified'} · "
        f"Topology: {system.topology_note or 'not specified'} · "
        f"Invariant measure: {system.invariant_measure_note or 'not specified'}"
    )
    if system.source_url:
        st.markdown(f"Source: {system.source_url}")
        if st.button("Inspect linked paper with Agent AI (read-only)", type="secondary"):
            prompt = (
                "Inspect this primary research source for the dynamical system definition. "
                "Use read-only scholarly discovery and paper inspection only; do not run simulations. "
                "Extract equations, state variables, parameter conventions, state space, time variable, "
                "and invariant measure only when supported by the source. Cite the exact paper identifier "
                "and flag inaccessible or ambiguous information. Source: " + system.source_url
            )
            with st.spinner("Inspecting the linked research source..."):
                response = get_research_agent().invoke({
                    "messages": [HumanMessage(content=prompt)]
                })
            final_message = response["messages"][-1]
            st.markdown(final_message.content if isinstance(final_message.content, str)
                        else str(final_message.content))
    if report.get("birkhoff_reference_comparison"):
        st.markdown("**Birkhoff averages versus supplied invariant-measure references**")
        st.dataframe(pd.DataFrame([
            {"Observable": key, **value}
            for key, value in report["birkhoff_reference_comparison"].items()
        ]), hide_index=True, width="stretch")
    elif not report.get("birkhoff_reference_comparison"):
        st.info("No reference averages were supplied; temporal averages are reported descriptively, even if a candidate invariant measure is known.")
    st.code("\n".join(
        f"{name} {'=' if system.kind == 'map' else 'dot='} {equation}"
        for name, equation in zip(system.state_variables, system.equations)
    ), language="text")
    st.dataframe(pd.DataFrame({
        "Parameter": list(system.parameters.keys()),
        "Value": list(system.parameters.values()),
    }), hide_index=True, width="stretch")
    st.caption(
        f"{report['sample_count']:,} sampled states · "
        f"{report['dimension']} dimensions · source: {system.source}"
    )

    st.subheader("Trajectory")
    chart_frame = pd.DataFrame(
        trajectory,
        columns=list(system.state_variables),
    )
    chart_frame.index.name = "Sample"
    st.line_chart(chart_frame, height=340)

    tabs = st.tabs([
        "Birkhoff / pointwise",
        "Dense exploration",
        "Weak mixing",
        "Strong mixing",
        "K-system",
        "Bernoulli",
    ])
    with tabs[0]:
        st.markdown(
            "### Birkhoff pointwise-average diagnostics"
            "\nFor each coordinate observable, inspect running averages and "
            "block-to-block variation. This is finite-trajectory evidence, "
            "not a proof of almost-everywhere convergence or ergodicity."
        )
        rows = []
        for observable, values in report["birkhoff_observable_diagnostics"].items():
            rows.append({
                "Observable": report.get("coordinate_labels", {}).get(observable, observable),
                "Time average": values["time_average"],
                "Block-average mean": values["block_average_mean"],
                "Block-average standard deviation": values["block_average_std"],
            })
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        for observable, values in report["birkhoff_observable_diagnostics"].items():
            points = pd.DataFrame(values["running_average_checkpoints"])
            st.markdown(f"**{observable}: running average**")
            st.line_chart(points.set_index("samples")[["average"]], height=180)

    with tabs[1]:
        dense = report["dense_exploration"]
        c1, c2, c3 = st.columns(3)
        c1.metric("Occupied cells", f"{dense['occupied_partition_cells']:,}")
        c2.metric("Partition cells", f"{dense['total_partition_cells']:,}")
        c3.metric("Finite-resolution coverage", f"{dense['coverage_fraction']:.3%}")
        st.write("**Coverage bounds:**", dense["bounds"])
        st.caption(dense["bounds_source"])
        growth = pd.DataFrame(dense.get("coverage_growth", []))
        if not growth.empty:
            st.markdown("**Coverage growth with observation time**")
            st.line_chart(growth.set_index("samples")[["coverage_fraction"]], height=220)
        st.info(dense["interpretation"])

    with tabs[2]:
        weak = report["weak_mixing_indicators"]
        rows = [{"Observable": key, "Cesàro mean of squared autocorrelation": value}
                for key, value in weak["cesaro_mean_squared_autocorrelation"].items()]
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        st.caption(weak["interpretation"])
        for observable, values in report["birkhoff_observable_diagnostics"].items():
            st.markdown(f"**{observable}: autocorrelation**")
            st.line_chart(pd.DataFrame({
                "lag": range(len(values["autocorrelation"])),
                "correlation": values["autocorrelation"],
            }).set_index("lag"), height=160)

    with tabs[3]:
        strong = report["strong_mixing_indicators"]
        st.markdown("**Finite-partition symbolic dependence proxy**")
        st.markdown("**Finite-partition dependence indicators**")
        st.dataframe(pd.DataFrame(strong["finite_partition_alpha_proxy"]),
                     hide_index=True, width="stretch")
        st.caption("Symbol-match fractions are available as a supplementary descriptive statistic.")
        st.dataframe(pd.DataFrame(strong["finite_partition_symbol_match_fraction"]),
                     hide_index=True, width="stretch")
        st.warning(
            "These estimates use one-time events from a finite partition. "
            "They do not compute the full alpha-mixing coefficient over past/future sigma-algebras."
        )

    with tabs[4]:
        k_data = report["k_system_indicators"]
        c1, c2 = st.columns(2)
        c1.metric("Partition entropy (nats)", f"{k_data['finite_partition_entropy_nats']:.6g}")
        c2.metric("Normalized partition entropy", f"{k_data['normalized_partition_entropy']:.3%}")
        st.write("Adjacent-block total-variation distances")
        st.dataframe(pd.DataFrame({"Adjacent block TV": k_data["adjacent_block_total_variation"]}),
                     hide_index=True, width="stretch")
        st.warning(k_data["interpretation"])

    with tabs[5]:
        b_data = report["bernoulli_indicators"]
        st.markdown("**Finite symbolic dependence checks**")
        st.dataframe(pd.DataFrame(b_data["symbol_match_fraction_by_lag"]),
                     hide_index=True, width="stretch")
        st.warning(b_data["interpretation"])

    with st.expander("View complete analysis (advanced JSON)"):
        st.code(
            json.dumps(report, indent=2, ensure_ascii=False, default=str),
            language="json",
        )
    st.download_button(
        "Download trajectory CSV",
        data=pd.DataFrame(trajectory, columns=list(system.state_variables)).to_csv(index=False).encode("utf-8"),
        file_name="dynamical_system_trajectory.csv",
        mime="text/csv",
    )
    st.download_button(
        "Download analysis JSON",
        data=json.dumps(report, indent=2, ensure_ascii=False).encode("utf-8"),
        file_name="dynamical_system_analysis.json",
        mime="application/json",
    )

st.divider()
st.caption(
    "Scientific interpretation: all outputs on this page are finite-data "
    "diagnostics. They do not mathematically certify dense orbits, ergodicity, "
    "weak/strong mixing, the K-property, or Bernoulli isomorphism. Use an "
    "appropriate invariant measure, observables, partitions, and convergence "
    "analysis before drawing system-level conclusions."
)
