import numpy as np
import pytest

from dkt_agent.dynamics import (
    DynamicalSystem,
    SystemDefinitionError,
    analyze_trajectory,
    analyze_trajectory_ensemble,
    generate_trajectory,
)


def test_standard_map_declarative_trajectory_is_finite():
    system = DynamicalSystem(
        name="Standard map",
        kind="map",
        state_variables=("theta", "p"),
        equations=("(theta + p + K*sin(theta)) % (2*pi)", "p + K*sin(theta)"),
        parameters={"K": 0.9},
    )
    trajectory = generate_trajectory(system, [0.1, 0.2], 100)
    assert trajectory.shape == (101, 2)
    assert np.all(np.isfinite(trajectory))


def test_logistic_map_and_dense_exploration_report():
    system = DynamicalSystem(
        name="Logistic map",
        kind="map",
        state_variables=("x",),
        equations=("r*x*(1-x)",),
        parameters={"r": 4.0},
    )
    trajectory = generate_trajectory(system, [0.2], 1000)
    report = analyze_trajectory(trajectory, bins=20, bounds=[(0, 1)])
    assert report["sample_count"] == 1001
    assert 0 <= report["dense_exploration"]["coverage_fraction"] <= 1
    assert report["scientific_status"] == "NUMERICAL_DIAGNOSTICS_ONLY"
    assert "does not prove" in report["dense_exploration"]["interpretation"]


def test_lorenz_flow_uses_ode_integrator():
    system = DynamicalSystem(
        name="Lorenz system",
        kind="flow",
        state_variables=("x", "y", "z"),
        equations=("sigma*(y-x)", "x*(rho-z)-y", "x*y-beta*z"),
        parameters={"sigma": 10.0, "rho": 28.0, "beta": 8 / 3},
    )
    trajectory = generate_trajectory(system, [1.0, 1.0, 1.0], 100, dt=0.01)
    assert trajectory.shape == (101, 3)
    assert np.all(np.isfinite(trajectory))


def test_arbitrary_python_syntax_is_rejected():
    with pytest.raises(SystemDefinitionError):
        DynamicalSystem(
            name="Unsafe",
            kind="map",
            state_variables=("x",),
            equations=("__import__('os').system('echo unsafe')",),
        )


def test_unknown_symbols_are_rejected():
    with pytest.raises(SystemDefinitionError):
        DynamicalSystem(
            name="Unknown symbol",
            kind="map",
            state_variables=("x",),
            equations=("x + missing",),
        )


def test_bad_initial_dimension_is_rejected():
    system = DynamicalSystem(
        name="Identity",
        kind="map",
        state_variables=("x", "y"),
        equations=("x", "y"),
    )
    with pytest.raises(SystemDefinitionError):
        generate_trajectory(system, [1.0], 10)



def test_birkhoff_ensemble_keeps_initial_conditions_separate():
    system = DynamicalSystem(
        name="Contracting map",
        kind="map",
        state_variables=("x",),
        equations=("0.5*x",),
    )
    paths = np.stack([
        generate_trajectory(system, [1.0], 100),
        generate_trajectory(system, [-1.0], 100),
    ])
    report = analyze_trajectory_ensemble(paths, bins=10, bounds=[(-1, 1)])
    assert report["initial_condition_count"] == 2
    assert report["birkhoff_ensemble_diagnostics"]["x1"][
        "standard_deviation_across_initial_conditions"
    ] > 0
    assert report["scientific_status"] == "NUMERICAL_DIAGNOSTICS_ONLY"



def test_langchain_dynamics_tool_saves_json_csv_and_reference_comparison(tmp_path, monkeypatch):
    import json
    import dkt_agent.general_dynamics_tools as tool_module

    monkeypatch.setattr(tool_module, "RESULTS_DIR", tmp_path)
    result_text = tool_module.analyze_user_defined_dynamics.invoke({
        "system_name": "Test logistic map",
        "system_kind": "map",
        "state_variables_json": '["x"]',
        "equations_json": '["r*x*(1-x)"]',
        "parameters_json": '{"r": 3.7}',
        "initial_state_json": "[[0.2], [0.3]]",
        "steps": 100,
        "dt": 0.01,
        "max_lag": 10,
        "bins": 10,
        "bounds_json": "[[0, 1]]",
        "state_space_note": "unit interval",
        "topology_note": "interval",
        "invariant_measure_note": "user-supplied reference",
        "reference_averages_json": '{"x": 0.5}',
        "source_url": "",
    })
    result = json.loads(result_text)
    assert result["status"] == "success"
    assert result["system"]["initial_condition_count"] == 2
    assert result["diagnostics"]["birkhoff_reference_comparison"]["x"]["reference_average"] == 0.5
    from pathlib import Path
    assert Path(result["artifacts"]["trajectory_csv"]).exists()
    assert Path(result["artifacts"]["analysis_json"]).exists()



def test_fixed_point_trajectory_has_nonzero_finite_partition_coverage():
    system = DynamicalSystem(
        name="Fixed point",
        kind="map",
        state_variables=("x",),
        equations=("x",),
    )
    trajectory = generate_trajectory(system, [1.0], 20)
    report = analyze_trajectory(trajectory, bins=10)
    assert report["dense_exploration"]["occupied_partition_cells"] == 1
    assert report["dense_exploration"]["coverage_fraction"] == 0.1



def test_equation_parser_rejects_oversized_expressions():
    with pytest.raises(SystemDefinitionError):
        DynamicalSystem(
            name="Oversized expression",
            kind="map",
            state_variables=("x",),
            equations=("x + " + "1+" * 300 + "1",),
        )


def test_large_power_expression_fails_as_a_bounded_numeric_error():
    system = DynamicalSystem(
        name="Large power",
        kind="map",
        state_variables=("x",),
        equations=("10**10000",),
    )
    with pytest.raises(ValueError):
        generate_trajectory(system, [0.0], 3)



def test_explicit_time_dependence_for_maps_and_ode_flows():
    discrete = DynamicalSystem(
        name="Time-dependent map",
        kind="map",
        state_variables=("x",),
        equations=("x + t",),
    )
    map_path = generate_trajectory(discrete, [0.0], 3)
    assert np.allclose(map_path[:, 0], [0.0, 0.0, 1.0, 3.0])

    flow = DynamicalSystem(
        name="Time-dependent ODE",
        kind="flow",
        state_variables=("x",),
        equations=("t",),
    )
    flow_path = generate_trajectory(flow, [0.0], 100, dt=0.01)
    assert flow_path[-1, 0] == pytest.approx(0.5, rel=1e-7, abs=1e-8)


def test_all_reviewed_example_templates_generate_finite_trajectories():
    from dkt_agent.dynamics.examples import SYSTEM_EXAMPLES

    for label, example in SYSTEM_EXAMPLES.items():
        variables = tuple(
            item.strip() for item in example["state_variables"].split(",")
        )
        equations = tuple(
            line.strip() for line in example["equations"].splitlines()
        )
        initial = [
            float(item.strip())
            for item in example["initial_state"].split(",")
        ]
        system = DynamicalSystem(
            name=example["name"],
            kind=example["kind"],
            state_variables=variables,
            equations=equations,
            parameters=example["parameters"],
        )
        trajectory = generate_trajectory(
            system, initial, 12, dt=example["dt"]
        )
        assert trajectory.shape == (13, len(variables)), label
        assert np.isfinite(trajectory).all(), label


def test_tent_map_template_matches_standard_tent_map_definition():
    from dkt_agent.dynamics.examples import SYSTEM_EXAMPLES

    example = SYSTEM_EXAMPLES["Tent map"]
    system = DynamicalSystem(
        name=example["name"],
        kind=example["kind"],
        state_variables=("x",),
        equations=tuple(example["equations"].splitlines()),
        parameters=example["parameters"],
    )
    trajectory = generate_trajectory(system, [0.23], 2)
    assert np.allclose(trajectory[:, 0], [0.23, 0.46, 0.92])
