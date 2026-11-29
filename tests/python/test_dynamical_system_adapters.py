"""Trusted built-in adapter tests."""
import numpy as np
import pytest

from dkt_agent.dynamical_system_adapters import (
    list_system_adapters,
    simulate_registered_system,
)


def test_standard_map_adapter_matches_one_step_definition():
    result = simulate_registered_system(
        "standard_map", [0.2, 0.3], {"K": 1.1}, nsteps=1
    )
    expected_p = (0.3 + 1.1 * np.sin(0.2)) % (2 * np.pi)
    expected_q = (0.2 + expected_p) % (2 * np.pi)
    assert result["status"] == "success"
    assert np.allclose(result["trajectory"][1], [expected_q, expected_p])


def test_logistic_map_adapter_and_builtin_catalog():
    result = simulate_registered_system("logistic_map", [0.2], {"r": 4.0}, nsteps=2)
    assert np.allclose(result["trajectory"][:, 0], [0.2, 0.64, 0.9216])
    assert "arnold_cat_map" in list_system_adapters()


def test_adapter_rejects_bad_initial_state_and_unknown_adapter():
    with pytest.raises(ValueError):
        simulate_registered_system("logistic_map", [1.2], {"r": 4.0}, nsteps=5)
    with pytest.raises(ValueError):
        simulate_registered_system("not_registered", [0.2], {}, nsteps=5)


def test_harmonic_oscillator_rk4_adapter_tracks_analytic_solution():
    result = simulate_registered_system(
        "harmonic_oscillator", [1.0, 0.0],
        {"omega": 1.0, "dt": 0.01}, nsteps=100,
    )
    assert np.allclose(result["trajectory"][-1], [np.cos(1.0), -np.sin(1.0)], atol=1e-8)
    assert result["state_dimension"] == 2


def test_lorenz_flow_adapter_returns_finite_state_history():
    result = simulate_registered_system(
        "lorenz_flow", [1.0, 1.0, 1.0],
        {"sigma": 10.0, "rho": 28.0, "beta": 8/3, "dt": 0.001},
        nsteps=100,
    )
    assert result["trajectory"].shape == (101, 3)
    assert np.isfinite(result["trajectory"]).all()
