"""Tests for model-agnostic dynamical-system specifications and diagnostics."""
import numpy as np
import pytest

from dkt_agent.dynamical_systems import (
    DynamicalSystemSpec,
    assess_test_applicability,
    dense_exploration_diagnostic,
    parse_json_object,
    hierarchy_relationships,
)


def test_specification_validates_and_round_trips():
    spec = DynamicalSystemSpec.from_mapping({
        "name": "Standard map",
        "kind": "discrete_map",
        "state_variables": ["q", "p"],
        "equations": ["p[n+1] = p[n] + K sin(q[n])", "q[n+1] = q[n] + p[n+1]"],
        "parameters": {"K": 1.2},
        "state_bounds": [[0, 6.283185307179586], [0, 6.283185307179586]],
        "periodic_axes": [0, 1],
        "invariant_measure": "Lebesgue area measure",
    })
    assert spec.name == "Standard map"
    assert DynamicalSystemSpec.from_mapping(spec.to_dict()) == spec


def test_invalid_specification_is_rejected():
    with pytest.raises(ValueError):
        DynamicalSystemSpec.from_mapping({"name": "bad", "kind": "unknown", "state_variables": ["x"]})
    with pytest.raises(ValueError):
        parse_json_object("[1, 2]", field_name="parameters")


def test_dense_exploration_returns_resolution_qualified_coverage():
    t = np.linspace(0, 2 * np.pi, 200, endpoint=False)
    points = np.column_stack((np.cos(t), np.sin(t)))
    result = dense_exploration_diagnostic(points, [[-1, 1], [-1, 1]], bins=12)
    assert 0 < result["coverage_fraction"] < 1
    assert result["diagnostic"] == "finite_resolution_dense_exploration"
    assert len(result["coverage_curve"]) >= 2
    assert "not a proof" in result["interpretation"]


def test_periodic_coordinates_are_wrapped_and_nonperiodic_outliers_rejected():
    result = dense_exploration_diagnostic([[0.0, 0.5], [7.0, 0.6]], [[0, 2*np.pi], [0, 1]], periodic_axes=[0], bins=8)
    assert result["n_samples"] == 2
    with pytest.raises(ValueError):
        dense_exploration_diagnostic([[0.0], [2.0]], [[0, 1]], bins=8)


def test_hierarchy_readiness_does_not_claim_all_tests_are_available():
    spec = DynamicalSystemSpec.from_mapping({
        "name": "Map", "kind": "discrete_map", "state_variables": ["x"],
    })
    status = assess_test_applicability(spec)
    assert status["dense_exploration"]["status"] == "needs_state_space_bounds"
    assert status["weak_mixing"]["status"] == "needs_invariant_measure"
    assert set(status) == {
        "birkhoff_ergodicity", "dense_exploration", "weak_mixing",
        "strong_mixing", "k_system", "bernoulli",
    }


def test_dense_exploration_is_not_part_of_measure_theoretic_implication_chain():
    rel = hierarchy_relationships()
    assert "not an implication" in rel["dense_exploration"]


def test_symbolic_diagnostics_report_finite_entropy_and_dependence_screens():
    from dkt_agent.dynamical_systems import symbolic_hierarchy_diagnostic

    rng = np.random.default_rng(2026)
    symbols = rng.integers(0, 4, size=4096, dtype=np.int64)
    result = symbolic_hierarchy_diagnostic(symbols, max_block_length=4, max_lag=8)
    assert result["alphabet_size_observed"] == 4
    assert len(result["block_entropies"]) == 4
    assert len(result["lagged_mutual_information"]) == 8
    assert result["k_system_screen"]["status"] == "positive_entropy_estimate"
    assert result["bernoulli_screen"]["status"] == "finite_independence_diagnostics_computed"
    assert "cannot prove" in result["bernoulli_screen"]["interpretation"]


def test_symbolization_respects_periodic_axes():
    from dkt_agent.dynamical_systems import symbolize_trajectory

    points = np.array([[0.1, 0.2], [6.4, 0.3], [1.1, 0.4], [2.1, 0.5]])
    symbols = symbolize_trajectory(
        points, [[0, 2*np.pi], [0, 1]], bins_per_dimension=3,
        periodic_axes=[0],
    )
    assert symbols.shape == (4,)
    assert symbols.dtype.kind in "iu"
