"""Explicitly registered, trusted adapters for general dynamical systems.

Only adapters defined by the application or imported by trusted project code are
executable. User-provided equations and source files are never evaluated.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping
import re
from typing import Any

import numpy as np

Adapter = Callable[[np.ndarray, Mapping[str, Any], int], np.ndarray]
_ADAPTERS: dict[str, Adapter] = {}


def register_system_adapter(identifier: str, adapter: Adapter, *, replace: bool = False) -> None:
    if not isinstance(identifier, str) or not re.fullmatch(r"[a-z][a-z0-9_.-]{1,79}", identifier):
        raise ValueError("Adapter identifiers must be 2–80 lowercase letters, digits, dots, underscores or hyphens.")
    if not callable(adapter):
        raise TypeError("adapter must be callable.")
    if identifier in _ADAPTERS and not replace:
        raise ValueError(f"Adapter {identifier!r} is already registered.")
    _ADAPTERS[identifier] = adapter


def list_system_adapters() -> dict[str, str]:
    return {
        "standard_map": "Chirikov standard map on the 2-torus",
        "arnold_cat_map": "Arnold cat map on the 2-torus",
        "logistic_map": "One-dimensional logistic map",
        "tent_map": "One-dimensional tent map",
        "circle_map": "One-dimensional circle map",
        "harmonic_oscillator": "Continuous-time harmonic oscillator (RK4)",
        "lorenz_flow": "Lorenz continuous-time flow (RK4)",
        "rossler_flow": "Rössler continuous-time flow (RK4)",
        "duffing_oscillator": "Driven Duffing oscillator (RK4)",
    }


def simulate_registered_system(
    identifier: str,
    initial_state: list[float] | np.ndarray,
    parameters: Mapping[str, Any] | None = None,
    *,
    nsteps: int = 1000,
) -> dict[str, Any]:
    if identifier not in _ADAPTERS:
        raise ValueError(
            f"No trusted adapter is registered as {identifier!r}. "
            f"Available adapters: {', '.join(sorted(_ADAPTERS))}."
        )
    if isinstance(nsteps, bool) or not isinstance(nsteps, int) or not 1 <= nsteps <= 2_000_000:
        raise ValueError("nsteps must be an integer between 1 and 2,000,000.")
    state = np.asarray(initial_state, dtype=float)
    if state.ndim != 1 or state.size < 1 or not np.all(np.isfinite(state)):
        raise ValueError("initial_state must be a finite one-dimensional vector.")
    params = dict(parameters or {})
    for key, value in params.items():
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value):
            raise ValueError(f"Parameter {key!r} must be a finite real number.")
    trajectory = np.asarray(_ADAPTERS[identifier](state.copy(), params, nsteps), dtype=float)
    if trajectory.shape != (nsteps + 1, state.size):
        raise RuntimeError(
            f"Adapter {identifier!r} returned shape {trajectory.shape}; "
            f"expected {(nsteps + 1, state.size)}."
        )
    if not np.all(np.isfinite(trajectory)):
        raise RuntimeError(f"Adapter {identifier!r} returned non-finite state values.")
    if not np.allclose(trajectory[0], state, rtol=0, atol=1e-12):
        raise RuntimeError(f"Adapter {identifier!r} did not preserve the supplied initial state at sample zero.")
    return {
        "status": "success",
        "adapter": identifier,
        "nsteps": nsteps,
        "state_dimension": int(state.size),
        "initial_state": state.tolist(),
        "final_state": trajectory[-1].tolist(),
        "parameters": params,
        "trajectory": trajectory,
    }


def _standard_map(initial: np.ndarray, parameters: Mapping[str, Any], nsteps: int) -> np.ndarray:
    if initial.size != 2:
        raise ValueError("The standard map requires initial_state=[q0, p0].")
    strength = float(parameters.get("K", 1.0))
    q, p = float(initial[0]), float(initial[1])
    out = np.empty((nsteps + 1, 2), dtype=float)
    out[0] = initial
    for n in range(nsteps):
        p = (p + strength * np.sin(q)) % (2 * np.pi)
        q = (q + p) % (2 * np.pi)
        out[n + 1] = (q, p)
    return out


def _arnold_cat_map(initial: np.ndarray, parameters: Mapping[str, Any], nsteps: int) -> np.ndarray:
    del parameters
    if initial.size != 2:
        raise ValueError("The Arnold cat map requires initial_state=[x0, y0].")
    if np.any(initial < 0.0) or np.any(initial >= 1.0):
        raise ValueError("The Arnold cat map requires 0 <= x0,y0 < 1.")
    x, y = float(initial[0]), float(initial[1])
    out = np.empty((nsteps + 1, 2), dtype=float)
    out[0] = initial
    for n in range(nsteps):
        x, y = (2 * x + y) % 1.0, (x + y) % 1.0
        out[n + 1] = (x, y)
    return out


def _logistic_map(initial: np.ndarray, parameters: Mapping[str, Any], nsteps: int) -> np.ndarray:
    if initial.size != 1:
        raise ValueError("The logistic map requires initial_state=[x0].")
    r = float(parameters.get("r", 4.0))
    if not 0.0 <= r <= 4.0 or not 0.0 <= initial[0] <= 1.0:
        raise ValueError("The logistic map requires 0 <= r <= 4 and 0 <= x0 <= 1.")
    out = np.empty((nsteps + 1, 1), dtype=float)
    out[0, 0] = initial[0]
    for n in range(nsteps):
        out[n + 1, 0] = r * out[n, 0] * (1.0 - out[n, 0])
    return out


def _tent_map(initial: np.ndarray, parameters: Mapping[str, Any], nsteps: int) -> np.ndarray:
    if initial.size != 1:
        raise ValueError("The tent map requires initial_state=[x0].")
    mu = float(parameters.get("mu", 2.0))
    if not 0.0 <= mu <= 2.0 or not 0.0 <= initial[0] <= 1.0:
        raise ValueError("The tent map requires 0 <= mu <= 2 and 0 <= x0 <= 1.")
    out = np.empty((nsteps + 1, 1), dtype=float)
    out[0, 0] = initial[0]
    for n in range(nsteps):
        x = out[n, 0]
        out[n + 1, 0] = mu * min(x, 1.0 - x)
    return out


def _circle_map(initial: np.ndarray, parameters: Mapping[str, Any], nsteps: int) -> np.ndarray:
    if initial.size != 1:
        raise ValueError("The circle map requires initial_state=[x0].")
    omega = float(parameters.get("omega", 0.5))
    strength = float(parameters.get("K", 0.2))
    if not 0.0 <= initial[0] < 1.0:
        raise ValueError("The circle map requires 0 <= x0 < 1.")
    out = np.empty((nsteps + 1, 1), dtype=float)
    out[0, 0] = initial[0]
    for n in range(nsteps):
        x = out[n, 0]
        out[n + 1, 0] = (x + omega - strength * np.sin(2 * np.pi * x) / (2 * np.pi)) % 1.0
    return out


register_system_adapter("standard_map", _standard_map)
register_system_adapter("arnold_cat_map", _arnold_cat_map)
register_system_adapter("logistic_map", _logistic_map)
register_system_adapter("tent_map", _tent_map)
register_system_adapter("circle_map", _circle_map)


def _rk4_integrate(
    initial: np.ndarray,
    parameters: Mapping[str, Any],
    nsteps: int,
    vector_field: Callable[[float, np.ndarray, Mapping[str, Any]], np.ndarray],
) -> np.ndarray:
    dt = float(parameters.get("dt", 0.01))
    if not np.isfinite(dt) or dt <= 0:
        raise ValueError("ODE adapter parameter dt must be finite and positive.")
    out = np.empty((nsteps + 1, initial.size), dtype=float)
    out[0] = initial
    for index in range(nsteps):
        t = index * dt
        y = out[index]
        k1 = vector_field(t, y, parameters)
        k2 = vector_field(t + dt / 2, y + dt * k1 / 2, parameters)
        k3 = vector_field(t + dt / 2, y + dt * k2 / 2, parameters)
        k4 = vector_field(t + dt, y + dt * k3, parameters)
        out[index + 1] = y + dt * (k1 + 2*k2 + 2*k3 + k4) / 6
    return out


def _harmonic_field(t: float, y: np.ndarray, p: Mapping[str, Any]) -> np.ndarray:
    del t
    if y.size != 2:
        raise ValueError("The harmonic oscillator requires initial_state=[x0, v0].")
    omega = float(p.get("omega", 1.0))
    return np.array([y[1], -(omega ** 2) * y[0]])


def _lorenz_field(t: float, y: np.ndarray, p: Mapping[str, Any]) -> np.ndarray:
    del t
    if y.size != 3:
        raise ValueError("The Lorenz flow requires initial_state=[x0, y0, z0].")
    sigma, rho, beta = float(p.get("sigma", 10.0)), float(p.get("rho", 28.0)), float(p.get("beta", 8/3))
    x, yy, z = y
    return np.array([sigma * (yy - x), x * (rho - z) - yy, x * yy - beta * z])


def _rossler_field(t: float, y: np.ndarray, p: Mapping[str, Any]) -> np.ndarray:
    del t
    if y.size != 3:
        raise ValueError("The Rössler flow requires initial_state=[x0, y0, z0].")
    a, b, c = float(p.get("a", 0.2)), float(p.get("b", 0.2)), float(p.get("c", 5.7))
    x, yy, z = y
    return np.array([-yy - z, x + a * yy, b + z * (x - c)])


def _duffing_field(t: float, y: np.ndarray, p: Mapping[str, Any]) -> np.ndarray:
    if y.size != 2:
        raise ValueError("The Duffing oscillator requires initial_state=[x0, v0].")
    delta = float(p.get("delta", 0.2))
    alpha = float(p.get("alpha", -1.0))
    beta = float(p.get("beta", 1.0))
    gamma = float(p.get("gamma", 0.3))
    omega = float(p.get("omega", 1.2))
    x, velocity = y
    acceleration = -delta * velocity - alpha * x - beta * x**3 + gamma * np.cos(omega * t)
    return np.array([velocity, acceleration])


register_system_adapter(
    "harmonic_oscillator",
    lambda initial, parameters, steps: _rk4_integrate(initial, parameters, steps, _harmonic_field),
)
register_system_adapter(
    "lorenz_flow",
    lambda initial, parameters, steps: _rk4_integrate(initial, parameters, steps, _lorenz_field),
)
register_system_adapter(
    "rossler_flow",
    lambda initial, parameters, steps: _rk4_integrate(initial, parameters, steps, _rossler_field),
)
register_system_adapter(
    "duffing_oscillator",
    lambda initial, parameters, steps: _rk4_integrate(initial, parameters, steps, _duffing_field),
)
