"""Declarative discrete maps and continuous-time ODE systems."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, Mapping

import numpy as np
from scipy.integrate import solve_ivp

from .expressions import ExpressionError, compile_expression


class SystemDefinitionError(ValueError):
    """Invalid or unsupported dynamical-system specification."""


@dataclass(frozen=True)
class DynamicalSystem:
    """A user-defined map or ODE vector field expressed component-wise.

    For a map, equations define x_{n+1}, y_{n+1}, ... in terms of the current
    state and parameters.  For a flow, equations define dx/dt, dy/dt, ...
    State variable names must be valid Python identifiers.
    """

    name: str
    kind: Literal["map", "flow"]
    state_variables: tuple[str, ...]
    equations: tuple[str, ...]
    parameters: Mapping[str, float] = field(default_factory=dict)
    description: str = ""
    state_space_note: str = ""
    topology_note: str = ""
    invariant_measure_note: str = ""
    source: str = "user-defined equations"
    source_url: str = ""

    def __post_init__(self):
        if not self.name.strip():
            raise SystemDefinitionError("System name is required.")
        if self.kind not in ("map", "flow"):
            raise SystemDefinitionError("System kind must be 'map' or 'flow'.")
        if not self.state_variables or len(self.state_variables) != len(self.equations):
            raise SystemDefinitionError(
                "Provide exactly one evolution equation per state variable."
            )
        if len(set(self.state_variables)) != len(self.state_variables):
            raise SystemDefinitionError("State variable names must be unique.")
        for variable in self.state_variables:
            if not variable.isidentifier() or variable in {"pi", "e", "t"}:
                raise SystemDefinitionError(f"Invalid state variable name: {variable}")
        for key, value in self.parameters.items():
            if not key.isidentifier() or key in self.state_variables or key == "t":
                raise SystemDefinitionError(f"Invalid parameter name: {key}")
            if not np.isfinite(float(value)):
                raise SystemDefinitionError(f"Parameter {key} must be finite.")
        allowed = set(self.state_variables) | set(self.parameters) | {"t"}
        try:
            evaluators = tuple(compile_expression(eq, allowed) for eq in self.equations)
        except ExpressionError as exc:
            raise SystemDefinitionError(str(exc)) from exc
        object.__setattr__(self, "_evaluators", evaluators)

    @property
    def dimension(self) -> int:
        return len(self.state_variables)

    def vector_field_or_map(self, state: np.ndarray, time: float = 0.0) -> np.ndarray:
        state = np.asarray(state, dtype=float)
        if state.shape[-1] != self.dimension:
            raise SystemDefinitionError(
                f"Expected state dimension {self.dimension}, received {state.shape[-1]}."
            )
        values: dict[str, Any] = {
            name: state[..., index] for index, name in enumerate(self.state_variables)
        }
        values.update({key: float(value) for key, value in self.parameters.items()})
        values["t"] = float(time)
        output = [function(values) for function in self._evaluators]
        return np.stack(np.broadcast_arrays(*output), axis=-1)


def generate_trajectory(
    system: DynamicalSystem,
    initial_state: list[float] | tuple[float, ...] | np.ndarray,
    steps: int,
    *,
    dt: float = 0.01,
    rtol: float = 1e-9,
    atol: float = 1e-11,
) -> np.ndarray:
    """Generate a trajectory with shape (samples, dimension).

    A map returns steps+1 states.  A flow returns steps+1 equally spaced
    samples over [0, steps*dt] using SciPy's adaptive integrator.
    """
    initial = np.asarray(initial_state, dtype=float)
    if initial.shape != (system.dimension,) or not np.all(np.isfinite(initial)):
        raise SystemDefinitionError(
            f"Initial state must contain {system.dimension} finite numbers."
        )
    if isinstance(steps, bool) or not isinstance(steps, int) or steps < 1:
        raise SystemDefinitionError("steps must be a positive integer.")
    if system.kind == "map":
        trajectory = np.empty((steps + 1, system.dimension), dtype=float)
        trajectory[0] = initial
        for index in range(steps):
            trajectory[index + 1] = system.vector_field_or_map(trajectory[index], time=float(index))
        return trajectory

    if not np.isfinite(dt) or dt <= 0:
        raise SystemDefinitionError("dt must be positive and finite.")
    times = np.linspace(0.0, steps * dt, steps + 1)

    def rhs(_time, state):
        return system.vector_field_or_map(state, time=float(_time))

    result = solve_ivp(
        rhs, (times[0], times[-1]), initial, t_eval=times,
        rtol=rtol, atol=atol, method="DOP853",
    )
    if not result.success or result.y.shape[1] != len(times):
        raise RuntimeError(f"ODE integration failed: {result.message}")
    trajectory = result.y.T
    if not np.all(np.isfinite(trajectory)):
        raise RuntimeError("ODE integration produced non-finite states.")
    return trajectory
