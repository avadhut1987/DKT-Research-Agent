"""General-purpose dynamical-systems analysis primitives.

This package is deliberately independent of the DKT implementation.  It
provides a safe declarative equation interface and finite-data diagnostics
that can be reused by system-specific adapters.
"""

from .model import DynamicalSystem, SystemDefinitionError, generate_trajectory
from .diagnostics import analyze_trajectory, analyze_trajectory_ensemble

__all__ = [
    "DynamicalSystem",
    "SystemDefinitionError",
    "generate_trajectory",
    "analyze_trajectory",
    "analyze_trajectory_ensemble",
]
