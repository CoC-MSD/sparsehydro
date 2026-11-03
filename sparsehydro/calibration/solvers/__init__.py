"""sparsehydro.calibration.solvers — solver abstractions and implementations."""

from .base import ISolver
from .nsga2 import NSGAIISolver
from .platypus_solver import ParticleSwarmSolver, PlatypusSolver
from .scipy_solver import ScipySolver

__all__ = ["ISolver", "NSGAIISolver", "ParticleSwarmSolver", "PlatypusSolver", "ScipySolver", "AdamSolver"]


def __getattr__(name):
    if name == "AdamSolver":
        from .adam import AdamSolver
        return AdamSolver
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
