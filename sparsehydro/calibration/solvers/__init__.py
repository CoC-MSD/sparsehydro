"""sparsehydro.calibration.solvers — solver abstractions and implementations."""

from .base import ISolver
from .pymoo import NSGAIISolver, PymooSolver
from .platypus_solver import ParticleSwarmSolver, PlatypusSolver
from .scipy_solver import ScipySolver

__all__ = ["ISolver", "NSGAIISolver", "PymooSolver", "ParticleSwarmSolver", "PlatypusSolver",
           "ScipySolver", "AdamSolver", "SWMMTorchSolver"]


def __getattr__(name):
    """Load the optional Adam solver on demand.

    :param name: Name of the requested export or parameter.
    :type name: str
    :returns: The lazily imported Adam solver class.
    :rtype: type
    """
    if name == "AdamSolver":
        from .adam import AdamSolver
        return AdamSolver
    if name == "SWMMTorchSolver":
        from .swmm_torch import SWMMTorchSolver
        return SWMMTorchSolver
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
