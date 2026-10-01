"""Abstract solver interface."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

from ..result import CalibrationResult
from ..callbacks import ProgressCallback

if TYPE_CHECKING:
    from ..problem import CalibrationProblem


class ISolver(ABC):
    """Abstract calibration solver.

    All solvers accept a :class:`~sparsehydro.calibration.problem.CalibrationProblem`
    and return a :class:`~sparsehydro.calibration.result.CalibrationResult`.

    ``solve()`` accepts ``**kwargs`` that override constructor-level settings for
    that call only — the solver instance is not mutated.  This lets the same solver
    be reused for both quick exploratory runs and full production runs::

        solver = NSGAIISolver(pop_size=100, n_gen=200)
        quick  = solver.solve(problem, n_gen=5)    # fast sanity check
        full   = solver.solve(problem)             # original settings

    Minimal implementation::

        class MySolver(ISolver):
            def solve(self, problem: CalibrationProblem, **kwargs) -> CalibrationResult:
                x_best = ...          # your optimisation logic
                F_best = problem.evaluate(x_best).reshape(1, -1)
                return CalibrationResult(
                    history=[],
                    pareto_X=x_best.reshape(1, -1),
                    pareto_F=F_best,
                    param_names=problem.param_names,
                    objective_names=problem.objective_names,
                    minimize_flags=problem.minimize_flags,
                )
    """

    @staticmethod
    def _progress_callback(callback=None, verbose: bool = True) -> ProgressCallback:
        """Compose standard reporting with an optional user callback.

        :param callback: User callback or an existing progress callback.
        :type callback: Callable or ProgressCallback or None
        :param verbose: Whether the standard callback prints progress.
        :type verbose: bool
        :returns: Reset existing callback or a new standard wrapper.
        :rtype: ProgressCallback
        """
        if isinstance(callback, ProgressCallback):
            callback.reset()
            return callback
        return ProgressCallback(verbose=verbose, callback=callback)

    @abstractmethod
    def solve(self, problem: "CalibrationProblem", **kwargs) -> CalibrationResult:
        """Run the solver and return results.

        :param problem: Calibration problem wrapping model + data + objectives.
        :type problem: CalibrationProblem
        :param kwargs: Per-call overrides for solver settings (e.g. ``n_gen=10``).
            Each solver documents which keys are recognised.
        :returns: Calibration result with Pareto front and generation history.
        :rtype: CalibrationResult
        """
