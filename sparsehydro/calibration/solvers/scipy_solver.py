"""SciPy-backed single-objective calibration solver.

Requires the optional ``scipy`` dependency::

    pip install sparsehydro[rdii]

For multi-objective calibration problems, only one objective (selected by
:attr:`objective_index`) is optimised; the remaining objectives are evaluated
at the final solution and stored in the result for reference.

Two solver modes are supported:

* ``"differential_evolution"`` (default) — global stochastic optimiser; uses
  parameter bounds directly; recommended for non-convex problems.
* Any ``scipy.optimize.minimize`` method string (e.g. ``"L-BFGS-B"``) —
  gradient-based local optimiser; starts from the midpoint of each bound.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from .base import ISolver
from ..result import CalibrationResult, GenerationRecord

if TYPE_CHECKING:
    from ..problem import CalibrationProblem


try:
    from scipy.optimize import differential_evolution  # type: ignore[import]
    from scipy.optimize import minimize as scipy_minimize  # type: ignore[import]
    from scipy.optimize import NonlinearConstraint

    class ScipySolver(ISolver):
        """Single-objective SciPy calibration solver.

        :param method: ``"differential_evolution"`` (default) or any
            ``scipy.optimize.minimize`` method string (e.g. ``"L-BFGS-B"``).
        :type method: str
        :param objective_index: Zero-based index of the objective to optimise
            when the problem has multiple objectives.
        :type objective_index: int
        :param maxiter: Maximum number of iterations / generations.
        :type maxiter: int
        :param seed: Random seed (used by ``differential_evolution``).
        :type seed: int or None
        :param verbose: Print standard solver progress.
        :type verbose: bool
        :param callback: Optional progress callback invoked once per iteration.
        :type callback: Callable or None
        :param native_constraints: Use SciPy's feasibility-first differential evolution.
            By default this mode stops after 200 generations without a 0.001
            improvement in the best feasible score, starting at generation 299.
        :param kwargs: Additional keyword arguments forwarded to the underlying
            SciPy function.
        :type kwargs: Any
        """

        def __init__(
            self,
            method: str = "differential_evolution",
            objective_index: int = 0,
            maxiter: int = 1000,
            seed: int | None = 42,
            verbose: bool = True,
            callback=None,
            native_constraints: bool = False,
            **kwargs,
        ) -> None:
            self.method = method
            self.objective_index = objective_index
            self.maxiter = maxiter
            self.seed = seed
            self.verbose = verbose
            self.callback = callback
            self.native_constraints = native_constraints
            self._kwargs = kwargs

        def solve(self, problem: "CalibrationProblem", **kwargs) -> CalibrationResult:
            """Run the SciPy solver and return a
            :class:`~sparsehydro.calibration.result.CalibrationResult`.

            The Pareto "front" contains exactly one solution — the optimum
            found for the selected objective.

            :param problem: Calibration problem wrapping model + data + objectives.
            :type problem: CalibrationProblem
            :param kwargs: Per-call overrides: ``method``, ``objective_index``,
            :type kwargs: dict
                ``maxiter``, ``seed``, ``verbose``, ``callback``.
            :returns: Result with the single best solution.
            :rtype: CalibrationResult
            """
            method          = kwargs.get("method",          self.method)
            obj_idx         = kwargs.get("objective_index", self.objective_index)
            maxiter         = kwargs.get("maxiter",         self.maxiter)
            seed            = kwargs.get("seed",            self.seed)
            verbose         = kwargs.get("verbose",         self.verbose)
            callback        = kwargs.get("callback",        self.callback)

            worker = problem.make_copy()
            xl, xu = problem.bounds
            history: list[GenerationRecord] = []
            iteration = 0
            n_evals = 0
            progress = self._progress_callback(callback, verbose)
            native = method == "differential_evolution" and self.native_constraints
            penalty = 0.0 if native else 1e6

            def scalar_fn(x: np.ndarray) -> float:
                """Evaluate the single objective for a SciPy parameter vector.

                :param x: Current physical parameter vector.
                :type x: numpy.ndarray
                :returns: Single objective in minimization form.
                :rtype: float
                """
                nonlocal n_evals
                n_evals += 1
                return float(worker.evaluate(x, penalty_weight=penalty)[obj_idx])

            def _callback(xk, *args):
                """Record a SciPy iteration and honor a graceful stop request.

                :param xk: Current parameter vector supplied by SciPy.
                :type xk: numpy.ndarray
                :param args: Additional SciPy callback arguments (unused).
                :type args: tuple
                :returns: Whether graceful termination was requested.
                :rtype: bool
                """
                nonlocal iteration
                iteration += 1
                x = np.asarray(getattr(xk, "x", xk), dtype=float)
                F = worker.evaluate(x, penalty_weight=penalty).reshape(1, -1)
                history.append(GenerationRecord(iteration, x.reshape(1, -1), F, 1))
                progress({
                    "generation": iteration,
                    "n_evals": n_evals,
                    "n_pareto": 1,
                    "pareto_F": F,
                    "objective_names": problem.objective_names,
                    "minimize_flags": problem.minimize_flags,
                    "completed": iteration,
                    "total": maxiter,
                })
                return progress.stop_requested

            if method == "differential_evolution":
                bounds = list(zip(xl.tolist(), xu.tolist()))
                options = dict(self._kwargs)
                de_callback = _callback
                if native:
                    names = worker.param_names

                    def residuals(x):
                        for name, value in zip(names, x):
                            worker._model.apply_flat_parameter(name, float(value))
                        return np.asarray(worker._model.inequality_constraints(), dtype=float)

                    if worker.n_ieq_constr:
                        options["constraints"] = NonlinearConstraint(residuals, -np.inf, 0)
                    options.setdefault("tol", 0)
                    options.setdefault("atol", -1)
                    options.setdefault("polish", False)
                    best, last_improvement = np.inf, 0

                    def de_callback(intermediate_result):
                        nonlocal best, last_improvement
                        generation = intermediate_result.nit
                        score = intermediate_result.fun
                        x = intermediate_result.x.reshape(1, -1)
                        F = np.full((1, problem.n_objectives), np.inf)
                        if np.isfinite(score) and problem.n_objectives > 1:
                            F = worker.evaluate(x[0], penalty_weight=0).reshape(1, -1)
                        F[0, obj_idx] = score
                        history.append(GenerationRecord(generation, x, F, 1))
                        candidates = (generation + 1) * len(intermediate_result.population)
                        if score <= best - 0.001 and np.isfinite(score):
                            best, last_improvement = score, generation
                        progress({
                            "generation": generation, "n_evals": candidates, "n_pareto": 1,
                            "pareto_F": F, "objective_names": problem.objective_names,
                            "minimize_flags": problem.minimize_flags, "completed": generation,
                            "total": maxiter,
                        })
                        return progress.stop_requested or (
                            np.isfinite(score) and generation >= 299
                            and generation - last_improvement >= 200
                        )

                res = differential_evolution(
                    scalar_fn,
                    bounds=bounds,
                    maxiter=maxiter,
                    seed=seed,
                    callback=de_callback,
                    **options,
                )
                if native:
                    if not np.isfinite(res.fun):
                        raise RuntimeError("Differential evolution did not find a feasible fit")
                    n_evals = (res.nit + 1) * len(res.population)
                best_x = res.x

            else:
                from scipy.optimize import Bounds  # type: ignore[import]

                x0 = (xl + xu) / 2.0
                res = scipy_minimize(
                    scalar_fn,
                    x0,
                    method=method,
                    bounds=Bounds(lb=xl, ub=xu),
                    callback=_callback,
                    options={"maxiter": maxiter},
                    **self._kwargs,
                )
                best_x = res.x

            pareto_F = worker.evaluate(best_x, penalty_weight=penalty).reshape(1, -1)
            return CalibrationResult(
                history=history,
                pareto_X=best_x.reshape(1, -1),
                pareto_F=pareto_F,
                param_names=problem.param_names,
                objective_names=problem.objective_names,
                minimize_flags=problem.minimize_flags,
                n_evaluations=n_evals,
            )

except ImportError:

    class ScipySolver:  # type: ignore[no-redef]
        """Placeholder — requires ``scipy``.

        Install with::

            pip install sparsehydro[rdii]
        """

        def __init__(self, *args, **kwargs) -> None:
            raise ImportError(
                "scipy is required for ScipySolver. "
                "Install with: pip install sparsehydro[rdii]"
            )

        def solve(self, problem) -> None:  # type: ignore[misc]
            raise ImportError(
                "scipy is required for ScipySolver. "
                "Install with: pip install sparsehydro[rdii]"
            )
