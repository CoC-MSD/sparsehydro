"""Native constrained calibration with pymoo.

Requires the optional ``pymoo`` dependency::

    pip install sparsehydro[rdii]

The adapter passes minimization objectives and inequality residuals separately.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from typing import TYPE_CHECKING

import numpy as np

from .base import ISolver
from ..result import CalibrationResult, GenerationRecord, _identify_pareto

if TYPE_CHECKING:
    from ..problem import CalibrationProblem


try:
    from pymoo.algorithms.moo.nsga2 import NSGA2  # type: ignore[import]
    from pymoo.algorithms.soo.nonconvex.de import DE
    from pymoo.core.algorithm import Algorithm
    from pymoo.core.callback import Callback  # type: ignore[import]
    from pymoo.core.problem import ElementwiseProblem  # type: ignore[import]
    from pymoo.operators.crossover.sbx import SBX  # type: ignore[import]
    from pymoo.operators.mutation.pm import PM  # type: ignore[import]
    from pymoo.operators.sampling.rnd import FloatRandomSampling  # type: ignore[import]
    from pymoo.optimize import minimize as pymoo_minimize  # type: ignore[import]
    from pymoo.util.display.single import SingleObjectiveOutput

    try:
        from pymoo.parallelization import StarmapParallelization
    except ImportError:
        from pymoo.core.problem import StarmapParallelization

    class _PymooAdapter(ElementwiseProblem):
        """pymoo ElementwiseProblem backed by a CalibrationProblem."""

        def __init__(self, problem: "CalibrationProblem", **kwargs) -> None:
            """Wrap a calibration problem.

            :param problem: Prepared calibration problem.
            :param kwargs: Options for pymoo's elementwise adapter.
            """
            xl, xu = problem.bounds
            super().__init__(
                n_var=problem.n_params,
                n_obj=problem.n_objectives,
                n_ieq_constr=problem.n_ieq_constr,
                xl=xl,
                xu=xu,
                **kwargs,
            )
            self._problem = problem

        def _evaluate(self, x: np.ndarray, out: dict, *args, **kwargs) -> None:
            """Write an unpenalized objective and the native residual vector.

            :param x: Candidate parameters.
            :param out: pymoo evaluation output dictionary.
            :param args: Additional evaluator arguments.
            :param kwargs: Additional evaluator options.
            """
            # penalty_weight=0: pymoo handles constraints natively via out["G"]
            out["F"] = self._problem.evaluate(x, penalty_weight=0.0)
            if self._problem.n_ieq_constr > 0:
                out["G"] = self._problem.evaluate_constraints()

    class _GenerationCallback(Callback):
        """Appends a GenerationRecord to history and fires the user callback."""

        def __init__(
            self, progress_callback, n_gen, objective_names=None, minimize_flags=None, early_stopping=False
        ) -> None:
            """Initialize the configuration and runtime state.

            :param progress_callback: Reporter receiving standard solver progress events.
            :type progress_callback: Callable
            :param n_gen: Maximum number of generations.
            :type n_gen: int
            :param objective_names: Objective names in column order.
            :type objective_names: list[str] or None
            :param minimize_flags: Whether each objective is minimized.
            :type minimize_flags: list[bool] or None
            :param early_stopping: Enable feasible-score stagnation stopping for DE.
            """
            super().__init__()
            self.history: list[GenerationRecord] = []
            self._progress_callback = progress_callback
            self._n_gen = n_gen
            self._objective_names = objective_names or []
            self._minimize_flags = minimize_flags or []
            self.n_evaluations = 0
            self._early_stopping = early_stopping
            self._best, self._last_improvement = np.inf, 0

        def notify(self, algorithm) -> None:  # type: ignore[override]
            """Record the current generation and report standard solver progress.

            :param algorithm: Optimizer instance providing the current population and progress.
            :type algorithm: pymoo.core.algorithm.Algorithm
            """
            pop = algorithm.pop
            X = pop.get("X").copy()
            F = pop.get("F").copy()
            feasible = np.all(pop.get("G") <= 0, axis=1)
            ranks = pop.get("rank")
            pareto_mask = feasible.copy()
            if ranks is not None:
                pareto_mask &= ranks == 0
            elif F.shape[1] == 1:
                pareto_mask &= F[:, 0] == F[feasible, 0].min(initial=np.inf)
            else:
                pareto_mask[feasible] = _identify_pareto(F[feasible])
            n_pareto = int(pareto_mask.sum())

            gen = int(algorithm.n_gen)
            if isinstance(algorithm, DE):
                F[~feasible] = np.inf
            self.history.append(GenerationRecord(generation=gen, X=X, F=F, n_pareto=n_pareto))

            try:
                n_evals = int(algorithm.evaluator.n_eval)
            except Exception:
                n_evals = gen * len(X)
            self.n_evaluations = n_evals
            self._progress_callback({
                "generation": gen,
                "n_evals": n_evals,
                "n_pareto": n_pareto,
                "pareto_F": F[pareto_mask],
                "objective_names": self._objective_names,
                "minimize_flags": self._minimize_flags,
                "completed": gen,
                "total": self._n_gen,
            })
            stop = self._progress_callback.stop_requested
            if self._early_stopping and feasible.any():
                best = F[feasible, 0].min()
                if np.isfinite(best) and best <= self._best - 0.001:
                    self._best, self._last_improvement = best, gen
                stop |= np.isfinite(best) and gen >= 300 and gen - self._last_improvement >= 200
            if stop:
                algorithm.termination.force_termination = True
                algorithm.termination.update(algorithm)

    class PymooSolver(ISolver):
        """Calibrate using a compatible pymoo algorithm, defaulting to DE.

        Works with any :class:`~sparsehydro.calibration.problem.CalibrationProblem`.
        For multi-objective problems the full Pareto front is returned in
        :attr:`~sparsehydro.calibration.result.CalibrationResult.pareto_X` and
        :attr:`~sparsehydro.calibration.result.CalibrationResult.pareto_F`.

        :param pop_size: Population size per generation.
        :type pop_size: int
        :param n_gen: Total number of generations.
        :type n_gen: int
        :param seed: Random seed for reproducibility (``None`` for random).
        :type seed: int or None
        :param verbose: Print standard solver progress.
        :type verbose: bool
        :param n_jobs: Parallel workers via ``ProcessPoolExecutor``
            (``1`` = sequential).
        :type n_jobs: int
        :param callback: Optional progress callback invoked once per generation.
        :type callback: Callable or None
        :param algorithm: Uninitialized pymoo algorithm instance, class or factory.
            Factories receive ``pop_size``. Instances retain their configured settings.
        :param early_stopping: For DE, stop from generation 300 after 200 generations
            without a 0.001 improvement in the best feasible objective.
        """

        _default_algorithm = DE

        def __init__(
            self,
            pop_size: int = 100,
            n_gen: int = 200,
            seed: int | None = 42,
            verbose: bool = True,
            n_jobs: int = 1,
            callback=None,
            *,
            algorithm=None,
            early_stopping: bool = True,
        ) -> None:
            """Store the algorithm and run settings."""
            self.pop_size = pop_size
            self.n_gen = n_gen
            self.seed = seed
            self.verbose = verbose
            self.n_jobs = n_jobs
            self.callback = callback
            self.algorithm = algorithm
            self.early_stopping = early_stopping

        def solve(self, problem: "CalibrationProblem", **kwargs) -> CalibrationResult:
            """Run the configured pymoo algorithm with native constraints.

            :param problem: Calibration problem wrapping model + data + objectives.
            :type problem: CalibrationProblem
            :param kwargs: Per-call overrides: ``pop_size``, ``n_gen``, ``seed``,
                ``verbose``, ``n_jobs``, ``callback``, ``algorithm``, ``early_stopping``.
            :param initial_candidate: Optional bounded parameter vector to include in the first population.
            :returns: Result with per-generation history and final Pareto front.
            :rtype: CalibrationResult
            """
            pop_size = kwargs.get("pop_size", self.pop_size)
            n_gen    = kwargs.get("n_gen",    self.n_gen)
            seed     = kwargs.get("seed",     self.seed)
            verbose  = kwargs.get("verbose",  self.verbose)
            n_jobs   = kwargs.get("n_jobs",   self.n_jobs)
            callback = kwargs.get("callback", self.callback)

            worker_problem = problem.make_copy()
            algorithm = kwargs.get("algorithm", self.algorithm)
            if algorithm is None:
                algorithm = self._default_algorithm
            if not isinstance(algorithm, Algorithm):
                algorithm = algorithm(pop_size=pop_size)
            if not isinstance(algorithm, Algorithm) or algorithm.problem is not None:
                raise ValueError("Provide an uninitialized pymoo algorithm")
            if problem.n_objectives > 1 and isinstance(algorithm.output, SingleObjectiveOutput):
                raise ValueError(f"{type(algorithm).__name__} requires a single objective")

            initial_candidate = kwargs.get("initial_candidate")
            if initial_candidate is not None:
                initial_candidate = np.asarray(initial_candidate, dtype=float)
                lower, upper = problem.bounds
                if (initial_candidate.shape != lower.shape or not np.isfinite(initial_candidate).all()
                        or (initial_candidate < lower).any() or (initial_candidate > upper).any()):
                    raise ValueError("initial_candidate must contain one finite in-bounds value per parameter")
                population = np.random.default_rng(seed).uniform(
                    lower, upper, size=(algorithm.pop_size, problem.n_params),
                )
                population[0] = initial_candidate
                algorithm.initialization.sampling = population

            progress = self._progress_callback(callback, verbose)
            callback = _GenerationCallback(
                progress_callback=progress,
                n_gen=n_gen,
                objective_names=problem.objective_names,
                minimize_flags=problem.minimize_flags,
                early_stopping=isinstance(algorithm, DE) and kwargs.get("early_stopping", self.early_stopping),
            )
            with (ProcessPoolExecutor(max_workers=n_jobs) if n_jobs > 1 else nullcontext()) as executor:
                options = {"elementwise_runner": StarmapParallelization(executor.map)} if executor else {}
                res = pymoo_minimize(
                    _PymooAdapter(worker_problem, **options), algorithm, ("n_gen", n_gen),
                    callback=callback, seed=seed, verbose=False,
                )
            n_params = worker_problem.n_params
            n_obj = worker_problem.n_objectives
            if res.X is not None and res.F is not None:
                pX = np.asarray(res.X)
                pF = np.asarray(res.F)
                # pymoo returns 1-D arrays for single-objective or single-solution results
                if pX.ndim == 1:
                    pX = pX.reshape(1, -1)
                if pF.ndim == 1:
                    # (n_solutions,) when n_obj==1, or (n_obj,) for a single solution
                    pF = pF.reshape(-1, 1) if n_obj == 1 else pF.reshape(1, -1)
            else:
                pX = np.empty((0, n_params), dtype=float)
                pF = np.empty((0, n_obj), dtype=float)

            return CalibrationResult(
                history=callback.history,
                pareto_X=pX,
                pareto_F=pF,
                param_names=problem.param_names,
                objective_names=problem.objective_names,
                minimize_flags=problem.minimize_flags,
                n_evaluations=callback.n_evaluations,
            )

    class NSGAIISolver(PymooSolver):
        """Run pymoo NSGA-II with the original crossover and mutation defaults."""

        @staticmethod
        def _default_algorithm(pop_size):
            """Create the default NSGA-II algorithm.

            :param pop_size: Population size.
            :returns: Configured pymoo NSGA-II algorithm.
            """
            return NSGA2(pop_size=pop_size, sampling=FloatRandomSampling(),
                         crossover=SBX(prob=0.9, eta=15), mutation=PM(eta=20),
                         eliminate_duplicates=True)

except ImportError:

    class _NSGAIISolverStub:
        """Placeholder — requires ``pymoo``.

        Install with::

            pip install sparsehydro[rdii]
        """

        def __init__(self, *args, **kwargs) -> None:
            """Report the missing dependency."""
            raise ImportError(
                "pymoo is required for PymooSolver. "
                "Install with: pip install sparsehydro[rdii]"
            )

        def solve(self, problem) -> None:
            """Report the missing dependency.

            :param problem: Calibration problem.
            """
            raise ImportError(
                "pymoo is required for PymooSolver. "
                "Install with: pip install sparsehydro[rdii]"
            )

    NSGAIISolver = _NSGAIISolverStub  # type: ignore[assignment, misc]
    PymooSolver = _NSGAIISolverStub  # type: ignore[assignment, misc]
