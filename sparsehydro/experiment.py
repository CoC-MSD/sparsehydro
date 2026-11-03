"""Reusable model and optimizer experiment runner.

The experiment API calibrates interchangeable hydrologic models and solvers
against shared data, retaining the fitted model, calibration result, prediction,
and elapsed time for each case. :func:`score_runs` then compares those runs over
the same named data splits and objective metrics.

Example::

    from sparsehydro.calibration import RMSE, ScipySolver
    from sparsehydro.experiment import Experiment, ExperimentCase, score_runs
    from sparsehydro.models.unithydrograph import TriangleUH

    case = ExperimentCase(
        name="triangle",
        model=TriangleUH,
        solver=lambda: ScipySolver(maxiter=10),
        objectives=(RMSE(),),
        column_map={"observed": "flow", "predicted": "Q_pred"},
    )
    runs = Experiment([case]).run(data)
    scores = score_runs(
        runs, data, {"all": lambda frame: frame.index == frame.index},
        observed="flow", predicted="Q_pred", metrics=[RMSE()],
    )
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import product
from time import perf_counter
from typing import Any, Callable, Iterable, Mapping

import numpy as np
import pandas as pd

from .calibration import CalibrationProblem, IObjective, ISolver
from .models import IModel


ModelFactory = Callable[[], IModel]
SolverFactory = Callable[[], ISolver]


@dataclass(frozen=True)
class ExperimentCase:
    """One independently runnable model, solver, and objective configuration.

    Factories are used for models and solvers so every case receives fresh,
    independent instances when :meth:`Experiment.run` is called.

    :param name: Unique display name used as the key in experiment results.
    :type name: str
    :param model: Zero-argument factory returning a new
        :class:`~sparsehydro.models.IModel`.
    :type model: Callable[[], IModel]
    :param solver: Zero-argument factory returning a new
        :class:`~sparsehydro.calibration.ISolver`.
    :type solver: Callable[[], ISolver]
    :param objectives: Objectives optimized during calibration.
    :type objectives: tuple[IObjective, ...]
    :param column_map: Mapping passed to
        :class:`~sparsehydro.calibration.CalibrationProblem` to identify model
        inputs, observations, predictions, and optional masks.
    :type column_map: Mapping[str, Any]
    :param select_by: Objective used to select one solution from the Pareto
        front. Defaults to the first objective returned by the solver.
    :type select_by: str or None
    :param tags: Additional metadata copied into every score row for this case.
    :type tags: Mapping[str, Any]
    """

    name: str
    model: ModelFactory
    solver: SolverFactory
    objectives: tuple[IObjective, ...]
    column_map: Mapping[str, Any]
    select_by: str | None = None
    tags: Mapping[str, Any] = field(default_factory=dict)


@dataclass
class ExperimentRun:
    """Artifacts produced by one :class:`ExperimentCase`.

    :param case: Configuration that produced this run.
    :type case: ExperimentCase
    :param model: Calibrated model with the selected parameters applied.
    :type model: IModel
    :param calibration: Solver-specific calibration result. Standard solvers
        return :class:`~sparsehydro.calibration.CalibrationResult`.
    :type calibration: Any
    :param prediction: Prediction generated from the calibrated model.
    :type prediction: pandas.DataFrame
    :param elapsed_seconds: Solver and final-prediction wall time in seconds.
    :type elapsed_seconds: float
    """

    case: ExperimentCase
    model: IModel
    calibration: Any
    prediction: pd.DataFrame
    elapsed_seconds: float


class Experiment:
    """Run a sparse set of interchangeable models and solvers on shared data.

    Cases may be listed explicitly for a sparse comparison or generated as a
    full Cartesian product with :meth:`product`.

    :param cases: Independently runnable experiment configurations.
    :type cases: Iterable[ExperimentCase]
    :raises ValueError: If no cases are supplied or case names are not unique.
    """

    def __init__(self, cases: Iterable[ExperimentCase]) -> None:
        """Initialize an experiment from uniquely named cases.

        :param cases: Independently runnable experiment configurations.
        :type cases: Iterable[ExperimentCase]
        :raises ValueError: If no cases are supplied or names are duplicated.
        """
        self.cases = list(cases)
        if not self.cases:
            raise ValueError("Experiment requires at least one case")
        names = [case.name for case in self.cases]
        if len(names) != len(set(names)):
            raise ValueError("Experiment case names must be unique")

    @classmethod
    def product(
        cls,
        models: Mapping[str, ModelFactory],
        solvers: Mapping[str, SolverFactory],
        objectives: Mapping[str, Iterable[IObjective]],
        column_map: Mapping[str, Any],
        select_by: str | None = None,
    ) -> "Experiment":
        """Build the Cartesian product of models, solvers, and objective sets.

        Each generated case is named ``"model / solver / objective"`` and is
        tagged with its component names under ``model``, ``solver``, and
        ``loss``. All cases share the supplied column mapping and selection
        objective.

        :param models: Named zero-argument model factories.
        :type models: Mapping[str, Callable[[], IModel]]
        :param solvers: Named zero-argument solver factories.
        :type solvers: Mapping[str, Callable[[], ISolver]]
        :param objectives: Named reusable objective collections, stored as a
            tuple in each generated case.
        :type objectives: Mapping[str, Iterable[IObjective]]
        :param column_map: Shared mapping passed to each calibration problem.
        :type column_map: Mapping[str, Any]
        :param select_by: Objective used to select the fitted parameter vector.
            Defaults to each result's first objective.
        :type select_by: str or None
        :returns: Experiment containing every component combination.
        :rtype: Experiment
        :raises ValueError: If any input mapping is empty, leaving no cases.
        """
        cases = (
            ExperimentCase(
                f"{model_name} / {solver_name} / {objective_name}",
                model,
                solver,
                tuple(metrics),
                column_map,
                select_by,
                {"model": model_name, "solver": solver_name, "loss": objective_name},
            )
            for (model_name, model), (solver_name, solver), (objective_name, metrics)
            in product(models.items(), solvers.items(), objectives.items())
        )
        return cls(cases)

    def run(self, data: Any, **problem_kwargs: Any) -> dict[str, ExperimentRun]:
        """Calibrate every case and retain its selected prediction.

        Each model is created and initialized as needed, then validated before
        calibration. The solution that is best for :attr:`ExperimentCase.select_by`
        is applied to the model before its final prediction is generated.

        :param data: Shared input and observed data accepted by
            :class:`~sparsehydro.calibration.CalibrationProblem`.
        :type data: Any
        :param problem_kwargs: Additional keyword arguments forwarded to every
            :class:`~sparsehydro.calibration.CalibrationProblem`.
        :type problem_kwargs: Any
        :returns: Run artifacts keyed by unique case name.
        :rtype: dict[str, ExperimentRun]
        :raises ValueError: If a model fails validation or the selected
            objective is absent from a calibration result.
        """
        runs = {}
        for case in self.cases:
            model = case.model()
            if model.is_created():
                model.initialize()
            if model.is_initialized() and not model.validate():
                raise ValueError(f"Model validation failed for {case.name!r}")
            problem = CalibrationProblem(
                model, data=data, objectives=list(case.objectives),
                column_map=dict(case.column_map), **problem_kwargs,
            )
            started = perf_counter()
            result = case.solver().solve(problem)
            selected = case.select_by or result.objective_names[0]
            for name, value in zip(result.param_names, result.best_by(selected)):
                model.apply_flat_parameter(name, float(value))
            prediction = model.predict()
            runs[case.name] = ExperimentRun(
                case, model, result, prediction, perf_counter() - started,
            )
        return runs


def score_runs(
    runs: Mapping[str, ExperimentRun],
    data: pd.DataFrame,
    splits: Mapping[str, Any],
    observed: str,
    predicted: str,
    metrics: Iterable[IObjective],
) -> pd.DataFrame:
    """Score the same named data splits and metrics for every experiment run.

    A split selector may be the name of a boolean column in ``data`` or a
    callable receiving ``data`` and returning a boolean mask. The returned
    table contains one row per run and split, with experiment metadata,
    evaluation count, elapsed seconds, case tags, and one column per metric.

    :param runs: Completed experiment runs keyed by name.
    :type runs: Mapping[str, ExperimentRun]
    :param data: DataFrame containing observed values and split columns.
    :type data: pandas.DataFrame
    :param splits: Named boolean-column selectors or callables returning masks.
    :type splits: Mapping[str, str or Callable[[pandas.DataFrame], Any]]
    :param observed: Column in ``data`` containing observed values.
    :type observed: str
    :param predicted: Column in each run prediction containing modeled values.
    :type predicted: str
    :param metrics: Objectives evaluated against each observed/predicted pair.
    :type metrics: Iterable[IObjective]
    :returns: Tidy score table with one row per run and split.
    :rtype: pandas.DataFrame
    """
    rows = []
    metrics = tuple(metrics)
    obs = data[observed].to_numpy(dtype=float)
    for name, run in runs.items():
        pred = run.prediction[predicted].to_numpy(dtype=float)
        for split, selector in splits.items():
            values = data[selector] if isinstance(selector, str) else selector(data)
            mask = np.asarray(values, dtype=bool)
            row = {
                "experiment": name,
                "split": split,
                "evaluations": run.calibration.n_evaluations,
                "seconds": run.elapsed_seconds,
                **run.case.tags,
            }
            row.update({metric.name: metric.compute(obs, pred, mask=mask) for metric in metrics})
            rows.append(row)
    return pd.DataFrame(rows)
