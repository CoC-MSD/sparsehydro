"""Reusable model × optimizer experiment runner."""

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
    """One independently runnable model/solver/objective configuration."""

    name: str
    model: ModelFactory
    solver: SolverFactory
    objectives: tuple[IObjective, ...]
    column_map: Mapping[str, Any]
    select_by: str | None = None
    tags: Mapping[str, Any] = field(default_factory=dict)


@dataclass
class ExperimentRun:
    """Artifacts produced by one :class:`ExperimentCase`."""

    case: ExperimentCase
    model: IModel
    calibration: Any
    prediction: pd.DataFrame
    elapsed_seconds: float


class Experiment:
    """Run a sparse set of fungible models and optimizers on shared data."""

    def __init__(self, cases: Iterable[ExperimentCase]) -> None:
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
        """Build the full model × solver × objective-product when desired."""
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
        """Calibrate every case and retain its selected prediction."""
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
    """Score the same named splits and metrics for every experiment run."""
    rows = []
    for name, run in runs.items():
        for split, selector in splits.items():
            values = data[selector] if isinstance(selector, str) else selector(data)
            mask = np.asarray(values, dtype=bool)
            obs = data.loc[mask, observed].to_numpy(dtype=float)
            pred = run.prediction.loc[mask, predicted].to_numpy(dtype=float)
            row = {
                "experiment": name,
                "split": split,
                "evaluations": run.calibration.n_evaluations,
                "seconds": run.elapsed_seconds,
                **run.case.tags,
            }
            row.update({metric.name: metric.evaluate(obs, pred) for metric in metrics})
            rows.append(row)
    return pd.DataFrame(rows)
