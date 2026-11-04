import numpy as np
import pandas as pd
import pytest

from sparsehydro.calibration import EarlyStopping, RMSE, ScipySolver
from sparsehydro.experiment import Experiment, ExperimentCase, score_runs
from sparsehydro.models.unithydrograph import TriangleUH


def _data():
    """Build synthetic forcing and observations for experiment tests."""
    return pd.DataFrame({
        "datetime": pd.date_range("2025-01-01", periods=40, freq="15min"),
        "rain": np.r_[1.0, np.zeros(39)],
        "observed": np.r_[0.0, np.linspace(1, 0, 39)],
        "train": [True] * 30 + [False] * 10,
    })


def _case(name="triangle"):
    """Build a named triangular-model experiment case.

    :param name: Name of the requested export or parameter.
    :type name: str
    """
    return ExperimentCase(
        name=name,
        model=TriangleUH,
        solver=lambda: ScipySolver(maxiter=1, popsize=2, polish=False, verbose=False),
        objectives=(RMSE(),),
        column_map={"observed": "observed", "predicted": "Q_pred", "mask": "train"},
    )


def test_experiment_runs_and_scores():
    """Verify experiment runs and scores."""
    data = _data()
    runs = Experiment([_case()]).run(data)
    scores = score_runs(runs, data, {"train": "train"}, "observed", "Q_pred", [RMSE()])
    assert set(runs) == {"triangle"}
    assert scores.loc[0, "rmse"] >= 0
    assert scores.loc[0, "evaluations"] > 0


def test_case_names_must_be_unique():
    """Verify case names must be unique."""
    with pytest.raises(ValueError, match="unique"):
        Experiment([_case(), _case()])


def test_weighted_scores_preserve_full_row_alignment_for_every_split():
    """Verify weighted scores preserve full row alignment for every split."""
    from sparsehydro.calibration import WeightedRMSE
    data = _data()
    runs = Experiment([_case()]).run(data)
    metric = WeightedRMSE(np.linspace(.1, 1, len(data)))
    scores = score_runs(runs, data, {"train":"train", "validation":lambda d: ~d.train},
                       "observed", "Q_pred", iter([metric]))
    for split, mask in [("train", data.train), ("validation", ~data.train)]:
        expected = metric.compute(data.observed, runs["triangle"].prediction.Q_pred, mask)
        assert scores.loc[scores.split.eq(split), "weighted_rmse"].iloc[0] == pytest.approx(expected)


def test_early_stopping_tracks_stale_fronts():
    """Verify early stopping tracks stale fronts."""
    stop = EarlyStopping(patience=2, min_delta=0.1)
    for value in (3.0, 2.95, 2.94):
        stop({"pareto_F": np.array([[value]])})
    assert stop.stop_requested


@pytest.mark.parametrize("kwargs", [{"patience": 0}, {"min_delta": -1}, {"objective": -1}])
def test_early_stopping_rejects_invalid_settings(kwargs):
    """Verify early stopping rejects invalid settings.

    :param kwargs: Keyword options forwarded to the underlying implementation.
    :type kwargs: dict
    """
    with pytest.raises(ValueError):
        EarlyStopping(**kwargs)
