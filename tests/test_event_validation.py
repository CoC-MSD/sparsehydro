import numpy as np
import pandas as pd
import pytest
import torch

from sparsehydro.calibration import AdamSolver, CalibrationProblem, WeightedRMSE
from sparsehydro.events import group_storm_events, storm_tail_mask
from sparsehydro.models import LSTMModel
from sparsehydro.models.rdii import TorchRTKModel


def test_storm_tails_stop_before_held_out_storm_and_preserve_events():
    times = pd.date_range("2020", periods=100, freq="h")
    events = pd.DataFrame(dict(storm_id=[1, 1, 2, 3], split=["fit", "fit", "validation", "fit"],
                              start=times[[2, 6, 15, 90]], end=times[[4, 8, 20, 95]]))
    original = events.copy(deep=True)
    mask = storm_tail_mask(times, events, tail_hours=24)
    assert np.array_equal(np.flatnonzero(mask), np.r_[2:15, 90:100])
    pd.testing.assert_frame_equal(events, original)
    assert not storm_tail_mask(times, events, split="test").any()
    for value in [-1, np.inf, np.nan]:
        with pytest.raises(ValueError):
            storm_tail_mask(times, events, tail_hours=value)


def test_grouping_overlap_and_chained_nearby_events_stay_together():
    """Verify grouping overlap and chained nearby events stay together."""
    start = pd.Timestamp("2020")
    events = pd.DataFrame({"event_id": [1, 2, 3, 4, 5],
        "start": [start + pd.Timedelta(hours=h) for h in [0, 1, 27, 80, 160]],
        "end": [start + pd.Timedelta(hours=h) for h in [4, 3, 29, 82, 162]]})
    result = group_storm_events(events, validation_events=3)
    assert result.storm_id.tolist() == [1, 1, 1, 2, 3]
    assert result.groupby("storm_id").split.nunique().max() == 1
    assert result.split.eq("validation").sum() == 3
    pd.testing.assert_frame_equal(result, group_storm_events(events.sample(frac=1), validation_events=3))


def test_exact_validation_count_impossible_without_splitting():
    """Verify exact validation count impossible without splitting."""
    events = pd.DataFrame({"event_id": [1, 2], "start": ["2020-01-01"] * 2,
                           "end": ["2020-01-02"] * 2})
    with pytest.raises(ValueError, match="without splitting"):
        group_storm_events(events, validation_events=1)


def test_standard_event_columns_and_fixed_109_27_count():
    """Verify standard event columns and fixed 109 27 count."""
    starts = pd.date_range("2020", periods=136, freq="3D")
    events = pd.DataFrame({"event_id": np.arange(1, 137), "start_datetime": starts,
                           "end_datetime": starts + pd.Timedelta(hours=6)})
    result = group_storm_events(events, validation_events=27)
    assert result.split.eq("fit").sum() == 109
    assert result.split.eq("validation").sum() == 27
    assert not set(result.loc[result.split.eq("fit"), "storm_id"]) & set(result.loc[result.split.eq("validation"), "storm_id"])


def test_weighted_rmse_balances_storms_not_timesteps():
    """Verify weighted rmse balances storms not timesteps."""
    observed, predicted = np.zeros(8), np.r_[np.full(2, 2.0), np.full(6, 6.0)]
    objective = WeightedRMSE(np.r_[np.full(2, .5), np.full(6, 1 / 6)])
    assert objective.compute(observed, predicted) == pytest.approx(np.sqrt(20))
    assert objective.compute(observed, predicted, np.arange(8) < 2) == pytest.approx(2)
    assert objective.evaluate(observed, predicted) == objective.compute(observed, predicted)
    repeated = WeightedRMSE(np.repeat(objective.weights, 2) / 2)
    assert repeated.compute(np.repeat(observed, 2), np.repeat(predicted, 2)) == objective.compute(observed, predicted)
    predicted[0] = np.nan
    assert np.isfinite(objective.compute(observed, predicted))
    with pytest.raises(ValueError):
        objective.compute(observed, predicted, np.zeros(8, bool))
    with pytest.raises(ValueError):
        WeightedRMSE([-1])


@pytest.mark.parametrize("capture", [False, True])
def test_same_weighted_objective_in_adam_and_generic_problem(capture):
    """Verify same weighted objective in adam and generic problem.

    :param capture: Whether to capture Adam updates in a CUDA graph.
    :type capture: bool
    """
    if capture and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    n = 32
    frame = pd.DataFrame({"datetime": pd.date_range("2020", periods=n, freq="15min"),
                          "rainfall_in": np.resize([0, .1, .3, 0], n), "observed": np.linspace(1, 2, n)})
    if capture:
        model = TorchRTKModel(device="cuda", dtype=torch.float64)
    else:
        model = LSTMModel(hidden_size=2, dtype=torch.float64)
    model.initialize()
    objective = WeightedRMSE(np.r_[np.full(4, .25), np.full(12, 1 / 12), np.full(16, 1 / 16)])
    problem = CalibrationProblem(model, data=frame, objectives=[objective], mask=np.arange(n) < 16,
                                 column_map={"observed": "observed", "predicted": "rdii_cfs"})
    events = []
    result = AdamSolver(starts=1, steps=6, capture=capture, selection_mask=np.arange(n) >= 16,
                        callback=events.append, record_frequency=1).solve(problem)
    x = result.pareto_X[0]
    assert problem.evaluate(x)[0] == pytest.approx(result.pareto_F[0, 0], rel=1e-7)
    prediction = model.predict().rdii_cfs
    validation = objective.compute(frame.observed, prediction, np.arange(n) >= 16)
    assert validation == pytest.approx(events[-1]["selection_score"], rel=1e-7)


