"""SeasonalAPIStore, SeasonalEventFitter and leave-one-event-out."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from sparsehydro.calibration import SeasonalEventFitter, default_search_bounds
from sparsehydro.models import SeasonalAPIStore
from sparsehydro.models.abstraction.antecedent import api_capture_fraction
from sparsehydro.registry import registry

DT = 1.0 / 12.0
TRUE = {"peak_Tp": 1.0, "peak_Tb": 3.0, "tail_alpha": 2.0, "tail_theta": 2.0,
        "growing_memory": 24.0, "growing_c": 0.05, "dormant_memory": 24.0, "dormant_c": 0.01}


def _record(n_events=4, spacing=600, length=400):
    """Storms alternating between an April and a June block; each window is well separated."""
    frames, events = [], []
    rng = np.random.default_rng(1)
    start = pd.Timestamp("2024-04-25")
    for i in range(n_events):
        t0 = start + pd.Timedelta(hours=DT * spacing * i) + (pd.Timedelta(days=45) if i % 2 else pd.Timedelta(0))
        events.append((i, t0))
    times = pd.DatetimeIndex(sorted(t for _, t0 in events
                                    for t in pd.date_range(t0, periods=spacing, freq="5min")))
    rain = np.zeros(len(times))
    records = []
    for i, t0 in events:
        lo = times.get_loc(t0)
        rain[lo:lo + 36] = rng.uniform(0.0, 0.05, 36)
        records.append(SimpleNamespace(global_id=i + 1, start_datetime=t0,
                                       end_datetime=times[lo + length],
                                       peak_datetime=times[lo + 40]))
    data = pd.DataFrame({"datetime": times, "rain": rain, "stormflow": 0.0})
    return data, records


def _synthetic(A_peak=30.0, A_tail=70.0):
    data, events = _record()
    fitter = SeasonalEventFitter(data, events)
    data["stormflow"] = fitter.design(TRUE) @ np.array([A_peak, A_tail])
    return data, events


def test_capture_fraction_matches_the_recursion():
    rain = np.array([0.1, 0.0, 0.2, 0.0])
    lam = 1.0 - np.exp(-DT / 2.0)
    m, expected = 0.0, []
    for r in rain:
        m = (1.0 - lam) * m + lam * r / DT
        expected.append(m / (m + 0.5))
    np.testing.assert_allclose(api_capture_fraction(rain, DT, 2.0, 0.5), expected)


def test_store_picks_the_season_by_month_or_column():
    times = pd.date_range("2024-04-30 23:00", periods=24, freq="5min")
    data = pd.DataFrame({"datetime": times, "rainfall_in": 0.02})
    store = registry.create("seasonal-api-store", growing_c=1e-6, dormant_c=1000.0)
    store.initialize()
    assert store.validate()
    store.prepare(data)
    excess = store.predict_arrays()["p_excess_in"]
    assert (excess[:12] < 1e-4).all() and (excess[12:] > 0.019).all()
    assert (excess <= data["rainfall_in"].to_numpy()).all()
    store.prepare(data.assign(growing=True))
    assert (store.predict_arrays()["p_excess_in"] > 0.019).all()


def test_store_rejects_bad_months():
    with pytest.raises(ValueError):
        SeasonalAPIStore(growing_months=[0, 5])


def test_default_bounds_convert_steps_to_hours():
    b = default_search_bounds(DT)
    assert b["peak_Tb"][1] == pytest.approx(250 * DT)
    assert b["growing_memory"][1] == pytest.approx(-DT / np.log1p(-1e-5))


def test_amplitudes_are_recovered_and_model_reproduces_the_fit():
    data, events = _synthetic()
    fitter = SeasonalEventFitter(data, events, fixed=TRUE)
    # Every parameter pinned except one, so the search is cheap and exact.
    fitter.fixed.pop("tail_theta")
    fit = fitter.fit(maxiter=30, popsize=10)
    assert fit.parameters["tail_theta"] == pytest.approx(2.0, rel=1e-3)
    assert fit.A_peak == pytest.approx(30.0, rel=1e-3)
    assert fit.A_tail == pytest.approx(70.0, rel=1e-3)

    model = fit.to_model()
    model.prepare(data)
    q = model.predict_arrays()["Q_pred"]
    np.testing.assert_allclose(q, fit.predicted, rtol=1e-6, atol=1e-6)


def test_window_excludes_its_end_and_rain_outside_events_is_ignored():
    data, events = _record()
    fitter = SeasonalEventFitter(data, events)
    lo = int(data["datetime"].searchsorted(events[0].start_datetime))
    assert fitter.event_rows[1][0] == lo and fitter.event_rows[1][-1] == lo + 399
    extra = data.copy()
    extra.loc[lo + 450, "rain"] = 1.0
    wet = SeasonalEventFitter(extra, events).design(TRUE)
    # The later rain only raises the antecedent index; it is not routed itself.
    np.testing.assert_allclose(wet[lo + 450:lo + 600], fitter.design(TRUE)[lo + 450:lo + 600],
                               atol=1e-12)


def test_excluded_event_does_not_reach_the_fit():
    data, events = _synthetic()
    fixed = {k: v for k, v in TRUE.items() if k != "tail_theta"}
    fitter = SeasonalEventFitter(data, events, fixed=fixed)
    spoiled = data.copy()
    spoiled.loc[fitter.event_rows[2], "stormflow"] *= 10.0
    spoiled_fitter = SeasonalEventFitter(spoiled, events, fixed=fixed)
    a = fitter.fit(exclude=[2], maxiter=10, popsize=8)
    b = spoiled_fitter.fit(exclude=[2], maxiter=10, popsize=8)
    assert a.parameters == b.parameters and a.A_tail == b.A_tail


def test_leave_one_event_out():
    data, events = _synthetic()
    fixed = {k: v for k, v in TRUE.items() if k != "tail_theta"}
    fitter = SeasonalEventFitter(data, events, fixed=fixed)
    table = fitter.leave_one_event_out(seeds=(42, 7), maxiter=20, popsize=8)
    assert list(table["global_id"]) == [1, 2, 3, 4]
    assert set(table["season"]) == {"growing", "dormant"}
    assert (table["ccc"] > 0.999).all()


def test_unknown_parameter_is_rejected():
    data, events = _record()
    with pytest.raises(ValueError, match="unknown"):
        SeasonalEventFitter(data, events, fixed={"tail_tp": 1.0})
