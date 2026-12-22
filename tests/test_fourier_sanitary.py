import json
from dataclasses import asdict

import numpy as np
import pandas as pd
import pytest

from sparsehydro.configuration import ParameterSettings
from sparsehydro.models.baseflow import (
    FourierSeasonalPattern,
    FourierSeasonalityModel,
    estimate_fourier_sanitary_shapes,
    estimate_observed_background,
    estimate_sanitary_shapes,
    fit_fourier_seasonalities,
)
from sparsehydro.models.baseflow import fourier
from sparsehydro.models.baseflow.components import FourierSeasonalityModel as ComponentModel
from sparsehydro.studies.msdgc.settings import ModelSettings, StudySettings


def synthetic(days=200, multiplicative=False):
    t = pd.date_range("2024-01-01", periods=24 * 12 * days, freq="5min")
    d = (t - pd.Timestamp("1970-01-01")).total_seconds().to_numpy() / 86400
    weekend = t.dayofweek >= 5
    daily = .006 * np.sin(2 * np.pi * d) + .002 * np.cos(4 * np.pi * d)
    level = .03 + .004 * np.sin(2 * np.pi * d / 60)
    flow = (level * (1 + daily / .03) if multiplicative else .03 + daily) + .001 * np.sin(2 * np.pi * d / 7)
    flow = flow + np.where(weekend, .003 * np.cos(2 * np.pi * d), 0.0)
    return pd.DataFrame({"datetime": t, "flow_cfs": flow}), d - d[0]


SEASONALITIES = {
    "daily": {"fourier_order": 2}, "weekly": {"fourier_order": 1},
    "daily_weekend": {"period_days": 1, "fourier_order": 1, "condition": "weekend"},
    "yearly": {"fourier_order": "auto"},
}


def test_fourier_package_keeps_existing_imports_compatible():
    assert fourier.FourierSeasonalityModel is FourierSeasonalityModel is ComponentModel
    assert fourier.FourierSeasonalPattern is FourierSeasonalPattern
    assert fourier.fit_fourier_seasonalities is fit_fourier_seasonalities


def test_fourier_recovers_conditional_seasonalities_without_holdout_flow():
    data, days = synthetic()
    train = days < 140
    fit = estimate_fourier_sanitary_shapes(data, train, SEASONALITIES)
    assert fit.pattern.names == ("daily", "weekly", "daily_weekend")
    assert "yearly" in fit.notes                          # Prophet's rule: fewer than two years
    masked = data.assign(flow_cfs=np.where(train, data.flow_cfs, np.nan))
    assert estimate_fourier_sanitary_shapes(masked, train, SEASONALITIES).pattern == fit.pattern
    np.testing.assert_array_equal(
        fit.detection_baseline_cfs, estimate_sanitary_shapes(data, train).detection_baseline_cfs)
    json.dumps(asdict(fit.pattern))

    model = FourierSeasonalityModel(fit.pattern, mean_cfs=.03)
    model.initialize()
    assert model.scalar_parameter_names == [
        "sanitary_mean_cfs", "sanitary_daily_scale", "sanitary_weekly_scale", "sanitary_daily_weekend_scale"]
    model.prepare(data.loc[~train, ["datetime"]])
    np.testing.assert_allclose(model.predict()["sanitary_cfs"], data.flow_cfs[~train], atol=1e-9)
    assert max(model.inequality_constraints()) < 0
    model.get_scalar_parameter("sanitary_mean_cfs").value = .005
    assert model.inequality_constraints()[0] > 0


def test_nonnegative_bound_uses_combined_profile_not_summed_troughs():
    data, days = synthetic()
    pattern = estimate_fourier_sanitary_shapes(data, days < 140, SEASONALITIES).pattern
    t = pd.date_range("2024-01-01", "2025-01-01", freq="5min")
    exact = -pattern.evaluate(t, 0.0).min()
    troughs = -sum(pattern.evaluate(t, 0.0, {n: float(n == name) for n in pattern.names}).min()
                   for name in pattern.names)
    assert pattern.minimum_level_cfs() == pytest.approx(exact, rel=1e-9)
    assert troughs > exact * 1.1


def test_multiplicative_rolling_fit_is_relative_to_the_observed_level():
    data, days = synthetic(multiplicative=True)
    train = days < 140
    config = {"daily": {"fourier_order": 2, "mode": "multiplicative"}, "weekly": {"fourier_order": 1},
              "daily_weekend": {"period_days": 1, "fourier_order": 1, "condition": "weekend"},
              "yearly": {}}
    fit = estimate_fourier_sanitary_shapes(data, train, config, trend="rolling")
    assert fit.pattern.trend == "rolling" and "yearly" in fit.notes
    daily = fit.pattern.seasonalities[0]
    np.testing.assert_allclose(daily.coefficients, [.2, 0, 0, 2 / 30], atol=5e-3)
    background = estimate_observed_background(data, train, fit.pattern)
    t = data.datetime[train & (days > 20) & (days < 120)]
    true_level = .03 + .004 * np.sin(2 * np.pi * (t - pd.Timestamp("1970-01-01")).dt.total_seconds() / 86400 / 60)
    assert np.abs(background.evaluate(pd.DatetimeIndex(t)) - true_level).max() < 1.5e-3
    with pytest.raises(ValueError, match="absorbed by the rolling"):
        estimate_fourier_sanitary_shapes(data, train, {"yearly": {"fourier_order": 2}}, trend="rolling")


def test_prior_scale_damps_a_seasonality_like_prophet():
    data, days = synthetic()
    train = days < 140
    free = estimate_fourier_sanitary_shapes(data, train, {"daily": {"fourier_order": 2}}).pattern
    damped = estimate_fourier_sanitary_shapes(
        data, train, {"daily": {"fourier_order": 2, "prior_scale": 1e-4}}).pattern
    amplitude = [np.abs(p.seasonalities[0].coefficients).max() for p in (free, damped)]
    assert amplitude[1] < .05 * amplitude[0]


def test_study_builds_fourier_branch_and_skips_unused_scale_overrides():
    data, days = synthetic(days=60)
    pattern = estimate_fourier_sanitary_shapes(data, days < 50, SEASONALITIES).pattern
    settings = StudySettings(model=ModelSettings(seasonal_baseline="off"), parameters={
        "sanitary_hour_scale": ParameterSettings(value=.5, calibrate=False),
        "sanitary_daily_scale": ParameterSettings(value=.8, calibrate=False),
    })
    model = settings.build_model(pattern, 20.26, 1 / 12, .04, .1)
    assert model.get_scalar_parameter("sanitary_daily_scale").value == .8
    assert "sanitary_hour_scale" not in model.scalar_parameter_names
    forcing = data.loc[days >= 50, ["datetime"]].assign(rainfall_in=0.0, temperature_c=15.0)
    model.prepare(forcing)
    np.testing.assert_allclose(
        model.predict()["sanitary_cfs"], pattern.evaluate(forcing.datetime, .04, {"daily": .8}))
    with pytest.raises(ValueError, match="not registered by the enabled modules"):
        StudySettings(model=ModelSettings(seasonal_baseline="off"), parameters={
            "sanitary_typo": ParameterSettings(value=1.)}).build_model(pattern, 20.26, 1 / 12, .04, .1)
