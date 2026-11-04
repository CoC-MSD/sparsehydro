"""Analytic integration and QC checks for native-resolution event diagnostics."""

import numpy as np
import pandas as pd
import pytest

from sparsehydro.visualization.one_one_plots import (
    CFS_SECONDS_TO_MG, agreement, event_diagnostics, make_figure,
    maximum_window_volume, zone_durations,
)


def test_fractional_window_and_linear_interior_maximum():
    """Verify fractional window and linear interior maximum."""
    constant = maximum_window_volume([2, 2, 2], 450, 300)
    assert constant["volume_mg"] == pytest.approx(900 * CFS_SECONDS_TO_MG)
    triangle = maximum_window_volume([0, 2, 0], 300, 300, "instantaneous")
    assert triangle["start_seconds"] == pytest.approx(150)
    assert triangle["volume_mg"] == pytest.approx(450 * CFS_SECONDS_TO_MG)
    with pytest.raises(ValueError, match="exceeds"):
        maximum_window_volume([1, 1], 601, 300)


def test_duration_clamps_and_degenerate_agreement():
    """Verify duration clamps and degenerate agreement."""
    assert zone_durations(1440) == dict(conveyance=30, storage=240, treatment=1080)
    assert zone_durations(20) == dict(conveyance=15, storage=20, treatment=30)
    assert np.isnan(agreement([1, 1], [1, 1])["ccc"])
    assert agreement([1, 2, 3], [1, 2, 3])["ccc"] == pytest.approx(1)


def test_coarse_resolution_is_explicit_and_gaps_are_not_silently_dropped():
    """Verify coarse resolution is explicit and gaps are not silently dropped."""
    frame = pd.DataFrame(dict(datetime=pd.date_range("2020-01-01", periods=8, freq="15min"),
        event_id=[1]*4+[2]*4, observed_cfs=[1.]*8, model=[1.]*8))
    with pytest.raises(ValueError, match="Coarser"):
        event_diagnostics(frame, "model", step_minutes=15, flow_basis="rdii")
    with pytest.warns(UserWarning, match="coarse"):
        events = event_diagnostics(frame, "model", (2,), step_minutes=15, allow_coarse=True, flow_basis="rdii")
    assert events.split.tolist() == ["calibration", "validation"]
    assert events.coarse_resolution.all() and events.zone_complete.all()
    assert all(axis.scaleanchor for axis in [make_figure(events,"model").layout.yaxis])
    frame.loc[1,"datetime"] += pd.Timedelta(minutes=1)
    with pytest.warns(UserWarning):
        flagged = event_diagnostics(frame,"model",step_minutes=15,allow_coarse=True,flow_basis="rdii",on_invalid="flag")
    assert len(flagged) == 2 and flagged.qc_status.iloc[0] == "invalid"
