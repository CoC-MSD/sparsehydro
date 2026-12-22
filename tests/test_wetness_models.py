import numpy as np
import pandas as pd
import pytest

from sparsehydro.configuration import build_component
from sparsehydro.models import WetnessGWI, WetnessIndex


def _forcing():
    return pd.DataFrame({
        "datetime": pd.date_range("2025-01-01", periods=48, freq="h"),
        "rainfall_in": np.r_[2.0, 2.0, np.zeros(46)],
        "temperature_c": 10.0,
        "p_excess_in": np.r_[0.5, 0.5, 0.5, np.zeros(45)],
    })


def test_configured_wetness_caps_routing_and_gwi_uses_only_remaining_excess():
    model = build_component({
        "type": "composite",
        "components": {
            "wetness": {"type": "wetness-index"},
            "rdii": {
                "type": "rdii", "excess": "data.p_excess_in", "scaled_pathways": [2],
                "remaining_excess_output": True,
                "routing": [
                    {"type": "rtk-triangle", "T": 1.0, "K": 2.0},
                    {"type": "rtk-triangle", "T": 4.0, "K": 2.0},
                ],
            },
            "gwi": {
                "type": "wetness-gwi", "area_acres": 5.0, "dt_hours": 1.0,
                "config": {"wetness_start_in": 0.5, "wetness_full_in": 1.5, "peak_days": 0.25},
            },
        },
        "bindings": {
            "rdii.routing_multiplier": "wetness.wetness",
            "gwi.liquid_input_in": "data.rainfall_in",
            "gwi.available_excess_in": "rdii.rdii_remaining_excess",
        },
        "outputs": {
            "remaining_in": "rdii.rdii_remaining_excess",
            "multiplier": "rdii.routing_multiplier",
            "diverted_in": "gwi.gwi_diverted_in",
            "release_in": "gwi.gwi_release_in",
        },
        "parameter_overrides": {
            "wetness.wet_ref": {"value": 1.0},
            "rdii.R_1": {"value": 0.25},
            "rdii.R_2": {"value": 0.25},
            "gwi.gwi_R": {"value": 0.5},
        },
    })
    model.initialize()
    assert isinstance(model.component("wetness"), WetnessIndex)
    assert isinstance(model.component("gwi"), WetnessGWI)
    model.prepare(_forcing())
    result = model.predict()

    multiplier = 2.0 * np.exp(-5e-4)
    np.testing.assert_allclose(result["multiplier"][:3], [0.0, multiplier, 3.0])
    remaining = 0.5 * (1.0 - 0.25 - 0.25 * multiplier)
    np.testing.assert_allclose(result["remaining_in"][:3], [0.375, remaining, 0.0])
    np.testing.assert_allclose(result["diverted_in"][:3], [0.0, remaining / 2.0, 0.0])
    assert result["release_in"].sum() == pytest.approx(remaining / 2.0)


def test_configured_shared_pool_preserves_the_fast_pathway_and_allocates_the_donor():
    model = build_component({
        "type": "wetness-gwi", "area_acres": 5.0, "dt_hours": 1.0, "n_rdii_pathways": 2,
        "config": {"shared_pool": True, "gate_temp_mid_c": 30.0},
    })
    model.initialize()
    for name, value in {"R_1": 0.25, "R_2": 0.70, "gwi_R": 1.0}.items():
        model.get_scalar_parameter(name).value = value
    forcing = _forcing()
    model.prepare(forcing)
    model.set_input("liquid_input_in", forcing["rainfall_in"].to_numpy())
    model.set_input("available_excess_in", forcing["p_excess_in"].to_numpy())
    out = model.predict_arrays()

    assert out["gwi_diverted_in"][0] == 0
    assert out["gwi_from_unallocated_in"][1] == pytest.approx(0.5 * (1.0 - 0.25 - 0.70))
    assert out["gwi_from_slow_rdii_in"][1] > 0
    assert out["gwi_diverted_in"][1] == pytest.approx(
        out["gwi_from_unallocated_in"][1] + out["gwi_from_slow_rdii_in"][1])
    assert 0.5 * 0.70 * (1 - out["slow_rdii_multiplier"][1]) == pytest.approx(
        out["gwi_from_slow_rdii_in"][1])
