"""Independent oracle: run EPA SWMM and read its pre-routing RDII file."""

from pathlib import Path
import struct

import numpy as np
import pandas as pd
import pytest

from sparsehydro.models.rdii import SWMMRTKModel, rtk_constraints


def swmm_flow(model, data, folder):
    solver = pytest.importorskip("swmm.toolkit.solver")
    assert solver.swmm_get_version() == 52004
    start, end = data.datetime.iloc[[0, -1]]
    step = int((data.datetime.iloc[1] - start).total_seconds())
    clock = f"{step // 3600:02}:{step % 3600 // 60:02}:{step % 60:02}"
    rain = folder / "rain.dat"
    depth = "rainfall_in" if model.units == "imperial" else "rainfall_mm"
    rain.write_text("\n".join(f"{t:%m/%d/%Y %H:%M:%S} {v:.17g}"
                              for t, v in zip(data.datetime, data[depth])))
    rdii = folder / "rdii.bin"
    inp = folder / "model.inp"
    inp.write_text(f"""[OPTIONS]
FLOW_UNITS {'CFS' if model.units == 'imperial' else 'CMS'}
START_DATE {start:%m/%d/%Y}
START_TIME {start:%H:%M:%S}
REPORT_START_DATE {start:%m/%d/%Y}
REPORT_START_TIME {start:%H:%M:%S}
END_DATE {end:%m/%d/%Y}
END_TIME {end:%H:%M:%S}
WET_STEP {clock}
DRY_STEP {clock}
REPORT_STEP {clock}
ROUTING_STEP {min(step, 30)}
[FILES]
SAVE RDII "{rdii.as_posix()}"
[RAINGAGES]
RAIN VOLUME {clock} 1 TIMESERIES RAIN
[TIMESERIES]
RAIN FILE "{rain.as_posix()}"
[OUTFALLS]
RDII 0 FREE NO
""" + model.to_swmm_inp())
    solver.swmm_open(str(inp), str(folder / "model.rpt"), str(folder / "model.out"))
    try:
        solver.swmm_start(False)  # RDII preprocessing executes the real C engine.
        solver.swmm_end()
    finally:
        solver.swmm_close()
    raw = rdii.read_bytes()
    assert raw[:10] == b"SWMM5-RDII"
    assert struct.unpack_from("<iii", raw, 10) == (step, 1, 0)
    records = np.frombuffer(raw, dtype=[("date", "<f8"), ("flow", "<f4")], offset=22)
    origin = (start - pd.Timestamp("1899-12-30")).total_seconds() / 86400
    index = np.rint((records["date"] - origin) * 86400 / step).astype(int)
    output = np.zeros(len(data))
    output[index] = records["flow"]
    return output


def assert_parity(model, data, folder):
    model.prepare(data)
    actual = model.predict().rdii_cfs.to_numpy()
    expected = swmm_flow(model, data, folder)
    # SWMM's RDII interface stores IEEE float32; calculations use float64.
    np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-7)
    print(f"SWMM parity: n={len(data)}, max_abs_cfs={np.max(np.abs(actual - expected)):.3g}")


def test_linked_rdii_interface(tmp_path):
    solver = pytest.importorskip("swmm.toolkit.solver")
    model = SWMMRTKModel()
    model.initialize()
    model.prepare(pd.DataFrame({"datetime": pd.date_range("2024-01-01", periods=13, freq="5min"),
                                "rainfall_in": [1.0] + [0.0] * 12}))
    rdii = model.to_swmm_rdii(tmp_path / "rdii.dat", node="J1")
    inp = tmp_path / "model.inp"
    inp.write_text(f"""[OPTIONS]
FLOW_UNITS CFS
START_DATE 01/01/2024
END_DATE 01/01/2024
END_TIME 01:00:00
WET_STEP 00:05:00
REPORT_STEP 00:05:00
[FILES]
USE RDII "{rdii.as_posix()}"
[OUTFALLS]
J1 0 FREE NO
""")
    solver.swmm_open(str(inp), str(tmp_path / "model.rpt"), str(tmp_path / "model.out"))
    try:
        solver.swmm_start(False)
        while solver.swmm_step() > 0:
            pass
        assert solver.node_get_total_inflow(0) > 0
        solver.swmm_end()
    finally:
        solver.swmm_close()


@pytest.mark.parametrize("units", ["imperial", "metric"])
@pytest.mark.parametrize("short_T", [1.0, 0.0419, 0.0411])
def test_swmm_month_boundary_and_substeps(tmp_path, units, short_T):
    model = SWMMRTKModel(periods="monthly", units=units, rules=None)
    model.initialize()
    scale = 1 if units == "imperial" else 25.4
    for name in model.scalar_parameter_names:
        p = model.get_scalar_parameter(name)
        if name.endswith("_D0"):
            p.value = 0.03 * scale
        if name == "jan_short_T":
            p.value = short_T
        if name.startswith("feb_"):
            p.value *= 1.6
    data = pd.DataFrame({"datetime": pd.date_range("2024-01-31 20:00", periods=800, freq="5min"),
                         model._rainfall_col: np.zeros(800)})
    data.loc[[0, 1, 46, 47, 48, 49, 70, 220], model._rainfall_col] = np.array(
        [0.2, 0.1, 0.3, 0.15, 0.25, 0.02, 0.01, 0.2]) * scale
    assert_parity(model, data, tmp_path)


@pytest.mark.parametrize("dataset", ["TC-NB-001", "MU-UM-019", "events"])
def test_swmm_example_datasets(tmp_path, dataset):
    root = Path(__file__).resolve().parents[1]
    if dataset == "MU-UM-019":
        data = pd.read_csv(root / "data/MU-UM-019/rain_list.tsf", sep="\t", skiprows=3,
                           names=["datetime", "rainfall_in"])
    else:
        path = (root / "tests/data/rain_stormflow_events.csv" if dataset == "events"
                else root / "data/TC-NB-001/rain_stormflow.csv")
        data = pd.read_csv(path).rename(columns={"rain": "rainfall_in"})
    data["datetime"] = pd.to_datetime(data.datetime, format=(
        "%m/%d/%Y %I:%M:%S %p" if dataset == "MU-UM-019" else "%Y-%m-%d %H:%M:%S"))
    data = data.set_index("datetime")["rainfall_in"].sort_index()
    # Event-only fixtures omit dry gaps. This is an explicit synthetic dry-gap
    # assumption for parity testing, not a claim about the missing observations.
    data = data.groupby(level=0).first().asfreq("5min", fill_value=0).reset_index()
    model = SWMMRTKModel(periods={"winter": [11, 12, 1, 2], "spring": [3, 4, 5],
                                  "summer": [6, 7, 8], "fall": [9, 10]}, shared=("T", "K"))
    model.initialize()
    model.get_scalar_parameter("summer_short_R").value = 0.12
    assert_parity(model, data, tmp_path)


def test_schedule_constraints_and_lifecycle():
    model = SWMMRTKModel(periods="annual")
    model.initialize()
    assert model.validate()
    assert len(model.scalar_parameter_names) == 19
    assert len(model.inequality_constraints()) == len(model.inequality_constraint_names) == 22
    assert np.all(rtk_constraints([0.1] * 3, [1, 1.5, 2.5], [1.5, 2.5, 4]) <= 0)
    model.get_scalar_parameter("annual_medium_T").value = 4
    assert not model.validate()
    shared = SWMMRTKModel()
    shared.initialize()
    assert len(shared.scalar_parameter_names) == 31
    shared.rename_scalar_parameter("global_short_T", "short_peak")
    shared.get_scalar_parameter("short_peak").value = 1.2
    assert (shared._values("non_growing")[:, 1] == [1.2, 1.5, 2.5]).all()
    with pytest.raises(ValueError, match="partition"):
        SWMMRTKModel(periods={"bad": [1, 2]})
    model.finalize()
    with pytest.raises(RuntimeError, match="prepare"):
        model.predict()


@pytest.mark.parametrize("invalid", ["gap", "duplicate", "nan", "negative"])
def test_forcing_validation(invalid):
    model = SWMMRTKModel()
    model.initialize()
    data = pd.DataFrame({"datetime": pd.date_range("2024", periods=4, freq="5min"),
                         "rainfall_in": [0., 0.1, 0, 0]})
    if invalid == "gap":
        data = data.drop(1)
    elif invalid == "duplicate":
        data.loc[1, "datetime"] = data.loc[0, "datetime"]
    else:
        data.loc[1, "rainfall_in"] = np.nan if invalid == "nan" else -1
    with pytest.raises(ValueError):
        model.prepare(data)


@pytest.mark.parametrize("rain", [0, 0.0000001, 0.1])
def test_swmm_impulse_and_dry_reset(tmp_path, rain):
    model = SWMMRTKModel(periods="annual", pathways=("short",), rules=None)
    model.initialize()
    model.get_scalar_parameter("annual_short_Dmax").value = 0
    model.get_scalar_parameter("annual_short_T").value = 0.28347
    data = pd.DataFrame({"datetime": pd.date_range("2024-12-31 23:00", periods=400, freq="5min"),
                         "rainfall_in": np.zeros(400)})
    data.loc[[0, 200], "rainfall_in"] = rain
    assert_parity(model, data, tmp_path)
    np.testing.assert_array_equal(model.predict().rdii_cfs, model.predict().rdii_cfs)


def test_shared_calibration_interface():
    from sparsehydro.calibration import CalibrationProblem, MSE
    from sparsehydro.calibration.solvers.scipy_solver import ScipySolver

    model = SWMMRTKModel(periods="annual")
    model.initialize()
    for name in model.scalar_parameter_names:
        model.get_scalar_parameter(name).calibrate = name == "annual_short_R"
    data = pd.DataFrame({"datetime": pd.date_range("2024", periods=100, freq="5min"),
                         "rainfall_in": [0.3] + [0] * 99})
    model.prepare(data)
    data["observed"] = model.predict().rdii_cfs
    problem = CalibrationProblem(model, data=data, objectives=[MSE()], column_map={
        "observed": "observed", "predicted": "rdii_cfs"})
    assert problem.n_ieq_constr == 22
    assert problem.evaluate(np.array([0.05]))[0] == pytest.approx(0)
    assert problem.make_copy().evaluate(np.array([0.1]))[0] > 0
    result = ScipySolver(maxiter=40, verbose=False).solve(problem)
    assert result.pareto_X[0, 0] == pytest.approx(0.05, abs=1e-5)


def test_midpoint_and_initial_used_depth_without_engine():
    model = SWMMRTKModel(periods="annual", pathways=("short",), rules=None)
    model.initialize()
    model.get_scalar_parameter("annual_short_Dmax").value = 0.1
    model.get_scalar_parameter("annual_short_D0").value = 0.05
    data = pd.DataFrame({"datetime": pd.date_range("2024", periods=3, freq="h"),
                         "rainfall_in": [0.3, 0, 0]})
    model.prepare(data)
    flow = model.predict().rdii_cfs.to_numpy()
    # 0.05 inches absorbed, 0.25 excess; first midpoint ordinate is 0.4/hr.
    assert flow[0] == 0
    assert flow[1] == pytest.approx(0.25 * 0.05 * 0.4 * 100 / (2.2956e-5 * 43200))


@pytest.mark.parametrize("name,value,rule", [
    ("annual_short_Drec", 0.3, "annual_short_recovery_min"),
    ("annual_medium_Drec", 0.1, "annual_medium_recovery_max"),
])
def test_default_rules_enforce_coupled_abstraction_limits(name, value, rule):
    model = SWMMRTKModel(periods="annual")
    model.initialize()
    model.get_scalar_parameter(name).value = value
    assert model.parameters_valid()  # Box bounds alone cannot enforce these rules.
    assert not model.validate()
    residuals = dict(zip(model.inequality_constraint_names, model.inequality_constraints()))
    assert residuals[rule] > 0


def test_slide_8_relationships_and_bounds():
    """Check the slide's nine scalar inequalities and pathway table directly."""
    np.testing.assert_allclose(rtk_constraints([0.05, 0.03, 0.02], [1, 1.5, 2.5], [1.5, 2.5, 4]),
                               [-0.9, -0.5, -1, -1, -1.5, -2.75, -7.25, -0.25, -0.875])
    for units, scale in (("imperial", 1), ("metric", 25.4)):
        model = SWMMRTKModel(periods="annual", units=units)
        model.initialize()
        for pathway, bounds in zip(model.pathways, [
            [(0.083, 2), (1, 48), (0, 0.1), (0, 0.4)],
            [(0.25, 5), (2, 47), (0.25, 0.75), (0.25 / 3, 0.75)],
            [(0.5, 10), (3, 671), (0.5, 2.5), (0.05, 2.5 / 3)],
        ]):
            for field, limits in zip(("T", "K", "Dmax", "Drec"), bounds):
                p = model.get_scalar_parameter(f"annual_{pathway}_{field}")
                np.testing.assert_allclose([p.lower_bound, p.upper_bound],
                                           np.array(limits) * (scale if field.startswith("D") else 1))


@pytest.mark.parametrize("R,T,K,index", [
    ([0.2, 0.3, 0.5], [1, 1.5, 2.5], [1.5, 2.5, 4], 0),
    ([0.1] * 3, [1, 1, 2.5], [1.5, 2.5, 4], 1),
    ([0.1] * 3, [1, 1.5, 2.5], [1.5, 1.5, 4], 3),
    ([0.1] * 3, [1, 1.25, 2.5], [1.5, 1, 4], 5),
    ([0.1] * 3, [1, 1.75, 2.5], [1.5, 2.5, 4], 7),
])
def test_slide_strict_relationships_reject_equality(R, T, K, index):
    """Slide 8 uses strict inequalities, not inclusive numerical boundaries."""
    assert rtk_constraints(R, T, K)[index] > 0


def test_abstraction_recovery_and_midpoint_volume_by_hand():
    """Two pulses give 0.14 and 0.08 inches of excess after dry recovery."""
    model = SWMMRTKModel(periods="annual", pathways=("short",), rules=None)
    model.initialize()
    for field, value in zip(model._fields, [0.2, 1, 1, 0.1, 0.24, 0.04]):
        model.get_scalar_parameter(f"annual_short_{field}").value = value
    data = pd.DataFrame({"datetime": pd.date_range("2024", periods=7, freq="h"),
                         "rainfall_in": [0.2, 0, 0, 0.1, 0, 0, 0]})
    model.prepare(data)
    rates = model.predict().rdii_cfs.to_numpy() * (2.2956e-5 * 43200) / 100
    np.testing.assert_allclose(rates, [0, 0.014, 0.014, 0, 0.008, 0.008, 0], atol=1e-14)
    assert rates.sum() == pytest.approx(0.2 * (0.14 + 0.08))


@pytest.mark.parametrize("tolerance,feasible", [(0.10, False), (0.25, True)])
def test_overlap_rules_do_not_guarantee_a_single_peak(tolerance, feasible):
    """A counterexample to slide 8's single-peak claim, not to its inequalities."""
    model = SWMMRTKModel(periods="annual", peak_tolerance=tolerance)
    model.initialize()
    R, T, K = np.array([0.13, 0.001, 0.8]), np.array([1, 1.5, 3]), np.array([1.5, 2.5, 4])
    for pathway, values in zip(model.pathways, zip(R, T, K)):
        for field, value in zip(("R", "T", "K"), values):
            model.get_scalar_parameter(f"annual_{pathway}_{field}").value = value
    assert all(residual <= 0 for name, residual in
               zip(model.inequality_constraint_names, model.inequality_constraints())
               if not name.endswith("peak_prominence"))
    assert model.validate() == feasible
    t = np.arange(0, 15, 0.001)[:, None]
    base = T * (1 + K)
    response = (R * 2 / base * np.maximum(0, np.minimum(t / T, (base - t) / (base - T)))).sum(1)
    peaks = np.flatnonzero((response[1:-1] > response[:-2]) & (response[1:-1] > response[2:])) + 1
    np.testing.assert_allclose(t[peaks, 0], [1, 3])


@pytest.mark.parametrize("step,start,T,K", [
    (300, "2024-01-31 20:00:00", 0.0197, 0.65),
    (900, "2024-02-28 23:00:00", 0.083, 1),
    (3600, "2024-12-31 20:00:00", 0.3, 0.2),
    (61, "2024-01-31 23:30:00", 0.0097, 1.8),
    (1, "2024-01-31 23:59:50", 1 / 3600, 1),
])
def test_swmm_changing_monthly_buckets_and_shapes(tmp_path, step, start, T, K):
    """Stress independent monthly IA/RTK values, dry runs, and short limbs."""
    rng = np.random.default_rng(step)
    model = SWMMRTKModel(periods="monthly", rules=None)
    model.initialize()
    for month in model.periods:
        for i, pathway in enumerate(model.pathways, 1):
            values = [rng.uniform(0.01, 0.15), T * i * rng.uniform(1, 2), K * i * rng.uniform(1, 2),
                      rng.uniform(0.01, 0.1), rng.uniform(0.01, 1), rng.uniform(0, 0.1)]
            for field, value in zip(model._fields, values):
                model.get_scalar_parameter(f"{month}_{pathway}_{field}").value = value
    rain = rng.uniform(0, 0.05, 1000)
    rain[rng.random(len(rain)) < 0.7] = 0
    data = pd.DataFrame({"datetime": pd.date_range(start, periods=len(rain), freq=f"{step}s"),
                         "rainfall_in": rain})
    assert_parity(model, data, tmp_path)
