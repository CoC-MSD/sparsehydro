"""Check that equivalent SWMM workflow inputs and reports retain physical values."""

import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from sparsehydro.models.rdii import SWMMRTKModel
from sparsehydro.visualization.experiment_dashboard import write_calibration_dashboard
from sparsehydro.visualization.one_one_plots import event_diagnostics, make_figure


# Expected conversions are independent of the production unit tables.
FLOW_FACTORS = {
    "cfs": 1.0,
    "mgd": 86400 * 7.48051948051948 / 1_000_000,
    "cms": 0.028316846592,
    "lps": 28.316846592,
}
RAIN_FACTORS = {"in": 1.0, "mm": 25.4}
NOTEBOOK = Path(__file__).resolve().parents[1] / "sparsehydro/notebooks/SWMM_RTK_Workflow.ipynb"


@pytest.fixture(scope="module")
def workflow_cells():
    cells = ["".join(cell["source"]) for cell in json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]
             if cell["cell_type"] == "code"]
    return [next(s for s in cells if key in s) for key in (
        "from importlib.metadata import version", "def read_local_series", "candidates, _ = detect_events"
    )]


@pytest.fixture(scope="module")
def forcing():
    index = pd.date_range("2023-07-01", periods=7 * 288, freq="5min", name="datetime")
    sample = np.arange(len(index))
    flow = 1.1 + 0.3 * np.sin(2 * np.pi * sample / 288)
    rain = np.zeros(len(index))
    for start, depth in [(250, 0.03), (850, 0.06), (1470, 0.09)]:
        rain[start:start + 12] = depth
        response = sample - start - 6
        flow += np.where(response >= 0, 20 * depth * np.exp(-response.clip(0) / 72), 0)
    flow[50] = -999.0
    return pd.Series(flow, index=index), pd.Series(rain, index=index)


def run_detection(cells, directory, forcing, flow_units, rainfall_units, file_format="csv"):
    flow, rain = forcing
    flow_path, rain_path = directory / f"flow.{file_format}", directory / f"rain.{file_format}"
    inputs = (
        (flow_path, flow.mul(FLOW_FACTORS[flow_units]).where(flow.ne(-999.0), flow), "flow", flow_units),
        (rain_path, rain * RAIN_FACTORS[rainfall_units], "rainfall", rainfall_units),
    )
    for path, series, name, units in inputs:
        if file_format == "csv":
            series.rename(f"{name}_{units}").to_csv(path)
        else:
            declared = {"cms": "m3/s", "lps": "L/s"}.get(units, units.upper())
            body = series.to_csv(sep="\t", header=False, date_format="%Y-%m-%d %H:%M:%S")
            path.write_text(f"IDs:\t{name}\nDate/Time\t{name}\nM/d/yyyy\t{declared}\n{body}", encoding="utf-8")
    scope = dict(FLOW_PATH=flow_path, RAIN_PATH=rain_path,
                 flow_units=flow_units, rainfall_units=rainfall_units)
    with patch("plotly.basedatatypes.BaseFigure.show"), patch("IPython.display.display"):
        for cell in cells:
            exec(compile(cell, str(NOTEBOOK), "exec"), scope)
    return scope


@pytest.fixture
def canonical(workflow_cells, tmp_path, forcing):
    return run_detection(workflow_cells, tmp_path, forcing, "cfs", "in")


@pytest.mark.parametrize("flow_units", FLOW_FACTORS)
@pytest.mark.parametrize("rainfall_units", RAIN_FACTORS)
@pytest.mark.parametrize("file_format", ["csv", "tsf"])
def test_workflow_input_units(workflow_cells, tmp_path, forcing, canonical, flow_units, rainfall_units, file_format):
    actual = run_detection(workflow_cells, tmp_path, forcing, flow_units, rainfall_units, file_format)
    frame, reference = actual["df"], canonical["df"]
    assert len(actual["selected"]) > 0
    pd.testing.assert_frame_equal(frame, reference, check_exact=False, atol=1e-12, rtol=1e-12)
    model = SWMMRTKModel()
    model.initialize()
    model.prepare(reference)
    expected_prediction = model.predict().rdii_cfs
    model.prepare(frame)
    np.testing.assert_allclose(model.predict().rdii_cfs, expected_prediction, rtol=1e-12, atol=1e-12)

    # Validate both plotted values and exported event values against the CFS/in reference.
    np.testing.assert_allclose(actual["disaggregation_plot"].data[1].y,
                               np.asarray(canonical["disaggregation_plot"].data[1].y) * FLOW_FACTORS[flow_units])
    np.testing.assert_allclose(actual["event_plot"].data[0].y,
                               np.asarray(canonical["event_plot"].data[0].y) * RAIN_FACTORS[rainfall_units])
    wet = forcing[1].loc[lambda rain: rain.gt(0)]
    for plot in ("disaggregation_plot", "event_plot"):
        bars = actual[plot].data[0]
        pd.testing.assert_index_equal(pd.DatetimeIndex(bars.x), pd.DatetimeIndex(wet.index), check_names=False)
        np.testing.assert_allclose(bars.y, wet.to_numpy() * RAIN_FACTORS[rainfall_units])
        assert bars.width == 300_000
        assert bars.marker.line.width == 1
    flow_factor, rain_factor = FLOW_FACTORS[flow_units], RAIN_FACTORS[rainfall_units]
    np.testing.assert_allclose(actual["event_plot"].data[1].y, frame.stormflow_cfs * flow_factor)
    pd.testing.assert_frame_equal(actual["events"], canonical["events"], check_exact=False, atol=1e-12, rtol=1e-12)
    for source, target, factor in (
        ("peak_flow_cfs", f"peak_flow_{flow_units}", flow_factor),
        ("total_rain_in", f"total_rain_{rainfall_units}", rain_factor),
        ("flow_sample_sum_cfs", f"flow_sample_sum_{flow_units}", flow_factor),
        ("flow_rain_ratio_cfs_per_in", f"flow_rain_ratio_{flow_units}_per_{rainfall_units}", flow_factor / rain_factor),
    ):
        np.testing.assert_allclose(actual["reported_events"][target], canonical["reported_events"][source] * factor)


def test_tsf_declared_units(tmp_path, canonical):
    path = tmp_path / "flow.tsf"
    path.write_text("IDs:\tFlow\nDate/Time\tFlow\nM/d/yyyy\tL/s\n2023-07-01 00:00\t2.5\n", encoding="utf-8")
    read_local_series = canonical["read_local_series"]
    assert read_local_series(path, "flow_lps", "lps").iloc[0] == 2.5
    with pytest.raises(ValueError, match="declares"):
        read_local_series(path, "flow_cfs", "cfs")
    path.write_text("IDs:\tFlow\nDate/Time\tFlow\nM/d/yyyy\n", encoding="utf-8")
    with pytest.raises(ValueError, match="missing the TSF units header"):
        read_local_series(path, "flow_lps", "lps")


@pytest.mark.parametrize(("flow_units", "rainfall_units"), [("gpm", "in"), ("cfs", "cm")])
def test_workflow_rejects_unsupported_units(workflow_cells, flow_units, rainfall_units):
    scope = {"flow_units": flow_units, "rainfall_units": rainfall_units}
    with pytest.raises(ValueError, match="Choose flow units"):
        for cell in workflow_cells[:2]:
            exec(compile(cell, str(NOTEBOOK), "exec"), scope)


@pytest.mark.parametrize(("flow_units", "rainfall_units"),
                         [("cfs", "in"), ("mgd", "in"), ("cms", "mm"), ("lps", "mm")])
def test_dashboard_and_one_to_one_units(tmp_path, flow_units, rainfall_units):
    observed = np.linspace(1.0, 2.0, 12)
    frame = pd.DataFrame({
        "datetime": pd.date_range("2023-01-01", periods=12, freq="5min"),
        "event_id": 1, "rainfall_in": 0.1, "observed_cfs": observed, "simulated_cfs": observed + 1,
        "is_calibration": True, "is_validation": False,
    })
    flow_factor, rain_factor = FLOW_FACTORS[flow_units], RAIN_FACTORS[rainfall_units]
    dashboard = write_calibration_dashboard(
        tmp_path, frame, pd.DataFrame({"R": [0.2]}), hydrology="RTK", optimizer="DE",
        seconds=1, evaluations=1, progress=pd.DataFrame({"evaluations": [1], "rmse": [1.0]}),
        flow_basis="rdii", flow_units=flow_units, rainfall_units=rainfall_units,
    )
    report = pd.read_csv(tmp_path / "predictions.csv")
    np.testing.assert_allclose(report[f"observed_{flow_units}"], observed * flow_factor)
    np.testing.assert_allclose(report[f"simulated_{flow_units}"], (observed + 1) * flow_factor)
    np.testing.assert_allclose(report[f"rainfall_{rainfall_units}"], 0.1 * rain_factor)
    assert pd.read_csv(tmp_path / "metrics.csv").rmse.iloc[0] == pytest.approx(flow_factor)
    progress = next((tmp_path / "progress").glob("*.csv"))
    assert pd.read_csv(progress).rmse.iloc[0] == pytest.approx(flow_factor)
    assert f"RMSE ({flow_units.upper()}" in dashboard.read_text(encoding="utf-8")
    hydrograph = (tmp_path / "calibration_observed_vs_simulated.html").read_text(encoding="utf-8")
    assert f"Flow ({flow_units.upper()})" in hydrograph
    assert f"Rainfall depth ({rainfall_units})" in hydrograph

    events = event_diagnostics(frame, "simulated_cfs", step_minutes=5, flow_basis="rdii")
    figure = make_figure(events, "simulated_cfs", flow_units=flow_units)
    peak = next(trace for trace in figure.data if trace.mode == "markers" and trace.xaxis == "x")
    np.testing.assert_allclose(peak.x, [2 * flow_factor])
    np.testing.assert_allclose(peak.y, [3 * flow_factor])
    assert figure.layout.xaxis.title.text == f"Observed ({flow_units.upper()})"
    assert figure.layout.xaxis2.title.text == "Observed (MG)"
    volume = next(trace for trace in figure.data if trace.mode == "markers" and trace.xaxis == "x2")
    np.testing.assert_allclose(volume.x, [observed[-3:].sum() * 300 * 7.48051948051948 / 1_000_000])


def test_dashboard_embeds_notebook_fit_with_event_windows(tmp_path, canonical):
    scope = canonical
    frame = scope["df"]
    fit_cell = next("".join(cell["source"])
                    for cell in json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]
                    if "fit_plot = plot_timeseries(" in "".join(cell["source"]))
    scope["prediction"] = pd.DataFrame({"rdii_cfs": frame.stormflow_cfs * 0.9})
    with patch("plotly.basedatatypes.BaseFigure.show"):
        exec(compile(fit_cell, str(NOTEBOOK), "exec"), scope)

    figure = scope["fit_plot"]
    events = scope["events"]
    assert len(figure.layout.shapes) == len(events)
    assert [a.text for a in figure.layout.annotations][2:] == [f"E{id_}" for id_ in events.event_id]
    for shape, event in zip(figure.layout.shapes, events.itertuples()):
        assert (shape.x0, shape.x1) == (event.start, event.end)
        assert shape.yref == "paper" and shape.fillcolor == "seagreen"

    predictions = frame.rename(columns={"stormflow_cfs": "observed_cfs"}).assign(
        simulated_cfs=scope["prediction"].rdii_cfs,
    )
    with patch.object(type(figure), "to_html", autospec=True, side_effect=type(figure).to_html) as to_html:
        dashboard = write_calibration_dashboard(
            tmp_path, predictions, pd.DataFrame({"R": [0.2]}), hydrology="RTK", optimizer="DE",
            seconds=1, evaluations=1, calibration_figure=figure,
        )
    assert any(call.args[0] is figure for call in to_html.call_args_list)
    html = dashboard.read_text(encoding="utf-8")
    assert "calibration_observed_vs_simulated.html" not in html
    assert "<iframe" not in html and "<script src=" not in html
    assert '"fillcolor":"seagreen"' in html
    assert all(f'"text":"E{id_}"' in html for id_ in events.event_id)


@pytest.mark.parametrize("shutdown_error", [False, True])
def test_report_package_keeps_only_dashboard_csvs_and_plot_images(tmp_path, shutdown_error):
    from contextlib import nullcontext
    from plotly.graph_objects import Figure

    frame = pd.DataFrame({
        "datetime": pd.date_range("2023-01-01", periods=12, freq="5min"),
        "event_id": 1, "rainfall_in": 0.1, "observed_cfs": np.arange(1., 13.),
        "simulated_cfs": np.arange(2., 14.), "is_calibration": True, "is_validation": False,
    })
    def save_jpegs(figures, files, **kwargs):
        assert len(figures) == len(files) == 4
        for file in files:
            file.write_bytes(b"\xff\xd8jpeg fixture\xff\xd9")
        if shutdown_error:
            raise RuntimeError("Couldn't close or kill browser subprocess")

    warning = pytest.warns(RuntimeWarning, match="Kaleido") if shutdown_error else nullcontext()
    with patch("plotly.io.write_images", side_effect=save_jpegs, create=True) as batch, warning:
        dashboard = write_calibration_dashboard(
            tmp_path, frame, pd.DataFrame({"R": [0.2]}), hydrology="RTK", optimizer="DE",
            seconds=1, evaluations=1, progress=pd.DataFrame({"evaluations": [1], "rmse": [1.0]}),
            flow_basis="rdii", report_plots={"detected_events": Figure()},
            dashboard_title="Example SWMM & RDII",
        )
    batch.assert_called_once()
    assert {p.name for p in tmp_path.glob("*.html")} == {"dashboard.html"}
    assert {p.name for p in tmp_path.iterdir() if p.is_dir()} == {"plots"}
    assert {p.stem for p in (tmp_path / "plots").glob("*.jpg")} == {
        "detected_events", "calibration_fit", "convergence", "event_agreement",
    }
    html = dashboard.read_text(encoding="utf-8")
    assert "data:text/csv;base64," in html
    assert "<title>Example SWMM &amp; RDII</title>" in html
    assert 'id="plot-detected_events"' in html
    assert 'id="performance"' not in html
    assert "<iframe" not in html and "<script src=" not in html


def test_notebook_event_csv_uses_saved_windows_directly(tmp_path, canonical, workflow_cells, capsys):
    scope = canonical
    frame = scope["df"]
    csv = tmp_path / "events.csv"
    # Use export headers and a window with no rain to verify CSV selection bypasses the rain filter.
    window = frame.iloc[:4]
    pd.DataFrame({"event_id": [27], "start": [window.datetime.iloc[0]],
                  "end": [window.datetime.iloc[-1]]}).to_csv(csv, index=False)
    cell = workflow_cells[-1].replace('EVENTS_CSV = r""', f"EVENTS_CSV = {str(csv)!r}")
    with patch("plotly.basedatatypes.BaseFigure.show"), patch("sparsehydro.events.detect_events") as detect:
        scope["detect_events"] = detect
        exec(compile(cell, str(NOTEBOOK), "exec"), scope)
    assert str(tmp_path) not in capsys.readouterr().out
    detect.assert_not_called()
    assert scope["candidates"] is None
    event, = scope["selected"]
    assert event.event_id == 27 and event.total_rain == 0
    assert event.peak_flow == pytest.approx(window.stormflow.clip(lower=0).max())
    assert frame.loc[frame.is_calibration, "event_id"].tolist() == [27] * 4


def test_unit_hydrograph_period_dropdown_and_linear_triangles():
    from sparsehydro.visualization.experiment_dashboard import plot_period_unit_hydrographs

    parameters = pd.DataFrame({
        "period": ["winter", "winter", "summer"], "Pathway": ["short", "long", "short"],
        "R": [0.2, 0.4, 0.3], "T": [2, 4, 3], "K": [2, 4, 1],
    })
    figure = plot_period_unit_hydrographs(parameters)
    assert [trace.name for trace in figure.data] == ["Short", "Long", "Composite", "Short"]
    assert [trace.visible for trace in figure.data] == [True, True, True, False]
    composite = figure.data[2]
    assert list(composite.x) == [0, 2, 4, 6, 20]
    assert composite.y == pytest.approx([0, .4 / 6 + .02, .2 / 6 + .04, .035, 0])
    assert list(figure.data[1].x) == [0, 4, 20]
    assert list(figure.layout.xaxis.range) == [0, 20]
    assert figure.layout.xaxis.type == "linear"
    for row, trace in zip(parameters.itertuples(), (t for t in figure.data if t.name != "Composite")):
        assert trace.x[-1] * trace.y[1] / 2 == pytest.approx(row.R)
    buttons = figure.layout.updatemenus[0].buttons
    assert [button.label for button in buttons] == ["Winter", "Summer"]
    assert list(buttons[1].args[0]["visible"]) == [False, False, False, True]
    assert list(buttons[1].args[1]["xaxis.range"]) == [0, 6]
    assert figure.layout.title.text == "RTK Unit Hydrographs — Winter"
