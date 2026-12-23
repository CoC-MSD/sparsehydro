"""Build a single HTML dashboard from completed experiment artifacts."""

from __future__ import annotations

import json
from base64 import b64encode
import re
from html import escape
from pathlib import Path
from tempfile import TemporaryDirectory
from warnings import warn

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
from plotly.subplots import make_subplots

from .report import report_figure


COLORS = ("#636efa", "#00cc96", "#ffa15a", "#ab63fa", "#19d3f3", "#ef553b")
DASHES = ("solid", "dash", "dot", "dashdot", "longdash", "longdashdot")


def _progress_series(path: Path) -> tuple[list[float], list[float], list[float] | None]:
    """Read evaluation and RMSE series from a progress artifact.

    :param path: Progress HTML path, optionally accompanied by a CSV peer.
    :type path: pathlib.Path
    :returns: Evaluation counts, corresponding RMSE values, and optional elapsed seconds.
    :raises ValueError: If neither CSV nor HTML contains readable progress data.
    """
    csv_path = path.with_suffix(".csv")
    if csv_path.exists():
        frame = pd.read_csv(csv_path)
        seconds = frame.seconds.tolist() if "seconds" in frame else None
        return frame.evaluations.tolist(), frame.rmse.tolist(), seconds
    text = path.read_text(encoding="utf-8")
    match = re.search(r'"x":(\[[^\]]*\]),"y":(\[[^\]]*\])', text)
    if not match:
        raise ValueError(f"Could not read progress data from {path}")
    return json.loads(match.group(1)), json.loads(match.group(2)), None


def _slug(hydrology: str, optimizer: str) -> str:
    """Return the progress-artifact slug for a model and optimizer.

    :param hydrology: Hydrologic model name.
    :type hydrology: str
    :param optimizer: Optimizer name.
    :type optimizer: str
    :returns: Lowercase underscore-separated artifact stem.
    :rtype: str
    """
    return re.sub(r"[^a-z0-9]+", "_", f"{hydrology}_{optimizer}".lower()).strip("_")


def _validation_events(metrics: pd.DataFrame) -> list[str]:
    """Extract held-out event identifiers from metric split names.

    :param metrics: Experiment metric records containing a ``split`` column.
    :type metrics: pandas.DataFrame
    :returns: Event identifiers in first-occurrence order.
    :rtype: list[str]
    """
    prefix = "validation_"
    return [
        str(split)[len(prefix):]
        for split in metrics.split.drop_duplicates()
        if str(split).startswith(prefix)
    ]


def _event_label(event_ids: list[str]) -> str:
    """Format validation event identifiers for dashboard prose.

    :param event_ids: Held-out event identifiers.
    :type event_ids: list[str]
    :returns: Joined identifiers or a generic fallback label.
    :rtype: str
    """
    return " + ".join(event_ids) if event_ids else "held-out events"


def _progress_plot(metrics: pd.DataFrame, progress_dir: Path, flow_unit: str = "CFS") -> go.Figure:
    """Build the combined calibration-convergence figure.

    :param metrics: Experiment metrics with model and optimizer columns.
    :type metrics: pandas.DataFrame
    :param progress_dir: Directory containing per-case progress artifacts.
    :type progress_dir: pathlib.Path
    :returns: Plotly convergence figure.
    :rtype: plotly.graph_objects.Figure
    """
    figure = go.Figure()
    cases = metrics[metrics.split.eq("calibration")].drop_duplicates("experiment")
    hydrologies = cases.hydrology.drop_duplicates().tolist()
    optimizers = cases.optimizer.drop_duplicates().tolist()
    hydro_colors = {name: COLORS[index % len(COLORS)] for index, name in enumerate(hydrologies)}
    optimizer_dashes = {name: DASHES[index % len(DASHES)] for index, name in enumerate(optimizers)}
    elapsed = []
    for row in cases.itertuples(index=False):
        path = progress_dir / f"{_slug(row.hydrology, row.optimizer)}.html"
        if not path.exists() and not path.with_suffix(".csv").exists():
            continue
        evaluations, rmse, seconds = _progress_series(path)
        elapsed.append(seconds)
        figure.add_trace(go.Scatter(
            x=evaluations, y=rmse, mode="lines+markers",
            customdata=None if seconds is None else list(zip(evaluations, seconds)),
            name=f"{row.hydrology} · {row.optimizer}",
            legendgroup=row.hydrology,
            line={
                "color": hydro_colors[row.hydrology],
                "dash": optimizer_dashes[row.optimizer],
                "width": 2,
            },
            hovertemplate=(
                f"{row.hydrology} · {row.optimizer}<br>"
                + ("Evaluations: %{x:,.0f}<br>" if seconds is None else
                   "Evaluations: %{customdata[0]:,.0f}<br>Elapsed: %{customdata[1]:.2f} s<br>")
                + f"RMSE: %{{y:.4f}} {flow_unit}<extra></extra>"
            ),
        ))
    figure.update_layout(
        title="Calibration Convergence — All Methods",
        xaxis_title="Model evaluations",
        yaxis_title=f"RMSE ({flow_unit} — lower is better)",
        hovermode="x unified",
        legend={"orientation": "h", "y": -0.22, "x": 0.5, "xanchor": "center"},
        height=620,
    )
    if elapsed and all(series is not None for series in elapsed):
        figure.update_layout(updatemenus=[dict(type="buttons", buttons=[
            dict(label="Model evaluations", method="update",
                 args=[{"x": [list(trace.x) for trace in figure.data]}, {"xaxis.title.text": "Model evaluations"}]),
            dict(label="Elapsed time", method="update",
                 args=[{"x": elapsed}, {"xaxis.title.text": "Elapsed time (s)"}]),
        ])])
    return figure


def _rmse_plot(metrics: pd.DataFrame, flow_unit: str = "CFS") -> go.Figure:
    """Build paired calibration and validation RMSE bar charts.

    :param metrics: Experiment metrics containing RMSE and run metadata.
    :type metrics: pandas.DataFrame
    :returns: Plotly comparison figure.
    :rtype: plotly.graph_objects.Figure
    """
    event_label = _event_label(_validation_events(metrics))
    splits = ("calibration", "validation") if metrics.split.eq("validation").any() else ("calibration",)
    optimizers = metrics.optimizer.drop_duplicates().tolist()
    optimizer_colors = {
        name: COLORS[index % len(COLORS)] for index, name in enumerate(optimizers)
    }
    figure = make_subplots(
        rows=1, cols=len(splits),
        subplot_titles=("Calibration RMSE", f"Validation RMSE — {event_label}"),
        horizontal_spacing=0.12,
    )
    for optimizer in optimizers:
        for col, split in enumerate(splits, start=1):
            subset = metrics[metrics.split.eq(split) & metrics.optimizer.eq(optimizer)]
            figure.add_trace(go.Bar(
                x=subset.hydrology, y=subset.rmse, name=optimizer,
                legendgroup=f"{split}-{optimizer}", legend=f"legend{col if col > 1 else ''}",
                showlegend=True, marker_color=optimizer_colors[optimizer],
                customdata=subset[["evaluations", "seconds"]],
                hovertemplate=(
                    f"%{{x}}<br>RMSE: %{{y:.4f}} {flow_unit}<br>"
                    "Evaluations: %{customdata[0]:,.0f}<br>"
                    "Runtime: %{customdata[1]:.1f} s<extra></extra>"
                ),
            ), row=1, col=col)
    for col in range(1, len(splits) + 1):
        figure.update_yaxes(title=f"RMSE ({flow_unit} — lower is better)", rangemode="tozero", row=1, col=col)
        figure.update_xaxes(tickangle=-22, row=1, col=col)
    figure.update_layout(
        barmode="group", height=520,
        legend={
            "orientation": "h", "y": -0.30, "x": 0.22, "xanchor": "center",
            "title": {"text": "Calibration"},
        },
        legend2={
            "orientation": "h", "y": -0.30, "x": 0.78, "xanchor": "center",
            "title": {"text": "Validation"},
        },
    )
    return figure


def _plot_html(figure: go.Figure, include_js: bool = False) -> str:
    """Apply dashboard styling and serialize a Plotly figure.

    :param figure: Figure to style and serialize.
    :type figure: plotly.graph_objects.Figure
    :param include_js: Whether to embed the Plotly runtime in this fragment.
    :type include_js: bool
    :returns: Embeddable HTML fragment.
    :rtype: str
    """
    figure.update_layout(
        paper_bgcolor="#ffffff", plot_bgcolor="#f8fafc",
        font={"family": "Roboto, Arial, sans-serif", "color": "#24313f", "size": 13},
        title={"font": {"size": 20}},
        margin={"l": 72, "r": 30, "t": 72, "b": 105},
        xaxis={"gridcolor": "#dfe5eb", "zerolinecolor": "#c8d0d8"},
        yaxis={"gridcolor": "#dfe5eb", "zerolinecolor": "#c8d0d8"},
    )
    return figure.to_html(
        full_html=False,
        include_plotlyjs=include_js,
        config={"displaylogo": False, "responsive": True},
    )


def _metrics_table(metrics: pd.DataFrame) -> str:
    """Render calibration and validation metrics as an HTML table.

    :param metrics: Experiment metrics for both aggregate splits.
    :type metrics: pandas.DataFrame
    :returns: HTML table ordered by validation RMSE.
    :rtype: str
    """
    cal = metrics[metrics.split.eq("calibration")][[
        "experiment", "hydrology", "optimizer", "rmse", "nash_sutcliffe",
        "kge", "evaluations", "seconds",
    ]].rename(columns={
        "rmse": "cal_rmse", "nash_sutcliffe": "cal_nse", "kge": "cal_kge",
    })
    val = metrics[metrics.split.eq("validation")][[
        "experiment", "rmse", "nash_sutcliffe", "kge",
    ]].rename(columns={
        "rmse": "val_rmse", "nash_sutcliffe": "val_nse", "kge": "val_kge",
    })
    if val.empty:
        return cal.drop(columns="experiment").sort_values("cal_rmse").rename(columns={
            "hydrology": "Hydrologic model", "optimizer": "Optimizer",
            "cal_rmse": "Calibration RMSE", "cal_nse": "Calibration NSE",
            "cal_kge": "Calibration KGE", "evaluations": "Evaluations", "seconds": "Seconds",
        }).to_html(index=False, float_format=lambda value: f"{value:.3f}")
    table = cal.merge(val, on="experiment").sort_values("val_rmse")
    rows = []
    for row in table.itertuples(index=False):
        rows.append(
            "<tr>"
            f"<td>{escape(row.hydrology)}</td><td>{escape(row.optimizer)}</td>"
            f"<td>{row.cal_rmse:.3f}</td><td>{row.val_rmse:.3f}</td>"
            f"<td>{row.val_nse:.3f}</td><td>{row.val_kge:.3f}</td>"
            f"<td>{int(row.evaluations):,}</td><td>{row.seconds:.1f}</td>"
            "</tr>"
        )
    return (
        '<div class="table-wrap"><table><thead><tr>'
        '<th>Hydrologic model</th><th>Optimizer</th><th>Calibration RMSE</th>'
        '<th>Validation RMSE</th><th>Validation NSE</th><th>Validation KGE</th>'
        '<th>Evaluations</th><th>Seconds</th></tr></thead><tbody>'
        + "".join(rows) + "</tbody></table></div>"
    )


def _msdgc_table(path: Path) -> str:
    """Render optional MSDGC agreement metrics as an HTML table.

    :param path: MSDGC agreement-summary CSV path.
    :type path: pathlib.Path
    :returns: HTML table or a missing-artifact message.
    :rtype: str
    """
    if not path.exists():
        return '<p class="muted">MSDGC event metrics were not generated.</p>'
    frame = pd.read_csv(path)
    pivot = frame.pivot(index="experiment", columns="metric", values="ccc")
    rows = []
    for experiment, row in pivot.sort_values("cinci_score", ascending=False).iterrows():
        hydro = experiment.split(" / ")[0]
        rows.append(
            f"<tr><td>{escape(hydro)}</td><td>{row.conveyance:.3f}</td>"
            f"<td>{row.storage:.3f}</td><td>{row.treatment:.3f}</td>"
            f"<td>{row.cinci_score:.3f}</td></tr>"
        )
    return (
        '<div class="table-wrap"><table><thead><tr><th>Model</th>'
        '<th>Conveyance CCC</th><th>Storage CCC</th><th>Treatment CCC</th>'
        '<th>Cinci score</th></tr></thead><tbody>' + "".join(rows) + "</tbody></table></div>"
    )


def plot_period_unit_hydrographs(parameters: pd.DataFrame, *, report_style: bool = False) -> go.Figure:
    """Plot the R-weighted RTK triangles on a linear hours axis for each period.

    :param report_style: Use report typography and spacing.
    """
    figure = go.Figure()
    periods = {}
    for period, rows in parameters.groupby("period", sort=False):
        label = str(period).replace("_", " ").title()
        periods[period] = (label, float((rows["T"] * (1 + rows["K"])).max()))
        for index, (_, row) in enumerate(rows.iterrows()):
            end = float(row["T"] * (1 + row["K"]))
            pathway = row.get("Pathway", row.get("pathway", f"Pathway {index + 1}"))
            figure.add_scatter(
                x=[0, row["T"], end], y=[0, 2 * row["R"] / end, 0],
                mode="lines", name=str(pathway).replace("_", " ").title(),
                line={"color": COLORS[index % len(COLORS)]},
                visible=len(periods) == 1, meta=str(period),
                hovertemplate="%{x:.3g} hr<br>%{y:.4g} 1/hr",
            )

        if len(rows) > 1:
            triangles = figure.data[-len(rows):]
            hours = sorted({x for trace in triangles for x in trace.x})
            response = sum(np.interp(hours, trace.x, trace.y, right=0) for trace in triangles)
            figure.add_scatter(x=hours, y=response, mode="lines", name="Composite",
                               line=dict(color="#172554", width=3, dash="dash"),
                               visible=len(periods) == 1, meta=str(period))

    title = "RTK Unit Hydrographs"
    figure.update_layout(title=title, xaxis_title="Time (Hours)", xaxis_type="linear",
                         yaxis_title="Response (1/hr)", hovermode="closest")
    if periods:
        label, end = next(iter(periods.values()))
        figure.update_layout(title=f"{title} — {label}", xaxis_range=[0, end])
    if len(periods) > 1:
        buttons = [
            dict(label=label, method="update",
                 args=[{"visible": [trace.meta == str(period) for trace in figure.data]},
                       {"title.text": f"{title} — {label}", "xaxis.range": [0, end],
                        "yaxis.autorange": True}])
            for period, (label, end) in periods.items()
        ]
        figure.update_layout(updatemenus=[dict(x=1, xanchor="right", y=1.15, buttons=buttons)])
    return report_figure(figure) if report_style else figure


def write_calibration_dashboard(
    output, predictions, parameters, *, hydrology, optimizer, seconds, evaluations,
    progress=None, objective="RMSE", unit_hydrographs=None, flow_basis=None,
    flow_units="cfs", rainfall_units="in", calibration_figure=None, report_plots=None, event_figure=None,
    dashboard_title="SparseHydro Experiment Results", report_style: bool = False, dashboard_path=None,
) -> Path:
    """Export a fitted experiment using the standard dashboard layout.

    :param output: Artifact directory.
    :param predictions: Aligned datetime, rainfall_in, observed_cfs,
        simulated_cfs, is_calibration, and is_validation columns. Optional
        event_id identifies storm windows.
    :param parameters: Fitted parameter table shown first.
    :param hydrology: Model display name.
    :param optimizer: Calibration method display name.
    :param seconds: Calibration wall time.
    :param evaluations: Number of candidates considered.
    :param progress: Optional evaluations and rmse columns, where rmse holds
        the best calibration objective at each checkpoint.
    :param objective: Name of the calibration objective.
    :param unit_hydrographs: Optional Plotly figure of fitted unit responses.
    :param dashboard_path: Standalone HTML destination. Report-style JPEGs are saved alongside it.
    :param flow_basis: Optional event diagnostics flow basis, e.g. rdii.
    :param flow_units: Display and CSV flow units. Inputs and progress RMSE are in CFS.
    :param rainfall_units: Display and CSV rainfall units. Input depths are in inches.
    :param calibration_figure: Optional prebuilt full-record calibration plot to embed unchanged.
    :param report_plots: Optional mapping of JPEG names to additional figures. Enables flat report exports and JPEGs.
    :param dashboard_title: Title shown in the page and browser tab.
    :param report_style: Export report-styled JPGs alongside the dashboard.
    :returns: Path to the HTML dashboard.
    """
    from ..calibration.objectives import KGE, NashSutcliffe, RMSE
    from ..data.units import CFS_TO_FLOW, INCHES_TO_RAIN
    from .one_one_plots import event_diagnostics, make_figure, summarize
    from .timeseries import plot_timeseries

    flow_factor = CFS_TO_FLOW[flow_units]
    rain_factor = INCHES_TO_RAIN[rainfall_units]
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    frame = predictions.copy()
    frame["datetime"] = pd.to_datetime(frame.datetime)
    report = frame.copy()
    report[["observed_cfs", "simulated_cfs"]] *= flow_factor
    report["rainfall_in"] *= rain_factor
    report.rename(columns={
        "observed_cfs": f"observed_{flow_units}", "simulated_cfs": f"simulated_{flow_units}",
        "rainfall_in": f"rainfall_{rainfall_units}",
    }).to_csv(output / "predictions.csv", index=False)
    parameters.to_csv(output / "parameters.csv", index=False)
    experiment = f"{hydrology} / {optimizer}"
    events = (frame.loc[frame.is_validation, "event_id"].drop_duplicates().tolist()
              if "event_id" in frame else [])
    splits = {"calibration": frame.is_calibration}
    if frame.is_validation.any():
        splits["validation"] = frame.is_validation
        splits.update({f"validation_{event}": frame.is_validation & frame.event_id.eq(event)
                       for event in events})
    rows = []
    for split, mask in splits.items():
        observed, simulated = frame.loc[mask, ["observed_cfs", "simulated_cfs"]].to_numpy().T
        rows.append(dict(experiment=experiment, hydrology=hydrology, optimizer=optimizer,
                         split=split, evaluations=evaluations, seconds=seconds, budget=evaluations,
                         rmse=RMSE().evaluate(observed, simulated) * flow_factor, flow_units=flow_units,
                         nash_sutcliffe=NashSutcliffe().evaluate(observed, simulated),
                         kge=KGE().evaluate(observed, simulated)))
    pd.DataFrame(rows).to_csv(output / "metrics.csv", index=False)
    flat = report_plots is not None or report_style or dashboard_path is not None
    if progress is not None:
        directory = output if flat else output / "progress"
        directory.mkdir(exist_ok=True)
        progress.assign(rmse=progress.rmse * flow_factor).to_csv(directory / f"{_slug(hydrology, optimizer)}.csv", index=False)
    views = {"calibration": [("Full Record", frame)]}
    if "validation" in splits:
        views["validation"] = [(f"Held-Out Event {event}", frame.loc[splits[f"validation_{event}"]])
                               for event in events] or [("Held-Out Data", frame.loc[frame.is_validation])]
    hydrographs = {}
    # Preserve the notebook figures while avoiding a WebGL requirement in the report.
    report_plots = dict(report_plots or {})
    for name, fig in report_plots.items():
        if any(trace.type == "scattergl" for trace in fig.data):
            spec = fig.to_dict()
            for trace in spec["data"]:
                if trace["type"] == "scattergl":
                    trace["type"] = "scatter"
            report_plots[name] = go.Figure(spec, skip_invalid=True)
    images = dict(report_plots)
    for split, panels in views.items():
        figures = []
        for index, (title, part) in enumerate(panels):
            if split == "calibration" and calibration_figure is not None:
                figure = calibration_figure
            else:
                figure = plot_timeseries(part.datetime, part.rainfall_in * rain_factor,
                                         part.observed_cfs * flow_factor, part.simulated_cfs * flow_factor,
                                         title=title, rainfall_label=f"Rainfall depth ({rainfall_units})",
                                         flow_label=f"Flow ({flow_units.upper()})")
            figures.append(figure)
            images[f"{split}_fit" if len(panels) == 1 else f"{split}_fit_{index + 1}"] = figure
        hydrographs[split] = "".join(figure.to_html(full_html=False, include_plotlyjs=False) for figure in figures)
        if not flat:
            (output / f"{split}_observed_vs_simulated.html").write_text(
                figures[0].to_html(full_html=False, include_plotlyjs=True)
                + "".join(_plot_html(figure) for figure in figures[1:]), encoding="utf-8",
            )
    event_plots = {}
    if flow_basis is not None and "event_id" in frame and frame.event_id.gt(0).any():
        step = frame.datetime.diff().dropna().dt.total_seconds()
        if step.empty or not step.eq(step.iloc[0]).all() or step.iloc[0] <= 0:
            raise ValueError("Event diagnostics require a regular increasing timestep")
        diagnostics = event_diagnostics(frame.rename(columns={"simulated_cfs": experiment}),
                                        experiment, validation_event_ids=tuple(events),
                                        step_minutes=step.iloc[0] / 60, sample_kind="interval-start",
                                        flow_basis=flow_basis, allow_coarse=True, on_invalid="flag")
        directory = output if flat else output / "msdgc"
        directory.mkdir(exist_ok=True)
        summary = summarize(diagnostics)
        summary.loc[summary.split.eq("calibration")].to_csv(directory / "msdgc_agreement_summary.csv", index=False)
        agreement = event_figure if event_figure is not None else make_figure(diagnostics, experiment, flow_units=flow_units)
        event_plots[experiment] = _plot_html(agreement)
        images["event_agreement"] = agreement
        if not flat:
            agreement.write_html(directory / f"msdgc_one_to_one_{_slug(hydrology, optimizer)}.html", include_plotlyjs=True)
    return build_dashboard(
        output, show_parameters=True, objective=objective, unit_hydrographs=unit_hydrographs,
        hydrographs=hydrographs, event_plots=event_plots, report_plots=report_plots,
        images=images if flat else None, dashboard_title=dashboard_title, report_style=report_style,
        dashboard_path=dashboard_path,
    )


def _saved_plot(path: Path) -> str:
    """Read a legacy Plotly artifact and reuse the dashboard's inline runtime."""
    text = path.read_text(encoding="utf-8")
    body = re.search(r"<body[^>]*>(.*)</body>", text, re.I | re.S)
    return re.sub(r"<script[^>]*src=[^>]*>\s*</script>", "", body[1] if body else text, flags=re.I)


def _plot_views(group, plots):
    """Render inline figures with a selector when there is more than one view."""
    options = "".join(f'<option value="{index}">{escape(label)}</option>'
                      for index, label in enumerate(plots))
    selector = (f'<select data-plot-selector="{group}" aria-label="Select {group} plot">{options}</select>'
                if len(plots) > 1 else "")
    panels = "".join(f'<div data-plot-group="{group}"{" hidden" if index else ""}>{plot}</div>'
                     for index, plot in enumerate(plots.values()))
    return selector + panels


def build_dashboard(output: Path, *, show_parameters: bool = False,
                    objective: str = "RMSE", unit_hydrographs: go.Figure | None = None,
                    hydrographs=None, event_plots=None, report_plots=None, images=None,
                    dashboard_title="SparseHydro Experiment Results", report_style: bool = False, dashboard_path=None) -> Path:
    """Create an HTML dashboard from standardized experiment artifacts.

    The directory must contain ``metrics.csv`` and the comparison/progress
    artifacts produced by the experiment workflow. MSDGC artifacts are optional.

    :param output: Experiment artifact directory and dashboard destination.
    :type output: pathlib.Path
    :param show_parameters: Show parameters.csv before performance panels.
    :param objective: Label for the calibration objective.
    :param unit_hydrographs: Optional fitted unit hydrograph overlay.
    :param dashboard_path: Standalone HTML destination. Report-style JPEGs are saved alongside it.
    :param report_style: Apply report styling to the exported JPGs.
    :returns: Path to the generated ``dashboard.html``.
    :rtype: pathlib.Path
    :raises FileNotFoundError: If the required metrics file is absent.
    """
    output = Path(output)
    metrics = pd.read_csv(output / "metrics.csv")
    flow_unit = metrics["flow_units"].iloc[0].upper() if "flow_units" in metrics else "CFS"
    calibration = metrics[metrics.split.eq("calibration")]
    validation = metrics[metrics.split.eq("validation")]
    best_cal = calibration.loc[calibration.rmse.idxmin()]
    event_ids = _validation_events(metrics)
    event_label = _event_label(event_ids)
    validation_label = validation_stats = ""
    if not validation.empty:
        best_val = validation.loc[validation.rmse.idxmin()]
        optimizers = validation.optimizer.drop_duplicates().tolist()
        standard_optimizer = "DE" if "DE" in optimizers else optimizers[0]
        standard_val = validation[validation.optimizer.eq(standard_optimizer)]
        best_standard = standard_val.loc[standard_val.rmse.idxmin()]
        validation_label = f" · validation {escape(event_label)}"
        validation_stats = f"""
<div class="stat"><div class="label">Best validation RMSE</div><div class="value">{best_val.rmse:.3f}</div><div class="detail">{escape(best_val.hydrology)} · {escape(best_val.optimizer)} · {escape(flow_unit)}</div></div>
<div class="stat"><div class="label">Best {escape(standard_optimizer)} validation RMSE</div><div class="value">{best_standard.rmse:.3f}</div><div class="detail">{escape(best_standard.hydrology)} · {escape(flow_unit)}</div></div>"""
    budgets = sorted(calibration.budget.dropna().unique()) if "budget" in calibration else []
    budget_label = " / ".join(f"{int(value):,}" for value in budgets) or "Recorded"
    msdgc_path = (output if images is not None else output / "msdgc") / "msdgc_agreement_summary.csv"
    msdgc = pd.read_csv(msdgc_path) if msdgc_path.exists() else pd.DataFrame()
    best_cinci = None if msdgc.empty else msdgc[msdgc.metric.eq("cinci_score")].sort_values("ccc").iloc[-1]

    progress_figure = _progress_plot(metrics, output if images is not None else output / "progress", flow_unit)
    scores = np.asarray([score for trace in progress_figure.data for score in trace.y], dtype=float)
    progress_figure.update_yaxes(
        title=f"{objective} ({flow_unit} — lower is better)",
        type="linear" if (scores[np.isfinite(scores)] <= 0).any() else "log",
    )
    progress = _plot_html(progress_figure, include_js=True)
    unit_panel = (f'<section class="panel" id="unit-hydrographs">{_plot_html(unit_hydrographs)}</section>'
                  if unit_hydrographs is not None else "")
    unit_link = '<a href="#unit-hydrographs">Unit hydrographs</a>' if unit_panel else ""
    parameter_panel = ""
    convergence_table = ""
    if (output / "convergence.csv").exists():
        convergence = pd.read_csv(output / "convergence.csv")
        convergence.columns = [name.replace("_", " ").capitalize() for name in convergence]
        convergence_table = (
            '<h2>Convergence across seeds</h2><div class="table-wrap">'
            + convergence.to_html(index=False, border=0, float_format=lambda value: f"{value:.5g}")
            + "</div><p>Final-fifth gain measures late improvement, not global optimality.</p>"
        )
    if show_parameters:
        parameters = pd.read_csv(output / "parameters.csv")
        parameter_panel = (
            '<section class="panel" id="parameters"><h2>Fitted parameters</h2><div class="table-wrap">'
            + parameters.to_html(index=False, border=0, float_format=lambda value: f"{value:.6g}")
            + "</div></section>"
        )
    rmse_figure = _rmse_plot(metrics, flow_unit) if calibration.experiment.nunique() > 1 else None
    performance_link = '<a href="#performance">Performance</a>' if rmse_figure is not None else ""
    performance = (f'<section class="panel" id="performance">{_plot_html(rmse_figure)}</section>'
                   if rmse_figure is not None else "")
    cinci_value = "—" if best_cinci is None else f"{best_cinci.ccc:.3f}"
    cinci_name = "Not generated" if best_cinci is None else best_cinci.experiment.split(" / ")[0]
    if hydrographs is None:
        hydrographs = {split: _saved_plot(path)
                       for split in ("calibration", "validation")
                       if (path := output / f"{split}_observed_vs_simulated.html").is_file()}
    if event_plots is None:
        event_plots = {path.stem.removeprefix("msdgc_one_to_one_").replace("_", " ").title(): _saved_plot(path)
                       for path in sorted((output / "msdgc").glob("msdgc_one_to_one_*.html"))
                       if not path.stem.endswith("all_de")}
    hydrograph_views = _plot_views("hydrograph", {key.capitalize(): plot for key, plot in hydrographs.items()})
    event_views = _plot_views("event", event_plots)
    titles = {"disaggregation": "Dry-weather flow separation", "detected_events": "Event detection"}
    additional = "".join(
        f'<section class="panel" id="plot-{escape(name)}"><h2>{escape(titles.get(name, name))}</h2>{_plot_html(figure)}</section>'
        for name, figure in (report_plots or {}).items()
    )
    additional_links = "".join(
        f'<a href="#plot-{escape(name)}">{escape(titles.get(name, name.replace("_", " ").title()))}</a>'
        for name in (report_plots or {})
    )
    downloads = []
    for name in ("metrics", "parameters", "predictions"):
        csv_path = output / f"{name}.csv"
        if csv_path.is_file():
            data = b64encode(csv_path.read_bytes()).decode("ascii")
            downloads.append(f'<a download="{name}.csv" href="data:text/csv;base64,{data}">{name.title()} CSV</a>')
    html = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{escape(dashboard_title)}</title>
<style>
:root{{--bg:#e8ecef;--panel:#fff;--ink:#24313f;--muted:#647282;--line:#d8dee5;--accent:#2563eb}}
*{{box-sizing:border-box}} body{{margin:0;background:var(--bg);color:var(--ink);font-family:Arial,sans-serif}}
.shell{{max-width:1656px;margin:auto;padding:30px}} header{{display:flex;justify-content:space-between;gap:24px;align-items:end;margin-bottom:22px}}
h1{{font-size:30px;margin:0 0 6px;font-weight:700}} h2{{font-size:20px;margin:0 0 16px}} p{{margin:0;color:var(--muted)}}
.nav{{display:flex;gap:14px;flex-wrap:wrap}} .nav a{{color:var(--ink);text-decoration:none;font-weight:500}}
.stats{{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:14px;margin-bottom:18px}}
.stat,.panel{{background:var(--panel);border:1px solid var(--line);border-radius:12px;box-shadow:0 3px 12px rgba(35,49,63,.06)}}
.stat{{padding:17px}} .label{{font-size:12px;text-transform:uppercase;letter-spacing:.06em;color:var(--muted)}}
.value{{font-size:26px;font-weight:700;margin:5px 0}} .detail{{font-size:13px;color:var(--muted)}}
.panel{{padding:20px;margin-bottom:18px}} .plot{{min-height:480px}} .table-wrap{{overflow-x:auto}}
table{{width:100%;border-collapse:collapse;font-size:13px}} th{{text-align:left;color:var(--muted);font-weight:500;background:#f4f6f8}}
th,td{{padding:11px 12px;border-bottom:1px solid var(--line);white-space:nowrap}} tbody tr:hover{{background:#f7f9fb}}
[data-plot-group]{{overflow-x:auto}}
.selector{{display:flex;gap:10px;align-items:center;margin-bottom:14px}} select{{font:inherit;padding:8px 10px;border:1px solid var(--line);border-radius:7px;background:white}}
.links{{display:flex;gap:14px;flex-wrap:wrap;margin-top:12px}} .links a{{color:var(--accent)}}
@media(max-width:900px){{.stats{{grid-template-columns:repeat(2,1fr)}}header{{display:block}}.nav{{margin-top:14px}}.shell{{padding:18px}}}}
@media(max-width:520px){{.stats{{grid-template-columns:1fr}}}}
</style></head><body><div class="shell">
<header><div><h1>{escape(dashboard_title)}</h1><p>{budget_label}-evaluation ceiling · {escape(objective)} calibration objective{validation_label}</p></div>
<nav class="nav"><a href="#events">1:1 plots</a>{unit_link}<a href="#convergence">Convergence</a>{performance_link}<a href="#hydrographs">Hydrographs</a>{additional_links}</nav></header>
{parameter_panel}
<section class="stats">
<div class="stat"><div class="label">Best calibration RMSE</div><div class="value">{best_cal.rmse:.3f}</div><div class="detail">{escape(best_cal.hydrology)} · {escape(best_cal.optimizer)} · {escape(flow_unit)}</div></div>
{validation_stats}
<div class="stat"><div class="label">Best event-agreement score</div><div class="value">{cinci_value}</div><div class="detail">{escape(cinci_name)}</div></div>
</section>
<section class="panel" id="convergence">{progress}{convergence_table}</section>
{additional}
{unit_panel}
<section class="panel" id="events"><h2>1:1 plots and event agreement</h2>{event_views}
{_msdgc_table(msdgc_path)}</section>
{performance}
<section class="panel"><h2>All experiment metrics</h2>{_metrics_table(metrics)}</section>
<section class="panel" id="hydrographs"><h2>Observed versus simulated</h2>
{hydrograph_views}</section>
<div class="links">{''.join(downloads)}</div>
</div><script>
document.querySelectorAll('[data-plot-selector]').forEach(select => {{
  select.addEventListener('change', () => {{
    document.querySelectorAll('[data-plot-group="' + select.dataset.plotSelector + '"]').forEach((plot, i) => {{
      plot.hidden = String(i) !== select.value;
      if (!plot.hidden) plot.querySelectorAll('.plotly-graph-div').forEach(g => Plotly.Plots.resize(g));
    }});
  }});
}});
</script></body></html>"""
    path = Path(dashboard_path) if dashboard_path is not None else output / "dashboard.html"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(html, encoding="utf-8")
    if images is not None and (dashboard_path is None or report_style):
        images = {**images, "convergence": progress_figure}
        if rmse_figure is not None:
            images["rmse"] = rmse_figure
        if unit_hydrographs is not None:
            if unit_hydrographs.layout.updatemenus and show_parameters and "period" in parameters:
                for period, rows in parameters.groupby("period"):
                    images["unit_" + re.sub(r"\W+", "_", str(period))] = plot_period_unit_hydrographs(rows)
            else:
                images["unit_hydrographs"] = unit_hydrographs
        directory = path.parent if dashboard_path is not None else output / "plots"
        directory.mkdir(exist_ok=True)
        if rmse_figure is None:
            (directory / "rmse.jpg").unlink(missing_ok=True)
        figures = [report_figure(fig, one_to_one=name == "event_agreement") if report_style else fig
                   for name, fig in images.items()]
        # One browser session per report. Stage files so old plots cannot mask a failed export.
        with TemporaryDirectory(dir=directory) as staging:
            files = [Path(staging) / f"{name}.jpg" for name in images]
            widths = [fig.layout.width if report_style else 1500 for fig in figures]
            heights = [fig.layout.height or 700 for fig in figures]
            try:
                if hasattr(pio, "write_images"):
                    pio.write_images(figures, files, width=widths, height=heights, scale=2)
                else:  # Plotly 5
                    for fig, file, width, height in zip(figures, files, widths, heights):
                        fig.write_image(file, width=width, height=height, scale=2)
            except RuntimeError as exc:
                if "Couldn't close or kill browser subprocess" not in str(exc) or not all(
                    file.is_file() and file.read_bytes().endswith(b"\xff\xd9") for file in files
                ):
                    raise
                warn("All JPEGs were written, but Kaleido could not shut down its browser.", RuntimeWarning)
            for file in files:
                file.replace(directory / file.name)
    return path
