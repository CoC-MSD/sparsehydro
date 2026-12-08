"""Build a single HTML dashboard from completed experiment artifacts."""

from __future__ import annotations

import json
import re
from html import escape
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots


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


def _progress_plot(metrics: pd.DataFrame, progress_dir: Path) -> go.Figure:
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
                + "RMSE: %{y:.4f} CFS<extra></extra>"
            ),
        ))
    figure.update_layout(
        title="Calibration convergence — all methods",
        xaxis_title="Model evaluations",
        yaxis_title="RMSE (CFS — lower is better)",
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


def _rmse_plot(metrics: pd.DataFrame) -> go.Figure:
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
                    "%{x}<br>RMSE: %{y:.4f} CFS<br>"
                    "Evaluations: %{customdata[0]:,.0f}<br>"
                    "Runtime: %{customdata[1]:.1f} s<extra></extra>"
                ),
            ), row=1, col=col)
    for col in range(1, len(splits) + 1):
        figure.update_yaxes(title="RMSE (CFS — lower is better)", rangemode="tozero", row=1, col=col)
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
    :param include_js: Whether to load Plotly from its CDN in this fragment.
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
        include_plotlyjs="cdn" if include_js else False,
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


def plot_period_unit_hydrographs(parameters: pd.DataFrame) -> go.Figure:
    """Overlay R-weighted RTK triangles with a compressed axis after one hour.

    :param parameters: One row per pathway and period, with period, R, T
        (hours), and K columns. Periods appear in input order.
    :returns: Interactive unit hydrograph figure in inverse hours.
    """
    figure = go.Figure()
    end = (parameters["T"] * (1 + parameters["K"])).max()
    tail_scale = 2 / (end - 1) if end > 3 else 1
    for period, rows in parameters.groupby("period", sort=False):
        runoff, peak, ratio = rows[["R", "T", "K"]].to_numpy(dtype=float).T
        base = peak * (1 + ratio)
        times = np.unique(np.r_[0, min(1, base.max()), peak, base])
        limbs = np.minimum(times[:, None] / peak, (base - times[:, None]) / (base - peak))
        ordinate = (limbs.clip(0) * (2 * runoff / base)).sum(axis=1)
        figure.add_scatter(
            x=np.minimum(times, 1) + np.maximum(times - 1, 0) * tail_scale,
            y=ordinate, customdata=times, mode="lines", name=str(period),
            hovertemplate="%{customdata:.3f} hr<br>%{y:.4g} 1/hr",
        )
    figure.update_layout(title="RTK unit hydrographs by period", xaxis_title="Hours", xaxis_type="linear",
                         yaxis_title="Response (1/hr)", hovermode="closest")
    if tail_scale < 1:
        tail_ticks = np.linspace(1, end, 5)[1:]
        figure.update_xaxes(
            title="Hours (compressed after 1 hour)", range=[0, 3],
            tickvals=np.r_[np.linspace(0, 1, 5), 1 + (tail_ticks - 1) * tail_scale],
            ticktext=[f"{hour:.3g}" for hour in np.r_[np.linspace(0, 1, 5), tail_ticks]],
        )
    return figure


def write_calibration_dashboard(
    output, predictions, parameters, *, hydrology, optimizer, seconds, evaluations,
    progress=None, objective="RMSE", unit_hydrographs=None, flow_basis=None,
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
    :param flow_basis: Optional event diagnostics flow basis, e.g. rdii.
    :returns: Path to the HTML dashboard.
    """
    from ..calibration.objectives import KGE, NashSutcliffe, RMSE
    from .one_one_plots import event_diagnostics, make_figure, summarize
    from .timeseries import plot_timeseries

    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    frame = predictions.copy()
    frame["datetime"] = pd.to_datetime(frame.datetime)
    frame.to_csv(output / "predictions.csv", index=False)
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
                         rmse=RMSE().evaluate(observed, simulated),
                         nash_sutcliffe=NashSutcliffe().evaluate(observed, simulated),
                         kge=KGE().evaluate(observed, simulated)))
    pd.DataFrame(rows).to_csv(output / "metrics.csv", index=False)
    if progress is not None:
        directory = output / "progress"
        directory.mkdir(exist_ok=True)
        progress.to_csv(directory / f"{_slug(hydrology, optimizer)}.csv", index=False)
    views = {"calibration": [("Full record", frame)]}
    if "validation" in splits:
        views["validation"] = [(f"Held-out event {event}", frame.loc[splits[f"validation_{event}"]])
                               for event in events] or [("Held-out data", frame.loc[frame.is_validation])]
    for split, panels in views.items():
        html = []
        for index, (title, part) in enumerate(panels):
            figure = plot_timeseries(part.datetime, part.rainfall_in, part.observed_cfs,
                                     part.simulated_cfs, title=title,
                                     rainfall_label="Rainfall depth (in)", flow_label="Flow (CFS)")
            html.append(figure.to_html(full_html=False, include_plotlyjs="cdn" if index == 0 else False))
        (output / f"{split}_observed_vs_simulated.html").write_text("".join(html), encoding="utf-8")
    if flow_basis is not None and "event_id" in frame and frame.event_id.gt(0).any():
        step = frame.datetime.diff().dropna().dt.total_seconds()
        if step.empty or not step.eq(step.iloc[0]).all() or step.iloc[0] <= 0:
            raise ValueError("Event diagnostics require a regular increasing timestep")
        diagnostics = event_diagnostics(frame.rename(columns={"simulated_cfs": experiment}),
                                        experiment, validation_event_ids=tuple(events),
                                        step_minutes=step.iloc[0] / 60, sample_kind="interval-start",
                                        flow_basis=flow_basis, allow_coarse=True, on_invalid="flag")
        directory = output / "msdgc"
        directory.mkdir(exist_ok=True)
        summary = summarize(diagnostics)
        summary.loc[summary.split.eq("calibration")].to_csv(directory / "msdgc_agreement_summary.csv", index=False)
        make_figure(diagnostics, experiment).write_html(
            directory / f"msdgc_one_to_one_{_slug(hydrology, optimizer)}.html", include_plotlyjs="cdn")
    return build_dashboard(output, show_parameters=True, objective=objective,
                           unit_hydrographs=unit_hydrographs)


def build_dashboard(output: Path, *, show_parameters: bool = False,
                    objective: str = "RMSE", unit_hydrographs: go.Figure | None = None) -> Path:
    """Create an HTML dashboard from standardized experiment artifacts.

    The directory must contain ``metrics.csv`` and the comparison/progress
    artifacts produced by the experiment workflow. MSDGC artifacts are optional.

    :param output: Experiment artifact directory and dashboard destination.
    :type output: pathlib.Path
    :param show_parameters: Show parameters.csv before performance panels.
    :param objective: Label for the calibration objective.
    :param unit_hydrographs: Optional fitted unit hydrograph overlay.
    :returns: Path to the generated ``dashboard.html``.
    :rtype: pathlib.Path
    :raises FileNotFoundError: If the required metrics file is absent.
    """
    output = Path(output)
    metrics = pd.read_csv(output / "metrics.csv")
    calibration = metrics[metrics.split.eq("calibration")]
    validation = metrics[metrics.split.eq("validation")]
    best_cal = calibration.loc[calibration.rmse.idxmin()]
    event_ids = _validation_events(metrics)
    event_label = _event_label(event_ids)
    validation_label = validation_stats = hydrograph_selector = ""
    if not validation.empty:
        best_val = validation.loc[validation.rmse.idxmin()]
        optimizers = validation.optimizer.drop_duplicates().tolist()
        standard_optimizer = "DE" if "DE" in optimizers else optimizers[0]
        standard_val = validation[validation.optimizer.eq(standard_optimizer)]
        best_standard = standard_val.loc[standard_val.rmse.idxmin()]
        validation_label = f" · validation {escape(event_label)}"
        validation_stats = f"""
<div class="stat"><div class="label">Best validation RMSE</div><div class="value">{best_val.rmse:.3f}</div><div class="detail">{escape(best_val.hydrology)} · {escape(best_val.optimizer)} · CFS</div></div>
<div class="stat"><div class="label">Best {escape(standard_optimizer)} validation RMSE</div><div class="value">{best_standard.rmse:.3f}</div><div class="detail">{escape(best_standard.hydrology)} · CFS</div></div>"""
        hydrograph_selector = f"""
<div class="selector"><label for="hydrograph-select">View</label><select id="hydrograph-select"><option value="calibration_observed_vs_simulated.html">Calibration — full timeseries</option><option value="validation_observed_vs_simulated.html">Validation — {escape(event_label)}</option></select></div>"""
    budgets = sorted(calibration.budget.dropna().unique()) if "budget" in calibration else []
    budget_label = " / ".join(f"{int(value):,}" for value in budgets) or "Recorded"
    msdgc_path = output / "msdgc" / "msdgc_agreement_summary.csv"
    msdgc = pd.read_csv(msdgc_path) if msdgc_path.exists() else pd.DataFrame()
    best_cinci = None if msdgc.empty else msdgc[msdgc.metric.eq("cinci_score")].sort_values("ccc").iloc[-1]

    progress_figure = _progress_plot(metrics, output / "progress")
    scores = np.asarray([score for trace in progress_figure.data for score in trace.y], dtype=float)
    progress_figure.update_yaxes(
        title=f"{objective} (CFS — lower is better)",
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
    rmse = _plot_html(_rmse_plot(metrics))
    cinci_value = "—" if best_cinci is None else f"{best_cinci.ccc:.3f}"
    cinci_name = "Not generated" if best_cinci is None else best_cinci.experiment.split(" / ")[0]
    event_options = []
    event_slugs = []
    for artifact in sorted((output / "msdgc").glob("msdgc_one_to_one_*.html")):
        if artifact.stem.endswith("all_de"):
            continue
        slug = artifact.stem.removeprefix("msdgc_one_to_one_")
        event_slugs.append(slug)
        event_options.append(
            f'<option value="{escape(slug)}">{escape(slug.replace("_", " ").title())}</option>'
        )
    event_selector = "" if not event_options else f"""
<div class="selector"><label for="event-select">Hydrologic model</label><select id="event-select">{''.join(event_options)}</select></div>
<iframe id="event-frame" src="msdgc/msdgc_one_to_one_{escape(event_slugs[0])}.html" title="MSDGC event agreement" scrolling="no"></iframe>"""
    html = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>SparseHydro experiment results</title>
<link rel="preconnect" href="https://fonts.googleapis.com"><link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Roboto:wght@400;500;700&display=swap" rel="stylesheet">
<style>
:root{{--bg:#e8ecef;--panel:#fff;--ink:#24313f;--muted:#647282;--line:#d8dee5;--accent:#2563eb}}
*{{box-sizing:border-box}} body{{margin:0;background:var(--bg);color:var(--ink);font-family:Roboto,Arial,sans-serif}}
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
iframe{{display:block;width:100%;height:900px;border:0;background:white;border-radius:8px}}
#event-frame{{height:1180px;overflow:hidden}}
.selector{{display:flex;gap:10px;align-items:center;margin-bottom:14px}} select{{font:inherit;padding:8px 10px;border:1px solid var(--line);border-radius:7px;background:white}}
.links{{display:flex;gap:14px;flex-wrap:wrap;margin-top:12px}} .links a{{color:var(--accent)}}
@media(max-width:900px){{.stats{{grid-template-columns:repeat(2,1fr)}}header{{display:block}}.nav{{margin-top:14px}}.shell{{padding:18px}}}}
@media(max-width:520px){{.stats{{grid-template-columns:1fr}}}}
</style></head><body><div class="shell">
<header><div><h1>SparseHydro experiment results</h1><p>{budget_label}-evaluation ceiling · {escape(objective)} calibration objective{validation_label}</p></div>
<nav class="nav"><a href="#convergence">Convergence</a><a href="#performance">Performance</a><a href="#hydrographs">Hydrographs</a>{unit_link}<a href="#events">Event agreement</a></nav></header>
{parameter_panel}
<section class="stats">
<div class="stat"><div class="label">Best calibration RMSE</div><div class="value">{best_cal.rmse:.3f}</div><div class="detail">{escape(best_cal.hydrology)} · {escape(best_cal.optimizer)} · CFS</div></div>
{validation_stats}
<div class="stat"><div class="label">Best event-agreement score</div><div class="value">{cinci_value}</div><div class="detail">{escape(cinci_name)}</div></div>
</section>
<section class="panel" id="convergence">{progress}{convergence_table}</section>
{unit_panel}
<section class="panel" id="performance">{rmse}</section>
<section class="panel"><h2>All experiment metrics</h2>{_metrics_table(metrics)}</section>
<section class="panel" id="hydrographs"><h2>Observed versus simulated</h2>
{hydrograph_selector}
<iframe id="hydrograph-frame" src="calibration_observed_vs_simulated.html" title="Observed versus simulated hydrograph"></iframe></section>
<section class="panel" id="events"><h2>MSDGC event-volume agreement</h2>{_msdgc_table(msdgc_path)}
{event_selector}
<div class="links"><a href="metrics.csv">Metrics CSV</a><a href="parameters.csv">Parameters CSV</a><a href="predictions.csv">Predictions CSV</a></div></section>
</div><script>
function fitFrame(frame) {{
  const document = frame.contentDocument;
  if (!document) return;
  frame.style.height = Math.max(
    document.body.scrollHeight,
    document.documentElement.scrollHeight
  ) + 'px';
}}
document.querySelectorAll('iframe:not(#event-frame)').forEach(frame => {{
  const resize = () => {{ fitFrame(frame); setTimeout(() => fitFrame(frame), 100); }};
  frame.addEventListener('load', resize);
  if (frame.contentDocument?.readyState === 'complete') resize();
}});
document.getElementById('hydrograph-select')?.addEventListener('change',e=>document.getElementById('hydrograph-frame').src=e.target.value);
document.getElementById('event-select')?.addEventListener('change',e=>document.getElementById('event-frame').src='msdgc/msdgc_one_to_one_'+e.target.value+'.html');
</script></body></html>"""
    path = output / "dashboard.html"
    path.write_text(html, encoding="utf-8")
    return path
