"""Build a single HTML dashboard from completed experiment artifacts."""

from __future__ import annotations

import json
import re
from html import escape
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots


COLORS = ("#636efa", "#00cc96", "#ffa15a", "#ab63fa", "#19d3f3", "#ef553b")
DASHES = ("solid", "dash", "dot", "dashdot", "longdash", "longdashdot")


def _progress_series(path: Path) -> tuple[list[float], list[float]]:
    """Read evaluation and RMSE series from a progress artifact.

    :param path: Progress HTML path, optionally accompanied by a CSV peer.
    :type path: pathlib.Path
    :returns: Evaluation counts and corresponding RMSE values.
    :rtype: tuple[list[float], list[float]]
    :raises ValueError: If neither CSV nor HTML contains readable progress data.
    """
    csv_path = path.with_suffix(".csv")
    if csv_path.exists():
        frame = pd.read_csv(csv_path)
        return frame.evaluations.tolist(), frame.rmse.tolist()
    text = path.read_text(encoding="utf-8")
    match = re.search(r'"x":(\[[^\]]*\]),"y":(\[[^\]]*\])', text)
    if not match:
        raise ValueError(f"Could not read progress data from {path}")
    return json.loads(match.group(1)), json.loads(match.group(2))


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
    for row in cases.itertuples(index=False):
        path = progress_dir / f"{_slug(row.hydrology, row.optimizer)}.html"
        if not path.exists():
            continue
        evaluations, rmse = _progress_series(path)
        figure.add_trace(go.Scatter(
            x=evaluations, y=rmse, mode="lines",
            name=f"{row.hydrology} · {row.optimizer}",
            legendgroup=row.hydrology,
            line={
                "color": hydro_colors[row.hydrology],
                "dash": optimizer_dashes[row.optimizer],
                "width": 2,
            },
            hovertemplate=(
                f"{row.hydrology} · {row.optimizer}<br>"
                "Evaluations: %{x:,.0f}<br>RMSE: %{y:.4f} CFS<extra></extra>"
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
    return figure


def _rmse_plot(metrics: pd.DataFrame) -> go.Figure:
    """Build paired calibration and validation RMSE bar charts.

    :param metrics: Experiment metrics containing RMSE and run metadata.
    :type metrics: pandas.DataFrame
    :returns: Plotly comparison figure.
    :rtype: plotly.graph_objects.Figure
    """
    event_label = _event_label(_validation_events(metrics))
    optimizers = metrics.optimizer.drop_duplicates().tolist()
    optimizer_colors = {
        name: COLORS[index % len(COLORS)] for index, name in enumerate(optimizers)
    }
    figure = make_subplots(
        rows=1, cols=2,
        subplot_titles=("Calibration RMSE", f"Validation RMSE — {event_label}"),
        horizontal_spacing=0.12,
    )
    for optimizer in optimizers:
        for col, split in enumerate(("calibration", "validation"), start=1):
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
    for col in (1, 2):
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


def build_dashboard(output: Path) -> Path:
    """Create an HTML dashboard from standardized experiment artifacts.

    The directory must contain ``metrics.csv`` and the comparison/progress
    artifacts produced by the experiment workflow. MSDGC artifacts are optional.

    :param output: Experiment artifact directory and dashboard destination.
    :type output: pathlib.Path
    :returns: Path to the generated ``dashboard.html``.
    :rtype: pathlib.Path
    :raises FileNotFoundError: If the required metrics file is absent.
    """
    output = Path(output)
    metrics = pd.read_csv(output / "metrics.csv")
    calibration = metrics[metrics.split.eq("calibration")]
    validation = metrics[metrics.split.eq("validation")]
    best_cal = calibration.loc[calibration.rmse.idxmin()]
    best_val = validation.loc[validation.rmse.idxmin()]
    optimizers = calibration.optimizer.drop_duplicates().tolist()
    standard_optimizer = "DE" if "DE" in optimizers else optimizers[0]
    standard_val = validation[validation.optimizer.eq(standard_optimizer)]
    best_standard = standard_val.loc[standard_val.rmse.idxmin()]
    event_ids = _validation_events(metrics)
    event_label = _event_label(event_ids)
    budgets = sorted(calibration.budget.dropna().unique()) if "budget" in calibration else []
    budget_label = " / ".join(f"{int(value):,}" for value in budgets) or "Recorded"
    msdgc_path = output / "msdgc" / "msdgc_agreement_summary.csv"
    msdgc = pd.read_csv(msdgc_path) if msdgc_path.exists() else pd.DataFrame()
    best_cinci = None if msdgc.empty else msdgc[msdgc.metric.eq("cinci_score")].sort_values("ccc").iloc[-1]

    progress = _plot_html(_progress_plot(metrics, output / "progress"), include_js=True)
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
<header><div><h1>SparseHydro experiment results</h1><p>{budget_label}-evaluation ceiling · RMSE calibration objective · validation {escape(event_label)}</p></div>
<nav class="nav"><a href="#convergence">Convergence</a><a href="#performance">Performance</a><a href="#hydrographs">Hydrographs</a><a href="#events">Event agreement</a></nav></header>
<section class="stats">
<div class="stat"><div class="label">Best calibration RMSE</div><div class="value">{best_cal.rmse:.3f}</div><div class="detail">{escape(best_cal.hydrology)} · {escape(best_cal.optimizer)} · CFS</div></div>
<div class="stat"><div class="label">Best validation RMSE</div><div class="value">{best_val.rmse:.3f}</div><div class="detail">{escape(best_val.hydrology)} · {escape(best_val.optimizer)} · CFS</div></div>
<div class="stat"><div class="label">Best {escape(standard_optimizer)} validation RMSE</div><div class="value">{best_standard.rmse:.3f}</div><div class="detail">{escape(best_standard.hydrology)} · CFS</div></div>
<div class="stat"><div class="label">Best event-agreement score</div><div class="value">{cinci_value}</div><div class="detail">{escape(cinci_name)}</div></div>
</section>
<section class="panel" id="convergence">{progress}</section>
<section class="panel" id="performance">{rmse}</section>
<section class="panel"><h2>All experiment metrics</h2>{_metrics_table(metrics)}</section>
<section class="panel" id="hydrographs"><h2>Observed versus simulated</h2>
<div class="selector"><label for="hydrograph-select">View</label><select id="hydrograph-select"><option value="calibration_observed_vs_simulated.html">Calibration — full timeseries</option><option value="validation_observed_vs_simulated.html">Validation — {escape(event_label)}</option></select></div>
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
document.getElementById('hydrograph-select').addEventListener('change',e=>document.getElementById('hydrograph-frame').src=e.target.value);
document.getElementById('event-select')?.addEventListener('change',e=>document.getElementById('event-frame').src='msdgc/msdgc_one_to_one_'+e.target.value+'.html');
</script></body></html>"""
    path = output / "dashboard.html"
    path.write_text(html, encoding="utf-8")
    return path
