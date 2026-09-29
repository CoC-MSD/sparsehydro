"""Generate MSDGC-style event peak and moving-window volume diagnostics."""

from __future__ import annotations

import argparse
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from sparsehydro.calibration import ConcordanceCorrelationCoefficient


CFS_SECONDS_TO_MG = 7.48051948 / 1_000_000
DEFAULT_VALIDATION_EVENT_IDS = (49, 128)
DEFAULT_CRITICAL_MONTHS = (4, 5, 6, 7)
PANELS = (
    ("peak", "Peak flow", "CFS"),
    ("conveyance", "Conveyance volume", "MG"),
    ("storage", "Overflow / storage volume", "MG"),
    ("treatment", "Treatment volume", "MG"),
)


def _window_samples(duration_minutes: float, step_minutes: float) -> int:
    return max(1, math.ceil(duration_minutes / step_minutes))


def _maximum_volume(flow: pd.Series, samples: int, step_seconds: float) -> float:
    rolling = flow.clip(lower=0).rolling(samples, min_periods=samples).sum()
    return float(rolling.max() * step_seconds * CFS_SECONDS_TO_MG)


def event_diagnostics(
    predictions: pd.DataFrame,
    experiment: str,
    validation_event_ids: tuple[int, ...] = DEFAULT_VALIDATION_EVENT_IDS,
    critical_months: tuple[int, ...] = DEFAULT_CRITICAL_MONTHS,
) -> pd.DataFrame:
    """Calculate event peaks and independent MSDGC moving-window volumes."""
    frame = predictions.copy()
    frame["datetime"] = pd.to_datetime(frame["datetime"])
    positive = frame.loc[frame.event_id.gt(0)]
    step_seconds = float(positive.datetime.sort_values().diff().dt.total_seconds().median())
    step_minutes = step_seconds / 60
    rows = []
    for event_id, event in positive.groupby("event_id", sort=True):
        event = event.sort_values("datetime")
        duration_minutes = len(event) * step_minutes
        durations = {
            "conveyance": min(30, max(15, duration_minutes / 24)),
            "storage": min(240, max(20, duration_minutes / 4)),
            "treatment": max(30, duration_minutes * 0.75),
        }
        row = {
            "experiment": experiment,
            "event_id": int(event_id),
            "start": event.datetime.iloc[0],
            "duration_minutes": duration_minutes,
            "split": "validation" if int(event_id) in validation_event_ids else "calibration",
            "critical_month": int(event.datetime.iloc[0].month in critical_months),
            "observed_peak": float(event.observed_cfs.max()),
            "modeled_peak": float(event[experiment].max()),
        }
        for zone, minutes in durations.items():
            samples = min(len(event), _window_samples(minutes, step_minutes))
            row[f"{zone}_minutes"] = samples * step_minutes
            row[f"observed_{zone}"] = _maximum_volume(
                event.observed_cfs, samples, step_seconds
            )
            row[f"modeled_{zone}"] = _maximum_volume(
                event[experiment], samples, step_seconds
            )
        rows.append(row)
    return pd.DataFrame(rows)


def agreement(observed: pd.Series, modeled: pd.Series) -> dict[str, float]:
    """Return one-to-one agreement statistics for an event metric."""
    x = observed.to_numpy(dtype=float)
    y = modeled.to_numpy(dtype=float)
    r = float(np.corrcoef(x, y)[0, 1])
    r2 = r**2
    slope = float(np.dot(x, y) / np.dot(x, x)) if np.dot(x, x) else np.nan
    ccc = ConcordanceCorrelationCoefficient().evaluate(x, y)
    return {"r2": r2, "ccc": ccc, "slope": slope}


def summarize(events: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for experiment, group in events.groupby("experiment", sort=False):
        calibration = group[group.split.eq("calibration")]
        for metric, _, _ in PANELS:
            values = agreement(
                calibration[f"observed_{metric}"],
                calibration[f"modeled_{metric}"],
            )
            rows.append({"experiment": experiment, "metric": metric, **values})
        zone_ccc = [row["ccc"] for row in rows[-3:]]
        rows.append({
            "experiment": experiment,
            "metric": "cinci_score",
            "r2": np.nan,
            "ccc": float(np.mean(zone_ccc)),
            "slope": np.nan,
        })
    return pd.DataFrame(rows)


def _axis_limit(values: pd.DataFrame, metric: str, overrides: dict[str, float]) -> float:
    if metric in overrides:
        return overrides[metric]
    maximum = values[[f"observed_{metric}", f"modeled_{metric}"]].max().max()
    return max(float(maximum) * 1.05, 1e-9)


def make_figure(
    events: pd.DataFrame,
    experiment: str,
    axis_max: dict[str, float] | None = None,
    critical_months: tuple[int, ...] = DEFAULT_CRITICAL_MONTHS,
) -> go.Figure:
    """Build equal-axis peak and MSDGC zone plots; axis maxima are overridable."""
    axis_max = axis_max or {}
    values = events[events.experiment.eq(experiment)]
    calibration = values[values.split.eq("calibration")]
    figure = make_subplots(rows=2, cols=2, subplot_titles=[p[1] for p in PANELS])
    month_label = ", ".join(str(month) for month in critical_months)
    categories = (
        (f"Calibration: months {month_label}", values.split.eq("calibration") & values.critical_month.eq(1), "circle", "#2563eb"),
        ("Calibration: other", values.split.eq("calibration") & values.critical_month.eq(0), "diamond", "#0d9488"),
        ("Validation", values.split.eq("validation"), "star", "#dc2626"),
    )
    for index, (metric, _, unit) in enumerate(PANELS):
        row, col = divmod(index, 2)
        row += 1
        col += 1
        limit = _axis_limit(values, metric, axis_max)
        figure.add_trace(go.Histogram2dContour(
            x=calibration[f"observed_{metric}"],
            y=calibration[f"modeled_{metric}"],
            name="Calibration density", legendgroup="density",
            showlegend=index == 0, showscale=False, hoverinfo="skip",
            nbinsx=24, nbinsy=24,
            contours={"coloring": "heatmap", "showlines": False},
            colorscale=[
                [0.0, "rgba(37,99,235,0.00)"],
                [0.20, "rgba(37,99,235,0.16)"],
                [0.50, "rgba(37,99,235,0.40)"],
                [1.0, "rgba(30,64,175,0.82)"],
            ],
        ), row=row, col=col)
        figure.add_trace(go.Scatter(
            x=[0, limit], y=[0, limit], mode="lines", name="1:1",
            line={"color": "#555", "dash": "dash"},
            legendgroup="identity", showlegend=index == 0, hoverinfo="skip",
        ), row=row, col=col)
        for label, mask, symbol, color in categories:
            subset = values[mask]
            figure.add_trace(go.Scatter(
                x=subset[f"observed_{metric}"], y=subset[f"modeled_{metric}"],
                mode="markers", name=label, legendgroup=label,
                showlegend=index == 0,
                marker={
                    "size": 10 if label == "Validation" else 7,
                    "symbol": symbol, "color": color,
                    "opacity": 1.0 if label == "Validation" else 0.58,
                    "line": {"color": "white", "width": 0.6},
                },
                customdata=np.column_stack([subset.event_id, subset.start.astype(str)]),
                hovertemplate=(
                    "Event %{customdata[0]}<br>%{customdata[1]}<br>"
                    f"Observed: %{{x:.4g}} {unit}<br>Modeled: %{{y:.4g}} {unit}<extra></extra>"
                ),
            ), row=row, col=col)
        stats = agreement(
            calibration[f"observed_{metric}"], calibration[f"modeled_{metric}"]
        )
        axis_suffix = "" if index == 0 else str(index + 1)
        figure.add_annotation(
            x=0.03, y=0.97, xref=f"x{axis_suffix} domain", yref=f"y{axis_suffix} domain",
            text=f"Calibration (n={len(calibration)})<br>R²={stats['r2']:.3f}<br>Lin CCC={stats['ccc']:.3f}<br>Slope={stats['slope']:.3f}",
            showarrow=False, align="left", bgcolor="rgba(255,255,255,0.8)",
        )
        figure.update_xaxes(
            range=[0, limit], title=f"Observed ({unit})", constrain="domain",
            row=row, col=col,
        )
        figure.update_yaxes(
            range=[0, limit], title=f"Modeled ({unit})", scaleanchor=f"x{axis_suffix}",
            scaleratio=1, constrain="domain", row=row, col=col,
        )
    figure.update_layout(
        title={
            "text": f"RMSE event agreement — {experiment.split(' / ')[0]} · {experiment.split(' / ')[1]}",
            "x": 0.5, "xanchor": "center", "y": 0.985,
        },
        template="plotly_white", height=1050, hovermode="closest",
        legend={
            "orientation": "h", "x": 0.5, "xanchor": "center",
            "y": -0.10, "yanchor": "top",
        },
        margin={"l": 80, "r": 35, "t": 115, "b": 135},
    )
    return figure


def _parse_axis_max(values: list[str]) -> dict[str, float]:
    parsed = {}
    for value in values:
        metric, maximum = value.split("=", 1)
        if metric not in {panel[0] for panel in PANELS}:
            raise ValueError(f"Unknown metric {metric!r}")
        parsed[metric] = float(maximum)
    return parsed


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--optimizer", default="DE")
    parser.add_argument(
        "--validation-event-id", type=int, action="append",
        dest="validation_event_ids",
    )
    parser.add_argument(
        "--critical-month", type=int, action="append", dest="critical_months",
    )
    parser.add_argument(
        "--axis-max", action="append", default=[], metavar="METRIC=VALUE",
        help="Override peak, conveyance, storage, or treatment axis maximum.",
    )
    args = parser.parse_args()
    validation_event_ids = tuple(args.validation_event_ids or DEFAULT_VALIDATION_EVENT_IDS)
    critical_months = tuple(args.critical_months or DEFAULT_CRITICAL_MONTHS)
    args.output.mkdir(parents=True, exist_ok=True)
    predictions = pd.read_csv(args.predictions, parse_dates=["datetime"])
    experiments = [
        column for column in predictions
        if f" / {args.optimizer} / " in column
    ]
    diagnostics = pd.concat(
        [
            event_diagnostics(
                predictions, experiment, validation_event_ids, critical_months
            )
            for experiment in experiments
        ],
        ignore_index=True,
    )
    summary = summarize(diagnostics)
    diagnostics.to_csv(args.output / "msdgc_event_metrics.csv", index=False)
    summary.to_csv(args.output / "msdgc_agreement_summary.csv", index=False)
    overrides = _parse_axis_max(args.axis_max)
    fragments = []
    for index, experiment in enumerate(experiments):
        figure = make_figure(diagnostics, experiment, overrides, critical_months)
        slug = re.sub(r"[^a-z0-9]+", "_", experiment.split(" / ")[0].lower()).strip("_")
        figure.write_html(args.output / f"msdgc_one_to_one_{slug}.html", include_plotlyjs="cdn")
        fragments.append(figure.to_html(
            full_html=False, include_plotlyjs="cdn" if index == 0 else False
        ))
    optimizer_slug = re.sub(r"[^a-z0-9]+", "_", args.optimizer.lower()).strip("_")
    (args.output / f"msdgc_one_to_one_all_{optimizer_slug}.html").write_text(
        "<html><body>" + "\n".join(fragments) + "</body></html>", encoding="utf-8"
    )
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
