"""Global RTK calibration and event hold-out validation for MU-UM-019.

This module is deliberately usable both as a script and from ``RTK.ipynb``.
It uses the dry-weather notebook's disaggregated stormflow as the response,
the FlowFinity rain TSF as forcing, and the FlowFinity event catalogue only
to define event windows.  No temperature, snow, or daily/weekly seasonality
is used.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy.optimize import differential_evolution, nnls
from scipy.signal import fftconvolve


MGD_TO_CFS = 1.54722865
ACRE_IN_PER_HOUR_TO_MGD = 0.651702857


@dataclass
class FitResult:
    model: str
    shape_parameters: np.ndarray
    effective_areas_acres: np.ndarray
    prediction_mgd: np.ndarray
    objective: float
    optimizer_success: bool
    optimizer_message: str


def read_tsf(path: Path) -> pd.DataFrame:
    """Read a FlowFinity TSF without relying on notebook working directory."""
    lines = path.read_text(encoding="utf-8-sig").splitlines()
    if len(lines) < 4:
        raise ValueError(f"Not a valid TSF: {path}")
    columns = lines[1].split("\t")
    frame = pd.read_csv(path, sep="\t", skiprows=[0, 2])
    frame.columns = columns
    frame[columns[0]] = pd.to_datetime(frame[columns[0]], errors="coerce", format="mixed")
    return frame.dropna(subset=[columns[0]]).set_index(columns[0]).sort_index()


def locate_paths(repo_root: Path) -> dict[str, Path]:
    notebook_dir = repo_root / "sparsehydro" / "notebooks"
    data_dir = (notebook_dir / "../../data/MU-UM-019").resolve()
    paths = {
        "repo_root": repo_root,
        "notebook_dir": notebook_dir,
        "data_dir": data_dir,
        "flow_csv": notebook_dir / "artifacts" / "MU-UM-019-disaggregated.csv",
        "flow_tsf": data_dir / "flow_list.tsf",
        "baseflow_tsf": data_dir / "lstBaseflowTs.tsf",
        "storm_tsf": data_dir / "lstStormTs.tsf",
        "rain_tsf": data_dir / "rain_list.tsf",
        "events_dat": data_dir / "lstEventsImported Events 0.dat",
    }
    missing = [str(p) for k, p in paths.items() if k not in {"repo_root", "notebook_dir", "data_dir"} and not p.exists()]
    if missing:
        raise FileNotFoundError("Missing required input(s):\n" + "\n".join(missing))
    return paths


def load_source_data(paths: dict[str, Path]) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Load inputs and quantify how the two dry-weather products differ."""
    disagg = pd.read_csv(paths["flow_csv"], parse_dates=["datetime"]).set_index("datetime").sort_index()
    flow_tsf = read_tsf(paths["flow_tsf"]).rename(columns={"Flow": "flow_tsf"})
    base_tsf = read_tsf(paths["baseflow_tsf"]).rename(columns={"Flow": "baseflow_tsf"})
    storm_tsf = read_tsf(paths["storm_tsf"]).rename(columns={"Flow": "stormflow_tsf"})
    rain_tsf = read_tsf(paths["rain_tsf"]).rename(columns={"Rain": "rainfall_in"})

    audit = disagg.join(flow_tsf, how="inner").join(base_tsf, how="inner").join(storm_tsf, how="inner")
    source_error = audit["flow"] - audit["flow_tsf"]
    component_error = audit["flow_tsf"] - (audit["baseflow_tsf"] + audit["stormflow_tsf"])
    base_delta = audit["baseflow"] - audit["baseflow_tsf"]
    provenance = {
        "disaggregated_rows": int(len(disagg)),
        "aligned_rows": int(len(audit)),
        "start": str(disagg.index.min()),
        "end": str(disagg.index.max()),
        "flow_csv_vs_flow_tsf_max_abs_mgd": float(source_error.abs().max()),
        "flowfinity_components_reconstruction_max_abs_mgd": float(component_error.abs().max()),
        "baseflow_products_correlation": float(audit[["baseflow", "baseflow_tsf"]].corr().iloc[0, 1]),
        "baseflow_products_mae_mgd": float(base_delta.abs().mean()),
        "baseflow_products_rmse_mgd": float(np.sqrt(np.mean(base_delta**2))),
        "baseflow_products_mean_difference_mgd": float(base_delta.mean()),
        "stormflow_products_correlation": float(audit[["stormflow", "stormflow_tsf"]].corr().iloc[0, 1]),
        "interpretation": (
            "The CSV is the output of dryweather.ipynb from flow_list.tsf. "
            "lstBaseflowTs.tsf and lstStormTs.tsf are separate FlowFinity exports; "
            "they reconstruct the same total flow but use a different disaggregation."
        ),
    }
    forcing = disagg.join(rain_tsf[["rainfall_in"]], how="inner")
    return forcing, audit, provenance


def load_events(path: Path) -> pd.DataFrame:
    """Read the useful leading fields of the headerless FlowFinity event file."""
    raw = pd.read_csv(path, sep="|", header=None, engine="python")
    events = raw.iloc[:, :4].copy()
    events.columns = ["event_id", "included", "start", "end"]
    events["included"] = events["included"].astype(str).str.lower().eq("true")
    events["start"] = pd.to_datetime(events["start"], errors="coerce", format="mixed")
    events["end"] = pd.to_datetime(events["end"], errors="coerce", format="mixed")
    events = events[events["included"] & events["start"].notna() & events["end"].notna()].copy()
    return events.sort_values("start").reset_index(drop=True)


def prepare_timeseries(forcing: pd.DataFrame, interval: str = "15min") -> pd.DataFrame:
    """Aggregate 5-minute depth by sum and flow rates by mean."""
    out = pd.DataFrame(index=forcing.resample(interval).size().index)
    out["rainfall_in"] = forcing["rainfall_in"].resample(interval).sum(min_count=1)
    for col in ["flow", "baseflow", "stormflow"]:
        out[col] = forcing[col].resample(interval).mean()
    out = out.dropna(subset=["rainfall_in", "stormflow"])
    out["stormflow_mgd_raw"] = out["stormflow"]
    out["stormflow_mgd"] = out["stormflow"].clip(lower=0.0)
    out["stormflow_cfs"] = out["stormflow_mgd"] * MGD_TO_CFS
    return out


def event_indices(events: pd.DataFrame, index: pd.DatetimeIndex) -> dict[int, np.ndarray]:
    result: dict[int, np.ndarray] = {}
    for row in events.itertuples(index=False):
        loc = np.flatnonzero((index >= row.start) & (index <= row.end))
        if len(loc) >= 4:
            result[int(row.event_id)] = loc
    return result


def event_summary(
    events: pd.DataFrame,
    ts: pd.DataFrame,
    indices: dict[int, np.ndarray],
) -> pd.DataFrame:
    dt_hours = pd.Timedelta(ts.index.to_series().diff().median()).total_seconds() / 3600.0
    rows = []
    by_id = events.set_index("event_id")
    for event_id, loc in indices.items():
        q = ts["stormflow_mgd"].to_numpy()[loc]
        p = ts["rainfall_in"].to_numpy()[loc]
        rows.append({
            "event_id": event_id,
            "start": by_id.loc[event_id, "start"],
            "end": by_id.loc[event_id, "end"],
            "n_steps": len(loc),
            "rainfall_in": float(np.sum(p)),
            "observed_peak_mgd": float(np.max(q)),
            "observed_volume_mg": float(np.sum(q) * dt_hours / 24.0),
        })
    return pd.DataFrame(rows).sort_values("start").reset_index(drop=True)


def choose_holdout(summary: pd.DataFrame) -> int:
    """Choose a large, late event for a genuine temporal transfer check."""
    late_cut = summary["start"].quantile(0.75)
    candidates = summary[(summary["start"] >= late_cut) & (summary["rainfall_in"] >= 0.10)]
    if candidates.empty:
        candidates = summary[summary["start"] >= late_cut]
    score = candidates["observed_volume_mg"] * np.sqrt(candidates["rainfall_in"].clip(lower=1e-6))
    return int(candidates.loc[score.idxmax(), "event_id"])


def triangle_kernel(T_hours: float, K: float, dt_hours: float) -> np.ndarray:
    """Return a discrete triangular unit hydrograph with integral one."""
    duration = T_hours * (1.0 + K)
    # Midpoint sampling represents rainfall distributed through each interval,
    # so a fast pathway can respond in the same 15-minute reporting bin.
    t = (np.arange(max(1, int(np.ceil(duration / dt_hours)))) + 0.5) * dt_hours
    peak = 2.0 / duration
    kernel = np.where(
        t <= T_hours,
        peak * t / T_hours,
        peak * np.maximum(0.0, 1.0 - (t - T_hours) / (K * T_hours)),
    )
    area = np.sum(kernel) * dt_hours
    if area <= 0:
        raise ValueError("Degenerate RTK kernel")
    return kernel / area


def rtk_basis(rainfall_in: np.ndarray, shapes: Iterable[tuple[float, float]], dt_hours: float) -> np.ndarray:
    columns = []
    for T_hours, K in shapes:
        kernel = triangle_kernel(float(T_hours), float(K), dt_hours)
        inches_per_hour = fftconvolve(rainfall_in, kernel, mode="full")[: len(rainfall_in)]
        columns.append(inches_per_hour * ACRE_IN_PER_HOUR_TO_MGD)
    return np.column_stack(columns)


def _training_arrays(
    basis: np.ndarray,
    observed: np.ndarray,
    ids: list[int],
    indices: dict[int, np.ndarray],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Create one simultaneous calibration matrix from the union of all events."""
    loc = np.unique(np.concatenate([indices[event_id] for event_id in ids]))
    return basis[loc], observed[loc], np.ones(len(loc), dtype=float)


def fit_rtk(
    rainfall_in: np.ndarray,
    observed_mgd: np.ndarray,
    dt_hours: float,
    train_ids: list[int],
    indices: dict[int, np.ndarray],
    n_triangles: int,
    seed: int = 42,
    maxiter: int | None = None,
) -> FitResult:
    if n_triangles == 1:
        bounds = [(0.25, 72.0), (1.05, 8.0)]
        default_maxiter = 35
        model_name = "single RTK"
    elif n_triangles == 3:
        bounds = [
            (0.25, 4.0), (1.05, 8.0),
            (2.0, 24.0), (1.05, 8.0),
            (12.0, 120.0), (1.05, 8.0),
        ]
        default_maxiter = 55
        model_name = "triple RTK"
    else:
        raise ValueError("Only the diagnostic 1-RTK and standard 3-RTK models are supported")

    best_areas = np.zeros(n_triangles)
    best_prediction = np.zeros_like(observed_mgd)

    def evaluate(x: np.ndarray, keep: bool = False) -> float:
        nonlocal best_areas, best_prediction
        shapes = [(x[2 * i], x[2 * i + 1]) for i in range(n_triangles)]
        basis = rtk_basis(rainfall_in, shapes, dt_hours)
        X, y, sqrt_w = _training_arrays(basis, observed_mgd, train_ids, indices)
        areas, _ = nnls(X * sqrt_w[:, None], y * sqrt_w)
        residual = (y - X @ areas) * sqrt_w
        objective = float(np.sqrt(np.mean(residual**2)))
        if keep:
            best_areas = areas
            best_prediction = basis @ areas
        return objective

    result = differential_evolution(
        evaluate,
        bounds,
        seed=seed,
        maxiter=default_maxiter if maxiter is None else maxiter,
        popsize=8,
        tol=2e-4,
        atol=1e-6,
        polish=True,
        updating="immediate",
        workers=1,
    )
    objective = evaluate(result.x, keep=True)
    return FitResult(
        model=model_name,
        shape_parameters=result.x,
        effective_areas_acres=best_areas,
        prediction_mgd=best_prediction,
        objective=objective,
        optimizer_success=bool(result.success),
        optimizer_message=str(result.message),
    )


def metrics(observed: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    obs = np.asarray(observed, dtype=float)
    pred = np.asarray(predicted, dtype=float)
    rmse = float(np.sqrt(np.mean((obs - pred) ** 2)))
    denom = float(np.sum((obs - np.mean(obs)) ** 2))
    nse = float(1.0 - np.sum((obs - pred) ** 2) / denom) if denom > 0 else np.nan
    volume_bias = float(100.0 * (np.sum(pred) - np.sum(obs)) / np.sum(obs)) if np.sum(obs) > 0 else np.nan
    peak_bias = float(100.0 * (np.max(pred) - np.max(obs)) / np.max(obs)) if np.max(obs) > 0 else np.nan
    return {"nse": nse, "rmse_mgd": rmse, "volume_bias_pct": volume_bias, "peak_bias_pct": peak_bias}


def score_fit(
    fit: FitResult,
    observed: np.ndarray,
    train_ids: list[int],
    holdout_id: int,
    indices: dict[int, np.ndarray],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    for split, ids in [("calibration", train_ids), ("validation", [holdout_id])]:
        loc = np.unique(np.concatenate([indices[i] for i in ids]))
        rows.append({"model": fit.model, "split": split, **metrics(observed[loc], fit.prediction_mgd[loc])})
    event_rows = []
    for event_id, loc in indices.items():
        event_rows.append({
            "model": fit.model,
            "event_id": event_id,
            "split": "validation" if event_id == holdout_id else "calibration",
            **metrics(observed[loc], fit.prediction_mgd[loc]),
        })
    return pd.DataFrame(rows), pd.DataFrame(event_rows)


def parameter_table(fit: FitResult) -> pd.DataFrame:
    rows = []
    for i, area in enumerate(fit.effective_areas_acres):
        rows.append({
            "model": fit.model,
            "component": i + 1,
            "T_hours": fit.shape_parameters[2 * i],
            "K": fit.shape_parameters[2 * i + 1],
            "effective_area_acres": area,
            "duration_hours": fit.shape_parameters[2 * i] * (1.0 + fit.shape_parameters[2 * i + 1]),
        })
    return pd.DataFrame(rows)


def make_plots(
    output_dir: Path,
    ts: pd.DataFrame,
    audit: pd.DataFrame,
    summary: pd.DataFrame,
    holdout_id: int,
    fits: list[FitResult],
) -> dict[str, go.Figure]:
    """Build interactive Plotly diagnostics and save standalone HTML files."""
    for obsolete in output_dir.glob("*.png"):
        obsolete.unlink()

    sample = audit.iloc[: min(len(audit), 30 * 24 * 12)]
    provenance_fig = go.Figure()
    provenance_fig.add_trace(go.Scattergl(
        x=sample.index, y=sample["baseflow_tsf"], mode="lines",
        name="FlowFinity lstBaseflowTs.tsf", line=dict(width=1.2, color="#4C78A8"),
    ))
    provenance_fig.add_trace(go.Scattergl(
        x=sample.index, y=sample["baseflow"], mode="lines",
        name="dryweather.ipynb CSV baseflow", line=dict(width=1.2, color="#F58518"),
    ))
    provenance_fig.update_layout(
        title="Two baseflow products are related but not identical",
        xaxis_title="Date", yaxis_title="Flow (MGD)", template="plotly_white",
        hovermode="x unified", height=500,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    provenance_fig.update_xaxes(rangeslider_visible=True)
    provenance_fig.write_html(output_dir / "baseflow_provenance.html", include_plotlyjs="cdn")

    event_mask = np.zeros(len(ts), dtype=bool)
    for row in summary.itertuples(index=False):
        event_mask |= (ts.index >= row.start) & (ts.index <= row.end)
    observed_events = ts["stormflow_mgd"].to_numpy(copy=True)
    observed_events[~event_mask] = np.nan
    wet = ts["rainfall_in"] > 0
    colors = ["#F58518", "#54A24B"]

    global_fig = make_subplots(
        rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.06,
        row_heights=[0.22, 0.78], subplot_titles=("Rainfall", "All catalog events fitted together"),
    )
    global_fig.add_trace(go.Bar(
        x=ts.index[wet], y=ts.loc[wet, "rainfall_in"], name="Rainfall",
        marker_color="#4C78A8", hovertemplate="%{x}<br>%{y:.3f} in<extra></extra>",
    ), row=1, col=1)
    global_fig.add_trace(go.Scattergl(
        x=ts.index, y=observed_events, mode="lines", name="Observed stormflow",
        line=dict(color="#111111", width=1.4), connectgaps=False,
    ), row=2, col=1)
    for fit, color in zip(fits, colors):
        pred = fit.prediction_mgd.copy()
        pred[~event_mask] = np.nan
        global_fig.add_trace(go.Scattergl(
            x=ts.index, y=pred, mode="lines", name=fit.model,
            line=dict(color=color, width=1.1), connectgaps=False,
        ), row=2, col=1)
    global_fig.update_yaxes(title_text="Rain (in/15 min)", autorange="reversed", row=1, col=1)
    global_fig.update_yaxes(title_text="Stormflow (MGD)", rangemode="tozero", row=2, col=1)
    global_fig.update_xaxes(title_text="Date", rangeslider_visible=True, row=2, col=1)
    global_fig.update_layout(
        title="MU-UM-019 global RTK calibration", template="plotly_white",
        hovermode="x unified", height=850, barmode="overlay",
        legend=dict(orientation="h", y=-0.16),
    )
    global_fig.write_html(output_dir / "global_event_fit.html", include_plotlyjs="cdn")

    held = summary.loc[summary["event_id"] == holdout_id].iloc[0]
    window = ts.loc[(ts.index >= held.start - pd.Timedelta(hours=12)) & (ts.index <= held.end + pd.Timedelta(hours=12))]
    loc = ts.index.get_indexer(window.index)
    holdout_fig = make_subplots(
        rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.07,
        row_heights=[0.24, 0.76], subplot_titles=("Rainfall", f"Held-out event {holdout_id}"),
    )
    holdout_fig.add_trace(go.Bar(
        x=window.index, y=window["rainfall_in"], name="Rainfall", marker_color="#4C78A8",
        hovertemplate="%{x}<br>%{y:.3f} in<extra></extra>",
    ), row=1, col=1)
    holdout_fig.add_trace(go.Scattergl(
        x=window.index, y=window["stormflow_mgd"], mode="lines",
        name="Observed stormflow", line=dict(color="#111111", width=2.0),
    ), row=2, col=1)
    for fit, color in zip(fits, colors):
        holdout_fig.add_trace(go.Scattergl(
            x=window.index, y=fit.prediction_mgd[loc], mode="lines", name=fit.model,
            line=dict(color=color, width=1.5),
        ), row=2, col=1)
    holdout_fig.add_vrect(
        x0=held.start, x1=held.end, fillcolor="#B279A2", opacity=0.12,
        layer="below", line_width=0, row=2, col=1,
    )
    holdout_fig.update_yaxes(title_text="Rain (in/15 min)", autorange="reversed", row=1, col=1)
    holdout_fig.update_yaxes(title_text="Stormflow (MGD)", rangemode="tozero", row=2, col=1)
    holdout_fig.update_xaxes(title_text="Date", rangeslider_visible=True, row=2, col=1)
    holdout_fig.update_layout(
        title=f"Temporal validation on held-out event {holdout_id}", template="plotly_white",
        hovermode="x unified", height=720, legend=dict(orientation="h", y=-0.18),
    )
    holdout_fig.write_html(output_dir / "heldout_event.html", include_plotlyjs="cdn")
    return {
        "baseflow_provenance": provenance_fig,
        "global_event_fit": global_fig,
        "heldout_event": holdout_fig,
    }


def run_experiment(
    repo_root: Path,
    output_dir: Path | None = None,
    interval: str = "15min",
    seed: int = 42,
    maxiter_single: int | None = None,
    maxiter_triple: int | None = None,
) -> dict:
    repo_root = Path(repo_root).resolve()
    paths = locate_paths(repo_root)
    if output_dir is None:
        output_dir = paths["notebook_dir"] / "artifacts" / "rtk_experiment"
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    forcing, audit, provenance = load_source_data(paths)
    events = load_events(paths["events_dat"])
    ts = prepare_timeseries(forcing, interval=interval)
    indices = event_indices(events, ts.index)
    summary = event_summary(events, ts, indices)
    holdout_id = choose_holdout(summary)

    held = summary.loc[summary["event_id"] == holdout_id].iloc[0]
    overlapping = summary[
        (summary["event_id"] != holdout_id)
        & (summary["start"] <= held.end)
        & (summary["end"] >= held.start)
    ]["event_id"].astype(int).tolist()
    train_ids = [i for i in indices if i != holdout_id and i not in overlapping]

    dt_hours = pd.Timedelta(ts.index.to_series().diff().median()).total_seconds() / 3600.0
    rainfall = ts["rainfall_in"].to_numpy(dtype=float)
    observed = ts["stormflow_mgd"].to_numpy(dtype=float)
    single = fit_rtk(rainfall, observed, dt_hours, train_ids, indices, 1, seed, maxiter_single)
    triple = fit_rtk(rainfall, observed, dt_hours, train_ids, indices, 3, seed + 1, maxiter_triple)
    fits = [single, triple]

    metric_frames, event_frames = [], []
    for fit in fits:
        m, e = score_fit(fit, observed, train_ids, holdout_id, indices)
        metric_frames.append(m)
        event_frames.append(e)
    comparison = pd.concat(metric_frames, ignore_index=True)
    event_metrics = pd.concat(event_frames, ignore_index=True).merge(summary, on="event_id", how="left")
    parameters = pd.concat([parameter_table(f) for f in fits], ignore_index=True)

    validation = comparison[comparison["split"] == "validation"].set_index("model")
    selected_model = min(
        fits,
        key=lambda f: (
            validation.loc[f.model, "rmse_mgd"],
            -validation.loc[f.model, "nse"],
        ),
    ).model

    predictions = ts[["rainfall_in", "flow", "baseflow", "stormflow_mgd_raw", "stormflow_mgd"]].copy()
    for fit in fits:
        predictions[fit.model.replace(" ", "_") + "_predicted_mgd"] = fit.prediction_mgd
    predictions["heldout_event"] = (predictions.index >= held.start) & (predictions.index <= held.end)
    predictions.index.name = "datetime"

    provenance.update({
        "analysis_interval": interval,
        "event_count_available": int(len(indices)),
        "calibration_event_count": int(len(train_ids)),
        "heldout_event_id": int(holdout_id),
        "heldout_start": str(held.start),
        "heldout_end": str(held.end),
        "overlapping_events_excluded_from_calibration": overlapping,
        "negative_csv_stormflow_fraction_clipped_for_physical_rtk": float((ts["stormflow_mgd_raw"] < 0).mean()),
        "negative_csv_stormflow_fraction_within_events": float(
            np.mean(np.concatenate([ts["stormflow_mgd_raw"].to_numpy()[indices[i]] < 0 for i in indices]))
        ),
        "selected_model_by_validation_rmse": selected_model,
        "metric_note": "For a fixed set of observations, maximizing NSE and minimizing RMSE are mathematically equivalent rankings; both are reported for interpretability.",
        "parameter_note": "Effective area is identifiable from rainfall and flow. R itself requires an independently known tributary area; effective_area = tributary_area * R.",
    })

    comparison.to_csv(output_dir / "model_comparison.csv", index=False)
    event_metrics.to_csv(output_dir / "event_metrics.csv", index=False)
    parameters.to_csv(output_dir / "parameters.csv", index=False)
    summary.to_csv(output_dir / "event_summary.csv", index=False)
    predictions.to_csv(output_dir / "predictions.csv")
    (output_dir / "provenance.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    fit_payload = {
        "selected_model": selected_model,
        "holdout_event_id": holdout_id,
        "fits": {
            fit.model: {
                "shape_parameters": fit.shape_parameters.tolist(),
                "effective_areas_acres": fit.effective_areas_acres.tolist(),
                "objective": fit.objective,
                "optimizer_success": fit.optimizer_success,
                "optimizer_message": fit.optimizer_message,
            }
            for fit in fits
        },
    }
    (output_dir / "best_parameters.json").write_text(json.dumps(fit_payload, indent=2), encoding="utf-8")
    figures = make_plots(output_dir, ts, audit, summary, holdout_id, fits)

    print("\nData provenance")
    print(json.dumps(provenance, indent=2))
    print("\nGlobal calibration and held-out validation")
    print(comparison.round(4).to_string(index=False))
    print("\nRTK parameters")
    print(parameters.round(4).to_string(index=False))
    print(f"\nSelected by held-out RMSE: {selected_model}")
    print(f"Artifacts: {output_dir}")

    return {
        "paths": paths,
        "output_dir": output_dir,
        "forcing": forcing,
        "audit": audit,
        "provenance": provenance,
        "timeseries": ts,
        "events": events,
        "event_summary": summary,
        "event_indices": indices,
        "holdout_id": holdout_id,
        "train_ids": train_ids,
        "fits": fits,
        "comparison": comparison,
        "event_metrics": event_metrics,
        "parameters": parameters,
        "predictions": predictions,
        "selected_model": selected_model,
        "figures": figures,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--interval", default="15min")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--maxiter-single", type=int)
    parser.add_argument("--maxiter-triple", type=int)
    args = parser.parse_args()
    run_experiment(
        args.repo_root,
        output_dir=args.output_dir,
        interval=args.interval,
        seed=args.seed,
        maxiter_single=args.maxiter_single,
        maxiter_triple=args.maxiter_triple,
    )


if __name__ == "__main__":
    main()
