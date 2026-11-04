"""Event one-to-one diagnostics using the supplied MSDGC Rev. 5.8 zone durations.

Confirmed by the supplied Volume II, pp. 70-71 excerpts (D in minutes):
    conveyance = min(30, max(15, D / 24))
    storage    = min(240, max(20, D / 4))   # MSDGC calls this zone Overflow
    treatment  = max(30, 0.75 * D)

Implementation choices, NOT established by those excerpts:
* Each observed/model zone volume is maximized independently within the event.
* Window placement is continuous, including fractional reporting intervals.
* The input flow basis, interval support, and event boundaries are supplied by
  the caller. No baseflow subtraction or capacity-threshold subtraction occurs.
* Lin CCC uses population moments. The mean of the three zone CCCs is exported
  as cinci_score for compatibility; this is not an MSDGC compliance decision.

Sampling conventions:
    interval-start: q[i] is a mean rate on [t[i], t[i] + step).
    interval-end:   q[i] is a mean rate on [t[i] - step, t[i]).
    instantaneous:  q[i] is a point value; linearly interpolate between points.

Rates must be in CFS. Volumes are million US gallons (MG). The default expected
step is 5 minutes. Gaps, duplicates, nonfinite values, and negative flows are
errors by default. Coarser-than-5-minute data require explicit allow_coarse=True and are never
upsampled. Such outputs are native-resolution diagnostics, not compliance assessments. Event IDs must identify complete response windows, including tails.

Dependencies: numpy, pandas, plotly. SparseHydro is not required to plot exports.
"""
from __future__ import annotations

import html
import math
import warnings
from typing import Iterable

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# Exactly 1728 cubic inches / 231 cubic inches per US gallon.
CFS_SECONDS_TO_MG = (1728.0 / 231.0) / 1_000_000.0
# The old (49, 128) and April-July presets were dataset-specific, not MSDGC rules.
DEFAULT_VALIDATION_EVENT_IDS: tuple[int, ...] = ()
DEFAULT_CRITICAL_MONTHS: tuple[int, ...] = ()
ZONES = ("conveyance", "storage", "treatment")
PANELS = (
    ("peak", "Peak flow (supplemental)", "CFS"),
    ("conveyance", "Conveyance window volume", "MG"),
    ("storage", "Overflow / storage window volume", "MG"),
    ("treatment", "Treatment window volume", "MG"),
)
SAMPLE_KINDS = ("interval-start", "interval-end", "instantaneous")
FLOW_BASES = ("total", "rdii", "unspecified")


def zone_durations(duration_minutes: float) -> dict[str, float]:
    """Return the exact duration rules, with inclusive minimum/maximum clamps.

    :param duration_minutes: Positive event duration in minutes.
    :type duration_minutes: float
    :returns: Conveyance, storage and treatment durations in minutes.
    :rtype: dict[str, float]
    """
    if not np.isfinite(duration_minutes) or duration_minutes <= 0:
        raise ValueError("Event duration must be positive and finite.")
    return {
        "conveyance": min(30.0, max(15.0, duration_minutes / 24.0)),
        "storage": min(240.0, max(20.0, duration_minutes / 4.0)),
        "treatment": max(30.0, 0.75 * duration_minutes),
    }


def maximum_window_volume(
    flow: Iterable[float],
    duration_seconds: float,
    step_seconds: float = 300.0,
    sample_kind: str = "interval-start",
) -> dict[str, float]:
    """Exact moving maximum for the declared piecewise-constant/linear series.

    Returns volume_mg and window start/end offsets from the beginning of the
    series' temporal support. Observed and modeled calls must use the SAME
    duration. A window that does not fit raises ValueError; it is never clipped.
    No extrapolation, gap filling, or flow clipping is performed here.

    :param flow: Finite flow rates in cubic feet per second.
    :type flow: Iterable[float]
    :param duration_seconds: Positive moving-window duration in seconds, within series support.
    :type duration_seconds: float
    :param step_seconds: Positive reporting interval in seconds.
    :type step_seconds: float
    :param sample_kind: Sampling convention: interval-start, interval-end or instantaneous.
    :type sample_kind: str
    :returns: Maximum volume in MG and window start/end offsets in seconds.
    :rtype: dict[str, float]
    """
    q = np.asarray(list(flow) if not isinstance(flow, np.ndarray) else flow, dtype=float)
    if q.ndim != 1 or len(q) == 0 or not np.isfinite(q).all():
        raise ValueError("flow must be a nonempty finite one-dimensional sequence.")
    if sample_kind not in SAMPLE_KINDS:
        raise ValueError(f"Unknown sample_kind: {sample_kind!r}")
    if not np.isfinite(step_seconds) or step_seconds <= 0:
        raise ValueError("step_seconds must be positive and finite.")
    if not np.isfinite(duration_seconds) or duration_seconds <= 0:
        raise ValueError("duration_seconds must be positive and finite.")
    linear = sample_kind == "instantaneous"
    if linear and len(q) < 2:
        raise ValueError("Instantaneous integration requires at least two samples.")
    interval_count = len(q) - 1 if linear else len(q)
    edges = np.arange(interval_count + 1, dtype=float) * step_seconds
    total = float(edges[-1])
    tol = max(1e-9, total * 1e-12)
    if duration_seconds > total + tol:
        raise ValueError("Requested window exceeds the event's temporal support.")
    # Only absorb floating-point roundoff at an otherwise identical endpoint.
    width = min(float(duration_seconds), total)
    last_start = total - width
    candidates = np.unique(np.concatenate(([0.0, last_start], edges, edges - width)))
    candidates = candidates[(candidates >= 0.0) & (candidates <= last_start)]

    if linear:
        slopes = np.diff(q) / step_seconds
        cumulative = np.concatenate(([0.0], np.cumsum((q[:-1] + q[1:]) * 0.5 * step_seconds)))

        def integral(t: np.ndarray) -> np.ndarray:
            t = np.clip(t, 0.0, total)
            idx = np.minimum(np.searchsorted(edges, t, side="right") - 1, len(q) - 2)
            local = t - edges[idx]
            return cumulative[idx] + q[idx] * local + 0.5 * slopes[idx] * local**2

        # d/da integral[a, a+w] = q(a+w) - q(a). It is linear between
        # breakpoints. Interior stationary points can be the true maxima.
        if len(candidates) > 1:
            derivative = np.interp(candidates + width, edges, q) - np.interp(candidates, edges, q)
            delta = np.diff(derivative)
            fraction = np.divide(-derivative[:-1], delta,
                                 out=np.full_like(delta, np.nan), where=delta != 0)
            interior = np.isfinite(fraction) & (fraction > 0) & (fraction < 1)
            roots = candidates[:-1][interior] + fraction[interior] * np.diff(candidates)[interior]
            candidates = np.unique(np.concatenate((candidates, roots)))
    else:
        cumulative = np.concatenate(([0.0], np.cumsum(q * step_seconds)))

        def integral(t: np.ndarray) -> np.ndarray:
            """Integrate flow from the beginning of temporal support to each offset.

            :param t: Offsets in seconds from the beginning of temporal support.
            :type t: numpy.ndarray
            :returns: Cumulative volume in cubic feet at each offset.
            :rtype: numpy.ndarray
            """
            return np.interp(t, edges, cumulative)

    volumes = integral(candidates + width) - integral(candidates)
    best = int(np.argmax(volumes))
    return {
        "volume_mg": float(volumes[best] * CFS_SECONDS_TO_MG),
        "start_seconds": float(candidates[best]),
        "end_seconds": float(candidates[best] + width),
    }


def _validate_step(step_minutes: float) -> None:
    """Require a finite reporting interval greater than zero and at most five minutes.

    :param step_minutes: Reporting interval in minutes; values above five require allow_coarse.
    :type step_minutes: float
    """
    if not np.isfinite(step_minutes) or not 0 < step_minutes <= 5:
        raise ValueError("step_minutes must be > 0 and <= 5. Coarser data need an approved method.")


def _event_split(event: pd.DataFrame, event_id: int,
                 validation_event_ids: tuple[int, ...] | None) -> str:
    """Resolve a consistent calibration or validation label for an event.

    :param event: Rows belonging to one event.
    :type event: pandas.DataFrame
    :param event_id: Identifier of the complete event response window.
    :type event_id: int
    :param validation_event_ids: Optional validation IDs overriding split labels; an empty tuple selects none.
    :type validation_event_ids: tuple[int, ...] or None
    :returns: The calibration or validation label.
    :rtype: str
    """
    if validation_event_ids is not None:
        return "validation" if event_id in validation_event_ids else "calibration"
    if "split" not in event:
        return "calibration"
    labels = event["split"].astype("string").str.strip().str.lower()
    if labels.isna().any() or labels.nunique() != 1 or labels.iloc[0] not in ("calibration", "validation"):
        raise ValueError(f"Event {event_id}: split must be consistently calibration or validation.")
    return str(labels.iloc[0])


def event_diagnostics(
    predictions: pd.DataFrame,
    experiment: str,
    validation_event_ids: tuple[int, ...] | None = None,
    critical_months: tuple[int, ...] = DEFAULT_CRITICAL_MONTHS,
    *,
    step_minutes: float = 5.0,
    sample_kind: str = "interval-start",
    flow_basis: str = "unspecified",
    negative_flow_policy: str = "error",
    on_invalid: str = "error",
    allow_coarse: bool = False,
) -> pd.DataFrame:
    """Calculate event metrics with explicit support, QC, and window locations.

    validation_event_ids=None uses a split column, else all events are calibration.
    An explicit tuple overrides a split column; () means no validation events.
    critical_months controls highlighting only and has no effect on scores.
    allow_coarse=True explicitly permits native coarse-resolution diagnostics.
    on_invalid='flag' retains bad events as NaN rows with a qc_message.
    A short event retains its valid peak/zone metrics and flags unsupported zones.

    :param predictions: Table containing datetime, event_id, observed_cfs and the experiment flow column.
    :type predictions: pandas.DataFrame
    :param experiment: Experiment name identifying the modeled flow column or diagnostics.
    :type experiment: str
    :param validation_event_ids: Optional validation IDs overriding split labels; an empty tuple selects none.
    :type validation_event_ids: tuple[int, ...] or None
    :param critical_months: Calendar months highlighted in plots, without affecting scores.
    :type critical_months: tuple[int, ...]
    :param step_minutes: Reporting interval in minutes; values above five require allow_coarse.
    :type step_minutes: float
    :param sample_kind: Sampling convention: interval-start, interval-end or instantaneous.
    :type sample_kind: str
    :param flow_basis: Declared flow basis: total, rdii or unspecified.
    :type flow_basis: str
    :param negative_flow_policy: Whether negative flows raise an error or are explicitly clipped.
    :type negative_flow_policy: str
    :param on_invalid: Whether invalid events raise an error or remain as flagged rows.
    :type on_invalid: str
    :param allow_coarse: Whether to permit diagnostics at native intervals above five minutes.
    :type allow_coarse: bool
    :returns: Event peaks, zone volumes, window locations and quality flags.
    :rtype: pandas.DataFrame
    """
    if allow_coarse and np.isfinite(step_minutes) and step_minutes > 5:
        warnings.warn("Native coarse-resolution diagnostic; not a 5-minute MSDGC compliance assessment.", UserWarning, stacklevel=2)
    else:
        _validate_step(step_minutes)
    if sample_kind not in SAMPLE_KINDS or flow_basis not in FLOW_BASES:
        raise ValueError("Unknown sample_kind or flow_basis.")
    if negative_flow_policy not in ("error", "clip") or on_invalid not in ("error", "flag"):
        raise ValueError("negative_flow_policy must be error/clip; on_invalid must be error/flag.")
    if any(month not in range(1, 13) for month in critical_months):
        raise ValueError("Highlight months must be integers from 1 to 12.")
    if not predictions.columns.is_unique:
        raise ValueError("Duplicate input column names are not allowed.")
    required = {"datetime", "event_id", "observed_cfs", experiment}
    missing = required.difference(predictions.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    frame = predictions.copy()
    frame["datetime"] = pd.to_datetime(frame["datetime"], errors="raise")
    if frame["datetime"].isna().any() or not pd.api.types.is_datetime64_any_dtype(frame["datetime"]):
        raise ValueError("datetime must contain valid timestamps with one consistent timezone.")
    ids = pd.to_numeric(frame["event_id"], errors="raise")
    if not np.isfinite(ids).all() or not np.equal(ids, np.floor(ids)).all():
        raise ValueError("event_id must be finite integers; nonpositive IDs are non-events.")
    frame["event_id"] = ids.astype("int64")
    frame = frame.loc[frame["event_id"].gt(0)].copy()
    if frame.empty:
        raise ValueError("No positive event IDs were found.")
    if validation_event_ids is not None:
        unknown = set(validation_event_ids).difference(frame["event_id"])
        if unknown:
            raise ValueError(f"Validation IDs not present in the input: {sorted(unknown)}")
    if flow_basis == "unspecified":
        warnings.warn("Flow basis is unspecified. Do not interpret output as total-flow MSDGC compliance.",
                      UserWarning, stacklevel=2)
    # One time series per invocation. Mixing meters with identical timestamps
    # would otherwise merge physically different measurements into one event.
    overlapping_times = set(frame.loc[frame["datetime"].duplicated(keep=False), "datetime"])
    rows: list[dict] = []
    step_seconds = step_minutes * 60.0
    for event_id, event in frame.groupby("event_id", sort=True):
        event = event.sort_values("datetime", kind="stable")
        first, last = event["datetime"].iloc[0], event["datetime"].iloc[-1]
        start = first - pd.Timedelta(seconds=step_seconds) if sample_kind == "interval-end" else first
        end = last + pd.Timedelta(seconds=step_seconds) if sample_kind == "interval-start" else last
        duration_minutes = (end - start).total_seconds() / 60.0
        row: dict = {
            "experiment": experiment, "event_id": int(event_id),
            "start": start, "end": end, "duration_minutes": duration_minutes,
            "n_samples": len(event), "step_minutes": step_minutes,
            "sample_kind": sample_kind, "flow_basis": flow_basis,
            "coarse_resolution": step_minutes > 5,
            "split": _event_split(event, int(event_id), validation_event_ids),
            "critical_month": int(start.month in critical_months),
            "negative_flow_policy": negative_flow_policy,
            "observed_negative_count": 0, "modeled_negative_count": 0,
            "qc_status": "ok", "qc_message": "", "zone_complete": False,
            "observed_peak": np.nan, "modeled_peak": np.nan,
        }
        for zone in ZONES:
            row[f"{zone}_minutes"] = np.nan
            row[f"{zone}_status"] = "invalid_event"
            for source in ("observed", "modeled"):
                row[f"{source}_{zone}"] = np.nan
                row[f"{source}_{zone}_start"] = pd.NaT
                row[f"{source}_{zone}_end"] = pd.NaT
        try:
            if event["datetime"].isin(overlapping_times).any():
                raise ValueError("Duplicate timestamps, including possible overlapping events or mixed meters.")
            differences = event["datetime"].diff().dt.total_seconds().iloc[1:].to_numpy()
            if differences.size and not np.allclose(differences, step_seconds, rtol=0, atol=1e-6):
                raise ValueError(f"Gaps or irregular timestamps; expected {step_minutes:g}-minute spacing.")
            if len(event) < 2:
                raise ValueError("At least two samples are required to validate the event time grid.")
            observed = pd.to_numeric(event["observed_cfs"], errors="raise").to_numpy(dtype=float)
            modeled = pd.to_numeric(event[experiment], errors="raise").to_numpy(dtype=float)
            if not np.isfinite(observed).all() or not np.isfinite(modeled).all():
                raise ValueError("Nonfinite observed/modeled flow; no independent dropping of time samples is allowed.")
            for source, q in (("observed", observed), ("modeled", modeled)):
                row[f"{source}_negative_count"] = int(np.count_nonzero(q < 0))
            if (observed < 0).any() or (modeled < 0).any():
                if negative_flow_policy == "error":
                    raise ValueError("Negative flow; investigate or explicitly select negative_flow_policy='clip'.")
                observed, modeled = np.maximum(observed, 0), np.maximum(modeled, 0)
                row["qc_status"] = "modified"
                row["qc_message"] = "Negative flows explicitly clipped for BOTH peaks and volumes."
            row["observed_peak"], row["modeled_peak"] = float(observed.max()), float(modeled.max())
            for zone, minutes in zone_durations(duration_minutes).items():
                row[f"{zone}_minutes"] = minutes
                if minutes > duration_minutes + 1e-9:
                    row[f"{zone}_status"] = "insufficient_duration"
                    continue
                for source, q in (("observed", observed), ("modeled", modeled)):
                    result = maximum_window_volume(q, minutes * 60, step_seconds, sample_kind)
                    row[f"{source}_{zone}"] = result["volume_mg"]
                    row[f"{source}_{zone}_start"] = start + pd.to_timedelta(result["start_seconds"], unit="s")
                    row[f"{source}_{zone}_end"] = start + pd.to_timedelta(result["end_seconds"], unit="s")
                row[f"{zone}_status"] = "ok"
            row["zone_complete"] = all(row[f"{zone}_status"] == "ok" for zone in ZONES)
            if not row["zone_complete"]:
                row["qc_status"] = "partial"
                row["qc_message"] = (row["qc_message"] + " Event too short for at least one required zone; no window was shortened.").strip()
        except (ValueError, TypeError) as exc:
            if on_invalid == "error":
                raise ValueError(f"Event {event_id}, experiment {experiment!r}: {exc}") from exc
            row["qc_status"], row["qc_message"] = "invalid", str(exc)
            for metric, _, _ in PANELS:
                row[f"observed_{metric}"] = row[f"modeled_{metric}"] = np.nan
        rows.append(row)
    result = pd.DataFrame(rows)
    problem_count = int(result["qc_status"].ne("ok").sum())
    if problem_count:
        warnings.warn(f"{experiment}: {problem_count} event(s) have QC flags; inspect qc_status/qc_message.",
                      UserWarning, stacklevel=2)
    return result


def agreement(observed: Iterable[float], modeled: Iterable[float]) -> dict[str, float | int]:
    """Pairwise-finite event agreement. No pass/fail thresholds are imposed.

    r2 retains the old Pearson-r-squared value as a compatibility alias.
    slope retains the old through-origin OLS slope as a compatibility alias.
    r2_1to1 uses predictions directly: 1 - SSE/SST, with no fitted regression.
    CCC uses population covariance/variances consistently (ddof=0).
    Undefined statistics are NaN, including CCC for fewer than two pairs or
    identical constant series. Such cases are never assigned a perfect score.

    :param observed: Observed values in matching sample order.
    :type observed: array-like
    :param modeled: Modeled values paired with observations.
    :type modeled: Iterable[float]
    :returns: Agreement statistics and counts of retained and excluded pairs.
    :rtype: dict[str, float | int]
    """
    def as_array(values: Iterable[float]) -> np.ndarray:
        """Convert an iterable to a floating-point array.

        :param values: Values to convert or inspect.
        :type values: array-like
        :returns: Floating-point values in input order.
        :rtype: numpy.ndarray
        """
        if isinstance(values, (np.ndarray, pd.Series, list, tuple)):
            return np.asarray(values, dtype=float)
        return np.asarray(list(values), dtype=float)

    x, y = as_array(observed), as_array(modeled)
    if x.ndim != 1 or y.ndim != 1 or x.shape != y.shape:
        raise ValueError("Agreement inputs must be equal-length one-dimensional arrays.")
    finite = np.isfinite(x) & np.isfinite(y)
    n_total = len(x)
    x, y = x[finite], y[finite]
    result = {key: np.nan for key in (
        "pearson_r", "pearson_r2", "r2", "r2_1to1", "ccc", "slope_origin", "slope",
        "ols_slope", "ols_intercept", "bias_pct", "rmse",
    )}
    result.update(n=len(x), n_total=n_total, n_excluded=n_total - len(x))
    if not len(x):
        return result
    residuals = y - x
    result["rmse"] = float(np.sqrt(np.mean(residuals**2)))
    if np.sum(x) != 0:
        result["bias_pct"] = float(100.0 * np.sum(residuals) / np.sum(x))
    xx = float(np.dot(x, x))
    if xx > 0:
        result["slope_origin"] = result["slope"] = float(np.dot(x, y) / xx)
    if len(x) < 2:
        return result
    # Floating-point means of repeated decimals need not equal that decimal.
    # Detect exact constants first so a constant pair cannot acquire fake variance.
    mean_x = float(x[0]) if np.all(x == x[0]) else float(np.mean(x))
    mean_y = float(y[0]) if np.all(y == y[0]) else float(np.mean(y))
    dx, dy = x - mean_x, y - mean_y
    vx, vy, covariance = float(np.mean(dx**2)), float(np.mean(dy**2)), float(np.mean(dx * dy))
    denominator = vx + vy + (mean_x - mean_y)**2
    if denominator > 0:
        result["ccc"] = float(np.clip(2 * covariance / denominator, -1.0, 1.0))
    if vx > 0 and vy > 0:
        result["pearson_r"] = float(np.clip(covariance / np.sqrt(vx * vy), -1.0, 1.0))
        result["pearson_r2"] = result["r2"] = result["pearson_r"]**2
    if vx > 0:
        result["r2_1to1"] = float(1.0 - np.sum(residuals**2) / np.sum(dx**2))
        result["ols_slope"] = covariance / vx
        result["ols_intercept"] = float(mean_y - result["ols_slope"] * mean_x)
    return result


def _complete_zone_mask(values: pd.DataFrame) -> pd.Series:
    """Select events with finite metrics for every observed and modeled zone.

    :param values: Values to convert or inspect.
    :type values: pandas.DataFrame
    :returns: Boolean mask aligned with the input index.
    :rtype: pandas.Series
    """
    columns = [f"{source}_{zone}" for zone in ZONES for source in ("observed", "modeled")]
    mask = pd.Series(np.isfinite(values[columns].to_numpy(dtype=float)).all(axis=1), index=values.index)
    if "zone_complete" in values:
        mask &= values["zone_complete"].eq(True)
    return mask


def _metric_values(group: pd.DataFrame, metric: str) -> tuple[np.ndarray, np.ndarray]:
    """Extract paired metrics, excluding incomplete events from zone comparisons.

    :param group: Event diagnostics for the selected experiment and split.
    :type group: pandas.DataFrame
    :param metric: Peak or zone metric name.
    :type metric: str
    :returns: Observed and modeled metric arrays in matching event order.
    :rtype: tuple[numpy.ndarray, numpy.ndarray]
    """
    x, y = group[f"observed_{metric}"].to_numpy(dtype=float).copy(), group[f"modeled_{metric}"].to_numpy(dtype=float).copy()
    if metric in ZONES:
        incomplete = ~_complete_zone_mask(group).to_numpy()
        x[incomplete] = y[incomplete] = np.nan
    return x, y


def summarize(events: pd.DataFrame) -> pd.DataFrame:
    """Separate calibration/validation summaries; zones share complete events.

    The mean-zone score is undefined unless all three CCCs are finite. No nanmean
    fallback is used. A high mean never substitutes for individual zone scores.

    :param events: Event table to group, summarize or plot.
    :type events: pandas.DataFrame
    :returns: Agreement statistics by experiment, split and metric.
    :rtype: pandas.DataFrame
    """
    if events.empty:
        raise ValueError("No event diagnostics to summarize.")
    rows = []
    for experiment, group in events.groupby("experiment", sort=False):
        for split in ("calibration", "validation"):
            selected = group.loc[group["split"].eq(split)]
            zone_stats = []
            for metric, _, _ in PANELS:
                stats = agreement(*_metric_values(selected, metric))
                rows.append({"experiment": experiment, "split": split, "metric": metric, **stats})
                if metric in ZONES:
                    zone_stats.append(stats)
            cccs = [stats["ccc"] for stats in zone_stats]
            rows.append({
                "experiment": experiment, "split": split, "metric": "cinci_score",
                "ccc": float(np.mean(cccs)) if np.isfinite(cccs).all() else np.nan,
                "n": zone_stats[0]["n"], "n_total": len(selected),
                "n_excluded": zone_stats[0]["n_excluded"],
            })
    return pd.DataFrame(rows)


def _axis_limit(values: pd.DataFrame, metric: str, overrides: dict[str, float]) -> float:
    """Choose a common nonnegative axis maximum without hiding data.

    :param values: Values to convert or inspect.
    :type values: pandas.DataFrame
    :param metric: Peak or zone metric name.
    :type metric: str
    :param overrides: Optional explicit axis maxima keyed by metric.
    :type overrides: dict[str, float]
    :returns: Positive common axis maximum.
    :rtype: float
    """
    raw = values[[f"observed_{metric}", f"modeled_{metric}"]].to_numpy(dtype=float)
    finite = raw[np.isfinite(raw)]
    maximum = float(finite.max()) if finite.size else 0.0
    if finite.size and finite.min() < 0:
        raise ValueError("Negative diagnostic values would be hidden by nonnegative axes.")
    if metric in overrides:
        limit = float(overrides[metric])
        if not np.isfinite(limit) or limit <= 0:
            raise ValueError("Axis maxima must be positive and finite.")
        if limit < maximum:
            raise ValueError(f"{metric} axis maximum {limit:g} hides data (maximum {maximum:g}).")
        return limit
    return max(maximum * 1.08, 1e-9)


def _fmt(value: float, digits: int = 3) -> str:
    """Format finite values or label undefined statistics.

    :param value: Numeric value to format.
    :type value: float
    :param digits: Number of decimal places for finite values.
    :type digits: int
    :returns: Formatted value or undefined label.
    :rtype: str
    """
    return f"{value:.{digits}f}" if np.isfinite(value) else "undefined"


def make_figure(
    events: pd.DataFrame,
    experiment: str,
    axis_max: dict[str, float] | None = None,
    critical_months: tuple[int, ...] = DEFAULT_CRITICAL_MONTHS,
    *,
    show_density: bool = False,
) -> go.Figure:
    """Equal-scale one-to-one plots. Density is optional, not a statistical test.

    :param events: Event table to group, summarize or plot.
    :type events: pandas.DataFrame
    :param experiment: Experiment name identifying the modeled flow column or diagnostics.
    :type experiment: str
    :param axis_max: Optional shared observed/modeled axis maxima keyed by metric.
    :type axis_max: dict[str, float] or None
    :param critical_months: Calendar months highlighted in plots, without affecting scores.
    :type critical_months: tuple[int, ...]
    :param show_density: Whether to overlay descriptive calibration density contours.
    :type show_density: bool
    :returns: Four-panel event agreement figure.
    :rtype: plotly.graph_objects.Figure
    """
    axis_max = axis_max or {}
    unknown = set(axis_max).difference(panel[0] for panel in PANELS)
    if unknown:
        raise ValueError(f"Unknown axis metrics: {sorted(unknown)}")
    values = events.loc[events["experiment"].eq(experiment)].copy()
    if values.empty:
        raise ValueError(f"No diagnostics for experiment {experiment!r}")
    summary = summarize(values)
    figure = make_subplots(rows=2, cols=2, vertical_spacing=0.16, horizontal_spacing=0.12,
                           subplot_titles=[panel[1] for panel in PANELS])
    is_cal = values["split"].eq("calibration")
    highlighted = values["critical_month"].eq(1)
    months = ",".join(map(str, critical_months))
    categories = [
        (f"Calibration: highlighted months ({months})" if months else "Calibration: highlighted",
         is_cal & highlighted, "circle", "#2563eb"),
        ("Calibration" if not highlighted.any() else "Calibration: other months",
         is_cal & ~highlighted, "diamond", "#0d9488"),
        ("Validation", values["split"].eq("validation"), "star", "#dc2626"),
    ]
    for index, (metric, _, unit) in enumerate(PANELS):
        row, col = index // 2 + 1, index % 2 + 1
        suffix = "" if index == 0 else str(index + 1)
        limit = _axis_limit(values, metric, axis_max)
        eligible = np.isfinite(values[[f"observed_{metric}", f"modeled_{metric}"]].to_numpy(dtype=float)).all(axis=1)
        if metric in ZONES:
            eligible &= _complete_zone_mask(values).to_numpy()
        calibration = values.loc[is_cal & eligible]
        if show_density and len(calibration) >= 10 and calibration[f"observed_{metric}"].nunique() > 1 and calibration[f"modeled_{metric}"].nunique() > 1:
            figure.add_trace(go.Histogram2dContour(
                x=calibration[f"observed_{metric}"], y=calibration[f"modeled_{metric}"],
                name="Calibration density (descriptive)", legendgroup="density", showlegend=index == 0,
                showscale=False, hoverinfo="skip", nbinsx=20, nbinsy=20,
                contours={"coloring": "heatmap", "showlines": False},
                colorscale=[[0, "rgba(37,99,235,0)"], [1, "rgba(37,99,235,0.25)"]],
            ), row=row, col=col)
        figure.add_trace(go.Scatter(
            x=[0, limit], y=[0, limit], mode="lines", name="1:1", legendgroup="identity",
            showlegend=index == 0, hoverinfo="skip", line={"color": "#555", "dash": "dash"},
        ), row=row, col=col)
        for label, mask, symbol, color in categories:
            subset = values.loc[mask & eligible]
            if subset.empty:
                continue
            if metric == "peak":
                custom = np.column_stack([subset["event_id"], subset["start"].astype(str)])
                detail = ""
            else:
                custom = np.column_stack([
                    subset["event_id"], subset["start"].astype(str), subset[f"{metric}_minutes"],
                    subset[f"observed_{metric}_start"].astype(str), subset[f"observed_{metric}_end"].astype(str),
                    subset[f"modeled_{metric}_start"].astype(str), subset[f"modeled_{metric}_end"].astype(str),
                ])
                detail = ("<br>Window: %{customdata[2]:.5g} min"
                          "<br>Observed window: %{customdata[3]} to %{customdata[4]}"
                          "<br>Modeled window: %{customdata[5]} to %{customdata[6]}")
            figure.add_trace(go.Scatter(
                x=subset[f"observed_{metric}"], y=subset[f"modeled_{metric}"], mode="markers",
                name=label, legendgroup=label, showlegend=index == 0,
                marker={"size": 11 if symbol == "star" else 8, "symbol": symbol, "color": color,
                        "opacity": 0.95 if symbol == "star" else 0.72,
                        "line": {"color": "white", "width": 0.6}},
                customdata=custom,
                hovertemplate=("Event %{customdata[0]}<br>Start: %{customdata[1]}<br>"
                               f"Observed: %{{x:.6g}} {unit}<br>Modeled: %{{y:.6g}} {unit}"
                               + detail + "<extra></extra>"),
            ), row=row, col=col)
        lines = []
        for split in ("calibration", "validation"):
            stats = summary.loc[summary["metric"].eq(metric) & summary["split"].eq(split)].iloc[0]
            if split == "validation" and stats["n_total"] == 0:
                continue
            lines.append(
                f"<b>{split.title()}: n={int(stats['n'])}/{int(stats['n_total'])}</b>"
                f"<br>CCC={_fmt(stats['ccc'])}; slope(0)={_fmt(stats['slope_origin'])}"
                f"<br>Pearson r<sup>2</sup>={_fmt(stats['pearson_r2'])}; bias={_fmt(stats['bias_pct'], 1)}%"
            )
        figure.add_annotation(x=0.03, y=0.98, xref=f"x{suffix} domain", yref=f"y{suffix} domain",
                              text="<br>".join(lines), showarrow=False, xanchor="left", yanchor="top",
                              align="left", font={"size": 11}, bgcolor="rgba(255,255,255,0.85)")
        figure.update_xaxes(range=[0, limit], title=f"Observed ({unit})", constrain="domain", row=row, col=col)
        figure.update_yaxes(range=[0, limit], title=f"Modeled ({unit})", scaleanchor=f"x{suffix}",
                            scaleratio=1, constrain="domain", row=row, col=col)
    means = []
    for split in ("calibration", "validation"):
        score = summary.loc[summary["metric"].eq("cinci_score") & summary["split"].eq(split)].iloc[0]
        if score["n_total"]:
            means.append(f"{split.title()}: {_fmt(score['ccc'])} (n={int(score['n'])})")
    bases = ", ".join(values.get("flow_basis", pd.Series(["unspecified"])).astype(str).unique())
    flagged = int(values["qc_status"].ne("ok").sum()) if "qc_status" in values else 0
    figure.update_layout(
        title={"text": f"Event one-to-one agreement: {html.escape(experiment)}"
                       f"<br><sup>Flow basis: {html.escape(bases)} | Mean zone CCC: {'; '.join(means)}</sup>",
               "x": 0.5, "xanchor": "center", "y": 0.985},
        template="plotly_white", height=1120, width=1120, hovermode="closest",
        legend={"orientation": "h", "x": 0.5, "xanchor": "center", "y": -0.10, "yanchor": "top"},
        margin={"l": 80, "r": 45, "t": 130, "b": 220},
    )
    figure.add_annotation(
        x=0, y=-0.17, xref="paper", yref="paper", xanchor="left", yanchor="top", showarrow=False,
        align="left", font={"size": 11},
        text=("Zone panels use the same complete-event set; n = used / available. "
              f"QC-flagged events: {flagged}. Native interval: {values.step_minutes.iloc[0]:g} min.<br>"
              "slope(0) = through-origin fit; positive bias = overprediction. "
              "Independent moving maxima do not score timing.<br>"
              "MSDGC duration rules applied. Numerical conventions are explicit; no formal compliance determination."),
    )
    return figure


