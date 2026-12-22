"""Prophet-style Fourier seasonalities for dry-weather (sanitary) flow.

Adapts the seasonality model of Prophet (Taylor & Letham 2018,
https://meta.github.io/prophet/):

* Each seasonality is a truncated Fourier series
  ``sum_n a_n sin(2 pi n t / P) + b_n cos(2 pi n t / P)`` with ``t`` in days
  since 1970-01-01 (local wall time), period ``P`` [days] and ``N`` terms.
* A seasonality may be **conditional**: its features are zero outside a
  calendar subset (e.g. a separate daily curve for weekends).
* **Additive** seasonalities add cfs to the level; **multiplicative** ones
  scale it: ``q = level * (1 + sum mult) + sum add``.
* Coefficients have independent ``Normal(0, prior_scale)`` priors on
  absmax-scaled flow, with a Gaussian likelihood. The fitted coefficients are
  the MAP estimate: a ridge solve with penalty ``sigma**2 / prior_scale**2``,
  alternated with the noise ``sigma`` until both converge. Smaller prior
  scales dampen a seasonality; Prophet's default of 10 barely regularizes.
* ``fourier_order="auto"`` enables a seasonality only when the training span
  covers at least two periods and samples are finer than one period (Prophet's
  rule: two years for yearly, two weeks for weekly, two days for daily).

Prophet's piecewise-linear trend is not adopted: the level comes from the
calibrated sanitary mean (``trend="flat"``) or a smoothed observed background
(``trend="rolling"``), so the fit uses the matching trend.
"""

from __future__ import annotations

import re
import warnings
from collections.abc import Mapping
from dataclasses import dataclass
from functools import cached_property
from typing import Any

import numpy as np
import pandas as pd

# Prophet's built-ins: name -> (period [days], default Fourier order).
BUILTIN_SEASONALITIES: dict[str, tuple[float, int]] = {
    "daily": (1.0, 4), "weekly": (7.0, 3), "yearly": (365.25, 10),
}
_DAYS = ("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday")
_MONTHS = ("january", "february", "march", "april", "may", "june", "july", "august",
           "september", "october", "november", "december")
_ALL_DAYS, _ALL_MONTHS = tuple(range(7)), tuple(range(1, 13))
_NAMED_CONDITIONS = {"weekday": (0, 1, 2, 3, 4), "weekend": (5, 6)}
_NAME = re.compile(r"[a-z][a-z0-9_]*")
_EPOCH = pd.Timestamp("1970-01-01")
_GRID_STEP = pd.Timedelta(minutes=5)


def _days_since_epoch(datetimes) -> np.ndarray:
    t = pd.DatetimeIndex(datetimes)
    if t.tz is not None:
        t = t.tz_localize(None)                        # local wall time drives sanitary use
    return (t - _EPOCH).total_seconds().to_numpy() / 86400.0


def fourier_features(datetimes, period_days: float, order: int) -> np.ndarray:
    """Prophet's ``fourier_series``: columns ``sin1, cos1, sin2, cos2, ...``."""
    if order < 1 or not period_days > 0:
        raise ValueError("Fourier features need order >= 1 and a positive period")
    angle = 2 * np.pi * _days_since_epoch(datetimes)[:, None] * np.arange(1, order + 1) / period_days
    return np.stack((np.sin(angle), np.cos(angle)), axis=-1).reshape(len(angle), 2 * order)


def _calendar_values(values, names: tuple[str, ...], first: int, what: str) -> tuple[int, ...]:
    out = set()
    for value in values:
        if isinstance(value, str) and value.lower() in names:
            out.add(names.index(value.lower()) + first)
        elif isinstance(value, (int, np.integer)) and not isinstance(value, bool) and first <= value < first + len(names):
            out.add(int(value))
        else:
            raise ValueError(f"Unknown {what} {value!r} in a seasonality condition")
    if not out:
        raise ValueError(f"A seasonality condition needs at least one {what}")
    return tuple(sorted(out))


def _parse_condition(condition) -> tuple[str | None, tuple[int, ...], tuple[int, ...]]:
    """``None``, ``"weekday"``, ``"weekend"``, a day name, or ``{"days": [...], "months": [...]}``."""
    if condition is None:
        return None, _ALL_DAYS, _ALL_MONTHS
    if isinstance(condition, str):
        key = condition.lower()
        if key in _NAMED_CONDITIONS:
            return key, _NAMED_CONDITIONS[key], _ALL_MONTHS
        if key in _DAYS:
            return key, (_DAYS.index(key),), _ALL_MONTHS
        raise ValueError(f"Unknown seasonality condition {condition!r}; use 'weekday', 'weekend', "
                         "a day name, or {'days': [...], 'months': [...]}")
    if isinstance(condition, Mapping) and set(condition) <= {"days", "months"} and condition:
        days = _calendar_values(condition.get("days", _ALL_DAYS), _DAYS, 0, "day")
        months = _calendar_values(condition.get("months", _ALL_MONTHS), _MONTHS, 1, "month")
        return "custom", days, months
    raise ValueError(f"Invalid seasonality condition {condition!r}")


@dataclass(frozen=True)
class Seasonality:
    """One Prophet-style seasonality and, once fitted, its coefficients.

    Additive coefficients are in cfs; multiplicative ones are fractions of the
    level. ``days`` (0 = Monday) and ``months`` (1-12) define the condition.
    """

    name: str
    period_days: float
    fourier_order: int
    prior_scale: float = 10.0
    mode: str = "additive"
    condition: str | None = None
    days: tuple[int, ...] = _ALL_DAYS
    months: tuple[int, ...] = _ALL_MONTHS
    coefficients: tuple[float, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not _NAME.fullmatch(self.name):
            raise ValueError(f"Seasonality name {self.name!r} must be lowercase letters, digits and underscores")
        if not (np.isfinite(self.period_days) and self.period_days > 0):
            raise ValueError(f"Seasonality {self.name!r}: period_days must be positive")
        if isinstance(self.fourier_order, bool) or int(self.fourier_order) != self.fourier_order or self.fourier_order < 1:
            raise ValueError(f"Seasonality {self.name!r}: fourier_order must be a positive integer")
        if not (np.isfinite(self.prior_scale) and self.prior_scale > 0):
            raise ValueError(f"Seasonality {self.name!r}: prior_scale must be > 0")
        if self.mode not in ("additive", "multiplicative"):
            raise ValueError(f"Seasonality {self.name!r}: mode must be 'additive' or 'multiplicative'")
        if not set(self.days) <= set(_ALL_DAYS) or not set(self.months) <= set(_ALL_MONTHS):
            raise ValueError(f"Seasonality {self.name!r}: invalid condition days or months")
        if self.coefficients and (len(self.coefficients) != 2 * self.fourier_order
                                  or not np.isfinite(self.coefficients).all()):
            raise ValueError(f"Seasonality {self.name!r}: invalid coefficients")
        object.__setattr__(self, "fourier_order", int(self.fourier_order))
        object.__setattr__(self, "days", tuple(self.days))
        object.__setattr__(self, "months", tuple(self.months))
        object.__setattr__(self, "coefficients", tuple(float(c) for c in self.coefficients))

    @property
    def conditional(self) -> bool:
        return self.days != _ALL_DAYS or self.months != _ALL_MONTHS

    def active(self, datetimes) -> np.ndarray:
        t = pd.DatetimeIndex(datetimes)
        return np.isin(t.dayofweek, self.days) & np.isin(t.month, self.months)

    def features(self, datetimes) -> np.ndarray:
        x = fourier_features(datetimes, self.period_days, self.fourier_order)
        if self.conditional:
            x[~self.active(datetimes)] = 0.0
        return x

    def evaluate(self, datetimes) -> np.ndarray:
        if not self.coefficients:
            raise ValueError(f"Seasonality {self.name!r} is not fitted")
        return self.features(datetimes) @ np.asarray(self.coefficients)


@dataclass(frozen=True)
class FourierSeasonalPattern:
    """Fitted seasonalities; the sanitary level is supplied separately.

    ``sanitary = level * (1 + sum s_k mult_k) + sum s_k add_k`` with
    per-seasonality scales ``s_k`` (1 reproduces the fit).
    """

    seasonalities: tuple[Seasonality, ...]
    trend: str = "flat"
    y_scale_cfs: float = 1.0

    def __post_init__(self) -> None:
        names = [s.name for s in self.seasonalities]
        if not names or len(set(names)) != len(names):
            raise ValueError("A Fourier pattern needs at least one uniquely named seasonality")
        if any(not s.coefficients for s in self.seasonalities):
            raise ValueError("Every seasonality in a pattern must be fitted")
        if self.trend not in ("flat", "rolling"):
            raise ValueError("trend must be 'flat' or 'rolling'")
        object.__setattr__(self, "seasonalities", tuple(self.seasonalities))

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(s.name for s in self.seasonalities)

    @property
    def degrees_of_freedom(self) -> int:
        return sum(2 * s.fourier_order for s in self.seasonalities)

    def components(self, datetimes) -> dict[str, np.ndarray]:
        """Unscaled value of each seasonality (cfs if additive, fraction if multiplicative)."""
        return {s.name: s.evaluate(datetimes) for s in self.seasonalities}

    def combine(self, values: Mapping[str, np.ndarray], scales: Mapping[str, float] | None):
        """Sum scaled seasonality *values* into ``(additive, multiplicative)`` terms."""
        scales = scales or {}
        additive = multiplicative = 0.0
        for s in self.seasonalities:
            term = scales.get(s.name, 1.0) * values[s.name]
            if s.mode == "additive":
                additive = additive + term
            else:
                multiplicative = multiplicative + term
        return additive, multiplicative

    def evaluate(self, datetimes, level, scales: Mapping[str, float] | None = None) -> np.ndarray:
        additive, multiplicative = self.combine(self.components(datetimes), scales)
        return np.asarray(level, dtype=float) * (1 + multiplicative) + additive + np.zeros(len(datetimes))

    def deseasonalize(self, datetimes, flow_cfs) -> np.ndarray:
        """The level implied by observed flow at unit scales."""
        additive, multiplicative = self.combine(self.components(datetimes), None)
        return (np.asarray(flow_cfs, dtype=float) - additive) / (1 + multiplicative)

    @cached_property
    def _grid(self) -> tuple[np.ndarray, np.ndarray]:
        """Unscaled seasonality values on a 5-minute calendar grid covering every phase.

        Summing per-seasonality minima would overstate how low the combined
        profile goes (troughs rarely coincide), so bounds use this grid.
        """
        days = pd.Timedelta(days=max(366.0, *(s.period_days for s in self.seasonalities)))
        step = max(_GRID_STEP, days / 400_000)
        t = pd.date_range("2024-01-01", periods=int(days / step) + 1, freq=step)
        values = np.column_stack([s.evaluate(t) for s in self.seasonalities])
        return values, np.array([s.mode == "multiplicative" for s in self.seasonalities])

    def minimum(self, level: float, scales: Mapping[str, float] | None = None) -> tuple[float, float]:
        """Smallest ``(sanitary flow, 1 + multiplicative)`` over the calendar grid.

        The flow bound also holds for any time-varying level >= *level* while
        the multiplier stays nonnegative.
        """
        values, multiplicative = self._grid
        s = np.array([(scales or {}).get(name, 1.0) for name in self.names])
        multiplier = 1 + values[:, multiplicative] @ s[multiplicative]
        flow = level * multiplier + values[:, ~multiplicative] @ s[~multiplicative]
        return float(flow.min()), float(multiplier.min())

    def minimum_level_cfs(self) -> float:
        """Smallest level keeping sanitary flow nonnegative at unit scales."""
        values, multiplicative = self._grid
        multiplier = 1 + values[:, multiplicative].sum(axis=1)
        if multiplier.min() <= 0:
            raise ValueError("Multiplicative seasonalities can reverse the level; reduce their order or prior_scale")
        return max(0.0, float(np.max(-values[:, ~multiplicative].sum(axis=1) / multiplier)))


def _span_and_spacing(datetimes) -> tuple[float, float]:
    days = np.sort(_days_since_epoch(datetimes))
    steps = np.diff(days)
    steps = steps[steps > 0]
    return float(days[-1] - days[0]), float(steps.min()) if len(steps) else np.inf


def resolve_seasonalities(
    config: Mapping[str, Mapping[str, Any]], datetimes, *, prior_scale: float = 10.0,
    mode: str = "additive", max_period_days: float | None = None,
) -> tuple[list[Seasonality], dict[str, str]]:
    """Turn seasonality settings into unfitted :class:`Seasonality` specs.

    *config* maps names to ``period_days`` (optional for daily/weekly/yearly),
    ``fourier_order`` (``"auto"``, ``True``, ``False`` or an integer),
    ``prior_scale``, ``mode`` and ``condition``; missing prior scale and mode
    use the defaults. ``"auto"`` follows Prophet: enable when the training
    *datetimes* span two periods with sub-period sampling. Periods longer than
    *max_period_days* (e.g. absorbed by a rolling level) are disabled under
    ``"auto"`` and rejected otherwise.

    :returns: ``(specs, notes)``, notes explaining each disabled seasonality.
    """
    span, spacing = _span_and_spacing(datetimes)
    specs, notes = [], {}
    allowed = {"period_days", "fourier_order", "prior_scale", "mode", "condition"}
    for name, options in config.items():
        options = dict(options or {})
        if unknown := set(options) - allowed:
            raise ValueError(f"Seasonality {name!r}: unknown options {sorted(unknown)}; use {sorted(allowed)}")
        period, default_order = BUILTIN_SEASONALITIES.get(name, (None, None))
        period = float(options.get("period_days", period) or 0)
        if period <= 0:
            raise ValueError(f"Seasonality {name!r} needs period_days")
        order = options.get("fourier_order", "auto")
        too_long = max_period_days is not None and period > max_period_days
        if order == "auto":
            if too_long:
                notes[name] = f"off: periods over {max_period_days:g} days are absorbed by the rolling level"
                continue
            if span < 2 * period or spacing >= period:
                notes[name] = f"off: {span:.0f} training days < two periods, or sampling too coarse"
                continue
            order = True
        if order is False or order == 0:
            notes[name] = "off: disabled in settings"
            continue
        if order is True:
            if default_order is None:
                raise ValueError(f"Seasonality {name!r} needs an integer fourier_order")
            order = default_order
        if too_long:
            raise ValueError(f"Seasonality {name!r} ({period:g} days) would be absorbed by the rolling "
                             f"level (periods over {max_period_days:g} days); remove it or use a flat level")
        if span < 2 * period:
            warnings.warn(f"Seasonality {name!r} is enabled with {span:.0f} training days, fewer than two "
                          f"{period:g}-day periods; it may be poorly identified.", stacklevel=2)
        label, days, months = _parse_condition(options.get("condition"))
        specs.append(Seasonality(
            name, period, order, float(options.get("prior_scale", prior_scale)),
            options.get("mode", mode), label, days, months))
    return specs, notes
