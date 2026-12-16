"""Seasonal event-response fit and leave-one-event-out validation.

Ported from Parsimonious Functions ``seasonal_models.SeasonalUHModel``. One
triangle + gamma unit hydrograph and one amplitude pair serve the whole record;
the seasons differ only in their :class:`~sparsehydro.models.SeasonalAPIStore`
parameters::

    Q = A_peak conv(Pe, triangle) + A_tail conv(Pe, gamma)

``Pe`` is the store's rainfall excess inside the event windows and zero
elsewhere, and each event takes the season of its **peak**. Differential
evolution searches the shape and store parameters; the two amplitudes are
solved by non-negative least squares at every candidate.

Events are any objects with ``global_id``, ``start_datetime``, ``end_datetime``
and ``peak_datetime`` (for example the sub-events of
:func:`~sparsehydro.events.detect_event_hierarchy`). A window includes its
start and excludes its end. Validation leaves out one ``global_id`` at a time.
"""

from __future__ import annotations

import math
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from typing import Iterable, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy.optimize import differential_evolution, nnls

from ..metrics.functions import concordance_correlation, nash_sutcliffe
from ..models.abstraction.antecedent import (
    API_C_BOUNDS,
    API_MEMORY_BOUNDS_HR,
    GROWING_MONTHS,
    SeasonalAPIStore,
    api_capture_fraction,
)
from ..models.composite import AbstractionUHModel
from ..models.convolution import convolve_causal
from ..models.unithydrograph import GammaUH, PeakTailUH, TriangleUH
from ..models.unithydrograph.kernels import infer_dt_hours_from_values

__all__ = ["SeasonalEventFitter", "SeasonalFit", "default_search_bounds"]

_MIN_EVENT_STEPS = 3
_SHAPE_NAMES = ("peak_Tp", "peak_Tb", "tail_alpha", "tail_theta")
_LOG_NAMES = ("growing_memory", "growing_c", "dormant_memory", "dormant_c")
_MAX_STEPS = 864  # longest response of the source model, in time steps
_TAIL_EPS = 1e-7


def default_search_bounds(dt_hours: float) -> dict[str, tuple[float, float]]:
    """The source model's search box converted from time steps to hours.

    :param dt_hours: Time step [hr].
    """
    dt = float(dt_hours)

    def memory(lam: float) -> float:
        return float(np.clip(-dt / math.log1p(-lam), *API_MEMORY_BOUNDS_HR))

    def c(c_step: float) -> float:
        return float(np.clip(c_step / dt, *API_C_BOUNDS))

    store = {"memory": (memory(10 ** -0.3), memory(1e-5)), "c": (c(1e-6), c(1e2))}
    out = {
        "peak_Tp": (max(0.5 * dt, 0.05), min(100 * dt, 240.0)),
        "peak_Tb": (max(1.0 * dt, 0.1), min(250 * dt, 960.0)),
        "tail_alpha": (1.02, 26.0),
        "tail_theta": (max(1.0 * dt, 0.01), min(400 * dt, 240.0)),
    }
    for name in _LOG_NAMES:
        out[name] = store[name.split("_")[1]]
    return out


@dataclass
class SeasonalFit:
    """One fitted parameter set.

    :ivar parameters: Shape [hr] and store values by name.
    :ivar A_peak: Amplitude of the triangle (flow per unit rainfall rate).
    :ivar A_tail: Amplitude of the gamma tail.
    :ivar predicted: Flow at every time step of the record.
    :ivar sse: Sum of squared errors over the scored event windows.
    :ivar seed: Differential-evolution seed.
    :ivar success: Whether the search reported convergence.
    """

    parameters: dict[str, float]
    A_peak: float
    A_tail: float
    predicted: np.ndarray
    sse: float
    seed: int
    success: bool
    growing_months: tuple[int, ...]
    dt_hours: float

    @property
    def A(self) -> float:
        return self.A_peak + self.A_tail

    @property
    def w(self) -> float:
        """Tail share of the total amplitude."""
        return self.A_tail / self.A if self.A > 0 else 0.0

    def to_model(self) -> AbstractionUHModel:
        """An initialised store + :class:`PeakTailUH` composite with these values.

        The composite picks each time step's season from its calendar month and
        routes all rain, not only rain inside event windows. Its kernels are
        truncated as in the fit; that setting is not part of the parameters, so
        a model rebuilt from configuration keeps slightly longer tails.
        """
        p = self.parameters
        store = SeasonalAPIStore(**{n: p[n] for n in _LOG_NAMES}, growing_months=self.growing_months)
        uh = PeakTailUH(A=self.A, w=self.w, td=0.0, **{n: p[n] for n in _SHAPE_NAMES})
        for part in (uh, *uh.components):
            _truncate_like_source(part, self.dt_hours)
        model = AbstractionUHModel(abstraction=store, uh=uh)
        model.initialize()
        return model


def _truncate_like_source(uh, dt_hours: float) -> None:
    uh.tail_eps = _TAIL_EPS
    uh.max_duration_hours = _MAX_STEPS * dt_hours


class SeasonalEventFitter:
    """Fit the seasonal event-response model to a set of events.

    :param data: ``datetime``, ``rain`` (depth per step) and ``stormflow``,
        sorted and regularly spaced.
    :param events: Event windows; those shorter than three steps are ignored.
    :param growing_months: Calendar months of the growing season.
    :param bounds: Overrides of :func:`default_search_bounds`.
    :param fixed: Parameters held at a value instead of searched, for example
        ``{"growing_memory": 133.0}``.
    """

    def __init__(self, data: pd.DataFrame, events: Sequence,
                 growing_months: Iterable[int] = GROWING_MONTHS,
                 bounds: Mapping[str, tuple[float, float]] | None = None,
                 fixed: Mapping[str, float] | None = None) -> None:
        missing = {"datetime", "rain", "stormflow"} - set(data.columns)
        if missing:
            raise ValueError(f"data is missing required columns: {sorted(missing)}")
        times = pd.to_datetime(data["datetime"])
        if not times.is_monotonic_increasing:
            raise ValueError("data must be sorted by datetime")
        self._times = times.to_numpy()
        self.dt_hours = infer_dt_hours_from_values(self._times)
        self.rain = np.clip(data["rain"].fillna(0.0).to_numpy(dtype=float), 0.0, None)
        self.observed = data["stormflow"].to_numpy(dtype=float)
        if not np.isfinite(self.observed).all():
            raise ValueError("stormflow has missing values")
        self.growing_months = tuple(sorted({int(m) for m in growing_months}))
        self.bounds = default_search_bounds(self.dt_hours)
        self.fixed = dict(fixed or {})
        unknown = (set(bounds or {}) | set(self.fixed)) - set(self.bounds)
        if unknown:
            raise ValueError(f"unknown parameters: {sorted(unknown)}")
        self.bounds.update(bounds or {})

        #: Row indices of each ``global_id``.
        self.event_rows: dict[int, np.ndarray] = {}
        self._in_event = np.zeros(len(self.rain), dtype=bool)
        self._growing = times.dt.month.isin(self.growing_months).to_numpy().copy()
        parts: dict[int, list[np.ndarray]] = {}
        for ev in events:
            lo, hi = np.searchsorted(self._times, [np.datetime64(pd.Timestamp(ev.start_datetime)),
                                                   np.datetime64(pd.Timestamp(ev.end_datetime))])
            if hi - lo < _MIN_EVENT_STEPS:
                continue
            self._in_event[lo:hi] = True
            self._growing[lo:hi] = pd.Timestamp(ev.peak_datetime).month in self.growing_months
            parts.setdefault(int(ev.global_id), []).append(np.arange(lo, hi))
        if not parts:
            raise ValueError(f"no event has {_MIN_EVENT_STEPS} or more steps inside the data")
        self.event_rows = {k: np.unique(np.concatenate(v)) for k, v in sorted(parts.items())}

    # -- forward model ----------------------------------------------------
    def _kernels(self, p: Mapping[str, float]) -> list[np.ndarray]:
        out = []
        for uh in (TriangleUH(Tp=p["peak_Tp"], Tb=p["peak_Tb"]),
                   GammaUH(alpha=p["tail_alpha"], theta=p["tail_theta"])):
            _truncate_like_source(uh, self.dt_hours)
            uh.initialize()
            out.append(uh.get_kernel(self.dt_hours))
        return out

    def _excess(self, p: Mapping[str, float]) -> np.ndarray:
        out = np.zeros(len(self.rain))
        for season, mask in (("growing", self._growing), ("dormant", ~self._growing)):
            mask = mask & self._in_event
            if mask.any():
                a = api_capture_fraction(self.rain, self.dt_hours,
                                         p[f"{season}_memory"], p[f"{season}_c"])
                out[mask] = a[mask] * self.rain[mask]
        return out

    def design(self, parameters: Mapping[str, float]) -> np.ndarray:
        """``(n_steps, 2)`` flow of the triangle and the tail at unit amplitude."""
        excess = self._excess(parameters)
        n = len(excess)
        return np.column_stack([convolve_causal(excess, k, n_out=n)
                                for k in self._kernels(parameters)])

    # -- fitting ----------------------------------------------------------
    def _unpack(self, x: np.ndarray, free: Sequence[str]) -> dict[str, float]:
        p = dict(self.fixed)
        for name, value in zip(free, x):
            p[name] = float(10.0 ** value) if name in _LOG_NAMES else float(value)
        return p

    def _solve(self, p: Mapping[str, float], rows: np.ndarray):
        X = self.design(p)
        amps, _ = nnls(X[rows], self.observed[rows])
        sse = float(np.sum((self.observed[rows] - X[rows] @ amps) ** 2))
        return X, amps, sse

    def _objective(self, x: np.ndarray, free: Sequence[str], rows: np.ndarray) -> float:
        p = self._unpack(x, free)
        if p["peak_Tp"] >= p["peak_Tb"]:
            # Smooth barrier in time steps, so the search can climb back out.
            return ((p["peak_Tp"] - p["peak_Tb"]) / self.dt_hours + 1.0) ** 2 * 1e6
        return self._solve(p, rows)[2]

    def _training_rows(self, exclude: Iterable[int]) -> np.ndarray:
        excluded = set(exclude)
        keep = [r for k, r in self.event_rows.items() if k not in excluded]
        if not keep:
            raise ValueError("every event is excluded")
        rows = np.unique(np.concatenate(keep))
        held = [self.event_rows[k] for k in excluded if k in self.event_rows]
        return np.setdiff1d(rows, np.concatenate(held)) if held else rows

    def fit(self, exclude: Iterable[int] = (), maxiter: int = 150, popsize: int = 14,
            seed: int = 42, workers: int = 1, polish: bool = True) -> SeasonalFit:
        """Search shape and store parameters.

        :param exclude: ``global_id`` values left out of the objective. Their
            rain is still routed, so their runoff overlaps neighbouring events.
        :param workers: Processes for the search. More than one needs an
            ``if __name__ == "__main__":`` guard on Windows and gives a
            slightly different optimum than one.
        """
        rows = self._training_rows(exclude)
        free = [n for n in (*_SHAPE_NAMES, *_LOG_NAMES) if n not in self.fixed]
        box = [tuple(np.log10(self.bounds[n])) if n in _LOG_NAMES else self.bounds[n] for n in free]
        result = differential_evolution(
            self._objective, bounds=box, args=(free, rows), maxiter=maxiter, popsize=popsize,
            seed=seed, tol=1e-8, polish=polish, workers=workers,
            updating="immediate" if workers == 1 else "deferred")
        p = self._unpack(result.x, free)
        if p["peak_Tp"] >= p["peak_Tb"]:
            raise RuntimeError("the search found no feasible triangle (peak_Tp < peak_Tb)")
        X, amps, sse = self._solve(p, rows)
        return SeasonalFit(p, float(amps[0]), float(amps[1]), X @ amps, sse, seed,
                           bool(result.success), self.growing_months, self.dt_hours)

    # -- validation -------------------------------------------------------
    def score(self, fit: SeasonalFit, global_id: int) -> dict[str, float]:
        """CCC, NSE and peak and volume ratios (predicted / observed) over one event."""
        rows = self.event_rows[global_id]
        obs, pred = self.observed[rows], fit.predicted[rows]
        return {
            "ccc": concordance_correlation(obs, pred, undefined="nan"),
            "nse": nash_sutcliffe(obs, pred, undefined="nan"),
            "peak_ratio": float(pred.max() / obs.max()) if obs.max() > 0 else math.nan,
            "volume_ratio": float(pred.sum() / obs.sum()) if obs.sum() > 0 else math.nan,
        }

    def _fold(self, global_id: int, seeds: Sequence[int], options: dict) -> dict:
        fit = min((self.fit(exclude=[global_id], seed=s, **options) for s in seeds),
                  key=lambda f: f.sse)
        row = {"global_id": global_id,
               "season": "growing" if self._growing[self.event_rows[global_id][0]] else "dormant"}
        row.update(self.score(fit, global_id))
        row.update(seed=fit.seed, **fit.parameters, A_peak=fit.A_peak, A_tail=fit.A_tail)
        return row

    def leave_one_event_out(self, global_ids: Iterable[int] | None = None,
                            seeds: Sequence[int] = (42,), n_jobs: int = 1,
                            maxiter: int = 150, popsize: int = 14,
                            polish: bool = True) -> pd.DataFrame:
        """Refit without each event in turn and score it.

        :param global_ids: Events to hold out; all by default.
        :param seeds: Each fold keeps the seed with the lowest training error.
        :param n_jobs: Folds run in parallel processes (needs an
            ``if __name__ == "__main__":`` guard on Windows).
        :returns: One row per held-out event: scores and fitted parameters.
        """
        ids = list(self.event_rows) if global_ids is None else list(global_ids)
        if len(self.event_rows) < 2:
            raise ValueError("leave-one-event-out needs at least two events")
        options = {"maxiter": maxiter, "popsize": popsize, "polish": polish}
        if n_jobs == 1:
            rows = [self._fold(g, seeds, options) for g in ids]
        else:
            with ProcessPoolExecutor(max_workers=n_jobs) as pool:
                rows = list(pool.map(self._fold, ids, [seeds] * len(ids), [options] * len(ids)))
        return pd.DataFrame(rows)
