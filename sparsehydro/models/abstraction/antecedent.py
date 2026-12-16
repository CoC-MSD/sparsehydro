"""Seasonal antecedent precipitation index (API) abstraction store.

Ported from Parsimonious Functions ``tank_models.api_effective_area`` and
``seasonal_models.SeasonalUHModel``. The store tracks an exponentially weighted
rainfall intensity ``m`` and passes on the fraction ``a = m / (m + c)`` of the
rain::

    lam  = 1 - exp(-dt / memory)
    m_t  = (1 - lam) m_{t-1} + lam (P_t / dt),   m_{-1} = 0
    a_t  = m_t / (m_t + c)
    Pe_t = a_t P_t

The growing and dormant seasons each have their own ``memory`` [hr] and
half-saturation intensity ``c`` [depth/hr]. Each season's index runs over the
whole record; the season of a time step only selects which one is applied.

A source parameter pair given per time step (``lam``, ``c_step``) converts as
``memory = -dt / ln(1 - lam)`` and ``c = c_step / dt``.
"""

from __future__ import annotations

from typing import ClassVar, Iterable

import numpy as np
import pandas as pd
from scipy.signal import lfilter

from ...enums import ModelState
from ...parameters import FieldRecord, ScalarParameter
from ...registry import registry
from ..base import IModel
from ..unithydrograph.kernels import infer_dt_hours_from_values

__all__ = ["SeasonalAPIStore", "api_capture_fraction", "GROWING_MONTHS",
           "API_MEMORY_BOUNDS_HR", "API_C_BOUNDS"]

#: Months (May to September) that use the growing-season store by default.
GROWING_MONTHS: tuple[int, ...] = (5, 6, 7, 8, 9)
API_MEMORY_BOUNDS_HR: tuple[float, float] = (0.01, 20000.0)
API_C_BOUNDS: tuple[float, float] = (1e-7, 2000.0)


def api_capture_fraction(rain: np.ndarray, dt_hours: float, memory_hours: float,
                         c: float) -> np.ndarray:
    """Fraction ``m / (m + c)`` of each step's rain that runs off.

    :param rain: Rain depth per time step (no gaps or negative values).
    :param dt_hours: Time step [hr].
    :param memory_hours: E-folding time of the antecedent index [hr].
    :param c: Antecedent intensity at which half the rain runs off [depth/hr].
    """
    lam = -np.expm1(-dt_hours / memory_hours)
    m = lfilter([lam], [1.0, -(1.0 - lam)], np.asarray(rain, dtype=float) / dt_hours)
    return m / (m + c)


@registry.register
class SeasonalAPIStore(IModel):
    """API abstraction store with separate growing and dormant parameters.

    :meth:`prepare` reads ``datetime`` and the rainfall column. An optional
    ``growing`` column (boolean) overrides the calendar months, for callers
    that assign a season per storm rather than per time step.

    :param growing_memory: Growing-season memory [hr].
    :param growing_c: Growing-season half-saturation intensity [depth/hr].
    :param dormant_memory: Dormant-season memory [hr].
    :param dormant_c: Dormant-season half-saturation intensity [depth/hr].
    :param growing_months: Calendar months (1-12) of the growing season.
    :param units: ``"imperial"`` (inches) or ``"metric"`` (mm).
    """

    model_name: ClassVar[str] = "seasonal-api-store"
    supports_array_predict: ClassVar[bool] = True

    def __init__(self, growing_memory: float = 100.0, growing_c: float = 0.1,
                 dormant_memory: float = 100.0, dormant_c: float = 0.1,
                 growing_months: Iterable[int] = GROWING_MONTHS, units: str = "imperial") -> None:
        super().__init__()
        if units not in ("imperial", "metric"):
            raise ValueError(f"units must be 'imperial' or 'metric'; got {units!r}")
        self.units = units
        self.growing_months = tuple(sorted({int(m) for m in growing_months}))
        if any(not 1 <= m <= 12 for m in self.growing_months):
            raise ValueError("growing_months must be calendar months 1-12")
        self._rain_col = "rainfall_in" if units == "imperial" else "rainfall_mm"
        self._excess_col = "p_excess_in" if units == "imperial" else "p_excess_mm"
        self._init = {"growing_memory": float(growing_memory), "growing_c": float(growing_c),
                      "dormant_memory": float(dormant_memory), "dormant_c": float(dormant_c)}
        self._rain: np.ndarray | None = None
        self._datetime: np.ndarray | None = None
        self._growing: np.ndarray | None = None
        self._dt_hours = 1.0 / 12.0

    @property
    def input_field_names(self) -> list[str]:
        return [self._rain_col]

    def initialize(self) -> None:
        self._reset_registries()
        depth = "in" if self.units == "imperial" else "mm"
        for name, value in self._init.items():
            season, kind = name.split("_")
            memory = kind == "memory"
            lo, hi = API_MEMORY_BOUNDS_HR if memory else API_C_BOUNDS
            self.register_scalar_parameter(ScalarParameter(
                name, value=value, lower_bound=lo, upper_bound=hi,
                units="hr" if memory else f"{depth}/hr",
                description=(f"Antecedent memory, {season} season" if memory
                             else f"Half-saturation intensity, {season} season")))
        self.register_output_field(FieldRecord("datetime", description="Simulation time step"))
        self.register_output_field(FieldRecord(
            self._excess_col, units=depth, description="Rainfall excess", calibratable=False))
        self.register_trace_field(FieldRecord(
            "api_capture", role="state", description="Fraction of rain that runs off"))
        self._state = ModelState.INITIALIZED

    def validate(self) -> bool:
        ok = self.parameters_valid()
        if ok:
            self._state = ModelState.VALIDATED
        return ok

    def prepare(self, data: pd.DataFrame) -> None:
        missing = {"datetime", self._rain_col} - set(data.columns)
        if missing:
            raise ValueError(f"prepare() data is missing required columns: {sorted(missing)}")
        times = pd.to_datetime(data["datetime"])
        if not times.is_monotonic_increasing:
            raise ValueError("prepare() data must be sorted by datetime")
        self._datetime = times.to_numpy()
        self._dt_hours = infer_dt_hours_from_values(self._datetime)
        self._rain = np.clip(data[self._rain_col].fillna(0.0).to_numpy(dtype=float), 0.0, None)
        self._growing = (data["growing"].to_numpy(dtype=bool) if "growing" in data.columns
                         else times.dt.month.isin(self.growing_months).to_numpy())
        self._state = ModelState.PREPARED

    def capture_fraction(self) -> np.ndarray:
        """Applied fraction per time step, each step from its own season's store."""
        if self._rain is None:
            raise RuntimeError("Call prepare(data) before predict().")
        out = np.zeros(len(self._rain))
        for season, mask in (("growing", self._growing), ("dormant", ~self._growing)):
            if mask.any():
                out[mask] = api_capture_fraction(
                    self._rain, self._dt_hours,
                    self.get_scalar_parameter(f"{season}_memory").value,
                    self.get_scalar_parameter(f"{season}_c").value)[mask]
        return out

    def predict_arrays(self) -> dict[str, np.ndarray]:
        excess = self.capture_fraction() * self._rain
        self._state = ModelState.PREDICTED
        return {"datetime": self._datetime, self._excess_col: excess}

    def _trace_arrays(self, outputs: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        return {"api_capture": self.capture_fraction()}

    def predict(self) -> pd.DataFrame:
        return pd.DataFrame(self.predict_arrays())

    def finalize(self) -> None:
        self._rain = self._datetime = self._growing = None
        self._state = ModelState.FINALIZED
