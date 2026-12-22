"""Wetness-gated routing of residual excess or a shared slow-water pool."""

from collections.abc import Mapping
from dataclasses import dataclass
from math import expm1, isfinite, log
from typing import Any, ClassVar

import numpy as np
import pandas as pd
from scipy.signal import lfilter
from scipy.special import expit

from ...enums import ModelState
from ...parameters import FieldRecord, ScalarParameter
from ...registry import registry
from ...units import IN_AC_PER_HR_TO_CFS
from ..base import IModel
from ..convolution import convolve_causal
from ..unithydrograph.rtk import RTKTriangle, triangular_uh
from .wetness import wetness_core

__all__ = ["WetnessGWI", "WetnessGWIConfig"]


@dataclass(frozen=True)
class WetnessGWIConfig:
    """Fixed GWI triangle with a legacy wetness ramp or a joint wetness-temperature split."""

    wetness_start_in: float | None = None
    wetness_full_in: float | None = None
    peak_days: float = 14.0
    recession_ratio: float = 5.0
    wetness_half_life_days: float = 30.0
    wetness_theta: float = 0.0
    wetness_t_ref_c: float = 10.0
    shared_pool: bool = False
    gate_temp_mid_c: float = 15.0
    gate_temp_scale_c: float = 5.0
    gate_temp_half_life_days: float = 30.0

    @property
    def uses_legacy_ramp(self) -> bool:
        return self.wetness_start_in is not None or self.wetness_full_in is not None

    def __post_init__(self) -> None:
        if not all(isfinite(x) for x in (
            self.peak_days, self.recession_ratio, self.wetness_half_life_days,
        )) or not (
            self.peak_days > 0 and self.recession_ratio > 1 and self.wetness_half_life_days > 0
        ):
            raise ValueError("GWI UH requires positive timing and K > 1")
        if not (isfinite(self.wetness_theta) and self.wetness_theta >= 0
                and isfinite(self.wetness_t_ref_c)):
            raise ValueError("GWI wetness drying requires finite nonnegative sensitivity and a finite reference temperature")
        lo, hi = self.wetness_start_in, self.wetness_full_in
        if self.shared_pool and self.uses_legacy_ramp:
            raise ValueError("Shared-pool GWI does not use inch thresholds")
        if not self.uses_legacy_ramp:
            if self.wetness_theta != 0:
                raise ValueError("Joint wetness-temperature GWI does not use temperature-dependent wetness drying")
            if not (isfinite(self.gate_temp_mid_c)
                    and isfinite(self.gate_temp_scale_c) and self.gate_temp_scale_c > 0
                    and isfinite(self.gate_temp_half_life_days) and self.gate_temp_half_life_days > 0):
                raise ValueError("Joint wetness-temperature GWI requires finite temperature settings and positive scale and half-life")
        elif lo is None or hi is None or not (isfinite(lo) and isfinite(hi) and 0 <= lo < hi):
            raise ValueError("GWI UH requires 0 <= start < full wetness")


@registry.register
class WetnessGWI(IModel):
    """Apply one calibrated R to gated excess, then route it."""

    model_name: ClassVar[str] = "wetness-gwi"
    supports_array_predict: ClassVar[bool] = True

    def __init__(self, config: WetnessGWIConfig | Mapping[str, Any], area_acres: float, dt_hours: float, *,
                 n_rdii_pathways: int = 2) -> None:
        super().__init__()
        if not (isfinite(area_acres) and area_acres > 0 and isfinite(dt_hours) and dt_hours > 0):
            raise ValueError("GWI area and timestep must be positive and finite")
        if (isinstance(n_rdii_pathways, bool) or not isinstance(n_rdii_pathways, int)
                or n_rdii_pathways < 0):
            raise ValueError("n_rdii_pathways must be a nonnegative integer")
        self.config = config if isinstance(config, WetnessGWIConfig) else WetnessGWIConfig(**config)
        if self.config.shared_pool and n_rdii_pathways < 2:
            raise ValueError("Shared-pool GWI requires at least two RDII pathways")
        self._area = area_acres
        self._dt = dt_hours
        self._donor_pathway = n_rdii_pathways
        self._kernel = triangular_uh(
            RTKTriangle(T=24 * self.config.peak_days, K=self.config.recession_ratio), dt_hours) * dt_hours
        self._datetime: np.ndarray | None = None
        self._wetness: np.ndarray | None = None
        self._liquid: np.ndarray | None = None
        self._gate: np.ndarray | None = None
        self._excess: np.ndarray | None = None
        self._temperature: np.ndarray | None = None
        self._cold_factor: np.ndarray | None = None
        self._relative_wetness: np.ndarray | None = None

    @property
    def input_field_names(self) -> list[str]:
        return ["liquid_input_in", "available_excess_in"]

    def initialize(self) -> None:
        self._reset_registries()
        self.register_scalar_parameter(ScalarParameter(
            "gwi_R", value=0.1, lower_bound=0.0, upper_bound=1.0,
            description=("Maximum GWI fraction of excess left unrouted by RDII"
                         if self.config.uses_legacy_ramp else "Maximum GWI demand fraction of the pool before the last RDII claim"),
        ))
        if not self.config.uses_legacy_ramp:
            for i in range(1, self._donor_pathway + 1):
                self.register_scalar_parameter(ScalarParameter(
                    f"R_{i}", value=0.1, lower_bound=0.0, upper_bound=1.0,
                    description=("Initial slow RDII fraction before any GWI transfer"
                                 if i == self._donor_pathway else "Fraction of excess reserved for RDII"),
                ))
            for name, units in (("gwi_pool_in", "in"), ("slow_rdii_multiplier", "-"),
                                ("gwi_from_unallocated_in", "in"), ("gwi_from_slow_rdii_in", "in"),
                                ("gwi_relative_wetness", "-"), ("gwi_temperature_gate", "-")):
                self.register_output_field(FieldRecord(name=name, units=units))
        self.register_scalar_parameter(ScalarParameter(
            "area_acres", value=self._area, lower_bound=1.0, upper_bound=1e5,
            units="acre", calibrate=False,
        ))
        for name, units in (("datetime", ""), ("gwi_wetness_in", "in"), ("gwi_gate", "-"),
                            ("gwi_diverted_in", "in"), ("gwi_release_in", "in"), ("gwi_cfs", "cfs")):
            self.register_output_field(FieldRecord(name=name, units=units))
        self._state = ModelState.INITIALIZED

    def validate(self) -> bool:
        if not self.parameters_valid():
            return False
        self._state = ModelState.VALIDATED
        return True

    def prepare(self, data: pd.DataFrame) -> None:
        cfg = self.config
        if cfg.wetness_theta or not cfg.uses_legacy_ramp:
            if "temperature_c" not in data:
                raise ValueError("Temperature-dependent GWI wetness requires temperature_c")
            temperature = data["temperature_c"].to_numpy(dtype=float)
            if not temperature.size or not np.isfinite(temperature).all():
                raise ValueError("Temperature-dependent GWI wetness requires finite temperature_c on a nonempty grid")
            self._temperature = temperature.copy()
            if not cfg.uses_legacy_ramp:
                rate = log(2) * self._dt / (24 * cfg.gate_temp_half_life_days)
                alpha = -expm1(-rate)
                smooth, _ = lfilter([alpha], [1.0, alpha - 1], temperature, zi=[(1 - alpha) * temperature[0]])
                prior = np.r_[temperature[0], smooth[:-1]]
                self._cold_factor = expit((cfg.gate_temp_mid_c - prior) / cfg.gate_temp_scale_c)
        self._datetime = data["datetime"].to_numpy()
        self._wetness = self._liquid = self._gate = self._excess = None
        self._relative_wetness = None
        self._state = ModelState.PREPARED

    def set_input(self, name: str, values: np.ndarray) -> None:
        if name not in self.input_field_names:
            super().set_input(name, values)
            return
        values = np.asarray(values, dtype=float)
        if self._datetime is None or values.shape != self._datetime.shape:
            raise ValueError(f"{name} must align with prepared GWI forcing")
        if not np.isfinite(values).all() or (values < 0).any():
            raise ValueError(f"{name} must be finite and nonnegative")
        if name == "available_excess_in":
            self._excess = values
        elif self._liquid is None or not np.array_equal(self._liquid, values):
            cfg = self.config
            self._liquid = values.copy()
            temperature = self._temperature if self._temperature is not None else np.zeros_like(values)
            rate = log(2) / (24 * cfg.wetness_half_life_days)
            self._wetness = wetness_core(values, temperature, self._dt, rate,
                                         cfg.wetness_theta, cfg.wetness_t_ref_c)
            if not cfg.uses_legacy_ramp:
                if self._cold_factor is None:
                    raise RuntimeError("Prepare temperature before computing the joint GWI gate")
                reference = wetness_core(values, temperature, self._dt, rate / 3, 0.0, 0.0)
                # Put the two causal wetness states on the same steady-input scale.
                reference *= expm1(rate * self._dt / 3) / expm1(rate * self._dt)
                self._relative_wetness = np.divide(
                    self._wetness, self._wetness + reference, out=np.zeros_like(reference),
                    where=(self._wetness + reference) > 0)
                self._gate = self._relative_wetness * self._cold_factor
            else:
                lo, hi = cfg.wetness_start_in, cfg.wetness_full_in
                assert lo is not None and hi is not None
                self._gate = np.clip((self._wetness - lo) / (hi - lo), 0.0, 1.0)

    def predict_arrays(self) -> dict[str, np.ndarray]:
        if self._datetime is None or self._excess is None or self._wetness is None or self._gate is None:
            raise RuntimeError("Prepare and bind liquid input and remaining excess before routing GWI")
        fraction = self.get_scalar_parameter("gwi_R").value * self._gate
        extra: dict[str, np.ndarray] = {}
        diverted = fraction * self._excess
        if not self.config.uses_legacy_ramp:
            assert self._cold_factor is not None and self._relative_wetness is not None
            protected = sum(self.get_scalar_parameter(f"R_{i}").value
                            for i in range(1, self._donor_pathway))
            pool = max(0.0, 1.0 - protected)
            slow = (self.get_scalar_parameter(f"R_{self._donor_pathway}").value
                    if self._donor_pathway else 0.0)
            unallocated = max(0.0, pool - slow)
            demand = fraction * pool
            from_unallocated = np.minimum(demand, unallocated)
            donor_limit = slow if self.config.shared_pool else 0.0
            from_slow = np.clip(demand - from_unallocated, 0.0, donor_limit)
            diverted = self._excess * (from_unallocated + from_slow)
            extra = {"gwi_pool_in": self._excess * pool,
                     "slow_rdii_multiplier": 1.0 - from_slow / slow if slow else np.ones_like(fraction),
                     "gwi_from_unallocated_in": self._excess * from_unallocated,
                     "gwi_from_slow_rdii_in": self._excess * from_slow,
                     "gwi_relative_wetness": self._relative_wetness, "gwi_temperature_gate": self._cold_factor}
        release = np.maximum(0.0, convolve_causal(diverted, self._kernel, n_out=len(diverted)))
        cfs = release * (self.get_scalar_parameter("area_acres").value * IN_AC_PER_HR_TO_CFS / self._dt)
        self._state = ModelState.PREDICTED
        return {"datetime": self._datetime, "gwi_wetness_in": self._wetness, "gwi_gate": self._gate,
                "gwi_diverted_in": diverted, "gwi_release_in": release, "gwi_cfs": cfs, **extra}

    def predict(self) -> pd.DataFrame:
        return pd.DataFrame(self.predict_arrays())

    def finalize(self) -> None:
        self._datetime = self._wetness = self._liquid = self._gate = self._excess = None
        self._temperature = None
        self._cold_factor = None
        self._relative_wetness = None
        self._state = ModelState.FINALIZED
