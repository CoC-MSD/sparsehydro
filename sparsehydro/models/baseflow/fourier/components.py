"""Calibratable Fourier sanitary flow component."""

from __future__ import annotations

from typing import ClassVar

import numpy as np
import pandas as pd

from ....enums import ModelState
from ....parameters import ConstraintRecord, FieldRecord, ScalarParameter
from ....registry import registry
from .._base import _BaselineBase
from .seasonality import FourierSeasonalPattern


@registry.register
class FourierSeasonalityModel(_BaselineBase):
    """``sanitary_cfs = level * (1 + sum s_k mult_k) + sum s_k add_k`` (Prophet-style).

    The seasonalities come from a :class:`~.seasonality.FourierSeasonalPattern`
    fitted on training dry weather
    (:func:`~sparsehydro.models.baseflow.fitting.estimate_fourier_sanitary_shapes`).
    Each registers a calibrated amplitude ``sanitary_<name>_scale`` in [0, 3]
    (1 reproduces the fit). Arguments match
    :class:`~sparsehydro.models.baseflow.components.CenteredWeeklyPatternModel`.

    Constraints, on a 5-minute calendar grid covering every phase:
    ``sanitary_nonnegative`` (minimum level with the scaled seasonalities >= 0)
    and ``sanitary_multiplier_positive`` (multiplicative terms never reverse
    the level). No clipping is applied.
    """

    model_name: ClassVar[str] = "fourier-seasonality"

    def __init__(self, pattern: FourierSeasonalPattern, mean_cfs: float = 0.5,
                 mean_upper_cfs: float = 5.0, *, level_from_input: bool = False,
                 level_floor_cfs: float | None = None) -> None:
        super().__init__()
        if not isinstance(pattern, FourierSeasonalPattern):
            raise ValueError("FourierSeasonalityModel needs a fitted FourierSeasonalPattern")
        self.pattern = pattern
        self._mean, self._upper = float(mean_cfs), float(mean_upper_cfs)
        self.level_from_input = bool(level_from_input)
        self.level_floor_cfs = level_floor_cfs
        self._values: dict[str, np.ndarray] | None = None
        self._level_input: np.ndarray | None = None

    @property
    def input_field_names(self) -> list[str]:
        return ["level_cfs"] if self.level_from_input else []

    def scale_name(self, seasonality: str) -> str:
        return f"sanitary_{seasonality}_scale"

    def initialize(self) -> None:
        self._reset_registries()
        if not self.level_from_input:
            self.register_scalar_parameter(ScalarParameter(
                "sanitary_mean_cfs", self._mean, 0.0, self._upper, units="cfs",
                description="Sanitary level (mean over whole seasonal periods)"))
        for s in self.pattern.seasonalities:
            self.register_scalar_parameter(ScalarParameter(
                self.scale_name(s.name), 1.0, 0.0, 3.0, units="-",
                description=f"Amplitude of the {s.mode} {s.name} seasonality ({s.period_days:g} d)"))
        self.register_inequality_constraint(ConstraintRecord(
            "sanitary_nonnegative", "Minimum level and seasonalities >= 0, without clipping"))
        self.register_inequality_constraint(ConstraintRecord(
            "sanitary_multiplier_positive", "1 + minimum multiplicative seasonality >= 0"))
        self.register_output_field(FieldRecord("datetime"))
        self.register_output_field(FieldRecord("sanitary_cfs", units="cfs", description="Sanitary flow"))
        self._state = ModelState.INITIALIZED

    def _scales(self) -> dict[str, float]:
        return {s.name: self._p(self.scale_name(s.name)) for s in self.pattern.seasonalities}

    def prepare(self, data: pd.DataFrame, *, level_floor_cfs: float | None = None, **_: object) -> None:
        if level_floor_cfs is not None:
            self.level_floor_cfs = float(level_floor_cfs)
        self._datetime = pd.DatetimeIndex(data["datetime"])
        self._values = self.pattern.components(self._datetime)
        self._level_input = np.zeros(len(data)) if self.level_from_input else None
        self._state = ModelState.PREPARED

    def set_input(self, name: str, values: np.ndarray) -> None:
        if name not in self.input_field_names:
            raise KeyError(f"{type(self).__name__} inputs are {self.input_field_names}; got {name!r}")
        self._level_input = np.asarray(values, dtype=float)

    def inequality_constraints(self) -> list[float]:
        if self.level_from_input:
            if self.level_floor_cfs is None:
                raise ValueError("level_floor_cfs is required when the level is an input")
            level = float(self.level_floor_cfs)
        else:
            level = self._p("sanitary_mean_cfs")
        flow, multiplier = self.pattern.minimum(level, self._scales())
        return [-flow, -multiplier]

    def predict_arrays(self) -> dict[str, np.ndarray]:
        if self._values is None:
            raise RuntimeError("Prepare the Fourier seasonalities before prediction")
        level = self._level_input if self.level_from_input else self._p("sanitary_mean_cfs")
        additive, multiplicative = self.pattern.combine(self._values, self._scales())
        baseline = level * (1 + multiplicative) + additive + np.zeros(len(self._datetime))
        self._state = ModelState.PREDICTED
        return {"datetime": self._datetime.to_numpy(), "sanitary_cfs": baseline}
