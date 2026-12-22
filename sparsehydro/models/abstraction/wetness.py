"""Forcing-only antecedent wetness index for scaling slow RDII pathways.

:class:`WetnessIndex` keeps a leaky accumulator of liquid input (rain plus
melt) that dries faster when warm::

    k_t = wet_k * exp(wet_theta * (T_t - wet_T_ref))
    W_t = (W_(t-1) + P_t) * exp(-k_t * dt)
    w_t = W_(t-1) / W_ref

``w_t`` uses the previous step, so it depends only on forcing before step
*t*. ``W_ref`` is the fixed ``wet_ref`` when positive, otherwise the mean of
``W_(t-1)`` over the prepared record, so ``w = 1`` is typical wetness. Freeze
a calibrated :attr:`WetnessIndex.reference_in` into ``wet_ref`` to keep the
same scale on another record.

The index stores no water and does not affect the soil/groundwater store; an
:class:`~sparsehydro.models.rdii.RDIIModel` uses it as a routing multiplier.
"""

from __future__ import annotations

import math
from typing import ClassVar

import numpy as np
import pandas as pd

from ..._numba import njit
from ...enums import ModelState
from ...parameters import FieldRecord, ScalarParameter
from ...registry import registry
from ..base import IModel
from ..unithydrograph.kernels import infer_dt_hours_from_values

__all__ = ["WetnessIndex", "wetness_core"]


@njit(fastmath=False, cache=True, nogil=True)
def wetness_core(liquid, temp, dt, k, theta, T_ref):
    """Return ``W_(t-1)`` for every step (zero initial wetness)."""
    n = liquid.shape[0]
    prior = np.zeros(n)
    W = 0.0
    for i in range(n):
        prior[i] = W
        W = (W + liquid[i]) * math.exp(-k * math.exp(theta * (temp[i] - T_ref)) * dt)
    return prior


@registry.register
class WetnessIndex(IModel):
    """Relative antecedent wetness from liquid input and temperature.

    :param rainfall_col: Data column used when ``liquid_input_in`` is not bound.
    :param temperature_col: Temperature column [degC].

    Inputs: ``liquid_input_in``. Outputs: ``wetness`` (relative, ``1`` is
    typical) and ``wetness_index_in`` (``W_(t-1)``).
    """

    model_name: ClassVar[str] = "wetness-index"
    supports_array_predict: ClassVar[bool] = True

    def __init__(self, *, rainfall_col: str = "rainfall_in",
                 temperature_col: str = "temperature_c") -> None:
        super().__init__()
        self.rainfall_col = rainfall_col
        self.temperature_col = temperature_col
        self._liquid: np.ndarray | None = None
        self._temp: np.ndarray | None = None
        self._datetime: np.ndarray | None = None
        self._dt_hours = 1.0
        #: ``W_ref`` of the last prediction [in].
        self.reference_in = 0.0

    @property
    def input_field_names(self) -> list[str]:
        return ["liquid_input_in"]

    def initialize(self) -> None:
        self._reset_registries()
        for name, value, lo, hi, units, description, calibrate in (
            ("wet_k", 5e-4, 1e-4, 4e-3, "1/hr", "Wetness drying rate at the reference temperature", True),
            ("wet_theta", 0.1, 0.0, 0.25, "1/degC", "Temperature sensitivity of wetness drying", True),
            ("wet_T_ref", 10.0, 0.0, 30.0, "degC", "Reference temperature", False),
            ("wet_ref", 0.0, 0.0, 1e3, "in", "Fixed typical wetness (0: record mean)", False),
        ):
            self.register_scalar_parameter(ScalarParameter(
                name, value=value, lower_bound=lo, upper_bound=hi, units=units,
                description=description, calibrate=calibrate))
        self.register_output_field(FieldRecord("datetime", description="Simulation time step"))
        self.register_output_field(FieldRecord(
            "wetness", units="-", description="Relative antecedent wetness (1 = typical)", role="state"))
        self.register_output_field(FieldRecord(
            "wetness_index_in", units="in", description="Antecedent wetness index W before the step",
            role="state"))
        self._state = ModelState.INITIALIZED

    def _p(self, name: str) -> float:
        return float(self._scalar_parameters[name].value)

    def validate(self) -> bool:
        ok = self.parameters_valid()
        if ok:
            self._state = ModelState.VALIDATED
        return ok

    def prepare(self, data: pd.DataFrame, **_: object) -> None:
        self._datetime = pd.to_datetime(data["datetime"]).to_numpy()
        self._dt_hours = infer_dt_hours_from_values(self._datetime)
        self._liquid = data[self.rainfall_col].to_numpy(dtype=float)
        self._temp = data[self.temperature_col].to_numpy(dtype=float)
        if not (np.isfinite(self._liquid).all() and np.isfinite(self._temp).all()):
            raise ValueError("Wetness forcing (rain and temperature) must be complete")
        self._state = ModelState.PREPARED

    def set_input(self, name: str, values: np.ndarray) -> None:
        if name != "liquid_input_in":
            raise KeyError(f"WetnessIndex input is 'liquid_input_in'; got {name!r}")
        arr = np.asarray(values, dtype=float)
        if self._liquid is None or arr.shape != self._liquid.shape:
            raise ValueError("liquid_input_in must match the prepared series")
        self._liquid = arr

    def predict_arrays(self) -> dict[str, np.ndarray]:
        if self._liquid is None:
            raise RuntimeError("Call prepare() before predict().")
        g = self._p
        prior = wetness_core(np.ascontiguousarray(self._liquid, dtype=float),
                             np.ascontiguousarray(self._temp, dtype=float), self._dt_hours,
                             g("wet_k"), g("wet_theta"), g("wet_T_ref"))
        reference = g("wet_ref") or float(prior.mean())
        self.reference_in = reference
        wetness = prior / reference if reference > 0.0 else np.zeros_like(prior)
        self._state = ModelState.PREDICTED
        return {"datetime": self._datetime, "wetness": wetness, "wetness_index_in": prior}

    def predict(self) -> pd.DataFrame:
        return pd.DataFrame(self.predict_arrays())

    def finalize(self) -> None:
        self._liquid = self._temp = None
        self._state = ModelState.FINALIZED
