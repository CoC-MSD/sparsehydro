"""Shared lifecycle for dry-weather baseline components."""

from __future__ import annotations

from typing import ClassVar

import pandas as pd

from ...enums import ModelState
from ..base import IModel


class _BaselineBase(IModel):
    supports_array_predict: ClassVar[bool] = True

    def __init__(self) -> None:
        super().__init__()
        self._datetime: pd.DatetimeIndex | None = None

    def validate(self) -> bool:
        ok = self.parameters_valid()
        if ok:
            self._state = ModelState.VALIDATED
        return ok

    def _p(self, name: str) -> float:
        return float(self._scalar_parameters[name].value)

    def predict(self) -> pd.DataFrame:
        return pd.DataFrame(self.predict_arrays())

    def finalize(self) -> None:
        self._datetime = None
        self._state = ModelState.FINALIZED
