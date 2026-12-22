"""RDIIModel — configurable IA model + any mix of UH components.

Combines one :class:`~sparsehydro.models.rdii.IAModel` with *N* configurable
:class:`~sparsehydro.models.IUnitHydroComponent` objects (RTK triangles, Nash/Gamma
adapters, or custom shapes).

Parameter naming convention
---------------------------
- Own: ``area_acres``, ``R_1 … R_N``
- From IA model: original parameter names (e.g. ``ia_max``, ``ia_k0`` …)
- From UH component *i* (1-indexed): ``uh{i}_{name}`` for each shape
  parameter, skipping the component's amplitude/scaling parameter which is
  subsumed by ``R_{i}``.

``prepare()`` input DataFrame columns
--------------------------------------
+---------------------+----------+---------------------------+
| Column              | Required | Notes                     |
+=====================+==========+===========================+
| ``datetime``        | Yes      | Any pandas DatetimeLike   |
| ``rainfall_in``     | imperial | Depth per step [in]       |
| ``rainfall_mm``     | metric   | Depth per step [mm]       |
| ``flow_cfs``        | No       | Observed flow (optimizer) |
| ``temperature_c``   | No       | Falls back to ``ia_T_ref``|
+---------------------+----------+---------------------------+
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, ClassVar

import numpy as np
import pandas as pd

from ...enums import ModelState
from ..base import IModel, IUnitHydroComponent
from ..convolution import convolve_causal
from ...parameters import ConstraintRecord, FieldRecord, ScalarParameter
from ...registry import registry
from .initial_abstraction import IAModel
from .rtk_triangle import RTKTriangle

_DEFAULT_RTK = [
    (0.05, 1.0, 1.5),   # fast
    (0.03, 12.0, 2.0),  # medium
    (0.02, 72.0, 3.0),  # slow
]

#: Deprecated.  Convolution algorithm selection moved to
#: :mod:`sparsehydro.models.convolution`, which switches on the cost ``n * m``
#: rather than ``max(n, m)``.  Retained so existing imports keep resolving.
_FFT_THRESHOLD = 500
from ...units import IN_AC_PER_HR_TO_CFS as _IN_AC_PER_HR_TO_CFS, MM_AC_PER_HR_TO_CFS as _MM_AC_PER_HR_TO_CFS


@registry.register
class RDIIModel(IModel):
    """Rainfall-Derived Inflow and Infiltration model.

    Combines one :class:`IAModel` with *N* configurable
    :class:`~sparsehydro.models.IUnitHydroComponent` instances.  Defaults to the
    classic three-pathway (fast / medium / slow) RTK parameterization.

    :param ia_model: Initial-abstraction model.  Its ``predict()`` must return
        a DataFrame containing a ``p_excess_mm`` or ``p_excess_in`` column
        (depending on *units*).  Defaults to :class:`IAModel`.
    :type ia_model: IModel, optional
    :param uh_components: Unit hydrograph components.  Each must implement
        :class:`~sparsehydro.models.IUnitHydroComponent`.  Defaults to three
        :class:`RTKTriangle` instances (fast / medium / slow).
    :type uh_components: list[IUnitHydroComponent], optional
    :param units: Unit system — ``"imperial"`` (inches, default) or ``"metric"`` (mm).
    :type units: str
    :param component_outputs: When ``True``, :meth:`predict_arrays` also returns
        ``rdii_component_{i}`` [cfs] for each UH component (before the final
        non-negativity clip of the total).
    :type component_outputs: bool
    :param scaled_pathways: 1-based pathways whose excess is multiplied by the
        bound input ``routing_multiplier`` (e.g. relative wetness), clipped so
        total routing never exceeds the excess:
        ``m_t = min(multiplier_t, (1 - ΣR_unscaled) / ΣR_scaled)``. The
        effective ``m_t`` is returned as ``routing_multiplier``. Empty (default)
        leaves routing unchanged.
    :type scaled_pathways: Sequence[int]
    :param remaining_excess_output: Expose ``rdii_remaining_excess`` as the
        excess depth left after allocating water to RDII routing.

    Usage::

        from sparsehydro.models.rdii import RDIIModel, IAModel, RTKTriangle

        model = RDIIModel()           # defaults: 1 IAModel + 3 RTKTriangles
        model.initialize()
        model.validate()
        model.prepare(df)
        result = model.predict()      # datetime, rdii_cfs, rdii_mm, p_excess_mm
        model.finalize()

        # Mix RTK and Nash UH:
        from sparsehydro.models.unithydrograph import NashUH
        model2 = RDIIModel(
            ia_model=IAModel(),
            uh_components=[RTKTriangle(R=0.05, T=1.0, K=1.5), NashUH()],
        )
    """

    model_name: ClassVar[str] = "rdii"

    def __init__(
        self,
        ia_model: IModel | None = None,
        uh_components: list[IUnitHydroComponent] | None = None,
        units: str = "imperial",
        *,
        component_outputs: bool = False,
        scaled_pathways: Sequence[int] = (),
        remaining_excess_output: bool = False,
    ) -> None:
        super().__init__()
        if units not in ("imperial", "metric"):
            raise ValueError(f"units must be 'imperial' or 'metric'; got {units!r}")
        self._units = units
        self.remaining_excess_output = remaining_excess_output
        self._rainfall_col = "rainfall_in" if units == "imperial" else "rainfall_mm"
        self._excess_col = "p_excess_in" if units == "imperial" else "p_excess_mm"
        self._depth_col = "rdii_in" if units == "imperial" else "rdii_mm"
        self._depth_to_cfs = _IN_AC_PER_HR_TO_CFS if units == "imperial" else _MM_AC_PER_HR_TO_CFS

        self._ia_model: IModel = ia_model if ia_model is not None else IAModel(units=units)
        if uh_components is None:
            self._uh_components: list[IUnitHydroComponent] = [
                RTKTriangle(R=R, T=T, K=K) for R, T, K in _DEFAULT_RTK
            ]
        else:
            self._uh_components = list(uh_components)

        if any(isinstance(i, bool) or not isinstance(i, (int, np.integer))
               or not 1 <= i <= len(self._uh_components) for i in scaled_pathways):
            raise ValueError(f"scaled_pathways must be pathway numbers 1..{len(self._uh_components)}; "
                             f"got {list(scaled_pathways)!r}")
        self.scaled_pathways: tuple[int, ...] = tuple(sorted({int(i) for i in scaled_pathways}))
        self._multiplier: np.ndarray | None = None

        self.component_outputs = bool(component_outputs)
        self._prepared_df: pd.DataFrame | None = None
        self._dt_hours: float = 1.0

        self._ia_param_name_map: dict[str, str] = {}
        self._uh_param_maps: list[dict[str, str]] = []

    @classmethod
    def from_config(cls, spec: dict[str, Any], build) -> "RDIIModel":
        """Build from configuration.

        Keys: ``ia_model`` (a model spec), ``routing`` or ``uh_components``
        (a list of unit hydrograph specs), ``units``, ``component_outputs``,
        ``scaled_pathways``, ``remaining_excess_output``,
        and ``excess``: the address of an upstream excess series inside a
        composite. ``excess`` replaces the IA model with
        :class:`~sparsehydro.models.abstraction.ExternalExcess`; the composite
        creates the binding through :meth:`config_inputs`.
        """
        from ..abstraction.external import ExternalExcess

        spec = dict(spec)
        units = spec.pop("units", "imperial")
        routing = spec.pop("routing", None)
        if routing is None:
            routing = spec.pop("uh_components", None)
        excess = spec.pop("excess", None)
        ia_spec = spec.pop("ia_model", None)
        if excess is not None and ia_spec is not None:
            raise ValueError("Give either 'excess' or 'ia_model', not both")
        if excess is not None:
            ia_model = ExternalExcess(units=units)
        else:
            ia_model = build(ia_spec) if ia_spec is not None else None
        uh = build(routing) if routing is not None else None
        component_outputs = bool(spec.pop("component_outputs", False))
        scaled_pathways = spec.pop("scaled_pathways", ())
        remaining_excess_output = spec.pop("remaining_excess_output", False)
        if spec:
            raise ValueError(f"Unknown rdii configuration keys: {sorted(spec)}")
        return cls(ia_model=ia_model, uh_components=uh, units=units,
                   component_outputs=component_outputs, scaled_pathways=scaled_pathways,
                   remaining_excess_output=remaining_excess_output)

    @classmethod
    def config_inputs(cls, spec: dict[str, Any]) -> dict[str, str]:
        """Bindings implied by a configuration spec (``excess`` -> excess column)."""
        if spec.get("excess") is None:
            return {}
        column = "p_excess_in" if spec.get("units", "imperial") == "imperial" else "p_excess_mm"
        return {column: spec["excess"]}

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def n_components(self) -> int:
        """Number of unit hydrograph components.

        :returns: Count of registered UH components.
        :rtype: int
        """
        return len(self._uh_components)

    @property
    def ia_model(self) -> IModel:
        """The initial-abstraction sub-model."""
        return self._ia_model

    @property
    def uh_components(self) -> list[IUnitHydroComponent]:
        """The unit hydrograph components, in registration order."""
        return list(self._uh_components)

    @property
    def input_field_names(self) -> list[str]:
        """Inputs of the IA model (e.g. ``p_excess_in`` for :class:`ExternalExcess`),
        plus ``routing_multiplier`` when pathways are scaled."""
        names = list(self._ia_model.input_field_names)
        return [*names, "routing_multiplier"] if self.scaled_pathways else names

    def set_input(self, name: str, values: np.ndarray) -> None:
        """Store the routing multiplier, or forward a bound input to the IA model."""
        if name == "routing_multiplier" and self.scaled_pathways:
            arr = np.asarray(values, dtype=float)
            if arr.ndim != 1 or not np.isfinite(arr).all() or (arr < 0).any():
                raise ValueError("routing_multiplier must be a finite, nonnegative series")
            self._multiplier = arr
            return
        self._ia_model.set_input(name, values)

    def _has_freeze_constraint(self) -> bool:
        return {"ia_T_freeze", "ia_T_ref"} <= set(self._ia_param_name_map)

    # ------------------------------------------------------------------
    # IModel lifecycle
    # ------------------------------------------------------------------

    def initialize(self) -> None:
        """Initialize sub-models and register all parameters.

        Registers ``area_acres``, ``R_1 … R_N`` (composite fractions), all
        IA model parameters (original names), and all UH shape parameters
        (``uh{i}_{name}`` prefix, excluding each component's amplitude param).

        :returns: Nothing.
        :rtype: None
        """
        self._reset_registries()
        self._ia_model.initialize()
        for uh in self._uh_components:
            uh.initialize()

        self.register_scalar_parameter(ScalarParameter(
            "area_acres", value=100.0, lower_bound=0.01, upper_bound=100_000.0,
            units="acres", description="Drainage area — converts rdii depth to rdii_cfs flow",
        ))
        for i, uh in enumerate(self._uh_components, 1):
            R_default = _amplitude_default(uh)
            self.register_scalar_parameter(ScalarParameter(
                f"R_{i}", value=R_default, lower_bound=0.0, upper_bound=1.0,
                units="-", description=f"Component {i}: fraction of P_excess routed through this UH",
            ))

        # IA parameters keep their names; names RDII already owns (area_acres)
        # stay RDII's.
        self._ia_param_name_map = {
            name: name for name in self._ia_model.scalar_parameter_names
            if name not in self._scalar_parameters
        }
        for name in self._ia_param_name_map:
            p = self._ia_model.get_scalar_parameter(name)
            self.register_scalar_parameter(ScalarParameter(
                p.name, p.value, p.lower_bound, p.upper_bound,
                p.units, p.description, p.calibrate,
            ))

        self._uh_param_maps = []
        for i, uh in enumerate(self._uh_components, 1):
            amp = type(uh)._amplitude_param_name
            mapping: dict[str, str] = {}
            for name in uh.scalar_parameter_names:
                if name == amp:
                    continue
                composite_name = f"uh{i}_{name}"
                p = uh.get_scalar_parameter(name)
                self.register_scalar_parameter(ScalarParameter(
                    composite_name, p.value, p.lower_bound, p.upper_bound,
                    p.units, p.description, p.calibrate,
                ))
                mapping[name] = composite_name
            self._uh_param_maps.append(mapping)

        self.register_inequality_constraint(ConstraintRecord(
            name="sum_R_leq_1",
            description=(
                f"R_1 + … + R_{len(self._uh_components)} ≤ 1.0  "
                "(total runoff fraction must not exceed 100 %)"
            ),
        ))
        if self._has_freeze_constraint():
            self.register_inequality_constraint(ConstraintRecord(
                name="T_freeze_lt_T_ref",
                description=(
                    "ia_T_freeze < ia_T_ref  "
                    "(freeze threshold must be below the reference temperature)"
                ),
            ))
        # Constraints of the UH components (e.g. a triangle's Tp < Tb).
        for i, uh in enumerate(self._uh_components, 1):
            for record in uh._constraint_registry:
                self.register_inequality_constraint(ConstraintRecord(
                    name=f"uh{i}_{record.name}", description=record.description,
                ))

        depth_units = "in" if self._units == "imperial" else "mm"
        self.register_output_field(FieldRecord(
            name="datetime",
            description="Simulation time step",
        ))
        self.register_output_field(FieldRecord(
            name="rdii_cfs",
            units="CFS",
            description="RDII flow rate — all UH components combined",
            calibratable=True,
        ))
        self.register_output_field(FieldRecord(
            name=self._depth_col,
            units=depth_units,
            description="RDII depth per time step",
            calibratable=False,
        ))
        self.register_output_field(FieldRecord(
            name=self._excess_col,
            units=depth_units,
            description="Rainfall excess depth after initial abstraction",
            calibratable=False,
        ))
        if self.remaining_excess_output:
            self.register_output_field(FieldRecord(
                name="rdii_remaining_excess", units=depth_units,
                description="Excess depth not allocated to RDII routing",
            ))
        if self.scaled_pathways:
            self.register_output_field(FieldRecord(
                name="routing_multiplier", units="-", role="state",
                description="Effective excess multiplier of the scaled pathways (after the routing limit)",
            ))
        # Trace: each unit hydrograph's flow (they sum to rdii_cfs) and the
        # abstraction model's own trace under "ia.".
        for i, uh in enumerate(self._uh_components, 1):
            self.register_trace_field(FieldRecord(
                name=f"rdii_component_{i}", units="CFS", role="component", component_of="rdii_cfs",
                description=f"RDII flow routed through unit hydrograph {i} ({type(uh).__name__})",
            ))
        for field in self._ia_model.trace_fields:
            self.register_trace_field(FieldRecord(
                name=f"ia.{field.name}", units=field.units, description=field.description, role=field.role,
                component_of=f"ia.{field.component_of}" if field.component_of else "",
            ))

        self._state = ModelState.INITIALIZED

    def validate(self) -> bool:
        """Validate all parameters and physical constraints.

        Checks ``ia_T_freeze < ia_T_ref`` when both are present.

        :returns: ``True`` if all constraints are satisfied.
        :rtype: bool
        """
        if not self.parameters_valid():
            return False

        if (
            "ia_T_freeze" in self._scalar_parameters
            and "ia_T_ref" in self._scalar_parameters
        ):
            T_freeze = self.get_scalar_parameter("ia_T_freeze").value
            T_ref = self.get_scalar_parameter("ia_T_ref").value
            if T_freeze >= T_ref:
                return False

        # RDIIModel owns the forwarded UH parameters and their bounds, so only the
        # components' own constraints and structural checks apply here.
        self._sync_to_submodels()
        for uh in self._uh_components:
            residuals = getattr(uh, "_constraint_residuals", None)
            if residuals is None:
                if not uh.validate():
                    return False
            elif any(g > 0.0 for g in residuals()) or not uh._extra_valid():
                return False

        self._state = ModelState.VALIDATED
        return True

    def prepare(self, data: pd.DataFrame, **kwargs: Any) -> None:
        """Load input data, infer dt, fill missing temperature, prepare the IA model.

        :param data: DataFrame with columns ``datetime``, ``rainfall_in`` or
            ``rainfall_mm`` (depending on *units*), and optionally ``flow_cfs``
            and ``temperature_c``.
        :type data: pandas.DataFrame
        :raises ValueError: If required columns are absent or dt cannot be inferred.
        """
        required = {"datetime", self._rainfall_col}
        missing = required - set(data.columns)
        if missing:
            raise ValueError(
                f"prepare() data is missing required columns: {sorted(missing)}"
            )

        df = data.sort_values("datetime").reset_index(drop=True).copy()
        df[self._rainfall_col] = df[self._rainfall_col].fillna(0.0).clip(lower=0.0)

        diffs = df["datetime"].diff().dropna()
        if len(diffs) == 0:
            raise ValueError(
                "Cannot infer dt_hours: DataFrame has fewer than 2 rows."
            )
        median_td = diffs.median()
        self._dt_hours = median_td.total_seconds() / 3600.0
        if self._dt_hours <= 0.0:
            raise ValueError(
                f"Inferred dt_hours = {self._dt_hours:.4f} is not positive. "
                "Ensure the datetime column is sorted and has a uniform step."
            )

        if "ia_T_ref" in self._scalar_parameters:
            T_ref = self.get_scalar_parameter("ia_T_ref").value
        else:
            T_ref = 20.0
        if "temperature_c" not in df.columns:
            df["temperature_c"] = T_ref
        else:
            df["temperature_c"] = df["temperature_c"].fillna(T_ref)

        self._prepared_df = df
        self._multiplier = None
        self._sync_to_submodels()
        self._ia_model.prepare(df)

        self._state = ModelState.PREPARED

    def predict_arrays(self) -> dict[str, np.ndarray]:
        """Compute RDII by convolving P_excess with each UH component.

        Syncs parameter values to sub-models on every call so parameter changes
        made between optimizer iterations are picked up automatically.

        :returns: Mapping with ``datetime``, ``rdii_cfs``, ``rdii_mm`` (or
            ``rdii_in``), ``p_excess_mm`` (or ``p_excess_in``).
        :rtype: dict[str, numpy.ndarray]
        :raises RuntimeError: If ``prepare()`` has not been called.
        """
        if self._prepared_df is None:
            raise RuntimeError("Call prepare(data) before predict().")

        self._sync_to_submodels()

        ia_result = self._ia_model.predict_arrays()
        if self._excess_col not in ia_result:
            raise RuntimeError(
                f"ia_model.predict_arrays() must provide a "
                f"'{self._excess_col}' entry; got keys: {list(ia_result)}"
            )
        p_excess = np.asarray(ia_result[self._excess_col], dtype=float)
        n = len(p_excess)
        rdii = np.zeros(n, dtype=float)
        area_acres = self.get_scalar_parameter("area_acres").value
        components: dict[str, np.ndarray] = {}

        parts, multiplier = self._pathway_flows(p_excess)
        for i, part in enumerate(parts, 1):
            rdii += part
            if self.component_outputs:
                components[f"rdii_component_{i}"] = part * area_acres * self._depth_to_cfs

        rdii = np.clip(rdii, 0.0, None)
        rdii_cfs = rdii * area_acres * self._depth_to_cfs
        rdii_depth = rdii * self._dt_hours

        self._state = ModelState.PREDICTED
        out = {
            "datetime": self._prepared_df["datetime"].values,
            "rdii_cfs": rdii_cfs,
            self._depth_col: rdii_depth,
            self._excess_col: p_excess.copy(),
        }
        if multiplier is not None:
            out["routing_multiplier"] = multiplier
        if self.remaining_excess_output:
            out["rdii_remaining_excess"] = p_excess * np.maximum(0.0, 1.0 - self.routed_fraction(n))
        out.update(components)
        return out

    def _effective_multiplier(self, n: int) -> np.ndarray | None:
        """Clipped excess multiplier of the scaled pathways, or ``None`` without scaling."""
        if not self.scaled_pathways:
            return None
        multiplier = self._multiplier
        if multiplier is None:
            raise RuntimeError("Bind routing_multiplier before predicting scaled RDII pathways")
        if multiplier.shape != (n,):
            raise ValueError(f"routing_multiplier length {multiplier.shape} does not match {n} steps")
        R = [self.get_scalar_parameter(f"R_{i}").value for i in range(1, self.n_components + 1)]
        scaled = sum(R[i - 1] for i in self.scaled_pathways)
        if scaled > 0.0:
            limit = max(0.0, 1.0 - (sum(R) - scaled)) / scaled
            multiplier = np.minimum(multiplier, limit)
        return np.array(multiplier, dtype=float)

    def _pathway_flows(self, p_excess: np.ndarray) -> tuple[list[np.ndarray], np.ndarray | None]:
        """``R_i`` times each kernel convolved with its (possibly scaled) excess, and the multiplier."""
        n = len(p_excess)
        multiplier = self._effective_multiplier(n)
        scaled_excess = None if multiplier is None else p_excess * multiplier
        parts = []
        for i, uh in enumerate(self._uh_components, 1):
            R_i = self.get_scalar_parameter(f"R_{i}").value
            source = scaled_excess if scaled_excess is not None and i in self.scaled_pathways else p_excess
            parts.append(R_i * convolve_causal(source, uh.get_kernel(self._dt_hours), n_out=n))
        return parts, multiplier

    def routed_fraction(self, n: int) -> float | np.ndarray:
        """Fraction of each step's excess entering routing: ``ΣR_i``, or per step when scaled."""
        R = [self.get_scalar_parameter(f"R_{i}").value for i in range(1, self.n_components + 1)]
        multiplier = self._effective_multiplier(n)
        if multiplier is None:
            return sum(R)
        scaled = sum(R[i - 1] for i in self.scaled_pathways)
        return (sum(R) - scaled) + multiplier * scaled

    def _trace_arrays(self, outputs: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        """Flow of each unit hydrograph (summing to ``rdii_cfs``) and the abstraction model's trace."""
        p_excess = np.asarray(outputs[self._excess_col], dtype=float)
        scale = self.get_scalar_parameter("area_acres").value * self._depth_to_cfs
        trace: dict[str, np.ndarray] = {}
        names = [f"rdii_component_{i}" for i in range(1, self.n_components + 1)]
        if not all(name in outputs for name in names):  # not returned with component_outputs=True
            parts, _ = self._pathway_flows(p_excess)
            trace.update({name: part * scale for name, part in zip(names, parts)})
        else:
            trace.update({name: outputs[name] for name in names})
        ia_fields = self._ia_model.trace_field_names
        if ia_fields:
            ia_trace = self._ia_model._trace_arrays({"datetime": outputs["datetime"], self._excess_col: p_excess})
            trace.update({f"ia.{k}": v for k, v in ia_trace.items()})
        return trace

    def predict(self, *args: Any, **kwargs: Any) -> pd.DataFrame:
        """Compute RDII by convolving P_excess with each UH component.

        :returns: DataFrame with columns ``datetime``, ``rdii_cfs``,
            ``rdii_mm`` (or ``rdii_in``), ``p_excess_mm`` (or ``p_excess_in``).
        :rtype: pandas.DataFrame
        :raises RuntimeError: If ``prepare()`` has not been called.
        """
        return pd.DataFrame(self.predict_arrays())

    def predict_components(self) -> pd.DataFrame:
        """Compute the RDII contribution of each UH component separately.

        Runs the same IA + convolution pipeline as :meth:`predict` but keeps
        each component's flow contribution in its own column, ready for
        :func:`~sparsehydro.visualization.plot_rdii_components`.

        :returns: DataFrame with columns ``datetime``, the rainfall column,
            the excess column, ``rdii_component_1 … rdii_component_N`` (flow
            per component [CFS]), and ``rdii_cfs`` (their sum).
        :rtype: pandas.DataFrame
        :raises RuntimeError: If ``prepare()`` has not been called.
        """
        if self._prepared_df is None:
            raise RuntimeError("Call prepare(data) before predict_components().")

        self._sync_to_submodels()

        ia_result = self._ia_model.predict()
        p_excess = ia_result[self._excess_col].to_numpy(dtype=float)
        n = len(p_excess)
        area_acres = self.get_scalar_parameter("area_acres").value

        out: dict[str, Any] = {
            "datetime": self._prepared_df["datetime"].values,
            self._rainfall_col: self._prepared_df[self._rainfall_col].to_numpy(dtype=float),
            self._excess_col: p_excess.copy(),
        }

        total = np.zeros(n, dtype=float)
        parts, _ = self._pathway_flows(p_excess)
        for i, part in enumerate(parts, 1):
            component_cfs = np.clip(part, 0.0, None) * area_acres * self._depth_to_cfs
            out[f"rdii_component_{i}"] = component_cfs
            total += component_cfs

        out["rdii_cfs"] = total
        return pd.DataFrame(out)

    def finalize(self) -> None:
        """Release stored data and advance to FINALIZED.

        :returns: Nothing.
        :rtype: None
        """
        self._prepared_df = None
        self._state = ModelState.FINALIZED

    # ------------------------------------------------------------------
    # Constraints
    # ------------------------------------------------------------------

    def inequality_constraints(self) -> list[float]:
        """Inequality constraint residuals for the optimizer.

        Returns ``[Σ R_i - 1.0, ia_T_freeze - ia_T_ref]`` followed by the UH
        components' own residuals. A value ≤ 0 means feasible.

        :returns: Residuals in registration order.
        :rtype: list[float]
        """
        R_sum = sum(
            self.get_scalar_parameter(f"R_{i}").value
            for i in range(1, self.n_components + 1)
        )
        out = [R_sum - 1.0]
        if self._has_freeze_constraint():
            out.append(self.get_scalar_parameter("ia_T_freeze").value
                       - self.get_scalar_parameter("ia_T_ref").value)
        if any(uh._constraint_registry for uh in self._uh_components):
            self._sync_to_submodels()
            for uh in self._uh_components:
                if uh._constraint_registry:
                    out.extend(uh.inequality_constraints())
        return out

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _sync_to_submodels(self) -> None:
        """Push composite registry values, bounds and calibrate flags to sub-models.

        :returns: Nothing.
        :rtype: None
        """
        pairs = [(self._ia_model, self._ia_param_name_map)]
        pairs += list(zip(self._uh_components, self._uh_param_maps))
        for submodel, mapping in pairs:
            for sub_name, composite_name in mapping.items():
                if composite_name not in self._scalar_parameters:
                    continue
                try:
                    target = submodel.get_scalar_parameter(sub_name)
                except KeyError:
                    continue
                source = self._scalar_parameters[composite_name]
                target.lower_bound = source.lower_bound
                target.upper_bound = source.upper_bound
                target.value = source.value
                target.calibrate = source.calibrate

        for i, uh in enumerate(self._uh_components, 1):
            amp = type(uh)._amplitude_param_name
            if amp and getattr(type(uh), "_amplitude_is_fraction", False):
                try:
                    uh.get_scalar_parameter(amp).value = (
                        self.get_scalar_parameter(f"R_{i}").value
                    )
                except KeyError:
                    pass

    def rename_scalar_parameter(self, old_name: str, new_name: str) -> None:
        """Rename a scalar parameter and keep internal sync maps up to date.

        :param old_name: Current name of the parameter.
        :type old_name: str
        :param new_name: New name to assign to the parameter.
        :type new_name: str
        :returns: Nothing.
        :rtype: None
        :raises ValueError: If a parameter named *new_name* already exists.
        :raises KeyError: If no parameter named *old_name* is registered.
        """
        super().rename_scalar_parameter(old_name, new_name)
        for ia_name, composite in self._ia_param_name_map.items():
            if composite == old_name:
                self._ia_param_name_map[ia_name] = new_name
                break
        for mapping in self._uh_param_maps:
            for orig, composite in list(mapping.items()):
                if composite == old_name:
                    mapping[orig] = new_name
                    break


def _amplitude_default(uh: IUnitHydroComponent) -> float:
    """Return the default ``R_i`` for a UH component.

    A component whose amplitude is itself a routed fraction (``RTKTriangle.R``)
    supplies it; any other component (whose ``A`` is a flow scale, ignored
    inside ``RDIIModel``) starts at 0.05.

    :param uh: Unit hydrograph component to inspect.
    :type uh: IUnitHydroComponent
    :returns: Default fraction in ``[0, 1]``.
    :rtype: float
    """
    amp = type(uh)._amplitude_param_name
    if amp and getattr(type(uh), "_amplitude_is_fraction", False):
        try:
            value = float(uh.get_scalar_parameter(amp).value)
        except KeyError:
            return 0.05
        if 0.0 <= value <= 1.0:
            return value
    return 0.05
