"""EPA SWMM 5.2 RTK semantics, without a runtime SWMM dependency.

The purpose is to be able to calibrate parameters using numerical optimization solver of choice,
and ensure parameters remain optimal and consistent with SWMM's RTK semantics."""

import calendar
from numbers import Integral
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import convolve

from ..base import IModel
from ...enums import ModelState
from ...parameters import ConstraintRecord, FieldRecord, ScalarParameter
from ...registry import registry


def rtk_constraints(R, T, K):
    """MSDGC shape-policy residuals (<= 0), reusable by RTK implementations.

    Strict relationships use the next representable left-hand value so
    equality is infeasible under the shared ``g <= 0`` solver convention.

    :param R: Runoff fractions in pathway order.
    :type R: array-like
    :param T: Times to peak [hr].
    :type T: array-like
    :param K: Recession-to-peak ratios.
    :type K: array-like
    :returns: Sum-R, T/K/base ordering, and overlap residuals.
    :rtype: numpy.ndarray
    """
    R, T, K = map(np.asarray, (R, T, K))
    base = T * (1 + K)
    left = np.r_[R.sum(), T[:-1], K[:-1], base[:-1], T[1:]]
    right = np.r_[1, T[1:], K[1:], base[1:], T[:-1] * (1 + K[:-1] / 2)]
    return np.nextafter(left, np.inf) - right


def peak_constraint(R, T, K, tolerance=0.00):
    """Return the largest secondary prominence minus the allowed fraction.

    :param R: Runoff fractions.
    :param T: Peak times in hours.
    :param K: Recession ratios.
    :param tolerance: Allowed prominence relative to the highest peak.
    :returns: Nonpositive residual when feasible.
    """
    R, T, K = map(np.asarray, (R, T, K))
    base = T * (1 + K)
    times = np.sort(np.r_[T, base])[:, None]
    heights = (np.minimum(times / T, (base - times) / (base - T)).clip(0)
               * (2 * R / base)).sum(axis=1)
    left = np.maximum.accumulate(heights)
    right = np.maximum.accumulate(heights[::-1])[::-1]
    maximum = heights.max()
    return (np.max(np.minimum(left, right) - heights) / maximum if maximum > 0 else 0) - tolerance


@registry.register
class SWMMRTKModel(IModel):
    """Monthly or season-grouped SWMM RTK with independent pathway buckets.

    By default, May–September is growing season and October–April is
    non-growing season. Pass ``"monthly"``, ``"annual"``, or a custom mapping
    to override the schedule. Parameters are named ``period_pathway_R``
    (similarly T, K, Dmax, Drec, D0). With multiple periods, the default
    policy registers one T/K pair per pathway as ``global_pathway_T/K``.
    D0 is abstraction
    *already used* at simulation start; it is not reset at month boundaries.
    The default policy fixes D0 at zero and excludes it from calibration.
    Use ``rules=None`` for a configurable starting depth.

    Input depths (rainfall_in or rainfall_mm) start at each datetime, on a
    regular whole-second grid. Output at that datetime follows SWMM's wet-step
    convention: the first flow is zero. Area is always acres; flow is CFS.
    ``rules="default"`` retains Table 4-15 T and abstraction bounds and uses
    project-specific K ceilings (48, 47, 671) and base-duration caps
    (4, 12, 336 hours). The extended K ceilings depart from MSDGC typical ranges.
    ``rules=None`` retains broad physical bounds, sum-R, and seasonal checks.
    """

    model_name = "swmm-rtk"
    _fields = ("R", "T", "K", "Dmax", "Drec", "D0")
    _pathways = ("short", "medium", "long")
    _recovery_days = ((0.25, 1), (1, 3), (3, 10))

    def __init__(self, periods=None, pathways=_pathways,
                 initial_abstraction="swmm", rules="default", *,
                 shared=(), units="imperial", area_acres=100.0, peak_tolerance=0.10,
                 t_upper=None, k_upper=None, max_duration=None, winter_month=1, summer_month=7):
        """Configure the parameter schedule and SWMM conventions.

        Specify periods by month or by named groups::

            SWMMRTKModel()                  # MSDGC growing and non-growing seasons.
            SWMMRTKModel(periods="monthly")  # Monthly R, Dmax, and Drec.
            SWMMRTKModel(periods="annual")   # One set for the whole year.
            SWMMRTKModel(periods={
                "winter": [11, 12, 1, 2], "spring": [3, 4, 5],
                "summer": [6, 7, 8], "fall": [9, 10],
            })
            SWMMRTKModel(
                periods={"growing": [5, 6, 7, 8, 9],
                         "non_growing": [10, 11, 12, 1, 2, 3, 4]},
            )

        Each month (1–12) must occur exactly once. Months within a group share
        parameters. The default policy shares T and K across all groups,
        fixes D0 at zero, and allows R, Dmax, and Drec to vary by group.

        :param periods: None for MSDGC seasons, ``"monthly"``, ``"annual"``,
            or named month groups.
        :type periods: str or dict[str, list[int]] or None
        :param winter_month: Winter reference month (integer 1–12, default 1).
        :param summer_month: Summer reference month (integer 1–12, default 7).
        :param pathways: Ordered subset of short, medium, and long.
        :type pathways: tuple[str, ...]
        :param initial_abstraction: Abstraction formulation; must be ``"swmm"``.
        :type initial_abstraction: str
        :param rules: ``"default"`` for the MSDGC-based policy, or None for broad bounds.
        :type rules: str or None
        :param shared: Additional fields to share across periods under default rules.
            With None rules, only the listed fields are shared.
        :type shared: tuple[str, ...]
        :param peak_tolerance: Allowed secondary prominence as a fraction of the
            highest peak under default rules (0.10 by default; zero disallows secondary rises).
        :type peak_tolerance: float
        :param t_upper: Optional time-to-peak ceilings in hours, in short,
            medium, long order.
        :param k_upper: Optional recession-ratio ceilings in short, medium,
            long order.
        :param max_duration: Optional triangle-duration ceilings in hours,
            in short, medium, long order.
        :param units: Rainfall unit system, imperial or metric.
        :type units: str
        :param area_acres: Initial drainage area [acres]. (area is still calibratable)
        :type area_acres: float
        To hold a known area fixed, after initialize() and before creating the calibration problem:
        model.get_scalar_parameter("area_acres").update(
            value=250.0, calibrate=False
        )
        :raises ValueError: If the schedule or configuration is invalid.
        """
        super().__init__()
        if initial_abstraction != "swmm" or rules not in ("default", None):
            raise ValueError("Use initial_abstraction='swmm' and rules='default' or None")
        if units not in ("imperial", "metric"):
            raise ValueError("units must be 'imperial' or 'metric'")
        self.pathways = tuple(pathways)
        if (not self.pathways or len(set(self.pathways)) != len(self.pathways)
                or any(p not in self._pathways for p in self.pathways)
                or tuple(sorted(self.pathways, key=self._pathways.index)) != self.pathways):
            raise ValueError("pathways must be an ordered subset of short, medium, long")
        self.shared = tuple(shared)
        if len(set(shared)) != len(shared) or set(shared) - set(self._fields):
            raise ValueError("shared must contain distinct RTK/IA field names")
        if not 0 <= peak_tolerance <= 1:
            raise ValueError("peak_tolerance must be between zero and one")
        self.peak_tolerance = peak_tolerance
        if periods is None:
            periods = {"growing": (5, 6, 7, 8, 9),
                       "non_growing": (10, 11, 12, 1, 2, 3, 4)}
        if isinstance(periods, str):
            if periods not in ("monthly", "annual"):
                raise ValueError("periods must be monthly, annual, or a month mapping")
            periods = ({calendar.month_abbr[m].lower(): [m] for m in range(1, 13)}
                       if periods == "monthly" else {"annual": range(1, 13)})
        self.periods = {name: tuple(months) for name, months in periods.items()}
        if rules == "default" and len(self.periods) > 1:
            self.shared = tuple(dict.fromkeys((*self.shared, "T", "K")))
        months = [m for group in self.periods.values() for m in group]
        if (sorted(months) != list(range(1, 13))
                or any(not isinstance(m, int) for m in months)
                or any(not isinstance(n, str) or not n.isidentifier() or n == "global"
                       or not group for n, group in self.periods.items())):
            raise ValueError("Named periods must partition months 1..12; 'global' is reserved")
        self._month_period = [next(n for n, ms in self.periods.items() if m in ms)
                              for m in range(1, 13)]
        for name, month in (("winter_month", winter_month), ("summer_month", summer_month)):
            if isinstance(month, bool) or not isinstance(month, Integral) or not 1 <= month <= 12:
                raise ValueError(f"{name} must be an integer from 1 to 12")
        self.winter_month, self.summer_month = winter_month, summer_month
        winter, summer = (self._month_period[m - 1] for m in (winter_month, summer_month))
        self._seasonal_periods = (winter, summer) if winter != summer else ()
        self.rules, self.units, self.area_acres = rules, units, area_acres
        self._shape_upper = {}
        self._duration_upper = None
        if rules == "default":
            k_upper = (48, 47, 671) if k_upper is None else k_upper
            max_duration = (4, 12, 336) if max_duration is None else max_duration
        if max_duration is not None:
            limits = np.asarray(max_duration, dtype=float)
            if limits.shape != (3,) or not np.isfinite(limits).all() or (limits <= 0).any():
                raise ValueError("max_duration must contain three positive finite hours")
            self._duration_upper = limits[[self._pathways.index(path) for path in self.pathways]]
        for field, ceilings, minimum in (
                ("T", t_upper, (0.083, 0.25, 0.5) if rules else (1 / 3600,) * 3),
                ("K", k_upper, (1, 2, 3) if rules else (0.001,) * 3)):
            if ceilings is not None:
                ceilings = np.asarray(ceilings, dtype=float)
                if ceilings.shape != (3,) or not np.isfinite(ceilings).all() or (ceilings <= minimum).any():
                    raise ValueError(f"{field} ceilings must be three finite values above their lower bounds")
                self._shape_upper[field] = ceilings
        self._rainfall_col = "rainfall_in" if units == "imperial" else "rainfall_mm"
        self._conversion = 1 / (2.2956e-5 * (43200 if units == "imperial" else 1097280))
        self._prepared_df = None
        self._names = {}

    def initialize(self):
        """Register parameters, constraints, and outputs; set INITIALIZED.

        :returns: Nothing.
        :rtype: None
        """
        self.register_scalar_parameter(ScalarParameter("area_acres", self.area_acres,
                                                        0.01, 100_000, "acres"))
        scale = 1 if self.units == "imperial" else 25.4
        for period in self.periods:
            for pathway in self.pathways:
                i = self._pathways.index(pathway)
                defaults = (0.05, (1, 1.5, 2.5)[i], (1.5, 2.5, 4)[i],
                            (0.05, 0.5, 1)[i], (0.1, 0.25, 0.2)[i], 0)
                bounds = ((0, 1), ((0.083, 2), (0.25, 5), (0.5, 10))[i],
                          ((1, 2), (2, 3), (3, 7))[i],
                          ((0, 0.1), (0.25, 0.75), (0.5, 2.5))[i],
                          ((0, 0.4), (0.25 / 3, 0.75), (0.05, 2.5 / 3))[i],
                          (0, 0))
                if self.rules is None:
                    bounds = ((0, 1), (1 / 3600, 240), (0.001, 20),
                              (0, 10), (0, 10), (0, 10))
                for field, value, (lo, hi) in zip(self._fields, defaults, bounds):
                    if field in self._shape_upper:
                        hi = self._shape_upper[field][i]
                        value = min(value, hi)
                    name = f"{'global' if field in self.shared else period}_{pathway}_{field}"
                    self._names[period, pathway, field] = name
                    if name in self._scalar_parameters:
                        continue
                    factor = scale if field.startswith("D") else 1
                    unit = ("in" if scale == 1 else "mm") if field.startswith("D") else "-"
                    if field == "Drec":
                        unit += "/day"
                    if field == "T":
                        unit = "hr"
                    self.register_scalar_parameter(ScalarParameter(
                        name, value * factor, lo * factor, hi * factor, unit,
                        calibrate=field != "D0" or self.rules is None))
            names = ["sum_R_lt_1" if self.rules else "sum_R_leq_1"]
            if self.rules:
                names += [f"{rule}_{a}_{b}" for rule in ("T_order", "K_order", "base_order", "overlap")
                          for a, b in zip(self.pathways, self.pathways[1:])]
                names += [f"{pathway}_{rule}" for pathway in self.pathways
                          for rule in ("recovery_min", "recovery_max", "D0_leq_Dmax")]
                names.append("peak_prominence")
            if self._duration_upper is not None:
                names.extend(f"{path}_duration_max" for path in self.pathways)
            for name in names:
                self.register_inequality_constraint(ConstraintRecord(f"{period}_{name}"))
        if self._seasonal_periods:
            self.register_inequality_constraint(ConstraintRecord("seasonal_sum_R"))
            for field in ("Dmax", "Drec"):
                for pathway in self.pathways:
                    self.register_inequality_constraint(ConstraintRecord(f"seasonal_{pathway}_{field}"))
        self.register_output_field(FieldRecord("datetime"))
        self.register_output_field(FieldRecord("rdii_cfs", units="CFS", calibratable=True))
        self._state = ModelState.INITIALIZED

    def _values(self, period):
        """Read one period's parameters in pathway and field order.

        :param period: Registered period name.
        :type period: str
        :returns: Array shaped (pathways, 6): R, T, K, Dmax, Drec, D0.
        :rtype: numpy.ndarray
        """
        return np.array([[self.get_scalar_parameter(self._names[period, p, f]).value
                          for f in self._fields] for p in self.pathways])

    def _seasonal_residuals(self, values):
        """Return seasonal residual blocks for NumPy or batched Torch values."""
        if not self._seasonal_periods:
            return ()
        winter, summer = map(values, self._seasonal_periods)
        # Reduce optimizer violation weight while preserving the feasible region.
        return (0.1 * (summer[..., 0].sum(-1, keepdims=True) - winter[..., 0].sum(-1, keepdims=True)),
                0.1 * (winter[..., 3] - summer[..., 3]),
                0.1 * (winter[..., 4] - summer[..., 4]))

    def inequality_constraints(self):
        """Expose feasibility residuals in registered constraint order.

        :returns: Residuals, feasible when each is nonpositive.
        :rtype: list[float]
        """
        residuals = []
        for period in self.periods:
            values = self._values(period)
            R, T, K = values[:, :3].T
            residuals.extend(rtk_constraints(R, T, K) if self.rules else [R.sum() - 1])
            if self.rules:
                for pathway, (_, _, _, maximum, recovery, initial) in zip(self.pathways, values):
                    lo, hi = self._recovery_days[self._pathways.index(pathway)]
                    residuals.extend((lo * recovery - maximum, maximum - hi * recovery,
                                      initial - maximum))
                residuals.append(peak_constraint(R, T, K, self.peak_tolerance))
            if self._duration_upper is not None:
                residuals.extend(T * (1 + K) - self._duration_upper)
        for block in self._seasonal_residuals(self._values):
            residuals.extend(block)
        return residuals

    def validate(self):
        """Check parameter bounds and policy constraints; set VALIDATED.

        :returns: True if all bounds and constraints are satisfied.
        :rtype: bool
        """
        if not self.parameters_valid() or any(g > 0 for g in self.inequality_constraints()):
            return False
        self._state = ModelState.VALIDATED
        return True

    def prepare(self, data, **kwargs):
        """Load continuous forcing on a regular whole-second grid.

        :param data: Interval-start datetime and rainfall_in or rainfall_mm depths.
        :type data: pandas.DataFrame
        :param kwargs: Unused lifecycle compatibility options.
        :type kwargs: dict
        :raises KeyError: If a required column is missing.
        :raises ValueError: If timestamps or rainfall are invalid.
        :returns: Nothing.
        :rtype: None
        """
        df = data.copy().sort_values("datetime").reset_index(drop=True)
        df["datetime"] = pd.to_datetime(df.datetime)
        dt = df.datetime.diff().dropna().dt.total_seconds()
        rain = df[self._rainfall_col].to_numpy(dtype=float)
        if (len(df) < 2 or df.datetime.isna().any() or df.datetime.dt.tz is not None
                or (df.datetime.dt.microsecond != 0).any() or (df.datetime.dt.nanosecond != 0).any()
                or not len(dt) or dt.iloc[0] <= 0 or dt.iloc[0] % 1
                or not (dt == dt.iloc[0]).all()):
            raise ValueError("datetime must be a regular, timezone-naive whole-second grid")
        if not np.isfinite(rain).all() or (rain < 0).any():
            raise ValueError("rainfall must be finite, nonnegative depths")
        self._prepared_df, self._step = df, int(dt.iloc[0])
        self._state = ModelState.PREPARED

    def predict(self):
        """Apply SWMM buckets and rainfall-cohort midpoint convolutions.

        :returns: Datetime and rdii_cfs on the prepared grid, starting at zero flow.
        :rtype: pandas.DataFrame
        :raises RuntimeError: If forcing has not been prepared.
        :raises ValueError: If parameters or integer-second limbs are invalid.
        """
        if self._prepared_df is None:
            raise RuntimeError("Call prepare(data) before predict()")
        params = np.array([self._values(p) for p in self._month_period])
        if not np.isfinite(params).all() or (params < 0).any():
            raise ValueError("SWMM parameters must be finite and nonnegative")
        peak = (params[:, :, 1] * 3600).astype(np.int64)
        base = (params[:, :, 1] * (1 + params[:, :, 2]) * 3600).astype(np.int64)
        if (peak < 1).any() or (base <= peak).any():
            raise ValueError("Triangle limbs must each span at least one whole second")
        step = min(self._step, peak.min(), (base - peak).min())
        df, n = self._prepared_df, len(self._prepared_df)
        rain, ia_month, uh_month, counts = self._processing_grid(step)
        result = np.zeros(n)
        for k, pathway in enumerate(self.pathways):
            used = params[df.datetime.iloc[0].month - 1, k, 5]
            excess = np.zeros(len(rain))
            # Dry recovery is additive, so skip dry runs without changing the
            # bucket recurrence (including recovery-rate changes across months).
            dry = np.cumsum(np.where(rain == 0, params[ia_month, k, 4] * step / 86400, 0))
            previous_dry = 0.0
            for j in np.flatnonzero(rain):
                used = max(used - (dry[j] - previous_dry), 0)
                previous_dry = dry[j]
                absorbed = min(rain[j], max(params[ia_month[j], k, 3] - used, 0))
                used += absorbed
                excess[j] = rain[j] - absorbed
            flow = np.zeros(len(rain))
            # SWMM's history length is shared across all months for a pathway;
            # its final ring-buffer slot is excluded from convolution.
            t = (np.arange(base[:, k].max() // step) + 0.5) * step
            for month in np.unique(uh_month):
                forcing = np.where(uh_month == month, excess, 0)
                if not forcing.any():
                    continue
                a, b = peak[month, k], base[month, k]
                kernel = np.maximum(0, np.minimum(t / a, (b - t) / (b - a))) * 7200 / b
                flow += params[month, k, 0] * convolve(forcing, kernel, mode="full")[:len(rain)]
            component = np.r_[0, flow[counts[1:] - 1]]
            result += component
        area = self.get_scalar_parameter("area_acres").value
        if not np.isfinite(area) or area <= 0:
            raise ValueError("area_acres must be finite and positive")
        result *= area * self._conversion
        result[result < 0.0001] = 0  # SWMM ZERO_RDII, before REAL4 file storage.
        self._state = ModelState.PREDICTED
        return pd.DataFrame({"datetime": df.datetime, "rdii_cfs": result})

    def _processing_grid(self, step):
        """Shared SWMM rainfall/report clocks, including floating-date comparisons."""
        df, n = self._prepared_df, len(self._prepared_df)
        # SWMM processes all substeps up to each wet-step boundary. It samples
        # the gage once per wet step, at that batch's first substep.
        # Preserve SWMM's distinct floating date arithmetic for the reporting
        # clock (start + elapsed days) and gage clock (datetime_addSeconds).
        # Rounding their comparisons to seconds changes real engine results.
        start = df.datetime.iloc[0]
        day = (start.normalize() - pd.Timestamp("1899-12-30")).days
        offset = (start - start.normalize()).total_seconds()
        seconds = np.arange((n - 1) * self._step // step + 2) * step
        previous = offset + seconds - step
        gage_dates = day + previous // 86400 + (previous % 86400 + step) / 86400
        gage_dates[0] = day + offset / 86400
        report_dates = gage_dates[0] + np.arange(n) * self._step / 86400
        counts = np.searchsorted(gage_dates, report_dates, side="left")
        seconds = seconds[:counts[-1]]
        end = np.searchsorted(counts, np.arange(len(seconds)), side="right")
        rain_seconds = offset + np.arange(n) * self._step
        rain_dates = day + rain_seconds // 86400 + rain_seconds % 86400 / 86400
        first = np.searchsorted(rain_dates, gage_dates[counts[end - 1]] + 1 / 86400,
                                side="right") - 1  # gage_setState's one-second tolerance.
        rain = df[self._rainfall_col].to_numpy()[first] * step / self._step
        dates = df.datetime.iloc[0] + pd.to_timedelta(seconds, unit="s")
        ia_month = dates.month.to_numpy() - 1
        uh_month = df.datetime.dt.month.to_numpy()[end] - 1
        return rain, ia_month, uh_month, counts

    def to_swmm_rdii(self, path, node):
        """Write predicted flows to a SWMM interface file linked with USE RDII.

        :param path: Destination file path.
        :param node: Existing SWMM receiving-node identifier.
        :returns: Path to the written file.
        """
        if not node or any(c.isspace() or c in ';[]"' for c in node):
            raise ValueError("SWMM node identifier must be a nonempty single token")
        prediction = self.predict()
        path = Path(path)
        with path.open("w", encoding="utf-8") as file:
            file.write(f"SWMM5\nSparseHydro RDII\n{self._step}\n1\nFLOW CFS\n1\n{node}\n"
                       "Node Year Mon Day Hr Min Sec Flow\n")
            file.writelines(f"{node} {time:%Y %m %d %H %M %S} {flow:.17g}\n"
                            for time, flow in zip(prediction.datetime, prediction.rdii_cfs))
        return path

    def to_swmm_inp(self, group="RTK", rain_gage="RAIN", node="RDII"):
        """Export monthly HYDROGRAPHS and RDII sections in configured units.

        :param group: SWMM unit-hydrograph group identifier.
        :type group: str
        :param rain_gage: SWMM rain-gage identifier.
        :type rain_gage: str
        :param node: SWMM receiving-node identifier.
        :type node: str
        :returns: Input-file sections with area in acres or hectares.
        :rtype: str
        :raises ValueError: If an identifier is empty or contains forbidden characters.
        """
        for name in (group, rain_gage, node):
            if not name or any(c.isspace() or c in ';[]"' for c in name):
                raise ValueError("SWMM identifiers must be nonempty single tokens")
        lines = ["[HYDROGRAPHS]", f"{group} {rain_gage}"]
        for month, period in enumerate(self._month_period, 1):
            for pathway, values in zip(self.pathways, self._values(period)):
                lines.append(f"{group} {calendar.month_abbr[month]} {pathway.upper()} "
                             + " ".join(format(v, ".17g") for v in values))
        area = self.get_scalar_parameter("area_acres").value
        # Match SWMM's rounded land-area constants in both unit systems.
        if self.units == "metric":
            area *= 0.92903e-5 / 2.2956e-5
        return "\n".join(lines + ["", "[RDII]", f"{node} {group} {area:.17g}", ""])

    def rename_scalar_parameter(self, old_name, new_name):
        """Rename a scalar parameter and update schedule references.

        :param old_name: Registered parameter name.
        :type old_name: str
        :param new_name: Replacement name.
        :type new_name: str
        :raises KeyError: If old_name is not registered.
        :raises ValueError: If new_name is already registered.
        :returns: Nothing.
        :rtype: None
        """
        super().rename_scalar_parameter(old_name, new_name)
        self._names = {key: new_name if name == old_name else name
                       for key, name in self._names.items()}

    def finalize(self):
        """Release forcing data and set FINALIZED.

        :returns: Nothing.
        :rtype: None
        """
        self._prepared_df = None
        self._state = ModelState.FINALIZED
