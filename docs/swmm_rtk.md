# SWMM-compatible RTK

`write_calibration_dashboard()` exports the parameter table, convergence, observed and simulated flow,
and event agreement in the standard experiment layout. Pass the figure from
`plot_period_unit_hydrographs()` to add an overlay. Its input is a table with
`period`, `R`, `T` (hours), and `K`: any set of period labels works, and each
trace sums the R-weighted pathways at their exact triangle breakpoints.

`SWMMRTKModel` implements the SWMM equations described in slides 6–8 of
the SparseHydro technical review. MSDGC governs the parameter policy; the
slides omit criteria identified in the [governing-source audit](#msdgc-governing-source-audit).
The model uses the existing `IModel`, scalar
parameters, constraints, and `CalibrationProblem` interfaces. The original
`RDIIModel` and `TorchRTKModel` retain their original equations.

```python
from sparsehydro.models.rdii import SWMMRTKModel

model = SWMMRTKModel(
    periods={"winter": [11, 12, 1, 2], "spring": [3, 4, 5],
             "summer": [6, 7, 8], "fall": [9, 10]},
    shared=("T", "K"),  # Omit for independent shapes in every period.
    area_acres=100,
)
model.initialize()
model.get_scalar_parameter("area_acres").calibrate = False  # Known area.
model.get_scalar_parameter("winter_short_R").value = 0.1
assert model.validate()
model.prepare(data)  # datetime + rainfall_in (depth per interval)
model.to_swmm_rdii("rdii.dat", node="J1")
```

Link the generated RDII interface file to your SWMM model by adding its full
path to the model's `[FILES]` section. `J1` must be an
existing node. The file contains one predicted flow per prepared timestamp, in CFS.

```ini
[FILES]
USE RDII "C:/path/to/rdii.dat"
```

### Ways to specify periods

```python
SWMMRTKModel()  # MSDGC growing and non-growing seasons.
monthly = SWMMRTKModel(periods="monthly")  # Monthly R, Dmax, and Drec.
annual = SWMMRTKModel(periods="annual")    # One set for the whole year.
seasonal = SWMMRTKModel(periods={
    "winter": [11, 12, 1, 2], "spring": [3, 4, 5],
    "summer": [6, 7, 8], "fall": [9, 10],
})
growing = SWMMRTKModel(
    periods={"growing": [5, 6, 7, 8, 9],
             "non_growing": [10, 11, 12, 1, 2, 3, 4]},
    shared=("T", "K"),  # One T/K per pathway across both periods.
)
```

Each month (1–12) must occur exactly once. Months within a group share
parameters; groups have independent values unless a field is in `shared`.
For example, after `growing.initialize()`, `growing_short_R` and
`non_growing_short_R` are separate parameters, while `global_short_T` is shared.

Both SWMM RTK models use `winter_month=1` and `summer_month=7` by default.
Set either reference to an integer from 1 to 12 for your local seasons. The
checks compare the periods containing those months, regardless of their names.
Annual schedules and any pair of references in the same period skip the checks.
Winter total R must be at least summer total R. For each pathway, summer Dmax
and Drec must be at least their winter values. Equality is feasible. Seasonal
residuals are scaled by 0.1 so a violation contributes less to the optimizer
while retaining the same feasibility threshold.

The default groups May–September as growing and October–April as non-growing.
`t_upper` (hours) and `k_upper` (dimensionless) override only the upper
bounds, in short/medium/long order. Set `max_duration` to cap `T * (1 + K)`
in hours for the same three pathways. The default policy uses
`k_upper=(48, 47, 671)` and `max_duration=(4, 12, 336)` with the standard
T bounds. For example,
`SWMMRTKModel(t_upper=(4, 10, 20), k_upper=(3, 5, 16))` makes a 14-day
long triangle possible by duration alone. The other default constraints,
including adjacent overlap and peak prominence, still apply. Treat bounds
outside Table 4-15 as site-specific departures requiring MSDGC review.
`periods="annual"` supplies one parameter set.
Month groups must partition all twelve months. Three independent pathways
(`short`, `medium`, `long`) each have R, T, K, Dmax, Drec, D0. Parameters use
`period_pathway_field` names, e.g. `jan_short_R`. Shared fields use
`global_pathway_field`, e.g. `global_short_T`. Any of the six fields can be
shared. Values, bounds, and `calibrate` flags use the standard parameter API.

The current default policy keeps the typical T and abstraction bounds and enforces sum-R,
increasing T/K/base-duration, and adjacent-peak overlap constraints. Drec
bounds convert the table's recovery-day ranges into depth/day envelopes;
coupled constraints also enforce each pathway's actual recovery duration
(`Dmax / Drec`) and `D0 <= Dmax`. Zero capacity permits zero recovery.
`rtk_constraints(R, T, K)` exposes reusable solver-neutral residuals. For the
slide's strict relationships, the left-hand side is advanced to its next
representable floating-point value before subtraction. Thus equality is
infeasible under the framework's `g <= 0` convention, without an arbitrary
physical margin. Solver feasibility tolerances can still differ; call
`model.validate()` on the final parameters. This checks the implemented subset,
not full MSDGC compliance. `rules=None` uses broad physical bounds and keeps
the sum-R and seasonal checks. This NumPy model works with the existing black-box
solvers; it does not implement the differentiable `ITorchModel` interface.

## Units and timing

- `units="imperial"`: rainfall and Dmax/D0 in inches; Drec in inches/day.
- `units="metric"`: rainfall and Dmax/D0 in mm; Drec in mm/day.
- T is hours, K and R are dimensionless. Area is always acres; output is CFS.
- Input timestamps mark **interval starts**, in a timezone-naive local model
  clock. The grid must be continuous, regular, and use whole seconds. Missing,
  nonfinite, and negative rainfall are rejected. Convert interval-end records
  and handle gaps explicitly before preparing the model.
- The first output is zero. Subsequent outputs follow SWMM's wet-step clock,
  with the wet step equal to the input interval. Append dry rows if the full
  recession after the final rainfall is needed.
- D0 means abstraction **already used** at simulation start. The default fixes
  D0 at zero and excludes it from calibration in both NumPy and Torch. A zero
  D0 leaves the entire Dmax capacity available; it does not disable abstraction.
  For example, Dmax of 0.5 inches leaves 0.5 inches available at D0 = 0, or
  0.2 inches at D0 = 0.3. With `rules=None`, D0 is configurable and only the
  starting month's value is used; buckets persist across months.

The implementation follows [EPA SWMM 5.2.4 rdii.c](https://github.com/USEPA/Stormwater-Management-Model/blob/v5.2.4/src/solver/rdii.c),
including integer-second triangle durations, midpoint sampling, adaptive
processing steps, finite rainfall history, and the 0.0001 CFS cutoff.
The triangle is not renormalized after sampling. Each rain cohort retains
its own triangle, rather than multiplying the final hydrograph by a seasonal
factor. At month boundaries the engine assigns triangle parameters using the
processing interval's **end month**, while abstraction uses the rain substep's
month. SWMM's rounded land-area conversion constants and floating date
comparisons are also preserved: replacing them with exact unit conversions
or integer-clock comparisons changes the engine's results.

`to_swmm_inp()` returns `[HYDROGRAPHS]` and `[RDII]` sections, expanding shared
periods into twelve monthly rows per pathway. Use them in a model with the
same unit system, rainfall interval, wet step, simulation start, and forcing.
Metric export converts acres to hectares using SWMM's constants. Rainfall
climate adjustments, snowmelt, routing, and other SWMM subsystems are outside
this model's scope.

## Engine parity tests

SWMM is optional and is not imported by the model:

```bash
python -m pip install -e '.[dev,swmm]'
python -m pytest tests/test_swmm_rtk.py -s
```

The `swmm` extra pins `swmm-toolkit==0.17.0`, containing EPA SWMM 5.2.4.
Engine tests skip when the toolkit is absent; ordinary lifecycle and
calibration tests still run. Tests execute the actual C engine and read its
binary RDII file before routing, comparing every timestamp at `rtol=1e-6`,
`atol=1e-7` CFS (the interface file stores float32).

Verified full-series cases:

| Dataset | Five-minute timestamps | Maximum absolute difference (CFS) |
| --- | ---: | ---: |
| TC-NB-001 | 106,984 | 2.35e-7 |
| MU-UM-019 | 114,048 | 4.64e-7 |
| tests/data rainfall events | 104,167 | 4.22e-7 |

For parity fixtures, omitted timestamps are explicitly filled with zero
rainfall. This is a test assumption, not validation of missing field data.
Synthetic cases additionally cover metric conversion, month transitions,
nonzero D0, recovery, fractional triangle durations, processing substeps,
zero rain, the small-flow cutoff, and truncated hydrograph support.

## Mathematical audit against slides 6–8

The continuous unit triangle has base duration `B = T * (1 + K)` hours and
peak `2 / B` per hour. Its rising ordinate is `2t / (B*T)` and its falling
ordinate is `2(B-t) / (B*T*K)`, with zero outside `[0, B]`. Its integral is
one; R scales the rainfall-excess response. SWMM truncates peak/base durations
to seconds and samples midpoints, so the **discrete** kernel need not integrate
to exactly one. Renormalizing it would break engine parity.

For each independent pathway bucket, let `U` be abstraction already used:

- Wet step: `E = max(P - max(Dmax - U, 0), 0)`, then `U += P - E`.
- Dry step: `U = max(U - Drec * dt_seconds / 86400, 0)`.
- Initialize `U = D0` for the starting month. Do not reset it each month.

The table's recovery-day ranges imply
`minimum_days * Drec <= Dmax <= maximum_days * Drec`.
This matches the footnote's `Drec = Dmax / recovery_days`; Drec is not days
or depth/hour. Zero capacity and zero recovery disable abstraction.
`D0 <= Dmax` is an additional initial-state guard, not a relationship
explicitly listed on the slide.

All six relationship groups on slide 8 are implemented: increasing T, K,
and base duration; total R below one; and the two adjacent-peak overlap
inequalities. These expand to nine scalar residuals for three pathways.
The K1 lower bound of one and all pathway table ranges are scalar bounds.

Two slide qualifications matter:

1. **Rainfall month:** slide 7 describes rainfall-month scheduling broadly.
   At an exact month boundary, SWMM 5.2.4 tags the triangle with the enclosing
   wet-step's end month, while IA uses the rainfall substep's month. The model
   follows the engine, as covered by the month-boundary parity tests.
2. **Single peak:** the overlap inequalities do **not** mathematically guarantee
   a unimodal sum. For example, `R = [0.2, 0.001, 0.5]`, `T = [1, 1.5, 3]`,
   and `K = [1.5, 2.5, 4]` satisfy every shape rule and table bound, but their
   weighted triangle sum has local maxima at 1 and 3 hours. The short triangle
   ends at 2.5 hours, allowing the sum to rise again before the long peak.
   A dedicated regression test preserves this counterexample. MSDGC requires
   a separate shape check. The default policy rejects secondary prominence
   above `peak_tolerance=0.10` times the global peak height. This tolerance is
   an engineering heuristic; use zero to reject any secondary rise.

The audit includes hand-calculated triangle/abstraction checks, strict
inequality boundary cases, imperial/metric bounds, and independent engine
comparisons for varying monthly parameters, leap/year transitions, nondividing
timesteps, and one-second rainfall. Numerical agreement with SWMM verifies
the forward calculation; it does not prove calibration optimality or fit quality.

## MSDGC governing-source audit

See [MSDGC RTK requirements and enforcement](msdgc_rtk_requirements.md) for
the complete rule checklist, both season options, and duration calculations.

The governing source is [MSDGC Modeling Guidelines, Revision 5.8, October 2025](https://msdgc.org/sites/default/assets/downloads/doing_business/capital_project_resource_library/Modeling/Modeling_Guidelines.pdf).

| Source | Finding against slides 6–8 |
| --- | --- |
| Vol. I, Table 4-15, p. I-22 | The six relationships, ranges, and `Drec = Dmax / recovery_days` match. Deviations require justification and MSDGC approval; the R footnote allows exceptions after consultation. |
| Vol. I, §4.4.1, pp. I-19–20 | The summed RTK unit hydrograph must have one peak. Combined basins use medium/long RTK, with shortest active T = 0.25 hr; surface runoff supplies the fast response. |
| Vol. II, Tables 6-4–5, p. II-84 | Growing is May–September; non-growing is October–April. Seasonal T/K stay constant, D0 is zero, and R/Dmax/Drec may vary. |
| Vol. II, §6.7, pp. II-83–84 | R increases toward wetter seasons; Dmax/Drec decrease. Departures need justification and MSDGC approval. Volume I expects maximum R in spring; Volume II orders winter before spring. |

The default shares T/K across the year and limits secondary prominence.
The reference-month heuristic checks winter and summer only. Consequently,
slide 6's 18 free parameters per month and slide 7's
optional T/K sharing describe SWMM flexibility, not the governing policy.
`rules=None` also retains sum-R ≤ 1, so it does not implement the documented
R exception. The slide's area-calibration footnote does not establish approval.

