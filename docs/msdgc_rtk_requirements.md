# MSDGC RTK requirements and enforcement

**MSDGC governs.** This reference checks the slide specification against
[MSDGC Modeling Guidelines, Revision 5.8, October 2025](https://msdgc.org/sites/default/assets/downloads/doing_business/capital_project_resource_library/Modeling/Modeling_Guidelines.pdf).
It separates the intended MSDGC policy from what `SWMMRTKModel` currently
enforces. Audit date: 2026-11-30.

The default policy should enforce the numeric bounds and relationships below.
Seasonal trends need their own review: a fit can satisfy the triangle equations
and still have an implausible annual pattern. An optimizer penalty is a fitting
aid, not evidence that a requirement has been met.

## Governing parameter rules

For sanitary basins, pathway indices 1, 2, 3 mean short, medium, long.
Define `B_i = T_i * (1 + K_i)`.

| Rule | MSDGC policy | Current `rules="default"` |
| --- | --- | --- |
| Time ordering | `T1 < T2 < T3` | Enforced |
| Recession ratios | `1 <= K1 < K2 < K3` | Enforced |
| Base durations | `B1 < B2 < B3` | Enforced |
| Total R | `R1 + R2 + R3 < 1` | Enforced per period; each R is nonnegative |
| Adjacent overlap | `T2 < T1 * (1 + K1/2)`; `T3 < T2 * (1 + K2/2)` | Enforced |
| Unit-hydrograph shape | Single peak | Secondary prominence capped at 10% by default; set `peak_tolerance=0` for strict unimodality |
| Seasonal shape | T/K constant across periods | Shared automatically under default rules |
| Initial state | `D0 = 0` | Fixed at zero and excluded from calibration in both models |
| Pathway R ordering | No `R1 < R2 < R3` rule | Correctly not enforced |

Sources: [Vol. I, §4.4.1, pp. I-19–22](https://msdgc.org/sites/default/assets/downloads/doing_business/capital_project_resource_library/Modeling/Modeling_Guidelines.pdf#page=37)
and [Vol. II, Table 6-5, p. II-84](https://msdgc.org/sites/default/assets/downloads/doing_business/capital_project_resource_library/Modeling/Modeling_Guidelines.pdf#page=169).

Here, “enforced” means registered for calibration and checked by `validate()`.
Direct `predict()` calls do not check every policy constraint; validate final
parameters explicitly.

“Strict” refers to `<`, not `<=`. The current residuals advance the left side
by one floating-point step to reject equality under the shared `g <= 0`
interface. Solver tolerances can differ, so final validation remains necessary.
Inclusive box bounds do not override strict pairwise relationships; for example,
K1 = K2 = 2 fails even though both values fit their separate boxes.

The R values scale pathway volumes, not their response speeds. There is no
mathematical reason to require the fast fraction to be the smallest or the slow
fraction the largest. The saved fit, for example, has
`R = [0.14424, 0.08830, 0.22693]` and passes the implemented R constraint.

## MSDGC typical sanitary-basin bounds

The default implementation uses project-specific K ceilings of 48, 47, and
671 and base-duration caps of 4, 12, and 336 hours. The table below shows the
published typical ranges, not those project-specific departures.

| Pathway | T (hours) | K | Dmax (inches) | Recovery (days) | Derived Drec envelope (inches/day) |
| --- | --- | --- | --- | --- | --- |
| Short | 0.083–2 | 1–2 | 0–0.1 | 0.25–1 | 0–0.4 |
| Medium | 0.25–5 | 2–3 | 0.25–0.75 | 1–3 | 0.083333…–0.75 |
| Long | 0.5–10 | 3–7 | 0.5–2.5 | 3–10 | 0.05–0.833333… |

These are typical ranges, with justified, approved departures possible.
Drec is `Dmax / recovery_days`.
[Table 4-15, p. I-22](https://msdgc.org/sites/default/assets/downloads/doing_business/capital_project_resource_library/Modeling/Modeling_Guidelines.pdf#page=40).

The Drec envelopes are derived from the table, not independent recovery rules.
Enforce the coupled inequalities as well:

```text
minimum_recovery_days * Drec <= Dmax <= maximum_recovery_days * Drec
```

The current model enforces both boxes and coupling. For example, medium
`Dmax = 0.75`, `Drec = 0.10` lies inside both boxes but takes 7.5 days to
recover, so it fails the 1–3-day constraint. At zero capacity, the coupled
policy also requires zero recovery; this avoids dividing by zero.

For metric input, multiply Dmax and Drec by 25.4. T remains hours, recovery
duration remains days, and K remains dimensionless. D0 = 0 means no capacity
has been consumed at startup; Dmax and Drec still govern abstraction and recovery.
For the separate wet-condition design check, [Vol. II, §3.10.2, p. II-30](https://muraprod.msdgc.org/sites/default/assets/downloads/doing_business/capital_project_resource_library/Modeling/Modeling_Guidelines.pdf#page=115)
specifies `D0 = Dmax - Drec * 1 day`. Use `rules=None` to configure that
starting depth explicitly; this also relaxes the other default parameter rules.

**The proposed T maxima 4/10/20 and K maxima 10/20/200 are not Table 4-15
limits.** The explicit upper bounds are T = 2/5/10 and K = 2/3/7. Joint
constraints can be tighter: T1 ≤ 2 and K1 ≤ 2 imply T2 < 4; then K2 ≤ 3
implies T3 < 10. Increasing the boxes to the proposed values would change the
governing default policy.

## Season definitions

Option 1 is growing/non-growing and is the model default; option 2 uses four seasons. March may belong
to winter or spring in option 2.
[Table 6-4, p. II-84](https://msdgc.org/sites/default/assets/downloads/doing_business/capital_project_resource_library/Modeling/Modeling_Guidelines.pdf#page=169).

```python
# Option 1: preferred MSDGC grouping.
periods = {
    "growing": [5, 6, 7, 8, 9],
    "non_growing": [10, 11, 12, 1, 2, 3, 4],
}

# Option 2: March in spring.
periods = {
    "winter": [11, 12, 1, 2],
    "spring": [3, 4, 5],
    "summer": [6, 7, 8],
    "fall": [9, 10],
}

# Option 2 alternative: March in winter.
periods["winter"] = [11, 12, 1, 2, 3]
periods["spring"] = [4, 5]
```

The slide's April–September growing example differs from option 1 above.
Every month must appear exactly once. The current API also accepts `"monthly"`
and `"annual"`; accepting a schedule does not establish MSDGC compliance.

The default fixes D0 and shares T/K across periods:

```python
from sparsehydro.models.rdii import SWMMRTKModel

model = SWMMRTKModel(periods=periods)
model.initialize()
```

The 10% prominence allowance is an engineering heuristic, not an MSDGC threshold.
Seasonal trends still require separate review.
With three pathways, fixed D0, and shared T/K, P periods have `6 + 9*P`
potentially free RTK/IA parameters, plus area if calibrated. Thus two seasons
have 24, four have 42, and monthly has 114—not 18 independently free values
per month.

## Seasonal trends: how strict should they be?

MSDGC's stated trends are:

| Schedule | R | Dmax and Drec |
| --- | --- | --- |
| Growing/non-growing | Growing < non-growing | Growing > non-growing |
| Four seasons | Winter ≥ spring ≥ fall ≥ summer | Winter ≤ spring ≤ fall ≤ summer |

However, Volume I expects maximum R in spring, while Volume II puts winter
first. Departures require justification and MSDGC approval.
[Vol. I, p. I-21](https://msdgc.org/sites/default/assets/downloads/doing_business/capital_project_resource_library/Modeling/Modeling_Guidelines.pdf#page=39);
[Vol. II, §6.7, pp. II-83–84](https://msdgc.org/sites/default/assets/downloads/doing_business/capital_project_resource_library/Modeling/Modeling_Guidelines.pdf#page=168).

Volume I calls for seasonal RTK; Volume II discusses monthly baseflow and/or
seasonal RTK. An annual RTK experiment alone does not establish seasonal
acceptance. Seasonal parameter review is explicitly part of calibration review.
[Vol. II, §7.0, p. II-85](https://msdgc.org/sites/default/assets/downloads/doing_business/capital_project_resource_library/Modeling/Modeling_Guidelines.pdf#page=170).

**Recommendation:** treat these as important calibration guidance and explicit
review checks. Keep fixed D0, shared T/K, numeric bounds, and hydrograph shape
as hard default constraints. Use named seasons to avoid imposing an invented
month-by-month ordering. The current model has no seasonal-trend enforcement.

A softer seasonal penalty is reasonable during exploration: penalize only
reversals, normalize differences by parameter scale, and report the remaining
violations separately from the data-fit objective. A smaller objective does not
turn a remaining violation into an accepted result. For a final strict profile,
use the selected seasonal ordering as constraints and record any approved
exception; surface the winter/spring ambiguity rather than silently resolving it.

“More runoff in winter” concerns a response fraction, not a guarantee that
every winter storm produces more flow than every summer storm. Rainfall amount,
timing, and antecedent abstraction still affect the hydrograph. R, Dmax, and Drec
also interact: a smaller Dmax and slower Drec leave less abstraction available,
which can increase the excess rainfall reaching RTK pathways.

Choosing a “summerest” or “winterest” month from maximum observed flow would
confound rainfall with catchment response. If monthly flexibility is needed,
compare a smooth annual pattern or a fitted seasonal phase against the simpler
two-season model using held-out events. Select any phase using calibration
data only. A flexible phase is an experimental modeling choice, not an MSDGC
rule, and should not hide a reversal of the documented seasonal pattern.

## Hydrograph duration and the two-week question

For a triangular pathway:

```text
time to peak = T hours
recession after peak = T * K hours
total support B = T * (1 + K) hours
```

These are direct consequences of the triangle geometry. With T3 = 0.5 hour
and K3 = 3–7, total support is only 2–4 hours. Even K3 = 200 would give
100.5 hours, about 4.19 days. A two-week base with T3 = 0.5 hour would require
`K3 = 336 / 0.5 - 1 = 671`, far outside the default bounds.

The long-pathway box ceiling is `10 * (1 + 7) = 80 hours`, or 3.33 days;
the strict overlap relationships make the jointly feasible duration less than
80 hours. A two-week individual triangle therefore requires a different policy.
Successive storms can maintain flow for weeks without any individual triangle
lasting that long. Abstraction recovery days are also separate from triangle
duration.

`7 * 24 * 60 / 4 = 2520` counts **four-minute intervals in one week**.
If “4” means four samples per hour, use `7 * 24 * 4 = 672` fifteen-minute
intervals. Add one timestamp when including both endpoints. A longer stored
history does not lengthen a triangle; its ordinates remain zero after B.
SWMM's actual discrete support also depends on integer-second truncation and
its processing step, which the parity implementation preserves.

## Single peak, total R, and applicability

An independent shape check is necessary. For example,
`R = [0.2, 0.001, 0.5]`, `T = [1, 1.5, 3]`, `K = [1.5, 2.5, 4]`
passes every Table 4-15 relationship and box but produces two peaks. An exact
check can examine the slope of the R-weighted triangle sum between successive
T and B breakpoints: it must not start rising again after falling. This tests
the unit hydrograph; a rainfall-driven time series can naturally have many
storm peaks.

The R-sum exception requires MSDGC consultation. Combined systems use
medium/long RTK with shortest active T = 0.25 hour; fast response is surface
runoff.
[Vol. I, pp. I-19–22](https://msdgc.org/sites/default/assets/downloads/doing_business/capital_project_resource_library/Modeling/Modeling_Guidelines.pdf#page=37).

Consequently, this sanitary policy must not be applied unchanged to combined
basins. The current implementation has no combined-basin profile, and even
`rules=None` retains sum-R ≤ 1, so it cannot represent the R-sum exception
without further customization. Calibrating area does not establish its physical
provenance: area and R are multiplicatively confounded in the flow calculation.

## Current fit and remaining implementation work

The saved annual fit has D0 = 0, constant T/K, and one continuous-unit-hydrograph
peak at 1.14747658 hours. Its registered constraints pass. Validation NSE is
−0.1104 and volume bias is −26.22%, so this is not evidence of a good held-out
fit. Optimizer stabilization and SWMM numerical parity do not establish MSDGC
acceptance.

Remaining default-policy work includes seasonal diagnostics with a documented
exception policy. These checks should be shared across NumPy/Torch models and
solver backends. This document records the requirements; it does not change
optimizer behavior or certify the existing calibration.
