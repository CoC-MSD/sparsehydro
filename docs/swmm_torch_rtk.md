# SWMM RTK in Torch

`SWMMTorchRTKModel` inherits the parameter registry, lifecycle, monthly schedules,
SWMM export, and MSDGC constraints of `SWMMRTKModel`, and implements the existing
`ITorchModel` / `AdamSolver` interface. It registers as `swmm-rtk-torch`.

For full-parameter fitting, `AdamSolver(surrogate=True)` can train a single
SWMM Torch RTK model using analytical integration over each reporting interval.
This avoids whole-second truncation, changing substeps, and the small-flow
cutoff during training. At each recorded checkpoint and after the last update,
the solver ranks only feasible candidates using the exact SWMM forward pass.
Set `training_triangle="midpoint"` to use continuous midpoint samples during
training. For a CUDA model, `AdamSolver(surrogate=True, capture=True)` captures
the training update and evaluates exact checkpoints outside the graph.
Reported objectives, `predict()`, and export still use the exact model.
Adam takes ordinary bounded gradient steps on the flow loss plus
`penalty_weight * sum(max(residual / scale, 0)**2)`. Set
`constraint_scales` to normalize residuals in registered order. No finite
squared penalty guarantees feasibility; the exact checkpoint check provides
that guarantee for any fit returned by the solver.

```python
import torch
from sparsehydro.models.rdii import SWMMTorchRTKModel
from sparsehydro.calibration import AdamSolver, CalibrationProblem, RMSE

model = SWMMTorchRTKModel(periods="annual", device="cuda", dtype=torch.float64)
model.initialize()
model.get_scalar_parameter("area_acres").calibrate = False
assert model.validate()
problem = CalibrationProblem(model, data=data, objectives=[RMSE()],
    column_map={"observed": "stormflow_cfs", "predicted": "rdii_cfs", "mask": "fit"})
result = AdamSolver(starts=4, steps=500, initial_spread=0.04,
                    surrogate=True, capture=True).solve(problem)
for name, value in zip(result.param_names, result.best_by("rmse")):
    model.apply_flat_parameter(name, float(value))
assert model.validate()
prediction = model.predict()
```

The default device is CPU and precision is float64. Use float32 explicitly for
GPU throughput. `forward(x, names)` accepts independent physical candidate rows
and returns `[trial, time]` CFS. Scalar bounds are checked during evaluation;
coupled constraints are supplied by `tensor_constraints`. Adam retains feasible
checkpoints. Custom optimizers must enforce these constraints themselves.

The forward calculation preserves SWMM's integer-second triangle durations,
midpoint samples, history length, month-specific rainfall cohorts, independent
abstraction buckets, floating-date clocks, and final small-flow cutoff. Annual
buckets use an associative scan of clipped translations. Changing monthly
capacities carry used abstraction between segments. Candidates that require
different processing substeps are evaluated separately. These fallback cases
are supported but do not have the annual batched performance.

Integer truncation has zero T/K derivatives almost everywhere. By default these
are the derivatives returned. `straight_through=True` explicitly substitutes
continuous-duration derivatives during backpropagation; forward values remain
truncated. The exact forward pass uses candidate-dependent processing grids and
support lengths, so CUDA graph capture applies to `training_forward()`.

When `names` contains only runoff fractions and/or area, fixed bucket and
triangle responses are cached before the flow cutoff. The subsequent matrix
multiply is mathematically linear in R; the cutoff is applied after mixing.
Forcing or registry edits invalidate the cache. This specialized throughput is
reported separately from full nonlinear evaluation.

Use held-out scores and peak bias to assess fit. Forward throughput alone
does not measure calibration speed at comparable fit quality.
