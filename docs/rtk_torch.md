# RTK in Torch

`TorchRTKModel` is the differentiable RTK/RDII model. It inherits `RDIIModel`
and `ITorchModel`, keeps the same parameter registry and DataFrame lifecycle,
and registers under the name `rtk-torch` when imported.

```python
import torch
from sparsehydro.models.rdii import TorchRTKModel

model = TorchRTKModel(device="cuda", dtype=torch.float32)
model.initialize()
assert model.validate()
model.prepare(data)  # datetime, rainfall_in; metric models use rainfall_mm
prediction = model.predict()  # datetime, rdii_cfs, rdii_in, p_excess_in
model.finalize()
```

Specify device and dtype at construction. Float64 is the default for numerical
verification; float32 enables the measured GPU throughput. Three triangles are
the default. Pass an arbitrary list of `RTKTriangle` objects through
`uh_components` to change capacity. For metric forcing, use `units="metric"`.

The default IA configuration is the one used by the original RTK notebook:
snow disabled, `ia_kT=0`, and fixed inactive temperature parameters. Nonzero
temperature-dependent recovery, frozen recovery, snow and custom IA/UH
implementations are rejected. The initial-abstraction state, exact
interval-integrated triangle kernels and causal convolution retain the
original equations. Change support bounds before preparation; re-prepare
after subsequent support-bound edits.

Like the CPU model, each prediction starts with fully recovered abstraction
capacity (`ia_max`). Include antecedent rainfall in the prepared data to warm up
that state before scoring. Numerical parity tests in `tests/test_torch_rtk.py`
compare flow and rainfall excess against `RDIIModel` on CPU and CUDA, including
random physical parameter batches. These tests do not establish EPA SWMM parity.

## Gradient calibration

```python
from sparsehydro.calibration import AdamSolver, RMSE
from sparsehydro.experiment import Experiment, ExperimentCase

case = ExperimentCase(
    "RTK Torch",
    model=lambda: TorchRTKModel(device="cuda", dtype=torch.float32),
    solver=lambda: AdamSolver(starts=32, steps=1000, capture=True),
    objectives=(RMSE(),),
    column_map={"observed": "stormflow_cfs", "predicted": "rdii_cfs"},
)
runs = Experiment([case]).run(data)
```

`forward(x, names)` receives a physical parameter matrix `[population, parameters]`
and returns `[population, time]` flow. Each row has independent parameters and
Adam moments. The scalar registry supplies values, bounds and calibration
flags. `AdamSolver` returns the ordinary `CalibrationResult`, so experiment
scoring and parameter application use the existing interfaces.

`forward` rejects nonfinite or out-of-bounds parameters, including registry
values, before evaluating rainfall or triangle kernels. Depletion rates, T and K
must remain positive even if metadata bounds are relaxed. Coupled inequalities
remain available through `tensor_constraints`, following the CPU model's
optimizer contract. Adam applies their penalties during optimization and retains
only feasible checkpoints; it raises if none has a finite objective. Custom
optimizers must apply these inequalities themselves.

`initial_spread` optionally initializes additional starts near the default
bounded coordinates. `selection_mask` optionally selects checkpoints using
finite observations disjoint from the fitting mask, without adding their loss
to gradients. `callback` and `record_frequency` use the standard progress API
and support early stopping. CUDA graph capture requires at least four updates;
warm-up/capture updates count toward the requested budget. Fixed configuration
and forcing must remain unchanged during replay. Captured activation storage
is released before final scoring.

Adam currently supports one RMSE or MSE objective. Area and runoff fractions
have a scaling ambiguity; fixing area can make capacity comparisons easier to
interpret. More starts or triangles do not guarantee a global optimum or better
held-out predictions.

## Runnable example

[RTK_Torch.ipynb](../sparsehydro/notebooks/RTK_Torch.ipynb) runs the complete workflow:
load MU-UM-019 data, group nearby event windows, hold out 27 event IDs, explicitly
initialize three triangles, fit with Adam, and plot held-out predictions. It also
shows how to supply any positive number of triangles through `uh_components`.
Run every cell; there is no saved-result replay or experiment-module dependency.
The small fitting budget demonstrates usage rather than claiming convergence.

[Archived notebooks](../experiments/notebooks/README.md) preserve the previous
benchmark/report notebooks and their experiment-specific dependencies.
