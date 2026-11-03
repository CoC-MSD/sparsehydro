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

## Worked notebook and evidence

- [RTK Torch notebook](../sparsehydro/notebooks/RTK_Torch.ipynb): public-model
  usage, three/1,000-triangle comparisons, timing and interactive Plotly figures.
- [Technical memo](../../torch_experiments/experiments/rtk_cuda/TECH_MEMO.md): concise measured results,
  timing definitions and links to plots and raw measurements.
- [Mathematical-equivalence audit](../../torch_experiments/experiments/rtk_cuda/EQUIVALENCE.md):
  derivation and optimizer-free numerical checks.

The notebook replays saved results by default. Its optional calibration cell
must be enabled explicitly before it launches a new long-running fit.

The latest notebook repeat uses the LSTM's frozen **109 calibration / 27
validation event IDs** for both three and 1,000 RTK triangles. It includes
matched-event timing, throughput, learned responses and population telemetry.
See the [current findings](../../torch_experiments/experiments/event_validation/FINDINGS.md) and
[per-model split hashes](../../torch_experiments/experiments/event_validation/results/split_identity.csv).
Prior notebooks/results are retained in the verified archive recorded by
[ARCHIVE.json](../../torch_experiments/experiments/event_validation/ARCHIVE.json).
