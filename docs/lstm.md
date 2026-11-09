# LSTM hydrologic model

`LSTMModel` is a causal rainfall-to-flow neural model registered as `lstm`.
It implements the same `IModel` lifecycle as RTK and inherits `ITorchModel`.
Configurable unidirectional LSTM and dense layers feed a scalar head and softplus,
which produces nonnegative flow. There is no observed-flow input, future
forcing input, bidirectional recurrence or teacher forcing.

```python
import torch
from sparsehydro.models import LSTMModel
from sparsehydro.calibration import AdamSolver, RMSE
from sparsehydro.experiment import Experiment, ExperimentCase, score_runs

case = ExperimentCase(
    "LSTM",
    model=lambda: LSTMModel(hidden_size=24, device="cuda", seed=42),
    solver=lambda: AdamSolver(starts=1, steps=400, lr=0.003,
                              selection_mask="validation", record_frequency=1),
    objectives=(RMSE(),),
    column_map={"observed": "stormflow_cfs", "predicted": "rdii_cfs", "mask": "fit"},
)
runs = Experiment([case]).run(training_and_validation_data)
```

Configure the network with an ordered list of single-entry dictionaries:

```python
model = LSTMModel(
    layers=[{"LSTM": 24}, {"Dense": 16}, {"Dense": 8}],
    dropout=0.1, device="cuda", bptt_steps=1024,
)
```

Keys are case-insensitive. Repeated LSTM or Dense layers are supported; use
a list because dictionary keys cannot repeat. A single mapping such as
`{"lstm": 24, "dense": 16}` also works. Dense hidden layers use SiLU;
the final one-unit linear/softplus output is automatic. An explicit final
`{"Dense": 1}` denotes that same output. At least one LSTM is required.
Dropout follows each hidden layer and is active **only during training**.
It defaults to 10% for explicit layer configurations. Omitting `layers`
retains the original `hidden_size` model, parameter order and zero dropout.
Both options remain configurable; larger models are not assumed to be better.

The shared Adam solver optimizes a stochastic training pass when dropout is
enabled, but selects checkpoints and reports calibration/validation errors
with dropout disabled. Prediction is deterministic and restores the caller's
training/evaluation mode. Gradient clipping and validation early stopping
remain solver/callback settings. Sample weighting remains an interchangeable
objective: use `RMSE()` for unweighted fitting or
`WeightedRMSE(1 + observed / mean_training_flow)` for magnitude weighting,
with the reference mean estimated strictly on calibration timesteps.

Prepare chronological, regularly spaced data containing `datetime` and
`rainfall_in`. Default scaling divides rainfall by 0.1 and multiplies the
softplus output by 10; neither constant is estimated from validation/test.
Other causal forcing columns can be supplied through `features`. Keep input
units and scaling consistent. The default output is CFS when calibrated to
`stormflow_cfs`; the network itself does not enforce physical units or mass
balance. `output_column` and scaling can be configured for another target.

The standard parameter registry contains one vector, `weights`, with every
neural weight bounded to [-5, 5]. At hidden size 24 and one input, there are
2,617 adjustable values. Bounds are a proof-of-concept constraint, not a
universal neural-network requirement. Initialization is seeded; the input
forget-gate bias starts at 3 and the output bias at -2.

`forward(x, names)` accepts the complete, ordered flattened vector names
(`weights[0]`, ...), returning `[candidate, time]`. Functional calls let
gradients reach supplied weights without mutating registry values. Each
candidate is evaluated sequentially using PyTorch's recurrent kernels; this
does not provide Torch RTK's parallel population implementation. Use one
start per seeded LSTM run. The original comparison used eager updates;
larger-network experiments also use the shared solver's CUDA graph replay.

`AdamSolver` is shared with Torch RTK: bounded coordinates, objective masks,
validation selection, callbacks and `CalibrationResult` all remain the same.
An update consumes the full prepared sequence, so in this implementation one
update is one full-batch epoch. There is no minibatching. `bptt_steps=0`
backpropagates through the full record; positive values detach hidden/cell
gradients at that interval while retaining continuous recurrent state and
rainfall history. This changes the gradient horizon, not forecast memory.
Validation points are excluded from the gradient loss. The callback exposes
`training_score`, `validation_score`, best `selection_score` and
`evaluated_updates`; eager runs include the initial weights at epoch zero.
Captured runs start reporting after four counted warm-up/capture updates. A final callback
scores the weights after the last update. Standard early stopping remains
available through callbacks. Without a selection mask, `validation_score`
is `None`; a training score is never presented as held-out validation.

The registry is the calibrated parameter source: persist its vector values
and model configuration (the comparison saves checkpoint JSON), rather than
assuming the template modules' `state_dict()` contains functional trial
weights. Apply calibrated values with `apply_flat_parameter()` as the
experiment framework does.

Each prediction starts with zero hidden/cell state and processes all supplied
forcing causally. To score a later period while retaining antecedent state,
prepare the full rainfall history and mask the scoring interval. Predictions
for earlier timestamps cannot depend on later forcing. `finalize()` releases
prepared forcing. Model validation checks parameter bounds; statistical
validation is the separate held-out observation mask.

An LSTM learns gated storage and release behavior instead of explicit RTK
pathways. It can represent different nonlinear responses, but more learned
weights do not guarantee better future-event predictions. The [LSTM hello-world notebook](../sparsehydro/notebooks/LSTM.ipynb) loads data,
explains storm grouping, reserves 27 event IDs, initializes the model, fits it,
and plots held-out predictions using the same interface as Torch RTK. It extends fit-storm envelopes by 48 hours, stopping before the next storm,
and trains an unweighted 256-unit network with `bptt_steps=1024` and optional
CUDA graph replay for up to 5,000 epochs with gradient norm clipping at 1.0.
`HIDDEN_SIZE`, `SAMPLE_WEIGHTING`, `BPTT_STEPS` and `CUDA_GRAPH` are explicit
notebook settings. The existing `EarlyStopping` callback monitors validation RMSE with
300-epoch patience and 0.001 CFS minimum improvement. Adam restores the best
validation checkpoint; validation is development data rather than an untouched
test set. Both calibration and validation RMSE are plotted every epoch. Run all
cells to perform a fresh fit. `storm_tail_mask` is model-independent and can
apply the same windows to any hydrologic model.

Previous comparison/report notebooks are preserved in the
[experiment archive](../experiments/notebooks/README.md).

Implementation references: [PyTorch LSTM](https://docs.pytorch.org/docs/stable/generated/torch.nn.LSTM.html),
[Dropout](https://docs.pytorch.org/docs/stable/generated/torch.nn.Dropout.html),
and [functional_call](https://docs.pytorch.org/docs/stable/generated/torch.func.functional_call.html).
