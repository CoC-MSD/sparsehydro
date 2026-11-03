"""Causal rainfall-to-flow LSTM using the standard model/calibration lifecycle."""

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.func import functional_call

from .torch_model import ITorchModel
from ..enums import ModelState
from ..parameters import FieldRecord, VectorParameter
from ..registry import registry


@registry.register
class LSTMModel(ITorchModel):
    """One recurrent layer and a nonnegative flow head, with no observed-flow input.

    All neural weights are one registry vector bounded to [-5, 5], allowing
    the same AdamSolver (or derivative-free solvers) to calibrate the network.
    ``forward(x, names)`` uses functional weights without mutating the registry.
    Each prediction starts with zero recurrent state and uses only past/current
    forcing. Scaling constants are configuration: estimate them on training data
    only, then retain them unchanged for validation, test and future prediction.
    Independent parameter candidates are evaluated sequentially; CUDA batches
    operations within each network. This is not RTK's batched population kernel.
    """

    model_name = "lstm"

    def __init__(self, hidden_size=24, *, features=("rainfall_in",), input_scale=0.1,
                 output_scale=10.0, output_column="rdii_cfs", seed=42,
                 device="cpu", dtype=torch.float32):
        super().__init__()
        if hidden_size < 1 or not features or input_scale <= 0 or output_scale <= 0:
            raise ValueError("hidden_size, feature count and scales must be positive")
        self.device, self.dtype = torch.device(device), dtype
        self.features, self.input_scale = tuple(features), input_scale
        self.output_scale, self.output_column = output_scale, output_column
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            self.lstm = nn.LSTM(len(features), hidden_size, batch_first=True)
            self.head = nn.Linear(hidden_size, 1)
            with torch.no_grad():
                self.lstm.bias_ih_l0[hidden_size:2 * hidden_size].fill_(3)
                self.head.bias.fill_(-2)
        self.to(device=self.device, dtype=self.dtype)
        self._forcing = self._prepared_df = None

    def tensor(self, values):
        return torch.as_tensor(values, device=self.device, dtype=self.dtype)

    def initialize(self):
        self._layout = [(prefix, name, p.shape, p.numel())
                        for prefix, module in [("lstm", self.lstm), ("head", self.head)]
                        for name, p in module.named_parameters()]
        weights = torch.cat([p.detach().flatten() for module in [self.lstm, self.head]
                             for p in module.parameters()]).cpu().numpy()
        self.register_vector_parameter(VectorParameter("weights", weights, -5, 5,
            description="Flattened recurrent and flow-head weights"))
        self._names = tuple(f"weights[{i}]" for i in range(len(weights)))
        self.register_output_field(FieldRecord("datetime"))
        self.register_output_field(FieldRecord(self.output_column, calibratable=True))
        self._state = ModelState.INITIALIZED

    def validate(self):
        valid = bool(self._vector_parameters) and self.parameters_valid()
        if valid:
            self._state = ModelState.VALIDATED
        return valid

    def prepare(self, data, **kwargs):
        if not self._vector_parameters:
            raise RuntimeError("Call initialize() before prepare(data)")
        df = data.copy().reset_index(drop=True)
        df["datetime"] = pd.to_datetime(df.datetime)
        values = df.loc[:, self.features].to_numpy(dtype=float)
        if not len(df) or not np.isfinite(values).all() or df.datetime.isna().any():
            raise ValueError("Forcing must be nonempty with finite features and valid timestamps")
        delta = df.datetime.diff().dropna()
        if len(delta) and ((delta <= pd.Timedelta(0)).any() or delta.nunique() != 1):
            raise ValueError("LSTM forcing must be chronological with a regular timestep")
        self._prepared_df = df
        self._forcing = self.tensor(values / self.input_scale).unsqueeze(0)
        self._state = ModelState.PREPARED

    def forward(self, x, names):
        if self._forcing is None:
            raise RuntimeError("Call prepare(data) before tensor evaluation")
        if tuple(names) != self._names or x.numel() % len(self._names):
            raise ValueError("Supply the complete, ordered flattened weights vector")
        flows = []
        for row in x.reshape(-1, len(self._names)):
            parameters, offset = {"lstm": {}, "head": {}}, 0
            for prefix, name, shape, size in self._layout:
                parameters[prefix][name] = row[offset:offset + size].view(shape)
                offset += size
            hidden, _ = functional_call(self.lstm, parameters["lstm"], (self._forcing,))
            logits = functional_call(self.head, parameters["head"], (hidden,))
            flows.append(nn.functional.softplus(logits[0, :, 0]) * self.output_scale)
        return torch.stack(flows)

    def predict(self):
        with torch.no_grad():
            flow = self.forward(self.tensor(self.get_vector_parameter("weights").values), self._names)[0]
        self._state = ModelState.PREDICTED
        return pd.DataFrame({"datetime": self._prepared_df.datetime,
                             self.output_column: flow.cpu().numpy()})

    def finalize(self):
        self._forcing = self._prepared_df = None
        self._state = ModelState.FINALIZED
