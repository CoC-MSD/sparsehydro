"""Causal rainfall-to-flow LSTM using the standard model/calibration lifecycle."""

from collections.abc import Mapping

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
    """Configurable causal recurrent/dense layers and a nonnegative flow head.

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
                 device="cpu", dtype=torch.float32, bptt_steps=0, layers=None, dropout=None):
        """Initialize the configuration and runtime state.

        :param hidden_size: Number of recurrent hidden units.
        :type hidden_size: int
        :param features: Ordered forcing column names; observed flow is not an input.
        :type features: tuple[str, ...]
        :param input_scale: Positive divisor applied to forcing features, fixed from training data.
        :type input_scale: float
        :param output_scale: Positive multiplier applied to predicted flow.
        :type output_scale: float
        :param output_column: Name of the predicted flow column.
        :type output_column: str
        :param seed: Random seed for reproducible initialization.
        :type seed: int or None
        :param device: Torch device used for tensor evaluation.
        :type device: str or torch.device
        :param dtype: Torch floating-point dtype used for tensor evaluation.
        :type dtype: torch.dtype
        :param bptt_steps: Gradient window length; zero backpropagates through the full record.
            Recurrent state remains continuous across windows.
        :type bptt_steps: int
        :param layers: Ordered single-entry dictionaries, e.g.
            ``[{"LSTM": 24}, {"Dense": 16}, {"Dense": 8}]``. A single mapping
            is also accepted. A scalar dense output is appended automatically.
            Omit to retain the original ``hidden_size`` architecture.
        :param dropout: Hidden-layer dropout probability, used only in training.
            Defaults to 0.1 for explicit layers and zero for the legacy model.
        """
        super().__init__()
        if hidden_size < 1 or not features or input_scale <= 0 or output_scale <= 0:
            raise ValueError("hidden_size, feature count and scales must be positive")
        if not isinstance(bptt_steps, int) or bptt_steps < 0:
            raise ValueError("bptt_steps must be a nonnegative integer")
        specification = [{"LSTM": hidden_size}] if layers is None else layers
        if isinstance(specification, Mapping):
            specification = [{key: value} for key, value in specification.items()]
        if not isinstance(specification, (list, tuple)):
            raise ValueError("layers must be a mapping or a list of single-entry mappings")
        architecture = []
        for entry in specification:
            if not isinstance(entry, Mapping) or len(entry) != 1:
                raise ValueError("layers must contain single-entry LSTM or Dense mappings")
            kind, size = next(iter(entry.items()))
            if str(kind).lower() not in {"lstm", "dense"} or isinstance(size, bool) or not isinstance(size, int) or size < 1:
                raise ValueError("Each LSTM or Dense size must be a positive integer")
            architecture.append((str(kind).lower(), size))
        if not any(kind == "lstm" for kind, _ in architecture):
            raise ValueError("layers must include at least one LSTM")
        dropout = (0.0 if layers is None else 0.1) if dropout is None else dropout
        if not np.isfinite(dropout) or not 0 <= dropout < 1:
            raise ValueError("dropout must be in [0, 1)")
        if architecture[-1] == ("dense", 1):
            architecture.pop()  # An explicit scalar output is the automatic flow head.
        self.layers = tuple(architecture)
        self.dropout = nn.Dropout(dropout)
        self.bptt_steps = bptt_steps
        self.device, self.dtype = torch.device(device), dtype
        self.features, self.input_scale = tuple(features), input_scale
        self.output_scale, self.output_column = output_scale, output_column
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            self.network = nn.ModuleList()
            width = len(features)
            for kind, size in self.layers:
                layer = nn.LSTM(width, size, batch_first=True) if kind == "lstm" else nn.Linear(width, size)
                self.network.append(layer)
                width = size
            self.head = nn.Linear(width, 1)
            with torch.no_grad():
                for layer in self.network:
                    if isinstance(layer, nn.LSTM):
                        layer.bias_ih_l0[layer.hidden_size:2 * layer.hidden_size].fill_(3)
                self.head.bias.fill_(-2)
        self.to(device=self.device, dtype=self.dtype)
        self._forcing = self._prepared_df = None

    @property
    def lstm(self):
        """First recurrent layer, retained for compatibility with existing examples."""
        return next(layer for layer in self.network if isinstance(layer, nn.LSTM))

    def tensor(self, values):
        """Convert values to the configured Torch device and dtype.

        :param values: Values to convert or inspect.
        :type values: array-like
        :returns: Values on the configured device with the configured dtype.
        :rtype: torch.Tensor
        """
        return torch.as_tensor(values, device=self.device, dtype=self.dtype)

    def initialize(self):
        """Register model parameters and outputs and initialize lifecycle state."""
        self._layout = [(prefix, name, p.shape, p.numel())
                        for prefix, module in enumerate([*self.network, self.head])
                        for name, p in module.named_parameters()]
        weights = torch.cat([p.detach().flatten() for module in [*self.network, self.head]
                             for p in module.parameters()]).cpu().numpy()
        self.register_vector_parameter(VectorParameter("weights", weights, -5, 5,
            description="Flattened recurrent and flow-head weights"))
        self._names = tuple(f"weights[{i}]" for i in range(len(weights)))
        self.register_output_field(FieldRecord("datetime"))
        self.register_output_field(FieldRecord(self.output_column, calibratable=True))
        self._state = ModelState.INITIALIZED

    def validate(self):
        """Validate registered parameters and update the lifecycle state.

        :returns: Whether registered parameters are valid.
        :rtype: bool
        """
        valid = bool(self._vector_parameters) and self.parameters_valid()
        if valid:
            self._state = ModelState.VALIDATED
        return valid

    def prepare(self, data, **kwargs):
        """Validate forcing data and cache tensors for model evaluation.

        :param data: Forcing DataFrame containing datetime and required input columns.
        :type data: pandas.DataFrame
        :param kwargs: Additional lifecycle options (unused).
        :type kwargs: dict
        """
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
        """Evaluate differentiable flow for independent physical parameter candidates.

        :param x: Physical parameter candidates in the order given by names.
        :type x: torch.Tensor
        :param names: Ordered names corresponding to the last parameter axis.
        :type names: Sequence[str]
        :returns: Flow shaped (trials, time); optionally paired with excess rainfall.
        :rtype: torch.Tensor or tuple[torch.Tensor, torch.Tensor]
        """
        if self._forcing is None:
            raise RuntimeError("Call prepare(data) before tensor evaluation")
        if tuple(names) != self._names or x.numel() % len(self._names):
            raise ValueError("Supply the complete, ordered flattened weights vector")
        flows = []
        for row in x.reshape(-1, len(self._names)):
            parameters, offset = [{} for _ in range(len(self.network) + 1)], 0
            for prefix, name, shape, size in self._layout:
                parameters[prefix][name] = row[offset:offset + size].view(shape)
                offset += size
            hidden = self._forcing
            for index, layer in enumerate(self.network):
                if isinstance(layer, nn.LSTM):
                    chunks, state = [], None
                    for forcing in hidden.split(self.bptt_steps or hidden.shape[1], dim=1):
                        output, state = functional_call(layer, parameters[index], (forcing, state))
                        chunks.append(output)
                        state = tuple(value.detach() for value in state)
                    hidden = torch.cat(chunks, dim=1)
                else:
                    hidden = nn.functional.silu(functional_call(layer, parameters[index], (hidden,)))
                hidden = self.dropout(hidden)
            logits = functional_call(self.head, parameters[-1], (hidden,))
            flows.append(nn.functional.softplus(logits[0, :, 0]) * self.output_scale)
        return torch.stack(flows)

    def predict(self):
        """Predict flow from the current registered parameter values.

        :returns: Timestamped flow predictions and model-specific output fields.
        :rtype: pandas.DataFrame
        """
        training = self.training
        try:
            self.eval()
            with torch.no_grad():
                flow = self.forward(self.tensor(self.get_vector_parameter("weights").values), self._names)[0]
        finally:
            self.train(training)
        self._state = ModelState.PREDICTED
        return pd.DataFrame({"datetime": self._prepared_df.datetime,
                             self.output_column: flow.cpu().numpy()})

    def finalize(self):
        """Release prepared data and tensor caches and finalize the model."""
        self._forcing = self._prepared_df = None
        self._state = ModelState.FINALIZED
