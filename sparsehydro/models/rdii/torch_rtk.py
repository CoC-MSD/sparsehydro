"""Batched differentiable port of RTK.ipynb (constant recovery, no snow)."""

import numpy as np
import pandas as pd
import torch

from .model import RDIIModel
from .initial_abstraction import IAModel
from .rtk_triangle import RTKTriangle
from ..torch_model import ITorchModel
from ...enums import ModelState
from ...registry import registry


@registry.register
class TorchRTKModel(RDIIModel, ITorchModel):
    """Reuse RDII metadata/lifecycle; tensor rows are independent parameter trials.

    The notebook's fixed kT=0 permits exact dry-gap compression. An affine
    prefix scan replaces the serial soil-state loop; FFTs batch all trials.
    Snow and temperature-dependent recovery are deliberately rejected.
    Defaults use the notebook's fixed ``ia_kT=0`` configuration and CUDA.
    Pass ``device="cpu"`` for CPU execution. Use ``dtype=torch.float32`` for
    GPU throughput or the float64 default for numerical verification. Physical trial parameters
    enter through ``forward(x, names)``; the registry holds their metadata.
    """

    model_name = "rtk-torch"

    def __init__(self, ia_model=None, uh_components=None, units="imperial", *,
                 device="cuda", dtype=torch.float64):
        """Initialize the configuration and runtime state.

        :param ia_model: Initial-abstraction model; None uses constant recovery with kT=0.
        :type ia_model: IAModel or None
        :param uh_components: RTK triangular components; None uses the standard RDII components.
        :type uh_components: list[RTKTriangle] or None
        :param units: Unit system, imperial or metric.
        :type units: str
        :param device: Torch device used for tensor evaluation.
        :type device: str or torch.device
        :param dtype: Torch floating-point dtype used for tensor evaluation.
        :type dtype: torch.dtype
        """
        super().__init__(ia_model if ia_model is not None else IAModel(kT=0, units=units),
                         uh_components, units)
        self.device, self.dtype = torch.device(device), dtype

    def initialize(self):
        """Register model parameters and outputs and initialize lifecycle state."""
        super().initialize()
        for name in ["ia_kT", "ia_theta", "ia_T_ref", "ia_T_freeze"]:
            self.get_scalar_parameter(name).calibrate = False

    def prepare(self, data, **kwargs):
        """Validate forcing data and cache tensors for model evaluation.

        :param data: Forcing DataFrame containing datetime and required input columns.
        :type data: pandas.DataFrame
        :param kwargs: Keyword options forwarded to the underlying implementation.
        :type kwargs: dict
        """
        if type(self._ia_model) is not IAModel:
            raise ValueError("TorchRTKModel requires the original IAModel implementation")
        super().prepare(data, **kwargs)
        self._temperature_min = self._prepared_df.temperature_c.min()
        self._check_configuration()
        if not self.n_components or not all(type(uh) is RTKTriangle for uh in self._uh_components):
            raise ValueError("TorchRTKModel requires RTK triangles")
        df = self._prepared_df
        rain = df[self._rainfall_col].to_numpy()
        wet = np.flatnonzero(rain > 0)
        self._wet = torch.as_tensor(wet, device=self.device)
        self._rain = self.tensor(rain[wet])
        self._dry = self.tensor(np.diff(np.r_[-1, wet]) - 1) * self._dt_hours
        self._n = len(df)
        self._kernel_bounds = tuple((self.get_scalar_parameter(f"uh{i}_T").upper_bound,
                                     self.get_scalar_parameter(f"uh{i}_K").upper_bound)
                                    for i in range(1, self.n_components + 1))
        support = max(T * (1 + K) for T, K in self._kernel_bounds)
        self._kernel_n = min(self._n, int(np.ceil(support / self._dt_hours)) + 1)
        self._edges = self.tensor(np.arange(self._kernel_n + 1) * self._dt_hours)
        self._fft_n = 1 << (self._n + self._kernel_n - 2).bit_length()
        self._parameter_values = {n: p.value for n, p in self._scalar_parameters.items()}
        self._constant_parameters = {n: self.tensor(v) for n, v in self._parameter_values.items()}
        self._parameter_bounds = [(p.lower_bound, p.upper_bound) for p in self._scalar_parameters.values()]
        self._lower, self._upper = self.tensor(self._parameter_bounds).unbind(1)
        self._shape_names = {f"uh{i}_{name}" for i in range(1, self.n_components + 1) for name in ("T", "K")}
        self._fixed_kernel = None

    def _check_configuration(self):
        """Never silently apply the notebook equations to unsupported physics."""
        if self._ia_model._snow or self.get_scalar_parameter("ia_kT").value != 0:
            raise ValueError("TorchRTKModel requires snow=False and fixed ia_kT=0")
        if self.get_scalar_parameter("ia_kT").calibrate:
            raise ValueError("Fix ia_kT before preparing TorchRTKModel")
        if self.get_scalar_parameter("ia_T_freeze").calibrate:
            raise ValueError("Fix ia_T_freeze before preparing TorchRTKModel")
        if self._temperature_min < self.get_scalar_parameter("ia_T_freeze").value:
            raise ValueError("Frozen recovery is outside the notebook configuration")

    def _sync_tensor_parameters(self):
        """Synchronize registry edits with tensor caches and check support bounds."""
        if self._prepared_df is None:
            raise RuntimeError("Call prepare(data) before prediction or tensor evaluation")
        self._check_configuration()
        if any((self.get_scalar_parameter(f"uh{i}_T").upper_bound,
                self.get_scalar_parameter(f"uh{i}_K").upper_bound) != bounds
               for i, bounds in enumerate(self._kernel_bounds, 1)):
            raise ValueError("Triangle support bounds changed; call prepare(data) again")
        for i, (name, p) in enumerate(self._scalar_parameters.items()):
            bounds = p.lower_bound, p.upper_bound
            if bounds != self._parameter_bounds[i]:
                self._lower[i].fill_(bounds[0])
                self._upper[i].fill_(bounds[1])
                self._parameter_bounds[i] = bounds
            if p.value != self._parameter_values[name]:
                self._constant_parameters[name].fill_(p.value)
                self._parameter_values[name] = p.value
                if name in self._shape_names:
                    self._fixed_kernel = None

    def tensor(self, values):
        """Convert values to the configured Torch device and dtype.

        :param values: Values to convert or inspect.
        :type values: array-like
        :returns: Values on the configured device with the configured dtype.
        :rtype: torch.Tensor
        """
        return torch.as_tensor(values, device=self.device, dtype=self.dtype)

    def _triangle_kernels(self, T, K):
        """Integrate triangular responses over each reporting interval.

        :param T: Component times to peak in hours, shaped (trials, components, 1).
        :type T: torch.Tensor
        :param K: Component recession ratios, shaped (trials, components, 1).
        :type K: torch.Tensor
        :returns: Interval-mean unit responses shaped (trials, components, time).
        :rtype: torch.Tensor
        """
        base = T * (1 + K)
        t = self._edges[None, None, :].minimum(base)
        cdf = torch.where(t <= T, t.square() / (T * base),
                          1 - (base - t).square() / (base * T * K))
        return cdf.diff(dim=-1) / self._dt_hours

    def tensor_constraints(self, x, names):
        """Batched counterparts of RDIIModel.inequality_constraints().

        :param x: Physical parameter candidates in the order given by names.
        :type x: torch.Tensor
        :param names: Ordered names corresponding to the last parameter axis.
        :type names: Sequence[str]
        :returns: Inequality residuals shaped (trials, 2), feasible when nonpositive.
        :rtype: torch.Tensor
        """
        self._sync_tensor_parameters()
        p = {n: v.expand(len(x)) for n, v in self._constant_parameters.items()}
        p.update(zip(names, x.unbind(-1)))
        runoff = torch.stack([p[f"R_{i}"] for i in range(1, self.n_components + 1)], dim=1).sum(1)
        return torch.stack((runoff - 1,
                            p["ia_T_freeze"] - p["ia_T_ref"]), dim=1)

    def forward(self, x, names, return_excess=False):
        """Return [trial, time] flow, preserving gradients with respect to x.

        :param x: Physical parameter candidates in the order given by names.
        :type x: torch.Tensor
        :param names: Ordered names corresponding to the last parameter axis.
        :type names: Sequence[str]
        :param return_excess: Whether to also return excess rainfall in input depth units.
        :type return_excess: bool
        :returns: Flow shaped (trials, time); optionally paired with excess rainfall.
        :rtype: torch.Tensor or tuple[torch.Tensor, torch.Tensor]
        """
        self._sync_tensor_parameters()
        if {"ia_kT", "ia_T_freeze"}.intersection(names):
            raise ValueError("ia_kT and ia_T_freeze are fixed configuration, not tensor inputs")
        if not names or len(set(names)) != len(names) or set(names) - self._constant_parameters.keys():
            raise ValueError("names must contain distinct registered parameter names")
        x = x.reshape(-1, len(names))
        params = {n: v.expand(len(x)) for n, v in self._constant_parameters.items()}
        params.update(zip(names, x.unbind(-1)))
        values = torch.stack(list(params.values()), dim=1)
        # Device-side assertion also works during CUDA graph capture/replay.
        torch._assert_async((torch.isfinite(values) & (values >= self._lower) & (values <= self._upper)).all(),
                            "RTK parameters must be finite and within registered bounds")
        torch._assert_async((params["ia_k_dep"] > 0).all() &
                            torch.stack([params[n] > 0 for n in self._shape_names]).all(),
                            "ia_k_dep, T and K must be positive")
        if not len(self._wet):
            zero = x.sum(1, keepdim=True) * x.new_zeros((len(x), self._n))
            return (zero, zero) if return_excess else zero
        p = {n: v[:, None] for n, v in params.items()}
        imax, kd = p["ia_max"], p["ia_k_dep"]
        dry = torch.exp(-p["ia_k0"] * self._dry)
        decay = torch.exp(-kd * self._rain)
        a, b = dry * decay, imax * (1 - dry) * decay
        stride = 1
        while stride < len(self._wet):
            a, b = (torch.cat((a[:, :stride], a[:, stride:] * a[:, :-stride]), 1),
                    torch.cat((b[:, :stride], b[:, stride:] + a[:, stride:] * b[:, :-stride]), 1))
            stride *= 2
        post = a * imax + b
        before = imax - (imax - torch.cat((imax, post[:, :-1]), 1)) * dry
        threshold = torch.log((kd * before).clamp_min(1)) / kd
        start = threshold.minimum(self._rain)
        excess = ((self._rain - start) - before *
                  (torch.exp(-kd * start) - decay)).clamp_min(0)
        forcing = x.new_zeros((len(x), self._n))
        forcing[:, self._wet] = excess
        R, T, K = (torch.stack([p[name.format(i)] for i in range(1, self.n_components + 1)], dim=1)
                   for name in ("R_{}", "uh{}_T", "uh{}_K"))
        if self._shape_names.intersection(names):
            kernel = (R * self._triangle_kernels(T, K)).sum(1)
        else:
            if self._fixed_kernel is None:
                self._fixed_kernel = self._triangle_kernels(T[:1], K[:1])[0].detach()
            kernel = R.squeeze(-1) @ self._fixed_kernel.to(R)
        flow = torch.fft.irfft(torch.fft.rfft(forcing, n=self._fft_n) *
                               torch.fft.rfft(kernel, n=self._fft_n), n=self._fft_n)
        flow = flow[:, :self._n].clamp_min(0) * p["area_acres"] * self._depth_to_cfs
        return (flow, forcing) if return_excess else flow

    def predict(self):
        """Predict flow from the current registered parameter values.

        :returns: Timestamped flow predictions and model-specific output fields.
        :rtype: pandas.DataFrame
        """
        names = [n for n in self.scalar_parameter_names if n not in {"ia_kT", "ia_T_freeze"}]
        with torch.no_grad():
            flow, excess = self.forward(self.tensor([self.get_scalar_parameter(n).value for n in names]),
                                        names, return_excess=True)
        flow, excess = flow[0].cpu().numpy(), excess[0].cpu().numpy()
        self._state = ModelState.PREDICTED
        area = self.get_scalar_parameter("area_acres").value
        return pd.DataFrame({"datetime": self._prepared_df.datetime, "rdii_cfs": flow,
                             self._depth_col: flow / (area * self._depth_to_cfs) * self._dt_hours,
                             self._excess_col: excess})

    def finalize(self):
        """Release prepared data and tensor caches and finalize the model."""
        super().finalize()
        for name in ["_wet", "_rain", "_dry", "_edges", "_constant_parameters", "_fixed_kernel", "_lower", "_upper"]:
            setattr(self, name, None)
