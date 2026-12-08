"""Batched Torch evaluation of the SWMM RTK equations and MSDGC policy."""

from warnings import warn

import numpy as np
import pandas as pd
import torch

from .swmm_rtk import SWMMRTKModel
from ..torch_model import ITorchModel
from ...enums import ModelState
from ...registry import registry


@registry.register
class SWMMTorchRTKModel(SWMMRTKModel, ITorchModel):
    """SWMMRTKModel with independent tensor trials and the same parameter registry.

    See :class:`SWMMRTKModel` for period examples and policy options. The same
    defaults share T/K across periods, fix D0 at zero, and limit secondary
    peak prominence.

    Abstraction uses an associative scan within each contiguous period,
    carrying used capacity across period boundaries. Flow uses SWMM midpoint
    kernels, with candidates batched by their exact processing timestep.
    Integer-second truncation has zero shape derivatives almost everywhere.
    ``straight_through=True`` explicitly opts into surrogate T/K gradients;
    forward values remain truncated. The fixed-grid training path supports
    CUDA graph capture after eager warm-up.
    """

    model_name = "swmm-rtk-torch"

    @staticmethod
    def preferred_device():
        """Choose a device for exact float64 SWMM simulations."""
        if torch.cuda.is_available():  # NVIDIA CUDA and AMD ROCm use this device name.
            return torch.device("cuda")
        if hasattr(torch, "xpu") and torch.xpu.is_available():
            device = torch.device("xpu")
            try:
                torch.fft.rfft(torch.zeros(8, dtype=torch.float64, device=device)).cpu()
            except (RuntimeError, NotImplementedError):
                warn("This Intel GPU cannot run the float64 FFT used by exact SWMM. Using CPU.",
                     stacklevel=2)
            else:
                return device
        elif torch.backends.mps.is_available():
            warn("Apple Metal does not support the float64 math used by exact SWMM. Using CPU.",
                 stacklevel=2)
        return torch.device("cpu")

    def __init__(self, *args, device="cpu", dtype=torch.float64,
                 straight_through=False, training_triangle="integrated", **kwargs):
        super().__init__(*args, **kwargs)
        self.device, self.dtype = torch.device(device), dtype
        if dtype not in (torch.float32, torch.float64):
            raise ValueError("Use float32 or float64")
        if training_triangle not in ("integrated", "midpoint"):
            raise ValueError("training_triangle must be integrated or midpoint")
        self.straight_through = straight_through
        self.training_triangle = training_triangle
        self._grids = {}
        self._snapshot = None
        self._basis = None

    def tensor(self, values):
        """Convert values to the configured device and precision."""
        return torch.as_tensor(values, device=self.device, dtype=self.dtype)

    def prepare(self, data, **kwargs):
        super().prepare(data, **kwargs)
        self._grids.clear()
        self._basis = self._snapshot = None
        self._grid(self._step)
        self._recovery_limits = self.tensor([self._recovery_days[self._pathways.index(path)]
                                             for path in self.pathways])
        self._duration_limits = None if self._duration_upper is None else self.tensor(self._duration_upper)

    def _grid(self, step):
        if step in self._grids:
            grid = self._grids.pop(step)
            self._grids[step] = grid
        else:
            if len(self._grids) >= 32:
                oldest = next(previous for previous in self._grids if previous != self._step)
                del self._grids[oldest]
            rain, ia, uh, counts = self._processing_grid(step)
            wet = np.flatnonzero(rain)
            # Integrate recovery separately for each calendar month.
            dry = np.stack([np.cumsum((rain == 0) & (ia == m)) for m in range(12)], 1)
            gaps = np.diff(np.vstack((np.zeros((1, 12)), dry[wet])), axis=0)
            ia = ia[wet]
            periods = np.asarray(self._month_period)[ia]
            cuts = np.r_[0, np.flatnonzero(periods[1:] != periods[:-1]) + 1, len(ia)]
            segments = tuple((start, stop, ia[start]) for start, stop in zip(cuts[:-1], cuts[1:])
                             if start < stop)
            cohorts = tuple((self._month_period.index(period),
                             self.tensor(np.isin(uh[wet], np.array(self.periods[period]) - 1)))
                            for period in dict.fromkeys(self._month_period[m] for m in np.unique(uh)))
            self._grids[step] = (len(rain), torch.as_tensor(wet, device=self.device),
                                 self.tensor(rain[wet]), self.tensor(gaps * step / 86400),
                                 self._prepared_df.datetime.iloc[0].month - 1, segments, cohorts,
                                 torch.as_tensor(counts[1:] - 1, device=self.device))
        return self._grids[step]

    def _parameters_for(self, x, names):
        if self._prepared_df is None:
            raise RuntimeError("Call prepare(data) before tensor evaluation")
        if not names or len(set(names)) != len(names) or set(names) - self._scalar_parameters.keys():
            raise ValueError("names must contain distinct registered parameter names")
        x = x.reshape(-1, len(names))
        snapshot = tuple((n, v.value, v.lower_bound, v.upper_bound) for n, v in self._scalar_parameters.items())
        if snapshot != self._snapshot:
            self._constants = {n: self.tensor(v.value) for n, v in self._scalar_parameters.items()}
            self._bounds = self.tensor([(v.lower_bound, v.upper_bound) for v in self._scalar_parameters.values()])
            duration = max(self._scalar_parameters[self._names[period, path, "T"]].upper_bound
                           * (1 + self._scalar_parameters[self._names[period, path, "K"]].upper_bound)
                           for period in self.periods for path in self.pathways)
            size = self._grid(self._step)[0]
            length = int(np.ceil(min(size, duration * 3600 / self._step)))
            self._training_edges = torch.arange(length + 1, device=self.device,
                                                 dtype=self.dtype) * self._step
            self._training_midpoints = self._training_edges[:-1] + self._step / 2
            self._training_fft = 1 << (size + length - 1).bit_length()
            self._snapshot, self._basis = snapshot, None
        p = {n: v.expand(len(x)) for n, v in self._constants.items()}
        p.update(zip(names, x.unbind(-1)))
        values = torch.stack(list(p.values()), -1)
        bounds = self._bounds
        torch._assert_async((torch.isfinite(values) & (values >= bounds[:, 0]) &
                             (values <= bounds[:, 1]) & (values >= 0)).all() & (p["area_acres"] > 0).all(),
                            "SWMM parameters must be finite and within registered bounds")
        return p

    def _period_values(self, p, period):
        return torch.stack([torch.stack([p[self._names[period, path, f]]
                                        for f in self._fields], -1)
                            for path in self.pathways], 1)

    def tensor_constraints(self, x, names):
        """MSDGC residuals in exactly the inherited registry order (g <= 0)."""
        p = self._parameters_for(x, names)
        residuals = []
        for period in self.periods:
            v = self._period_values(p, period)
            R, T, K, maximum, recovery, initial = v.unbind(-1)
            if not self.rules:
                residuals.append(R.sum(1, keepdim=True) - 1)
                if self._duration_limits is not None:
                    residuals.append(T * (1 + K) - self._duration_limits)
                continue
            base = T * (1 + K)
            left = torch.cat((R.sum(1, keepdim=True), T[:, :-1], K[:, :-1],
                              base[:, :-1], T[:, 1:]), 1)
            right = torch.cat((torch.ones_like(R[:, :1]), T[:, 1:], K[:, 1:],
                               base[:, 1:], T[:, :-1] * (1 + K[:, :-1] / 2)), 1)
            # nextafter has no backward; detach only its one-ULP strict margin.
            margin = torch.nextafter(left.detach(), torch.full_like(left, float("inf"))) - left.detach()
            residuals.append(left + margin - right)
            days = self._recovery_limits
            residuals.append(torch.stack((days[:, 0] * recovery - maximum,
                                          maximum - days[:, 1] * recovery, initial - maximum), -1).flatten(1))
            times = torch.cat((T, base), dim=-1).sort(dim=-1).values.unsqueeze(-1)
            heights = ((times / T[:, None]).minimum(
                (base[:, None] - times) / (base - T)[:, None]).clamp_min(0)
                * (2 * R / base)[:, None]).sum(dim=-1)
            left = heights.cummax(dim=-1).values
            right = heights.flip((-1,)).cummax(dim=-1).values.flip((-1,))
            maximum = heights.amax(dim=-1, keepdim=True)
            prominence = (left.minimum(right) - heights).amax(dim=-1, keepdim=True)
            residuals.append(prominence / torch.where(maximum > 0, maximum, 1)
                             - self.peak_tolerance)
            if self._duration_limits is not None:
                residuals.append(base - self._duration_limits)
        residuals.extend(self._seasonal_residuals(lambda period: self._period_values(p, period)))
        return torch.cat(residuals, 1)

    @staticmethod
    def _scan_excess(rain, dry, maximum, initial):
        """Compose f(u)=clip(u+a, lo, hi), in O(log wet_steps) tensor stages."""
        a = rain - dry
        lo = rain.expand_as(a).minimum(maximum)
        hi = maximum.expand_as(a)
        stride = 1
        while stride < a.shape[-1]:
            shift, lower, upper = a[..., stride:], lo[..., stride:], hi[..., stride:]
            lo = torch.cat((lo[..., :stride], (lo[..., :-stride] + shift).maximum(lower).minimum(upper)), -1)
            hi = torch.cat((hi[..., :stride], (hi[..., :-stride] + shift).maximum(lower).minimum(upper)), -1)
            a = torch.cat((a[..., :stride], a[..., :-stride] + shift), -1)
            stride *= 2
        post = (initial + a).maximum(lo).minimum(hi)
        before = (torch.cat((initial, post[..., :-1]), -1) - dry).clamp_min(0)
        return (rain - (maximum - before).clamp_min(0)).clamp_min(0), post[..., -1:]

    def _evaluate(self, values, area, peak, base, step, cutoff=True, integrated=False,
                  continuous=False):
        size, wet, depths, gaps, first_month, segments, cohorts, counts = self._grid(step)
        batch, _, paths, _ = values.shape
        initial = values[:, first_month, :, 5]
        recovery = values[..., 4].transpose(1, 2) @ gaps.T
        used, parts = initial[..., None], []
        for start, stop, month in segments:
            maximum = values[:, month, :, 3, None]
            dry = recovery[..., start:stop]
            storm = depths[start:stop]
            overhang = (used - maximum).clamp_min(0)
            cumulative = dry.cumsum(-1)
            blocked = cumulative < overhang
            effective = (cumulative - overhang).clamp_min(0).diff(
                dim=-1, prepend=torch.zeros_like(used))
            excess_segment, used = self._scan_excess(
                torch.where(blocked, 0, storm), effective, maximum, used.minimum(maximum))
            parts.append(torch.where(blocked, storm, excess_segment))
            used = used + (overhang - cumulative[..., -1:]).clamp_min(0)
        excess = torch.cat(parts, dim=-1) if parts else used[..., :0]
        # Each pathway's ring length is shared over months, but not trials.
        if integrated or continuous:
            edges, fft_n = self._training_edges, self._training_fft
            t = self._training_midpoints
        else:
            support = (base.max(1).values / step).floor().to(torch.long)
            length = min(size, int(support.max().item()))
            fft_n = 1 << (size + length - 1).bit_length()
            offsets = torch.arange(length, device=self.device)
            t = (offsets.to(self.dtype) + 0.5) * step
        spectrum = None
        for month, mask in cohorts:
            forcing = values.new_zeros((batch, paths, size)).index_copy(-1, wet, excess * mask)
            a, b = peak[:, month, :, None], base[:, month, :, None]
            if integrated:
                cdf = torch.where(edges <= a, edges.square() / (a * b),
                                  1 - (b - edges).clamp_min(0).square() / (b * (b - a)))
                kernel = cdf.diff(dim=-1) * (3600 / step)
            else:
                kernel = (t / a).minimum((b - t) / (b - a)).clamp_min(0) * 7200 / b
                if not continuous:
                    kernel = kernel * (offsets < support[..., None])
            kernel = kernel * values[:, month, :, 0, None]
            product = (torch.fft.rfft(forcing, n=fft_n) * torch.fft.rfft(kernel, n=fft_n)).sum(1)
            spectrum = product if spectrum is None else spectrum + product
        flow = torch.fft.irfft(spectrum, n=fft_n)[:, counts] * area[:, None] * self._conversion
        flow = torch.cat((flow[:, :1] * 0, flow), 1)
        return torch.where(flow < 0.0001, 0, flow) if cutoff else flow

    def forward(self, x, names):
        """Return [trial, time] CFS; each row has independent physical parameters."""
        flow = self._uncut_forward(x, names)
        return torch.where(flow < 0.0001, 0, flow)

    def _uncut_forward(self, x, names):
        p = self._parameters_for(x, names)
        runoff = list(dict.fromkeys(self._names[period, path, "R"]
                                    for period in self.periods for path in self.pathways))
        if set(names) <= {*runoff, "area_acres"}:
            # Fixed shapes/buckets are linear in R. Cache uncut unit responses;
            # applying ZERO_RDII before mixing would break mathematical parity.
            if self._basis is None:
                unit = {n: v.expand(len(runoff)) for n, v in self._constants.items()}
                unit.update(zip(runoff, torch.eye(len(runoff), device=self.device, dtype=self.dtype)))
                unit["area_acres"] = self.tensor(1).expand(len(runoff))
                with torch.no_grad():
                    self._basis = self._forward_parameters(unit, cutoff=False)
            return torch.stack([p[n] for n in runoff], 1) @ self._basis * p["area_acres"][:, None]
        return self._forward_parameters(p, cutoff=False)

    def training_forward(self, x, names):
        """Predict with continuous triangles on the fixed reporting grid.

        :param x: Batched physical parameters.
        :param names: Names of the parameter columns.
        :returns: Surrogate flow in CFS; use forward for exact SWMM scoring.
        """
        return self._forward_parameters(self._parameters_for(x, names), cutoff=False,
                                        training=True)

    def _forward_parameters(self, p, cutoff=True, training=False):
        periods = {period: self._period_values(p, period) for period in self.periods}
        values = torch.stack([periods[period] for period in self._month_period], 1)
        T, K = values[..., 1], values[..., 2]
        a, b = T * 3600, T * (1 + K) * 3600
        if training:
            return self._evaluate(values, p["area_acres"], a, b, self._step, cutoff,
                                  integrated=self.training_triangle == "integrated",
                                  continuous=self.training_triangle == "midpoint")
        peak, base = a.floor(), b.floor()
        if self.straight_through:
            peak, base = a + (peak - a).detach(), b + (base - b).detach()
        torch._assert_async(((peak >= 1) & (base > peak)).all(), "Triangle limbs must span whole seconds")
        steps = torch.minimum(peak.amin((1, 2)), (base - peak).amin((1, 2))).clamp_max(self._step)
        groups = {}
        for index, step in enumerate(steps.detach().cpu().tolist()):
            groups.setdefault(int(step), []).append(index)
        if len(groups) == 1:
            return self._evaluate(values, p["area_acres"], peak, base, next(iter(groups)), cutoff)
        flows = [self._evaluate(values[indices], p["area_acres"][indices], peak[indices],
                                base[indices], step, cutoff) for step, indices in groups.items()]
        order = np.argsort([index for indices in groups.values() for index in indices]).tolist()
        return torch.cat(flows)[order]

    def predict(self):
        names = self.scalar_parameter_names
        with torch.no_grad():
            values = self.tensor([self.read_flat_parameter(n) for n in names])
            flow = self._uncut_forward(values, names)[0].cpu().numpy()
        # FFT roundoff can move an exact ZERO_RDII crossing to the other side.
        tolerance = 64 * np.finfo(flow.dtype).eps * max(flow.max(), 0.0001)
        if np.any(np.abs(flow - 0.0001) <= tolerance):
            return super().predict()
        self._state = ModelState.PREDICTED
        return pd.DataFrame({"datetime": self._prepared_df.datetime,
                             "rdii_cfs": np.where(flow < 0.0001, 0, flow)})

    def finalize(self):
        super().finalize()
        self._grids.clear()
        self._basis, self._snapshot = None, None
        self._constants = {}
        self._bounds = None
        self._training_edges = self._training_midpoints = None
        self._recovery_limits = self._duration_limits = None
