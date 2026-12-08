"""Smooth Torch calibration followed by exact SWMM population search."""

from copy import copy

import numpy as np
import torch

from .adam import AdamSolver
from ..result import CalibrationResult, GenerationRecord
from ...models.rdii.swmm_rtk import SWMMRTKModel
from ...models.rdii.swmm_torch_rtk import SWMMTorchRTKModel


class SWMMTorchSolver(AdamSolver):
    """Fit with smooth triangles, then search using exact SWMM flow.

    Set exact=False to use the inherited surrogate calibration on its own.
    initial and short_peak_seconds are optional physical search starting points.
    """

    def __init__(self, *, exact=True, initial=None, short_peak_seconds=None,
                 batch_size=384, rounds=12, **kwargs):
        super().__init__(**({"surrogate": True, "starts": 4, "steps": 8,
                             "initial_spread": .04} | kwargs))
        self.refinement = dict(exact=exact, initial=initial, short_peak_seconds=short_peak_seconds,
                               batch_size=batch_size, rounds=rounds)

    def solve(self, problem, **kwargs):
        options = {name: kwargs.pop(name, default) for name, default in self.refinement.items()}
        if not options.pop("exact"):
            return super().solve(problem, **kwargs)
        model = problem._model
        if not isinstance(model, SWMMTorchRTKModel) or model.dtype != torch.float64:
            raise ValueError("Exact refinement requires a float64 SWMMTorchRTKModel")
        if problem.objective_names != ["rmse"]:
            raise ValueError("Exact refinement requires a single RMSE objective")
        if problem._column_map.get("predicted", "rdii_cfs") != "rdii_cfs":
            raise ValueError("Exact refinement scores the rdii_cfs output")
        if kwargs.get("selection_mask", self.settings["selection_mask"]) is not None:
            raise ValueError("Exact refinement selects candidates on the calibration mask")
        try:
            result = super().solve(problem, **kwargs)
        except FloatingPointError:
            result = None
        return self._refine(problem, result, kwargs.get("seed", self.settings["seed"]), **options)

    @staticmethod
    def _refine(problem, result, seed, initial, short_peak_seconds, batch_size, rounds):
        model = problem._model
        names = problem.param_names
        lo, hi = problem.bounds
        if batch_size < 4 or rounds < 1:
            raise ValueError("Use at least four candidates and one refinement round")
        reference = copy(model)
        reference._scalar_parameters = {name: copy(p) for name, p in model._scalar_parameters.items()}
        mask = problem._objective_masks[0]
        mask = problem._mask if mask is None else mask
        mask = np.isfinite(problem._observed) & (True if mask is None else mask)
        target = model.tensor(problem._observed[mask])
        indices = torch.as_tensor(np.flatnonzero(mask), device=model.device)
        if not len(indices):
            raise ValueError("No finite observations selected")
        defaults = np.array([model.read_flat_parameter(name) for name in names])
        initial = initial or {}
        if set(initial) - set(names):
            raise ValueError("Initial values must name calibratable parameters")
        starting_point = defaults if result is None or initial else result.pareto_X[0]
        center = np.array([initial.get(name, value) for name, value in zip(names, starting_point)])
        if not np.isfinite(center).all() or not ((center >= lo) & (center <= hi)).all():
            raise ValueError("Initial parameters must be finite and within bounds")
        rng = np.random.default_rng(seed)
        best_x, best_score = defaults.copy(), np.inf
        evaluations = result.n_evaluations if result is not None else 0
        history = []
        columns = {name: index for index, name in enumerate(names)}
        first = next(iter(model.periods))
        shape = [[columns.get(model._names[first, path, f]) for path in model.pathways] for f in ("T", "K")]
        grouped = (len(model.pathways) == 3 and {"T", "K"} <= set(model.shared)
                   and None not in shape[0] + shape[1] and model._duration_upper is not None)
        if short_peak_seconds is not None and not grouped:
            raise ValueError("Short peak ranges require three shared, adjustable triangle shapes and duration limits")
        steps = [None] if short_peak_seconds is None else list(short_peak_seconds)
        if not steps or any(not np.isfinite(step) or step < 1 for step in steps if step is not None):
            raise ValueError("Supply positive processing steps")

        def repair(x, step):
            x = x.clip(lo, hi)
            if step is not None:
                t, k = shape
                cap = model._duration_upper
                x[:, t[0]] = np.clip((step + .25) / 3600, lo[t[0]], hi[t[0]])
                short = x[:, t[0]]
                x[:, k[0]] = np.clip(x[:, k[0]], np.maximum(lo[k[0]], 2 * (lo[t[1]] / short - 1) + .003),
                                     np.minimum(hi[k[0]], cap[0] / short - 1))
                for j, margin in ((1, .0001), (2, .001)):
                    lower = np.maximum(lo[t[j]], x[:, t[j-1]] + margin)
                    upper = x[:, t[j-1]] * (1 + x[:, k[j-1]] / 2) - margin
                    x[:, t[j]] = np.clip(x[:, t[j]], lower, np.maximum(lower + margin * .01, upper))
                    x[:, k[j]] = np.clip(x[:, k[j]], x[:, k[j-1]] + .001,
                                         np.minimum(hi[k[j]], cap[j] / x[:, t[j]] - 1))
            if not model._seasonal_periods:
                return x.clip(lo, hi)
            winter, summer = model._seasonal_periods
            def column(period, path, field):
                return columns.get(model._names[period, path, field])
            for path in model.pathways:
                cold, warm = (column(period, path, "Dmax") for period in (winter, summer))
                cold_rate, warm_rate = (column(period, path, "Drec") for period in (winter, summer))
                if None in (cold, warm, cold_rate, warm_rate):
                    continue
                x[:, warm] = np.maximum(x[:, warm], x[:, cold])
                if model.rules:
                    low, high = model._recovery_days[model._pathways.index(path)]
                    for depth, rate in ((cold, cold_rate), (warm, warm_rate)):
                        x[:, rate] = np.clip(x[:, rate], np.maximum(lo[rate], x[:, depth] / high),
                                              np.minimum(hi[rate], x[:, depth] / low))
                x[:, warm_rate] = np.maximum(x[:, warm_rate], x[:, cold_rate])
            cold, warm = ([column(period, path, "R") for path in model.pathways] for period in (winter, summer))
            if None not in cold + warm and len(set(cold + warm)) == len(cold + warm):
                for ids in (warm, cold):
                    x[:, ids] *= np.minimum(1, .999 / x[:, ids].sum(1).clip(.001))[:, None]
                x[:, warm] *= np.minimum(1, x[:, cold].sum(1) / x[:, warm].sum(1).clip(.001))[:, None]
            return x.clip(lo, hi)

        def accept(x):
            nonlocal best_x, best_score
            for name, value in zip(names, x):
                reference.apply_flat_parameter(name, float(value))
            if reference.validate():
                try:
                    predicted = problem._result_extractor(SWMMRTKModel.predict(reference))
                except ValueError:
                    return
                score = problem._objectives[0].compute(problem._observed, predicted, mask=mask)
                if score < best_score:
                    best_x, best_score = x.copy(), score

        @torch.no_grad()
        def scores(x):
            nonlocal evaluations
            values = model.tensor(x)
            valid = (model.tensor_constraints(values, names) <= 0).all(1)
            # With very wide bounds a triangle limb can truncate to zero seconds.
            parameters = model._parameters_for(values, names)
            for period in model.periods:
                physical = model._period_values(parameters, period)
                t, k = physical[..., 1], physical[..., 2]
                peak = (3600 * t).floor()
                valid &= ((peak >= 1) & ((t * (1 + k) * 3600).floor() > peak)).all(1)
            loss = np.full(len(x), np.inf)
            for group in valid.nonzero().flatten().split(max(1, batch_size // 2)):
                if group.numel():
                    predicted = model.forward(values[group], names)[:, indices]
                    loss[group.cpu().numpy()] = (predicted - target).square().mean(1).cpu().numpy()
                    evaluations += group.numel()
            return loss

        accept(defaults)
        if result is not None:
            candidate = result.pareto_X[0]
            accept(candidate)
            if initial:
                local_rng = np.random.default_rng(seed)
                local = candidate + local_rng.normal(0, .02, (24, len(names))) * np.maximum(abs(candidate), .03)
                local = repair(local, None)
                loss = scores(local)
                index = loss.argmin()
                if loss[index] < best_score**2:
                    accept(local[index])
        populations = []
        for step in steps:
            start = center.copy()
            if step is not None:
                start[shape[0][0]] = step / 3600
                start[shape[1][0]] = max(start[shape[1][0]], 2 * (1.08 * lo[shape[0][1]] / (step / 3600) - 1) + .05)
            x = np.repeat(start[None, :], batch_size, axis=0)
            x[1:] *= np.exp(rng.normal(0, .29, x[1:].shape))
            x[1:] += rng.normal(0, .012, x[1:].shape)
            x = repair(x, step)
            loss = scores(x)
            ids = loss.argsort()[:24]
            populations.append((x[ids], loss[ids]))
            if loss[ids[0]] < best_score**2:
                accept(x[ids[0]])
        for generation in range(1, rounds + 1):
            for j in np.argsort([loss[0] for _, loss in populations]):
                x, loss = populations[j]
                a, b, c = x[rng.integers(len(x), size=(3, batch_size))]
                child = a + (b - c) * rng.uniform(.4, 1.2, (batch_size, 1))
                mutation = rng.random(child.shape) < .3
                child *= np.exp(mutation * rng.normal(0, .12, child.shape))
                child += mutation * rng.normal(0, .002, child.shape)
                child = repair(child, steps[j])
                losses = np.r_[loss, scores(child)]
                combined = np.concatenate((x, child))
                ids = losses.argsort()[:24]
                populations[j] = combined[ids], losses[ids]
                if losses[ids[0]] < best_score**2:
                    accept(combined[ids[0]])
            history.append(GenerationRecord(generation, best_x[None].copy(), np.array([[best_score]]), 1))
        if not np.isfinite(best_score):
            raise FloatingPointError("SWMM refinement found no feasible fit")
        return CalibrationResult(history, best_x[None], np.array([[best_score]]), names,
                                 problem.objective_names, problem.minimize_flags, n_evaluations=evaluations)
