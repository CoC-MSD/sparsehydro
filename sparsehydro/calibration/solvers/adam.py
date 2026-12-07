"""Bounded multi-start Adam for models exposing batched tensor forward passes."""

import numpy as np
import torch

from .base import ISolver
from ..result import CalibrationResult, GenerationRecord


class AdamSolver(ISolver):
    """Optimize independent starts together with RMSE, WeightedRMSE or MSE.

    Models implement forward(physical_parameters, names) -> [trial, time].
    Bounds use sigmoid coordinates (logarithmic for positive ranges spanning
    over two orders of magnitude); standard constraint penalties are retained.
    ``initial_spread`` perturbs the default bounded coordinates for local
    multi-starts. ``selection_mask`` selects checkpoints on disjoint held-out
    observations; only training observations contribute to gradients. Returned
    objective values always describe the selected point on the training mask.
    ``callback`` receives standard solver progress every ``record_frequency``
    updates and may request early stopping through ``stop_requested``.
    Dropout uses stochastic gradient passes and separate dropout-free checkpoint
    scoring, so reported calibration/validation errors exclude dropout noise.
    """

    def __init__(self, starts=32, steps=1000, lr=0.03, seed=42, capture=False,
                 initial_spread=None, selection_mask=None, callback=None, record_frequency=25,
                 max_grad_norm=None, surrogate=False, penalty_weight=1e6,
                 constraint_scales=None):
        """Initialize the configuration and runtime state.

        :param starts: Number of independent parameter candidates optimized together.
        :type starts: int
        :param steps: Maximum number of Adam updates.
        :type steps: int
        :param lr: Positive Adam learning rate.
        :type lr: float
        :param seed: Random seed for reproducible initialization.
        :type seed: int or None
        :param capture: Whether to capture Adam updates in a CUDA graph.
        :type capture: bool
        :param initial_spread: Optional standard deviation of local starts in bounded coordinates.
        :type initial_spread: float or None
        :param selection_mask: Optional held-out boolean mask or column name, disjoint from training.
        :type selection_mask: str or array-like or None
        :param callback: Optional callable receiving standard solver progress events.
        :type callback: Callable or None
        :param record_frequency: Optimizer iterations between history and progress records.
        :type record_frequency: int
        :param max_grad_norm: Optional positive gradient norm limit in optimizer coordinates.
        :type max_grad_norm: float or None
        :param surrogate: Train with model.training_forward and rank only exact,
            feasible checkpoints using model.forward.
        :type surrogate: bool
        :param penalty_weight: Positive weight for squared constraint violations
            in the training loss. Checkpoint acceptance is independent of it.
        :param constraint_scales: Optional positive scales in constraint order,
            used to normalize violations before squaring them.
        """
        self.settings = dict(starts=starts, steps=steps, lr=lr, seed=seed, capture=capture,
                             initial_spread=initial_spread, selection_mask=selection_mask,
                             callback=callback, record_frequency=record_frequency,
                             max_grad_norm=max_grad_norm, surrogate=surrogate,
                             penalty_weight=penalty_weight, constraint_scales=constraint_scales)

    def solve(self, problem, **kwargs):
        """Calibrate the model using the configured solver settings.

        :param problem: Prepared calibration problem with model, bounds and objectives.
        :type problem: CalibrationProblem
        :param kwargs: Overrides for the solver constructor settings.
        :type kwargs: dict
        :returns: Calibration history and the selected parameter and objective values.
        :rtype: CalibrationResult
        """
        settings = self.settings | kwargs
        starts, steps, lr, seed = (settings[n] for n in ("starts", "steps", "lr", "seed"))
        if starts < 1 or steps < 1 or lr <= 0:
            raise ValueError("starts, steps and lr must be positive")
        max_grad_norm = settings["max_grad_norm"]
        if max_grad_norm is not None and (not np.isfinite(max_grad_norm) or max_grad_norm <= 0):
            raise ValueError("max_grad_norm must be finite and positive")
        if settings["initial_spread"] is not None and settings["initial_spread"] < 0:
            raise ValueError("initial_spread must be nonnegative")
        frequency = settings["record_frequency"]
        if frequency < 1:
            raise ValueError("record_frequency must be positive")
        progress = self._progress_callback(settings["callback"], verbose=False) if settings["callback"] is not None else None
        if problem.objective_names not in (["rmse"], ["mse"], ["weighted_rmse"]):
            raise ValueError("AdamSolver supports a single RMSE, WeightedRMSE or MSE objective")
        model = problem._model
        penalty_weight = settings["penalty_weight"]
        if not np.isfinite(penalty_weight) or penalty_weight <= 0:
            raise ValueError("penalty_weight must be finite and positive")
        scales = settings["constraint_scales"]
        if scales is not None:
            scales = np.asarray(scales, dtype=float)
            if (scales.shape != (problem.n_ieq_constr,) or not np.isfinite(scales).all()
                    or (scales <= 0).any()):
                raise ValueError("constraint_scales must contain one positive finite value per constraint")
            scales = model.tensor(scales)
        surrogate = settings["surrogate"]
        if surrogate and not callable(getattr(model, "training_forward", None)):
            raise ValueError("surrogate requires model.training_forward")
        stochastic = any(isinstance(layer, torch.nn.Dropout) and layer.p > 0 for layer in model.modules())
        if stochastic:
            torch.manual_seed(seed)
        names = problem.param_names
        if not names:
            raise ValueError("AdamSolver requires at least one calibratable parameter")
        lower, upper = (model.tensor(v) for v in problem.bounds)
        logarithmic = (lower > 0) & (upper / lower.clamp_min(1e-30) > 100)
        lower = torch.where(logarithmic, lower.clamp_min(1e-30).log(), lower)
        upper = torch.where(logarithmic, upper.clamp_min(1e-30).log(), upper)
        generator = torch.Generator(device=model.device).manual_seed(seed)
        u = torch.rand((starts, len(names)), generator=generator, device=model.device,
                       dtype=model.dtype).clamp(0.001, 0.999)
        initial = model.tensor([model.read_flat_parameter(n) for n in names])
        initial = torch.where(logarithmic, initial.clamp_min(1e-30).log(), initial)
        eps = torch.finfo(model.dtype).eps
        u[0] = ((initial - lower) / (upper - lower).clamp_min(1e-30)).clamp(eps, 1 - eps)
        coordinates = torch.logit(u)
        if settings["initial_spread"] is not None:
            coordinates = coordinates[0] + settings["initial_spread"] * torch.randn(
                coordinates.shape, generator=generator, device=model.device, dtype=model.dtype)
            coordinates[0] = torch.logit(u[0])
        z = torch.nn.Parameter(coordinates)
        capture = settings["capture"]
        if capture and (model.device.type != "cuda" or steps < 4):
            raise ValueError("CUDA graph capture requires a CUDA model and at least four steps")
        optimizer = torch.optim.Adam([z], lr=lr, capturable=model.device.type == "cuda")
        mask = problem._objective_masks[0]
        mask = problem._mask if mask is None else mask
        mask = np.ones(len(problem._observed), bool) if mask is None else mask.copy()
        mask &= np.isfinite(problem._observed)
        sample_weights = getattr(problem._objectives[0], "weights", None)
        if sample_weights is not None:
            if sample_weights.shape != problem._observed.shape:
                raise ValueError("Weight shape must match observations")
            mask &= sample_weights > 0
        if not mask.any():
            raise ValueError("No finite observations selected")
        observed = model.tensor(problem._observed[mask])
        fit_weights = None if sample_weights is None else model.tensor(sample_weights[mask])
        if fit_weights is not None:
            fit_weights = fit_weights / fit_weights.sum()
        selection = settings["selection_mask"]
        if selection is not None:
            selection = model._prepared_df[selection] if isinstance(selection, str) else selection
            selection = np.asarray(selection, dtype=bool) & np.isfinite(problem._observed)
            if sample_weights is not None:
                selection &= sample_weights > 0
            if selection.shape != mask.shape or not selection.any() or (selection & mask).any():
                raise ValueError("selection_mask must select finite observations disjoint from training")
            selection_observed = model.tensor(problem._observed[selection])
            selection_weights = None if sample_weights is None else model.tensor(sample_weights[selection])
            if selection_weights is not None:
                selection_weights = selection_weights / selection_weights.sum()
            selection = torch.as_tensor(np.flatnonzero(selection), device=model.device)
        mask = torch.as_tensor(np.flatnonzero(mask), device=model.device)
        history = []
        best_f = model.tensor(float("inf"))
        best_selection = model.tensor(float("inf"))
        best_x = torch.zeros_like(lower)
        current_f, current_selection = best_f.clone(), best_selection.clone()

        def evaluate(exact=False):
            """Score all starts and retain the best checkpoint without detaching gradients.

            :returns: Objective value for each candidate.
            :rtype: torch.Tensor
            """
            x = lower + (upper - lower) * z.sigmoid()
            x = torch.where(logarithmic, torch.where(logarithmic, x, 0).exp(), x)
            training_surrogate = surrogate and not exact
            model.train(torch.is_grad_enabled() and (training_surrogate or not stochastic))
            screened = surrogate and exact and problem.n_ieq_constr
            if screened:
                constraints = model.tensor_constraints(x, names)
                feasible = ((constraints <= 0) & torch.isfinite(constraints)).all(1)
                indices = feasible.nonzero().flatten()
                if not indices.numel():
                    if progress is not None:
                        current_f.fill_(float("inf"))
                        current_selection.fill_(float("inf"))
                    return
                x = x.index_select(0, indices)
            with torch.set_grad_enabled(torch.is_grad_enabled() and (training_surrogate or not stochastic)):
                predict = model.training_forward if training_surrogate else model.forward
                prediction = predict(x, names)
            error = (prediction[:, mask] - observed).square()
            loss = error.mean(1) if fit_weights is None else (error * fit_weights).sum(1)
            criterion = loss
            if selection is not None and not training_surrogate:
                error = (prediction[:, selection] - selection_observed).square()
                criterion = error.mean(1) if selection_weights is None else (error * selection_weights).sum(1)
            if problem.objective_names != ["mse"]:
                loss = loss.clamp_min(torch.finfo(loss.dtype).tiny).sqrt()
                criterion = criterion.clamp_min(torch.finfo(loss.dtype).tiny).sqrt()
            constraints = model.tensor_constraints(x, names) if problem.n_ieq_constr and not screened else None
            if constraints is not None:
                violation = constraints.clamp_min(0)
                if scales is not None:
                    violation = violation / scales
                penalty = penalty_weight * violation.square().sum(1)
                loss = loss + penalty
            if training_surrogate:
                return loss
            if constraints is not None:
                criterion = criterion.masked_fill(
                    ((constraints > 0) | ~torch.isfinite(constraints)).any(1), float("inf"))
            with torch.no_grad():
                index = criterion.argmin()
                score = criterion.gather(0, index.reshape(1)).squeeze(0)
                candidate = x.index_select(0, index.reshape(1)).squeeze(0)
                improved = score < best_selection
                best_x.copy_(torch.where(improved, candidate, best_x))
                best_f.copy_(torch.where(improved, loss.gather(0, index.reshape(1)).squeeze(0), best_f))
                best_selection.copy_(torch.minimum(best_selection, score))
                if progress is not None:
                    current_f.copy_(loss.gather(0, index.reshape(1)).squeeze(0))
                    current_selection.copy_(score)
            if stochastic and torch.is_grad_enabled():
                # Optimize with dropout, but select and report deterministic errors.
                model.train()
                error = (model.forward(x, names)[:, mask] - observed).square()
                loss = error.mean(1) if fit_weights is None else (error * fit_weights).sum(1)
                if problem.objective_names != ["mse"]:
                    loss = loss.clamp_min(torch.finfo(loss.dtype).tiny).sqrt()
                if constraints is not None:
                    loss = loss + penalty
            return loss

        def update():
            """Apply one Adam update to the bounded parameter coordinates."""
            optimizer.zero_grad(set_to_none=True)
            evaluate().sum().backward()
            if max_grad_norm is not None:
                norm = z.grad.norm(dim=1, keepdim=True).clamp_min(torch.finfo(z.dtype).tiny)
                z.grad.mul_((max_grad_norm / norm).clamp_max(1))
            optimizer.step()

        start = 0
        if capture:
            if surrogate:
                with torch.no_grad():
                    evaluate(exact=True)
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(3):
                    update()
            torch.cuda.current_stream().wait_stream(stream)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                update()
            start = 3  # Capture records the update. The first replay executes it.
        completed = start
        for step in range(start, steps):
            if surrogate and step % frequency == 0:
                with torch.no_grad():
                    evaluate(exact=True)
            graph.replay() if capture else update()
            completed = step + 1
            if step % frequency == 0:
                history.append(GenerationRecord(step + 1, best_x.detach().cpu().numpy()[None].copy(),
                                                 np.array([[best_f.item()]]), 1))
                if progress is not None:
                    progress(dict(generation=completed, n_evals=completed * starts, n_pareto=1,
                                  pareto_F=history[-1].F, objective_names=problem.objective_names,
                                  minimize_flags=problem.minimize_flags, completed=completed, total=steps,
                                  selection_score=best_selection.item(),
                                  training_score=current_f.item(),
                                  validation_score=current_selection.item() if selection is not None else None,
                                  evaluated_updates=completed - 1))
                    if progress.stop_requested:
                        break
        if capture:
            # Free captured activations before allocating the final scoring pass.
            torch.cuda.synchronize(model.device)
            optimizer.zero_grad(set_to_none=True)
            del graph
            torch.cuda.empty_cache()
        with torch.no_grad():
            evaluate(exact=True)
        if progress is not None and not progress.stop_requested:
            progress(dict(generation=completed + 1, n_evals=(completed + 1) * starts, n_pareto=1,
                          pareto_F=np.array([[best_f.item()]]), objective_names=problem.objective_names,
                          minimize_flags=problem.minimize_flags, completed=completed, total=steps,
                          selection_score=best_selection.item(), training_score=current_f.item(),
                          validation_score=current_selection.item() if selection is not None else None,
                          evaluated_updates=completed))
        best_x, best_f = best_x.cpu().numpy(), best_f.item()
        if not np.isfinite(best_f):
            raise FloatingPointError("Adam found no finite feasible objective values")
        history.append(GenerationRecord(completed + 1, best_x[None], np.array([[best_f]]), 1))
        return CalibrationResult(history, best_x[None], np.array([[best_f]]), names,
                                 problem.objective_names, problem.minimize_flags,
                                 n_evaluations=(completed + 1) * starts)
