import numpy as np
import pandas as pd
import pytest
import torch

from sparsehydro.models.rdii import SWMMRTKModel, SWMMTorchRTKModel


@pytest.mark.parametrize("periods,months,expected", [
    ("annual", {}, ()),
    ("monthly", {}, ("jan", "jul")),
    (None, {}, ("non_growing", "growing")),
    ({"a": range(1, 7), "b": range(7, 13)},
     {"winter_month": 8, "summer_month": 2}, ("b", "a")),
    ({"a": range(1, 9), "b": range(9, 13)}, {}, ()),
    ("monthly", {"summer_month": 1}, ()),
])
def test_seasonal_constraints(periods, months, expected):
    model = SWMMTorchRTKModel(periods=periods, rules=None, pathways=("short", "long"), **months)
    model.initialize()
    seasonal = [n for n in model.inequality_constraint_names if n.startswith("seasonal_")]
    if not expected:
        assert seasonal == []
        return
    assert seasonal == ["seasonal_sum_R", "seasonal_short_Dmax", "seasonal_long_Dmax",
                        "seasonal_short_Drec", "seasonal_long_Drec"]
    assert model.validate()
    winter, summer = expected
    changes = {f"{winter}_short_R": 0.25, f"{summer}_long_R": 0.125,
               f"{winter}_short_Dmax": 0.25, f"{summer}_long_Drec": 0.5}
    for name, value in changes.items():
        model.get_scalar_parameter(name).value = value
    model.prepare(pd.DataFrame({"datetime": pd.date_range("2024", periods=2, freq="h"),
                                "rainfall_in": [0.0, 0.0]}))
    x = model.tensor([list(changes.values())]).requires_grad_()
    residuals = model.tensor_constraints(x, list(changes))
    np.testing.assert_allclose(residuals[0].detach(), model.inequality_constraints())
    np.testing.assert_allclose(residuals[0, -5:].detach(), [-0.0125, 0.02, 0, 0, -0.03])
    residuals[0, -5:].sum().backward()
    np.testing.assert_allclose(x.grad, [[-0.1, 0.1, 0.1, -0.1]])
    assert not model.validate()


@pytest.mark.parametrize("month", [0, 13, 1.0, "1", True])
def test_invalid_reference_month(month):
    with pytest.raises(ValueError, match="winter_month"):
        SWMMRTKModel(winter_month=month)


@pytest.mark.parametrize("periods", ["annual", "monthly"])
@pytest.mark.parametrize("units", ["imperial", "metric"])
@pytest.mark.parametrize("step,peak", [(900, 1.0), (307, 0.0419)])
def test_swmm_tensor_parity(periods, units, step, peak):
    cpu = SWMMRTKModel(periods=periods, units=units, rules=None)
    gpu = SWMMTorchRTKModel(periods=periods, units=units, rules=None)
    rng = np.random.default_rng(42)
    rain = rng.choice([0., 0., 0.02, 0.1], 120)
    data = pd.DataFrame({"datetime": pd.date_range("2024-01-31 22:00", periods=120, freq=f"{step}s"),
                         cpu._rainfall_col: rain * (25.4 if units == "metric" else 1)})
    for model in (cpu, gpu):
        model.initialize()
        for name in model.scalar_parameter_names:
            p = model.get_scalar_parameter(name)
            if name.endswith("short_T"):
                p.value = peak
            if name.startswith("feb_") and name.endswith("Dmax"):
                p.value *= 0.5
        model.prepare(data)
    np.testing.assert_allclose(gpu.predict().rdii_cfs, cpu.predict().rdii_cfs, rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_constraints_batch_gradients_and_lifecycle(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    model = SWMMTorchRTKModel(periods="annual", device=device)
    model.initialize()
    data = pd.DataFrame({"datetime": pd.date_range("2024", periods=100, freq="15min"),
                         "rainfall_in": np.tile([0.1, 0, 0, 0], 25)})
    model.prepare(data)
    names = model.scalar_parameter_names
    x = model.tensor([[model.read_flat_parameter(n) for n in names]] * 2).requires_grad_()
    residuals = model.tensor_constraints(x, names)
    np.testing.assert_array_equal(residuals[0].detach().cpu(), model.inequality_constraints())
    flow = model.forward(x, names)
    torch.testing.assert_close(flow[0], flow[1])
    (flow.sum() + residuals.sum()).backward()
    assert torch.isfinite(x.grad).all()
    assert x.grad[:, names.index("annual_short_R")].abs().min() > 0
    model.finalize()
    with pytest.raises(RuntimeError, match="prepare"):
        model.forward(x, names)


def test_dry_and_invalid_inputs():
    model = SWMMTorchRTKModel(periods="annual")
    model.initialize()
    model.prepare(pd.DataFrame({"datetime": pd.date_range("2024", periods=8, freq="15min"),
                                "rainfall_in": 0.}))
    assert not model.predict().rdii_cfs.any()
    with pytest.raises(RuntimeError, match="bounds"):
        model.forward(model.tensor([[float("nan")]]), ["annual_short_R"])


@pytest.mark.parametrize("periods", ["annual", "monthly"])
def test_cached_runoff_basis_and_registry_edits(periods):
    model = SWMMTorchRTKModel(periods=periods, shared=("T", "K"))
    model.initialize()
    data = pd.DataFrame({"datetime": pd.date_range("2024-01-31", periods=200, freq="15min"),
                         "rainfall_in": np.tile([0.07, 0., 0., 0.2], 50)})
    model.prepare(data)
    names = [n for n in model.scalar_parameter_names if n.endswith("_R")]
    rng = np.random.default_rng(21)
    x = model.tensor(rng.uniform(0.001, 0.1, (4, len(names)))).requires_grad_()
    for _ in range(2):
        actual = model.forward(x, names)
        p = model._parameters_for(x, names)
        torch.testing.assert_close(actual, model._forward_parameters(p), rtol=1e-10, atol=1e-10)
        actual.sum().backward()
        assert torch.isfinite(x.grad).all()
        model.get_scalar_parameter("global_short_T").value = 1.2
    model.prepare(data.assign(rainfall_in=0.))
    assert not model.forward(x, names).any()


def test_ensemble_constraints_and_adam():
    from sparsehydro.models import TorchEnsembleModel
    from sparsehydro.calibration import CalibrationProblem, AdamSolver, RMSE
    children = [SWMMTorchRTKModel(periods="annual") for _ in range(2)]
    model = TorchEnsembleModel(components=[(c, lambda df: df.rdii_cfs) for c in children],
                               output_name="rdii_cfs", normalize_weights=True)
    model.initialize()
    assert all(child in list(model.modules()) for child in children)
    for n in model.scalar_parameter_names:
        model.get_scalar_parameter(n).calibrate = n.endswith("_R")
    data = pd.DataFrame({"datetime": pd.date_range("2024", periods=100, freq="15min"),
                         "rainfall_in": np.tile([0.2, 0., 0., 0.], 25)})
    model.prepare(data)
    data["observed"] = model.predict().rdii_cfs * 1.2
    names = model.scalar_parameter_names
    x = model.tensor([[model.read_flat_parameter(n) for n in names]])
    np.testing.assert_allclose(model.forward(x, names)[0], model.predict().rdii_cfs, atol=1e-10)
    np.testing.assert_array_equal(model.tensor_constraints(x, names)[0], model.inequality_constraints())
    problem = CalibrationProblem(model, data=data, objectives=[RMSE()],
                                 column_map={"observed": "observed", "predicted": "rdii_cfs"})
    result = AdamSolver(starts=2, steps=5, initial_spread=0.01).solve(problem)
    assert np.isfinite(result.pareto_F).all()
    # Parent registry edits must propagate to child feasibility checks.
    parent_name = model._param_maps[0]["annual_medium_T"]
    model.get_scalar_parameter(parent_name).value = 5
    assert not model.validate()


@pytest.mark.parametrize("device,triangle,capture", [
    ("cpu", "integrated", False),
    ("cuda", "integrated", True),
    ("cuda", "midpoint", True),
])
def test_surrogate_training_keeps_exact_feasible_checkpoints(device, triangle, capture, monkeypatch):
    from sparsehydro.calibration import AdamSolver, CalibrationProblem, RMSE

    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    model = SWMMTorchRTKModel(periods="annual", device=device, training_triangle=triangle)
    model.initialize()
    name = "annual_short_T"
    for parameter in model.scalar_parameter_names:
        model.get_scalar_parameter(parameter).calibrate = parameter == name
    data = pd.DataFrame({"datetime": pd.date_range("2024", periods=80, freq="15min"),
                         "rainfall_in": np.tile([.2, 0., 0., 0.], 20)})
    model.prepare(data)
    candidate = model.tensor([[.89]]).requires_grad_()
    smooth = model.training_forward(candidate, [name])
    exact = model.forward(candidate, [name])
    assert not torch.allclose(smooth, exact)
    derivative, = torch.autograd.grad(smooth.square().sum(), candidate)
    assert derivative.isfinite().all() and derivative.abs().item() > 0
    data["observed"] = exact.detach().cpu().numpy()[0]
    problem = CalibrationProblem(model, data=data, objectives=[RMSE()],
                                 column_map={"observed": "observed", "predicted": "rdii_cfs"})
    forward = model.forward

    def feasible_forward(x, names):
        assert (model.tensor_constraints(x, names) <= 0).all()
        return forward(x, names)

    monkeypatch.setattr(model, "forward", feasible_forward)
    result = AdamSolver(starts=8, steps=8, initial_spread=2, record_frequency=2,
                        surrogate=True, capture=capture, penalty_weight=1e5,
                        constraint_scales=np.ones(problem.n_ieq_constr)).solve(problem)
    model.apply_flat_parameter(name, float(result.pareto_X[0, 0]))
    assert model.validate()
    assert result.pareto_F[0, 0] == pytest.approx(RMSE().evaluate(data.observed, model.predict().rdii_cfs))


def test_bucket_gradient_matches_finite_difference():
    model = SWMMTorchRTKModel(periods="annual")
    model.initialize()
    model.prepare(pd.DataFrame({"datetime": pd.date_range("2024", periods=20, freq="15min"),
                                "rainfall_in": np.tile([0.17, 0., 0., 0.08], 5)}))
    names = ["annual_short_Dmax", "annual_short_Drec"]
    x = model.tensor([[0.06, 0.12]]).requires_grad_()
    assert torch.autograd.gradcheck(lambda value: model.forward(value, names), (x,), atol=1e-5)


@pytest.mark.parametrize("model_class", [SWMMRTKModel, SWMMTorchRTKModel])
@pytest.mark.parametrize("rules", ["default", None])
def test_initial_abstraction_depth_policy(model_class, rules):
    model = model_class(rules=rules)
    model.initialize()
    assert model.periods == {"growing": (5, 6, 7, 8, 9),
                             "non_growing": (10, 11, 12, 1, 2, 3, 4)}
    for name in model.scalar_parameter_names:
        if name.endswith("_D0"):
            parameter = model.get_scalar_parameter(name)
            assert parameter.value == parameter.lower_bound == 0
            assert parameter.upper_bound == (0 if rules else 10)
            assert parameter.calibrate == (rules is None)
    model.get_scalar_parameter("non_growing_medium_D0").value = 0.3
    assert model.validate() == (rules is None)


def test_duration_caps_match_numpy_and_torch():
    model = SWMMTorchRTKModel(k_upper=(48, 47, 671), max_duration=(4, 12, 336))
    model.initialize()
    model.prepare(pd.DataFrame({"datetime": pd.date_range("2024", periods=2, freq="15min"),
                                "rainfall_in": [0.0, 0.0]}))
    name = "global_short_K"
    model.get_scalar_parameter(name).value = 4
    residuals = dict(zip(model.inequality_constraint_names, model.inequality_constraints()))
    assert residuals["growing_short_duration_max"] == residuals["non_growing_short_duration_max"] == 1
    assert not model.validate()
    np.testing.assert_allclose(model.tensor_constraints(model.tensor([[4.0]]), [name])[0].numpy(),
                               list(residuals.values()), atol=1e-14)


def test_cached_basis_applies_cutoff_after_mixing():
    models = [cls(periods="annual", rules=None) for cls in (SWMMRTKModel, SWMMTorchRTKModel)]
    data = pd.DataFrame({"datetime": pd.date_range("2024", periods=100, freq="15min"),
                         "rainfall_in": np.r_[0.0001, np.zeros(99)]})
    for model in models:
        model.initialize()
        for n in model.scalar_parameter_names:
            if n.endswith(("Dmax", "Drec", "D0")):
                model.get_scalar_parameter(n).value = 0
        model.prepare(data)
    names = [n for n in models[1].scalar_parameter_names if n.endswith("_R")]
    x = models[1].tensor([[models[1].read_flat_parameter(n) for n in names]])
    expected = models[0].predict().rdii_cfs.to_numpy()
    assert expected.max() > 0.0001
    np.testing.assert_allclose(models[1].forward(x, names)[0], expected, atol=1e-12)


def test_predict_matches_cpu_at_the_flow_cutoff():
    data = pd.DataFrame({"datetime": pd.date_range("2024", periods=100, freq="15min"),
                         "rainfall_in": np.r_[0.2, np.zeros(99)]})
    cpu = SWMMRTKModel(periods="annual", rules=None, area_acres=1)
    tensor = SWMMTorchRTKModel(periods="annual", rules=None, area_acres=1)
    for model in (cpu, tensor):
        model.initialize()
        model.prepare(data)
    crossing = 0.0001 / cpu.predict().rdii_cfs.iloc[2]
    for area in (np.nextafter(crossing, 0), crossing, np.nextafter(crossing, np.inf)):
        for model in (cpu, tensor):
            model.apply_flat_parameter("area_acres", float(area))
        np.testing.assert_allclose(tensor.predict().rdii_cfs, cpu.predict().rdii_cfs, atol=1e-12)


def test_random_candidates_have_independent_physics():
    cpu, model = SWMMRTKModel(periods="annual"), SWMMTorchRTKModel(periods="annual")
    data = pd.DataFrame({"datetime": pd.date_range("2024", periods=150, freq="15min"),
                         "rainfall_in": np.random.default_rng(22).choice([0, 0, 0.03, 0.4], 150)})
    for m in (cpu, model):
        m.initialize()
        m.prepare(data)
    names = model.scalar_parameter_names
    rng = np.random.default_rng(14)
    candidates = np.array([[rng.uniform(p.lower_bound, p.upper_bound)
                            for p in model._scalar_parameters.values()] for _ in range(6)])
    actual = model.forward(model.tensor(candidates), names).numpy()
    for candidate, flow in zip(candidates, actual):
        for name, value in zip(names, candidate):
            cpu.apply_flat_parameter(name, value)
        np.testing.assert_allclose(flow, cpu.predict().rdii_cfs, rtol=1e-10, atol=1e-8)


def test_ensemble_reuses_previous_torch_rtk():
    from sparsehydro.models import TorchEnsembleModel
    from sparsehydro.models.rdii import TorchRTKModel
    child = TorchRTKModel(device="cpu")
    model = TorchEnsembleModel(components=[(child, lambda df: df.rdii_cfs)], output_name="rdii_cfs")
    model.initialize()
    model.prepare(pd.DataFrame({"datetime": pd.date_range("2024", periods=30, freq="15min"),
                                "rainfall_in": 0.1, "temperature_c": 20.}))
    names = [model._param_maps[0]["R_1"]]
    x = model.tensor([[model.read_flat_parameter(names[0])]]).requires_grad_()
    actual = model.forward(x, names)
    np.testing.assert_allclose(actual[0].detach(), model.predict().rdii_cfs, atol=1e-10)
    actual.sum().backward()
    assert torch.isfinite(x.grad).all()
