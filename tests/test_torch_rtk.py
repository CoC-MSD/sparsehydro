"""Physics parity and autograd checks for the notebook RTK port."""

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")
from sparsehydro.models.rdii import RDIIModel, IAModel
from sparsehydro.models.rdii.torch_rtk import TorchRTKModel


def models(rain, units="imperial", dt=0.25, components=3, device="cpu"):
    """Prepare reference and tensor RTK models with identical forcing and physics.

    :param rain: Test configuration for this case.
    :type rain: array-like
    :param units: Unit system, imperial or metric.
    :type units: str
    :param dt: Test configuration for this case.
    :type dt: float
    :param components: Test configuration for this case.
    :type components: int
    :param device: Torch device used for tensor evaluation.
    :type device: str or torch.device
    """
    from sparsehydro.models.rdii import RTKTriangle

    data = pd.DataFrame({"datetime": pd.date_range("2020", periods=len(rain), freq=pd.Timedelta(hours=dt)),
                         "rainfall_in" if units == "imperial" else "rainfall_mm": rain})
    result = []
    for cls in [RDIIModel, TorchRTKModel]:
        kwargs = dict(device=device) if cls is TorchRTKModel else {}
        m = cls(ia_model=IAModel(kT=0, units=units), units=units,
                uh_components=[RTKTriangle(T=0.137 + i * 1.37, K=1.001 + i) for i in range(components)],
                **kwargs)
        m.initialize()
        m.get_scalar_parameter("ia_kT").calibrate = False
        m.get_scalar_parameter("ia_T_freeze").calibrate = False
        m.prepare(data)
        result.append(m)
    return result


@pytest.mark.parametrize("rain", [np.zeros(32), np.full(32, 0.02),
    np.random.default_rng(42).choice([0, 0.01, 0.2], 128)])
def test_parity(rain):
    """Verify parity.

    :param rain: Test configuration for this case.
    :type rain: array-like
    """
    reference, tensor = models(rain)
    expected, actual = reference.predict(), tensor.predict()
    assert list(actual.columns) == list(expected.columns)
    np.testing.assert_allclose(actual.iloc[:, 1:], expected.iloc[:, 1:], rtol=1e-10, atol=1e-12)


def test_gradients_and_batch_independence():
    """Verify gradients and batch independence."""
    _, m = models([0, 0.02, 0.1, 0, 0, 0.05] * 8)
    m.apply_flat_parameter("uh1_K", 1.5)  # Keep finite differences inside the bounds.
    names = ["ia_max", "ia_k0", "ia_k_dep", "uh1_T", "uh1_K", "R_1"]
    x = m.tensor([[m.get_scalar_parameter(n).value for n in names]]).requires_grad_()
    assert torch.autograd.gradcheck(lambda v: m.forward(v, names), (x,), atol=1e-5)
    np.testing.assert_allclose(m.forward(x.expand(3, -1), names).detach(),
                               m.forward(x, names).detach().expand(3, -1))
    np.testing.assert_allclose(m.tensor_constraints(x, names).detach()[0], m.inequality_constraints())


def test_reject_unsupported_recovery():
    """Verify reject unsupported recovery."""
    m = TorchRTKModel(ia_model=IAModel(kT=0.1))
    m.initialize()
    with pytest.raises(ValueError, match="ia_kT"):
        m.prepare(pd.DataFrame({"datetime": pd.date_range("2020", periods=2, freq="h"),
                                "rainfall_in": [0, 1]}))


def test_adam_recovers_known_runoff_with_mask():
    """Verify adam recovers known runoff with mask."""
    from sparsehydro.calibration import CalibrationProblem, MSE
    from sparsehydro.calibration.solvers.adam import AdamSolver

    _, m = models([0, 0.2, 0.1, 0, 0, 0.05] * 8)
    for n in m.scalar_parameter_names:
        m.get_scalar_parameter(n).calibrate = n == "R_1"
    m.apply_flat_parameter("R_1", 0.2)
    data = m._prepared_df.copy()
    data["observed"] = m.predict().rdii_cfs
    data["selected"] = np.arange(len(data)) > 10
    m.apply_flat_parameter("R_1", 0.05)
    problem = CalibrationProblem(m, data=data, objectives=[MSE()], column_map={
        "observed": "observed", "predicted": "rdii_cfs", "mask": "selected"})
    result = AdamSolver(starts=4, steps=250, lr=0.1).solve(problem)
    assert result.best_by("mse")[0] == pytest.approx(0.2, abs=1e-4)
    np.testing.assert_allclose(result.pareto_F[0], problem.evaluate(result.pareto_X[0]), atol=1e-12)


requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


@requires_cuda
def test_cuda_graph_matches_eager_updates():
    """Verify cuda graph matches eager updates."""
    from sparsehydro.calibration import CalibrationProblem, MSE
    from sparsehydro.calibration.solvers.adam import AdamSolver

    results = []
    for capture in [False, True]:
        _, m = models([0, 0.2, 0.1, 0, 0, 0.05] * 8)
        for n in m.scalar_parameter_names:
            m.get_scalar_parameter(n).calibrate = n == "R_1"
        data = m._prepared_df.copy()
        data["observed"] = m.predict().rdii_cfs * 2
        m.device = torch.device("cuda")
        m.prepare(data)
        problem = CalibrationProblem(m, data=data, objectives=[MSE()], column_map={
            "observed": "observed", "predicted": "rdii_cfs"})
        results.append(AdamSolver(starts=4, steps=30, lr=0.1, capture=capture).solve(problem))
    np.testing.assert_allclose(results[0].pareto_X, results[1].pareto_X, rtol=1e-7)
    np.testing.assert_allclose(results[0].pareto_F, results[1].pareto_F, rtol=1e-6)


DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("units", ["imperial", "metric"])
@pytest.mark.parametrize("dt", [0.1, 0.25, 2.0])
@pytest.mark.parametrize("components", [1, 3, 5])
def test_equivalence_across_units_steps_and_components(device, units, dt, components):
    """Verify equivalence across units steps and components.

    :param device: Torch device used for tensor evaluation.
    :type device: str or torch.device
    :param units: Unit system, imperial or metric.
    :type units: str
    :param dt: Test configuration for this case.
    :type dt: float
    :param components: Test configuration for this case.
    :type components: int
    """
    rain = np.random.default_rng(123).choice([0, 0.0001, 0.03, 0.5, 2], 513)
    rain[:7], rain[200:400] = 0, 0
    if units == "metric":
        rain *= 25.4
    reference, tensor = models(rain, units, dt, components, device)
    expected, actual = reference.predict(), tensor.predict()
    pd.testing.assert_series_equal(actual.datetime, expected.datetime)
    np.testing.assert_allclose(actual.iloc[:, 1:], expected.iloc[:, 1:], rtol=1e-9, atol=1e-11)


@pytest.mark.parametrize("device", DEVICES)
def test_exact_wet_step_branches(device):
    """Verify exact wet step branches.

    :param device: Torch device used for tensor evaluation.
    :type device: str or torch.device
    """
    from sparsehydro.models.rdii.initial_abstraction import _wet_step_excess

    _, m = models([0.1, 0, 0, 0], device=device)
    kd, rain = 7.62, 0.1
    crossing = np.exp(kd * rain) / kd
    capacities = np.array([0.004, 1 / kd, crossing * (1 - 1e-10), crossing,
                           crossing * (1 + 1e-10), 2.0])
    x = m.tensor(np.column_stack([capacities, np.full(len(capacities), kd)]))
    _, excess = m.forward(x, ["ia_max", "ia_k_dep"], return_excess=True)
    expected = np.zeros((len(capacities), 4))
    expected[:, 0] = [_wet_step_excess(ia, kd, rain) for ia in capacities]
    np.testing.assert_allclose(excess.cpu(), expected, atol=2e-16, rtol=1e-12)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dt", [0.1, 0.25, 2.0])
@pytest.mark.parametrize("T,K", [(0.1, 1.001), (0.37, 10), (12.718, 1.001), (12.718, 10)])
def test_interval_triangle_integral_and_unit_mass(device, dt, T, K):
    """Verify interval triangle integral and unit mass.

    :param device: Torch device used for tensor evaluation.
    :type device: str or torch.device
    :param dt: Test configuration for this case.
    :type dt: float
    :param T: Time to peak in hours.
    :type T: float
    :param K: Recession-to-rise time ratio.
    :type K: float
    """
    n = int(np.ceil(T * (1 + K) / dt)) + 5
    reference, tensor = models(np.r_[0.5, np.zeros(n - 1)], dt=dt, components=1, device=device)
    for m in [reference, tensor]:
        for name, value in {"R_1": 1, "uh1_T": T, "uh1_K": K, "area_acres": 1}.items():
            m.apply_flat_parameter(name, value)
    expected, actual = reference.predict(), tensor.predict()
    kernel = actual.rdii_cfs.to_numpy() / (actual.p_excess_in.iloc[0] * tensor._depth_to_cfs)
    np.testing.assert_allclose(actual.iloc[:, 1:], expected.iloc[:, 1:], rtol=1e-9, atol=1e-12)
    assert kernel.sum() * dt == pytest.approx(1, abs=1e-12)


def test_registry_edits_reach_tensor_forward():
    """Verify registry edits reach tensor forward."""
    reference, tensor = models([0.5, 0, 0.1, 0] * 32)
    for m in [reference, tensor]:
        m.get_scalar_parameter("ia_max").value = 0.8
        m.apply_flat_parameter("area_acres", 150)
        m.get_scalar_parameter("ia_k0").update(value=0.2)
    names = ["R_1"]
    actual = tensor.forward(tensor.tensor([[0.05]]), names)[0].detach().numpy()
    np.testing.assert_allclose(actual, reference.predict().rdii_cfs, rtol=1e-9, atol=1e-12)


@pytest.mark.parametrize("name,value", [("ia_kT", 0.1), ("ia_T_freeze", 25)])
def test_reject_unsupported_post_prepare_edits(name, value):
    """Verify reject unsupported post prepare edits.

    :param name: Name of the requested export or parameter.
    :type name: str
    :param value: Numeric value to format.
    :type value: float
    """
    _, tensor = models([0.1, 0, 0.5])
    tensor.get_scalar_parameter(name).value = value
    with pytest.raises(ValueError):
        tensor.predict()


def test_reject_overriding_fixed_tensor_physics():
    """Verify reject overriding fixed tensor physics."""
    _, tensor = models([0.1, 0, 0.5])
    with pytest.raises(ValueError, match="fixed configuration"):
        tensor.forward(tensor.tensor([[0.1]]), ["ia_kT"])


@pytest.mark.parametrize("rain", [np.r_[10, np.zeros(8191), 0.1], np.ones(2048)])
def test_state_scan_underflow_and_long_dry_gaps(rain):
    """Verify state scan underflow and long dry gaps.

    :param rain: Test configuration for this case.
    :type rain: array-like
    """
    reference, tensor = models(rain)
    for m in [reference, tensor]:
        m.apply_flat_parameter("ia_k_dep", 127)
    np.testing.assert_allclose(tensor.predict().iloc[:, 1:], reference.predict().iloc[:, 1:],
                               rtol=1e-9, atol=1e-11)


def test_original_forcing_preprocessing_is_preserved():
    """Verify original forcing preprocessing is preserved."""
    reference, tensor = models([0.1, 0, 0.5] * 16)
    data = reference._prepared_df.copy()
    data.loc[0, "rainfall_in"] = np.nan
    data.loc[2, "rainfall_in"] = -1
    data.loc[5, "datetime"] += pd.Timedelta(minutes=7)
    data = data.sample(frac=1, random_state=42)
    for m in [reference, tensor]:
        m.prepare(data)
    pd.testing.assert_frame_equal(tensor.predict(), reference.predict(), rtol=1e-9, atol=1e-11)


def test_support_bound_edits_require_repreparation():
    """Verify support bound edits require repreparation."""
    _, tensor = models([0.1, 0, 0.5])
    tensor.get_scalar_parameter("uh1_T").upper_bound *= 2
    with pytest.raises(ValueError, match="support bounds changed"):
        tensor.predict()
    tensor.prepare(tensor._prepared_df)
    assert np.isfinite(tensor.predict().rdii_cfs).all()


@pytest.mark.parametrize("custom", ["ia", "triangle"])
def test_reject_custom_physics_instead_of_silently_ignoring_it(custom):
    """Verify reject custom physics instead of silently ignoring it.

    :param custom: Test configuration for this case.
    :type custom: str
    """
    from sparsehydro.models.rdii import RTKTriangle

    class CustomIA(IAModel):
        """Custom physics implementation used to verify unsupported subclasses are rejected."""
        pass

    class CustomTriangle(RTKTriangle):
        """Custom physics implementation used to verify unsupported subclasses are rejected."""
        pass

    m = TorchRTKModel(ia_model=(CustomIA if custom == "ia" else IAModel)(kT=0),
                      uh_components=[(CustomTriangle if custom == "triangle" else RTKTriangle)()])
    m.initialize()
    for name in ["ia_kT", "ia_T_freeze"]:
        m.get_scalar_parameter(name).calibrate = False
    data = pd.DataFrame({"datetime": pd.date_range("2020", periods=2, freq="h"), "rainfall_in": [0, 1]})
    with pytest.raises(ValueError, match="original IAModel|RTK triangles"):
        m.prepare(data)


@requires_cuda
@pytest.mark.parametrize("units", ["imperial", "metric"])
def test_public_model_defaults_registry_and_solver_exports(units):
    """Verify public model defaults registry and solver exports.

    :param units: Unit system, imperial or metric.
    :type units: str
    """
    from sparsehydro import registry
    from sparsehydro.models.rdii import TorchRTKModel as PublicModel
    from sparsehydro.calibration import AdamSolver
    from sparsehydro.calibration.solvers import AdamSolver as PublicSolver

    assert PublicModel is TorchRTKModel
    assert AdamSolver is PublicSolver
    assert registry.get("rtk-torch") is TorchRTKModel
    m = registry.create("rtk-torch", units=units)
    m.initialize()
    assert m.validate()
    column = "rainfall_in" if units == "imperial" else "rainfall_mm"
    data = pd.DataFrame({"datetime": pd.date_range("2020", periods=32, freq="15min"), column: [0.2] * 32})
    m.prepare(data)
    assert np.isfinite(m.predict().rdii_cfs).all()
    assert sum(m.get_scalar_parameter(n).calibrate for n in m.scalar_parameter_names) == 13
    m.finalize()
    assert m._rain is None and m._constant_parameters is None
    with pytest.raises(RuntimeError, match="prepare"):
        m.predict()

@pytest.mark.parametrize("name,value", [("ia_k_dep", 0), ("uh1_T", 0), ("uh1_K", 0),
    ("uh1_T", 1000), ("uh1_K", 1000), ("R_1", -0.1),
    ("ia_max", float("nan")), ("ia_k0", float("inf"))])
@pytest.mark.parametrize("dry", [False, True])
def test_invalid_tensor_parameters_are_rejected(name, value, dry):
    _, model = models(np.zeros(8) if dry else [0.2] * 8)
    with pytest.raises(RuntimeError, match="finite and within registered bounds"):
        model.forward(model.tensor([[value]]), [name])
    model.get_scalar_parameter(name).value = value
    with pytest.raises(RuntimeError, match="finite and within registered bounds"):
        model.predict()


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("units", ["imperial", "metric"])
def test_random_parameter_batches_match_cpu_reference(device, units):
    rng = np.random.default_rng(71)
    rain = rng.choice([0, 0.02, 0.3], 256)
    rain[64:180] = 0
    reference, model = models(rain * (25.4 if units == "metric" else 1), units=units, device=device)
    names = [n for n in model.scalar_parameter_names if n not in {"ia_kT", "ia_T_freeze"}]
    lower, upper = np.array([(model.get_scalar_parameter(n).lower_bound,
                             model.get_scalar_parameter(n).upper_bound) for n in names]).T
    candidates = lower + (upper - lower) * rng.random((12, len(names)))
    runoff = [names.index(f"R_{i}") for i in range(1, 4)]
    candidates[:, runoff] /= np.maximum(1, candidates[:, runoff].sum(1, keepdims=True)) * 1.01
    actual, excess = model.forward(model.tensor(candidates), names, return_excess=True)
    for i, candidate in enumerate(candidates):
        for name, value in zip(names, candidate):
            reference.apply_flat_parameter(name, value)
        expected = reference.predict()
        np.testing.assert_allclose(actual[i].cpu(), expected.rdii_cfs, rtol=1e-9, atol=1e-9)
        np.testing.assert_allclose(excess[i].cpu(), expected.iloc[:, -1], rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize("feasible", [True, False])
def test_adam_only_returns_feasible_checkpoints(feasible):
    from sparsehydro.calibration import AdamSolver, CalibrationProblem, MSE

    _, model = models([0.2] * 16)
    for name in model.scalar_parameter_names:
        model.get_scalar_parameter(name).calibrate = name.startswith("R_") if feasible else name == "R_1"
    if not feasible:
        for name in ["R_2", "R_3"]:
            model.apply_flat_parameter(name, 0.7)
    data = model._prepared_df.assign(observed=1e12)
    problem = CalibrationProblem(model, data=data, objectives=[MSE()], column_map={
        "observed": "observed", "predicted": "rdii_cfs"})
    solver = AdamSolver(starts=16, steps=1, lr=1e-8)
    if feasible:
        result = solver.solve(problem)
        assert (model.tensor_constraints(model.tensor(result.pareto_X), problem.param_names) <= 0).all()
    else:
        with pytest.raises(FloatingPointError, match="no finite feasible"):
            solver.solve(problem)

@pytest.mark.parametrize("name", ["ia_k_dep", "uh1_T", "uh1_K"])
def test_singular_values_rejected_even_with_relaxed_bounds(name):
    _, model = models([0.2] * 8)
    model.get_scalar_parameter(name).lower_bound = 0
    with pytest.raises(RuntimeError, match="must be positive"):
        model.forward(model.tensor([[0.0]]), [name])
