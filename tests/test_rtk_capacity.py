"""Component-axis vectorization and independent checkpoint selection."""

import numpy as np
import pandas as pd
import pytest
import torch

from sparsehydro.calibration import CalibrationProblem, MSE
from sparsehydro.calibration.solvers.adam import AdamSolver
from sparsehydro.models.rdii import IAModel, RDIIModel, RTKTriangle
from sparsehydro.models.rdii.torch_rtk import TorchRTKModel


requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


@requires_cuda
@pytest.mark.parametrize("components", [334, 1000])
def test_large_component_bank_matches_original_and_differentiates(components):
    """Verify large component bank matches original and differentiates.

    :param components: Test configuration for this case.
    :type components: int
    """
    data = pd.DataFrame({"datetime": pd.date_range("2020", periods=64, freq="15min"),
                         "rainfall_in": np.random.default_rng(42).choice([0, 0.02, 0.2], 64)})
    models = []
    for cls in [RDIIModel, TorchRTKModel]:
        m = cls(ia_model=IAModel(kT=0), uh_components=[
            RTKTriangle(R=0.1 / components, T=0.3 + 5 * i / components, K=1.5 + i / components)
            for i in range(components)])
        m.initialize()
        for name in ["ia_kT", "ia_T_freeze"]:
            m.get_scalar_parameter(name).calibrate = False
        m.prepare(data)
        models.append(m)
    reference, tensor = models
    np.testing.assert_allclose(tensor.predict().iloc[:, 1:], reference.predict().iloc[:, 1:], rtol=1e-9, atol=1e-11)
    names = ["R_1", "uh1_T", f"R_{components}", f"uh{components}_K"]
    x = tensor.tensor([[tensor.get_scalar_parameter(n).value for n in names]]).requires_grad_()
    assert torch.autograd.gradcheck(lambda v: tensor.forward(v, names), (x,), atol=1e-5)
    names = ["R_1", f"R_{components}"]
    x = tensor.tensor([[tensor.get_scalar_parameter(n).value for n in names]]).requires_grad_()
    assert torch.autograd.gradcheck(lambda v: tensor.forward(v, names), (x,), atol=1e-5)
    tensor.get_scalar_parameter("uh1_T").value = 1.1
    reference.get_scalar_parameter("uh1_T").value = 1.1
    np.testing.assert_allclose(tensor.forward(x, names).detach()[0], reference.predict().rdii_cfs, rtol=1e-9, atol=1e-11)


@pytest.mark.parametrize("device,capture", [("cpu", False)] +
                         ([("cuda", False), ("cuda", True)] if torch.cuda.is_available() else []))
def test_selection_mask_uses_held_out_data_without_changing_training_objective(device, capture):
    """Verify selection mask uses held out data without changing training objective.

    :param device: Torch device used for tensor evaluation.
    :type device: str or torch.device
    :param capture: Whether to capture Adam updates in a CUDA graph.
    :type capture: bool
    """
    m = TorchRTKModel(ia_model=IAModel(kT=0), device=device)
    m.initialize()
    for name in m.scalar_parameter_names:
        m.get_scalar_parameter(name).calibrate = name == "R_1"
    data = pd.DataFrame({"datetime": pd.date_range("2020", periods=48, freq="15min"),
                         "rainfall_in": [0, 0.2, 0.1, 0, 0, 0.05] * 8})
    m.prepare(data)
    initial = m.predict().rdii_cfs.to_numpy()
    m.apply_flat_parameter("R_1", 0.2)
    target = m.predict().rdii_cfs.to_numpy()
    data["training"] = np.arange(len(data)) < 24
    data["selection"] = ~data.training
    data["observed"] = np.where(data.training, target, initial)
    m.apply_flat_parameter("R_1", 0.05)
    m.prepare(data)
    problem = CalibrationProblem(m, data=data, objectives=[MSE()], column_map={
        "observed": "observed", "predicted": "rdii_cfs", "mask": "training"})
    result = AdamSolver(starts=1, steps=30, selection_mask="selection", capture=capture).solve(problem)
    assert result.pareto_X[0, 0] == pytest.approx(0.05, abs=1e-12)
    np.testing.assert_allclose(result.pareto_F[0], problem.evaluate(result.pareto_X[0]), atol=1e-12)
    with pytest.raises(ValueError, match="disjoint"):
        AdamSolver(starts=1, steps=4, selection_mask="training").solve(problem)


@requires_cuda
def test_small_physical_weights_survive_local_start_initialization():
    """Verify small physical weights survive local start initialization."""
    m = TorchRTKModel(ia_model=IAModel(kT=0), dtype=torch.float32)
    m.initialize()
    for name in m.scalar_parameter_names:
        m.get_scalar_parameter(name).calibrate = name == "R_1"
    m.apply_flat_parameter("R_1", 1e-5)
    data = pd.DataFrame({"datetime": pd.date_range("2020", periods=3, freq="15min"),
                         "rainfall_in": [0.5, 0, 0.1]})
    m.prepare(data)
    data["observed"] = m.predict().rdii_cfs
    problem = CalibrationProblem(m, data=data, objectives=[MSE()], column_map={
        "observed": "observed", "predicted": "rdii_cfs"})
    result = AdamSolver(starts=2, steps=2, lr=1e-6, initial_spread=0.4).solve(problem)
    assert result.pareto_X[0, 0] == pytest.approx(1e-5, abs=1e-10)


@requires_cuda
def test_adam_progress_and_early_stop_count_actual_population_evaluations():
    """Verify adam progress and early stop count actual population evaluations."""
    m = TorchRTKModel(ia_model=IAModel(kT=0))
    m.initialize()
    for name in m.scalar_parameter_names:
        m.get_scalar_parameter(name).calibrate = name == "R_1"
    data = pd.DataFrame({"datetime": pd.date_range("2020", periods=3, freq="15min"),
                         "rainfall_in": [0.5, 0, 0.1], "observed": [1, 1, 1]})
    problem = CalibrationProblem(m, data=data, objectives=[MSE()], column_map={
        "observed": "observed", "predicted": "rdii_cfs"})
    events = []
    def callback(info):
        """Record progress and request termination after the second event.

        :param info: Test configuration for this case.
        :type info: dict
        """
        events.append(info)
        callback.stop_requested = len(events) == 2
    result = AdamSolver(starts=2, steps=10, callback=callback, record_frequency=1).solve(problem)
    assert [e["n_evals"] for e in events] == [2, 4]
    assert events[1]["elapsed_seconds"] >= events[0]["elapsed_seconds"]
    assert result.n_evaluations == 6  # Two updates plus one final evaluation, two candidates each.
    with pytest.raises(ValueError, match="record_frequency"):
        AdamSolver(record_frequency=0).solve(problem)
