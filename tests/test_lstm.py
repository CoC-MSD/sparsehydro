import numpy as np
import pandas as pd
import pytest
import torch

from sparsehydro.calibration import AdamSolver, CalibrationProblem, RMSE
from sparsehydro.enums import ModelState
from sparsehydro.experiment import Experiment, ExperimentCase
from sparsehydro.models import LSTMModel
from sparsehydro.registry import registry


def forcing(n=48):
    """Build regular synthetic rainfall forcing.

    :param n: Test configuration for this case.
    :type n: int
    """
    return pd.DataFrame({"datetime": pd.date_range("2020", periods=n, freq="15min"),
                         "rainfall_in": np.resize([0, .1, .3, 0], n)})


def model(**kwargs):
    """Initialize an LSTM model with the supplied test configuration.

    :param kwargs: Keyword options forwarded to the underlying implementation.
    :type kwargs: dict
    """
    m = LSTMModel(hidden_size=3, dtype=torch.float64, **kwargs)
    m.initialize()
    m.prepare(forcing())
    return m


def test_causal_predictions_and_registry_edits():
    """Verify causal predictions and registry edits."""
    m = model()
    assert registry.get("lstm") is LSTMModel
    assert m.validate()
    expected = m.predict().rdii_cfs.to_numpy()
    d = forcing()
    d.loc[24:, "rainfall_in"] += 1
    m.prepare(d)
    actual = m.predict().rdii_cfs.to_numpy()
    np.testing.assert_array_equal(actual[:24], expected[:24])
    assert not np.allclose(actual[24:], expected[24:])
    m.apply_flat_parameter(f"weights[{len(m._names) - 1}]", 1)
    assert not np.allclose(actual, m.predict().rdii_cfs)
    m.finalize()
    assert m.state == ModelState.FINALIZED
    with pytest.raises(RuntimeError, match="prepare"):
        m.predict()


def test_functional_weights_match_native_and_gradients():
    """Verify functional weights match native and gradients."""
    m = model()
    x = m.tensor(m.get_vector_parameter("weights").values).requires_grad_()
    prediction = m.forward(x, m._names)
    hidden, _ = m.lstm(m._forcing)
    native = torch.nn.functional.softplus(m.head(hidden)[0, :, 0]) * m.output_scale
    torch.testing.assert_close(prediction[0], native)
    prediction.square().mean().backward()
    for index in [0, 25, len(x) - 1]:
        lo, hi = x.detach().clone(), x.detach().clone()
        lo[index] -= 1e-5
        hi[index] += 1e-5
        derivative = (m.forward(hi, m._names).square().mean() -
                      m.forward(lo, m._names).square().mean()) / 2e-5
        torch.testing.assert_close(x.grad[index], derivative, atol=1e-6, rtol=1e-4)
    assert np.isfinite(x.grad.numpy()).all()
    torch.testing.assert_close(m.forward(torch.stack([x, x]), m._names), prediction.expand(2, -1))


def test_gradient_windows_preserve_predictions_and_continuous_state():
    full, chunked = model(), model(bptt_steps=7)
    np.testing.assert_allclose(full.predict().rdii_cfs, chunked.predict().rdii_cfs, rtol=1e-12, atol=1e-12)
    x = chunked.tensor(chunked.get_vector_parameter("weights").values).requires_grad_()
    chunked.forward(x, chunked._names).sum().backward()
    assert torch.isfinite(x.grad).all()
    for value in [-1, 1.5]:
        with pytest.raises(ValueError, match="bptt_steps"):
            model(bptt_steps=value)


def test_layer_configuration_case_and_legacy_checkpoint_compatibility():
    legacy = model()
    configured = model(layers=[{"LsTm": 3}, {"DeNsE": 1}], dropout=0)
    np.testing.assert_array_equal(legacy.get_vector_parameter("weights").values,
                                  configured.get_vector_parameter("weights").values)
    np.testing.assert_array_equal(legacy.predict().rdii_cfs, configured.predict().rdii_cfs)
    assert model(layers={"lstm": 3, "DENSE": 2}).head.in_features == 2
    for layers in [[], [{"Conv": 3}], [{"dense": 3}], [{"lstm": 0}], [{"lstm": 3, "dense": 2}], 3]:
        with pytest.raises(ValueError):
            model(layers=layers)


def test_stacked_layers_are_causal_differentiable_and_predict_without_dropout():
    m = model(layers=[{"Dense": 4}, {"LSTM": 5}, {"lstm": 3}, {"dense": 2}], bptt_steps=7)
    x = m.tensor(m.get_vector_parameter("weights").values).requires_grad_()
    first, second = m.forward(x, m._names), m.forward(x, m._names)
    assert not torch.equal(first, second)
    first.sum().backward()
    assert torch.isfinite(x.grad).all() and x.grad.abs().sum() > 0
    expected = m.predict().rdii_cfs.to_numpy()
    np.testing.assert_array_equal(expected, m.predict().rdii_cfs)
    assert m.training
    changed = forcing()
    changed.loc[24:, "rainfall_in"] += 1
    m.prepare(changed)
    np.testing.assert_array_equal(expected[:24], m.predict().rdii_cfs[:24])
    for dropout in [-.1, 1, np.nan]:
        with pytest.raises(ValueError, match="dropout"):
            model(dropout=dropout)


@pytest.mark.parametrize("capture", [False, True])
def test_dropout_solver_reports_deterministic_scores_and_is_reproducible(capture):
    if capture and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    m = model(layers=[{"lstm": 3}, {"dense": 2}], device="cuda" if capture else "cpu")
    df = forcing().assign(observed=2, fit=np.arange(48) < 24, validation=np.arange(48) >= 32)
    m.prepare(df)
    problem = CalibrationProblem(m, data=df, objectives=[RMSE()],
        column_map=dict(observed="observed", predicted="rdii_cfs", mask="fit"))
    flags = []
    hook = m.dropout.register_forward_hook(lambda layer, args, output: flags.append(layer.training))
    solver = AdamSolver(starts=1, steps=8, capture=capture, selection_mask="validation", seed=7)
    result = solver.solve(problem)
    hook.remove()
    assert True in flags and False in flags
    m.get_vector_parameter("weights").update(values=result.pareto_X[0])
    prediction = m.predict().rdii_cfs.to_numpy()
    expected = np.sqrt(np.mean((prediction[df.fit] - 2)**2))
    np.testing.assert_allclose(result.pareto_F[0, 0], expected, rtol=1e-5)
    repeated = solver.solve(problem)
    fresh = model(layers=[{"lstm": 3}, {"dense": 2}], device="cuda" if capture else "cpu")
    fresh.get_vector_parameter("weights").update(values=result.pareto_X[0])
    fresh.prepare(df)
    comparison = solver.solve(CalibrationProblem(fresh, data=df, objectives=[RMSE()],
        column_map=dict(observed="observed", predicted="rdii_cfs", mask="fit")))
    np.testing.assert_allclose(repeated.pareto_X, comparison.pareto_X, rtol=1e-5, atol=1e-6)


def test_adam_clips_each_start_gradient(monkeypatch):
    m, df = model(), forcing()
    df["observed"] = 20.0
    problem = CalibrationProblem(m, data=df, objectives=[RMSE()],
        column_map={"observed": "observed", "predicted": "rdii_cfs"})
    norms, step = [], torch.optim.Adam.step

    def checked_step(optimizer, *args, **kwargs):
        norms.extend(optimizer.param_groups[0]["params"][0].grad.norm(dim=1).tolist())
        return step(optimizer, *args, **kwargs)

    monkeypatch.setattr(torch.optim.Adam, "step", checked_step)
    result = AdamSolver(starts=2, steps=3, max_grad_norm=.001).solve(problem)
    assert len(norms) == 6 and max(norms) <= .001001
    assert np.isfinite(result.pareto_F).all()
    for value in [0, -1, np.inf, np.nan]:
        with pytest.raises(ValueError, match="max_grad_norm"):
            AdamSolver(max_grad_norm=value).solve(problem)


def test_same_adam_and_experiment_interface_ignores_unused_targets():
    """Verify same adam and experiment interface ignores unused targets."""
    df = forcing()
    truth = model(seed=4).predict().rdii_cfs
    df["observed"] = truth
    df["fit"] = np.arange(len(df)) < 24
    df["validation"] = np.arange(len(df)) >= 32
    events = []
    case = ExperimentCase("LSTM", lambda: LSTMModel(hidden_size=3, seed=9, dtype=torch.float64),
        lambda: AdamSolver(starts=1, steps=30, lr=.01, selection_mask="validation",
                           record_frequency=1, callback=events.append),
        (RMSE(),), {"observed": "observed", "predicted": "rdii_cfs", "mask": "fit"})
    first = Experiment([case]).run(df)["LSTM"]
    assert len(events) == 31
    assert [e["evaluated_updates"] for e in events] == list(range(31))
    assert events[-1]["selection_score"] < events[0]["validation_score"]
    df.loc[24:31, "observed"] = 1e9
    second = Experiment([case]).run(df)["LSTM"]
    np.testing.assert_array_equal(first.calibration.pareto_X, second.calibration.pareto_X)
    np.testing.assert_array_equal(first.prediction.rdii_cfs, second.prediction.rdii_cfs)
    assert first.calibration.n_evaluations == 31


@pytest.mark.parametrize("change", ["nan", "irregular", "reverse", "empty"])
def test_invalid_forcing(change):
    """Verify invalid forcing.

    :param change: Test configuration for this case.
    :type change: Callable
    """
    m, df = model(), forcing()
    if change == "nan":
        df.loc[0, "rainfall_in"] = np.nan
    elif change == "irregular":
        df.loc[3, "datetime"] += pd.Timedelta(minutes=1)
    elif change == "reverse":
        df = df.iloc[::-1]
    else:
        df = df.iloc[:0]
    with pytest.raises(ValueError):
        m.prepare(df)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_prediction_and_solver():
    """Verify cuda prediction and solver."""
    cpu, gpu = model(), model(device="cuda")
    np.testing.assert_allclose(cpu.predict().rdii_cfs, gpu.predict().rdii_cfs, rtol=1e-6)
    df = forcing().assign(observed=2)
    problem = CalibrationProblem(gpu, data=df, objectives=[RMSE()],
                                column_map={"observed": "observed", "predicted": "rdii_cfs"})
    events = []
    result = AdamSolver(starts=1, steps=4, callback=events.append, record_frequency=1).solve(problem)
    assert np.isfinite(result.pareto_F).all()
    assert all(e["validation_score"] is None for e in events)
