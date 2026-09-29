"""Run a uniform hydrologic-model × optimizer experiment."""

from __future__ import annotations

import argparse
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from sparsehydro.calibration import (
    EarlyStopping, KGE, NashSutcliffe, NSGAIISolver, ParticleSwarmSolver,
    ProgressCallback, RMSE, ScipySolver,
)
from sparsehydro.data.utilities import read_tsf
from sparsehydro.experiment import Experiment, ExperimentCase
from sparsehydro.experiment_dashboard import build_dashboard
from sparsehydro.models import EnsembleModel, SeasonalityModel
from sparsehydro.models.rdii import IAModel, RDIIModel, RTKTriangle
from sparsehydro.models.unithydrograph import GammaUH, NashUH, TriangleUH
from sparsehydro.visualization import plot_timeseries

MGD_TO_CFS = 1.54722865
HERE = Path(__file__).resolve().parent
DEFAULT_DATA = (HERE / "../../data/MU-UM-019").resolve()
DEFAULT_FLOW = HERE / "artifacts/MU-UM-019-disaggregated.csv"
OUTPUT = HERE / "artifacts" / "rtk_experiments"
DEFAULT_VALIDATION_EVENT_IDS = (49, 128)
DEFAULT_BUDGET = 30_000


class ProgressPlot:
    """Update one RMSE-versus-evaluations HTML plot during a calibration."""

    def __init__(self, path: Path, early_stopping, update_every: int = 10) -> None:
        self.path = path
        self.early_stopping = early_stopping
        self.update_every = update_every
        self.reset()

    def reset(self) -> None:
        self.evaluations: list[int] = []
        self.best_rmse: list[float] = []
        self.calls = 0
        if self.early_stopping is not None:
            self.early_stopping.reset()

    @property
    def stop_requested(self) -> bool:
        return bool(
            self.early_stopping is not None
            and self.early_stopping.stop_requested
        )

    def __call__(self, info: dict) -> None:
        if self.early_stopping is not None:
            self.early_stopping(info)
        front = np.asarray(info["pareto_F"], dtype=float)
        if front.size == 0:
            return
        self.calls += 1
        self.evaluations.append(int(info["n_evals"]))
        self.best_rmse.append(float(front[:, 0].min()))
        finished = bool(info.get("progress", 0) >= 1 or self.stop_requested)
        if self.calls != 1 and self.calls % self.update_every and not finished:
            return
        figure = go.Figure(go.Scatter(
            x=self.evaluations, y=self.best_rmse, mode="lines+markers",
            name="Best calibration RMSE",
        ))
        figure.update_layout(
            title=self.path.stem.replace("_", " "),
            xaxis_title="Model evaluations", yaxis_title="Calibration RMSE (CFS)",
            template="plotly_white", hovermode="x unified",
        )
        self.path.parent.mkdir(parents=True, exist_ok=True)
        figure.write_html(self.path, include_plotlyjs="cdn")
        pd.DataFrame({
            "evaluations": self.evaluations,
            "rmse": self.best_rmse,
        }).to_csv(self.path.with_suffix(".csv"), index=False)


def load_data(
    data_dir: Path,
    flow_path: Path,
    validation_event_ids: tuple[int, ...],
) -> pd.DataFrame:
    flow = pd.read_csv(
        flow_path, parse_dates=["datetime"]
    ).set_index("datetime")
    rain = read_tsf(data_dir / "rain_list.tsf").rename(columns={"Rain": "rainfall_in"})
    df = (
        flow.join(rain, how="inner")
        .resample("15min")
        .agg({"stormflow": "mean", "rainfall_in": "sum"})
        .dropna()
    )
    df = df.reset_index(names="datetime")
    df["rain"] = df.rainfall_in
    df["observed_cfs"] = df.stormflow.clip(lower=0) * MGD_TO_CFS
    events = pd.read_csv(
        data_dir / "lstEventsImported Events 0.dat", sep="|", header=None, engine="python"
    ).iloc[:, :4]
    events.columns = ["event_id", "included", "start", "end"]
    events[["start", "end"]] = events[["start", "end"]].apply(
        pd.to_datetime, errors="coerce", format="mixed"
    )
    included = events.included.astype(str).str.lower().eq("true")
    events = events[included & events.start.notna() & events.end.notna()]
    df["event_id"] = 0
    for event in events.itertuples(index=False):
        df.loc[df.datetime.between(event.start, event.end), "event_id"] = int(event.event_id)
    df["validation"] = df.event_id.isin(validation_event_ids)
    df["calibration"] = df.event_id.gt(0) & ~df.validation
    return df


def _components(kind: str):
    return {
        "rtk": [RTKTriangle(.04, 1, 2), RTKTriangle(.03, 8, 2), RTKTriangle(.02, 48, 3)],
        "gamma": [GammaUH(.04, 2, 2), GammaUH(.03, 4, 12), GammaUH(.02, 6, 48)],
        "nash": [NashUH(.04, 2, 2), NashUH(.03, 4, 12), NashUH(.02, 6, 48)],
        "triangle": [TriangleUH(.04, 8, 2), TriangleUH(.03, 48, 12), TriangleUH(.02, 240, 48)],
    }[kind]


def make_model(kind: str, monthly: bool = False):
    rdii = RDIIModel(IAModel(units="imperial", snow=False), _components(kind), units="imperial")
    if not monthly:
        rdii.initialize()
        configure(rdii, kind)
        assert rdii.validate()
        return rdii
    seasonal = SeasonalityModel(False, False, True, output_name="factor")
    model = EnsembleModel(
        [(rdii, lambda p: p.rdii_cfs.to_numpy()), (seasonal, lambda p: p.factor.to_numpy())],
        mode="product", aliases=["hydro", "month"], output_name="predicted_cfs",
    )
    model.initialize()
    for name, value in {"w_1": 1, "w_2": 1, "hydro_area_acres": 100,
                        "month_baseline": 1, "month_w_month": 1}.items():
        model.set_parameter(name, value=value, calibrate=False)
    factors = model.get_vector_parameter("month_pf_month")
    factors.values[:], factors.lower_bounds[:], factors.upper_bounds[:] = 1, .5, 1.5
    configure(model, kind, "hydro_")
    assert model.validate()
    return model


def configure(model, kind: str, prefix: str = "") -> None:
    """Apply shared physical bounds and fixed IA assumptions."""
    fixed = {"area_acres": 100, "ia_kT": 0, "ia_theta": 0, "ia_T_ref": 20, "ia_T_freeze": -5}
    for name, value in fixed.items():
        model.get_scalar_parameter(prefix + name).update(value=value, calibrate=False)
    shape_bounds = {
        "rtk": {"T": (.25, 120), "K": (1.05, 8)},
        "gamma": {"tt": (.2, 12), "tp": (.5, 160)},
        "nash": {"n": (.2, 12), "k": (.5, 160)},
        "triangle": {"tt": (4, 480), "tp": (1, 160)},
    }[kind]
    for i in range(1, 4):
        for parameter, (lower, upper) in shape_bounds.items():
            model.get_scalar_parameter(f"{prefix}uh{i}_{parameter}").update(
                lower_bound=lower, upper_bound=upper
            )


def cases(
    optimizers: tuple[str, ...],
    budget: int,
    strict_budget: bool = False,
    progress_dir: Path | None = None,
) -> list[ExperimentCase]:
    # All solvers optimize the same single loss. NSE and KGE are reporting metrics.
    objectives = (RMSE(),)
    cmap = {"observed": "observed_cfs", "predicted": "rdii_cfs", "mask": "calibration"}

    def solver(name: str, hydrology: str, n_params: int):
        stop = None if strict_budget else EarlyStopping(50, 1e-4)
        callback = stop
        if progress_dir is not None:
            filename = re.sub(r"[^a-z0-9]+", "_", f"{hydrology}_{name}".lower()).strip("_")
            callback = ProgressPlot(progress_dir / f"{filename}.html", stop)
        callback = ProgressCallback(frequency=10, verbose=True, callback=callback)
        if name == "DE":
            population = 5 * n_params
            return lambda: ScipySolver(
                maxiter=budget // population - 1, popsize=5, tol=1e-5,
                callback=callback, polish=False, verbose=False,
            )
        if name == "NSGA-II":
            return lambda: NSGAIISolver(
                pop_size=100, n_gen=budget // 100, n_jobs=4,
                callback=callback, verbose=False,
            )
        return lambda: ParticleSwarmSolver(
            swarm_size=100, leader_size=100, n_evaluations=budget,
            callback=callback, verbose=False,
        )

    models = [(name, lambda h=name: make_model(h), 12, cmap)
              for name in ("rtk", "gamma", "nash", "triangle")]
    models.append((
        "rtk-month-product", lambda: make_model("rtk", True), 24,
        {**cmap, "predicted": "predicted_cfs"},
    ))
    out = []
    for optimizer in optimizers:
        for hydrology, model, n_params, column_map in models:
            out.append(ExperimentCase(
                f"{hydrology} / {optimizer} / {budget}", model,
                solver(optimizer, hydrology, n_params), objectives, column_map, "rmse",
                {"hydrology": hydrology, "optimizer": optimizer, "budget": budget},
            ))
    return out


def write_outputs(
    df: pd.DataFrame,
    runs,
    output: Path,
    validation_event_ids: tuple[int, ...],
) -> pd.DataFrame:
    output.mkdir(parents=True, exist_ok=True)
    rows, parameters, measures = [], [], (RMSE(), NashSutcliffe(), KGE())
    predictions = df[["datetime", "rainfall_in", "observed_cfs", "event_id"]].copy()
    for name, run in runs.items():
        column = "predicted_cfs" if "rtk-month-product" in name else "rdii_cfs"
        predictions[name] = run.prediction[column]
        selected = run.calibration.best_by("rmse")
        parameters.extend(
            {"experiment": name, "parameter": parameter, "value": value}
            for parameter, value in zip(run.calibration.param_names, selected)
        )
        splits = [("calibration", df.calibration), ("validation", df.validation)]
        splits += [
            (f"validation_{event_id}", df.event_id.eq(event_id))
            for event_id in validation_event_ids
        ]
        for split, mask in splits:
            mask = mask.to_numpy()
            obs, pred = df.loc[mask, "observed_cfs"], run.prediction.loc[mask, column]
            rows.append({
                "experiment": name,
                "split": split,
                "evaluations": run.calibration.n_evaluations,
                "seconds": run.elapsed_seconds,
                **run.case.tags,
                **{m.name: m.evaluate(obs, pred) for m in measures},
            })
    metrics = pd.DataFrame(rows)
    metrics.to_csv(output / "metrics.csv", index=False)
    pd.DataFrame(parameters).to_csv(output / "parameters.csv", index=False)
    predictions.to_csv(output / "predictions.csv", index=False)
    write_plots(metrics, predictions, output, validation_event_ids)
    return metrics


def comparison_plot(
    predictions: pd.DataFrame,
    experiment_columns: list[str],
    title: str,
):
    """Build the standard rainfall/observed/multi-model comparison."""
    first, *rest = experiment_columns
    figure = plot_timeseries(
        predictions.datetime,
        predictions.rainfall_in,
        predictions.observed_cfs,
        predictions[first],
        title=title,
        rainfall_label="Rainfall depth (in; display-bin sum)",
        flow_label="Storm flow (CFS)",
    )
    figure.data[-1].name = first
    for name in rest:
        figure.add_scatter(
            x=predictions.datetime, y=predictions[name],
            name=name, visible="legendonly", row=2, col=1,
        )
    figure.update_layout(height=700, hovermode="x unified")
    return figure


def write_plots(
    metrics: pd.DataFrame,
    predictions: pd.DataFrame,
    output: Path,
    validation_event_ids: tuple[int, ...],
) -> None:
    """Render matching calibration and validation comparisons."""
    splits = ("calibration", "validation")
    event_label = " and ".join(map(str, validation_event_ids))
    titles = {
        "calibration": "All calibration events",
        "validation": f"Held-out events {event_label}",
    }
    experiment_columns = metrics.experiment.drop_duplicates().tolist()

    for split in splits:
        title = titles[split]
        bar = px.bar(
            metrics[metrics.split.eq(split)], x="experiment", y="rmse",
            color="optimizer",
            hover_data=["nash_sutcliffe", "kge", "evaluations", "seconds"],
            labels={"rmse": "RMSE (CFS)", "experiment": "Experiment"},
            title=f"{title}: model comparison",
        )
        bar.update_layout(xaxis_tickangle=-35, template="plotly_white")
        bar.write_html(output / f"{split}_metric_comparison.html", include_plotlyjs="cdn")

        if split == "calibration":
            hydro = comparison_plot(predictions, experiment_columns, title)
            event_ids = [
                value for value in predictions.event_id.unique()
                if value not in (0, *validation_event_ids)
            ]
            for event_id in event_ids:
                window = predictions[predictions.event_id.eq(event_id)].datetime
                hydro.add_vrect(
                    x0=window.min(), x1=window.max(), fillcolor="seagreen",
                    opacity=0.12, line_width=0, layer="below",
                )
            hydro.write_html(
                output / "calibration_observed_vs_simulated.html",
                include_plotlyjs="cdn",
            )

    parts = []
    for i, event_id in enumerate(validation_event_ids):
        event = predictions[predictions.event_id.eq(event_id)]
        figure = comparison_plot(event, experiment_columns, f"Validation event {event_id}")
        parts.append(figure.to_html(full_html=False, include_plotlyjs="cdn" if i == 0 else False))
    validation_html = "<html><body>" + "\n".join(parts) + "</body></html>"
    (output / "validation_observed_vs_simulated.html").write_text(
        validation_html, encoding="utf-8"
    )

    # Preserve the original validation filenames for existing links.
    (output / "metric_comparison.html").write_text(
        (output / "validation_metric_comparison.html").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    (output / "observed_vs_simulated.html").write_text(
        (output / "validation_observed_vs_simulated.html").read_text(encoding="utf-8"),
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--flow", type=Path, default=DEFAULT_FLOW)
    parser.add_argument("--budget", type=int, default=DEFAULT_BUDGET)
    parser.add_argument(
        "--validation-event-id", type=int, action="append",
        dest="validation_event_ids",
        help="Held-out event ID; repeat for multiple events.",
    )
    parser.add_argument("--render-only", action="store_true")
    parser.add_argument("--strict-budget", action="store_true")
    parser.add_argument("--fresh", action="store_true")
    args = parser.parse_args()
    validation_event_ids = tuple(args.validation_event_ids or DEFAULT_VALIDATION_EVENT_IDS)
    if args.render_only:
        metrics = pd.read_csv(args.output / "metrics.csv")
        predictions = pd.read_csv(args.output / "predictions.csv", parse_dates=["datetime"])
        write_plots(metrics, predictions, args.output, validation_event_ids)
        build_dashboard(args.output)
        return
    if args.fresh and args.output.exists():
        for path in args.output.iterdir():
            if path.is_file():
                path.unlink()
    df = load_data(args.data_dir, args.flow, validation_event_ids)
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    progress_dir = args.output / "progress"
    de_runs = Experiment(
        cases(("DE",), args.budget, args.strict_budget, progress_dir)
    ).run(df)
    print(write_outputs(
        df, de_runs, args.output / "de", validation_event_ids
    ).to_string(index=False))
    remaining = Experiment(
        cases(("NSGA-II", "PSO"), args.budget, args.strict_budget, progress_dir)
    ).run(df)
    runs = {**de_runs, **remaining}
    print(write_outputs(df, runs, args.output, validation_event_ids).to_string(index=False))
    build_dashboard(args.output)


if __name__ == "__main__":
    main()
