"""Run the complete RTK experiment suite from a clean output directory."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from sparsehydro.experiment_dashboard import build_dashboard


ROOT = Path(__file__).resolve().parent
RUNNER = ROOT / "sparsehydro" / "notebooks" / "rtk_experiments.py"
MSDGC_RUNNER = ROOT / "sparsehydro" / "notebooks" / "msdgc_event_plots.py"
OUTPUT = ROOT / "sparsehydro" / "notebooks" / "artifacts" / "rtk_experiments_30k"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--flow", type=Path)
    parser.add_argument("--budget", type=int, default=30_000)
    parser.add_argument(
        "--validation-event-id", type=int, action="append",
        dest="validation_event_ids",
    )
    args = parser.parse_args()
    validation_ids = args.validation_event_ids or [49, 128]
    experiment_command = [
        sys.executable, str(RUNNER), "--fresh", "--output", str(args.output),
        "--budget", str(args.budget),
    ]
    if args.data_dir:
        experiment_command.extend(("--data-dir", str(args.data_dir)))
    if args.flow:
        experiment_command.extend(("--flow", str(args.flow)))
    for event_id in validation_ids:
        experiment_command.extend(("--validation-event-id", str(event_id)))
    subprocess.run(
        experiment_command,
        cwd=ROOT,
        check=True,
    )
    subprocess.run(
        [
            sys.executable,
            str(MSDGC_RUNNER),
            "--predictions", str(args.output / "predictions.csv"),
            "--output", str(args.output / "msdgc"),
            *[
                value
                for event_id in validation_ids
                for value in ("--validation-event-id", str(event_id))
            ],
        ],
        cwd=ROOT,
        check=True,
    )
    dashboard = build_dashboard(args.output)
    print(f"Dashboard: {dashboard}")


if __name__ == "__main__":
    main()
