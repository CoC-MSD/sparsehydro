"""Run the complete RTK experiment suite from a clean output directory."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
RUNNER = ROOT / "sparsehydro" / "notebooks" / "rtk_experiments.py"
OUTPUT = ROOT / "sparsehydro" / "notebooks" / "artifacts" / "rtk_experiments_30k"


if __name__ == "__main__":
    subprocess.run(
        [sys.executable, str(RUNNER), "--fresh", "--output", str(OUTPUT)],
        cwd=ROOT,
        check=True,
    )
    print(f"Results: {OUTPUT}")
