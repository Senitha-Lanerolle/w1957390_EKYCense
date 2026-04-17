#!/usr/bin/env python
"""Run the full preprocessing pipeline (Steps 01–06)."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

_root = Path(__file__).resolve().parents[1]
PIPELINE_DIR = _root / "scripts" / "pipeline"


def main() -> None:
    # Match both standard steps (01_...) and fine-tuning steps (ft01_...)
    steps = sorted(
        list(PIPELINE_DIR.glob("[0-9][0-9]_*.py")) + 
        list(PIPELINE_DIR.glob("ft[0-9][0-9]_*.py"))
    )

    if not steps:
        print(f"ERROR: No pipeline scripts found in {PIPELINE_DIR}")
        sys.exit(1)

    for script in steps:
        print(f"\n{'='*72}")
        print(f"  Running: {script.name}")
        print(f"{'='*72}\n")
        result = subprocess.run(
            [sys.executable, str(script)],
            cwd=str(_root),
        )
        if result.returncode != 0:
            print(f"\nERROR: {script.name} exited with code {result.returncode}")
            sys.exit(result.returncode)

    print("\n Pipeline complete.")


if __name__ == "__main__":
    main()
