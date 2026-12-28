#!/usr/bin/env python3
"""Run the nine paper experiments in dependency order."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


TRAINING_EXPERIMENTS = {
    "01_paired_recovery",
    "05_long_period_rolling",
    "07_horizon_scaling",
    "08_ar1_parameter_sensitivity",
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument(
        "--stage",
        default="all",
        choices=("prepare", "train", "evaluate", "summarize", "render", "all"),
    )
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    recipes = sorted(path for path in root.glob("[0-9][0-9]_*/run.py"))
    # Table 5 benchmarks the checkpoints trained in Experiment 07.
    recipes.sort(key=lambda p: p.parent.name.startswith("06_"))
    for recipe in recipes:
        experiment = recipe.parent.name
        if args.stage == "train" and experiment not in TRAINING_EXPERIMENTS:
            print(f"==> {experiment}: no experiment-specific training (reuses checkpoints)")
            continue
        if args.stage == "render" and not recipe.with_name("plot.py").is_file():
            print(f"==> {experiment}: no independent figure")
            continue
        command = [sys.executable, str(recipe), args.stage]
        if args.smoke:
            command.append("--smoke")
        print(f"==> {experiment}", flush=True)
        subprocess.run(command, check=True, cwd=root.parent)


if __name__ == "__main__":
    main()
