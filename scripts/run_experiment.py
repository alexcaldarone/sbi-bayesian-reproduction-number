from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import _bootstrap  # noqa: F401

from svisbi.io import load_config, make_run_dir


ROOT = Path(__file__).resolve().parents[1]


def run(cmd: list[str]) -> None:
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, cwd=ROOT)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--skip-sbi", action="store_true")
    args = parser.parse_args()
    config = load_config(args.config)
    run_dir = make_run_dir(config, args.config)
    py = sys.executable
    run([py, "scripts/generate_data.py", "--config", args.config, "--run-dir", str(run_dir)])
    modes = config.get("evaluation", {}).get("theta_modes", ["true", "sbi_samples"] if not args.skip_sbi else ["true"])
    needs_sbi = any(str(mode).startswith("sbi") for mode in modes)
    if not args.skip_sbi and needs_sbi:
        run([py, "scripts/train_sbi.py", "--config", args.config, "--run-dir", str(run_dir)])
    run([py, "scripts/train_svi.py", "--config", args.config, "--run-dir", str(run_dir)])
    for mode in modes:
        if args.skip_sbi and mode.startswith("sbi"):
            continue
        run([py, "scripts/run_joint_inference.py", "--config", args.config, "--run-dir", str(run_dir), "--theta-mode", mode])
        run([py, "scripts/run_coverage.py", "--config", args.config, "--run-dir", str(run_dir), "--theta-mode", mode])
    run([py, "scripts/compare_methods.py", "--run-dir", str(run_dir)])
    print(run_dir)


if __name__ == "__main__":
    main()
