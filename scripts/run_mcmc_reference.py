#!/usr/bin/env python3
"""Launch one multi-chain R MCMC reference fit or one row of a Slurm manifest."""

from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC = REPO_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from sbi_bayesianreproductionnumber.evaluation.mcmc import write_mcmc_series
from sbi_bayesianreproductionnumber.simulator.epidemic import simulate_epidemic_np


def parse_args() -> tuple[argparse.Namespace, list[str]]:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest")
    parser.add_argument("--task-id", type=int)
    parser.add_argument("--detections-path")
    parser.add_argument("--mean-path")
    parser.add_argument("--output-dir")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--rscript", default="Rscript")
    args, passthrough = parser.parse_known_args()
    return args, passthrough


def make_smoke_input(output_dir: Path) -> tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    n_dyn = 36 + 28 - 1
    mu = np.zeros(n_dyn)
    _, _, D = simulate_epidemic_np(
        np.zeros(2), 80.0, T=36, latent="ou",
        latent_params={"phi": 0.95, "sigma": 0.08, "mu": mu},
        rng=np.random.default_rng(71),
    )
    detections = write_mcmc_series(output_dir / "smoke_D.csv", D, "D")
    mean = write_mcmc_series(output_dir / "smoke_mu.csv", mu, "mu")
    return detections, mean


def main() -> None:
    args, passthrough = parse_args()
    command = [args.rscript, str(REPO_ROOT / "scripts" / "run_mcmc_reference.R")]
    if args.smoke:
        output_dir = Path(args.output_dir or REPO_ROOT / "results" / "smoke_mcmc_reference")
        detections, mean = make_smoke_input(output_dir)
        command += [
            "--detections-path", str(detections), "--mean-path", str(mean),
            "--output-dir", str(output_dir / "fit"), "--latent-prior", "ar1",
            "--burn-in", "5", "--n-samples", "10", "--extension", "5",
            "--max-retained", "10", "--n-chains", "2", "--cores", "2",
            "--n-pooled", "10", "--ess-threshold", "1", "--resume", "false",
        ]
    else:
        if args.manifest:
            command += ["--manifest", args.manifest]
        if args.task_id is not None:
            command += ["--task-id", str(args.task_id)]
        if args.detections_path:
            command += ["--detections-path", args.detections_path]
        if args.mean_path:
            command += ["--mean-path", args.mean_path]
        if args.output_dir:
            command += ["--output-dir", args.output_dir]
    command += passthrough
    subprocess.run(command, cwd=REPO_ROOT, check=True)


if __name__ == "__main__":
    main()
