#!/usr/bin/env python3
"""Run the Experiment 04 Swiss MCMC reference locally."""

from __future__ import annotations

import csv
from pathlib import Path
import shutil
import subprocess

import numpy as np
import yaml

from sbi_bayesianreproductionnumber.datasets import epidemic_config_from_mapping


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUTPUT = HERE / "outputs"
R_RUNNER = ROOT / "scripts/run_mcmc_reference.R"


def main() -> None:
    config = yaml.safe_load((HERE / "config.yaml").read_text())
    observations_path = OUTPUT / "swiss_observations.npz"
    if not observations_path.exists():
        raise FileNotFoundError(
            "first run: uv run python experiments/04_swiss_application/run.py prepare"
        )

    rscript = shutil.which("Rscript")
    if rscript is None:
        raise RuntimeError("Rscript is not installed or is not on PATH")

    with np.load(observations_path) as data:
        detections = np.rint(data["D"]).clip(min=0).astype(int)
    detections_path = OUTPUT / "mcmc_inputs/swiss_t100.csv"
    detections_path.parent.mkdir(parents=True, exist_ok=True)
    with detections_path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["D"])
        writer.writerows([[value] for value in detections])

    simulator = epidemic_config_from_mapping(config["simulator"])
    mcmc = config["mcmc"]
    print("Running local MCMC for the Swiss T=100 series", flush=True)
    subprocess.run(
        [
            rscript,
            "--vanilla",
            str(R_RUNNER),
            "--repo-root",
            str(ROOT),
            "--dataset-id",
            "swiss_t100",
            "--detections-path",
            str(detections_path),
            "--output-dir",
            str(OUTPUT / "mcmc"),
            "--latent-prior",
            "ar1",
            "--obs-model",
            "poisson",
            "--phi",
            str(simulator.phi),
            "--innovation-sigma",
            str(simulator.sigma),
            "--lam0",
            str(simulator.lam0),
            "--seed",
            str(config["seeds"]["mcmc"]),
            "--n-chains",
            str(mcmc["chains"]),
            "--cores",
            str(mcmc["cores"]),
            "--burn-in",
            str(mcmc["burn_in"]),
            "--n-samples",
            str(mcmc["retained_per_chain"]),
            "--max-retained",
            str(mcmc["max_retained"]),
            "--n-pooled",
            str(mcmc["pooled_draws"]),
        ],
        check=True,
        cwd=ROOT,
    )


if __name__ == "__main__":
    main()
