#!/usr/bin/env python3
"""Run the 30 Experiment 09 country MCMC references locally."""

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
    observations_path = OUTPUT / "eu_observations.npz"
    if not observations_path.exists():
        raise FileNotFoundError(
            "first run: uv run python experiments/09_eu_application/run.py prepare"
        )

    rscript = shutil.which("Rscript")
    if rscript is None:
        raise RuntimeError("Rscript is not installed or is not on PATH")

    with np.load(observations_path) as data:
        observations = data["D"]
        countries = data["countries"].tolist()

    simulator = epidemic_config_from_mapping(config["simulator"])
    mcmc = config["evaluation"]["mcmc"]
    for index, (country, detections) in enumerate(zip(countries, observations)):
        detections_path = OUTPUT / f"mcmc_inputs/{country}.csv"
        detections_path.parent.mkdir(parents=True, exist_ok=True)
        with detections_path.open("w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["D"])
            writer.writerows([[value] for value in detections])

        print(f"[{index + 1}/{len(countries)}] {country}", flush=True)
        subprocess.run(
            [
                rscript,
                "--vanilla",
                str(R_RUNNER),
                "--repo-root",
                str(ROOT),
                "--dataset-id",
                str(country),
                "--detections-path",
                str(detections_path),
                "--output-dir",
                str(OUTPUT / f"mcmc/{country}"),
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
                str(int(config["seeds"]["mcmc"]) + index),
                "--n-chains",
                str(mcmc["chains"]),
                "--cores",
                str(mcmc["chains"]),
                "--burn-in",
                str(mcmc["burn_in"]),
                "--n-samples",
                str(mcmc["retained_per_chain"]),
                "--n-pooled",
                str(config["evaluation"]["posterior_draws"]),
            ],
            check=True,
            cwd=ROOT,
        )


if __name__ == "__main__":
    main()
