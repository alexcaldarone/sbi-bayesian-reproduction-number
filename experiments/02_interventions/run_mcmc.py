#!/usr/bin/env python3
"""Run the Experiment 02 matched MCMC reference locally."""

from __future__ import annotations

import csv
from pathlib import Path
import shutil
import subprocess

import numpy as np
import yaml

from sbi_bayesianreproductionnumber.datasets import (
    epidemic_config_from_mapping,
    load_epidemic_batch,
)
from sbi_bayesianreproductionnumber.simulator.scripted import (
    make_intervention_mean_curve,
)


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUTPUT = HERE / "outputs"
R_RUNNER = ROOT / "scripts/run_mcmc_reference.R"


def write_column(path: Path, name: str, values: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow([name])
        writer.writerows([[value] for value in values])


def main() -> None:
    config = yaml.safe_load((HERE / "config.yaml").read_text())
    dataset_path = OUTPUT / "datasets/O4.npz"
    if not dataset_path.exists():
        raise FileNotFoundError(
            "first run: uv run python experiments/02_interventions/run.py prepare"
        )

    rscript = shutil.which("Rscript")
    if rscript is None:
        raise RuntimeError("Rscript is not installed or is not on PATH")

    simulator = epidemic_config_from_mapping(config["simulator"])
    batch = load_epidemic_batch(dataset_path)
    scenario = config["evaluation"]["scenarios"]["O4"]
    mean = make_intervention_mean_curve(
        simulator.n_dyn,
        int(config["evaluation"]["change_day"]) + simulator.k_m - 1,
        mu_pre=float(np.log(scenario["R_pre"])),
        delta=float(np.log(scenario["R_pre"]) - np.log(scenario["R_post"])),
        ramp=int(scenario["ramp"]),
        mode=str(scenario["mode"]),
        hold=int(scenario.get("hold", 14)),
        decay=int(scenario.get("decay", 14)),
    )
    detections_path = OUTPUT / "mcmc_inputs/O4_case_000.csv"
    mean_path = OUTPUT / "mcmc_inputs/O4_mean.csv"
    write_column(detections_path, "D", batch.D[0])
    write_column(mean_path, "mu", mean)

    mcmc = config["mcmc"]
    output_dir = OUTPUT / "mcmc/O4_case_000"
    print("Running local MCMC for O4 case 000", flush=True)
    subprocess.run(
        [
            rscript,
            "--vanilla",
            str(R_RUNNER),
            "--repo-root",
            str(ROOT),
            "--dataset-id",
            "O4_case_000",
            "--detections-path",
            str(detections_path),
            "--mean-path",
            str(mean_path),
            "--output-dir",
            str(output_dir),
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
