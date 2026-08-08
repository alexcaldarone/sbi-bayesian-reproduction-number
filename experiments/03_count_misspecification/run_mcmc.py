#!/usr/bin/env python3
"""Run all Experiment 03 assumed and oracle MCMC fits locally."""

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
from sbi_bayesianreproductionnumber.simulator.latent_process import prior_mean_curve


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUTPUT = HERE / "outputs"
R_RUNNER = ROOT / "scripts/run_mcmc_reference.R"


def settings(config: dict) -> list[tuple[str, float | None]]:
    return [("poisson", None)] + [
        (f"gamma_{gamma:g}", float(gamma))
        for gamma in config["evaluation"]["gamma_grid"]
    ]


def write_column(path: Path, name: str, values: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow([name])
        writer.writerows([[value] for value in values])


def run_fit(
    rscript: str,
    config: dict,
    detections_path: Path,
    mean_path: Path,
    output_dir: Path,
    dataset_id: str,
    case: int,
    *,
    obs_model: str,
    gamma: float | None,
) -> None:
    simulator = epidemic_config_from_mapping(config["simulator"])
    mcmc = config["mcmc"]
    command = [
        rscript,
        "--vanilla",
        str(R_RUNNER),
        "--repo-root",
        str(ROOT),
        "--dataset-id",
        dataset_id,
        "--detections-path",
        str(detections_path),
        "--mean-path",
        str(mean_path),
        "--output-dir",
        str(output_dir),
        "--latent-prior",
        "ar1",
        "--obs-model",
        obs_model,
        "--phi",
        str(simulator.phi),
        "--innovation-sigma",
        str(simulator.sigma),
        "--lam0",
        str(simulator.lam0),
        "--seed",
        str(int(config["seeds"]["mcmc"]) + case),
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
    ]
    if gamma is not None:
        command.extend(["--gamma", str(gamma)])
    subprocess.run(command, check=True, cwd=ROOT)


def main() -> None:
    config = yaml.safe_load((HERE / "config.yaml").read_text())
    rscript = shutil.which("Rscript")
    if rscript is None:
        raise RuntimeError("Rscript is not installed or is not on PATH")

    batches = {}
    for name, _ in settings(config):
        path = OUTPUT / f"datasets/{name}.npz"
        if not path.exists():
            raise FileNotFoundError(
                "first run: uv run python "
                "experiments/03_count_misspecification/run.py prepare"
            )
        batches[name] = load_epidemic_batch(path)

    simulator = epidemic_config_from_mapping(config["simulator"])
    mean_path = OUTPUT / "mcmc_inputs/mu.csv"
    write_column(
        mean_path,
        "mu",
        prior_mean_curve(simulator.mean_kind, simulator.n_dyn),
    )

    total = sum(
        len(batches[name]) * (2 if gamma is not None else 1)
        for name, gamma in settings(config)
    )
    current = 0
    for name, generating_gamma in settings(config):
        for case, detections in enumerate(batches[name].D):
            detections_path = OUTPUT / f"mcmc_inputs/{name}_{case:03d}.csv"
            write_column(detections_path, "D", detections)

            current += 1
            print(
                f"[{current}/{total}] {name} case {case:03d}, assumed Poisson",
                flush=True,
            )
            run_fit(
                rscript,
                config,
                detections_path,
                mean_path,
                OUTPUT / f"mcmc/assumed_poisson/{name}/{case:03d}",
                f"{name}_{case:03d}_assumed_poisson",
                case,
                obs_model="poisson",
                gamma=None,
            )

            if generating_gamma is not None:
                current += 1
                print(
                    f"[{current}/{total}] {name} case {case:03d}, oracle NegBin",
                    flush=True,
                )
                run_fit(
                    rscript,
                    config,
                    detections_path,
                    mean_path,
                    OUTPUT / f"mcmc/oracle_negbin/{name}/{case:03d}",
                    f"{name}_{case:03d}_oracle_negbin",
                    case,
                    obs_model="negbin",
                    gamma=generating_gamma,
                )


if __name__ == "__main__":
    main()
