#!/usr/bin/env python3
"""Benchmark posterior sampling for the three models trained in Experiment 01."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import yaml

from sbi_bayesianreproductionnumber.datasets import (
    epidemic_config_from_mapping,
    load_epidemic_batch,
    save_epidemic_batch,
)
from sbi_bayesianreproductionnumber.posterior import load_posterior
from sbi_bayesianreproductionnumber.simulation import simulate_epidemics


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def load_config() -> dict:
    return yaml.safe_load((HERE / "config.yaml").read_text())


def baseline_directory(smoke: bool) -> Path:
    return ROOT / "experiments/01_paired_recovery" / (".smoke" if smoke else "outputs")


def checkpoints(smoke: bool) -> dict[str, Path]:
    directory = baseline_directory(smoke) / "checkpoints"
    result = {
        "bayesflow_cnn_lstm": directory / "bayesflow_cnn_lstm.pkl",
        "bayesflow_transformer": directory / "bayesflow_transformer.pkl",
        "cfm": directory / "cfm.pt",
    }
    missing = [str(path) for path in result.values() if not path.exists()]
    if missing:
        mode = " --smoke" if smoke else ""
        raise FileNotFoundError(
            f"first run python experiments/01_paired_recovery/run.py all{mode}; missing {missing}"
        )
    return result


def prepare(config: dict, output: Path, *, smoke: bool) -> None:
    simulator = epidemic_config_from_mapping(config["simulator"])
    n_cases = int(config["smoke"]["n_cases"] if smoke else config["evaluation"]["n_cases"])
    batch = simulate_epidemics(simulator, n_cases, int(config["seeds"]["evaluation"]))
    save_epidemic_batch(batch, output / "benchmark_data.npz")


def synchronize(device: str) -> None:
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()


def evaluate(config: dict, output: Path, *, smoke: bool) -> None:
    """Time only posterior draws; loading and preprocessing remain outside the region."""

    batch = load_epidemic_batch(output / "benchmark_data.npz")
    evaluation = config["smoke"] if smoke else config["evaluation"]
    draws = int(evaluation["posterior_draws"])
    repeats = int(evaluation["repeats"])
    steps = int(evaluation["cfm_ode_steps"])
    device = "cpu" if smoke else str(config["evaluation"]["device"])
    rows = []
    for method, checkpoint in checkpoints(smoke).items():
        posterior = load_posterior(
            checkpoint,
            expected_config=batch.config,
            compatibility="strict",
            device=device,
        )
        # One untimed warm-up makes CUDA kernel initialization explicit.
        posterior.sample(batch.D[:1], min(draws, 4), n_steps=steps)
        for repeat in range(repeats):
            synchronize(device)
            started = perf_counter()
            posterior.sample(batch.D, draws, n_steps=steps)
            synchronize(device)
            seconds = perf_counter() - started
            rows.append({
                "method": method,
                "repeat": repeat,
                "n_cases": len(batch),
                "draws_per_case": draws,
                "seconds": seconds,
                "seconds_per_case": seconds / len(batch),
                "device": device,
            })
    path = output / "runtime_repeats.csv"
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def summarize(config: dict, output: Path, *, smoke: bool) -> None:
    rows = list(csv.DictReader((output / "runtime_repeats.csv").open()))
    training_path = baseline_directory(smoke) / "training_metrics.json"
    training_seconds = json.loads(training_path.read_text())["training_seconds"]
    summary = []
    for method in ("bayesflow_cnn_lstm", "bayesflow_transformer", "cfm"):
        values = np.asarray([float(row["seconds_per_case"]) for row in rows if row["method"] == method])
        summary.append({
            "method": method,
            "training_seconds": training_seconds[method],
            "inference_seconds_per_case_mean": values.mean(),
            "inference_seconds_per_case_sd": values.std(ddof=1) if values.size > 1 else 0.0,
            "repeats": values.size,
        })
    path = output / "computational_cost.csv"
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=summary[0].keys())
        writer.writeheader()
        writer.writerows(summary)
    (output / "summary.csv").write_text(path.read_text())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", nargs="?", default="all", choices=("prepare", "evaluate", "summarize", "all"))
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    config = load_config()
    if args.smoke:
        config["simulator"]["observation_length"] = 12
    output = HERE / (".smoke" if args.smoke else "outputs")
    output.mkdir(parents=True, exist_ok=True)
    stages = {
        "prepare": lambda: prepare(config, output, smoke=args.smoke),
        "evaluate": lambda: evaluate(config, output, smoke=args.smoke),
        "summarize": lambda: summarize(config, output, smoke=args.smoke),
    }
    if args.stage == "all":
        for function in stages.values():
            function()
    else:
        stages[args.stage]()


if __name__ == "__main__":
    main()
