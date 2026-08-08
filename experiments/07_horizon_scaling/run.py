#!/usr/bin/env python3
"""Train and evaluate independent BayesFlow and CFM models at T=100--500."""

from __future__ import annotations

import argparse
import csv
from dataclasses import replace
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import yaml

from plot import render_paper_figures

from sbi_bayesianreproductionnumber.datasets import (
    epidemic_config_from_mapping,
    load_epidemic_batch,
    save_epidemic_batch,
)
from sbi_bayesianreproductionnumber.posterior import (
    build_checkpoint_metadata,
    evaluate_posterior,
    load_posterior,
    save_posterior,
)
from sbi_bayesianreproductionnumber.simulation import simulate_epidemics
from sbi_bayesianreproductionnumber.training.api import (
    BayesFlowTrainingConfig,
    CFMTrainingConfig,
    train_bayesflow,
    train_cfm,
)


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def load_config() -> dict:
    return yaml.safe_load((HERE / "config.yaml").read_text())


def smoke_config(config: dict) -> dict:
    config = json.loads(json.dumps(config))
    smoke = config["smoke"]
    config["evaluation"]["horizons"] = smoke["horizons"]
    config["training"]["seeds"] = smoke["training_seeds"]
    config["training"]["n_simulations"] = smoke["n_simulations"]
    config["evaluation"]["n_cases"] = smoke["n_cases"]
    config["evaluation"]["posterior_draws"] = smoke["posterior_draws"]
    config["evaluation"]["cfm_ode_steps"] = smoke["cfm_ode_steps"]
    return config


def dataset_path(output: Path, horizon: int, split: str) -> Path:
    return output / f"datasets/T{horizon:04d}_{split}.npz"


def checkpoint_path(output: Path, horizon: int, method: str, seed: int) -> Path:
    extension = ".pkl" if method == "bayesflow" else ".pt"
    return output / f"checkpoints/T{horizon:04d}/{method}_seed{seed}{extension}"


def prepare(config: dict, output: Path) -> None:
    """Simulate one frozen training and test dataset for every horizon."""

    base = epidemic_config_from_mapping(config["simulator"])
    for index, horizon in enumerate(config["evaluation"]["horizons"]):
        simulator = replace(base, observation_length=int(horizon))
        training = simulate_epidemics(
            simulator,
            int(config["training"]["n_simulations"]),
            int(config["seeds"]["simulation"]) + index * 10_000,
        )
        evaluation = simulate_epidemics(
            simulator,
            int(config["evaluation"]["n_cases"]),
            int(config["seeds"]["evaluation"]) + index * 10_000,
        )
        save_epidemic_batch(training, dataset_path(output, horizon, "training"))
        save_epidemic_batch(evaluation, dataset_path(output, horizon, "evaluation"))


def training_settings(config: dict, horizon: int, seed: int, *, smoke: bool):
    bayesflow = BayesFlowTrainingConfig(**{**config["bayesflow"], "seed": seed})
    physical_batch = 128 if horizon <= 100 else 64 if horizon <= 200 else 32 if horizon <= 308 else 16 if horizon <= 400 else 8
    cfm = CFMTrainingConfig(**{
        **config["cfm"],
        "seed": seed,
        "physical_batch_size": physical_batch,
    })
    if smoke:
        bayesflow = replace(
            bayesflow,
            summary_dim=8,
            cnn_branch_channels=2,
            lstm_hidden=4,
            lstm_layers=1,
            hidden_features=8,
            num_transforms=2,
            batch_size=4,
            max_num_epochs=1,
            stop_after_epochs=1,
            device="cpu",
        )
        cfm = replace(
            cfm,
            d_model=8,
            n_heads=2,
            n_encoder_layers=1,
            n_vector_layers=1,
            dim_feedforward=16,
            dropout=0.0,
            epochs=1,
            batch_size=4,
            physical_batch_size=4,
            device="cpu",
        )
    return bayesflow, cfm


def trainable_parameters(model) -> int:
    """Count the optimized module parameters for the compute figure."""

    candidate = getattr(model, "posterior", model)
    candidate = getattr(candidate, "posterior_estimator", candidate)
    return int(sum(
        parameter.numel()
        for parameter in candidate.parameters()
        if parameter.requires_grad
    ))


def reset_peak_memory(device: str) -> None:
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()


def peak_memory(device: str) -> int:
    if device.startswith("cuda") and torch.cuda.is_available():
        return int(torch.cuda.max_memory_allocated())
    return 0


def train(config: dict, output: Path, *, smoke: bool) -> None:
    """Optimize 2 x horizons x seeds distinct posterior models."""

    timing_rows = []
    for horizon in config["evaluation"]["horizons"]:
        batch = load_epidemic_batch(dataset_path(output, horizon, "training"))
        for seed in config["training"]["seeds"]:
            bayesflow_settings, cfm_settings = training_settings(config, horizon, int(seed), smoke=smoke)

            reset_peak_memory(bayesflow_settings.device)
            started = perf_counter()
            bayesflow = train_bayesflow(batch, bayesflow_settings)
            seconds = perf_counter() - started
            checkpoint = checkpoint_path(output, horizon, "bayesflow", seed)
            save_posterior(
                bayesflow,
                checkpoint,
                build_checkpoint_metadata(
                    method="bayesflow",
                    architecture="fixed_horizon_cnn_lstm_maf",
                    simulator=batch.config,
                    seed=seed,
                    training={**bayesflow_settings.to_dict(), "n_simulations": len(batch)},
                ),
            )
            timing_rows.append({
                "T": horizon,
                "seed": seed,
                "method": "bayesflow",
                "training_seconds": seconds,
                "trainable_parameters": trainable_parameters(bayesflow),
                "peak_gpu_memory_bytes": peak_memory(bayesflow_settings.device),
            })

            reset_peak_memory(cfm_settings.device)
            started = perf_counter()
            cfm = train_cfm(batch, cfm_settings)
            seconds = perf_counter() - started
            checkpoint = checkpoint_path(output, horizon, "cfm", seed)
            save_posterior(
                cfm,
                checkpoint,
                build_checkpoint_metadata(
                    method="flow_matching",
                    architecture="fixed_horizon_transformer_vector_field",
                    simulator=batch.config,
                    seed=seed,
                    training={**cfm_settings.to_dict(), "n_simulations": len(batch)},
                ),
            )
            timing_rows.append({
                "T": horizon,
                "seed": seed,
                "method": "cfm",
                "training_seconds": seconds,
                "trainable_parameters": trainable_parameters(cfm),
                "peak_gpu_memory_bytes": peak_memory(cfm_settings.device),
            })
    with (output / "training_times.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=timing_rows[0].keys())
        writer.writeheader()
        writer.writerows(timing_rows)


def evaluate(config: dict, output: Path) -> None:
    """Reload every horizon checkpoint and evaluate on the corresponding test set."""

    draws = int(config["evaluation"]["posterior_draws"])
    steps = int(config["evaluation"]["cfm_ode_steps"])
    timing_rows = []
    for horizon in config["evaluation"]["horizons"]:
        batch = load_epidemic_batch(dataset_path(output, horizon, "evaluation"))
        for seed in config["training"]["seeds"]:
            for method in ("bayesflow", "cfm"):
                posterior = load_posterior(
                    checkpoint_path(output, horizon, method, seed),
                    expected_config=batch.config,
                )
                started = perf_counter()
                result = evaluate_posterior(
                    posterior,
                    batch,
                    n_samples=draws,
                    interval_level=float(config["evaluation"]["interval_level"]),
                    n_steps=steps,
                )
                seconds = perf_counter() - started
                path = output / f"evaluations/T{horizon:04d}/{method}_seed{seed}.json"
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps(result.to_dict(), indent=2) + "\n")
                timing_rows.append({
                    "T": horizon,
                    "seed": seed,
                    "method": method,
                    "inference_seconds": seconds,
                    "seconds_per_case": seconds / len(batch),
                })
                if horizon == 308 and seed == config["training"]["seeds"][0]:
                    swiss_path = ROOT / "experiments/05_long_period_rolling/outputs/swiss_long_observations.npz"
                    if swiss_path.exists():
                        with np.load(swiss_path) as swiss:
                            observations = swiss["D"]
                            observed_dates = swiss["dates"]
                        if observations.size != horizon:
                            raise ValueError(
                                f"Swiss series has T={observations.size}; expected {horizon}"
                            )
                        samples = posterior.sample(observations, draws, n_steps=steps)
                        latent_start = np.datetime64(str(observed_dates[0])) - np.timedelta64(
                            batch.config.k_m - 1, "D"
                        )
                        latent_dates = latent_start + np.arange(batch.config.n_dyn)
                        np.savez_compressed(
                            output / f"swiss_direct_{method}.npz",
                            dates=latent_dates.astype(str),
                            R=np.quantile(np.exp(samples.L[0]), [0.05, 0.5, 0.95], axis=0),
                            I=np.quantile(samples.I[0], [0.05, 0.5, 0.95], axis=0),
                        )
    with (output / "inference_times.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=timing_rows[0].keys())
        writer.writeheader()
        writer.writerows(timing_rows)


def summarize(config: dict, output: Path) -> None:
    """Aggregate metrics over the declared independent training seeds."""

    rows = []
    for horizon in config["evaluation"]["horizons"]:
        for method in ("bayesflow", "cfm"):
            payloads = [
                json.loads((output / f"evaluations/T{horizon:04d}/{method}_seed{seed}.json").read_text())
                for seed in config["training"]["seeds"]
            ]
            for target in ("L", "log1p_I"):
                for metric in ("rmse", "crps", "coverage90", "width90"):
                    values = np.asarray([item["summary_metrics"][target][metric] for item in payloads])
                    rows.append({
                        "T": horizon,
                        "method": method,
                        "target": target,
                        "metric": metric,
                        "estimate": values.mean(),
                        "standard_error": values.std(ddof=1) / np.sqrt(values.size) if values.size > 1 else 0.0,
                        "n_training_seeds": values.size,
                    })
    path = output / "horizon_metrics.csv"
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    (output / "summary.csv").write_text(path.read_text())


def render(config: dict, output: Path) -> None:
    """Render the four distinct scaling figures included in the paper."""

    rolling_output = ROOT / "experiments/05_long_period_rolling/outputs"
    render_paper_figures(config, output, rolling_output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", nargs="?", default="all", choices=("prepare", "train", "evaluate", "summarize", "render", "all"))
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    config = smoke_config(load_config()) if args.smoke else load_config()
    output = HERE / (".smoke" if args.smoke else "outputs")
    output.mkdir(parents=True, exist_ok=True)
    stages = {
        "prepare": lambda: prepare(config, output),
        "train": lambda: train(config, output, smoke=args.smoke),
        "evaluate": lambda: evaluate(config, output),
        "summarize": lambda: summarize(config, output),
        "render": lambda: render(config, output),
    }
    if args.stage == "all":
        for function in stages.values():
            function()
    else:
        stages[args.stage]()


if __name__ == "__main__":
    main()
