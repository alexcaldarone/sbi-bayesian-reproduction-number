#!/usr/bin/env python3
"""Train and evaluate independent BayesFlow and CFM models at T=100--500."""

from __future__ import annotations

import argparse
import csv
from dataclasses import replace
import json
from pathlib import Path
from time import perf_counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml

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


def train(config: dict, output: Path, *, smoke: bool) -> None:
    """Optimize 2 x horizons x seeds distinct posterior models."""

    timing_rows = []
    for horizon in config["evaluation"]["horizons"]:
        batch = load_epidemic_batch(dataset_path(output, horizon, "training"))
        for seed in config["training"]["seeds"]:
            bayesflow_settings, cfm_settings = training_settings(config, horizon, int(seed), smoke=smoke)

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
            timing_rows.append({"T": horizon, "seed": seed, "method": "bayesflow", "training_seconds": seconds})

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
            timing_rows.append({"T": horizon, "seed": seed, "method": "cfm", "training_seconds": seconds})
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


def selected_rows(rows, target: str, metric: str, method: str):
    return sorted(
        [row for row in rows if row["target"] == target and row["metric"] == metric and row["method"] == method],
        key=lambda row: int(row["T"]),
    )


def render(config: dict, output: Path) -> None:
    rows = list(csv.DictReader((output / "horizon_metrics.csv").open()))
    fig, axes = plt.subplots(2, 2, figsize=(9, 7))
    for column, target in enumerate(("L", "log1p_I")):
        for row_index, metric in enumerate(("rmse", "coverage90")):
            ax = axes[row_index, column]
            for method, label in (("bayesflow", "BayesFlow"), ("cfm", "CFM")):
                selected = selected_rows(rows, target, metric, method)
                ax.errorbar(
                    [int(row["T"]) for row in selected],
                    [float(row["estimate"]) for row in selected],
                    yerr=[float(row["standard_error"]) for row in selected],
                    marker="o",
                    label=label,
                )
            if metric == "coverage90":
                ax.axhline(0.9, color="0.3", linestyle="--", linewidth=1)
            ax.set(xlabel="T", ylabel=metric, title=target)
            ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(output / "posterior_recovery_by_horizon.pdf", bbox_inches="tight")
    fig.savefig(output / "accuracy_vs_horizon_regular.pdf", bbox_inches="tight")
    fig.savefig(output / "smoke_preview.pdf", bbox_inches="tight")
    plt.close(fig)

    training = list(csv.DictReader((output / "training_times.csv").open()))
    inference = list(csv.DictReader((output / "inference_times.csv").open()))
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.7))
    for method, label in (("bayesflow", "BayesFlow"), ("cfm", "CFM")):
        horizons = config["evaluation"]["horizons"]
        axes[0].plot(horizons, [np.mean([float(row["training_seconds"]) for row in training if row["method"] == method and int(row["T"]) == T]) for T in horizons], "o-", label=label)
        axes[1].plot(horizons, [np.mean([float(row["seconds_per_case"]) for row in inference if row["method"] == method and int(row["T"]) == T]) for T in horizons], "o-", label=label)
    axes[0].set(xlabel="T", ylabel="training seconds")
    axes[1].set(xlabel="T", ylabel="inference seconds / case")
    for ax in axes:
        ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(output / "compute_vs_horizon.pdf", bbox_inches="tight")
    plt.close(fig)

    # The T=308 panel is a direct-model summary; rolling results are produced by Experiment 05.
    comparison_horizon = 308 if 308 in config["evaluation"]["horizons"] else config["evaluation"]["horizons"][-1]
    fig, ax = plt.subplots(figsize=(6, 3.5))
    values = []
    for method in ("bayesflow", "cfm"):
        selected = [row for row in rows if int(row["T"]) == comparison_horizon and row["method"] == method and row["target"] == "L" and row["metric"] == "rmse"]
        values.append(float(selected[0]["estimate"]))
    ax.bar(("BayesFlow", "CFM"), values)
    ax.set(ylabel="L RMSE", title=f"Direct posterior comparison at T={comparison_horizon}")
    fig.tight_layout()
    fig.savefig(output / "swiss_T0308_direct_vs_rolling_by_method_with_mcmc.pdf", bbox_inches="tight")
    plt.close(fig)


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
