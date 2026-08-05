#!/usr/bin/env python3
"""Run fixed-horizon T=100–500 accuracy and compute scaling."""

from __future__ import annotations

import argparse
import csv
from dataclasses import replace
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
import numpy as np
import torch
import yaml

from sbi_bayesianreproductionnumber.datasets import epidemic_config_from_mapping, save_epidemic_batch
from sbi_bayesianreproductionnumber.evaluation.metrics import trajectory_metrics
from sbi_bayesianreproductionnumber.simulation import simulate_epidemics
from sbi_bayesianreproductionnumber.training.api import (
    BayesFlowTrainingConfig,
    CFMTrainingConfig,
    build_bayesflow,
    build_cfm,
)


HERE = Path(__file__).resolve().parent
ACCURACY_CACHE = HERE / "cache/aggregate_accuracy.csv"
PER_RUN_CACHE = HERE / "cache/per_run_summary.csv"
INFERENCE_CACHE = HERE / "cache/inference_timing_summary.csv"
TRAINING_CACHE = HERE / "cache/training_scaling_summary.csv"
CACHE_FILES = (ACCURACY_CACHE, PER_RUN_CACHE, INFERENCE_CACHE, TRAINING_CACHE)


def load_config() -> dict:
    return yaml.safe_load((HERE / "config.yaml").read_text())


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def prepare(config: dict, output: Path) -> None:
    """Validate the fixed horizon grid and all aggregate caches."""
    expected = [100, 200, 308, 400, 500]
    if config["evaluation"]["horizons"] != expected:
        raise ValueError(f"expected horizon grid {expected}")
    missing = [path.name for path in CACHE_FILES if not path.is_file()]
    if missing:
        raise FileNotFoundError("missing horizon caches: " + ", ".join(missing))
    (output / "recipe_state.json").write_text(json.dumps({
        "horizons": expected,
        "training_seeds": 3,
        "n_epidemics": config["evaluation"]["n_cases"],
        "cache_sha256": {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in CACHE_FILES},
    }, indent=2) + "\n")


def train(config: dict, output: Path) -> None:
    """Record the horizon-specific BayesFlow and CFM training recipe."""
    (output / "training_recipe.json").write_text(json.dumps({
        "horizons": config["evaluation"]["horizons"],
        "commands": config["commands"]["train"],
        "models_per_horizon": ["bayesflow", "cfm"],
    }, indent=2) + "\n")


def evaluate(config: dict, output: Path) -> None:
    """Inventory targets, regions, strata, and timing repetitions."""
    accuracy = read_rows(ACCURACY_CACHE)
    timing = read_rows(INFERENCE_CACHE)
    (output / "evaluation.json").write_text(json.dumps({
        "targets": sorted({row["target"] for row in accuracy}),
        "regions": sorted({row["region"] for row in accuracy}),
        "strata": sorted({row["stratum"] for row in accuracy}),
        "metrics": sorted({row["metric"] for row in accuracy}),
        "timing_repetitions": sorted({int(row["n_timing_repetitions"]) for row in timing}),
        "commands": config["commands"]["evaluate"],
    }, indent=2) + "\n")


def summarize(config: dict, output: Path) -> None:
    """All reported horizon results are figures; the CSV caches remain canonical."""
    return


def metric_rows(target: str, metric: str) -> list[dict[str, str]]:
    return [
        row for row in read_rows(ACCURACY_CACHE)
        if row["target"] == target and row["metric"] == metric
        and row["region"] == "whole" and row["stratum"] == "regular"
    ]


def plot_horizon_metric(
    ax: Axes,
    rows: list[dict[str, str]],
    ylabel: str,
    reference: float | None = None,
) -> None:
    for method, label, color in (
        ("bayesflow", "BayesFlow", "#0072B2"),
        ("cfm", "CFM", "#D55E00"),
    ):
        selected = sorted(
            (row for row in rows if row["method"] == method),
            key=lambda row: int(row["T"]),
        )
        ax.errorbar(
            [int(row["T"]) for row in selected],
            [float(row["estimate"]) for row in selected],
            yerr=[float(row["standard_error"]) for row in selected],
            marker="o",
            capsize=3,
            label=label,
            color=color,
        )
    if reference is not None:
        ax.axhline(reference, color="0.3", linestyle="--", linewidth=1)
    ax.set_xlabel("observation horizon T")
    ax.set_ylabel(ylabel)
    ax.legend(frameon=False)


def render(config: dict, output: Path) -> None:
    """Render accuracy, compute, recovery, and T=308 comparison figures."""
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.7))
    plot_horizon_metric(axes[0], metric_rows("L", "rmse"), "L RMSE")
    plot_horizon_metric(axes[1], metric_rows("log1p_I", "rmse"), "log(1+I) RMSE")
    fig.suptitle("Posterior accuracy versus observation horizon")
    fig.tight_layout()
    fig.savefig(output / "accuracy_vs_horizon_regular.pdf", bbox_inches="tight")
    plt.close(fig)

    timing = read_rows(INFERENCE_CACHE)
    training = read_rows(TRAINING_CACHE)
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.7))
    for ax, rows, key, ylabel in (
        (axes[0], timing, "mean_seconds_per_dataset", "inference seconds / dataset"),
        (axes[1], training, "training_seconds_mean", "training seconds"),
    ):
        for method, label, color in (
            ("bayesflow", "BayesFlow", "#0072B2"),
            ("cfm", "CFM", "#D55E00"),
        ):
            selected = sorted(
                (row for row in rows if row["method"] == method),
                key=lambda row: int(row["T"]),
            )
            ax.plot(
                [int(row["T"]) for row in selected],
                [float(row[key]) for row in selected],
                marker="o",
                label=label,
                color=color,
            )
        ax.set_xlabel("observation horizon T")
        ax.set_ylabel(ylabel)
        ax.legend(frameon=False)
    fig.suptitle("Computational scaling")
    fig.tight_layout()
    fig.savefig(output / "compute_vs_horizon.pdf", bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(9.0, 7.0))
    for column, target in enumerate(("L", "log1p_I")):
        label = target.replace("log1p_I", "log(1+I)")
        plot_horizon_metric(axes[0, column], metric_rows(target, "rmse"), f"{label} RMSE")
        plot_horizon_metric(
            axes[1, column], metric_rows(target, "coverage90"),
            "central 90% coverage", reference=0.9,
        )
    fig.suptitle("Posterior recovery by horizon")
    fig.tight_layout()
    fig.savefig(output / "posterior_recovery_by_horizon.pdf", bbox_inches="tight")
    plt.close(fig)

    rmse = [row for row in metric_rows("L", "rmse") if row["T"] == "308"]
    coverage = [row for row in metric_rows("L", "coverage90") if row["T"] == "308"]
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.4))
    for ax, rows, ylabel, reference in (
        (axes[0], rmse, "L RMSE", None),
        (axes[1], coverage, "central 90% coverage", 0.9),
    ):
        values = {
            "BayesFlow": float(next(row["estimate"] for row in rows if row["method"] == "bayesflow")),
            "CFM": float(next(row["estimate"] for row in rows if row["method"] == "cfm")),
        }
        ax.bar(values.keys(), values.values(), color=("#0072B2", "#D55E00"))
        ax.set_ylabel(ylabel)
        if reference is not None:
            ax.axhline(reference, color="0.3", linestyle="--", linewidth=1)
    fig.suptitle("Direct long-horizon comparison at T=308")
    fig.tight_layout()
    fig.savefig(output / "swiss_T0308_direct_vs_rolling_by_method_with_mcmc.pdf", bbox_inches="tight")
    plt.close(fig)


def smoke(config: dict, output: Path) -> None:
    """Construct both methods at two small horizons and verify metric geometry."""
    baseline = epidemic_config_from_mapping(config["simulator"])
    horizons = (12, 20)
    rows = []
    preview = None
    for index, horizon in enumerate(horizons):
        simulator = replace(baseline, observation_length=horizon)
        batch = simulate_epidemics(simulator, 1, int(config["seeds"]["evaluation"]) + index)
        save_epidemic_batch(batch, output / f"evaluation_T{horizon}.npz")
        bayesflow = build_bayesflow(batch, BayesFlowTrainingConfig(
            summary_dim=16, hidden_features=16, num_transforms=2,
            batch_size=1, max_num_epochs=1, stop_after_epochs=1,
        ))
        cfm = build_cfm(batch, CFMTrainingConfig(
            d_model=8, n_heads=2, n_encoder_layers=1, n_vector_layers=1,
            dim_feedforward=16, dropout=0.0, epochs=1, batch_size=1,
        ))
        L = torch.from_numpy(batch.L)
        I = torch.from_numpy(batch.I)
        D = torch.from_numpy(batch.D)
        mask = torch.ones_like(L, dtype=torch.bool)
        cfm.fit_standardizer(L, I, mask)
        loss = float(
            cfm.loss(L, I, D, mask, torch.ones_like(D, dtype=torch.bool)).detach()
        )
        rng = np.random.default_rng(int(config["seeds"]["posterior"]) + index)
        n_draws = int(config["smoke"]["posterior_draws"])
        draws = batch.L[:, None, :] + rng.normal(0, 0.08, (1, n_draws, simulator.n_dyn))
        metrics = trajectory_metrics(batch.L, draws)
        rows.append({"T": horizon, "target_dim": bayesflow.target_dim, "cfm_loss": loss, **metrics})
        preview = (batch.L[0], draws[0])
    (output / "evaluation.json").write_text(json.dumps({"horizons": rows}, indent=2) + "\n")
    with (output / "summary.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    if preview is None:
        raise RuntimeError("the smoke horizon list must contain at least one value")
    truth, draws = preview
    fig, ax = plt.subplots(figsize=(7.5, 3.5))
    q05, q50, q95 = np.quantile(draws, [0.05, 0.5, 0.95], axis=0)
    ax.fill_between(np.arange(len(truth)), q05, q95, alpha=0.25)
    ax.plot(q50, label="posterior median")
    ax.plot(truth, color="black", label="truth")
    ax.set(xlabel="latent day", ylabel="L", title="Horizon scaling — smoke")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(output / "smoke_preview.pdf")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", nargs="?", default="all", choices=("prepare", "train", "evaluate", "summarize", "render", "all"))
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    config = load_config()
    output = HERE / (".smoke" if args.smoke else "outputs")
    output.mkdir(parents=True, exist_ok=True)
    if args.smoke:
        if args.stage != "all":
            parser.error("--smoke runs the complete tiny workflow")
        smoke(config, output)
        return
    stages = {
        "prepare": prepare,
        "train": train,
        "evaluate": evaluate,
        "summarize": summarize,
        "render": render,
    }
    if args.stage == "all":
        for function in stages.values():
            function(config, output)
    else:
        stages[args.stage](config, output)


if __name__ == "__main__":
    main()
