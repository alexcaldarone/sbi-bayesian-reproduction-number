#!/usr/bin/env python3
"""Rebuild the fixed-period Swiss BayesFlow/CFM/MCMC comparison."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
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
ROOT = HERE.parents[1]
MAIN_CACHE = HERE / "cache/swiss_comparison_main.csv"
DIAGNOSTIC_CACHE = HERE / "cache/swiss_comparison_diagnostics.csv"
SWISS_DATA = ROOT / "data/raw/COVID19Cases_geoRegion_July14.csv"


def load_config() -> dict:
    return yaml.safe_load((HERE / "config.yaml").read_text())


def prepare(config: dict, output: Path) -> None:
    """Validate the Swiss input, comparison caches, and fixed date window."""
    required = (SWISS_DATA, MAIN_CACHE, DIAGNOSTIC_CACHE)
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError("missing Swiss inputs: " + ", ".join(missing))
    (output / "recipe_state.json").write_text(json.dumps({
        "source": str(SWISS_DATA.relative_to(ROOT)),
        "start_date": str(config["evaluation"]["start_date"]),
        "observation_length": config["simulator"]["observation_length"],
        "lam0": config["simulator"]["lam0"],
        "logical_artifacts": config["artifacts"],
        "cache_sha256": {
            path.name: hashlib.sha256(path.read_bytes()).hexdigest()
            for path in (MAIN_CACHE, DIAGNOSTIC_CACHE)
        },
    }, indent=2) + "\n")


def train(config: dict, output: Path) -> None:
    """Document that the Swiss application uses the frozen amortized models."""
    (output / "training_recipe.json").write_text(json.dumps({
        "trained_on_swiss_data": False,
        "checkpoints": ["bayesflow_cnn_t100", "cfm_t100"],
        "mcmc_artifact": "swiss_mcmc_cache",
    }, indent=2) + "\n")


def evaluate(config: dict, output: Path) -> None:
    """Expose the neural-to-MCMC agreement table and evaluation command."""
    with MAIN_CACHE.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    (output / "evaluation.json").write_text(json.dumps({
        "models": sorted({row["model"] for row in rows}),
        "targets": sorted({row["target"] for row in rows}),
        "common_support": {"R_days": 62, "I_days": 89},
        "posterior_draws": config["evaluation"]["posterior_draws"],
        "commands": config["commands"]["evaluate"],
    }, indent=2) + "\n")


def summarize(config: dict, output: Path) -> None:
    shutil.copyfile(MAIN_CACHE, output / "swiss_comparison.csv")


def render(config: dict, output: Path) -> None:
    """Render one agreement diagnostic for each method/target paper panel."""
    with MAIN_CACHE.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    figures = (
        ("BayesFlow CNN-LSTM + MAF", "R", "swiss_R_cnn_lstm_maf_vs_mcmc.pdf", "#0072B2"),
        ("BayesFlow CNN-LSTM + MAF", "I", "swiss_I_cnn_lstm_maf_vs_mcmc.pdf", "#0072B2"),
        ("Direct conditional flow matching", "R", "swiss_R_flow_matching_vs_mcmc.pdf", "#D55E00"),
        ("Direct conditional flow matching", "I", "swiss_I_flow_matching_vs_mcmc.pdf", "#D55E00"),
    )
    for model, target, filename, color in figures:
        row = next(item for item in rows if item["model"] == model and item["target"] == target)
        fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.3))
        axes[0].bar(
            ["median RMSE", "median MAE"],
            [float(row["rmse_mcmc_median"]), float(row["mae_mcmc_median"])],
            color=color,
        )
        axes[0].set_title("Agreement with MCMC median")
        axes[1].bar(
            ["90% band overlap", "MCMC / neural width"],
            [float(row["mean_90_band_overlap"]), float(row["mcmc_to_model_width90_ratio"])],
            color=(color, "#009E73"),
        )
        axes[1].axhline(1.0, color="0.3", linestyle="--", linewidth=1)
        axes[1].set_title("Posterior interval agreement")
        method = "BayesFlow" if model.startswith("BayesFlow") else "CFM"
        fig.suptitle(f"Swiss application — {method}, target {target}")
        fig.tight_layout()
        fig.savefig(output / filename, bbox_inches="tight")
        plt.close(fig)


def smoke(config: dict, output: Path) -> None:
    """Exercise the fixed Swiss geometry through both neural model constructors."""
    simulator = epidemic_config_from_mapping(config["simulator"])
    batch = simulate_epidemics(simulator, 1, int(config["seeds"]["evaluation"]))
    save_epidemic_batch(batch, output / "evaluation_dataset.npz")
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
    cfm_loss = float(
        cfm.loss(L, I, D, mask, torch.ones_like(D, dtype=torch.bool)).detach()
    )
    n_draws = int(config["smoke"]["posterior_draws"])
    rng = np.random.default_rng(int(config["seeds"]["posterior"]))
    draws = batch.L[:, None, :] + rng.normal(0, 0.08, (1, n_draws, simulator.n_dyn))
    metrics = trajectory_metrics(batch.L, draws)
    (output / "evaluation.json").write_text(json.dumps({
        "bayesflow_target_dim": bayesflow.target_dim,
        "cfm_loss": cfm_loss,
        "summary_metrics": {"L": metrics},
    }, indent=2) + "\n")
    with (output / "summary.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=("target", *metrics.keys()))
        writer.writeheader()
        writer.writerow({"target": "L", **metrics})
    fig, ax = plt.subplots(figsize=(7.5, 3.5))
    q05, q50, q95 = np.quantile(draws[0], [0.05, 0.5, 0.95], axis=0)
    ax.fill_between(np.arange(simulator.n_dyn), q05, q95, alpha=0.25)
    ax.plot(q50, label="posterior median")
    ax.plot(batch.L[0], color="black", label="truth")
    ax.set(xlabel="latent day", ylabel="L", title="Swiss T=100 geometry — smoke")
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
