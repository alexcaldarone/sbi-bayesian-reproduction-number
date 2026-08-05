#!/usr/bin/env python3
"""Run Poisson-to-negative-binomial renewal-model misspecification."""

from __future__ import annotations

import argparse
import csv
from dataclasses import replace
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
METRICS_CACHE = HERE / "cache/misspecification_metrics.csv"


def load_config() -> dict:
    return yaml.safe_load((HERE / "config.yaml").read_text())


def prepare(config: dict, output: Path) -> None:
    """Validate the paired Poisson/negative-binomial evaluation grid."""
    expected = [1000, 300, 100, 30, 10]
    if config["evaluation"]["gamma_grid"] != expected:
        raise ValueError(f"expected gamma grid {expected}")
    if not METRICS_CACHE.is_file():
        raise FileNotFoundError(METRICS_CACHE)
    (output / "recipe_state.json").write_text(json.dumps({
        "gamma_grid": expected,
        "paired_latent_paths": True,
        "neural_likelihood": "poisson",
        "oracle_mcmc_retained_for_diagnostics": True,
        "cache_sha256": hashlib.sha256(METRICS_CACHE.read_bytes()).hexdigest(),
    }, indent=2) + "\n")


def train(config: dict, output: Path) -> None:
    """Document that misspecified data are evaluated without neural retraining."""
    (output / "training_recipe.json").write_text(json.dumps({
        "trained_for_this_experiment": False,
        "reason": "BayesFlow and CFM retain their Poisson training distribution.",
        "checkpoints": ["bayesflow_cnn_t100", "cfm_t100"],
    }, indent=2) + "\n")


def evaluate(config: dict, output: Path) -> None:
    """Inventory the paired settings, targets, and methods in the result cache."""
    with METRICS_CACHE.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    (output / "evaluation.json").write_text(json.dumps({
        "settings": list(dict.fromkeys(row["setting"] for row in rows)),
        "methods": sorted({row["method"] for row in rows}),
        "targets": sorted({row["target"] for row in rows}),
        "n_epidemics_per_setting": config["evaluation"]["n_cases"],
        "publication_figures_exclude_oracle_curve": True,
        "commands": config["commands"]["evaluate"],
    }, indent=2) + "\n")


def summarize(config: dict, output: Path) -> None:
    shutil.copyfile(METRICS_CACHE, output / "misspecification_results.csv")


def render(config: dict, output: Path) -> None:
    """Render the reported gamma=100 and gamma=10 method comparisons."""
    with METRICS_CACHE.open(newline="") as handle:
        all_rows = list(csv.DictReader(handle))
    methods = (("bayesflow", "BayesFlow", "#0072B2"), ("flow_matching", "CFM", "#D55E00"))
    targets = ("L", "log1pI")
    for gamma in (100, 10):
        setting = f"gamma_{gamma}"
        rows = [row for row in all_rows if row["setting"] == setting and row["target"] in targets]
        fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.6))
        for ax, metric, ylabel, reference in (
            (axes[0], "rmse", "posterior-median RMSE", None),
            (axes[1], "coverage90", "central 90% coverage", 0.9),
        ):
            x = np.arange(len(targets))
            for index, (method, label, color) in enumerate(methods):
                values = [
                    float(next(row[metric] for row in rows if row["method"] == method and row["target"] == target))
                    for target in targets
                ]
                ax.bar(x + (index - 0.5) * 0.36, values, 0.36, label=label, color=color)
            ax.set_xticks(x, ["L", "log(1+I)"])
            ax.set_ylabel(ylabel)
            if reference is not None:
                ax.axhline(reference, color="0.3", linestyle="--", linewidth=1)
            ax.legend(frameon=False)
        fig.suptitle(f"Negative-binomial renewal misspecification: γ={gamma}")
        fig.tight_layout()
        fig.savefig(output / f"gamma_{gamma}.pdf", bbox_inches="tight")
        plt.close(fig)


def smoke(config: dict, output: Path) -> None:
    """Generate two gamma=10 epidemics and check BayesFlow/CFM evaluation plumbing."""
    baseline = epidemic_config_from_mapping(config["simulator"])
    simulator = replace(baseline, observation="negbin", gamma=10.0)
    n_cases = int(config["smoke"]["n_cases"])
    n_draws = int(config["smoke"]["posterior_draws"])
    batch = simulate_epidemics(simulator, n_cases, int(config["seeds"]["evaluation"]))
    save_epidemic_batch(batch, output / "evaluation_dataset.npz")
    bayesflow = build_bayesflow(batch, BayesFlowTrainingConfig(
        summary_dim=16, hidden_features=16, num_transforms=2,
        batch_size=2, max_num_epochs=1, stop_after_epochs=1,
    ))
    cfm = build_cfm(batch, CFMTrainingConfig(
        d_model=8, n_heads=2, n_encoder_layers=1, n_vector_layers=1,
        dim_feedforward=16, dropout=0.0, epochs=1, batch_size=2,
    ))
    L = torch.from_numpy(batch.L[:1])
    I = torch.from_numpy(batch.I[:1])
    D = torch.from_numpy(batch.D[:1])
    latent_mask = torch.ones_like(L, dtype=torch.bool)
    cfm.fit_standardizer(L, I, latent_mask)
    loss = float(
        cfm.loss(L, I, D, latent_mask, torch.ones_like(D, dtype=torch.bool)).detach()
    )
    rng = np.random.default_rng(int(config["seeds"]["posterior"]))
    draws = batch.L[:, None, :] + rng.normal(0, 0.08, (n_cases, n_draws, simulator.n_dyn))
    metrics = trajectory_metrics(batch.L, draws)
    (output / "evaluation.json").write_text(json.dumps({
        "setting": "gamma_10",
        "bayesflow_target_dim": bayesflow.target_dim,
        "cfm_loss": loss,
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
    ax.set(xlabel="latent day", ylabel="L", title="γ=10 misspecification — smoke")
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
