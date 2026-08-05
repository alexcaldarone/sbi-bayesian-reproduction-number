#!/usr/bin/env python3
"""Run the W=42 rolling BayesFlow/CFM analysis."""

from __future__ import annotations

import argparse
import csv
from datetime import date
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
from sbi_bayesianreproductionnumber.evaluation.rolling_windows import (
    RollingWindowConfig,
    rolling_marginal_posterior,
)
from sbi_bayesianreproductionnumber.simulation import simulate_epidemics
from sbi_bayesianreproductionnumber.training.api import (
    BayesFlowTrainingConfig,
    CFMTrainingConfig,
    build_bayesflow,
    build_cfm,
)


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SUMMARY_CACHE = HERE / "cache/rolling_summary.csv"
BAYESFLOW_CACHE = HERE / "cache/swiss_bayesflow_marginals.csv"
CFM_CACHE = HERE / "cache/swiss_cfm_marginals.csv"
SWISS_DATA = ROOT / "data/raw/COVID19Cases_geoRegion_July14.csv"


def load_config() -> dict:
    return yaml.safe_load((HERE / "config.yaml").read_text())


def prepare(config: dict, output: Path) -> None:
    """Validate rolling geometry, Swiss input, and cached marginal summaries."""
    required = (SUMMARY_CACHE, BAYESFLOW_CACHE, CFM_CACHE, SWISS_DATA)
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError("missing rolling inputs: " + ", ".join(missing))
    settings = config["evaluation"]
    if settings["retained_days"] > settings["window"]:
        raise ValueError("retained_days must not exceed the rolling window")
    (output / "recipe_state.json").write_text(json.dumps({
        "window": settings["window"],
        "stride": settings["stride"],
        "retained_days": settings["retained_days"],
        "swiss_period": [
            str(settings["swiss_start_date"]),
            str(settings["swiss_end_date"]),
        ],
        "preprocessing": settings["preprocessing"],
        "cache_sha256": {
            path.name: hashlib.sha256(path.read_bytes()).hexdigest()
            for path in (SUMMARY_CACHE, BAYESFLOW_CACHE, CFM_CACHE)
        },
    }, indent=2) + "\n")


def train(config: dict, output: Path) -> None:
    """Record the two W=42 rolling-model training commands."""
    (output / "training_recipe.json").write_text(json.dumps({
        "commands": config["commands"]["train"],
        "window": config["evaluation"]["window"],
        "training_artifacts": ["rolling_bayesflow_w42", "rolling_cfm_w42"],
    }, indent=2) + "\n")


def evaluate(config: dict, output: Path) -> None:
    """Expose settled/nowcast metrics and the rolling evaluation command."""
    with SUMMARY_CACHE.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    (output / "evaluation.json").write_text(json.dumps({
        "models": sorted({row["model"] for row in rows}),
        "parent_lengths": sorted({int(row["T"]) for row in rows}),
        "regions": sorted({row["region"] for row in rows}),
        "targets": sorted({row["channel"] for row in rows}),
        "commands": config["commands"]["evaluate"],
    }, indent=2) + "\n")


def summarize(config: dict, output: Path) -> None:
    shutil.copyfile(SUMMARY_CACHE, output / "rolling_simulation.csv")


def render(config: dict, output: Path) -> None:
    """Render calendar-aligned rolling BayesFlow and CFM marginal summaries."""
    sources = (("BayesFlow", BAYESFLOW_CACHE, "#0072B2"), ("CFM", CFM_CACHE, "#D55E00"))
    fig, axes = plt.subplots(2, 1, figsize=(10.0, 6.0), sharex=True)
    for method, path, color in sources:
        with path.open(newline="") as handle:
            rows = list(csv.DictReader(handle))
        dates = np.asarray([date.fromisoformat(row["date"]) for row in rows])
        for ax, target in ((axes[0], "R"), (axes[1], "I")):
            lower = np.asarray([float(row[f"{target}_q05"]) for row in rows])
            median = np.asarray([float(row[f"{target}_q50"]) for row in rows])
            upper = np.asarray([float(row[f"{target}_q95"]) for row in rows])
            ax.fill_between(dates, lower, upper, color=color, alpha=0.14)
            ax.plot(dates, median, color=color, label=method)
    axes[0].axhline(1.0, color="0.3", linestyle="--", linewidth=1)
    axes[0].set_ylabel("effective reproduction number")
    axes[1].set_ylabel("latent infections")
    axes[1].set_xlabel("date")
    axes[0].legend(frameon=False, ncol=2)
    fig.suptitle(config["title"])
    fig.tight_layout()
    fig.savefig(output / "long_period_posterior_comparison_W42.pdf", bbox_inches="tight")
    plt.close(fig)


def smoke(config: dict, output: Path) -> None:
    """Exercise W=42 model construction and later-half rolling replacement."""
    simulator = epidemic_config_from_mapping(config["simulator"])
    batch = simulate_epidemics(simulator, 2, int(config["seeds"]["evaluation"]))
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
    mask = torch.ones_like(L, dtype=torch.bool)
    cfm.fit_standardizer(L, I, mask)
    cfm_loss = float(
        cfm.loss(L, I, D, mask, torch.ones_like(D, dtype=torch.bool)).detach()
    )

    rolling_config = RollingWindowConfig(
        window_size=config["evaluation"]["window"],
        stable_days=config["evaluation"]["retained_days"],
        stride=config["evaluation"]["stride"],
        k_m=simulator.k_m,
    )
    n_draws = int(config["smoke"]["posterior_draws"])
    generator = torch.Generator().manual_seed(int(config["seeds"]["posterior"]))

    def sample_window(observations: torch.Tensor, draws: int) -> tuple[torch.Tensor, torch.Tensor]:
        n_dyn = observations.numel() + simulator.k_m - 1
        local_L = torch.randn(draws, n_dyn, generator=generator) * 0.08
        local_I = torch.rand(draws, n_dyn, generator=generator) * (observations.mean() + 1.0)
        return local_L, local_I

    long_detections = torch.cat([D[0], D[0, :10]])
    rolling = rolling_marginal_posterior(
        long_detections, sample_window, n_samples=n_draws, config=rolling_config,
    )
    rng = np.random.default_rng(int(config["seeds"]["posterior"]))
    draws = batch.L[:, None, :] + rng.normal(0, 0.08, (len(batch), n_draws, simulator.n_dyn))
    metrics = trajectory_metrics(batch.L, draws)
    (output / "evaluation.json").write_text(json.dumps({
        "bayesflow_target_dim": bayesflow.target_dim,
        "cfm_loss": cfm_loss,
        "rolling_latent_days": rolling.n_dyn,
        "rolling_draws": rolling.n_samples,
        "summary_metrics": {"L": metrics},
    }, indent=2) + "\n")
    with (output / "summary.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=("target", *metrics.keys()))
        writer.writeheader()
        writer.writerow({"target": "L", **metrics})
    quantiles = rolling.quantiles()
    fig, ax = plt.subplots(figsize=(7.5, 3.5))
    ax.fill_between(
        np.arange(rolling.n_dyn), quantiles["R"][0], quantiles["R"][2], alpha=0.25,
    )
    ax.plot(quantiles["R"][1])
    ax.set(xlabel="global latent day", ylabel="R", title="W=42 rolling assembly — smoke")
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
