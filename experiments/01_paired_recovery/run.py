#!/usr/bin/env python3
"""Run the paired T=100 BayesFlow/CFM recovery experiment.

The submission artifacts are rebuilt from the compact, checksummed evaluation
cache committed beside this file.  The expensive training commands are kept in
``config.yaml`` and recorded by the ``train`` stage until checkpoints receive
public URLs in the top-level artifact manifest.
"""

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
CONFIG_PATH = HERE / "config.yaml"
CACHE_FILES = (
    HERE / "cache/paired_t100_summary.csv",
    HERE / "cache/paired_t100_per_day.csv",
)


def load_config() -> dict:
    return yaml.safe_load(CONFIG_PATH.read_text())


def prepare(config: dict, output: Path) -> None:
    """Validate and fingerprint the paired evaluation cache."""
    missing = [str(path) for path in CACHE_FILES if not path.is_file()]
    if missing:
        raise FileNotFoundError("missing paired recovery cache: " + ", ".join(missing))
    state = {
        "experiment": config["experiment"],
        "paper_results": config["paper_results"],
        "logical_artifacts": config["artifacts"],
        "cache_sha256": {
            path.relative_to(HERE).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in CACHE_FILES
        },
    }
    (output / "recipe_state.json").write_text(json.dumps(state, indent=2) + "\n")


def train(config: dict, output: Path) -> None:
    """Record the exact CNN–LSTM, Transformer, and CFM training commands."""
    payload = {
        "note": "Full checkpoints are external artifacts and are not committed.",
        "commands": config["commands"]["train"],
        "bayesflow_settings": config["bayesflow_training"],
        "cfm_settings": config["cfm_training"],
        "cfm_training_lengths": config["cfm_training_lengths"],
    }
    (output / "training_recipe.json").write_text(json.dumps(payload, indent=2) + "\n")


def evaluate(config: dict, output: Path) -> None:
    """Expose the frozen paired metrics and their scientific evaluation command."""
    with CACHE_FILES[0].open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    payload = {
        "experiment": config["experiment"],
        "n_cases": config["evaluation"]["n_cases"],
        "posterior_draws": config["evaluation"]["posterior_draws"],
        "methods": sorted({row["model"] for row in rows}),
        "targets": sorted({row["channel"] for row in rows}),
        "commands": config["commands"]["evaluate"],
    }
    (output / "evaluation.json").write_text(json.dumps(payload, indent=2) + "\n")


def summarize(config: dict, output: Path) -> None:
    """Write the CSV consumed by Table ``paired-t100``."""
    shutil.copyfile(CACHE_FILES[0], output / "paired_t100_metrics.csv")


def render(config: dict, output: Path) -> None:
    """Render the paired accuracy and calibration comparison."""
    with CACHE_FILES[0].open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    methods = list(dict.fromkeys(row["model"] for row in rows))
    targets = ("L", "log1p_I")
    labels = {
        "BayesFlow CNN-LSTM + MAF": "BayesFlow\nCNN–LSTM",
        "BayesFlow Transformer + MAF": "BayesFlow\nTransformer",
        "Conditional flow matching": "CFM",
    }
    colors = {"L": "#0072B2", "log1p_I": "#D55E00"}
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.8))
    for ax, metric, ylabel, reference in (
        (axes[0], "rmse_median", "posterior-median RMSE", None),
        (axes[1], "coverage90", "central 90% coverage", 0.9),
    ):
        x = np.arange(len(methods))
        for index, target in enumerate(targets):
            values = [
                float(next(row[metric] for row in rows if row["model"] == method and row["channel"] == target))
                for method in methods
            ]
            ax.bar(x + (index - 0.5) * 0.36, values, 0.36,
                   label=target.replace("log1p_I", "log(1+I)"), color=colors[target])
        ax.set_xticks(x, [labels.get(method, method) for method in methods])
        ax.set_ylabel(ylabel)
        if reference is not None:
            ax.axhline(reference, color="0.3", linestyle="--", linewidth=1)
        ax.legend(frameon=False)
    fig.suptitle(config["title"])
    fig.tight_layout()
    fig.savefig(output / "simulated_recovery_all_methods.pdf", bbox_inches="tight")
    plt.close(fig)


def smoke(config: dict, output: Path) -> None:
    """Exercise simulation, both BayesFlow embeddings, CFM, metrics, and plotting."""
    simulator = epidemic_config_from_mapping(config["simulator"])
    n_cases = int(config["smoke"]["n_cases"])
    n_draws = int(config["smoke"]["posterior_draws"])
    batch = simulate_epidemics(simulator, n_cases, int(config["seeds"]["evaluation"]))
    save_epidemic_batch(batch, output / "evaluation_dataset.npz")

    small_bf = BayesFlowTrainingConfig(
        architecture="cnn_lstm", summary_dim=16, hidden_features=16,
        num_transforms=2, batch_size=2, max_num_epochs=1, stop_after_epochs=1,
    )
    cnn = build_bayesflow(batch, small_bf)
    transformer = build_bayesflow(
        batch, BayesFlowTrainingConfig(**{**small_bf.to_dict(), "architecture": "transformer"})
    )
    cfm = build_cfm(batch, CFMTrainingConfig(
        d_model=8, n_heads=2, n_encoder_layers=1, n_vector_layers=1,
        dim_feedforward=16, dropout=0.0, epochs=1, batch_size=2,
    ))
    D = torch.from_numpy(batch.D[:1])
    L = torch.from_numpy(batch.L[:1])
    I = torch.from_numpy(batch.I[:1])
    latent_mask = torch.ones_like(L, dtype=torch.bool)
    cfm.fit_standardizer(L, I, latent_mask)
    cfm_loss = float(
        cfm.loss(L, I, D, latent_mask, torch.ones_like(D, dtype=torch.bool)).detach()
    )

    rng = np.random.default_rng(int(config["seeds"]["posterior"]))
    draws = batch.L[:, None, :] + rng.normal(0, 0.08, (n_cases, n_draws, simulator.n_dyn))
    metrics = trajectory_metrics(batch.L, draws)
    (output / "evaluation.json").write_text(json.dumps({
        "cnn_summary_shape": list(cnn.embedding(D).shape),
        "transformer_summary_shape": list(transformer.embedding(D).shape),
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
    ax.plot(batch.L[0], color="black", linewidth=1, label="truth")
    ax.set(xlabel="latent day", ylabel="L", title=config["title"] + " — smoke")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(output / "smoke_preview.pdf")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", nargs="?", default="all",
                        choices=("prepare", "train", "evaluate", "summarize", "render", "all"))
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    config = load_config()
    output = HERE / (".smoke" if args.smoke else "outputs")
    output.mkdir(parents=True, exist_ok=True)
    if args.smoke:
        if args.stage != "all":
            parser.error("--smoke runs the complete tiny workflow; use stage 'all'")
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
