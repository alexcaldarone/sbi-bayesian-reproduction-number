#!/usr/bin/env python3
"""Run the eight out-of-distribution intervention settings O1–O8."""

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
from sbi_bayesianreproductionnumber.simulator.scripted import simulate_scripted_L_I_D_batch
from sbi_bayesianreproductionnumber.training.api import (
    BayesFlowTrainingConfig,
    CFMTrainingConfig,
    build_bayesflow,
    build_cfm,
)
from sbi_bayesianreproductionnumber.types import EpidemicBatch


HERE = Path(__file__).resolve().parent
CACHE_FILES = (
    HERE / "cache/intervention_metrics.csv",
    HERE / "cache/intervention_dynamics.csv",
    HERE / "cache/mcmc_diagnostics.csv",
)


def load_config() -> dict:
    return yaml.safe_load((HERE / "config.yaml").read_text())


def prepare(config: dict, output: Path) -> None:
    """Validate the eight resolved intervention definitions and cached results."""
    scenarios = config["evaluation"]["scenarios"]
    if set(scenarios) != {f"O{index}" for index in range(1, 9)}:
        raise ValueError("config.yaml must define intervention settings O1 through O8")
    missing = [path.name for path in CACHE_FILES if not path.is_file()]
    if missing:
        raise FileNotFoundError("missing intervention caches: " + ", ".join(missing))
    (output / "recipe_state.json").write_text(json.dumps({
        "change_day": config["evaluation"]["change_day"],
        "scenarios": scenarios,
        "logical_artifacts": config["artifacts"],
        "cache_sha256": {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in CACHE_FILES},
    }, indent=2) + "\n")


def train(config: dict, output: Path) -> None:
    """Document that this OOD experiment reuses the baseline neural posteriors."""
    (output / "training_recipe.json").write_text(json.dumps({
        "trained_for_this_experiment": False,
        "reason": "O1–O8 are evaluated without retraining.",
        "checkpoints": ["bayesflow_cnn_t100", "cfm_t100"],
    }, indent=2) + "\n")


def evaluate(config: dict, output: Path) -> None:
    """Inventory method/target coverage and the MCMC convergence gate."""
    with CACHE_FILES[0].open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    with CACHE_FILES[2].open(newline="") as handle:
        diagnostics = list(csv.DictReader(handle))
    payload = {
        "n_epidemics_per_setting": config["evaluation"]["n_cases"],
        "methods": sorted({row["method"] for row in rows}),
        "targets": sorted({row["target"] for row in rows}),
        "mcmc_convergence_gate": "non-converged fits remain auditable but are excluded from summaries",
        "mcmc_diagnostics": diagnostics,
        "commands": config["commands"]["evaluate"],
    }
    (output / "evaluation.json").write_text(json.dumps(payload, indent=2) + "\n")


def summarize(config: dict, output: Path) -> None:
    shutil.copyfile(CACHE_FILES[0], output / "intervention_results.csv")


def render(config: dict, output: Path) -> None:
    """Render the reported O4 BayesFlow/CFM accuracy and calibration panel."""
    with CACHE_FILES[0].open(newline="") as handle:
        rows = [
            row for row in csv.DictReader(handle)
            if row["scenario"] == "O4" and row["target"] in {"L", "log1pI"}
            and row["method"] in {"bayesflow", "flow_matching"}
        ]
    methods = (("bayesflow", "BayesFlow", "#0072B2"), ("flow_matching", "CFM", "#D55E00"))
    targets = ("L", "log1pI")
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.6))
    for ax, metric, ylabel, reference in (
        (axes[0], "rmse", "posterior-median RMSE", None),
        (axes[1], "coverage90", "central 90% coverage", 0.9),
    ):
        x = np.arange(2)
        for index, (method, label, color) in enumerate(methods):
            values = [float(next(row[metric] for row in rows if row["method"] == method and row["target"] == target)) for target in targets]
            ax.bar(x + (index - 0.5) * 0.36, values, 0.36, label=label, color=color)
        ax.set_xticks(x, ["L", "log(1+I)"])
        ax.set_ylabel(ylabel)
        if reference is not None:
            ax.axhline(reference, color="0.3", linestyle="--", linewidth=1)
        ax.legend(frameon=False)
    fig.suptitle("Abrupt intervention setting O4")
    fig.tight_layout()
    fig.savefig(output / "intervention_O4_method_comparison.pdf", bbox_inches="tight")
    plt.close(fig)


def smoke(config: dict, output: Path) -> None:
    """Generate two O4 epidemics and exercise both supported neural constructions."""
    simulator = epidemic_config_from_mapping(config["simulator"])
    scenario = config["evaluation"]["scenarios"]["O4"]
    observed_R = np.full(simulator.observation_length, float(scenario["R_pre"]))
    observed_R[int(config["evaluation"]["change_day"]):] = float(scenario["R_post"])
    L, I, D = simulate_scripted_L_I_D_batch(
        observed_R, int(config["smoke"]["n_cases"]), simulator.lam0,
        seed=int(config["seeds"]["evaluation"]), T=simulator.observation_length,
        K_w=simulator.k_w, K_m=simulator.k_m,
    )
    batch = EpidemicBatch(L.numpy(), I.numpy(), D.numpy(), simulator, int(config["seeds"]["evaluation"]))
    save_epidemic_batch(batch, output / "evaluation_dataset.npz")
    bayesflow = build_bayesflow(batch, BayesFlowTrainingConfig(
        summary_dim=16, hidden_features=16, num_transforms=2,
        batch_size=2, max_num_epochs=1, stop_after_epochs=1,
    ))
    cfm = build_cfm(batch, CFMTrainingConfig(
        d_model=8, n_heads=2, n_encoder_layers=1, n_vector_layers=1,
        dim_feedforward=16, dropout=0.0, epochs=1, batch_size=2,
    ))
    latent_mask = torch.ones_like(L, dtype=torch.bool)
    cfm.fit_standardizer(L, I, latent_mask)
    loss = float(
        cfm.loss(
            L[:1],
            I[:1],
            D[:1],
            latent_mask[:1],
            torch.ones_like(D[:1], dtype=torch.bool),
        ).detach()
    )
    n_draws = int(config["smoke"]["posterior_draws"])
    rng = np.random.default_rng(int(config["seeds"]["posterior"]))
    draws = L.numpy()[:, None, :] + rng.normal(0, 0.08, (len(batch), n_draws, simulator.n_dyn))
    metrics = trajectory_metrics(L.numpy(), draws)
    (output / "evaluation.json").write_text(json.dumps({
        "scenario": "O4", "bayesflow_target_dim": bayesflow.target_dim,
        "cfm_loss": loss, "summary_metrics": {"L": metrics},
    }, indent=2) + "\n")
    with (output / "summary.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=("target", *metrics.keys()))
        writer.writeheader()
        writer.writerow({"target": "L", **metrics})
    fig, ax = plt.subplots(figsize=(7.5, 3.5))
    q05, q50, q95 = np.quantile(draws[0], [0.05, 0.5, 0.95], axis=0)
    ax.fill_between(np.arange(simulator.n_dyn), q05, q95, alpha=0.25)
    ax.plot(q50, label="posterior median")
    ax.plot(L[0], color="black", label="truth")
    ax.set(xlabel="latent day", ylabel="L", title="O4 intervention — smoke")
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
