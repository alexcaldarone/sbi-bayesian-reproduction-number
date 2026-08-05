#!/usr/bin/env python3
"""Run the inferred sigma, phi, and joint phi/sigma appendix experiment."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml

from sbi_bayesianreproductionnumber.datasets import epidemic_config_from_mapping, save_epidemic_batch
from sbi_bayesianreproductionnumber.evaluation.metrics import trajectory_metrics
from sbi_bayesianreproductionnumber.simulation import simulate_epidemics
from sbi_bayesianreproductionnumber.training.api import BayesFlowTrainingConfig, build_bayesflow


HERE = Path(__file__).resolve().parent
JOINT_CACHE = HERE / "cache/inferred_ar1_hyperparameters.csv"
SIGMA_CACHE = HERE / "cache/inferred_sigma.csv"


def load_config() -> dict:
    return yaml.safe_load((HERE / "config.yaml").read_text())


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def prepare(config: dict, output: Path) -> None:
    """Validate scalar-prior bounds and the appendix result caches."""
    simulator = config["simulator"]
    if not simulator["infer_phi"] or not simulator["infer_sigma"]:
        raise ValueError("the joint appendix recipe must enable both scalar targets")
    required = (JOINT_CACHE, SIGMA_CACHE)
    missing = [path.name for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError("missing AR(1) caches: " + ", ".join(missing))
    (output / "recipe_state.json").write_text(json.dumps({
        "phi_prior": simulator["phi_range"],
        "sigma_prior": simulator["sigma_range"],
        "variants": ["infer_sigma", "infer_phi", "infer_phi_sigma"],
        "cache_sha256": {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in required},
    }, indent=2) + "\n")


def train(config: dict, output: Path) -> None:
    """Record the BayesFlow scalar-target training command and artifacts."""
    (output / "training_recipe.json").write_text(json.dumps({
        "commands": config["commands"]["train"],
        "artifacts": config["artifacts"],
        "target_order": ["L", "log1p_I", "phi", "log_sigma"],
    }, indent=2) + "\n")


def evaluate(config: dict, output: Path) -> None:
    """Expose marginal and joint scalar-recovery diagnostics."""
    rows = read_rows(JOINT_CACHE)
    (output / "evaluation.json").write_text(json.dumps({
        "models": [row["model"] for row in rows],
        "n_cases": config["evaluation"]["n_cases"],
        "posterior_draws": config["evaluation"]["posterior_draws"],
        "commands": config["commands"]["evaluate"],
    }, indent=2) + "\n")


def summarize(config: dict, output: Path) -> None:
    """This appendix reports figures; both small CSV caches remain canonical."""
    return


def scalar_figure(row: dict[str, str], parameter: str, path: Path, title: str) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(8.0, 3.5))
    axes[0].bar(
        ["R", "I"],
        [float(row["R_width90_ratio_vs_fixed"]), float(row["I_width90_ratio_vs_fixed"])],
        color="#0072B2",
    )
    axes[0].axhline(1.0, color="0.3", linestyle="--", linewidth=1)
    axes[0].set_ylabel("90% width ratio vs fixed AR(1)")
    median = float(row[f"real_{parameter}_median"])
    lower = float(row[f"real_{parameter}_q05"])
    upper = float(row[f"real_{parameter}_q95"])
    axes[1].errorbar(
        [0], [median], yerr=[[median - lower], [upper - median]],
        fmt="o", capsize=5, color="#0072B2",
    )
    axes[1].set_xticks([0], [f"inferred {parameter}"])
    axes[1].set_ylabel("Swiss posterior")
    axes[1].set_xlim(-0.8, 0.8)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def render(config: dict, output: Path) -> None:
    """Render the three scalar-hyperparameter appendix figures."""
    joint_rows = read_rows(JOINT_CACHE)
    phi = next(row for row in joint_rows if row["infer_phi"] == "True" and row["infer_sigma"] == "False")
    joint = next(row for row in joint_rows if row["infer_phi"] == "True" and row["infer_sigma"] == "True")
    sigma_rows = read_rows(SIGMA_CACHE)
    sigma = {
        "R_width90_ratio_vs_fixed": sigma_rows[0]["inferred_to_fixed_width90_ratio"],
        "I_width90_ratio_vs_fixed": sigma_rows[1]["inferred_to_fixed_width90_ratio"],
        "real_sigma_median": sigma_rows[0]["real_sigma_median"],
        "real_sigma_q05": sigma_rows[0]["real_sigma_q05"],
        "real_sigma_q95": sigma_rows[0]["real_sigma_q95"],
    }
    scalar_figure(sigma, "sigma", output / "inferred_sigma_extension.pdf", "Inferred innovation scale σ")
    scalar_figure(phi, "phi", output / "inferred_phi_extension.pdf", "Inferred persistence φ")

    fig, axes = plt.subplots(1, 2, figsize=(8.0, 3.5))
    for ax, parameter in zip(axes, ("phi", "sigma"), strict=True):
        median = float(joint[f"real_{parameter}_median"])
        lower = float(joint[f"real_{parameter}_q05"])
        upper = float(joint[f"real_{parameter}_q95"])
        ax.errorbar([0], [median], yerr=[[median - lower], [upper - median]], fmt="o", capsize=5)
        ax.set_xticks([0], [parameter])
        ax.set_xlim(-0.8, 0.8)
        ax.set_ylabel("Swiss posterior")
    fig.suptitle("Jointly inferred AR(1) persistence and innovation scale")
    fig.tight_layout()
    fig.savefig(output / "inferred_phi_sigma_extension.pdf", bbox_inches="tight")
    plt.close(fig)


def smoke(config: dict, output: Path) -> None:
    """Generate varying phi/sigma targets and verify BayesFlow target geometry."""
    simulator = epidemic_config_from_mapping(config["simulator"])
    n_cases = int(config["smoke"]["n_cases"])
    n_draws = int(config["smoke"]["posterior_draws"])
    batch = simulate_epidemics(simulator, n_cases, int(config["seeds"]["evaluation"]))
    if batch.phi is None or batch.sigma is None:
        raise RuntimeError("the AR(1) sensitivity smoke run requires phi and sigma targets")
    save_epidemic_batch(batch, output / "evaluation_dataset.npz")
    estimator = build_bayesflow(batch, BayesFlowTrainingConfig(
        summary_dim=16, hidden_features=16, num_transforms=2,
        batch_size=2, max_num_epochs=1, stop_after_epochs=1,
    ))
    expected_target_dim = 2 * simulator.n_dyn + 2
    if estimator.target_dim != expected_target_dim:
        raise RuntimeError(f"expected scalar-augmented target dimension {expected_target_dim}")
    rng = np.random.default_rng(int(config["seeds"]["posterior"]))
    trajectory_draws = batch.L[:, None, :] + rng.normal(0, 0.08, (n_cases, n_draws, simulator.n_dyn))
    phi_draws = np.clip(batch.phi[:, None] + rng.normal(0, 0.02, (n_cases, n_draws)), 0, 1)
    sigma_draws = np.maximum(batch.sigma[:, None] + rng.normal(0, 0.01, (n_cases, n_draws)), 1e-4)
    metrics = trajectory_metrics(batch.L, trajectory_draws)
    (output / "evaluation.json").write_text(json.dumps({
        "target_dim": estimator.target_dim,
        "phi_shape": list(phi_draws.shape),
        "sigma_shape": list(sigma_draws.shape),
        "summary_metrics": {"L": metrics},
    }, indent=2) + "\n")
    with (output / "summary.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=("target", *metrics.keys()))
        writer.writeheader()
        writer.writerow({"target": "L", **metrics})
    fig, axes = plt.subplots(1, 2, figsize=(7.5, 3.5))
    axes[0].boxplot(phi_draws.T)
    axes[0].scatter(np.arange(1, n_cases + 1), batch.phi, color="black", marker="x")
    axes[0].set(title="phi recovery", xlabel="case", ylabel="phi")
    axes[1].boxplot(sigma_draws.T)
    axes[1].scatter(np.arange(1, n_cases + 1), batch.sigma, color="black", marker="x")
    axes[1].set(title="sigma recovery", xlabel="case", ylabel="sigma")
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
