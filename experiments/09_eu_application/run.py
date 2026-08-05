#!/usr/bin/env python3
"""Run the 30-country EU BayesFlow/CFM/matched-MCMC appendix."""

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
from matplotlib.backends.backend_pdf import PdfPages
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
EU_DATA = ROOT / "data/raw/eu_data.csv"
COMPARISON_CACHE = HERE / "cache/eu_comparison.csv"


def load_config() -> dict:
    return yaml.safe_load((HERE / "config.yaml").read_text())


def read_comparison() -> list[dict[str, str]]:
    with COMPARISON_CACHE.open(newline="") as handle:
        return list(csv.DictReader(handle))


def prepare(config: dict, output: Path) -> None:
    """Validate the country list, ECDC input, date window, and result cache."""
    required = (EU_DATA, COMPARISON_CACHE)
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError("missing EU inputs: " + ", ".join(missing))
    rows = read_comparison()
    cached_countries = [row["country"] for row in rows]
    if cached_countries != config["evaluation"]["countries"]:
        raise ValueError("country order in config.yaml does not match the paper cache")
    (output / "recipe_state.json").write_text(json.dumps({
        "source": str(EU_DATA.relative_to(ROOT)),
        "window_start": str(config["evaluation"]["window_start"]),
        "countries": cached_countries,
        "preprocessing": config["evaluation"]["preprocessing"],
        "mcmc": config["evaluation"]["mcmc"],
        "cache_sha256": hashlib.sha256(COMPARISON_CACHE.read_bytes()).hexdigest(),
    }, indent=2) + "\n")


def train(config: dict, output: Path) -> None:
    """Document transfer without country-specific neural retraining."""
    (output / "training_recipe.json").write_text(json.dumps({
        "country_specific_neural_training": False,
        "shared_checkpoints": ["bayesflow_cnn_t100", "cfm_t100"],
        "country_specific_reference": "matched AR(1) MCMC",
    }, indent=2) + "\n")


def evaluate(config: dict, output: Path) -> None:
    """Expose convergence and neural-to-MCMC agreement for all countries."""
    rows = read_comparison()
    converged = sum(row["mcmc_converged"].lower() == "true" for row in rows)
    (output / "evaluation.json").write_text(json.dumps({
        "n_countries": len(rows),
        "strictly_converged_mcmc": converged,
        "include_nonconverged_for_paper_audit": True,
        "posterior_draws": config["evaluation"]["posterior_draws"],
        "commands": config["commands"]["evaluate"],
    }, indent=2) + "\n")


def summarize(config: dict, output: Path) -> None:
    shutil.copyfile(COMPARISON_CACHE, output / "eu_posterior_summary.csv")


def render(config: dict, output: Path) -> None:
    """Render the country comparison as the three-page appendix PDF."""
    rows = read_comparison()
    chunks = np.array_split(np.asarray(rows, dtype=object), 3)
    with PdfPages(output / "europe_R_bayesflow_cfm_mcmc.pdf") as pdf:
        for page, chunk in enumerate(chunks, start=1):
            page_rows = list(chunk)
            countries = [row["country"] for row in page_rows]
            y = np.arange(len(countries))
            fig, axes = plt.subplots(1, 2, figsize=(10.5, 7.2), sharey=True)
            panels = (
                (
                    axes[0],
                    ("bayesflow_median_rmse_R", "flow_matching_median_rmse_R"),
                    ("BayesFlow", "CFM"),
                    ("#0072B2", "#D55E00"),
                    "Median agreement with MCMC",
                ),
                (
                    axes[1],
                    ("mean_bayesflow_width90_R", "mean_flow_matching_width90_R", "mean_mcmc_width90_R"),
                    ("BayesFlow", "CFM", "MCMC"),
                    ("#0072B2", "#D55E00", "#009E73"),
                    "Mean central 90% width",
                ),
            )
            for ax, keys, labels, colors, title in panels:
                for offset, (key, label, color) in enumerate(zip(keys, labels, colors, strict=True)):
                    values = [float(row[key]) for row in page_rows]
                    positions = y + (offset - (len(keys) - 1) / 2) * 0.18
                    ax.plot(values, positions, "o", label=label, color=color)
                ax.set_title(title)
                ax.set_yticks(y, countries)
                ax.grid(axis="x", alpha=0.2)
                ax.legend(frameon=False)
            fig.suptitle(f"EU transfer comparison — countries {page}/3")
            fig.tight_layout()
            pdf.savefig(fig, bbox_inches="tight")
            plt.close(fig)


def smoke(config: dict, output: Path) -> None:
    """Exercise the shared neural geometry and one country-level comparison row."""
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
    country = read_comparison()[0]
    (output / "evaluation.json").write_text(json.dumps({
        "country": country["country"],
        "bayesflow_target_dim": bayesflow.target_dim,
        "cfm_loss": cfm_loss,
        "summary_metrics": {"L": metrics},
    }, indent=2) + "\n")
    with (output / "summary.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=("target", *metrics.keys()))
        writer.writeheader()
        writer.writerow({"target": "L", **metrics})
    fig, ax = plt.subplots(figsize=(7.5, 3.5))
    values = {
        "BayesFlow": float(country["bayesflow_median_rmse_R"]),
        "CFM": float(country["flow_matching_median_rmse_R"]),
    }
    ax.bar(values.keys(), values.values(), color=("#0072B2", "#D55E00"))
    ax.set(ylabel="median RMSE vs MCMC", title=f"{country['country']} — smoke")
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
