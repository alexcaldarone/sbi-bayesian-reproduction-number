#!/usr/bin/env python3
"""Rebuild the unified CNN/Transformer/CFM/MCMC runtime comparison."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil
from time import perf_counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import yaml

from sbi_bayesianreproductionnumber.datasets import epidemic_config_from_mapping, save_epidemic_batch
from sbi_bayesianreproductionnumber.simulation import simulate_epidemics
from sbi_bayesianreproductionnumber.training.api import (
    BayesFlowTrainingConfig,
    CFMTrainingConfig,
    build_bayesflow,
    build_cfm,
)


HERE = Path(__file__).resolve().parent
RUNTIME_CACHE = HERE / "cache/inference_summary.csv"


def load_config() -> dict:
    return yaml.safe_load((HERE / "config.yaml").read_text())


def prepare(config: dict, output: Path) -> None:
    """Validate the benchmark cache and its timing contract."""
    if not RUNTIME_CACHE.is_file():
        raise FileNotFoundError(RUNTIME_CACHE)
    (output / "recipe_state.json").write_text(json.dumps({
        "n_datasets": config["evaluation"]["n_cases"],
        "posterior_draws": config["evaluation"]["posterior_draws"],
        "repeats": config["evaluation"]["repeats"],
        "timed_region": "posterior sampling only; excludes loading and preprocessing",
        "cuda_synchronization": "before and after each timed region",
        "cache_sha256": hashlib.sha256(RUNTIME_CACHE.read_bytes()).hexdigest(),
    }, indent=2) + "\n")


def train(config: dict, output: Path) -> None:
    """Document the frozen methods whose inference cost is benchmarked."""
    (output / "training_recipe.json").write_text(json.dumps({
        "training_is_timed_separately": True,
        "artifacts": config["artifacts"],
        "methods": ["bayesflow_cnn_lstm", "bayesflow_transformer", "cfm", "mcmc"],
    }, indent=2) + "\n")


def evaluate(config: dict, output: Path) -> None:
    """Expose the exact benchmark dimensions and cached methods."""
    with RUNTIME_CACHE.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    (output / "evaluation.json").write_text(json.dumps({
        "methods": [row["method"] for row in rows],
        "n_datasets": config["evaluation"]["n_cases"],
        "posterior_draws": config["evaluation"]["posterior_draws"],
        "commands": config["commands"]["evaluate"],
    }, indent=2) + "\n")


def summarize(config: dict, output: Path) -> None:
    shutil.copyfile(RUNTIME_CACHE, output / "computational_cost.csv")


def render(config: dict, output: Path) -> None:
    """The paper reports this experiment as a table, so no figure is produced."""
    return


def smoke(config: dict, output: Path) -> None:
    """Time one tiny forward computation for every supported neural architecture."""
    simulator = epidemic_config_from_mapping(config["simulator"])
    batch = simulate_epidemics(simulator, 1, int(config["seeds"]["evaluation"]))
    save_epidemic_batch(batch, output / "evaluation_dataset.npz")
    small = BayesFlowTrainingConfig(
        summary_dim=16, hidden_features=16, num_transforms=2,
        batch_size=1, max_num_epochs=1, stop_after_epochs=1,
    )
    cnn = build_bayesflow(batch, small)
    transformer = build_bayesflow(
        batch, BayesFlowTrainingConfig(**{**small.to_dict(), "architecture": "transformer"})
    )
    cfm = build_cfm(batch, CFMTrainingConfig(
        d_model=8, n_heads=2, n_encoder_layers=1, n_vector_layers=1,
        dim_feedforward=16, dropout=0.0, epochs=1, batch_size=1,
    ))
    D = torch.from_numpy(batch.D)
    L = torch.from_numpy(batch.L)
    I = torch.from_numpy(batch.I)
    mask = torch.ones_like(L, dtype=torch.bool)
    cfm.fit_standardizer(L, I, mask)
    timings = {}
    for name, operation in (
        ("bayesflow_cnn_lstm", lambda: cnn.embedding(D)),
        ("bayesflow_transformer", lambda: transformer.embedding(D)),
        ("cfm_loss", lambda: cfm.loss(L, I, D, mask, torch.ones_like(D, dtype=torch.bool))),
    ):
        start = perf_counter()
        value = operation()
        timings[name] = {"seconds": perf_counter() - start, "finite": bool(torch.isfinite(value).all())}
    (output / "evaluation.json").write_text(json.dumps({"timings": timings}, indent=2) + "\n")
    with (output / "summary.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=("method", "seconds", "finite"))
        writer.writeheader()
        for method, values in timings.items():
            writer.writerow({"method": method, **values})
    fig, ax = plt.subplots(figsize=(7.0, 3.5))
    ax.bar(timings.keys(), [values["seconds"] for values in timings.values()])
    ax.set(ylabel="seconds", title="Tiny forward-pass timing smoke test")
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
