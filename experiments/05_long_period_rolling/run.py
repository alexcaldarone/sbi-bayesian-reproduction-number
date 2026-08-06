#!/usr/bin/env python3
"""Train W=42 posteriors and apply them as rolling Swiss marginals."""

from __future__ import annotations

import argparse
import copy
import csv
from dataclasses import replace
from datetime import date, timedelta
import json
from pathlib import Path
from time import perf_counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml

from sbi_bayesianreproductionnumber.datasets import (
    epidemic_config_from_mapping,
    load_epidemic_batch,
    save_epidemic_batch,
)
from sbi_bayesianreproductionnumber.evaluation.rolling_windows import (
    RollingWindowConfig,
    rolling_marginal_posterior,
)
from sbi_bayesianreproductionnumber.posterior import (
    build_checkpoint_metadata,
    evaluate_posterior,
    load_posterior,
    save_posterior,
)
from sbi_bayesianreproductionnumber.simulation import simulate_epidemics
from sbi_bayesianreproductionnumber.simulator.data import load_ch_range, stl_smooth
from sbi_bayesianreproductionnumber.training.api import (
    BayesFlowTrainingConfig,
    CFMTrainingConfig,
    train_bayesflow,
    train_cfm,
)
from sbi_bayesianreproductionnumber.training.rolling_windows import (
    crop_rolling_windows,
    stack_rolling_windows,
)
from sbi_bayesianreproductionnumber.types import EpidemicBatch, EpidemicTrajectory


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SWISS_DATA = ROOT / "data/raw/COVID19Cases_geoRegion_July14.csv"


def load_config() -> dict:
    return yaml.safe_load((HERE / "config.yaml").read_text())


def smoke_config(config: dict) -> dict:
    config = copy.deepcopy(config)
    smoke = config["smoke"]
    config["simulator"]["observation_length"] = smoke["window"]
    config["training"]["parent_observation_length"] = smoke["parent_observation_length"]
    config["training"]["n_parent_simulations"] = smoke["n_parent_simulations"]
    config["evaluation"]["n_cases"] = smoke["n_cases"]
    config["evaluation"]["posterior_draws"] = smoke["posterior_draws"]
    config["evaluation"]["window"] = smoke["window"]
    config["evaluation"]["retained_days"] = smoke["retained_days"]
    config["evaluation"]["cfm_ode_steps"] = smoke["cfm_ode_steps"]
    return config


def paths(output: Path) -> dict[str, Path]:
    return {
        "training": output / "datasets/rolling_training.npz",
        "evaluation": output / "datasets/rolling_evaluation.npz",
        "cnn": output / "checkpoints/rolling_bayesflow_w42.pkl",
        "cfm": output / "checkpoints/rolling_cfm_w42.pt",
    }


def prepare(config: dict, output: Path, *, smoke: bool) -> None:
    """Simulate long parents, crop aligned windows, and load the Swiss series."""

    window_config = epidemic_config_from_mapping(config["simulator"])
    parent_config = replace(
        window_config,
        observation_length=int(config["training"]["parent_observation_length"]),
    )
    parent_batch = simulate_epidemics(
        parent_config,
        int(config["training"]["n_parent_simulations"]),
        int(config["seeds"]["simulation"]),
    )
    parents = [
        EpidemicTrajectory(parent_batch.L[i], parent_batch.I[i], parent_batch.D[i])
        for i in range(len(parent_batch))
    ]
    crops = crop_rolling_windows(
        parents,
        window_size=window_config.observation_length,
        windows_per_parent=int(config["training"]["windows_per_parent"]),
        boundary_fraction=float(config["training"]["boundary_fraction"]),
        k_m=window_config.k_m,
        seed=int(config["seeds"]["crop"]),
    )
    L, I, D = stack_rolling_windows(crops)
    training_batch = EpidemicBatch(
        L.numpy(), I.numpy(), D.numpy(), window_config, int(config["seeds"]["simulation"])
    )
    evaluation_batch = simulate_epidemics(
        window_config,
        int(config["evaluation"]["n_cases"]),
        int(config["seeds"]["evaluation"]),
    )
    file_paths = paths(output)
    save_epidemic_batch(training_batch, file_paths["training"])
    save_epidemic_batch(evaluation_batch, file_paths["evaluation"])

    start = date.fromisoformat(str(config["evaluation"]["swiss_start_date"]))
    end = date.fromisoformat(str(config["evaluation"]["swiss_end_date"]))
    if smoke:
        end = start + timedelta(days=window_config.observation_length + 2)
    dates, raw = load_ch_range(SWISS_DATA, start, end)
    smooth, method = stl_smooth(raw, period=7)
    np.savez_compressed(
        output / "swiss_long_observations.npz",
        D=smooth.numpy(),
        dates=np.asarray([str(item) for item in dates]),
    )
    (output / "preprocessing.json").write_text(json.dumps({"method": method}, indent=2) + "\n")


def model_settings(config: dict, *, smoke: bool) -> tuple[BayesFlowTrainingConfig, CFMTrainingConfig]:
    bayesflow = BayesFlowTrainingConfig(**config["bayesflow"])
    cfm = CFMTrainingConfig(**config["cfm"])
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
    """Optimize and save the two W=42 rolling-window posterior models."""

    batch = load_epidemic_batch(paths(output)["training"])
    bayesflow_settings, cfm_settings = model_settings(config, smoke=smoke)
    timings = {}

    started = perf_counter()
    bayesflow = train_bayesflow(batch, bayesflow_settings)
    timings["bayesflow"] = perf_counter() - started
    save_posterior(
        bayesflow,
        paths(output)["cnn"],
        build_checkpoint_metadata(
            method="bayesflow",
            architecture="rolling_cnn_lstm_maf",
            simulator=batch.config,
            seed=bayesflow_settings.seed,
            training={**bayesflow_settings.to_dict(), "n_simulations": len(batch)},
        ),
    )

    started = perf_counter()
    cfm = train_cfm(batch, cfm_settings)
    timings["cfm"] = perf_counter() - started
    save_posterior(
        cfm,
        paths(output)["cfm"],
        build_checkpoint_metadata(
            method="flow_matching",
            architecture="rolling_transformer_vector_field",
            simulator=batch.config,
            seed=cfm_settings.seed,
            training={**cfm_settings.to_dict(), "n_simulations": len(batch)},
        ),
    )
    (output / "training_metrics.json").write_text(json.dumps(timings, indent=2) + "\n")


def evaluate(config: dict, output: Path) -> None:
    """Evaluate held-out windows and assemble calendar-aligned Swiss marginals."""

    file_paths = paths(output)
    evaluation_batch = load_epidemic_batch(file_paths["evaluation"])
    draws = int(config["evaluation"]["posterior_draws"])
    steps = int(config["evaluation"]["cfm_ode_steps"])
    checkpoint_map = {"bayesflow": file_paths["cnn"], "cfm": file_paths["cfm"]}
    with np.load(output / "swiss_long_observations.npz") as data:
        swiss_D = torch.as_tensor(data["D"], dtype=torch.float32)
        dates = data["dates"]
    rolling_config = RollingWindowConfig(
        window_size=int(config["evaluation"]["window"]),
        stable_days=int(config["evaluation"]["retained_days"]),
        stride=int(config["evaluation"]["stride"]),
        k_m=evaluation_batch.config.k_m,
    )
    metric_payload = {}
    for method, checkpoint in checkpoint_map.items():
        posterior = load_posterior(checkpoint, expected_config=evaluation_batch.config)
        result = evaluate_posterior(
            posterior,
            evaluation_batch,
            n_samples=draws,
            interval_level=float(config["evaluation"]["interval_level"]),
            n_steps=steps,
        )
        metric_payload[method] = result.summary_metrics

        def sample_window(D_window: torch.Tensor, n_samples: int):
            samples = posterior.sample(D_window, n_samples, n_steps=steps)
            return torch.from_numpy(samples.L[0]), torch.from_numpy(samples.I[0])

        rolling = rolling_marginal_posterior(
            swiss_D,
            sample_window,
            n_samples=draws,
            config=rolling_config,
        )
        quantiles = rolling.quantiles()
        np.savez_compressed(
            output / f"rolling_{method}.npz",
            dates=dates,
            R=quantiles["R"].numpy(),
            I=quantiles["I"].numpy(),
        )
    (output / "evaluation.json").write_text(json.dumps(metric_payload, indent=2) + "\n")


def summarize(config: dict, output: Path) -> None:
    payload = json.loads((output / "evaluation.json").read_text())
    rows = []
    for method, targets in payload.items():
        for target in ("L", "log1p_I"):
            rows.append({"method": method, "target": target, **targets[target]})
    path = output / "rolling_simulation.csv"
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    (output / "summary.csv").write_text(path.read_text())


def render(config: dict, output: Path) -> None:
    fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    for method, label in (("bayesflow", "BayesFlow"), ("cfm", "CFM")):
        with np.load(output / f"rolling_{method}.npz") as data:
            for ax, target in ((axes[0], "R"), (axes[1], "I")):
                values = data[target]
                x = np.arange(values.shape[1])
                ax.fill_between(x, values[0], values[2], alpha=0.14)
                ax.plot(x, values[1], label=label)
    axes[0].axhline(1.0, color="0.3", linestyle="--", linewidth=1)
    axes[0].set_ylabel("R")
    axes[1].set_ylabel("I")
    axes[1].set_xlabel("calendar-aligned latent day")
    axes[0].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(output / "long_period_posterior_comparison_W42.pdf", bbox_inches="tight")
    fig.savefig(output / "smoke_preview.pdf", bbox_inches="tight")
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
        "prepare": lambda: prepare(config, output, smoke=args.smoke),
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
