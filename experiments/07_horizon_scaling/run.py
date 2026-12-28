#!/usr/bin/env python3
"""Train and evaluate independent BayesFlow and CFM models at T=100--500."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
import yaml
from plot import render_paper_figures

from paper_metrics.scaling import TARGETS, horizon_case, horizon_fit, horizon_table
from paper_metrics.scores import central90
from sbi_bayesianreproductionnumber.datasets import (
    epidemic_config_from_mapping,
    load_epidemic_batch,
    save_epidemic_batch,
)
from sbi_bayesianreproductionnumber.evaluation.horizons import sample_batch
from sbi_bayesianreproductionnumber.posterior import (
    build_checkpoint_metadata,
    load_posterior,
    save_posterior,
)
from sbi_bayesianreproductionnumber.simulation import simulate_epidemics
from sbi_bayesianreproductionnumber.training.api import (
    BayesFlowTrainingConfig,
    CFMTrainingConfig,
    train_bayesflow,
    train_cfm,
)
from sbi_bayesianreproductionnumber.types import EpidemicBatch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def load_config() -> dict:
    return yaml.safe_load((HERE / "config.yaml").read_text())


def smoke_config(config: dict) -> dict:
    config = json.loads(json.dumps(config))
    smoke = config["smoke"]
    config["evaluation"]["horizons"] = smoke["horizons"]
    config["training"]["seeds"] = smoke["training_seeds"]
    config["training"]["n_simulations"] = smoke["n_simulations"]
    config["training"]["n_validation"] = smoke["n_validation"]
    config["evaluation"]["n_cases"] = smoke["n_cases"]
    config["evaluation"]["posterior_draws"] = smoke["posterior_draws"]
    config["evaluation"]["cfm_ode_steps"] = smoke["cfm_ode_steps"]
    return config


def dataset_path(output: Path, horizon: int, split: str) -> Path:
    return output / f"datasets/T{horizon:04d}_{split}.npz"


def checkpoint_path(output: Path, horizon: int, method: str, seed: int) -> Path:
    extension = ".pkl" if method == "bayesflow" else ".pt"
    return output / f"checkpoints/T{horizon:04d}/{method}_seed{seed}{extension}"


def prepare(config: dict, output: Path) -> None:
    """Simulate one frozen training and test dataset for every horizon."""

    base = epidemic_config_from_mapping(config["simulator"])
    splits = [
        ("training", config["training"]["n_simulations"], 10000),
        ("validation", config["training"]["n_validation"], 20000),
        ("evaluation", config["evaluation"]["n_cases"], 30000),
    ]
    for horizon in config["evaluation"]["horizons"]:
        simulator = replace(base, observation_length=horizon)
        for name, n, offset in splits:
            batch = simulate_epidemics(
                simulator,
                n,
                config["seeds"]["simulation"] + offset,
                archive_draw_order=True,
                legacy_rng=False,
            )
            if name == "evaluation" and output.name != ".smoke":
                digest = hashlib.sha256(batch.D.astype("<f4").tobytes()).hexdigest()
                if digest != config["test_sha256"][horizon]:
                    raise ValueError(f"T={horizon} held-out detections changed")
            save_epidemic_batch(batch, dataset_path(output, horizon, name))


def training_settings(config: dict, horizon: int, seed: int, *, smoke: bool):
    bayesflow = BayesFlowTrainingConfig(**{**config["bayesflow"], "seed": seed})
    physical_batch = sample_batch(horizon)
    cfm = CFMTrainingConfig(
        **{
            **config["cfm"],
            "seed": seed,
            "physical_batch_size": physical_batch,
        }
    )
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


def trainable_parameters(model) -> int:
    """Count the optimized module parameters for the compute figure."""

    candidate = getattr(model, "posterior", model)
    candidate = getattr(candidate, "posterior_estimator", candidate)
    return int(
        sum(parameter.numel() for parameter in candidate.parameters() if parameter.requires_grad)
    )


def reset_peak_memory(device: str) -> None:
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()


def peak_memory(device: str) -> int:
    if device.startswith("cuda") and torch.cuda.is_available():
        return int(torch.cuda.max_memory_allocated())
    return 0


def train(config: dict, output: Path, *, smoke: bool) -> None:
    """Optimize 2 x horizons x seeds distinct posterior models."""

    timing_rows = []
    for horizon in config["evaluation"]["horizons"]:
        batch = load_epidemic_batch(dataset_path(output, horizon, "training"))
        validation = load_epidemic_batch(dataset_path(output, horizon, "validation"))
        combined = EpidemicBatch(
            *(np.concatenate([getattr(batch, k), getattr(validation, k)]) for k in ("L", "I", "D")),
            batch.config,
            batch.seed,
        )
        for seed in config["training"]["seeds"]:
            bayesflow_settings, cfm_settings = training_settings(
                config, horizon, int(seed), smoke=smoke
            )

            bayesflow_settings = replace(
                bayesflow_settings, validation_fraction=len(validation) / len(combined)
            )
            reset_peak_memory(bayesflow_settings.device)
            started = perf_counter()
            bayesflow = train_bayesflow(combined, bayesflow_settings)
            if not smoke and torch.cuda.is_available():
                torch.cuda.synchronize()
            seconds = perf_counter() - started
            checkpoint = checkpoint_path(output, horizon, "bayesflow", seed)
            save_posterior(
                bayesflow,
                checkpoint,
                build_checkpoint_metadata(
                    method="bayesflow",
                    architecture="fixed_horizon_cnn_lstm_maf",
                    simulator=batch.config,
                    seed=seed,
                    training={**bayesflow_settings.to_dict(), "n_simulations": len(batch)},
                ),
            )
            timing_rows.append(
                {
                    "T": horizon,
                    "seed": seed,
                    "method": "bayesflow",
                    "training_seconds": seconds,
                    "hardware": torch.cuda.get_device_name()
                    if not smoke and torch.cuda.is_available()
                    else "cpu",
                    "trainable_parameters": trainable_parameters(bayesflow),
                    "peak_gpu_memory_bytes": peak_memory(bayesflow_settings.device),
                }
            )

            del bayesflow
            reset_peak_memory(cfm_settings.device)
            started = perf_counter()
            cfm = train_cfm(batch, cfm_settings, validation=validation)
            if not smoke and torch.cuda.is_available():
                torch.cuda.synchronize()
            seconds = perf_counter() - started
            checkpoint = checkpoint_path(output, horizon, "cfm", seed)
            save_posterior(
                cfm,
                checkpoint,
                build_checkpoint_metadata(
                    method="flow_matching",
                    architecture="fixed_horizon_transformer_vector_field",
                    simulator=batch.config,
                    seed=seed,
                    training={**cfm_settings.to_dict(), "n_simulations": len(batch)},
                ),
            )
            timing_rows.append(
                {
                    "T": horizon,
                    "seed": seed,
                    "method": "cfm",
                    "training_seconds": seconds,
                    "hardware": torch.cuda.get_device_name()
                    if not smoke and torch.cuda.is_available()
                    else "cpu",
                    "trainable_parameters": trainable_parameters(cfm),
                    "peak_gpu_memory_bytes": peak_memory(cfm_settings.device),
                }
            )
            del cfm
    with (output / "training_times.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=timing_rows[0].keys())
        writer.writeheader()
        writer.writerows(timing_rows)


def score_test(model, batch, draws, steps, chunk):
    """Stream case scores to avoid storing hundreds of millions of samples at T=500."""
    per_case = []
    hist = {key: np.zeros(draws + 1, dtype=int) for key in TARGETS}
    for i, d in enumerate(batch.D):
        post = model.sample(d, draws, n_steps=steps, max_batch=chunk)
        row = {"case": i}
        for key, y, x in [("L", batch.L[i], post.L[0]), ("log1p_I", batch.I[i], post.I[0])]:
            if len(x) != draws:
                raise ValueError(f"Incorrect number of draws for {key}, case {i}")
            daily = horizon_case(key, y, x)
            hist[key] += np.bincount(daily["rank"], minlength=draws + 1)
            row[key] = dict(
                mse=float(daily["squared_error"].mean()),
                coverage90=float(daily["coverage90"].mean()),
                crps=float(daily["crps"].mean()),
            )
        per_case.append(row)
    summary = {
        key: horizon_fit(pd.DataFrame([r[key] for r in per_case]), hist[key]) for key in TARGETS
    }
    return dict(per_case_metrics=per_case, summary_metrics=summary)


def evaluate(config: dict, output: Path) -> None:
    """Reload every horizon checkpoint and evaluate on the corresponding test set."""

    draws = int(config["evaluation"]["posterior_draws"])
    steps = int(config["evaluation"]["cfm_ode_steps"])
    torch.manual_seed(config["seeds"]["evaluation"])
    device = "cpu" if output.name == ".smoke" else config["cfm"]["device"]
    for horizon in config["evaluation"]["horizons"]:
        batch = load_epidemic_batch(dataset_path(output, horizon, "evaluation"))
        for seed in config["training"]["seeds"]:
            for method in ("bayesflow", "cfm"):
                posterior = load_posterior(
                    checkpoint_path(output, horizon, method, seed),
                    expected_config=batch.config,
                    device=device,
                )
                torch.manual_seed(config["seeds"]["evaluation"])
                result = score_test(posterior, batch, draws, steps, sample_batch(horizon))
                path = output / f"evaluations/T{horizon:04d}/{method}_seed{seed}.json"
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps(result, indent=2) + "\n")
                if horizon == 308 and seed == config["training"]["seeds"][0]:
                    swiss_path = (
                        ROOT
                        / "experiments/05_long_period_rolling/outputs/swiss_long_observations.npz"
                    )
                    if swiss_path.exists():
                        with np.load(swiss_path) as swiss:
                            observations = swiss["D"]
                            observed_dates = swiss["dates"]
                        if observations.size != horizon:
                            raise ValueError(
                                f"Swiss series has T={observations.size}; expected {horizon}"
                            )
                        samples = posterior.sample(
                            observations, draws, n_steps=steps, max_batch=sample_batch(horizon)
                        )
                        latent_start = np.datetime64(str(observed_dates[0])) - np.timedelta64(
                            batch.config.k_m, "D"
                        )
                        latent_dates = latent_start + np.arange(batch.config.n_dyn)
                        np.savez_compressed(
                            output / f"swiss_direct_{method}.npz",
                            dates=latent_dates.astype(str),
                            R=central90(np.exp(samples.L[0])),
                            I=central90(samples.I[0]),
                        )


def summarize(config: dict, output: Path) -> None:
    """Table 9 reports the sample standard deviation over fits, not the SE."""
    rows = []
    for horizon in config["evaluation"]["horizons"]:
        for method in ("bayesflow", "cfm"):
            for seed in config["training"]["seeds"]:
                path = output / f"evaluations/T{horizon:04d}/{method}_seed{seed}.json"
                result = json.loads(path.read_text())
                if len(result["per_case_metrics"]) != config["evaluation"]["n_cases"]:
                    raise ValueError(f"Incomplete cohort in {path}")
                for target in TARGETS:
                    x = result["summary_metrics"][target]
                    values = [x[k] for k in ("rmse", "crps", "coverage90", "rank_ks")]
                    if not np.isfinite(values).all():
                        raise ValueError(f"Nonfinite metrics in {path}")
                    rows.append([target, horizon, method, seed, *values])
    summary = horizon_table(rows, output, smoke=output.name == ".smoke")
    summary.to_csv(output / "horizon_metrics.csv", index=False)
    summary.to_csv(output / "summary.csv", index=False)


def render(config: dict, output: Path) -> None:
    """Render Figure 6 and, when all three fits exist, Figure 9."""

    rolling_output = ROOT / "experiments/05_long_period_rolling/outputs"
    render_paper_figures(config, output, rolling_output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage",
        nargs="?",
        default="all",
        choices=("prepare", "train", "evaluate", "summarize", "render", "all"),
    )
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    config = smoke_config(load_config()) if args.smoke else load_config()
    output = HERE / (".smoke" if args.smoke else "outputs")
    output.mkdir(parents=True, exist_ok=True)
    stages = {
        "prepare": lambda: prepare(config, output),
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
