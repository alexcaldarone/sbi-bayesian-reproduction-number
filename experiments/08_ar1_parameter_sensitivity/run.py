#!/usr/bin/env python3
"""Train BayesFlow models that infer sigma, phi, or both AR(1) parameters."""

from __future__ import annotations

import argparse
import copy
import csv
from dataclasses import replace
from datetime import date
import json
from pathlib import Path
import shutil

import numpy as np
import yaml

from sbi_bayesianreproductionnumber.datasets import (
    epidemic_config_from_mapping,
    load_epidemic_batch,
    save_epidemic_batch,
)
from sbi_bayesianreproductionnumber.evaluation.ar1_parameter_recovery import (
    joint_phi_sigma_metrics,
    plot_joint_phi_sigma,
    plot_scalar_recovery,
    scalar_recovery_metrics,
)
from sbi_bayesianreproductionnumber.evaluation.metrics import trajectory_metrics
from sbi_bayesianreproductionnumber.posterior import (
    build_checkpoint_metadata,
    load_posterior,
    save_posterior,
)
from sbi_bayesianreproductionnumber.simulation import simulate_epidemics
from sbi_bayesianreproductionnumber.simulator.data import load_ch_window, stl_smooth
from sbi_bayesianreproductionnumber.training.api import BayesFlowTrainingConfig, train_bayesflow


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SWISS_DATA = ROOT / "data/raw/COVID19Cases_geoRegion_July14.csv"
VARIANTS = {
    "infer_sigma": (False, True),
    "infer_phi": (True, False),
    "infer_phi_sigma": (True, True),
}


def load_config() -> dict:
    return yaml.safe_load((HERE / "config.yaml").read_text())


def smoke_config(config: dict) -> dict:
    config = copy.deepcopy(config)
    smoke = config["smoke"]
    config["simulator"]["observation_length"] = smoke["observation_length"]
    config["training"]["n_simulations"] = smoke["n_simulations"]
    config["evaluation"]["n_cases"] = smoke["n_cases"]
    config["evaluation"]["posterior_draws"] = smoke["posterior_draws"]
    return config


def variant_config(config: dict, name: str):
    base = epidemic_config_from_mapping(config["simulator"])
    infer_phi, infer_sigma = VARIANTS[name]
    return replace(base, infer_phi=infer_phi, infer_sigma=infer_sigma)


def dataset_path(output: Path, variant: str, split: str) -> Path:
    return output / f"datasets/{variant}_{split}.npz"


def checkpoint_path(output: Path, variant: str) -> Path:
    return output / f"checkpoints/{variant}.pkl"


def prepare(config: dict, output: Path) -> None:
    """Simulate separate train/test sets from each declared scalar prior."""

    for index, name in enumerate(VARIANTS):
        simulator = variant_config(config, name)
        training = simulate_epidemics(
            simulator,
            int(config["training"]["n_simulations"]),
            int(config["seeds"]["simulation"]) + index * 10_000,
        )
        evaluation = simulate_epidemics(
            simulator,
            int(config["evaluation"]["n_cases"]),
            int(config["seeds"]["evaluation"]) + index * 10_000,
        )
        save_epidemic_batch(training, dataset_path(output, name, "training"))
        save_epidemic_batch(evaluation, dataset_path(output, name, "evaluation"))

    simulator = variant_config(config, "infer_phi_sigma")
    start = date.fromisoformat(str(config["evaluation"]["swiss_start_date"]))
    raw = load_ch_window(SWISS_DATA, start, T=simulator.observation_length)
    smooth, method = stl_smooth(raw, period=7)
    np.savez_compressed(output / "swiss_observations.npz", D=smooth.numpy())
    (output / "preprocessing.json").write_text(json.dumps({"method": method}, indent=2) + "\n")


def training_settings(config: dict, seed: int, *, smoke: bool) -> BayesFlowTrainingConfig:
    settings = BayesFlowTrainingConfig(**{**config["bayesflow"], "seed": seed})
    if smoke:
        settings = replace(
            settings,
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
    return settings


def train(config: dict, output: Path, *, smoke: bool) -> None:
    """Optimize all three scalar-augmented MAF posterior estimators."""

    for index, name in enumerate(VARIANTS):
        batch = load_epidemic_batch(dataset_path(output, name, "training"))
        settings = training_settings(config, int(config["seeds"]["training"]) + index, smoke=smoke)
        estimator = train_bayesflow(batch, settings)
        save_posterior(
            estimator,
            checkpoint_path(output, name),
            build_checkpoint_metadata(
                method="bayesflow",
                architecture="cnn_lstm_maf_with_ar1_targets",
                simulator=batch.config,
                seed=settings.seed,
                training={
                    **settings.to_dict(),
                    "n_simulations": len(batch),
                    "infer_phi": batch.config.infer_phi,
                    "infer_sigma": batch.config.infer_sigma,
                    "target_order": ["L", "log1p_I"]
                    + (["phi"] if batch.config.infer_phi else [])
                    + (["log_sigma"] if batch.config.infer_sigma else []),
                },
            ),
        )


def evaluate(config: dict, output: Path) -> None:
    """Evaluate trajectory and scalar recovery from newly drawn posteriors."""

    draws = int(config["evaluation"]["posterior_draws"])
    with np.load(output / "swiss_observations.npz") as data:
        swiss_D = data["D"]
    payload = {}
    for name in VARIANTS:
        batch = load_epidemic_batch(dataset_path(output, name, "evaluation"))
        posterior = load_posterior(checkpoint_path(output, name), expected_config=batch.config)
        samples = posterior.sample(batch.D, draws)
        swiss_samples = posterior.sample(swiss_D, draws)
        metrics = {
            "L": trajectory_metrics(batch.L, samples.L),
            "log1p_I": trajectory_metrics(np.log1p(batch.I), np.log1p(samples.I)),
        }
        scalar = {}
        if batch.phi is not None and samples.phi is not None:
            scalar["phi"] = scalar_recovery_metrics(
                batch.phi,
                samples.phi,
                prior_width=batch.config.phi_range[1] - batch.config.phi_range[0],
            )
        if batch.sigma is not None and samples.sigma is not None:
            scalar["sigma"] = scalar_recovery_metrics(
                batch.sigma,
                samples.sigma,
                prior_width=batch.config.sigma_range[1] - batch.config.sigma_range[0],
            )
        if samples.phi is not None and samples.sigma is not None:
            scalar["joint"] = joint_phi_sigma_metrics(
                batch.phi, batch.sigma, samples.phi, samples.sigma
            )
        payload[name] = {"trajectory": metrics, "scalar": scalar}
        arrays = {"L": samples.L, "I": samples.I}
        if samples.phi is not None:
            arrays["phi"] = samples.phi
            arrays["swiss_phi"] = swiss_samples.phi
        if samples.sigma is not None:
            arrays["sigma"] = samples.sigma
            arrays["swiss_sigma"] = swiss_samples.sigma
        np.savez_compressed(output / f"posteriors/{name}.npz", **arrays)
    (output / "evaluation.json").write_text(json.dumps(payload, indent=2) + "\n")


def summarize(config: dict, output: Path) -> None:
    payload = json.loads((output / "evaluation.json").read_text())
    rows = []
    for variant, values in payload.items():
        for parameter, metrics in values["scalar"].items():
            if parameter == "joint":
                continue
            rows.append({"variant": variant, "parameter": parameter, **metrics})
    path = output / "ar1_parameter_recovery.csv"
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    (output / "summary.csv").write_text(path.read_text())


def render(config: dict, output: Path) -> None:
    phi_batch = load_epidemic_batch(dataset_path(output, "infer_phi", "evaluation"))
    sigma_batch = load_epidemic_batch(dataset_path(output, "infer_sigma", "evaluation"))
    joint_batch = load_epidemic_batch(dataset_path(output, "infer_phi_sigma", "evaluation"))
    with np.load(output / "posteriors/infer_phi.npz") as samples:
        plot_scalar_recovery(
            phi_batch.phi,
            samples["phi"],
            name="phi",
            prior_lo=phi_batch.config.phi_range[0],
            prior_hi=phi_batch.config.phi_range[1],
            out_path=output / "inferred_phi_extension.pdf",
        )
    with np.load(output / "posteriors/infer_sigma.npz") as samples:
        plot_scalar_recovery(
            sigma_batch.sigma,
            samples["sigma"],
            name="sigma",
            prior_lo=sigma_batch.config.sigma_range[0],
            prior_hi=sigma_batch.config.sigma_range[1],
            out_path=output / "inferred_sigma_extension.pdf",
        )
    with np.load(output / "posteriors/infer_phi_sigma.npz") as samples:
        plot_joint_phi_sigma(
            joint_batch.phi,
            joint_batch.sigma,
            samples["phi"],
            samples["sigma"],
            output / "inferred_phi_sigma_extension.pdf",
        )
    shutil.copyfile(output / "inferred_phi_sigma_extension.pdf", output / "smoke_preview.pdf")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", nargs="?", default="all", choices=("prepare", "train", "evaluate", "summarize", "render", "all"))
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    config = smoke_config(load_config()) if args.smoke else load_config()
    output = HERE / (".smoke" if args.smoke else "outputs")
    output.mkdir(parents=True, exist_ok=True)
    (output / "posteriors").mkdir(parents=True, exist_ok=True)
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
