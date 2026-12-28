#!/usr/bin/env python3
"""Train BayesFlow and CFM models that infer AR(1) phi and sigma."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
from dataclasses import replace
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from plot import render_paper_figures

from paper_metrics.scores import pool_scores, saved_cases, score_days
from sbi_bayesianreproductionnumber.datasets import (
    epidemic_config_from_mapping,
    load_epidemic_batch,
    save_epidemic_batch,
)
from sbi_bayesianreproductionnumber.posterior import (
    build_checkpoint_metadata,
    load_posterior,
    save_posterior,
)
from sbi_bayesianreproductionnumber.simulation import (
    simulate_epidemics,
    simulate_variable_length_epidemics,
    variable_length_simulation_quality,
)
from sbi_bayesianreproductionnumber.simulator.data import load_ch_window, stl_smooth
from sbi_bayesianreproductionnumber.training.api import (
    BayesFlowTrainingConfig,
    CFMTrainingConfig,
    train_bayesflow,
    train_variable_length_cfm,
)

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SWISS_DATA = ROOT / "data/raw/COVID19Cases_geoRegion_July14.csv"
METHODS = ("bayesflow", "cfm")


def load_config() -> dict:
    return yaml.safe_load((HERE / "config.yaml").read_text())


def smoke_config(config: dict) -> dict:
    config = copy.deepcopy(config)
    smoke = config["smoke"]
    config["simulator"]["observation_length"] = smoke["observation_length"]
    config["training"]["n_simulations"] = smoke["n_simulations"]
    config["evaluation"]["n_cases"] = smoke["n_cases"]
    config["evaluation"]["posterior_draws"] = smoke["posterior_draws"]
    config["evaluation"]["cfm_ode_steps"] = smoke["cfm_ode_steps"]
    config["training"]["cfm_minimum_length"] = smoke["cfm_minimum_length"]
    config["training"]["cfm_maximum_length"] = smoke["cfm_maximum_length"]
    config["evaluation"]["device"] = "cpu"
    return config


def checkpoint_path(output: Path, method: str) -> Path:
    return output / "checkpoints" / ("bayesflow.pkl" if method == "bayesflow" else "cfm.pt")


def paired_test(config, *, smoke=False):
    """Sample each pair of priors once, retrying at most 20 times for that pair."""
    sim = epidemic_config_from_mapping(config["simulator"])
    cases = simulate_variable_length_epidemics(
        sim,
        config["evaluation"]["n_cases"],
        sim.observation_length,
        sim.observation_length,
        config["seeds"]["evaluation"],
        max_resample=config["training"]["cfm_max_resample"],
    )
    fields = (*config["evaluation_sha256"], "degenerate")
    arrays = {key: np.asarray([getattr(case, key) for case in cases]) for key in fields}
    if not smoke:
        for key, digest in config["evaluation_sha256"].items():
            if hashlib.sha256(arrays[key].tobytes()).hexdigest() != digest:
                raise ValueError(f"{key} does not match the archived 200-case cohort")
    return arrays


def prepare(config: dict, output: Path, *, smoke: bool) -> None:
    simulator = epidemic_config_from_mapping(config["simulator"])
    np.savez_compressed(output / "paired.npz", **paired_test(config, smoke=smoke))
    training = simulate_epidemics(
        simulator, config["training"]["n_simulations"], config["seeds"]["bayesflow_simulation"]
    )
    save_epidemic_batch(training, output / "training.npz")
    start = date.fromisoformat(str(config["evaluation"]["swiss_start_date"]))
    raw = load_ch_window(SWISS_DATA, start, T=simulator.observation_length)
    smooth, method = stl_smooth(raw, period=7)
    np.savez_compressed(output / "swiss_observations.npz", D=smooth.numpy())
    (output / "preprocessing.json").write_text(json.dumps({"method": method}, indent=2) + "\n")


def bayesflow_settings(config: dict, seed: int, *, smoke: bool) -> BayesFlowTrainingConfig:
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


def cfm_settings(config: dict, seed: int, *, smoke: bool) -> CFMTrainingConfig:
    settings = CFMTrainingConfig(**{**config["cfm"], "seed": seed})
    if smoke:
        settings = replace(
            settings,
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
    return settings


def target_order(simulator, method: str) -> list[str]:
    phi_target = "phi" if method == "bayesflow" else "scaled_logit_phi"
    sigma_target = "log_sigma" if method == "bayesflow" else "scaled_logit_log_sigma"
    return (
        ["L", "log1p_I"]
        + ([phi_target] if simulator.infer_phi else [])
        + ([sigma_target] if simulator.infer_sigma else [])
    )


def train(config: dict, output: Path, *, smoke: bool) -> None:
    """Fit one CNN–LSTM MAF and one variable-length CFM with joint targets."""

    minimum_length = int(config["training"]["cfm_minimum_length"])
    maximum_length = int(config["training"]["cfm_maximum_length"])
    n_simulations = int(config["training"]["n_simulations"])
    fixed_batch = load_epidemic_batch(output / "training.npz")

    bayesflow = bayesflow_settings(
        config,
        int(config["seeds"]["bayesflow_training"]),
        smoke=smoke,
    )
    estimator = train_bayesflow(fixed_batch, bayesflow)
    save_posterior(
        estimator,
        checkpoint_path(output, "bayesflow"),
        build_checkpoint_metadata(
            method="bayesflow",
            architecture="cnn_lstm_maf_with_ar1_targets",
            simulator=fixed_batch.config,
            seed=bayesflow.seed,
            training={
                **bayesflow.to_dict(),
                "n_simulations": len(fixed_batch),
                "infer_phi": fixed_batch.config.infer_phi,
                "infer_sigma": fixed_batch.config.infer_sigma,
                "target_order": target_order(fixed_batch.config, "bayesflow"),
            },
        ),
    )

    cfm_data = simulate_variable_length_epidemics(
        fixed_batch.config,
        n=n_simulations,
        minimum_length=minimum_length,
        maximum_length=maximum_length,
        seed=int(config["seeds"]["cfm_simulation"]),
        max_resample=int(config["training"]["cfm_max_resample"]),
    )
    simulation_quality = variable_length_simulation_quality(cfm_data)
    cfm = cfm_settings(
        config,
        int(config["seeds"]["cfm_training"]),
        smoke=smoke,
    )
    posterior = train_variable_length_cfm(
        cfm_data,
        cfm,
        k_m=fixed_batch.config.k_m,
        infer_phi=fixed_batch.config.infer_phi,
        infer_sigma=fixed_batch.config.infer_sigma,
        phi_range=fixed_batch.config.phi_range,
        sigma_range=fixed_batch.config.sigma_range,
    )
    metadata_simulator = replace(fixed_batch.config, observation_length=maximum_length)
    save_posterior(
        posterior,
        checkpoint_path(output, "cfm"),
        build_checkpoint_metadata(
            method="flow_matching",
            architecture="variable_length_transformer_with_ar1_tokens",
            simulator=metadata_simulator,
            seed=cfm.seed,
            training={
                **cfm.to_dict(),
                "n_simulations": len(cfm_data),
                "minimum_observation_length": minimum_length,
                "maximum_observation_length": maximum_length,
                "length_distribution": "discrete_uniform",
                "infer_phi": fixed_batch.config.infer_phi,
                "infer_sigma": fixed_batch.config.infer_sigma,
                "target_order": target_order(fixed_batch.config, "cfm"),
                "simulation_quality": simulation_quality,
            },
        ),
    )
    (output / "cfm_simulation_quality.json").write_text(
        json.dumps(simulation_quality, indent=2) + "\n"
    )


def evaluate(config: dict, output: Path, *, smoke: bool) -> None:
    """Table 8 and Figure 8 use the same two fitted estimators."""
    settings = config["evaluation"]
    draws = settings["posterior_draws"]
    steps = settings["cfm_ode_steps"]
    with np.load(output / "paired.npz") as f:
        truth = dict(f)
    with np.load(output / "swiss_observations.npz") as f:
        swiss_D = f["D"]
    sim = epidemic_config_from_mapping(config["simulator"])
    targets = {"phi": "phi", "sigma": "sigma", "L": "L", "log1p_I": "I"}
    swiss, scores = {}, {}
    for method in METHODS:
        model = load_posterior(
            checkpoint_path(output, method), expected_config=sim, device=settings["device"]
        )
        by_target = {target: [] for target in targets}
        for i, obs in enumerate(truth["D"]):
            torch.manual_seed(config["seeds"][method + "_posterior"] + i + 1)
            samples = model.sample(obs, draws, n_steps=steps)
            for target, key in targets.items():
                stats = score_days(truth[key][i], getattr(samples, key)[0], discrete=key == "I")
                by_target[target].append(stats)
        for target, cases in by_target.items():
            for field in cases[0]:
                scores[f"{method}__{target}__{field}"] = np.stack([case[field] for case in cases])
        torch.manual_seed(config["seeds"]["swiss"])
        n = 64 if smoke else settings["swiss_draws"][method]
        samples = model.sample(swiss_D, n, n_steps=steps)
        for key in targets.values():
            swiss[f"{method}_{key}"] = getattr(samples, key)[0]
    np.savez_compressed(
        output / "joint_scores.npz",
        **scores,
        **{k: truth[k] for k in ("phi", "sigma", "resample_attempts", "degenerate")},
    )
    np.savez_compressed(output / "swiss_joint.npz", **swiss)


def summarize(config: dict, output: Path) -> None:
    settings = config["evaluation"]
    rows = []
    with np.load(output / "joint_scores.npz") as scores:
        for method in METHODS:
            for target in ("phi", "sigma", "L", "log1p_I"):
                sim = config["simulator"]
                days = (
                    sim["observation_length"] + sim["k_m"] - 1 if target in ("L", "log1p_I") else 1
                )
                cases = saved_cases(scores, method, target, settings["n_cases"], days)
                rows.append(
                    dict(
                        method=method,
                        target=target,
                        **pool_scores(cases, settings["posterior_draws"]),
                    )
                )
    df = pd.DataFrame(rows)
    df.to_csv(output / "ar1_parameter_recovery.csv", index=False)
    df.to_csv(output / "summary.csv", index=False)


def render(config: dict, output: Path, *, smoke: bool) -> None:
    render_paper_figures(output, smoke=smoke)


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
        "prepare": lambda: prepare(config, output, smoke=args.smoke),
        "train": lambda: train(config, output, smoke=args.smoke),
        "evaluate": lambda: evaluate(config, output, smoke=args.smoke),
        "summarize": lambda: summarize(config, output),
        "render": lambda: render(config, output, smoke=args.smoke),
    }
    if args.stage == "all":
        for function in stages.values():
            function()
    else:
        stages[args.stage]()


if __name__ == "__main__":
    main()
