#!/usr/bin/env python3
"""Train BayesFlow and CFM models that infer AR(1) phi and sigma."""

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
    scalar_recovery_by_length,
    scalar_recovery_metrics,
)
from sbi_bayesianreproductionnumber.evaluation.metrics import trajectory_metrics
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
VARIANTS = {
    "infer_sigma": (False, True),
    "infer_phi": (True, False),
    "infer_phi_sigma": (True, True),
}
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


def variant_config(config: dict, name: str):
    base = epidemic_config_from_mapping(config["simulator"])
    infer_phi, infer_sigma = VARIANTS[name]
    return replace(base, infer_phi=infer_phi, infer_sigma=infer_sigma)


def dataset_path(output: Path, variant: str, split: str) -> Path:
    return output / f"datasets/{variant}_{split}.npz"


def checkpoint_path(output: Path, method: str, variant: str) -> Path:
    extension = ".pkl" if method == "bayesflow" else ".pt"
    return output / f"checkpoints/{method}_{variant}{extension}"


def prepare(config: dict, output: Path) -> None:
    """Simulate separate train/test sets from each declared scalar prior."""

    for index, name in enumerate(VARIANTS):
        simulator = variant_config(config, name)
        training = simulate_epidemics(
            simulator,
            int(config["training"]["n_simulations"]),
            int(config["seeds"]["bayesflow_simulation"]) + index * 10_000,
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


def length_bins(minimum: int, maximum: int, width: int) -> tuple[tuple[int, int], ...]:
    return tuple(
        (lower, min(lower + width - 1, maximum))
        for lower in range(minimum, maximum + 1, width)
    )


def train(config: dict, output: Path, *, smoke: bool) -> None:
    """Train six explicit models: two methods for each AR(1) target variant."""

    minimum_length = int(config["training"]["cfm_minimum_length"])
    maximum_length = int(config["training"]["cfm_maximum_length"])
    n_simulations = int(config["training"]["n_simulations"])
    simulation_quality = {}

    for index, name in enumerate(VARIANTS):
        fixed_batch = load_epidemic_batch(dataset_path(output, name, "training"))

        bayesflow = bayesflow_settings(
            config,
            int(config["seeds"]["bayesflow_training"]) + index,
            smoke=smoke,
        )
        estimator = train_bayesflow(fixed_batch, bayesflow)
        save_posterior(
            estimator,
            checkpoint_path(output, "bayesflow", name),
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
            seed=int(config["seeds"]["cfm_simulation"]) + index * 10_000,
            max_resample=int(config["training"]["cfm_max_resample"]),
        )
        simulation_quality[name] = variable_length_simulation_quality(cfm_data)
        cfm = cfm_settings(
            config,
            int(config["seeds"]["cfm_training"]) + index,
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
        metadata_simulator = replace(
            fixed_batch.config, observation_length=maximum_length
        )
        save_posterior(
            posterior,
            checkpoint_path(output, "cfm", name),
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
                    "simulation_quality": simulation_quality[name],
                },
            ),
        )
    (output / "cfm_simulation_quality.json").write_text(
        json.dumps(simulation_quality, indent=2) + "\n"
    )


def evaluate_variable_length_cfm(
    config: dict,
    output: Path,
    variant: str,
    variant_index: int,
    posterior,
    draws: int,
    n_steps: int,
) -> dict:
    """Reproduce the source branch's held-out variable-length CFM evaluation."""

    simulator = variant_config(config, variant)
    minimum = int(config["training"]["cfm_minimum_length"])
    maximum = int(config["training"]["cfm_maximum_length"])
    trajectories = simulate_variable_length_epidemics(
        simulator,
        n=int(config["evaluation"]["n_cases"]),
        minimum_length=minimum,
        maximum_length=maximum,
        seed=int(config["seeds"]["cfm_variable_evaluation"]) + variant_index * 10_000,
        max_resample=int(config["training"]["cfm_max_resample"]),
    )
    lengths = np.asarray([item.D.size for item in trajectories], dtype=int)
    phi_truth = np.asarray(
        [item.phi for item in trajectories], dtype=float
    ) if simulator.infer_phi else None
    sigma_truth = np.asarray(
        [item.sigma for item in trajectories], dtype=float
    ) if simulator.infer_sigma else None
    phi_samples = []
    sigma_samples = []
    for item in trajectories:
        samples = posterior.sample(item.D, draws, n_steps=n_steps)
        if samples.phi is not None:
            phi_samples.append(samples.phi[0])
        if samples.sigma is not None:
            sigma_samples.append(samples.sigma[0])

    bins = length_bins(
        minimum,
        maximum,
        int(config["evaluation"]["cfm_length_bin_width"]),
    )
    metrics = {"simulation_quality": variable_length_simulation_quality(trajectories)}
    arrays = {"observation_length": lengths}
    if phi_samples:
        phi_draws = np.stack(phi_samples)
        arrays.update(phi_truth=phi_truth, phi=phi_draws)
        metrics["phi"] = {
            "overall": scalar_recovery_metrics(
                phi_truth,
                phi_draws,
                prior_width=simulator.phi_range[1] - simulator.phi_range[0],
            ),
            "by_length": scalar_recovery_by_length(
                phi_truth, phi_draws, lengths, bins
            ),
        }
    if sigma_samples:
        sigma_draws = np.stack(sigma_samples)
        arrays.update(sigma_truth=sigma_truth, sigma=sigma_draws)
        metrics["sigma"] = {
            "overall": scalar_recovery_metrics(
                sigma_truth,
                sigma_draws,
                prior_width=simulator.sigma_range[1] - simulator.sigma_range[0],
            ),
            "by_length": scalar_recovery_by_length(
                sigma_truth, sigma_draws, lengths, bins
            ),
        }
    if phi_samples and sigma_samples:
        metrics["joint"] = joint_phi_sigma_metrics(
            phi_truth, sigma_truth, np.stack(phi_samples), np.stack(sigma_samples)
        )
    np.savez_compressed(
        output / f"posteriors/cfm_{variant}_variable_length.npz", **arrays
    )
    return metrics


def evaluate(config: dict, output: Path) -> None:
    """Evaluate both methods on the same fixed-length test epidemics."""

    draws = int(config["evaluation"]["posterior_draws"])
    n_steps = int(config["evaluation"]["cfm_ode_steps"])
    device = str(config["evaluation"]["device"])
    with np.load(output / "swiss_observations.npz") as data:
        swiss_D = data["D"]
    payload = {}
    for variant_index, name in enumerate(VARIANTS):
        batch = load_epidemic_batch(dataset_path(output, name, "evaluation"))
        payload[name] = {}
        for method in METHODS:
            posterior = load_posterior(
                checkpoint_path(output, method, name),
                expected_config=batch.config,
                device=device,
            )
            samples = posterior.sample(batch.D, draws, n_steps=n_steps)
            swiss_samples = posterior.sample(swiss_D, draws, n_steps=n_steps)
            metrics = {
                "L": trajectory_metrics(batch.L, samples.L),
                "log1p_I": trajectory_metrics(
                    np.log1p(batch.I), np.log1p(samples.I)
                ),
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
            payload[name][method] = {"trajectory": metrics, "scalar": scalar}
            if method == "cfm":
                payload[name][method]["variable_length_scalar"] = (
                    evaluate_variable_length_cfm(
                        config,
                        output,
                        name,
                        variant_index,
                        posterior,
                        draws,
                        n_steps,
                    )
                )
            arrays = {"L": samples.L, "I": samples.I}
            if samples.phi is not None:
                arrays["phi"] = samples.phi
                arrays["swiss_phi"] = swiss_samples.phi
            if samples.sigma is not None:
                arrays["sigma"] = samples.sigma
                arrays["swiss_sigma"] = swiss_samples.sigma
            np.savez_compressed(
                output / f"posteriors/{method}_{name}.npz", **arrays
            )
    (output / "evaluation.json").write_text(json.dumps(payload, indent=2) + "\n")


def summarize(config: dict, output: Path) -> None:
    payload = json.loads((output / "evaluation.json").read_text())
    rows = []
    for variant, methods in payload.items():
        for method, values in methods.items():
            for parameter, metrics in values["scalar"].items():
                if parameter == "joint":
                    continue
                rows.append({
                    "method": method,
                    "variant": variant,
                    "parameter": parameter,
                    "evaluation_design": (
                        f"fixed_T{int(config['simulator']['observation_length'])}"
                    ),
                    **metrics,
                })
            variable = values.get("variable_length_scalar", {})
            for parameter in ("phi", "sigma"):
                if parameter in variable:
                    rows.append({
                        "method": method,
                        "variant": variant,
                        "parameter": parameter,
                        "evaluation_design": "variable_length",
                        **variable[parameter]["overall"],
                    })
    path = output / "ar1_parameter_recovery.csv"
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    (output / "summary.csv").write_text(path.read_text())


def render(config: dict, output: Path) -> None:
    """Render method-specific diagnostics while preserving existing paper names."""

    phi_batch = load_epidemic_batch(dataset_path(output, "infer_phi", "evaluation"))
    sigma_batch = load_epidemic_batch(dataset_path(output, "infer_sigma", "evaluation"))
    joint_batch = load_epidemic_batch(dataset_path(output, "infer_phi_sigma", "evaluation"))
    for method in METHODS:
        with np.load(output / f"posteriors/{method}_infer_phi.npz") as samples:
            plot_scalar_recovery(
                phi_batch.phi,
                samples["phi"],
                name="phi",
                prior_lo=phi_batch.config.phi_range[0],
                prior_hi=phi_batch.config.phi_range[1],
                out_path=output / f"{method}_inferred_phi_extension.pdf",
            )
        with np.load(output / f"posteriors/{method}_infer_sigma.npz") as samples:
            plot_scalar_recovery(
                sigma_batch.sigma,
                samples["sigma"],
                name="sigma",
                prior_lo=sigma_batch.config.sigma_range[0],
                prior_hi=sigma_batch.config.sigma_range[1],
                out_path=output / f"{method}_inferred_sigma_extension.pdf",
            )
        with np.load(output / f"posteriors/{method}_infer_phi_sigma.npz") as samples:
            plot_joint_phi_sigma(
                joint_batch.phi,
                joint_batch.sigma,
                samples["phi"],
                samples["sigma"],
                output / f"{method}_inferred_phi_sigma_extension.pdf",
            )

    for name in ("phi", "sigma", "phi_sigma"):
        shutil.copyfile(
            output / f"bayesflow_inferred_{name}_extension.pdf",
            output / f"inferred_{name}_extension.pdf",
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
