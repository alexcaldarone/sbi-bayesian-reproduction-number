#!/usr/bin/env python3
"""Train and evaluate the three baseline neural posterior estimators."""

from __future__ import annotations

import argparse
import csv
from dataclasses import replace
import json
from pathlib import Path
from time import perf_counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml

from sbi_bayesianreproductionnumber.datasets import (
    epidemic_config_from_mapping,
    load_epidemic_batch,
    save_epidemic_batch,
)
from sbi_bayesianreproductionnumber.posterior import (
    build_checkpoint_metadata,
    evaluate_posterior,
    load_posterior,
    save_posterior,
)
from sbi_bayesianreproductionnumber.simulation import (
    simulate_epidemics,
    simulate_variable_length_epidemics,
)
from sbi_bayesianreproductionnumber.training.api import (
    BayesFlowTrainingConfig,
    CFMTrainingConfig,
    train_bayesflow,
    train_variable_length_cfm,
)


HERE = Path(__file__).resolve().parent


def load_config() -> dict:
    return yaml.safe_load((HERE / "config.yaml").read_text())


def apply_smoke_settings(config: dict) -> dict:
    """Return a tiny but complete CPU version of the experiment."""

    config = json.loads(json.dumps(config))
    smoke = config["smoke"]
    config["simulator"]["observation_length"] = smoke["observation_length"]
    config["training"]["n_simulations"] = smoke["n_simulations"]
    config["training"]["cfm_minimum_length"] = smoke["cfm_minimum_length"]
    config["training"]["cfm_maximum_length"] = smoke["cfm_maximum_length"]
    config["evaluation"]["n_cases"] = smoke["n_cases"]
    config["evaluation"]["posterior_draws"] = smoke["posterior_draws"]
    config["evaluation"]["cfm_ode_steps"] = smoke["cfm_ode_steps"]
    return config


def paths(output: Path) -> dict[str, Path]:
    return {
        "training_data": output / "datasets/bayesflow_training.npz",
        "evaluation_data": output / "datasets/paired_evaluation.npz",
        "cnn": output / "checkpoints/bayesflow_cnn_lstm.pkl",
        "transformer": output / "checkpoints/bayesflow_transformer.pkl",
        "cfm": output / "checkpoints/cfm.pt",
        "training_metrics": output / "training_metrics.json",
    }


def prepare(config: dict, output: Path) -> None:
    """Simulate fixed-length BayesFlow training data and the shared held-out set."""

    simulator = epidemic_config_from_mapping(config["simulator"])
    training_batch = simulate_epidemics(
        simulator,
        n=int(config["training"]["n_simulations"]),
        seed=int(config["seeds"]["bayesflow_simulation"]),
    )
    evaluation_batch = simulate_epidemics(
        simulator,
        n=int(config["evaluation"]["n_cases"]),
        seed=int(config["seeds"]["evaluation"]),
    )
    file_paths = paths(output)
    save_epidemic_batch(training_batch, file_paths["training_data"])
    save_epidemic_batch(evaluation_batch, file_paths["evaluation_data"])


def bayesflow_settings(config: dict, architecture: str) -> BayesFlowTrainingConfig:
    values = dict(config["bayesflow"])
    values["architecture"] = architecture
    seed_name = "transformer_training" if architecture == "transformer" else "cnn_training"
    values["seed"] = int(config["seeds"][seed_name])
    return BayesFlowTrainingConfig(**values)


def cfm_settings(config: dict) -> CFMTrainingConfig:
    values = dict(config["cfm"])
    values["seed"] = int(config["seeds"]["cfm_training"])
    return CFMTrainingConfig(**values)


def smoke_model_settings(
    bayesflow: BayesFlowTrainingConfig,
    cfm: CFMTrainingConfig,
) -> tuple[BayesFlowTrainingConfig, CFMTrainingConfig]:
    return (
        replace(
            bayesflow,
            summary_dim=8,
            cnn_branch_channels=2,
            lstm_hidden=4,
            lstm_layers=1,
            transformer_d_model=8,
            transformer_n_heads=2,
            transformer_n_encoder_layers=1,
            transformer_n_cross_layers=1,
            transformer_dim_feedforward=16,
            transformer_dropout=0.0,
            hidden_features=8,
            num_transforms=2,
            batch_size=4,
            max_num_epochs=1,
            stop_after_epochs=1,
            device="cpu",
        ),
        replace(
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
        ),
    )


def train(config: dict, output: Path, *, smoke: bool = False) -> None:
    """Train CNN–LSTM–MAF, Transformer–MAF, and variable-length CFM."""

    file_paths = paths(output)
    if not file_paths["training_data"].exists():
        raise FileNotFoundError("training data are missing; run the prepare stage first")
    training_batch = load_epidemic_batch(file_paths["training_data"])
    cnn_config = bayesflow_settings(config, "cnn_lstm")
    transformer_config = bayesflow_settings(config, "transformer")
    flow_config = cfm_settings(config)
    if smoke:
        cnn_config, flow_config = smoke_model_settings(cnn_config, flow_config)
        transformer_config, _ = smoke_model_settings(transformer_config, flow_config)

    timings: dict[str, float] = {}
    started = perf_counter()
    cnn = train_bayesflow(training_batch, cnn_config)
    timings["bayesflow_cnn_lstm"] = perf_counter() - started
    save_posterior(
        cnn,
        file_paths["cnn"],
        build_checkpoint_metadata(
            method="bayesflow",
            architecture="cnn_lstm_maf",
            simulator=training_batch.config,
            seed=cnn_config.seed,
            training={**cnn_config.to_dict(), "n_simulations": len(training_batch)},
        ),
    )

    started = perf_counter()
    transformer = train_bayesflow(training_batch, transformer_config)
    timings["bayesflow_transformer"] = perf_counter() - started
    save_posterior(
        transformer,
        file_paths["transformer"],
        build_checkpoint_metadata(
            method="bayesflow",
            architecture="transformer_maf",
            simulator=training_batch.config,
            seed=transformer_config.seed,
            training={**transformer_config.to_dict(), "n_simulations": len(training_batch)},
        ),
    )

    minimum_length = int(config["training"]["cfm_minimum_length"])
    maximum_length = int(config["training"]["cfm_maximum_length"])
    variable_training_data = simulate_variable_length_epidemics(
        training_batch.config,
        n=int(config["training"]["n_simulations"]),
        minimum_length=minimum_length,
        maximum_length=maximum_length,
        seed=int(config["seeds"]["cfm_simulation"]),
    )
    started = perf_counter()
    cfm = train_variable_length_cfm(
        variable_training_data,
        flow_config,
        k_m=training_batch.config.k_m,
    )
    timings["cfm"] = perf_counter() - started
    metadata_simulator = replace(training_batch.config, observation_length=maximum_length)
    save_posterior(
        cfm,
        file_paths["cfm"],
        build_checkpoint_metadata(
            method="flow_matching",
            architecture="transformer_vector_field",
            simulator=metadata_simulator,
            seed=flow_config.seed,
            training={
                **flow_config.to_dict(),
                "n_simulations": len(variable_training_data),
                "minimum_observation_length": minimum_length,
                "maximum_observation_length": maximum_length,
            },
        ),
    )
    file_paths["training_metrics"].write_text(json.dumps({
        "training_seconds": timings,
        "n_simulations_per_model": int(config["training"]["n_simulations"]),
    }, indent=2) + "\n")


def evaluate(config: dict, output: Path) -> None:
    """Reload every checkpoint and evaluate it on the same held-out epidemics."""

    file_paths = paths(output)
    evaluation_batch = load_epidemic_batch(file_paths["evaluation_data"])
    models = {
        "bayesflow_cnn_lstm": file_paths["cnn"],
        "bayesflow_transformer": file_paths["transformer"],
        "cfm": file_paths["cfm"],
    }
    for model_name, checkpoint in models.items():
        posterior = load_posterior(
            checkpoint,
            expected_config=evaluation_batch.config,
            device="cpu",
            compatibility="strict",
        )
        result = evaluate_posterior(
            posterior,
            evaluation_batch,
            n_samples=int(config["evaluation"]["posterior_draws"]),
            interval_level=float(config["evaluation"]["interval_level"]),
            include_samples=False,
            n_steps=int(config["evaluation"]["cfm_ode_steps"]),
        )
        (output / f"evaluations/{model_name}.json").parent.mkdir(parents=True, exist_ok=True)
        (output / f"evaluations/{model_name}.json").write_text(
            json.dumps(result.to_dict(), indent=2) + "\n"
        )


def summarize(config: dict, output: Path) -> None:
    """Create Table paired-t100 directly from newly evaluated posteriors."""

    rows = []
    for model_name in ("bayesflow_cnn_lstm", "bayesflow_transformer", "cfm"):
        result = json.loads((output / f"evaluations/{model_name}.json").read_text())
        for target in ("L", "log1p_I"):
            rows.append({"model": model_name, "target": target, **result["summary_metrics"][target]})
    summary_path = output / "paired_t100_metrics.csv"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    with summary_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    with (output / "summary.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def render(config: dict, output: Path) -> None:
    """Render held-out posterior recovery from the fresh evaluation curves."""

    payload = json.loads((output / "evaluations/bayesflow_cnn_lstm.json").read_text())
    curves = payload["curves"]["R"]
    n_cases = min(int(config["evaluation"]["plotted_cases"]), len(curves["truth"]))
    fig, axes = plt.subplots(n_cases, 1, figsize=(9.0, 2.6 * n_cases), squeeze=False)
    for case in range(n_cases):
        ax = axes[case, 0]
        truth = np.asarray(curves["truth"][case])
        lower = np.asarray(curves["lower"][case])
        median = np.asarray(curves["median"][case])
        upper = np.asarray(curves["upper"][case])
        days = np.arange(truth.size)
        ax.fill_between(days, lower, upper, alpha=0.25, label="central 90%")
        ax.plot(days, median, label="posterior median")
        ax.plot(days, truth, color="black", linewidth=1, label="truth")
        ax.set(ylabel="$R_{e,t}$", title=f"Held-out epidemic {case + 1}")
        ax.legend(frameon=False, ncol=3)
    axes[-1, 0].set_xlabel("latent day")
    fig.tight_layout()
    fig.savefig(output / "simulated_recovery_all_methods.pdf", bbox_inches="tight")
    fig.savefig(output / "smoke_preview.pdf", bbox_inches="tight")
    plt.close(fig)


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
    config = load_config()
    if args.smoke:
        config = apply_smoke_settings(config)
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
