#!/usr/bin/env python3
"""Train and evaluate the three baseline neural posterior estimators."""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import yaml
from plot import render_paper_figure

from sbi_bayesianreproductionnumber.datasets import (
    epidemic_config_from_mapping,
    save_epidemic_batch,
)
from sbi_bayesianreproductionnumber.evaluation import paper_recovery
from sbi_bayesianreproductionnumber.evaluation.paper_mcmc import verify_figure_fits
from sbi_bayesianreproductionnumber.evaluation.reference_contract import (
    BASELINE_IDS,
    SUBSET_SEED,
)
from sbi_bayesianreproductionnumber.posterior import (
    build_checkpoint_metadata,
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
from sbi_bayesianreproductionnumber.types import EpidemicBatch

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
    config["evaluation"]["pool_size"] = smoke["n_cases"]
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
    """Replay the 200 held-out simulations and select the prespecified 25."""
    sim = epidemic_config_from_mapping(config["simulator"])
    n, size = config["evaluation"]["n_cases"], config["evaluation"]["pool_size"]
    ids = sorted(np.random.default_rng(SUBSET_SEED).choice(size, n, replace=False).tolist())
    if size != n and tuple(ids) != BASELINE_IDS:
        raise ValueError("the selection differs from the frozen baseline")
    seed = config["seeds"]["evaluation"]
    pool = simulate_epidemics(sim, size, seed, archive_draw_order=True, legacy_rng=False)
    batch = EpidemicBatch(pool.L[ids], pool.I[ids], pool.D[ids], sim, seed)
    save_epidemic_batch(batch, paths(output)["evaluation_data"])
    (output / "datasets/case_ids.json").write_text(json.dumps(ids) + "\n")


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
    training_batch = simulate_epidemics(
        epidemic_config_from_mapping(config["simulator"]),
        n=int(config["training"]["n_simulations"]),
        seed=int(config["seeds"]["bayesflow_simulation"]),
        archive_draw_order=True,
    )
    save_epidemic_batch(training_batch, file_paths["training_data"])
    cnn_config = bayesflow_settings(config, "cnn_lstm")
    transformer_config = bayesflow_settings(config, "transformer")
    flow_config = cfm_settings(config)
    if smoke:
        cnn_config, flow_config = smoke_model_settings(cnn_config, flow_config)
        transformer_config, _ = smoke_model_settings(transformer_config, flow_config)

    elif not torch.cuda.is_available():
        cnn_config = replace(cnn_config, device="cpu")
        transformer_config = replace(transformer_config, device="cpu")
        flow_config = replace(flow_config, device="cpu")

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
        archive_draw_order=True,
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
    file_paths["training_metrics"].write_text(
        json.dumps(
            {
                "training_seconds": timings,
                "n_simulations_per_model": int(config["training"]["n_simulations"]),
            },
            indent=2,
        )
        + "\n"
    )


def evaluate(config: dict, output: Path, *, smoke: bool) -> None:
    checkpoints = paper_recovery.baseline_checkpoints(HERE, smoke, transformer=True)
    paper_recovery.evaluate(config, output, checkpoints, smoke=smoke)
    if not smoke:
        # The four illustrative simulations have their own inputs and draw budget.
        examples = config["examples"]
        ids = examples["indices"]
        subset = {k: v for k, v in checkpoints.items() if k != "bayesflow_transformer"}
        with np.load(HERE / "examples.npz") as data:
            np.testing.assert_array_equal(data["index"], ids)
            batch = EpidemicBatch(
                data["L"],
                data["I"],
                data["D"],
                epidemic_config_from_mapping(config["simulator"]),
                examples["seed"],
            )
        folder = output / "examples"
        profile = {"evaluation": examples, "seeds": {"posterior": examples["seed"]}}
        paper_recovery.sample(profile, folder, "examples", batch.config, batch.D, ids, subset)
        for method, checkpoint in subset.items():
            draws = paper_recovery.read_draws(
                folder, "examples", method, checkpoint, batch.D, ids, examples["posterior_draws"]
            )
            paper_recovery.write_curves(folder / "evaluations", method, batch, draws)


def summarize(config: dict, output: Path, *, smoke: bool) -> None:
    checkpoints = paper_recovery.baseline_checkpoints(HERE, smoke, transformer=True)
    paper_recovery.summarize(
        config, output, checkpoints, smoke=smoke, filename="paired_t100_metrics.csv"
    )


def render(config: dict, output: Path) -> None:
    """Render the exact simulated-recovery layout used in the paper."""

    if output.name != ".smoke":
        verify_figure_fits(HERE, config, output / "examples", "examples")
    render_paper_figure(config, output)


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
        "evaluate": lambda: evaluate(config, output, smoke=args.smoke),
        "summarize": lambda: summarize(config, output, smoke=args.smoke),
        "render": lambda: render(config, output),
    }
    if args.stage == "all":
        for function in stages.values():
            function()
    else:
        stages[args.stage]()


if __name__ == "__main__":
    main()
