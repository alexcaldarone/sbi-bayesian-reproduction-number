#!/usr/bin/env python3
"""Evaluate the baseline posteriors on eight out-of-distribution interventions.

This experiment deliberately does not train a new neural network.  It measures
out-of-distribution behaviour of the models trained by Experiment 01.  Run
``../01_paired_recovery/run.py all`` first (or add ``--smoke`` to both commands).
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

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
from sbi_bayesianreproductionnumber.evaluation.mcmc import load_mcmc_posterior
from sbi_bayesianreproductionnumber.evaluation.metrics import trajectory_metrics
from sbi_bayesianreproductionnumber.posterior import evaluate_posterior, load_posterior
from sbi_bayesianreproductionnumber.simulator.epidemic import simulate_epidemic_np
from sbi_bayesianreproductionnumber.simulator.scripted import make_intervention_mean_curve
from sbi_bayesianreproductionnumber.types import EpidemicBatch


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def load_config() -> dict:
    return yaml.safe_load((HERE / "config.yaml").read_text())


def output_directory(smoke: bool) -> Path:
    return HERE / (".smoke" if smoke else "outputs")


def baseline_checkpoints(smoke: bool) -> dict[str, Path]:
    directory = ROOT / "experiments/01_paired_recovery" / (
        ".smoke/checkpoints" if smoke else "outputs/checkpoints"
    )
    checkpoints = {
        "bayesflow_cnn_lstm": directory / "bayesflow_cnn_lstm.pkl",
        "cfm": directory / "cfm.pt",
    }
    missing = [str(path) for path in checkpoints.values() if not path.exists()]
    if missing:
        mode = " --smoke" if smoke else ""
        raise FileNotFoundError(
            "baseline checkpoint(s) missing; first run "
            f"python experiments/01_paired_recovery/run.py all{mode}: {missing}"
        )
    return checkpoints


def scenario_mean(config: dict, name: str, *, smoke: bool) -> np.ndarray:
    simulator = epidemic_config_from_mapping(config["simulator"])
    change_day = simulator.observation_length // 2 if smoke else int(config["evaluation"]["change_day"])
    scenario = config["evaluation"]["scenarios"][name]
    return make_intervention_mean_curve(
        simulator.n_dyn,
        change_day + simulator.k_m - 1,
        mu_pre=float(np.log(scenario["R_pre"])),
        delta=float(np.log(scenario["R_pre"]) - np.log(scenario["R_post"])),
        ramp=int(scenario["ramp"]),
        mode=str(scenario["mode"]),
        hold=int(scenario.get("hold", 14)),
        decay=int(scenario.get("decay", 14)),
    )


def simulate_scenario(config: dict, name: str, *, smoke: bool) -> EpidemicBatch:
    """Simulate a stochastic OU path around one explicit intervention mean."""

    simulator = epidemic_config_from_mapping(config["simulator"])
    n_cases = int(config["smoke"]["n_cases"] if smoke else config["evaluation"]["n_cases"])
    mean = scenario_mean(config, name, smoke=smoke)
    L = np.empty((n_cases, simulator.n_dyn), dtype=np.float32)
    I = np.empty_like(L)
    D = np.empty((n_cases, simulator.observation_length), dtype=np.float32)
    seed = int(config["seeds"]["simulation"]) + int(name[1:]) * 10_000
    rng = np.random.default_rng(seed)
    for case in range(n_cases):
        reproduction, infections, detections = simulate_epidemic_np(
            np.zeros(2),
            simulator.lam0,
            T=simulator.observation_length,
            K_w=simulator.k_w,
            K_m=simulator.k_m,
            observation="poisson",
            rng=rng,
            latent="ou",
            latent_params={"phi": simulator.phi, "sigma": simulator.sigma, "mu": mean},
        )
        L[case] = np.log(np.maximum(reproduction, 1e-30))
        I[case] = infections[simulator.k_w:]
        D[case] = detections
    return EpidemicBatch(L=L, I=I, D=D, config=simulator, seed=seed)


def prepare(config: dict, output: Path, *, smoke: bool) -> None:
    """Generate O1--O8 datasets and the matched-reference manifest for O4."""

    scenarios = config["evaluation"]["scenarios"]
    if set(scenarios) != {f"O{index}" for index in range(1, 9)}:
        raise ValueError("config.yaml must define O1 through O8")
    batches = {}
    for name in scenarios:
        batches[name] = simulate_scenario(config, name, smoke=smoke)
        save_epidemic_batch(batches[name], output / f"datasets/{name}.npz")

    # The paper's matched-reference comparison uses the first O4 epidemic.
    input_directory = output / "mcmc_inputs/O4"
    input_directory.mkdir(parents=True, exist_ok=True)
    for filename, column, values in (
        ("D.csv", "D", batches["O4"].D[0]),
        ("mu.csv", "mu", scenario_mean(config, "O4", smoke=smoke)),
    ):
        with (input_directory / filename).open("w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow([column])
            writer.writerows([value] for value in values)
    mcmc = config["mcmc"]
    row = {
        "dataset_id": "O4_case_000",
        "detections_path": (input_directory / "D.csv").resolve(),
        "mean_path": (input_directory / "mu.csv").resolve(),
        "output_dir": (output / "mcmc/O4_case_000").resolve(),
        "latent_prior": "ar1",
        "obs_model": "poisson",
        "phi": config["simulator"]["phi"],
        "innovation_sigma": config["simulator"]["sigma"],
        "lam0": config["simulator"]["lam0"],
        "seed": config["seeds"]["mcmc"],
        "n_chains": mcmc["chains"],
        "burn_in": mcmc["burn_in"],
        "n_samples": mcmc["retained_per_chain"],
        "n_pooled": config["evaluation"]["posterior_draws"],
    }
    with (output / "mcmc_manifest.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=row.keys())
        writer.writeheader()
        writer.writerow(row)


def evaluate(config: dict, output: Path, *, smoke: bool) -> None:
    """Draw actual neural posteriors for every generated intervention dataset."""

    checkpoints = baseline_checkpoints(smoke)
    draws = int(config["smoke"]["posterior_draws"] if smoke else config["evaluation"]["posterior_draws"])
    steps = int(config["smoke"].get("cfm_ode_steps", 2) if smoke else config["evaluation"].get("cfm_ode_steps", 100))
    for scenario in config["evaluation"]["scenarios"]:
        batch = load_epidemic_batch(output / f"datasets/{scenario}.npz")
        for method, checkpoint in checkpoints.items():
            posterior = load_posterior(
                checkpoint,
                expected_config=batch.config,
                compatibility="ood",
                device="cpu",
            )
            result = evaluate_posterior(
                posterior,
                batch,
                n_samples=draws,
                interval_level=float(config["evaluation"]["interval_level"]),
                n_steps=steps,
            )
            path = output / f"evaluations/{scenario}/{method}.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(result.to_dict(), indent=2) + "\n")


def summarize(config: dict, output: Path) -> None:
    """Write one tidy row per scenario, method, and reported target."""

    rows = []
    for scenario in config["evaluation"]["scenarios"]:
        for method in ("bayesflow_cnn_lstm", "cfm"):
            payload = json.loads((output / f"evaluations/{scenario}/{method}.json").read_text())
            for target in ("L", "R", "log1p_I"):
                rows.append({
                    "scenario": scenario,
                    "method": method,
                    "target": target,
                    **payload["summary_metrics"][target],
                })
    mcmc_directory = output / "mcmc/O4_case_000"
    if (mcmc_directory / "completed.flag").exists():
        reference = load_mcmc_posterior(mcmc_directory)
        if reference.converged:
            truth = load_epidemic_batch(output / "datasets/O4.npz")
            for target, target_truth, samples in (
                ("L", truth.L[:1], reference.L[None, ...]),
                ("R", np.exp(truth.L[:1]), np.exp(reference.L)[None, ...]),
                ("log1p_I", np.log1p(truth.I[:1]), np.log1p(reference.I)[None, ...]),
            ):
                rows.append({
                    "scenario": "O4",
                    "method": "mcmc",
                    "target": target,
                    **trajectory_metrics(target_truth, samples),
                })
    path = output / "intervention_results.csv"
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    (output / "summary.csv").write_text(path.read_text())


def render(config: dict, output: Path) -> None:
    """Plot actual recovery for the abrupt O4 setting."""

    fig, axes = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
    for ax, (method, label) in zip(
        axes,
        (("bayesflow_cnn_lstm", "BayesFlow CNN--LSTM + MAF"), ("cfm", "CFM")),
        strict=True,
    ):
        payload = json.loads((output / f"evaluations/O4/{method}.json").read_text())
        curve = payload["curves"]["R"]
        day = np.arange(len(curve["truth"][0]))
        ax.fill_between(day, curve["lower"][0], curve["upper"][0], alpha=0.25)
        ax.plot(day, curve["median"][0], label="posterior median")
        ax.plot(day, curve["truth"][0], color="black", linewidth=1, label="truth")
        ax.set_ylabel("R")
        ax.set_title(label)
        ax.legend(frameon=False)
    axes[-1].set_xlabel("latent day")
    fig.tight_layout()
    fig.savefig(output / "intervention_O4_method_comparison.pdf", bbox_inches="tight")
    fig.savefig(output / "smoke_preview.pdf", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", nargs="?", default="all", choices=("prepare", "evaluate", "summarize", "render", "all"))
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    config = load_config()
    if args.smoke:
        config["simulator"]["observation_length"] = 12
        for scenario in config["evaluation"]["scenarios"].values():
            scenario["ramp"] = min(int(scenario["ramp"]), 2)
            if "hold" in scenario:
                scenario["hold"] = 2
            if "decay" in scenario:
                scenario["decay"] = 2
    output = output_directory(args.smoke)
    output.mkdir(parents=True, exist_ok=True)
    stages = {
        "prepare": lambda: prepare(config, output, smoke=args.smoke),
        "evaluate": lambda: evaluate(config, output, smoke=args.smoke),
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
