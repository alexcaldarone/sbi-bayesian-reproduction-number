#!/usr/bin/env python3
"""Evaluate Poisson-trained posteriors on paired negative-binomial epidemics.

The neural models are intentionally not retrained: this is a likelihood-
misspecification experiment.  Their checkpoints come from Experiment 01.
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
from sbi_bayesianreproductionnumber.simulator.constants import LAM_NUMERIC_CAP
from sbi_bayesianreproductionnumber.simulator.epidemic import simulate_epidemic_np
from sbi_bayesianreproductionnumber.simulator.latent_process import prior_mean_curve
from sbi_bayesianreproductionnumber.types import EpidemicBatch


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def load_config() -> dict:
    return yaml.safe_load((HERE / "config.yaml").read_text())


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
            "run Experiment 01 before this experiment: "
            f"python experiments/01_paired_recovery/run.py all{mode}; missing {missing}"
        )
    return checkpoints


def settings(config: dict) -> list[tuple[str, str, float | None]]:
    return [("poisson", "poisson", None)] + [
        (f"gamma_{gamma:g}", "negbin", float(gamma))
        for gamma in config["evaluation"]["gamma_grid"]
    ]


def simulate_paired(config: dict, *, smoke: bool) -> dict[str, EpidemicBatch]:
    """Use a common RNG seed so each setting receives exactly the same L path."""

    simulator = epidemic_config_from_mapping(config["simulator"])
    n_cases = int(config["smoke"]["n_cases"] if smoke else config["evaluation"]["n_cases"])
    L_rows: list[np.ndarray] = []
    I_rows = {name: [] for name, _, _ in settings(config)}
    D_rows = {name: [] for name, _, _ in settings(config)}
    mean = prior_mean_curve(simulator.mean_kind, simulator.n_dyn)
    for case in range(n_cases):
        for attempt in range(100):
            seed = int(config["seeds"]["simulation"]) + case * 10_000 + attempt
            candidate = {}
            for name, observation, gamma in settings(config):
                reproduction, infections, detections = simulate_epidemic_np(
                    np.zeros(2),
                    simulator.lam0,
                    T=simulator.observation_length,
                    K_w=simulator.k_w,
                    K_m=simulator.k_m,
                    observation=observation,
                    gamma=gamma,
                    rng=np.random.default_rng(seed),
                    latent="ou",
                    latent_params={"phi": simulator.phi, "sigma": simulator.sigma, "mu": mean},
                )
                candidate[name] = (
                    np.log(np.maximum(reproduction, 1e-30)),
                    infections[simulator.k_w:],
                    detections,
                )
            reference_L = candidate["poisson"][0]
            if not all(np.array_equal(reference_L, values[0]) for values in candidate.values()):
                raise RuntimeError("paired simulation failed to preserve the latent path")
            degenerate = any(
                values[2].sum() == 0 or values[1].max() >= 0.5 * LAM_NUMERIC_CAP
                for values in candidate.values()
            )
            if degenerate:
                continue
            L_rows.append(reference_L)
            for name, values in candidate.items():
                I_rows[name].append(values[1])
                D_rows[name].append(values[2])
            break
        else:
            raise RuntimeError(f"could not generate non-degenerate paired case {case}")
    return {
        name: EpidemicBatch(
            L=np.asarray(L_rows),
            I=np.asarray(I_rows[name]),
            D=np.asarray(D_rows[name]),
            config=simulator,
            seed=int(config["seeds"]["simulation"]),
        )
        for name, _, _ in settings(config)
    }


def prepare(config: dict, output: Path, *, smoke: bool) -> None:
    """Generate the paired grid and runnable assumed/oracle MCMC manifest."""

    batches = simulate_paired(config, smoke=smoke)
    for name, batch in batches.items():
        save_epidemic_batch(batch, output / f"datasets/{name}.npz")

    simulator = epidemic_config_from_mapping(config["simulator"])
    input_directory = output / "mcmc_inputs"
    input_directory.mkdir(parents=True, exist_ok=True)
    mean_path = input_directory / "mu.csv"
    with mean_path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["mu"])
        writer.writerows([value] for value in prior_mean_curve(simulator.mean_kind, simulator.n_dyn))
    mcmc = config["mcmc"]
    rows = []
    for name, _, generating_gamma in settings(config):
        for case, detections in enumerate(batches[name].D):
            detection_path = input_directory / f"{name}_{case:03d}.csv"
            with detection_path.open("w", newline="") as handle:
                writer = csv.writer(handle)
                writer.writerow(["D"])
                writer.writerows([value] for value in detections)
            common = {
                "detections_path": detection_path.resolve(),
                "mean_path": mean_path.resolve(),
                "latent_prior": "ar1",
                "phi": simulator.phi,
                "innovation_sigma": simulator.sigma,
                "lam0": simulator.lam0,
                "seed": int(config["seeds"]["mcmc"]) + case,
                "n_chains": mcmc["chains"],
                "burn_in": mcmc["burn_in"],
                "n_samples": mcmc["retained_per_chain"],
                "n_pooled": config["evaluation"]["posterior_draws"],
            }
            rows.append({
                "dataset_id": f"{name}_{case:03d}_assumed_poisson",
                **common,
                "obs_model": "poisson",
                "gamma": "Inf",
                "output_dir": (output / f"mcmc/assumed_poisson/{name}/{case:03d}").resolve(),
            })
            if generating_gamma is not None:
                rows.append({
                    "dataset_id": f"{name}_{case:03d}_oracle_negbin",
                    **common,
                    "obs_model": "negbin",
                    "gamma": generating_gamma,
                    "output_dir": (output / f"mcmc/oracle_negbin/{name}/{case:03d}").resolve(),
                })
    with (output / "mcmc_manifest.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def evaluate(config: dict, output: Path, *, smoke: bool) -> None:
    """Sample the actual frozen Poisson-trained posteriors on every setting."""

    checkpoints = baseline_checkpoints(smoke)
    draws = int(config["smoke"]["posterior_draws"] if smoke else config["evaluation"]["posterior_draws"])
    steps = int(config["smoke"].get("cfm_ode_steps", 2) if smoke else config["evaluation"].get("cfm_ode_steps", 100))
    for name, _, _ in settings(config):
        batch = load_epidemic_batch(output / f"datasets/{name}.npz")
        for method, checkpoint in checkpoints.items():
            posterior = load_posterior(checkpoint, expected_config=batch.config, compatibility="ood")
            result = evaluate_posterior(
                posterior,
                batch,
                n_samples=draws,
                interval_level=float(config["evaluation"]["interval_level"]),
                n_steps=steps,
            )
            path = output / f"evaluations/{name}/{method}.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(result.to_dict(), indent=2) + "\n")


def summarize(config: dict, output: Path) -> None:
    rows = []
    for name, _, gamma in settings(config):
        for method in ("bayesflow_cnn_lstm", "cfm"):
            payload = json.loads((output / f"evaluations/{name}/{method}.json").read_text())
            for target in ("L", "R", "log1p_I"):
                rows.append({
                    "setting": name,
                    "gamma": gamma,
                    "method": method,
                    "target": target,
                    **payload["summary_metrics"][target],
                })
        truth = load_epidemic_batch(output / f"datasets/{name}.npz")
        for fit_name, method in (
            ("assumed_poisson", "mcmc_assumed_poisson"),
            ("oracle_negbin", "mcmc_oracle_negbin"),
        ):
            L_samples, I_samples, indices = [], [], []
            for case in range(len(truth)):
                directory = output / f"mcmc/{fit_name}/{name}/{case:03d}"
                if not (directory / "completed.flag").exists():
                    continue
                reference = load_mcmc_posterior(directory)
                if reference.converged:
                    L_samples.append(reference.L)
                    I_samples.append(reference.I)
                    indices.append(case)
            if not indices:
                continue
            L_samples_array = np.stack(L_samples)
            I_samples_array = np.stack(I_samples)
            for target, target_truth, samples in (
                ("L", truth.L[indices], L_samples_array),
                ("R", np.exp(truth.L[indices]), np.exp(L_samples_array)),
                ("log1p_I", np.log1p(truth.I[indices]), np.log1p(I_samples_array)),
            ):
                rows.append({
                    "setting": name,
                    "gamma": gamma,
                    "method": method,
                    "target": target,
                    **trajectory_metrics(target_truth, samples),
                })
    path = output / "misspecification_results.csv"
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    (output / "summary.csv").write_text(path.read_text())


def render(config: dict, output: Path) -> None:
    for gamma in (100, 10):
        name = f"gamma_{gamma}"
        fig, axes = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
        for ax, (method, label) in zip(
            axes,
            (("bayesflow_cnn_lstm", "BayesFlow CNN--LSTM + MAF"), ("cfm", "CFM")),
            strict=True,
        ):
            payload = json.loads((output / f"evaluations/{name}/{method}.json").read_text())
            curve = payload["curves"]["R"]
            day = np.arange(len(curve["truth"][0]))
            ax.fill_between(day, curve["lower"][0], curve["upper"][0], alpha=0.25)
            ax.plot(day, curve["median"][0], label="posterior median")
            ax.plot(day, curve["truth"][0], color="black", linewidth=1, label="truth")
            ax.set(ylabel="R", title=label)
            ax.legend(frameon=False)
        axes[-1].set_xlabel("latent day")
        fig.suptitle(f"Negative-binomial misspecification, gamma={gamma}")
        fig.tight_layout()
        fig.savefig(output / f"gamma_{gamma}.pdf", bbox_inches="tight")
        if gamma == 10:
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
    output = HERE / (".smoke" if args.smoke else "outputs")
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
