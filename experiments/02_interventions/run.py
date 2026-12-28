#!/usr/bin/env python3
"""Evaluate the baseline posteriors on eight out-of-distribution interventions.

This experiment deliberately does not train a new neural network.  It measures
out-of-distribution behaviour of the models trained by Experiment 01.  Run
``../01_paired_recovery/run.py all`` first (or add ``--smoke`` to both commands).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import yaml
from plot import render_paper_figure

from sbi_bayesianreproductionnumber.datasets import (
    epidemic_config_from_mapping,
    save_epidemic_batch,
)
from sbi_bayesianreproductionnumber.evaluation import paper_recovery
from sbi_bayesianreproductionnumber.simulator.epidemic import simulate_epidemic_np
from sbi_bayesianreproductionnumber.simulator.scripted import (
    make_intervention_mean_curve,
)
from sbi_bayesianreproductionnumber.types import EpidemicBatch

HERE = Path(__file__).resolve().parent


def load_config() -> dict:
    return yaml.safe_load((HERE / "config.yaml").read_text())


def output_directory(smoke: bool) -> Path:
    return HERE / (".smoke" if smoke else "outputs")


def scenario_mean(config: dict, name: str, *, smoke: bool) -> np.ndarray:
    simulator = epidemic_config_from_mapping(config["simulator"])
    change_day = (
        simulator.observation_length // 2 if smoke else int(config["evaluation"]["change_day"])
    )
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
    seed = int(config["seeds"]["simulation"]) + (int(name[1:]) - 1) * 10_000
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
            archive_draw_order=True,
            latent_params={"phi": simulator.phi, "sigma": simulator.sigma, "mu": mean},
        )
        L[case] = np.log(np.maximum(reproduction, 1e-30))
        I[case] = infections[simulator.k_w :]
        D[case] = detections
    return EpidemicBatch(L=L, I=I, D=D, config=simulator, seed=seed)


def prepare(config: dict, output: Path, *, smoke: bool) -> None:
    """Generate the O1--O8 datasets used by every comparison method."""

    scenarios = config["evaluation"]["scenarios"]
    if set(scenarios) != {f"O{index}" for index in range(1, 9)}:
        raise ValueError("config.yaml must define O1 through O8")
    for name in scenarios:
        batch = simulate_scenario(config, name, smoke=smoke)
        save_epidemic_batch(batch, output / f"datasets/{name}.npz")


def evaluate(config: dict, output: Path, *, smoke: bool) -> None:
    checkpoints = paper_recovery.baseline_checkpoints(HERE, smoke, transformer=False)
    paper_recovery.evaluate(config, output, checkpoints, smoke=smoke)


def summarize(config: dict, output: Path, *, smoke: bool) -> None:
    checkpoints = paper_recovery.baseline_checkpoints(HERE, smoke, transformer=False)
    paper_recovery.summarize(
        config, output, checkpoints, smoke=smoke, filename="intervention_results.csv"
    )


def render(config: dict, output: Path, *, smoke: bool) -> None:
    """Render the paper's three-panel O3 comparison."""

    render_paper_figure(config, output, scenario_mean(config, "O3", smoke=smoke))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage",
        nargs="?",
        default="all",
        choices=("prepare", "evaluate", "summarize", "render", "all"),
    )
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
        "summarize": lambda: summarize(config, output, smoke=args.smoke),
        "render": lambda: render(config, output, smoke=args.smoke),
    }
    if args.stage == "all":
        for function in stages.values():
            function()
    else:
        stages[args.stage]()


if __name__ == "__main__":
    main()
