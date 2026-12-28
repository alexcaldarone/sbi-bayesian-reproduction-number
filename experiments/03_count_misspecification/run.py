#!/usr/bin/env python3
"""Evaluate Poisson-trained posteriors on paired negative-binomial epidemics.

The neural models are intentionally not retrained: this is a likelihood-
misspecification experiment.  Their checkpoints come from Experiment 01.
"""

# Use the Poisson-trained checkpoints from 01_paired_recovery.
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
import yaml
from plot import render_paper_figures

from sbi_bayesianreproductionnumber.datasets import (
    epidemic_config_from_mapping,
    save_epidemic_batch,
)
from sbi_bayesianreproductionnumber.evaluation import paper_recovery
from sbi_bayesianreproductionnumber.simulator.constants import LAM_NUMERIC_CAP
from sbi_bayesianreproductionnumber.simulator.epidemic import simulate_epidemic_np
from sbi_bayesianreproductionnumber.simulator.latent_process import prior_mean_curve
from sbi_bayesianreproductionnumber.types import EpidemicBatch

HERE = Path(__file__).resolve().parent


def load_config() -> dict:
    return yaml.safe_load((HERE / "config.yaml").read_text())


def settings(config: dict) -> list[tuple[str, str, float | None]]:
    return [("poisson", "poisson", None)] + [
        (f"gamma_{gamma:g}", "negbin", float(gamma)) for gamma in config["evaluation"]["gamma_grid"]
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
                    archive_draw_order=True,
                    latent_params={"phi": simulator.phi, "sigma": simulator.sigma, "mu": mean},
                )
                candidate[name] = (
                    torch.log(
                        torch.as_tensor(reproduction, dtype=torch.float32).clamp_min(1e-30)
                    ).numpy(),
                    infections[simulator.k_w :],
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
    """Generate the paired datasets used by every comparison method."""

    batches = simulate_paired(config, smoke=smoke)
    for name, batch in batches.items():
        save_epidemic_batch(batch, output / f"datasets/{name}.npz")


def evaluate(config: dict, output: Path, *, smoke: bool) -> None:
    checkpoints = paper_recovery.baseline_checkpoints(HERE, smoke, transformer=False)
    paper_recovery.evaluate(config, output, checkpoints, smoke=smoke)


def summarize(config: dict, output: Path, *, smoke: bool) -> None:
    checkpoints = paper_recovery.baseline_checkpoints(HERE, smoke, transformer=False)
    paper_recovery.summarize(
        config, output, checkpoints, smoke=smoke, filename="misspecification_results.csv"
    )


def render(config: dict, output: Path) -> None:
    """Render the paper's paired R/I examples for gamma 100 and 10."""

    render_paper_figures(config, output)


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
    output = HERE / (".smoke" if args.smoke else "outputs")
    output.mkdir(parents=True, exist_ok=True)
    stages = {
        "prepare": lambda: prepare(config, output, smoke=args.smoke),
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
