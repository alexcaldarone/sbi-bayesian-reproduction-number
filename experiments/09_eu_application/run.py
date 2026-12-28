#!/usr/bin/env python3
"""Apply the shared T=100 posteriors to 30 European country series.

Experiment 01 owns the neural training. This file contains the EU data
preparation, neural evaluation, summary, and rendering logic; there is no
country-specific neural retraining.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from plot import render_paper_figure

from paper_metrics.scores import central90, country_reference
from sbi_bayesianreproductionnumber.datasets import epidemic_config_from_mapping
from sbi_bayesianreproductionnumber.evaluation.paper_mcmc import verify_figure_fits
from sbi_bayesianreproductionnumber.posterior import load_posterior
from sbi_bayesianreproductionnumber.simulator.data import (
    load_country_window,
    stl_smooth,
)

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
EU_DATA = ROOT / "data/raw/eu_data.csv"


def load_config() -> dict:
    return yaml.safe_load((HERE / "config.yaml").read_text())


def baseline_checkpoints(smoke: bool) -> dict[str, Path]:
    directory = (
        ROOT
        / "experiments/01_paired_recovery"
        / (".smoke/checkpoints" if smoke else "outputs/checkpoints")
    )
    result = {
        "bayesflow_cnn_lstm": directory / "bayesflow_cnn_lstm.pkl",
        "cfm": directory / "cfm.pt",
    }
    missing = [str(path) for path in result.values() if not path.exists()]
    if missing:
        mode = " --smoke" if smoke else ""
        raise FileNotFoundError(
            f"first run python experiments/01_paired_recovery/run.py all{mode}; missing {missing}"
        )
    return result


def prepare(config: dict, output: Path, *, smoke: bool) -> None:
    """Load, smooth, and save each country series."""

    simulator = epidemic_config_from_mapping(config["simulator"])
    countries = (
        config["evaluation"]["countries"][:1] if smoke else config["evaluation"]["countries"]
    )
    start = date.fromisoformat(str(config["evaluation"]["window_start"]))
    observations = []
    for country in countries:
        raw = load_country_window(EU_DATA, country, start, T=simulator.observation_length)
        smooth, method = stl_smooth(
            raw, period=int(config["evaluation"]["preprocessing"]["period"])
        )
        values = np.rint(smooth.numpy()).clip(min=0).astype(int)
        observations.append(values)
    counts = np.asarray(observations, dtype="<i8")
    if not smoke and hashlib.sha256(counts.tobytes()).hexdigest() != config["input_sha256"]:
        raise ValueError("European detections differ from the 30 archived country inputs")
    np.savez_compressed(output / "eu_observations.npz", D=counts, countries=np.asarray(countries))
    (output / "preprocessing.json").write_text(
        json.dumps(
            {
                "source": str(EU_DATA.relative_to(ROOT)),
                "window_start": str(start),
                "countries": countries,
                "method": method,
            },
            indent=2,
        )
        + "\n"
    )


def evaluate(config: dict, output: Path, *, smoke: bool) -> None:
    """Generate new country-level posterior draws from the frozen models."""

    simulator = epidemic_config_from_mapping(config["simulator"])
    with np.load(output / "eu_observations.npz") as data:
        observations = data["D"]
    draws = int(
        config["smoke"]["posterior_draws"] if smoke else config["evaluation"]["posterior_draws"]
    )
    steps = int(
        config["smoke"].get("cfm_ode_steps", 2)
        if smoke
        else config["evaluation"].get("cfm_ode_steps", 100)
    )
    for method, checkpoint in baseline_checkpoints(smoke).items():
        posterior = load_posterior(
            checkpoint,
            expected_config=simulator,
            compatibility="ood",
            device="cpu",
        )
        latent, infections = [], []
        for i, d in enumerate(observations):
            torch.manual_seed(config["seeds"][method] + i)
            samples = posterior.sample(d, draws, n_steps=steps)
            latent.append(samples.L[0])
            infections.append(samples.I[0])
        path = output / f"posteriors/{method}.npz"
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, L=latent, I=infections, D=observations)


def summarize(config: dict, output: Path) -> None:
    """Summarize new posterior arrays; incorporate completed MCMC fits when present."""

    with np.load(output / "eu_observations.npz") as data:
        countries = data["countries"].tolist()
        counts = data["D"]
    rows = []
    arrays = {"countries": countries}

    def record(method, country, target, q):
        rows.append(
            dict(
                country=country,
                method=method,
                target=target,
                mean_posterior_median=q[1].mean(),
                mean_width90=(q[2] - q[0]).mean(),
            )
        )

    for method, key in (("bayesflow_cnn_lstm", "bayesflow"), ("cfm", "cfm")):
        with np.load(output / f"posteriors/{method}.npz") as samples:
            np.testing.assert_array_equal(samples["D"], counts)
            reproduction = np.exp(samples["L"])
            infections = samples["I"]
        curves = []
        for country, r, i in zip(countries, reproduction, infections, strict=True):
            curves.append(central90(r))
            record(method, country, "R", curves[-1])
            record(method, country, "I", central90(i))
        arrays[key] = np.stack(curves)

    if (output / "mcmc").is_dir():
        verify_figure_fits(HERE, config, output, "europe")
        n_days = counts.shape[1] + config["simulator"]["k_m"] - 1
        refs = []
        for country in countries:
            ref = country_reference(output / "mcmc", country, n_days)
            for target, q in ref.items():
                record("mcmc", country, target, q)
            refs.append(ref["R"])
        arrays["mcmc"] = np.stack(refs)
    # Store exactly the bands used for the summary, in the published file format.
    np.savez_compressed(output / "europe.npz", **arrays)
    path = output / "eu_posterior_summary.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    (output / "summary.csv").write_text(path.read_text())


def render(config: dict, output: Path) -> None:
    """Render the three appendix pages of country-level R trajectories."""

    render_paper_figure(config, output)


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
