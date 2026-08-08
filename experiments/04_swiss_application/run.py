#!/usr/bin/env python3
"""Apply the Experiment 01 posteriors to the fixed Swiss observation window.

Neural training is not repeated on Swiss data.  The optional ``mcmc`` stage
runs the matched AR(1) reference directly through ``scripts/run_mcmc_reference.R``.
"""

from __future__ import annotations

import argparse
import csv
from datetime import date
import json
from pathlib import Path
import subprocess

import numpy as np
import yaml

from plot import render_paper_figures

from sbi_bayesianreproductionnumber.datasets import epidemic_config_from_mapping
from sbi_bayesianreproductionnumber.posterior import load_posterior
from sbi_bayesianreproductionnumber.simulator.data import load_ch_window, stl_smooth


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SWISS_DATA = ROOT / "data/raw/COVID19Cases_geoRegion_July14.csv"


def load_config() -> dict:
    return yaml.safe_load((HERE / "config.yaml").read_text())


def baseline_checkpoints(smoke: bool) -> dict[str, Path]:
    directory = ROOT / "experiments/01_paired_recovery" / (
        ".smoke/checkpoints" if smoke else "outputs/checkpoints"
    )
    checkpoints = {
        "bayesflow_cnn_lstm": directory / "bayesflow_cnn_lstm.pkl",
        "bayesflow_transformer": directory / "bayesflow_transformer.pkl",
        "cfm": directory / "cfm.pt",
    }
    missing = [str(path) for path in checkpoints.values() if not path.exists()]
    if missing:
        mode = " --smoke" if smoke else ""
        raise FileNotFoundError(
            f"first run python experiments/01_paired_recovery/run.py all{mode}; missing {missing}"
        )
    return checkpoints


def prepare(config: dict, output: Path, *, smoke: bool) -> None:
    """Load and preprocess the declared Swiss dates."""

    simulator = epidemic_config_from_mapping(config["simulator"])
    start = date.fromisoformat(str(config["evaluation"]["start_date"]))
    raw = load_ch_window(SWISS_DATA, start, T=simulator.observation_length)
    smoothed, method = stl_smooth(raw, period=7)
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output / "swiss_observations.npz", raw=raw.numpy(), D=smoothed.numpy())
    with (output / "mcmc_detections.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["D"])
        writer.writerows(
            [value] for value in np.rint(smoothed.numpy()).clip(min=0).astype(int)
        )
    mcmc = config["mcmc"]
    row = {
        "dataset_id": "swiss_t100",
        "detections_path": (output / "mcmc_detections.csv").resolve(),
        "output_dir": (output / "mcmc").resolve(),
        "latent_prior": "ar1",
        "obs_model": "poisson",
        "phi": config["simulator"]["phi"],
        "innovation_sigma": config["simulator"]["sigma"],
        "lam0": config["simulator"]["lam0"],
        "seed": config["seeds"]["mcmc"],
        "n_chains": 2 if smoke else mcmc["chains"],
        "cores": 1 if smoke else mcmc["cores"],
        "burn_in": 2 if smoke else mcmc["burn_in"],
        "n_samples": 4 if smoke else mcmc["retained_per_chain"],
        "max_retained": 4 if smoke else mcmc["max_retained"],
        "n_pooled": 4 if smoke else mcmc["pooled_draws"],
    }
    with (output / "mcmc_manifest.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=row.keys())
        writer.writeheader()
        writer.writerow(row)
    (output / "preprocessing.json").write_text(json.dumps({
        "source": str(SWISS_DATA.relative_to(ROOT)),
        "start_date": str(start),
        "observation_length": simulator.observation_length,
        "method": method,
    }, indent=2) + "\n")


def evaluate(config: dict, output: Path, *, smoke: bool) -> None:
    """Load the actual baseline checkpoints and draw Swiss posterior samples."""

    simulator = epidemic_config_from_mapping(config["simulator"])
    with np.load(output / "swiss_observations.npz") as values:
        observations = values["D"]
    draws = int(config["smoke"]["posterior_draws"] if smoke else config["evaluation"]["posterior_draws"])
    steps = int(config["smoke"].get("cfm_ode_steps", 2) if smoke else config["evaluation"].get("cfm_ode_steps", 100))
    for method, checkpoint in baseline_checkpoints(smoke).items():
        posterior = load_posterior(
            checkpoint,
            expected_config=simulator,
            compatibility="ood",
            device="cpu",
        )
        samples = posterior.sample(observations, draws, n_steps=steps)
        path = output / f"posteriors/{method}.npz"
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, L=samples.L[0], I=samples.I[0])


def run_mcmc(output: Path) -> None:
    """Run the vendored matched-AR(1) sampler on the prepared Swiss series."""

    command = [
        "Rscript", str(ROOT / "scripts/run_mcmc_reference.R"),
        "--repo-root", str(ROOT),
        "--manifest", str(output / "mcmc_manifest.csv"),
        "--task-id", "0",
    ]
    subprocess.run(command, check=True, cwd=ROOT)


def summarize(config: dict, output: Path) -> None:
    """Create tidy posterior quantiles directly from newly sampled arrays."""

    rows = []
    for path in sorted((output / "posteriors").glob("*.npz")):
        with np.load(path) as samples:
            targets = {"R": np.exp(samples["L"]), "I": samples["I"]}
            for target, values in targets.items():
                quantiles = np.quantile(values, [0.05, 0.5, 0.95], axis=0)
                for index in range(values.shape[1]):
                    rows.append({
                        "method": path.stem,
                        "target": target,
                        "index": index,
                        "q05": quantiles[0, index],
                        "q50": quantiles[1, index],
                        "q95": quantiles[2, index],
                    })
    mcmc_quantiles = output / "mcmc/quantiles.csv"
    if mcmc_quantiles.exists():
        for row in csv.DictReader(mcmc_quantiles.open()):
            if row["target"] in {"R", "I"}:
                rows.append({"method": "mcmc", **row})
    path = output / "swiss_comparison.csv"
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=("method", "target", "index", "q05", "q50", "q95"))
        writer.writeheader()
        writer.writerows(rows)
    (output / "summary.csv").write_text(path.read_text())


def render(config: dict, output: Path) -> None:
    """Render the four square Swiss panels used by the manuscript."""

    render_paper_figures(config, output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", nargs="?", default="all", choices=("prepare", "evaluate", "mcmc", "summarize", "render", "all"))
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
        "mcmc": lambda: run_mcmc(output),
        "summarize": lambda: summarize(config, output),
        "render": lambda: render(config, output),
    }
    if args.stage == "all":
        # MCMC is a separate, expensive stage and may be run before summarize/render.
        for name in ("prepare", "evaluate", "summarize", "render"):
            stages[name]()
    else:
        stages[args.stage]()


if __name__ == "__main__":
    main()
