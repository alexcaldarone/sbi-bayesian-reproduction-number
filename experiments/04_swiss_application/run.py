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

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml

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


def prepare(config: dict, output: Path) -> None:
    """Load and preprocess the declared Swiss dates; do not read a result cache."""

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


def run_mcmc(config: dict, output: Path, *, smoke: bool) -> None:
    """Run the vendored matched-AR(1) sampler on the prepared Swiss series."""

    mcmc = config["mcmc"]
    command = [
        "Rscript", str(ROOT / "scripts/run_mcmc_reference.R"),
        "--repo-root", str(ROOT),
        "--detections-path", str(output / "mcmc_detections.csv"),
        "--output-dir", str(output / "mcmc"),
        "--dataset-id", "swiss_t100",
        "--latent-prior", "ar1",
        "--phi", str(config["simulator"]["phi"]),
        "--innovation-sigma", str(config["simulator"]["sigma"]),
        "--lam0", str(config["simulator"]["lam0"]),
        "--seed", str(config["seeds"]["mcmc"]),
        "--n-chains", str(2 if smoke else mcmc["chains"]),
        "--cores", str(1 if smoke else mcmc["cores"]),
        "--burn-in", str(2 if smoke else mcmc["burn_in"]),
        "--n-samples", str(4 if smoke else mcmc["retained_per_chain"]),
        "--max-retained", str(4 if smoke else mcmc["max_retained"]),
        "--n-pooled", str(4 if smoke else mcmc["pooled_draws"]),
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
    """Render one R and I trajectory panel per actual neural posterior."""

    rows = list(csv.DictReader((output / "swiss_comparison.csv").open()))
    filenames = {
        ("bayesflow_cnn_lstm", "R"): "swiss_R_cnn_lstm_maf_vs_mcmc.pdf",
        ("bayesflow_cnn_lstm", "I"): "swiss_I_cnn_lstm_maf_vs_mcmc.pdf",
        ("cfm", "R"): "swiss_R_flow_matching_vs_mcmc.pdf",
        ("cfm", "I"): "swiss_I_flow_matching_vs_mcmc.pdf",
    }
    for (method, target), filename in filenames.items():
        selected = [row for row in rows if row["method"] == method and row["target"] == target]
        x = np.arange(len(selected))
        fig, ax = plt.subplots(figsize=(9, 3.8))
        ax.fill_between(x, [float(row["q05"]) for row in selected], [float(row["q95"]) for row in selected], alpha=0.25)
        ax.plot(x, [float(row["q50"]) for row in selected], label=method)
        reference = [row for row in rows if row["method"] == "mcmc" and row["target"] == target]
        if reference:
            ax.plot([float(row["q50"]) for row in reference], color="black", linewidth=1, label="MCMC median")
        ax.set(xlabel="latent day", ylabel=target, title=f"Swiss posterior: {method}")
        ax.legend(frameon=False)
        fig.tight_layout()
        fig.savefig(output / filename, bbox_inches="tight")
        if method == "bayesflow_cnn_lstm" and target == "R":
            fig.savefig(output / "smoke_preview.pdf", bbox_inches="tight")
        plt.close(fig)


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
        "prepare": lambda: prepare(config, output),
        "evaluate": lambda: evaluate(config, output, smoke=args.smoke),
        "mcmc": lambda: run_mcmc(config, output, smoke=args.smoke),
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
