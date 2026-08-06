#!/usr/bin/env python3
"""Apply the shared T=100 posteriors to 30 European country series.

Experiment 01 owns the neural training.  This file contains the complete EU
data preparation, neural evaluation, MCMC-manifest construction, summary, and
rendering logic; there is no country-specific neural retraining.
"""

from __future__ import annotations

import argparse
import csv
from datetime import date
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
import yaml

from sbi_bayesianreproductionnumber.datasets import epidemic_config_from_mapping
from sbi_bayesianreproductionnumber.posterior import load_posterior
from sbi_bayesianreproductionnumber.simulator.data import load_country_window, stl_smooth


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
EU_DATA = ROOT / "data/raw/eu_data.csv"


def load_config() -> dict:
    return yaml.safe_load((HERE / "config.yaml").read_text())


def baseline_checkpoints(smoke: bool) -> dict[str, Path]:
    directory = ROOT / "experiments/01_paired_recovery" / (
        ".smoke/checkpoints" if smoke else "outputs/checkpoints"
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
    """Load, smooth, and save each country series plus an explicit MCMC manifest."""

    simulator = epidemic_config_from_mapping(config["simulator"])
    countries = config["evaluation"]["countries"][:1] if smoke else config["evaluation"]["countries"]
    start = date.fromisoformat(str(config["evaluation"]["window_start"]))
    observations = []
    manifest = []
    for index, country in enumerate(countries):
        raw = load_country_window(EU_DATA, country, start, T=simulator.observation_length)
        smooth, method = stl_smooth(raw, period=int(config["evaluation"]["preprocessing"]["period"]))
        values = np.rint(smooth.numpy()).clip(min=0).astype(int)
        observations.append(values)
        detection_path = output / f"mcmc_inputs/{country}.csv"
        detection_path.parent.mkdir(parents=True, exist_ok=True)
        with detection_path.open("w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["D"])
            writer.writerows([[value] for value in values])
        manifest.append({
            "dataset_id": country,
            "detections_path": detection_path.resolve(),
            "output_dir": (output / f"mcmc/{country}").resolve(),
            "latent_prior": "ar1",
            "obs_model": "poisson",
            "phi": simulator.phi,
            "innovation_sigma": simulator.sigma,
            "lam0": simulator.lam0,
            "seed": int(config["seeds"]["mcmc"]) + index,
            "n_chains": config["evaluation"]["mcmc"]["chains"],
            "burn_in": config["evaluation"]["mcmc"]["burn_in"],
            "n_samples": config["evaluation"]["mcmc"]["retained_per_chain"],
            "n_pooled": config["evaluation"]["posterior_draws"],
        })
    np.savez_compressed(output / "eu_observations.npz", D=np.asarray(observations), countries=np.asarray(countries))
    with (output / "mcmc_manifest.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=manifest[0].keys())
        writer.writeheader()
        writer.writerows(manifest)
    (output / "preprocessing.json").write_text(json.dumps({
        "source": str(EU_DATA.relative_to(ROOT)),
        "window_start": str(start),
        "countries": countries,
        "method": method,
    }, indent=2) + "\n")


def evaluate(config: dict, output: Path, *, smoke: bool) -> None:
    """Generate new country-level posterior draws from the frozen models."""

    simulator = epidemic_config_from_mapping(config["simulator"])
    with np.load(output / "eu_observations.npz") as data:
        observations = data["D"]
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
        np.savez_compressed(path, L=samples.L, I=samples.I)


def summarize(config: dict, output: Path) -> None:
    """Summarize new posterior arrays; incorporate completed MCMC fits when present."""

    with np.load(output / "eu_observations.npz") as data:
        countries = data["countries"].tolist()
    rows = []
    for path in sorted((output / "posteriors").glob("*.npz")):
        with np.load(path) as samples:
            R = np.exp(samples["L"])
            I = samples["I"]
            for index, country in enumerate(countries):
                for target, values in (("R", R[index]), ("I", I[index])):
                    q05, q50, q95 = np.quantile(values, [0.05, 0.5, 0.95], axis=0)
                    rows.append({
                        "country": country,
                        "method": path.stem,
                        "target": target,
                        "mean_posterior_median": float(q50.mean()),
                        "mean_width90": float((q95 - q05).mean()),
                    })
    for country in countries:
        quantile_path = output / f"mcmc/{country}/quantiles.csv"
        if not quantile_path.exists():
            continue
        mcmc_rows = list(csv.DictReader(quantile_path.open()))
        for target in ("R", "I"):
            selected = [row for row in mcmc_rows if row["target"] == target]
            rows.append({
                "country": country,
                "method": "mcmc",
                "target": target,
                "mean_posterior_median": np.mean([float(row["q50"]) for row in selected]),
                "mean_width90": np.mean([float(row["q95"]) - float(row["q05"]) for row in selected]),
            })
    path = output / "eu_posterior_summary.csv"
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    (output / "summary.csv").write_text(path.read_text())


def render(config: dict, output: Path) -> None:
    """Render posterior width comparisons in three readable country pages."""

    rows = list(csv.DictReader((output / "eu_posterior_summary.csv").open()))
    countries = list(dict.fromkeys(row["country"] for row in rows))
    with PdfPages(output / "europe_R_bayesflow_cfm_mcmc.pdf") as pdf:
        for page_countries in np.array_split(np.asarray(countries, dtype=object), 3):
            fig, ax = plt.subplots(figsize=(9.5, 6.5))
            y = np.arange(len(page_countries))
            methods = (("bayesflow_cnn_lstm", "BayesFlow"), ("cfm", "CFM"), ("mcmc", "MCMC"))
            for offset, (method, label) in enumerate(methods):
                values = []
                available = True
                for country in page_countries:
                    selected = [row for row in rows if row["country"] == country and row["method"] == method and row["target"] == "R"]
                    if not selected:
                        available = False
                        break
                    values.append(float(selected[0]["mean_width90"]))
                if available:
                    ax.plot(values, y + (offset - 1) * 0.16, "o", label=label)
            ax.set_yticks(y, page_countries)
            ax.set_xlabel("mean central 90% width for R")
            ax.grid(axis="x", alpha=0.2)
            ax.legend(frameon=False)
            fig.tight_layout()
            pdf.savefig(fig)
            if len(countries) == 1:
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
