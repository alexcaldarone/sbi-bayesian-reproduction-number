#!/usr/bin/env python3
"""Apply the Experiment 01 posteriors to the fixed Swiss observation window."""

from __future__ import annotations

import argparse
import csv
from datetime import date
import json
from pathlib import Path

import numpy as np
import yaml

from plot import render_paper_figures

from sbi_bayesianreproductionnumber.datasets import epidemic_config_from_mapping
from sbi_bayesianreproductionnumber.evaluation.reference_contract import file_hashes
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
    """Load and preprocess the declared Swiss dates."""

    simulator = epidemic_config_from_mapping(config["simulator"])
    start = date.fromisoformat(str(config["evaluation"]["start_date"]))
    raw = load_ch_window(SWISS_DATA, start, T=simulator.observation_length)
    smoothed, method = stl_smooth(raw, period=7)
    if method != "STL":
        raise RuntimeError("Swiss preprocessing requires statsmodels STL; no fallback profile")
    output.mkdir(parents=True, exist_ok=True)
    canonical = np.rint(np.maximum(smoothed.numpy().astype(np.float64), 0))
    np.savez_compressed(output / "swiss_observations.npz", raw=raw.numpy(), D=canonical)
    (output / "preprocessing.json").write_text(json.dumps({
        "source": str(SWISS_DATA.relative_to(ROOT)),
        "start_date": str(start),
        "observation_length": simulator.observation_length,
        "method": method,
        "canonical_counts": "nonnegative rounding once, shared by every estimator",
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
        np.savez_compressed(path, L=samples.L[0], I=samples.I[0], D=observations,
                            observation_start=str(config["evaluation"]["start_date"]),
                            checkpoint_sha256=file_hashes(checkpoint)["sha256"])


def summarize(config: dict, output: Path) -> None:
    """Create tidy posterior quantiles directly from newly sampled arrays."""

    with np.load(output / "swiss_observations.npz") as observations:
        detections = observations["D"]
    if not np.isfinite(detections).all() or np.any(detections < 0) or np.any(detections != np.rint(detections)):
        raise ValueError("prepare canonical nonnegative integer detections before comparison")
    rows = []
    for path in sorted((output / "posteriors").glob("*.npz")):
        with np.load(path) as samples:
            if "D" not in samples or not np.array_equal(samples["D"], detections):
                raise ValueError(f"unverified or mismatched Swiss neural input: {path}")
            if samples["observation_start"].item() != str(config["evaluation"]["start_date"]):
                raise ValueError(f"mismatched Swiss observation dates: {path}")
            targets = {"R": np.exp(samples["L"]), "I": samples["I"]}
            for target, values in targets.items():
                if values.ndim != 2 or values.shape[1] != len(detections) + int(config["simulator"]["k_m"]) - 1:
                    raise ValueError("Swiss posterior latent geometry differs from the observation window")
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
    reference = output / "mcmc"
    mcmc_quantiles = reference / "quantiles_all_retained.csv"
    if any((reference / name).exists() for name in ("metadata.json", "quantiles.csv", "quantiles_all_retained.csv")):
        if not (reference / "metadata.json").exists():
            raise ValueError("Swiss reference export has no validated dataset metadata")
        metadata = json.loads((reference / "metadata.json").read_text())
        if not metadata.get("passed") or metadata.get("dataset") != "swiss_t100":
            raise ValueError("Swiss reference must be dataset-specific and diagnostically qualified")
        contract = output / "reference_contract/manifest.json"
        if metadata["config"]["manifest_md5"] != file_hashes(contract)["md5"]:
            raise ValueError("Swiss reference input/model contract differs")
        manifest = json.loads(contract.read_text())
        detection_file = contract.parent / manifest["files"]["detections"]["path"]
        if file_hashes(detection_file)["sha256"] != manifest["files"]["detections"]["sha256"]:
            raise ValueError("Swiss reference detections changed")
        if not np.array_equal(np.loadtxt(detection_file, skiprows=1), detections):
            raise ValueError("Swiss reference and neural detections differ")
        if not (reference / "diagnostics_passed.flag").exists() or not mcmc_quantiles.exists():
            raise ValueError("missing qualified all-retained Swiss reference export")
        reference_rows = list(csv.DictReader(mcmc_quantiles.open()))
        for target in ("R", "I"):
            indices = sorted(int(row["index"]) for row in reference_rows if row["target"] == target)
            if indices != list(range(manifest["n_latent"])):
                raise ValueError("Swiss reference does not cover every declared latent coordinate")
        for row in reference_rows:
            if row["target"] in {"R", "I"}:
                rows.append({"method": "mcmc", **{key: row[key] for key in ("target", "index", "q05", "q50", "q95")}})
    path = output / "swiss_comparison.csv"
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=("method", "target", "index", "q05", "q50", "q95"))
        writer.writeheader()
        writer.writerows(rows)
    (output / "summary.csv").write_text(path.read_text())


def render(config: dict, output: Path) -> None:
    """Render the four legacy-layout Swiss panels for this fresh-training recipe."""

    render_paper_figures(config, output)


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
        "prepare": lambda: prepare(config, output),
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
