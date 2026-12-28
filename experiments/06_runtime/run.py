"""Measure Table 5 on the same horizons, test inputs and checkpoints as 07."""

import argparse
from pathlib import Path
from time import perf_counter

import pandas as pd
import torch
import yaml

from paper_metrics.scaling import timing_table
from sbi_bayesianreproductionnumber.datasets import load_epidemic_batch
from sbi_bayesianreproductionnumber.evaluation.horizons import sample_batch
from sbi_bayesianreproductionnumber.posterior import load_posterior

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "07_horizon_scaling"


def study_design(smoke):
    cfg = yaml.safe_load((SOURCE / "config.yaml").read_text())
    horizons = cfg["smoke" if smoke else "evaluation"]["horizons"]
    seeds = cfg["smoke"]["training_seeds"] if smoke else cfg["training"]["seeds"]
    return horizons, seeds


def prepare(source, output, smoke):
    horizons, seeds = study_design(smoke)
    training = pd.read_csv(source / "training_times.csv")
    expected = {(t, m, s) for t in horizons for m in ("bayesflow", "cfm") for s in seeds}
    if (
        len(training) != len(expected)
        or set(zip(training["T"], training.method, training.seed)) != expected
    ):
        raise ValueError("Run all Experiment 07 fits before benchmarking")
    training.to_csv(output / "training_times.csv", index=False)


def evaluate(source, output, settings):
    rows = []
    device = settings["device"]
    gpu = torch.cuda.get_device_name(device) if device.startswith("cuda") else "cpu"
    for fit in pd.read_csv(output / "training_times.csv").itertuples(index=False):
        horizon = f"T{fit.T:04d}"
        data = load_epidemic_batch(source / f"datasets/{horizon}_evaluation.npz")
        x = data.D[: settings["n_cases"]]
        if len(x) != settings["n_cases"]:
            raise ValueError("Too few held-out datasets")
        ext = "pt" if fit.method == "cfm" else "pkl"
        path = source / f"checkpoints/{horizon}/{fit.method}_seed{fit.seed}.{ext}"
        model = load_posterior(path, expected_config=data.config, device=device)
        draws = settings["posterior_draws"]
        steps = settings["cfm_ode_steps"]
        model.sample(
            x[0], min(2, draws), n_steps=steps, max_batch=2
        )  # warm up outside timed region
        for rep in range(1, settings["repeats"] + 1):
            if device.startswith("cuda"):
                torch.cuda.synchronize(device)
            start = perf_counter()
            for observations in x:
                model.sample(observations, draws, n_steps=steps, max_batch=sample_batch(fit.T))
            if device.startswith("cuda"):
                torch.cuda.synchronize(device)
            elapsed = perf_counter() - start
            rows.append(
                dict(
                    T=fit.T,
                    method=fit.method,
                    seed=fit.seed,
                    repetition=rep,
                    hardware=gpu,
                    n_datasets=len(x),
                    n_post=draws,
                    total_seconds=elapsed,
                    seconds_per_dataset=elapsed / len(x),
                )
            )
    pd.DataFrame(rows).to_csv(output / "inference_timings.csv", index=False)


def summarize(output, settings, smoke):
    result = timing_table(
        pd.read_csv(output / "training_times.csv"),
        pd.read_csv(output / "inference_timings.csv"),
        *study_design(smoke),
        settings,
    )
    result.to_csv(output / "computational_cost.csv", index=False)
    result.to_csv(output / "summary.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage", nargs="?", choices=("prepare", "evaluate", "summarize", "all"), default="all"
    )
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    cfg = yaml.safe_load((HERE / "config.yaml").read_text())
    torch.manual_seed(cfg["seed"])
    settings = cfg["smoke" if args.smoke else "evaluation"]
    folder = ".smoke" if args.smoke else "outputs"
    output = HERE / folder
    output.mkdir(exist_ok=True)
    if args.stage in ("prepare", "all"):
        prepare(SOURCE / folder, output, args.smoke)
    if args.stage in ("evaluate", "all"):
        evaluate(SOURCE / folder, output, settings)
    if args.stage in ("summarize", "all"):
        summarize(output, settings, args.smoke)


if __name__ == "__main__":
    main()
