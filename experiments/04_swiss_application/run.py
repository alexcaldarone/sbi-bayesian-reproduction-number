#!/usr/bin/env python3
"""Apply the Experiment 01 posteriors to the fixed Swiss observation window."""

from __future__ import annotations

import argparse
import json
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from plot import render_paper_figures

from paper_metrics import swiss
from paper_metrics.scores import QUANTILES, central90
from sbi_bayesianreproductionnumber.datasets import epidemic_config_from_mapping
from sbi_bayesianreproductionnumber.evaluation.paper_mcmc import (
    fits,
    quantiles,
    swiss_input,
)
from sbi_bayesianreproductionnumber.evaluation.paper_recovery import (
    baseline_checkpoints,
    read_draws,
    sample,
)
from sbi_bayesianreproductionnumber.simulator.data import load_ch_window, stl_smooth

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SWISS_DATA = ROOT / "data/raw/COVID19Cases_geoRegion_July14.csv"


def load_config() -> dict:
    return yaml.safe_load((HERE / "config.yaml").read_text())


def prepare(config: dict, output: Path) -> None:
    """Load and preprocess the declared Swiss dates."""

    simulator = epidemic_config_from_mapping(config["simulator"])
    start = date.fromisoformat(str(config["evaluation"]["start_date"]))
    raw = load_ch_window(SWISS_DATA, start, T=simulator.observation_length)
    smoothed, method = stl_smooth(raw, period=7)
    if method != "STL":
        raise RuntimeError("the matched Swiss analysis requires robust weekly STL")
    detections = np.rint(np.maximum(smoothed.numpy().astype(float), 0))
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output / "swiss_observations.npz", raw=raw.numpy(), D=detections)
    (output / "preprocessing.json").write_text(
        json.dumps(
            {
                "source": str(SWISS_DATA.relative_to(ROOT)),
                "start_date": str(start),
                "observation_length": simulator.observation_length,
                "method": "robust weekly STL on log1p, retain trend and remainder, rescale, nonnegative rint",
            },
            indent=2,
        )
        + "\n"
    )


def evaluate(config: dict, output: Path, *, smoke: bool) -> None:
    """Apply the 01_paired_recovery estimators to the same integer observations as R."""
    sim = epidemic_config_from_mapping(config["simulator"])
    d = swiss_input(config, output, smoke)
    sample(
        config,
        output,
        "swiss",
        sim,
        d[None],
        [0],
        baseline_checkpoints(HERE, smoke, transformer=True),
        smoke=smoke,
    )


def summarize(config: dict, output: Path, *, smoke: bool) -> None:
    d = swiss_input(config, output, smoke)
    n = config["smoke" if smoke else "evaluation"]["posterior_draws"]
    curves = {}
    for method, checkpoint in baseline_checkpoints(HERE, smoke, transformer=True).items():
        draws = read_draws(output, "swiss", method, checkpoint, d[None], [0], n)
        curves[method] = {
            k: central90(x[0]) for k, x in (("I", draws["I"]), ("R", np.exp(draws["L"])))
        }
    if (output / "mcmc").is_dir():
        (job,) = fits(config, "swiss", smoke)
        job.verify(output, d)
        path = output / "mcmc/swiss"
        pooled = quantiles(path, len(d) + 27)
        curves["mcmc"] = {k: pooled[k][1:4] for k in ("I", "R")}
        diag = pd.read_csv(path / "chain_diagnostics.csv")
        swiss.diagnostics(diag, n_days=len(d) + 27).to_csv(output / "diagnostics.csv", index=False)

    frames = []
    first = pd.Timestamp(config["evaluation"]["start_date"]) - pd.Timedelta(
        days=config["simulator"]["k_m"]
    )
    aliases = {"bayesflow_cnn_lstm": "bayesflow", "bayesflow_transformer": "transformer"}
    for method, targets in curves.items():
        for target, q in targets.items():
            frame = pd.DataFrame(q.T, columns=QUANTILES)
            frames.append(
                frame.assign(
                    method=aliases.get(method, method),
                    target=target,
                    index=frame.index,
                    date=pd.date_range(first, periods=len(frame)),
                )
            )
    frame = pd.concat(frames, ignore_index=True)
    series = swiss.fresh_fixed(config, frame)
    path = output / "swiss_comparison.csv"
    frame.to_csv(path, index=False)
    (output / "summary.csv").write_text(path.read_text())
    summary = swiss.summarize(series)
    summary.to_csv(output / "agreement.csv", index=False)
    if "mcmc" in curves:
        swiss.comparison_table(summary).to_csv(output / "table6.csv", index=False)


def render(config: dict, output: Path) -> None:
    """Render the two Swiss panels used by the manuscript."""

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
        "prepare": lambda: prepare(config, output),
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
