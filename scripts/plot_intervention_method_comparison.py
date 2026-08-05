#!/usr/bin/env python3
"""Overlay BayesFlow and flow-matching posteriors in intervention figures."""

from __future__ import annotations

import argparse
import math
import sys
from datetime import date, timedelta
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "src"))

from scripts.intervention_scenarios import SCENARIOS  # noqa: E402
from sbi_bayesianreproductionnumber.simulator.constants import (  # noqa: E402
    K_m,
    N_DYN,
)
from sbi_bayesianreproductionnumber.simulator.scripted import (  # noqa: E402
    make_intervention_mean_curve,
)


DEFAULT_BAYESFLOW_CACHE = (
    REPO_ROOT / "results" / "paper_artifacts" / "cache" / "interventions"
)
DEFAULT_FLOW_CACHE = (
    REPO_ROOT
    / "results"
    / "paper_artifacts"
    / "cache"
    / "flow_interventions_2026-07-12-1745-flow-matching-ou-li-6837651"
)
DEFAULT_OUTPUT_DIR = (
    REPO_ROOT / "results" / "paper_artifacts" / "figures" / "interventions"
)
OBSERVED_START = date(2020, 8, 31)
LATENT_START = OBSERVED_START - timedelta(days=K_m - 1)

COLORS = {
    "bayesflow": "#1f77b4",
    "flow_matching": "#d95f02",
    "truth": "#202020",
    "intervention": "#777777",
}


def _resolve(path: str | Path) -> Path:
    path = Path(path).expanduser()
    return path if path.is_absolute() else REPO_ROOT / path


def _setup_style() -> None:
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "legend.fontsize": 8.5,
            "figure.dpi": 120,
            "savefig.dpi": 220,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.18,
            "grid.linewidth": 0.6,
        }
    )


def _format_dates(axis: plt.Axes) -> None:
    locator = mdates.AutoDateLocator(minticks=4, maxticks=7)
    axis.xaxis.set_major_locator(locator)
    axis.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))


def _load_cache(path: Path, label: str, n_post: int | None) -> dict[str, np.ndarray]:
    if not path.exists():
        raise FileNotFoundError(f"{label} intervention cache not found: {path}")
    with np.load(path) as cached:
        required = {"R_true", "I_true", "R_samples", "I_samples"}
        missing = required.difference(cached.files)
        if missing:
            raise ValueError(f"{path} is missing arrays: {sorted(missing)}")
        result = {key: np.asarray(cached[key], dtype=float) for key in required}

    for target in ("R", "I"):
        truth = result[f"{target}_true"]
        samples = result[f"{target}_samples"]
        if truth.ndim != 1 or samples.ndim != 2:
            raise ValueError(
                f"{label} {target} must have one-dimensional truth and "
                f"two-dimensional samples; got {truth.shape} and {samples.shape}"
            )
        if not np.isfinite(truth).all() or not np.isfinite(samples).all():
            raise ValueError(f"{label} {target} contains non-finite values")
        if n_post is not None:
            if samples.shape[0] < n_post:
                raise ValueError(
                    f"{label} has {samples.shape[0]} draws but --n-post={n_post}"
                )
            result[f"{target}_samples"] = samples[:n_post]
    return result


def _intervention_mean(spec: dict) -> np.ndarray:
    mu_pre = math.log(float(spec["R_pre"]))
    delta = math.log(float(spec["R_pre"])) - math.log(float(spec["R_post"]))
    mu = make_intervention_mean_curve(
        N_DYN,
        int(spec["change_day"]) + (K_m - 1),
        mu_pre=mu_pre,
        delta=delta,
        ramp=int(spec.get("ramp", 1)),
        mode=str(spec["mode"]),
        hold=int(spec.get("hold", 14)),
        decay=int(spec.get("decay", 14)),
    )
    return np.exp(mu)


def _quantiles(samples: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    q05, q50, q95 = np.quantile(samples, [0.05, 0.5, 0.95], axis=0)
    return q05, q50, q95


def _plot_posterior(
    axis: plt.Axes,
    dates: pd.DatetimeIndex,
    samples: np.ndarray,
    *,
    color: str,
    label: str,
    zorder: int,
) -> None:
    q05, q50, q95 = _quantiles(samples)
    axis.fill_between(
        dates,
        q05,
        q95,
        color=color,
        alpha=0.13,
        linewidth=0,
        zorder=zorder,
    )
    axis.plot(
        dates,
        q50,
        color=color,
        linewidth=1.8,
        label=label,
        zorder=zorder + 1,
    )


def _limit_extreme_axis(
    axis: plt.Axes,
    truth: np.ndarray,
    sample_groups: tuple[np.ndarray, ...],
) -> None:
    quantiles = [_quantiles(samples) for samples in sample_groups]
    ordinary = np.concatenate(
        [truth, *(q05 for q05, _, _ in quantiles), *(q50 for _, q50, _ in quantiles)]
    )
    upper = np.concatenate([q95 for _, _, q95 in quantiles])
    ceiling = max(float(np.quantile(ordinary, 0.995)) * 1.25, 1e-6)
    if np.nanmax(upper) > 4.0 * ceiling:
        axis.set_ylim(bottom=0.0, top=ceiling)
        axis.text(
            0.99,
            0.96,
            "upper posterior tail exceeds displayed range",
            transform=axis.transAxes,
            ha="right",
            va="top",
            fontsize=8,
            color="#8b0000",
        )


def plot_scenario(
    scenario: str,
    bayesflow: dict[str, np.ndarray],
    flow_matching: dict[str, np.ndarray],
    output_stem: Path,
) -> tuple[Path, Path]:
    spec = SCENARIOS[scenario]
    if spec.get("type") != "ou_intervention":
        raise ValueError(f"{scenario} is not an OU intervention scenario")

    for target in ("R", "I"):
        if not np.array_equal(
            bayesflow[f"{target}_true"], flow_matching[f"{target}_true"]
        ):
            raise ValueError(
                f"{scenario} {target} truth differs between method caches; "
                "the comparison is not paired"
            )

    mean_R = _intervention_mean(spec)
    n = min(
        len(mean_R),
        len(bayesflow["R_true"]),
        len(bayesflow["I_true"]),
        bayesflow["R_samples"].shape[1],
        bayesflow["I_samples"].shape[1],
        flow_matching["R_samples"].shape[1],
        flow_matching["I_samples"].shape[1],
    )
    dates = pd.date_range(LATENT_START, periods=n, freq="D")
    change_date = pd.Timestamp(OBSERVED_START) + pd.Timedelta(
        days=int(spec["change_day"])
    )

    fig, axes = plt.subplots(3, 1, figsize=(11.5, 9.5), sharex=True)
    axes[0].plot(
        dates,
        mean_R[:n],
        color=COLORS["truth"],
        linewidth=1.8,
        label=r"deterministic mean $\exp(\mu_t)$",
    )
    axes[0].axvline(
        change_date,
        color=COLORS["intervention"],
        linewidth=1.0,
        linestyle="--",
        label="intervention begins",
    )
    axes[0].set_ylabel(r"mean $R_{e,t}=\exp(\mu_t)$")
    axes[0].legend(ncol=2, loc="upper left")

    for axis, target, ylabel in (
        (axes[1], "R", r"$R_{e,t}$"),
        (axes[2], "I", "infections"),
    ):
        truth = bayesflow[f"{target}_true"][:n]
        bf_samples = bayesflow[f"{target}_samples"][:, :n]
        fm_samples = flow_matching[f"{target}_samples"][:, :n]
        _plot_posterior(
            axis,
            dates,
            bf_samples,
            color=COLORS["bayesflow"],
            label="BayesFlow 90% posterior",
            zorder=1,
        )
        _plot_posterior(
            axis,
            dates,
            fm_samples,
            color=COLORS["flow_matching"],
            label="flow matching 90% posterior",
            zorder=3,
        )
        axis.plot(
            dates,
            truth,
            color=COLORS["truth"],
            linewidth=1.4,
            label="actual trajectory",
            zorder=6,
        )
        axis.axvline(
            change_date,
            color=COLORS["intervention"],
            linewidth=1.0,
            linestyle="--",
            label="intervention begins",
            zorder=7,
        )
        axis.set_ylabel(ylabel)
        axis.legend(ncol=4, loc="upper left")
        _limit_extreme_axis(axis, truth, (bf_samples, fm_samples))

    axes[2].set_xlabel("date")
    _format_dates(axes[2])
    fig.suptitle("Intervention Simulation")
    fig.tight_layout()

    output_stem.parent.mkdir(parents=True, exist_ok=True)
    png_path = output_stem.with_suffix(".png")
    pdf_path = output_stem.with_suffix(".pdf")
    fig.savefig(png_path, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)
    return png_path, pdf_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--bayesflow-cache",
        type=_resolve,
        default=DEFAULT_BAYESFLOW_CACHE,
        help="directory containing BayesFlow O1.npz, ..., O8.npz caches",
    )
    parser.add_argument(
        "--flow-matching-cache",
        type=_resolve,
        default=DEFAULT_FLOW_CACHE,
        help="directory containing flow-matching O1.npz, ..., O8.npz caches",
    )
    parser.add_argument(
        "--output-dir",
        type=_resolve,
        default=DEFAULT_OUTPUT_DIR,
        help="paper-artifact figure directory",
    )
    parser.add_argument(
        "--scenarios",
        default="O1,O2,O3,O4,O5,O6,O7,O8",
        help="comma-separated intervention scenarios",
    )
    parser.add_argument(
        "--n-post",
        type=int,
        default=200,
        help="equal number of cached posterior draws used for each method (default: 200)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    scenarios = [item.strip() for item in args.scenarios.split(",") if item.strip()]
    if not scenarios:
        raise ValueError("--scenarios must contain at least one scenario")
    if args.n_post <= 0:
        raise ValueError("--n-post must be positive")

    _setup_style()
    for scenario in scenarios:
        bayesflow = _load_cache(
            args.bayesflow_cache / f"{scenario}.npz",
            f"BayesFlow {scenario}",
            args.n_post,
        )
        flow_matching = _load_cache(
            args.flow_matching_cache / f"{scenario}.npz",
            f"flow matching {scenario}",
            args.n_post,
        )
        png_path, pdf_path = plot_scenario(
            scenario,
            bayesflow,
            flow_matching,
            args.output_dir / f"intervention_{scenario}_method_comparison",
        )
        print(f"Saved {png_path}")
        print(f"Saved {pdf_path}")


if __name__ == "__main__":
    main()
