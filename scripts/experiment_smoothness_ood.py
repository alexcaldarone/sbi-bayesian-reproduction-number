#!/usr/bin/env python3
"""Controlled smoother-than-training AR(1) prior-shift evaluation."""

from __future__ import annotations

import argparse
from datetime import date, timedelta
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC = REPO_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from _posterior_models import (  # noqa: E402
    load_model,
    sample_LI,
    validate_training_config,
)
from sbi_bayesianreproductionnumber.evaluation.paper_metrics import trajectory_metrics  # noqa: E402
from sbi_bayesianreproductionnumber.simulator.constants import K_m, N_DYN, T  # noqa: E402
from sbi_bayesianreproductionnumber.simulator.epidemic import (  # noqa: E402
    simulate_epidemic_given_L_np,
)
from sbi_bayesianreproductionnumber.simulator.latent_process import prior_mean_curve  # noqa: E402


METHODS = {"bayesflow": "BayesFlow CNN–LSTM + MAF", "flow_matching": "Flow matching"}
COLORS = {"bayesflow": "#1f77b4", "flow_matching": "#d95f02"}


def sigma_for_stationary_sd(phi: float, stationary_sd: float) -> float:
    return float(stationary_sd * np.sqrt(1 - phi**2))


def generate_shared(args):
    """Generate every level from identical standard-normal AR(1) innovations."""
    stationary_sd = args.training_sigma / np.sqrt(1 - args.training_phi**2)
    mu = prior_mean_curve("smooth", N_DYN)
    innovations = np.random.default_rng(args.seed).standard_normal((args.n_datasets, N_DYN))
    levels = {}
    for phi in args.phis:
        sigma = sigma_for_stationary_sd(phi, stationary_sd)
        L = np.empty_like(innovations)
        L[:, 0] = mu[0] + stationary_sd * innovations[:, 0]
        for index in range(1, N_DYN):
            L[:, index] = (mu[index] + phi * (L[:, index - 1] - mu[index - 1])
                           + sigma * innovations[:, index])
        I, D = [], []
        for case in range(args.n_datasets):
            infections, detections = simulate_epidemic_given_L_np(
                L[case], args.lam0,
                rng=np.random.default_rng(args.seed + 100003 * (case + 1)),
            )
            I.append(infections)
            D.append(detections)
        levels[phi] = {"sigma": sigma, "L": L, "I": np.asarray(I), "D": np.asarray(D)}
    return levels, stationary_sd


def mean_squared_increment(paths: np.ndarray) -> np.ndarray:
    return np.mean(np.diff(paths, axis=-1) ** 2, axis=-1)


def high_frequency_power(paths: np.ndarray) -> np.ndarray:
    centered = paths - paths.mean(axis=-1, keepdims=True)
    power = np.abs(np.fft.rfft(centered, axis=-1)) ** 2
    start = max(1, int(np.ceil(power.shape[-1] * 2 / 3)))
    return power[..., start:].sum(axis=-1)


def diagnostics(truth_L: np.ndarray, L_samples: np.ndarray) -> dict[str, float]:
    median = np.median(L_samples, axis=1)
    truth_rough = mean_squared_increment(truth_L)
    estimated_rough = mean_squared_increment(median)
    truth_hf = high_frequency_power(truth_L)
    estimated_hf = high_frequency_power(median)
    return {
        "truth_roughness": float(np.mean(truth_rough)),
        "median_roughness": float(np.mean(estimated_rough)),
        "roughness_ratio": float(np.mean(estimated_rough / np.maximum(truth_rough, 1e-12))),
        "truth_high_frequency_power": float(np.mean(truth_hf)),
        "median_high_frequency_power": float(np.mean(estimated_hf)),
        "high_frequency_power_ratio": float(np.mean(estimated_hf / np.maximum(truth_hf, 1e-12))),
    }


def plot_example(args, phi, bundle, samples_by_method) -> None:
    dates = np.array([args.start_date + timedelta(days=i - (K_m - 1)) for i in range(N_DYN)])
    fig, axes = plt.subplots(2, 1, figsize=(7.3, 7.2), sharex=True)
    for ax, target in zip(axes, ("R", "I")):
        truth = np.exp(bundle["L"][0]) if target == "R" else bundle["I"][0]
        ax.plot(dates, truth, color="black", lw=1.4, label="simulated truth")
        for method, (L_samples, I_samples) in samples_by_method.items():
            samples = np.exp(L_samples[0]) if target == "R" else I_samples[0]
            q05, q50, q95 = np.quantile(samples, [0.05, 0.5, 0.95], axis=0)
            ax.fill_between(dates, q05, q95, color=COLORS[method], alpha=0.12)
            ax.plot(dates, q50, color=COLORS[method], lw=1.35, label=METHODS[method])
        ax.set_ylabel(r"$R_{e,t}$" if target == "R" else "infections")
    locator = mdates.AutoDateLocator(minticks=4, maxticks=7)
    axes[-1].xaxis.set_major_locator(locator)
    axes[-1].xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
    axes[-1].set_xlabel("date")
    axes[0].legend(fontsize=8)
    fig.suptitle(rf"Smoothness shift: $\phi={phi:g}$, $\sigma={bundle['sigma']:.4f}$")
    fig.tight_layout()
    out = args.output_dir / "figures/examples"
    out.mkdir(parents=True, exist_ok=True)
    slug = str(phi).replace(".", "p")
    fig.savefig(out / f"phi_{slug}.pdf", bbox_inches="tight")
    fig.savefig(out / f"phi_{slug}.png", bbox_inches="tight")
    plt.close(fig)


def plot_summary(frame: pd.DataFrame, output: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(9.2, 7.2), sharex=True)
    panels = (("rmse", "R posterior-median RMSE", "R"),
              ("coverage90", "R empirical 90% coverage", "R"),
              ("roughness_ratio", "roughness ratio", "L"),
              ("high_frequency_power_ratio", "high-frequency power ratio", "L"))
    for ax, (metric, title, target) in zip(axes.flat, panels):
        for method in METHODS:
            block = frame[(frame["method"] == method) & (frame["target"] == target)].sort_values("phi")
            ax.plot(block["phi"], block[metric], marker="o", color=COLORS[method],
                    label=METHODS[method])
        if metric in {"coverage90", "roughness_ratio", "high_frequency_power_ratio"}:
            ax.axhline(0.9 if metric == "coverage90" else 1.0, color="black", lw=0.8, alpha=0.5)
        ax.set_title(title)
        ax.set_xlabel(r"AR(1) persistence $\phi$")
    axes[0, 0].legend(fontsize=8)
    fig.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(output.with_suffix(".png"), bbox_inches="tight")
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phis", default="0.95,0.975,0.99")
    parser.add_argument("--n-datasets", type=int, default=200)
    parser.add_argument("--n-post", type=int, default=1000)
    parser.add_argument("--n-ode-steps", type=int, default=100)
    parser.add_argument("--training-phi", type=float, default=0.95)
    parser.add_argument("--training-sigma", type=float, default=0.08)
    parser.add_argument("--lam0", type=float, default=300.0)
    parser.add_argument("--bayesflow-checkpoint", type=Path,
                        default=REPO_ROOT / "results/2026-06-28-0945-sbi-ou-li-smooth-cnn_maf/checkpoints/posterior.pkl")
    parser.add_argument("--flow-matching-checkpoint", type=Path,
                        default=REPO_ROOT / "results/2026-07-12-1745-flow-matching-ou-li-6837651/checkpoints/flow_matching_li.pt")
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "results/smoothness_ood")
    parser.add_argument("--start-date", type=date.fromisoformat, default=date(2020, 8, 31))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=20260715)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    args.phis = [float(value) for value in args.phis.split(",") if value.strip()]
    if any(not 0 < value < 1 for value in args.phis):
        parser.error("phis must lie in (0,1)")
    if args.smoke:
        args.phis = [args.phis[0], args.phis[-1]]
        args.n_datasets = min(args.n_datasets, 2)
        args.n_post = min(args.n_post, 5)
        args.n_ode_steps = min(args.n_ode_steps, 2)
    return args


def main() -> None:
    args = parse_args()
    for checkpoint in (args.bayesflow_checkpoint, args.flow_matching_checkpoint):
        validate_training_config(
            checkpoint, phi=args.training_phi, sigma=args.training_sigma,
            mean_kind="smooth", lam0=args.lam0, observation="poisson",
        )
    models = {
        "bayesflow": load_model("discrete_nf", str(args.bayesflow_checkpoint), args.device),
        "flow_matching": load_model("flow_matching", str(args.flow_matching_checkpoint),
                                    args.device, n_steps=args.n_ode_steps),
    }
    levels, stationary_sd = generate_shared(args)
    rows = []
    for phi, bundle in levels.items():
        samples_by_method = {}
        for method, model in models.items():
            L_samples, I_samples = sample_LI(model, torch.tensor(bundle["D"]), args.n_post)
            samples_by_method[method] = (L_samples, I_samples)
            smoothness = diagnostics(bundle["L"], L_samples)
            for target, truth, samples in (
                ("L", bundle["L"], L_samples),
                ("R", np.exp(bundle["L"]), np.exp(L_samples)),
                ("log1pI", np.log1p(bundle["I"]), np.log1p(I_samples)),
            ):
                rows.append({
                    "phi": phi, "sigma": bundle["sigma"], "stationary_sd": stationary_sd,
                    "expected_increment_sd": np.sqrt(2 * stationary_sd**2 * (1 - phi)),
                    "method": method, "target": target,
                    **trajectory_metrics(truth, samples), **smoothness,
                })
        plot_example(args, phi, bundle, samples_by_method)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(args.output_dir / "smoothness_metrics.csv", index=False)
    plot_summary(frame, args.output_dir / "figures/smoothness_summary")
    print(f"Artifacts: {args.output_dir}")


if __name__ == "__main__":
    main()
