#!/usr/bin/env python3
"""Sequential Swiss-data comparison of prefix-aware BayesFlow and flow matching."""

from __future__ import annotations

import argparse
from datetime import date, timedelta
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC = REPO_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from _posterior_models import load_model, validate_training_config  # noqa: E402
from forecast_estimation_prediction import expected_detections, forecast  # noqa: E402
from sbi_bayesianreproductionnumber.evaluation.paper_metrics import marginal_crps  # noqa: E402
from sbi_bayesianreproductionnumber.simulator.constants import K_m, K_w, N_DYN, T  # noqa: E402
from sbi_bayesianreproductionnumber.simulator.data import load_ch_window, stl_smooth  # noqa: E402
from sbi_bayesianreproductionnumber.simulator.kernels import get_infectivity_profile  # noqa: E402
from sbi_bayesianreproductionnumber.simulator.latent_process import prior_mean_curve  # noqa: E402
from sbi_bayesianreproductionnumber.training.prefix_conditioning import (  # noqa: E402
    build_prefix_conditioning,
)


METHODS = ("prefix_bayesflow", "flow_matching")
METHOD_LABELS = {"prefix_bayesflow": "Prefix-aware BayesFlow", "flow_matching": "Flow matching"}
METHOD_COLORS = {"prefix_bayesflow": "#1f77b4", "flow_matching": "#d95f02"}


def load_mcmc_summary(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    frame = frame[frame["method"] == "MCMC"].copy()
    frame["date"] = pd.to_datetime(frame["date"])
    return frame.groupby("date", as_index=False)[["center", "lower", "upper"]].mean()


def load_real(args) -> np.ndarray:
    raw = load_ch_window(args.ch_csv, args.window_start)
    smooth, _ = stl_smooth(raw)
    return smooth.numpy()


@torch.no_grad()
def infer_prefix(model, D: np.ndarray, length: int, args) -> tuple[np.ndarray, np.ndarray]:
    cutoff = length - 1
    latent_stop = cutoff + K_m - 1
    if model.kind == "flow_matching":
        L, I = model.obj.sample(
            torch.tensor(D[:length], dtype=torch.float32, device=model.device),
            args.n_post, n_steps=args.n_ode_steps,
        )
        return L.cpu().numpy(), I.cpu().numpy()
    conditioning = build_prefix_conditioning(torch.tensor(D).unsqueeze(0), length).to(model.device)
    draws = model.obj.sample((args.n_post,), x=conditioning, show_progress_bars=False).cpu().numpy()
    L = draws[:, :N_DYN,]
    I = np.expm1(draws[:, N_DYN:]).clip(min=0)
    return L[:, :latent_stop + 1], I[:, :latent_stop + 1]


def run_method(model, D: np.ndarray, lengths: list[int], args) -> dict[int, dict[str, np.ndarray]]:
    mu = prior_mean_curve("smooth", N_DYN)
    w = get_infectivity_profile(K_w).numpy().astype(float)
    output = {}
    for length in lengths:
        L_est, I_est = infer_prefix(model, D, length, args)
        I_full, L_full = forecast(
            L_est, I_est, length - 1, mu=mu, w=w, phi=args.phi, sigma=args.sigma,
            rng=np.random.default_rng(args.seed + length), poisson_noise=True,
        )
        output[length] = {"L": L_full, "I": I_full}
    return output


def prediction_metrics(results, D: np.ndarray, args) -> pd.DataFrame:
    rows = []
    for method, by_length in results.items():
        for length, posterior in by_length.items():
            max_horizon = min(14, T - length)
            if max_horizon <= 0:
                continue
            expected = np.stack([expected_detections(row) for row in posterior["I"]])
            rng = np.random.default_rng(args.seed + 991 * length + (0 if method == METHODS[0] else 1))
            predictive = rng.poisson(np.clip(expected, 0, None))
            for horizon in range(1, max_horizon + 1):
                index = length + horizon - 1
                draws = predictive[:, index]
                q05, q50, q95 = np.quantile(draws, [0.05, 0.5, 0.95])
                crps = marginal_crps(
                    np.array([[D[index]]]), draws.reshape(1, -1, 1),
                )[0, 0]
                rows.append({
                    "method": method, "observed_length": length, "horizon": horizon,
                    "date": args.window_start + timedelta(days=index),
                    "observed_D": D[index], "predictive_median": q50,
                    "crps": crps, "coverage90": float(q05 <= D[index] <= q95),
                    "width90": q95 - q05, "absolute_error": abs(q50 - D[index]),
                })
    return pd.DataFrame(rows)


def plot_grid(results, lengths, mcmc, target: str, path: Path, args) -> None:
    ncols = len(lengths)
    fig, axes = plt.subplots(2, ncols, figsize=(3.25 * ncols, 6.1), squeeze=False, sharey="row")
    latent_dates = np.array([
        args.window_start + timedelta(days=index - (K_m - 1)) for index in range(N_DYN)
    ])
    for row, method in enumerate(METHODS):
        for col, length in enumerate(lengths):
            ax = axes[row, col]
            samples = (np.exp(results[method][length]["L"])
                       if target == "R" else results[method][length]["I"])
            q05, q50, q95 = np.quantile(samples, [0.05, 0.5, 0.95], axis=0)
            cutoff = args.window_start + timedelta(days=length - 1)
            estimated = latent_dates <= cutoff
            predicted = latent_dates > cutoff
            color = METHOD_COLORS[method]
            ax.fill_between(latent_dates[estimated], q05[estimated], q95[estimated],
                            color=color, alpha=0.16)
            ax.plot(latent_dates[estimated], q50[estimated], color=color, lw=1.4)
            if predicted.any():
                ax.fill_between(latent_dates[predicted], q05[predicted], q95[predicted],
                                color=color, alpha=0.08)
                ax.plot(latent_dates[predicted], q50[predicted], color=color, lw=1.4, ls="--")
            ax.axvline(cutoff, color="#666666", lw=0.8, alpha=0.65)
            if mcmc is not None:
                ax.fill_between(mcmc["date"], mcmc["lower"], mcmc["upper"],
                                color="#555555", alpha=0.08)
                ax.plot(mcmc["date"], mcmc["center"], color="#202020", lw=1.0,
                        label="averaged MCMC median")
            ax.set_title(f"{length} observed days")
            if col == 0:
                ax.set_ylabel(f"{METHOD_LABELS[method]}\n" +
                              (r"$R_{e,t}$" if target == "R" else "infections"))
            locator = mdates.AutoDateLocator(minticks=3, maxticks=5)
            ax.xaxis.set_major_locator(locator)
            ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
            ax.set_xlim(args.window_start - (timedelta(days=K_m - 1) if target == "I" else timedelta(0)),
                        args.window_start + timedelta(days=T - 1))
            ax.tick_params(axis="x", labelsize=7)
    handles = [
        Line2D([0], [0], color="#555555", lw=1.4, label="posterior median"),
        Line2D([0], [0], color="#555555", lw=1.4, ls="--", label="prediction"),
        Line2D([0], [0], color="#202020", lw=1.0, label="averaged MCMC median"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=8)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(path.with_suffix(".png"), bbox_inches="tight")
    plt.close(fig)


def parse_lengths(value: str) -> list[int]:
    lengths = [int(item) for item in value.split(",") if item.strip()]
    if not lengths or any(not 1 <= item <= T for item in lengths):
        raise argparse.ArgumentTypeError(f"lengths must lie in [1, {T}]")
    return lengths


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prefix-checkpoint", type=Path, required=True)
    parser.add_argument("--flow-matching-checkpoint", type=Path,
                        default=REPO_ROOT / "results/2026-07-12-1745-flow-matching-ou-li-6837651/checkpoints/flow_matching_li.pt")
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "results/prefix_forecast")
    parser.add_argument("--lengths", type=parse_lengths, default=parse_lengths("60,70,80,90,100"))
    parser.add_argument("--dense-lengths", type=parse_lengths,
                        default=parse_lengths("60,65,70,75,80,85,90,95,100"))
    parser.add_argument("--n-post", type=int, default=1000)
    parser.add_argument("--n-ode-steps", type=int, default=100)
    parser.add_argument("--phi", type=float, default=0.95)
    parser.add_argument("--sigma", type=float, default=0.08)
    parser.add_argument("--lam0", type=float, default=300.0)
    parser.add_argument("--ch-csv", type=Path,
                        default=REPO_ROOT / "data/raw/COVID19Cases_geoRegion_July14.csv")
    parser.add_argument("--window-start", type=date.fromisoformat, default=date(2020, 8, 31))
    parser.add_argument("--mcmc-r", type=Path, default=REPO_ROOT / "data/raw/posterior_R_quantiles.csv")
    parser.add_argument("--mcmc-i", type=Path, default=REPO_ROOT / "data/raw/posterior_I_quantiles.csv")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=20260715)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.smoke:
        args.lengths = args.lengths[:1]
        args.dense_lengths = args.lengths
        args.n_post = min(args.n_post, 5)
        args.n_ode_steps = min(args.n_ode_steps, 2)
    return args


def main() -> None:
    args = parse_args()
    validate_training_config(args.prefix_checkpoint, phi=args.phi, sigma=args.sigma,
                             mean_kind="smooth", lam0=args.lam0, observation="poisson")
    validate_training_config(args.flow_matching_checkpoint, phi=args.phi, sigma=args.sigma,
                             mean_kind="smooth", lam0=args.lam0, observation="poisson")
    prefix = load_model("discrete_nf", str(args.prefix_checkpoint), args.device)
    flow = load_model("flow_matching", str(args.flow_matching_checkpoint), args.device,
                      n_steps=args.n_ode_steps)
    D = load_real(args)
    all_lengths = sorted(set(args.lengths + args.dense_lengths))
    results = {
        "prefix_bayesflow": run_method(prefix, D, all_lengths, args),
        "flow_matching": run_method(flow, D, all_lengths, args),
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    prediction_metrics(results, D, args).to_csv(args.output_dir / "prediction_metrics.csv", index=False)
    mcmc_R = load_mcmc_summary(args.mcmc_r) if args.mcmc_r.exists() else None
    mcmc_I = load_mcmc_summary(args.mcmc_i) if args.mcmc_i.exists() else None
    plot_grid(results, args.lengths, mcmc_R, "R", args.output_dir / "sequential_R", args)
    plot_grid(results, args.lengths, mcmc_I, "I", args.output_dir / "sequential_I", args)
    if args.dense_lengths != args.lengths:
        plot_grid(results, args.dense_lengths, mcmc_R, "R", args.output_dir / "sequential_R_dense", args)
        plot_grid(results, args.dense_lengths, mcmc_I, "I", args.output_dir / "sequential_I_dense", args)
    print(f"Artifacts: {args.output_dir}")


if __name__ == "__main__":
    main()
