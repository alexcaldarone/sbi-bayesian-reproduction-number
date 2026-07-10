"""Shared helpers for the scripted-R experiment scripts."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import torch
from plotly.subplots import make_subplots

from _common import make_results_dir, resolve_device, seed_all

from sbi_bayesianreproductionnumber.evaluation.figure_io import (
    PALETTE,
    add_credible_band,
    add_line,
    apply_style,
    color_for,
)
from sbi_bayesianreproductionnumber.evaluation.plots import savefig
from sbi_bayesianreproductionnumber.models.sbi import LIFlow
from sbi_bayesianreproductionnumber.simulator.constants import K_m, N_DYN, T
from sbi_bayesianreproductionnumber.simulator.scripted import (
    apply_reporting_scenario,
    make_observed_R_curve,
    simulate_scripted_L_I_D_batch,
)
from sbi_bayesianreproductionnumber.training.custom_loops import train_flow


def make_run_dir(root: str, suffix: str) -> Path:
    return make_results_dir(root=root, suffix=suffix)


def simulate_dataset(kind: str, n: int, lam0_seed: float, observation: str,
                     gamma: float | None, seed: int, log_every: int = 0):
    R_obs = make_observed_R_curve(kind, T=T)
    return (*simulate_scripted_L_I_D_batch(
        R_obs,
        n,
        lam0_seed,
        observation=observation,
        gamma=gamma,
        seed=seed,
        log_every=log_every,
    ), R_obs)


def train_model(L_train: torch.Tensor, I_train: torch.Tensor, D_train: torch.Tensor, *,
                device: str, n_epochs: int, lr: float, batch: int,
                lstm_hidden: int, gru_hidden: int) -> LIFlow:
    model = LIFlow(lstm_hidden=lstm_hidden, gru_hidden=gru_hidden).to(device)
    return train_flow(
        model,
        (L_train, I_train),
        D_train,
        n_epochs=n_epochs,
        lr=lr,
        batch=batch,
        device=device,
    )


@torch.no_grad()
def sample_posterior(model: LIFlow, D_test: torch.Tensor, *,
                     n_samples: int, device: str) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    L_samples = np.zeros((D_test.shape[0], n_samples, N_DYN), dtype=np.float32)
    I_samples = np.zeros((D_test.shape[0], n_samples, N_DYN), dtype=np.float32)
    D_test = D_test.to(device)
    for i in range(D_test.shape[0]):
        L_s, I_s = model.sample(n_samples, D_test[i])
        L_samples[i] = L_s.detach().cpu().numpy()
        I_samples[i] = I_s.detach().cpu().numpy()
        if (i + 1) % max(1, D_test.shape[0] // 5) == 0:
            print(f"  posterior {i + 1}/{D_test.shape[0]}")
    return L_samples, I_samples


def _trajectory_metrics(truth: np.ndarray, samples: np.ndarray,
                        levels=(0.5, 0.8, 0.9, 0.95)) -> dict:
    med = np.median(samples, axis=1)
    metrics = {
        "rmse": float(np.sqrt(np.mean((med - truth) ** 2))),
        "bias": float(np.mean(med - truth)),
        "mean_width_90": float(np.mean(
            np.quantile(samples, 0.95, axis=1) - np.quantile(samples, 0.05, axis=1)
        )),
        "mean_width_95": float(np.mean(
            np.quantile(samples, 0.975, axis=1) - np.quantile(samples, 0.025, axis=1)
        )),
    }
    for level in levels:
        lo_q = (1.0 - level) / 2.0
        hi_q = 1.0 - lo_q
        lo = np.quantile(samples, lo_q, axis=1)
        hi = np.quantile(samples, hi_q, axis=1)
        metrics[f"coverage_{int(level * 100)}"] = float(np.mean((lo <= truth) & (truth <= hi)))
    return metrics


def _per_time_coverage(truth: np.ndarray, samples: np.ndarray,
                       levels=(0.5, 0.8, 0.9, 0.95)) -> dict[str, np.ndarray]:
    out = {}
    for level in levels:
        lo_q = (1.0 - level) / 2.0
        hi_q = 1.0 - lo_q
        lo = np.quantile(samples, lo_q, axis=1)
        hi = np.quantile(samples, hi_q, axis=1)
        out[f"coverage_{int(level * 100)}"] = ((lo <= truth) & (truth <= hi)).mean(axis=0)
    return out


def _recent_metrics(truth: np.ndarray, samples: np.ndarray,
                    windows=(7, 14, 21)) -> dict:
    med = np.median(samples, axis=1)
    out = {}
    observed_start = K_m - 1
    observed_stop = observed_start + T
    for width in windows:
        sl = slice(observed_stop - width, observed_stop)
        out[f"final_{width}_rmse"] = float(np.sqrt(np.mean((med[:, sl] - truth[:, sl]) ** 2)))
        out[f"final_{width}_bias"] = float(np.mean(med[:, sl] - truth[:, sl]))
        lo = np.quantile(samples[:, :, sl], 0.025, axis=1)
        hi = np.quantile(samples[:, :, sl], 0.975, axis=1)
        out[f"final_{width}_coverage_95"] = float(np.mean((lo <= truth[:, sl]) & (truth[:, sl] <= hi)))
        out[f"final_{width}_width_95"] = float(np.mean(hi - lo))
    return out


def _crossing_lag(L_truth: np.ndarray, L_samples: np.ndarray) -> float | None:
    R_truth = np.exp(L_truth)
    R_med = np.exp(np.median(L_samples, axis=1))
    observed = slice(K_m - 1, K_m - 1 + T)
    truth_obs = R_truth[:, observed]
    med_obs = R_med[:, observed]
    lags = []
    for truth_row, med_row in zip(truth_obs, med_obs):
        truth_cross = np.flatnonzero(truth_row < 1.0)
        med_cross = np.flatnonzero(med_row < 1.0)
        if len(truth_cross) and len(med_cross):
            lags.append(int(med_cross[0]) - int(truth_cross[0]))
    return float(np.mean(lags)) if lags else None


def evaluate_samples(L_test: torch.Tensor, I_test: torch.Tensor,
                     L_samples: np.ndarray, I_samples: np.ndarray,
                     *, include_crossing_lag: bool = False) -> tuple[dict, dict[str, np.ndarray]]:
    L_true = L_test.detach().cpu().numpy()
    logI_true = np.log1p(I_test.detach().cpu().numpy())
    logI_samples = np.log1p(np.clip(I_samples, 0.0, None))
    R_true = np.exp(L_true)
    R_samples = np.exp(L_samples)

    metrics = {
        "L": _trajectory_metrics(L_true, L_samples),
        "R": _trajectory_metrics(R_true, R_samples),
        "log1p_I": _trajectory_metrics(logI_true, logI_samples),
        "recent_R": _recent_metrics(R_true, R_samples),
        "recent_log1p_I": _recent_metrics(logI_true, logI_samples),
    }
    if include_crossing_lag:
        metrics["mean_R_below_1_crossing_lag_days"] = _crossing_lag(L_true, L_samples)

    coverage = {
        f"L_{k}": v for k, v in _per_time_coverage(L_true, L_samples).items()
    }
    coverage.update({
        f"log1p_I_{k}": v for k, v in _per_time_coverage(logI_true, logI_samples).items()
    })
    return metrics, coverage


def write_outputs(out_dir: Path, metrics: dict, coverage: dict[str, np.ndarray],
                  *, extra_rows: list[dict] | None = None) -> None:
    with (out_dir / "metrics.json").open("w") as f:
        json.dump(metrics, f, indent=2, default=str)

    fieldnames = ["t", *coverage.keys()]
    with (out_dir / "coverage_per_time.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for t in range(N_DYN):
            row = {"t": t}
            row.update({k: float(v[t]) for k, v in coverage.items()})
            writer.writerow(row)

    if extra_rows:
        with (out_dir / "summary_table.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(extra_rows[0].keys()))
            writer.writeheader()
            writer.writerows(extra_rows)


def plot_examples(out_dir: Path, L_test: torch.Tensor, I_test: torch.Tensor,
                  D_test: torch.Tensor, L_samples: np.ndarray, I_samples: np.ndarray,
                  *, title_prefix: str = "", max_examples: int = 3) -> None:
    n = min(max_examples, L_test.shape[0])
    L_true = L_test[:n].detach().cpu().numpy()
    I_true = I_test[:n].detach().cpu().numpy()
    D_np = D_test[:n].detach().cpu().numpy()
    x_latent = np.arange(N_DYN)
    x_obs = np.arange(K_m - 1, K_m - 1 + T)

    fig = make_subplots(rows=n, cols=1, shared_xaxes=True,
                        subplot_titles=[f"{title_prefix} R example {i}" for i in range(n)])
    for i in range(n):
        r = i + 1
        R_s = np.exp(L_samples[i])
        med = np.median(R_s, axis=0)
        lo = np.quantile(R_s, 0.025, axis=0)
        hi = np.quantile(R_s, 0.975, axis=0)
        add_credible_band(fig, x_latent, lo, hi, color=PALETTE["blue"], row=r, col=1)
        add_line(fig, x_latent, med, color=PALETTE["blue"],
                 name="posterior median" if i == 0 else None, row=r, col=1)
        add_line(fig, x_latent, np.exp(L_true[i]), color=PALETTE["truth"], width=1.5,
                 name="true R" if i == 0 else None, row=r, col=1)
        fig.add_hline(y=1.0, line_dash="dash", line_color=PALETTE["gray"], row=r, col=1)
        fig.update_yaxes(title_text="R", row=r, col=1)
    fig.update_xaxes(title_text="latent day index", row=n, col=1)
    apply_style(fig, subplots=True, width=900, height=int(320 * n))
    savefig(fig, out_dir / "plots" / "r_band_examples.png")

    fig = make_subplots(rows=n, cols=1, shared_xaxes=True,
                        subplot_titles=[f"{title_prefix} I example {i}" for i in range(n)])
    for i in range(n):
        r = i + 1
        med = np.median(I_samples[i], axis=0)
        lo = np.quantile(I_samples[i], 0.025, axis=0)
        hi = np.quantile(I_samples[i], 0.975, axis=0)
        add_credible_band(fig, x_latent, lo, hi, color=PALETTE["orange"], row=r, col=1)
        add_line(fig, x_latent, med, color=PALETTE["orange"],
                 name="posterior median" if i == 0 else None, row=r, col=1)
        add_line(fig, x_latent, I_true[i], color=PALETTE["truth"], width=1.5,
                 name="true I" if i == 0 else None, row=r, col=1)
        fig.add_bar(x=x_obs, y=D_np[i], marker_color=PALETTE["gray"], opacity=0.35,
                    name="D" if i == 0 else None, showlegend=i == 0, row=r, col=1)
        fig.update_yaxes(title_text="count", row=r, col=1)
    fig.update_xaxes(title_text="latent day index", row=n, col=1)
    apply_style(fig, subplots=True, width=900, height=int(320 * n))
    savefig(fig, out_dir / "plots" / "i_band_examples.png")


def plot_coverage(out_dir: Path, coverage: dict[str, np.ndarray], *, title: str) -> None:
    del title  # print figures carry no title (see figure_io.apply_style)
    fig = make_subplots(rows=1, cols=1)
    i = 0
    for key, values in coverage.items():
        if key.startswith("L_coverage"):
            level = key.rsplit("_", 1)[-1]
            add_line(fig, list(range(len(values))), values, color=color_for(i),
                     name=f"L {level}%")
            i += 1
    fig.update_xaxes(title_text="latent day index")
    fig.update_yaxes(title_text="empirical coverage", range=[0, 1.05])
    apply_style(fig, width=900, height=430)
    savefig(fig, out_dir / "plots" / "coverage_per_time.png")


def prepare_run(seed: int, device_cfg: str) -> str:
    seed_all(seed)
    return resolve_device(device_cfg)


def apply_reporting(D: torch.Tensor, scenario: str) -> torch.Tensor:
    return apply_reporting_scenario(D, scenario)
