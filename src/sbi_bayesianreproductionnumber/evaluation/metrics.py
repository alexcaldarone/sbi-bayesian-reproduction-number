"""Summary metrics over SBC-style evaluation bundles."""

from __future__ import annotations

import numpy as np
import torch


def summary(out: dict) -> dict:
    """bias / rmse / 95% coverage / 95% width on tau^2."""
    return dict(
        bias=float((out["mean"] - out["true"]).mean()),
        rmse=float(np.sqrt(((out["mean"] - out["true"]) ** 2).mean())),
        cov95=float(((out["true"] >= out["q025"]) & (out["true"] <= out["q975"])).mean()),
        width95=float((out["q975"] - out["q025"]).mean()),
    )


def evaluate_multi_coverage(out: dict,
                            levels: tuple[float, ...] = (0.5, 0.8, 0.9, 0.95)) -> dict:
    """Coverage at multiple nominal levels (rank-histogram-derived for non-95)."""
    cov = {}
    for lev in levels:
        lo_q = (1 - lev) / 2
        if abs(lev - 0.95) < 1e-9:
            cov[lev] = float(((out["true"] >= out["q025"]) &
                              (out["true"] <= out["q975"])).mean())
        else:
            n = out["n_samples"]
            lo = lo_q * n
            hi = (1 - lo_q) * n
            cov[lev] = float(((out["ranks"] >= lo) & (out["ranks"] <= hi)).mean())
    return cov


def per_time_coverage(truth, samples_3d,
                      levels: tuple[float, ...] = (0.5, 0.8, 0.9, 0.95)) -> dict:
    """Per-(level, t) empirical coverage over a trajectory (W1).

    truth:      (N, n_t)
    samples_3d: (N, S, n_t)  — S posterior draws per case
    Returns {level: (n_t,) np.ndarray of empirical coverage}.
    """
    truth = np.asarray(truth)
    samples_3d = np.asarray(samples_3d)
    cov = {}
    for level in levels:
        lo_q, hi_q = (1 - level) / 2, 1 - (1 - level) / 2
        lo = np.quantile(samples_3d, lo_q, axis=1)
        hi = np.quantile(samples_3d, hi_q, axis=1)
        inside = (lo <= truth) & (truth <= hi)
        cov[level] = inside.mean(axis=0)
    return cov


def trajectory_summary(truth, samples_3d) -> dict:
    """bias / rmse / 95% coverage / 95% width aggregated over a trajectory (W1).

    truth: (N, n_t); samples_3d: (N, S, n_t). Uses the posterior median as the
    point estimate.
    """
    truth = np.asarray(truth)
    samples_3d = np.asarray(samples_3d)
    med = np.median(samples_3d, axis=1)
    q025 = np.quantile(samples_3d, 0.025, axis=1)
    q975 = np.quantile(samples_3d, 0.975, axis=1)
    return dict(
        bias=float((med - truth).mean()),
        rmse=float(np.sqrt(((med - truth) ** 2).mean())),
        cov95=float(((truth >= q025) & (truth <= q975)).mean()),
        width95=float((q975 - q025).mean()),
    )


def point_estimator_metrics(model, D_test: torch.Tensor, theta_test: torch.Tensor) -> dict:
    """RMSE / bias of tau and tau^2 for the TauRegressor."""
    model.eval()
    with torch.no_grad():
        tau_hat = model(D_test).clamp(min=0.0).detach().cpu().numpy()
    tau_true = theta_test[:, 0].cpu().numpy()
    tau2_hat = tau_hat ** 2
    tau2_true = tau_true ** 2
    return dict(
        rmse_tau=float(np.sqrt(((tau_hat - tau_true) ** 2).mean())),
        rmse_tau2=float(np.sqrt(((tau2_hat - tau2_true) ** 2).mean())),
        bias_tau2=float((tau2_hat - tau2_true).mean()),
    )
