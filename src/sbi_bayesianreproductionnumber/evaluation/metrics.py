"""Summary metrics over SBC-style evaluation bundles."""

from __future__ import annotations

import numpy as np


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


def crps_per_day(truth, samples_3d) -> np.ndarray:
    """Sample-based CRPS per case-day (lower is better).

    truth: (N, n_t); samples_3d: (N, S, n_t). Returns (N, n_t).
    CRPS = E|X - y| - 0.5 E|X - X'|, estimated from the S posterior draws using
    the sorted-sample identity E|X - X'| = (2/S^2) Σ_i (2i - S - 1) x_(i).
    A proper scoring rule: it rewards sharpness only when calibration holds, so
    it separates "genuinely sharper" from "just wider" where raw width cannot.
    """
    truth = np.asarray(truth, dtype=float)
    samples = np.asarray(samples_3d, dtype=float)
    _, S, _ = samples.shape
    term1 = np.abs(samples - truth[:, None, :]).mean(axis=1)          # (N, n_t)
    xs = np.sort(samples, axis=1)                                     # ascending over S
    i = np.arange(1, S + 1).reshape(1, S, 1)
    e_pair = (2.0 / (S * S)) * ((2 * i - S - 1) * xs).sum(axis=1)     # E|X - X'|, (N, n_t)
    return term1 - 0.5 * e_pair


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
