"""Horizon-aligned, per-length metrics for the variable-length flow-matching study.

The variable-length evaluator must not pool metrics across observation lengths T:
because ``N_DYN = T + K_m - 1``, a short window is proportionally more
prior-dominated left-edge, so pooled numbers drift with T even for a per-day
perfect model. These helpers instead resolve every metric by **horizon from the
right edge** ``h = N_DYN - 1 - day`` (h=0 is the most recent / nowcast day),
which is the confound-free axis and the one that matters for real-time R.
"""

from __future__ import annotations

import numpy as np

from ..simulator.constants import K_m
from .metrics import crps_per_day


def horizon_index(n_dyn: int) -> np.ndarray:
    """Days-from-right-edge for a length-``n_dyn`` latent grid (h=0 is the last day)."""
    return n_dyn - 1 - np.arange(n_dyn)


def per_horizon_metrics(truth, samples_3d, *,
                        levels: tuple[float, ...] = (0.5, 0.8, 0.9, 0.95)) -> dict:
    """Per-day RMSE / width95 / CRPS / coverage(+error) for a fixed-length set.

    truth: (N, n_dyn); samples_3d: (N, S, n_dyn). Because the set is fixed-length,
    day index maps one-to-one to horizon ``h = n_dyn - 1 - day`` (returned so the
    caller can overlay curves from different T on a common horizon axis).
    """
    truth = np.asarray(truth, dtype=float)
    samples = np.asarray(samples_3d, dtype=float)
    n_dyn = truth.shape[1]
    med = np.median(samples, axis=1)
    q025 = np.quantile(samples, 0.025, axis=1)
    q975 = np.quantile(samples, 0.975, axis=1)

    rmse_day = np.sqrt(((med - truth) ** 2).mean(axis=0))
    width95_day = (q975 - q025).mean(axis=0)
    crps_day = crps_per_day(truth, samples).mean(axis=0)

    coverage_day: dict[float, np.ndarray] = {}
    coverage_error_day: dict[float, np.ndarray] = {}
    for level in levels:
        lo_q, hi_q = (1 - level) / 2, 1 - (1 - level) / 2
        lo = np.quantile(samples, lo_q, axis=1)
        hi = np.quantile(samples, hi_q, axis=1)
        emp = ((lo <= truth) & (truth <= hi)).mean(axis=0)
        coverage_day[level] = emp
        coverage_error_day[level] = np.abs(emp - level)
    return {
        "n_dyn": int(n_dyn),
        "horizon": horizon_index(n_dyn),
        "rmse_day": rmse_day,
        "width95_day": width95_day,
        "crps_day": crps_day,
        "coverage_day": coverage_day,
        "coverage_error_day": coverage_error_day,
    }


def right_edge_summary(per_horizon: dict, *, k_m: int = K_m,
                       level: float = 0.9) -> dict:
    """Scalar right-edge (nowcast) summary: mean over horizons h in [0, k_m)."""
    h = per_horizon["horizon"]
    edge = h < k_m
    return {
        "right_edge_horizons": int(edge.sum()),
        "right_edge_rmse": float(per_horizon["rmse_day"][edge].mean()),
        "right_edge_width95": float(per_horizon["width95_day"][edge].mean()),
        "right_edge_crps": float(per_horizon["crps_day"][edge].mean()),
        "right_edge_coverage_error": float(
            per_horizon["coverage_error_day"][level][edge].mean()),
    }
