"""Evaluation metrics — the single source of truth for the comparison framework.

Two flavours of metric live here:

* **summary metrics** return a flat ``dict[str, float]`` of scalars (they become a row in the
  leaderboard). Optionally they also return a ``per_example`` dict of length-``N`` arrays used
  for the statistical model comparison (paired bootstrap / Wilcoxon).
* **curve metrics** return per-timestep arrays (per-time coverage; SBC ranks) used for figures.

All trajectory metrics take ``truth`` of shape ``(N, n_t)`` and posterior ``samples`` of shape
``(N, S, n_t)`` (S draws per case). ``point_summary`` is the canonical implementation; the older
helpers (``summary``, ``trajectory_summary``, ``evaluate_multi_coverage``) are thin wrappers kept
for backward compatibility with existing scripts/tests.
"""

from __future__ import annotations

import numpy as np


def _pct(level: float) -> int:
    """Nominal level -> integer percent for metric keys (0.95 -> 95)."""
    return int(round(level * 100))


# --------------------------------------------------------------------------- summary metrics


def point_summary(truth, samples, *,
                  levels: tuple[float, ...] = (0.5, 0.8, 0.9, 0.95),
                  point: str = "median",
                  per_example: bool = False):
    """Canonical trajectory summary: rmse / bias / mae + per-level coverage & width.

    truth:   (N, n_t)
    samples: (N, S, n_t)
    Point estimate is the posterior median (``point="mean"`` for the mean). Returns a flat
    dict of scalars; if ``per_example`` also returns a dict of length-N arrays (one value per
    case, averaged over time) for paired statistical comparison.
    """
    truth = np.asarray(truth)
    samples = np.asarray(samples)
    est = np.median(samples, axis=1) if point == "median" else samples.mean(axis=1)
    err = est - truth                                              # (N, n_t)

    out = {
        "rmse": float(np.sqrt((err ** 2).mean())),
        "bias": float(err.mean()),
        "mae": float(np.abs(err).mean()),
    }
    pe: dict[str, np.ndarray] = {}
    if per_example:
        pe["rmse"] = np.sqrt((err ** 2).mean(axis=1))
        pe["bias"] = err.mean(axis=1)
        pe["mae"] = np.abs(err).mean(axis=1)

    for level in levels:
        lo_q = (1 - level) / 2
        hi_q = 1 - lo_q
        lo = np.quantile(samples, lo_q, axis=1)
        hi = np.quantile(samples, hi_q, axis=1)
        inside = (lo <= truth) & (truth <= hi)
        width = hi - lo
        out[f"coverage_{_pct(level)}"] = float(inside.mean())
        out[f"width_{_pct(level)}"] = float(width.mean())
        if per_example:
            pe[f"coverage_{_pct(level)}"] = inside.mean(axis=1)
            pe[f"width_{_pct(level)}"] = width.mean(axis=1)

    return (out, pe) if per_example else out


def window_summary(truth, samples, *,
                   windows: tuple[int, ...] = (7, 14, 21),
                   anchor: int | None = None,
                   levels: tuple[float, ...] = (0.95,)) -> dict:
    """`point_summary` restricted to the last ``w`` steps before ``anchor`` (nowcast windows).

    ``anchor`` is the (exclusive) end index of the region of interest; defaults to ``n_t``
    (the trajectory end). Keys are prefixed ``last{w}_`` e.g. ``last7_rmse``.
    """
    truth = np.asarray(truth)
    samples = np.asarray(samples)
    n_t = truth.shape[-1]
    stop = n_t if anchor is None else int(anchor)
    out: dict[str, float] = {}
    for w in windows:
        sl = slice(max(0, stop - w), stop)
        for k, v in point_summary(truth[:, sl], samples[:, :, sl], levels=levels).items():
            out[f"last{w}_{k}"] = v
    return out


def crossing_lag(L_truth, L_samples, *, observed: slice | None = None,
                 threshold: float = 1.0) -> float | None:
    """Mean lag (in days) between the posterior-median and true first ``R < threshold`` crossing.

    L is log R; the crossing is computed on ``R = exp(L)`` over the ``observed`` slice
    (default: whole trajectory). Positive => the posterior detects the crossing late.
    """
    L_truth = np.asarray(L_truth)
    L_samples = np.asarray(L_samples)
    observed = slice(None) if observed is None else observed
    R_truth = np.exp(L_truth)[:, observed]
    R_med = np.exp(np.median(L_samples, axis=1))[:, observed]
    lags = []
    for truth_row, med_row in zip(R_truth, R_med):
        truth_cross = np.flatnonzero(truth_row < threshold)
        med_cross = np.flatnonzero(med_row < threshold)
        if len(truth_cross) and len(med_cross):
            lags.append(int(med_cross[0]) - int(truth_cross[0]))
    return float(np.mean(lags)) if lags else None


# --------------------------------------------------------------------------- curve metrics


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


def sbc_ranks(truth, samples_3d) -> np.ndarray:
    """Rank of each true value among its posterior draws. (N, n_t), (N, S, n_t) -> (N, n_t)."""
    truth = np.asarray(truth)
    samples_3d = np.asarray(samples_3d)
    ranks = np.empty(truth.shape, dtype=np.int64)
    for i in range(truth.shape[0]):
        ranks[i] = (samples_3d[i] < truth[i][None, :]).sum(axis=0)
    return ranks


def sbc_rank_ks(ranks, n_post: int) -> tuple[float, float]:
    """KS statistic + p-value of aggregated SBC ranks vs Uniform(0, 1)."""
    from scipy.stats import kstest
    agg = np.asarray(ranks).reshape(-1) / n_post
    stat, pvalue = kstest(agg, "uniform")
    return float(stat), float(pvalue)


def trajectory_summary(truth, samples_3d) -> dict:
    """Back-compat: bias / rmse / 95% coverage / 95% width (posterior-median point est).

    Thin wrapper over `point_summary` so all callers share one implementation.
    """
    s = point_summary(truth, samples_3d, levels=(0.95,))
    return dict(bias=s["bias"], rmse=s["rmse"],
                cov95=s["coverage_95"], width95=s["width_95"])


# --------------------------------------------------------------- legacy tau^2-bundle metrics


def summary(out: dict) -> dict:
    """bias / rmse / 95% coverage / 95% width on a tau^2 SBC bundle (see tau_evaluation)."""
    return dict(
        bias=float((out["mean"] - out["true"]).mean()),
        rmse=float(np.sqrt(((out["mean"] - out["true"]) ** 2).mean())),
        cov95=float(((out["true"] >= out["q025"]) & (out["true"] <= out["q975"])).mean()),
        width95=float((out["q975"] - out["q025"]).mean()),
    )


def evaluate_multi_coverage(out: dict,
                            levels: tuple[float, ...] = (0.5, 0.8, 0.9, 0.95)) -> dict:
    """Coverage at multiple nominal levels for a tau^2 bundle (rank-derived for non-95)."""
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


# --------------------------------------------------------------------------- registry

#: Summary metrics callable as ``fn(truth, samples, **kwargs)`` -> dict (+ optional per_example).
#: The runner dispatches on these names; curve metrics are orchestrated directly.
SUMMARY_METRICS = {
    "point_summary": point_summary,
    "window_summary": window_summary,
}

CURVE_METRICS = {
    "per_time_coverage": per_time_coverage,
    "sbc_ranks": sbc_ranks,
}
