"""Canonical metrics for every supported paper experiment.

Paper summaries use posterior medians, sample CRPS and central 90% intervals.
The interval level remains explicit for diagnostics outside the paper.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import kstest, wasserstein_distance


PAPER_INTERVAL_LEVEL = 0.90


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


def central_interval(samples: np.ndarray, level: float = PAPER_INTERVAL_LEVEL) -> tuple[np.ndarray, np.ndarray]:
    """Return the lower and upper central credible interval along draw axis 1."""
    if not 0 < level < 1:
        raise ValueError("level must lie in (0, 1)")
    tail = (1.0 - level) / 2.0
    lower, upper = np.quantile(np.asarray(samples, dtype=float), [tail, 1.0 - tail], axis=1)
    return lower, upper


def trajectory_metrics(
    truth: np.ndarray,
    samples: np.ndarray,
    *,
    interval_level: float = PAPER_INTERVAL_LEVEL,
) -> dict[str, float]:
    """Accuracy, calibration and sharpness for trajectory posterior draws."""
    truth = np.asarray(truth, dtype=float)
    samples = np.asarray(samples, dtype=float)
    if truth.ndim != 2 or samples.ndim != 3 or samples.shape[0::2] != truth.shape:
        raise ValueError("truth must be (case, day) and samples (case, draw, day)")
    lower, upper = central_interval(samples, interval_level)
    median = np.median(samples, axis=1)
    error = median - truth
    normalized_ranks = np.mean(samples < truth[:, None, :], axis=1).ravel()
    rank_ks = kstest(normalized_ranks, "uniform")
    suffix = int(round(100 * interval_level))
    return {
        "rmse": float(np.sqrt(np.mean(error**2))),
        "mae": float(np.mean(np.abs(error))),
        "bias": float(np.mean(error)),
        f"coverage{suffix}": float(np.mean((lower <= truth) & (truth <= upper))),
        f"width{suffix}": float(np.mean(upper - lower)),
        "crps": float(np.mean(crps_per_day(truth, samples))),
        "rank_ks": float(rank_ks.statistic),
        "rank_ks_pvalue": float(rank_ks.pvalue),
    }


def posterior_agreement(samples: np.ndarray, reference: np.ndarray) -> dict[str, float]:
    """Pointwise agreement with a matched reference posterior."""
    samples = np.asarray(samples, dtype=float)
    reference = np.asarray(reference, dtype=float)
    if samples.ndim != 3 or reference.ndim != 3 or samples.shape[0::2] != reference.shape[0::2]:
        raise ValueError("samples and reference must have matching case and day axes")
    med = np.median(samples, axis=1)
    ref_med = np.median(reference, axis=1)
    lo, hi = central_interval(samples)
    ref_lo, ref_hi = central_interval(reference)
    intersection = np.maximum(0.0, np.minimum(hi, ref_hi) - np.maximum(lo, ref_lo))
    union = np.maximum(hi, ref_hi) - np.minimum(lo, ref_lo)
    distances = [
        wasserstein_distance(samples[n, :, t], reference[n, :, t])
        for n in range(samples.shape[0])
        for t in range(samples.shape[2])
    ]
    return {
        "median_rmse": float(np.sqrt(np.mean((med - ref_med) ** 2))),
        "wasserstein1": float(np.mean(distances)),
        "interval_overlap90": float(np.mean(intersection / np.maximum(union, 1e-12))),
        "reference_median_in_band90": float(np.mean((lo <= ref_med) & (ref_med <= hi))),
    }


def sliced_wasserstein(
    samples: np.ndarray,
    reference: np.ndarray,
    *,
    n_projections: int = 128,
    seed: int = 0,
) -> float:
    """Sliced Wasserstein distance between two joint posterior sample matrices."""
    samples = np.asarray(samples, dtype=float)
    reference = np.asarray(reference, dtype=float)
    if samples.ndim != 2 or reference.ndim != 2 or samples.shape[1] != reference.shape[1]:
        raise ValueError("samples and reference must be (draw, dimension)")
    pooled = np.vstack([samples, reference])
    scale = pooled.std(axis=0)
    scale[scale < 1e-8] = 1.0
    centered_a = (samples - pooled.mean(axis=0)) / scale
    centered_b = (reference - pooled.mean(axis=0)) / scale
    rng = np.random.default_rng(seed)
    directions = rng.normal(size=(n_projections, samples.shape[1]))
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    return float(np.mean([
        wasserstein_distance(centered_a @ direction, centered_b @ direction)
        for direction in directions
    ]))


def detection_lag(
    truth: np.ndarray,
    posterior_median: np.ndarray,
    *,
    change_day: int,
    direction: str,
    level_frac: float = 0.5,
) -> dict[str, float | int | None | str]:
    """Days until the posterior median crosses a fraction of a true intervention."""
    truth = np.asarray(truth, dtype=float)
    med = np.asarray(posterior_median, dtype=float)
    if med.ndim == 1:
        med = med[None, :]
    before = float(truth[max(change_day - 1, 0)])
    after = truth[change_day:]
    if direction == "down":
        target = float(after.min())
        threshold = before - level_frac * (before - target)
        crossed = med <= threshold
    elif direction == "up":
        target = float(after.max())
        threshold = before + level_frac * (target - before)
        crossed = med >= threshold
    else:
        raise ValueError("direction must be 'up' or 'down'")
    lags = [int(hit[0]) for row in crossed if (hit := np.flatnonzero(row[change_day:])).size]
    return {
        "direction": direction,
        "threshold": float(threshold),
        "mean_lag_days": float(np.mean(lags)) if lags else None,
        "median_lag_days": float(np.median(lags)) if lags else None,
        "detect_fraction": float(len(lags) / len(med)) if len(med) else 0.0,
        "n": int(len(med)),
    }


def break_window_metrics(
    truth: np.ndarray,
    samples: np.ndarray,
    *,
    change_idx: int,
    window: int = 21,
    baseline_gap: int = 30,
    interval_level: float = PAPER_INTERVAL_LEVEL,
) -> dict[str, object]:
    """Bias and interval-width diagnostics aligned around an intervention."""
    samples = np.asarray(samples, dtype=float)
    truth = np.asarray(truth, dtype=float)
    if truth.ndim == 1:
        truth = np.broadcast_to(truth, (samples.shape[0], truth.size))
    median = np.median(samples, axis=1)
    lower, upper = central_interval(samples, interval_level)
    width = (upper - lower).mean(axis=0)
    bias = (median - truth).mean(axis=0)
    lo = max(0, change_idx - window)
    hi = min(truth.shape[1], change_idx + window + 1)
    far = np.abs(np.arange(truth.shape[1]) - change_idx) >= baseline_gap
    baseline = float(width[far].mean()) if far.any() else float("nan")
    at_break = float(width[change_idx])
    profile = bias[lo:hi]
    return {
        "change_idx": int(change_idx),
        "offsets": (np.arange(lo, hi) - change_idx).tolist(),
        "signed_bias_profile": profile.tolist(),
        "width_profile": width[lo:hi].tolist(),
        "width_baseline": baseline,
        "width_at_break": at_break,
        "width_inflation_ratio": at_break / baseline if baseline and np.isfinite(baseline) else None,
        "peak_signed_bias": float(profile[np.argmax(np.abs(profile))]),
        "bias_integral_post14": float(bias[change_idx:min(change_idx + 15, len(bias))].sum()),
    }


def peak_attenuation(truth: np.ndarray, samples: np.ndarray) -> dict[str, float | None]:
    """Measure how much a transient peak is flattened by posterior medians."""
    samples = np.asarray(samples, dtype=float)
    truth = np.asarray(truth, dtype=float)
    if truth.ndim == 1:
        truth = np.broadcast_to(truth, (samples.shape[0], truth.size))
    true_peak = float(truth.max())
    estimated_peak = float(np.median(samples, axis=1).max(axis=1).mean())
    return {
        "true_peak": true_peak,
        "estimated_peak": estimated_peak,
        "peak_attenuation": 1.0 - estimated_peak / true_peak if true_peak else None,
    }


def horizon_index(n_dyn: int) -> np.ndarray:
    """Days from the right edge, with zero denoting the most recent latent day."""
    return n_dyn - 1 - np.arange(n_dyn)


def per_horizon_metrics(
    truth: np.ndarray,
    samples: np.ndarray,
    *,
    levels: tuple[float, ...] = (0.5, 0.8, 0.9, 0.95),
    interval_level: float = PAPER_INTERVAL_LEVEL,
) -> dict[str, object]:
    """Per-day accuracy and calibration indexed by distance from the right edge."""
    truth = np.asarray(truth, dtype=float)
    samples = np.asarray(samples, dtype=float)
    median = np.median(samples, axis=1)
    paper_lower, paper_upper = central_interval(samples, interval_level)
    coverage: dict[float, np.ndarray] = {}
    coverage_error: dict[float, np.ndarray] = {}
    for level in levels:
        lower, upper = central_interval(samples, level)
        empirical = ((lower <= truth) & (truth <= upper)).mean(axis=0)
        coverage[level] = empirical
        coverage_error[level] = np.abs(empirical - level)
    return {
        "n_dyn": int(truth.shape[1]),
        "horizon": horizon_index(truth.shape[1]),
        "rmse_day": np.sqrt(((median - truth) ** 2).mean(axis=0)),
        f"width{int(round(100 * interval_level))}_day": (
            paper_upper - paper_lower
        ).mean(axis=0),
        "crps_day": crps_per_day(truth, samples).mean(axis=0),
        "coverage_day": coverage,
        "coverage_error_day": coverage_error,
    }


def right_edge_summary(per_horizon: dict[str, object], *, k_m: int = 28, level: float = 0.9) -> dict[str, float | int]:
    """Aggregate horizon metrics over the prior-dominated right edge."""
    horizon = np.asarray(per_horizon["horizon"])
    edge = horizon < k_m
    return {
        "right_edge_horizons": int(edge.sum()),
        "right_edge_rmse": float(np.asarray(per_horizon["rmse_day"])[edge].mean()),
        "right_edge_width90": float(np.asarray(per_horizon["width90_day"])[edge].mean()),
        "right_edge_crps": float(np.asarray(per_horizon["crps_day"])[edge].mean()),
        "right_edge_coverage_error": float(
            np.asarray(per_horizon["coverage_error_day"][level])[edge].mean()  # type: ignore[index]
        ),
    }


marginal_crps = crps_per_day
