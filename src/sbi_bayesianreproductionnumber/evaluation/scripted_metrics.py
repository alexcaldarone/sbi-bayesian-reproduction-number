"""Metrics for the scripted-R intervention / spike stress-tests.

These operate purely on posterior samples + the (deterministic) scripted truth,
so they are model-blind: the discrete normalizing flow and the flow-matching
posterior share them. All functions take arrays already in the space of interest
(usually R = exp(L)); the caller chooses R vs log1p(I).

Convention: ``change_day`` / ``start_day`` are in *observed-day* coordinates
(0..T-1); ``change_idx`` is in *latent-grid* coordinates (day + K_m - 1).
"""

from __future__ import annotations

import numpy as np


def detection_lag(truth_obs, med_obs, *, change_day: int, direction: str,
                  level_frac: float = 0.5) -> dict:
    """Lag (days) until the posterior median crosses a fraction of the true jump.

    truth_obs: (T,) deterministic true curve over observed days.
    med_obs:   (N, T) or (T,) per-replicate posterior-median curve over observed days.
    direction: "down" (crossing below the threshold) or "up" (above).
    level_frac: fraction of the pre->post jump that counts as "detected"
        (0.5 = halfway, 0.9 = nearly complete).

    Threshold is derived from the true pre/post levels. Returns mean/median lag
    over replicates that ever detect, plus the fraction that do.
    """
    truth_obs = np.asarray(truth_obs, dtype=float)
    med_obs = np.asarray(med_obs, dtype=float)
    if med_obs.ndim == 1:
        med_obs = med_obs[None, :]
    r_pre = float(truth_obs[max(change_day - 1, 0)])
    # Post level = the extreme reached after the change, so a *ramped* drop is scored
    # against its final level (not the barely-moved value at the change day). For a flat
    # scripted step this is identical to the value at change_day.
    post = truth_obs[change_day:]
    if direction == "down":
        r_post = float(post.min()) if post.size else r_pre
        threshold = r_pre - level_frac * (r_pre - r_post)
        crossed = med_obs <= threshold
    elif direction == "up":
        r_post = float(post.max()) if post.size else r_pre
        threshold = r_pre + level_frac * (r_post - r_pre)
        crossed = med_obs >= threshold
    else:
        raise ValueError(f"direction must be 'up' or 'down', got {direction!r}")

    lags = []
    for row in crossed:
        hit = np.flatnonzero(row[change_day:])
        if hit.size:
            lags.append(int(hit[0]))
    n = med_obs.shape[0]
    return {
        "direction": direction,
        "level_frac": level_frac,
        "threshold": float(threshold),
        "r_pre": r_pre,
        "r_post": r_post,
        "mean_lag_days": float(np.mean(lags)) if lags else None,
        "median_lag_days": float(np.median(lags)) if lags else None,
        "detect_fraction": float(len(lags) / n) if n else 0.0,
        "n": int(n),
    }


def break_window_metrics(truth, samples_3d, *, change_idx: int,
                         window: int = 21, baseline_gap: int = 30,
                         level: float = 0.95) -> dict:
    """Break-aligned signed-bias and width profiles around a change point.

    truth: (N, n_t) or (n_t,); samples_3d: (N, S, n_t) (latent-grid coordinates).
    Returns the profiles vs offset = day - change_idx on +/- ``window`` days,
    plus summaries: peak signed bias, post-break bias integral (H1), and the
    width-inflation ratio width_at_break / far-from-break baseline (H2).
    """
    truth = np.asarray(truth, dtype=float)
    samples = np.asarray(samples_3d, dtype=float)
    if truth.ndim == 1:
        truth = np.broadcast_to(truth, (samples.shape[0], truth.shape[0]))
    n_t = truth.shape[1]

    med = np.median(samples, axis=1)                                  # (N, n_t)
    if not 0 < level < 1:
        raise ValueError("level must lie in (0, 1)")
    tail = (1 - level) / 2
    lo = np.quantile(samples, tail, axis=1)
    hi = np.quantile(samples, 1 - tail, axis=1)
    width = (hi - lo).mean(axis=0)                                    # (n_t,)
    signed_bias = (med - truth).mean(axis=0)                         # (n_t,)

    lo_i = max(change_idx - window, 0)
    hi_i = min(change_idx + window + 1, n_t)
    offsets = np.arange(lo_i, hi_i) - change_idx

    far = np.abs(np.arange(n_t) - change_idx) >= baseline_gap
    width_baseline = float(width[far].mean()) if far.any() else float("nan")
    width_at_break = float(width[change_idx])

    post_hi = min(change_idx + 15, n_t)                               # [change, change+14]
    bias_integral_post14 = float(signed_bias[change_idx:post_hi].sum())
    bias_win = signed_bias[lo_i:hi_i]
    peak_signed_bias = float(bias_win[np.argmax(np.abs(bias_win))]) if bias_win.size else float("nan")

    inflation = (width_at_break / width_baseline
                 if width_baseline and np.isfinite(width_baseline) else None)
    return {
        "change_idx": int(change_idx),
        "offsets": offsets.tolist(),
        "signed_bias_profile": bias_win.tolist(),
        "width_profile": width[lo_i:hi_i].tolist(),
        "width_baseline": width_baseline,
        "width_at_break": width_at_break,
        "width_inflation_ratio": inflation,
        "peak_signed_bias": peak_signed_bias,
        "bias_integral_post14": bias_integral_post14,
    }


def peak_attenuation(truth, samples_3d) -> dict:
    """How much a transient peak (pulse) is flattened by the posterior.

    truth: (N, n_t) or (n_t,); samples_3d: (N, S, n_t). Attenuation =
    1 - est_peak / true_peak, where est_peak is the mean over replicates of each
    replicate's peak posterior median. >0 means the pulse is under-estimated.
    """
    truth = np.asarray(truth, dtype=float)
    samples = np.asarray(samples_3d, dtype=float)
    if truth.ndim == 1:
        truth = np.broadcast_to(truth, (samples.shape[0], truth.shape[0]))
    med = np.median(samples, axis=1)
    true_peak = float(truth.max())
    est_peak = float(med.max(axis=1).mean())
    return {
        "true_peak": true_peak,
        "est_peak": est_peak,
        "peak_attenuation": float(1.0 - est_peak / true_peak) if true_peak else None,
    }
