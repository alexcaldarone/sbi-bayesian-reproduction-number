"""Case-day scoring shared by the paper's recovery experiments."""

from __future__ import annotations

import numpy as np
import pandas as pd

ESTIMATORS = ("bayesflow", "transformer", "cfm", "mcmc")
QUANTILES = ["q05", "q50", "q95"]


def central90(samples, *, axis=0):
    """Lower endpoint, median and upper endpoint on the supplied scale."""
    return np.quantile(samples, [0.05, 0.5, 0.95], axis=axis)


def indexed_intervals(frame, target, n_days):
    """Read R quantiles in latent-day order, rejecting missing or duplicate days."""
    rows = frame[frame.target == target].sort_values("index")
    if not np.array_equal(rows["index"], np.arange(n_days)):
        raise ValueError(f"Expected {n_days} unique latent days for {target}")
    return rows[QUANTILES].to_numpy(dtype=float).T


def country_reference(directory, country, n_days=127):
    """Use every completed European fit, including those with diagnostic warnings."""
    if not directory.exists():
        return None
    path = directory / country
    if not (path / "completed.flag").is_file() or not (path / "quantiles_pooled.csv").is_file():
        raise ValueError(f"Incomplete European reference for {country}")
    frame = pd.read_csv(path / "quantiles_pooled.csv", float_precision="round_trip")
    return {k: indexed_intervals(frame, k, n_days) for k in ("R", "I")}


def interval_overlap(lo, hi, ref_lo, ref_hi):
    """Mean of the daily intersection divided by the combined interval span."""
    intersection = np.maximum(0, np.minimum(hi, ref_hi) - np.maximum(lo, ref_lo))
    union = np.maximum(hi, ref_hi) - np.minimum(lo, ref_lo)
    return float(np.mean(intersection / np.maximum(union, 1e-12)))


def crps_per_day(truth, samples_3d) -> np.ndarray:
    """Sample-based CRPS per case-day (lower is better).

    truth: (N, n_t); samples_3d: (N, S, n_t). Returns (N, n_t).
    CRPS = E|X - y| - 0.5 E|X - X'|, estimated from the S posterior draws using
    the sorted-sample identity E|X - X'| = (2/S^2) Σ_i (2i - S - 1) x_(i).
    A proper scoring rule: it rewards sharpness only when calibration holds, so
    it separates "genuinely sharper" from "just wider" where raw width cannot.
    """
    y = np.asarray(truth, dtype=float)
    ordered = np.sort(np.asarray(samples_3d, dtype=float), axis=1)
    n = ordered.shape[1]
    # The archived scores reduced both terms in sorted order.
    distance = np.abs(ordered - y[:, None, :]).mean(axis=1)
    weights = 2 * np.arange(n) + 1 - n
    return distance - weights @ ordered / n**2


def score_days(truth, draws, quantiles=None, *, discrete=False) -> dict[str, np.ndarray]:
    """Score one case. Pass raw counts for discrete=True and score on log1p.

    Quantiles, if supplied, are on the reporting scale from all retained MCMC
    draws. Only ranks and CRPS then use the smaller random sample.
    """
    y = np.atleast_1d(truth).astype(float)
    x = np.asarray(draws, dtype=float).reshape(len(draws), -1)
    if x.shape[1:] != y.shape or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("expected finite aligned truth and samples")
    rank = (x < y).sum(axis=0)
    ties = (x == y).sum(axis=0)
    if discrete:
        if np.any(x < 0) or np.any(y < 0):
            raise ValueError("negative infection count")
        x, y = np.log1p(x), np.log1p(y)
    if quantiles is None:
        quantiles = np.quantile(x, [0.025, 0.05, 0.5, 0.95, 0.975], axis=0)
        tol = 0.0
    else:
        # The R CSV has 15 significant digits. Preserve discrete endpoint ties.
        tol = 1e-14 * np.maximum(1.0, abs(y)) if discrete else 0.0
    lo95, lo, median, hi, hi95 = quantiles
    return {
        "squared_error": (median - y) ** 2,
        "coverage90": (lo <= y + tol) & (y - tol <= hi),
        "coverage95": (lo95 <= y + tol) & (y - tol <= hi95),
        "width90": hi - lo,
        "crps": crps_per_day(y[None], x[None])[0],
        "rank": rank,
        "ties": ties,
    }


SCORE_FIELDS = ("squared_error", "rank", "crps", "coverage90", "coverage95", "width90")
WINDOWS = {"all": slice(None), "preceding": slice(None, -14), "last14": slice(-14, None)}


def rank_ks(histogram, *, midpoint):
    """Two-sided KS distance including both sides of each empirical jump.

    Tables 2 and 8 use midpoint rank cells. The horizon study uses rank / draws.
    """
    hist = np.asarray(histogram)
    if (
        hist.ndim != 1
        or hist.size < 2
        or not np.isfinite(hist).all()
        or (hist < 0).any()
        or hist.sum() <= 0
    ):
        raise ValueError("Invalid rank histogram")
    n = len(hist) - 1
    grid = (np.arange(n + 1) + 0.5) / (n + 1) if midpoint else np.arange(n + 1) / n
    p = hist / hist.sum()
    cdf = p.cumsum()
    return float(max((cdf - grid).max(), (grid - cdf + p).max()))


def pool_scores(rows, n_draws, *, window=slice(None)):
    """Pool case-day scores for Tables 2 and 8 before taking the square root."""
    pooled = {k: np.concatenate([r[k][window] for r in rows]) for k in SCORE_FIELDS}
    ranks = pooled["rank"]
    if n_draws < 1 or not ranks.size or (ranks < 0).any() or (ranks > n_draws).any():
        raise ValueError("Rank outside draw count or empty cohort")
    if any(v.shape != ranks.shape or not np.isfinite(v).all() for v in pooled.values()):
        raise ValueError("Expected finite aligned scores")
    return {
        "rmse": float(np.sqrt(pooled["squared_error"].mean())),
        **{k: float(pooled[k].mean()) for k in ("crps", "coverage90", "coverage95", "width90")},
        "ks_distance": rank_ks(np.bincount(ranks, minlength=n_draws + 1), midpoint=True),
    }


def saved_cases(scores, method, target, n_cases, n_days):
    """Unpack the same case scores produced by score_days from a saved NPZ."""
    x = {key: scores[f"{method}__{target}__{key}"] for key in SCORE_FIELDS}
    if any(v.shape != (n_cases, n_days) for v in x.values()):
        raise ValueError(f"Bad score dimensions for {method} {target}")
    return [{k: v[i] for k, v in x.items()} for i in range(n_cases)]


def interval_summary(sse, covered, days):
    """Tables 3 and 4 count every day, including undefined intervals, in the denominator."""
    if days <= 0 or covered < 0 or covered > days or not np.isfinite(sse) or sse < 0:
        raise ValueError("Invalid interval totals")
    return {"rmse": float(np.sqrt(sse / days)), "coverage90": float(covered / days)}


def interval_scores(truth, q, *, discrete=False) -> dict:
    """Tables 3–4 retain all days. An undefined interval counts as a miss."""
    lo, median, hi = q
    if not np.isfinite(median).all():
        raise ValueError("nonfinite posterior median")
    valid = np.isfinite(lo) & np.isfinite(hi)
    tol = 1e-14 * np.maximum(1.0, abs(truth)) if discrete else 0.0
    covered = valid & (lo <= truth + tol) & (truth - tol <= hi)
    return {
        **interval_summary(np.sum((median - truth) ** 2), covered.sum(), covered.size),
        "invalid_intervals": int((~valid).sum()),
    }
