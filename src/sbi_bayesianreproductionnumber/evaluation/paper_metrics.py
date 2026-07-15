"""Metrics shared by the final paper experiments.

All uncertainty summaries use the central 90% interval (5%, 50%, 95%) so neural and
MCMC posteriors are compared under an identical quantile contract.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import wasserstein_distance


QUANTILES = (0.05, 0.5, 0.95)


def marginal_crps(truth: np.ndarray, samples: np.ndarray) -> np.ndarray:
    """Sample CRPS for ``truth (N,T)`` and ``samples (N,S,T)``."""
    truth = np.asarray(truth, dtype=float)
    samples = np.asarray(samples, dtype=float)
    n_samples = samples.shape[1]
    first = np.abs(samples - truth[:, None, :]).mean(axis=1)
    ordered = np.sort(samples, axis=1)
    weights = (2 * np.arange(1, n_samples + 1) - n_samples - 1).reshape(1, -1, 1)
    pairwise = 2 * (weights * ordered).sum(axis=1) / n_samples**2
    return first - 0.5 * pairwise


def trajectory_metrics(truth: np.ndarray, samples: np.ndarray) -> dict[str, float]:
    """Accuracy, calibration, and sharpness using a posterior-median point estimate."""
    truth = np.asarray(truth, dtype=float)
    samples = np.asarray(samples, dtype=float)
    q05, median, q95 = np.quantile(samples, QUANTILES, axis=1)
    error = median - truth
    return {
        "rmse": float(np.sqrt(np.mean(error**2))),
        "mae": float(np.mean(np.abs(error))),
        "bias": float(np.mean(error)),
        "coverage90": float(np.mean((q05 <= truth) & (truth <= q95))),
        "width90": float(np.mean(q95 - q05)),
        "crps": float(np.mean(marginal_crps(truth, samples))),
    }


def posterior_agreement(samples: np.ndarray, reference: np.ndarray) -> dict[str, float]:
    """Pointwise agreement of one posterior with an MCMC reference posterior."""
    samples = np.asarray(samples, dtype=float)
    reference = np.asarray(reference, dtype=float)
    if samples.ndim != 3 or reference.ndim != 3 or samples.shape[0::2] != reference.shape[0::2]:
        raise ValueError("samples and reference must have shape (N,S,T) with matching N and T")
    med = np.median(samples, axis=1)
    ref_med = np.median(reference, axis=1)
    lo, hi = np.quantile(samples, [0.05, 0.95], axis=1)
    ref_lo, ref_hi = np.quantile(reference, [0.05, 0.95], axis=1)
    intersection = np.maximum(0.0, np.minimum(hi, ref_hi) - np.maximum(lo, ref_lo))
    union = np.maximum(hi, ref_hi) - np.minimum(lo, ref_lo)
    distances = [
        wasserstein_distance(samples[n, :, t], reference[n, :, t])
        for n in range(samples.shape[0]) for t in range(samples.shape[2])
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
    """Sliced Wasserstein distance between two joint trajectory posteriors.

    Inputs are ``(S,D)`` draws for one dataset. Dimensions are standardized using the
    pooled draws before random projection so L and log-infection blocks are comparable.
    """
    samples = np.asarray(samples, dtype=float)
    reference = np.asarray(reference, dtype=float)
    pooled = np.vstack([samples, reference])
    scale = pooled.std(axis=0)
    scale[scale < 1e-8] = 1.0
    centered_a = (samples - pooled.mean(axis=0)) / scale
    centered_b = (reference - pooled.mean(axis=0)) / scale
    rng = np.random.default_rng(seed)
    directions = rng.normal(size=(n_projections, samples.shape[1]))
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    values = [
        wasserstein_distance(centered_a @ direction, centered_b @ direction)
        for direction in directions
    ]
    return float(np.mean(values))


__all__ = [
    "QUANTILES",
    "marginal_crps",
    "posterior_agreement",
    "sliced_wasserstein",
    "trajectory_metrics",
]
