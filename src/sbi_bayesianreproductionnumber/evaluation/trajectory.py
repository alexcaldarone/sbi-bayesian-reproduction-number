"""Per-timestep coverage for L-path posteriors."""

from __future__ import annotations

import numpy as np
import torch


def coverage_per_t(samples_per_obs: np.ndarray, L_truth: torch.Tensor,
                   levels: tuple[float, ...] = (0.5, 0.9, 0.95)) -> dict:
    """samples_per_obs: (n_test, n_samples, n_dyn);  L_truth: (n_test, n_dyn)."""
    L_truth_np = L_truth.cpu().numpy() if hasattr(L_truth, "cpu") else np.asarray(L_truth)
    out = {}
    for lev in levels:
        lo = (1 - lev) / 2
        hi = 1 - lo
        q_lo = np.quantile(samples_per_obs, lo, axis=1)
        q_hi = np.quantile(samples_per_obs, hi, axis=1)
        out[lev] = ((L_truth_np >= q_lo) & (L_truth_np <= q_hi)).mean(axis=0)
    return out
