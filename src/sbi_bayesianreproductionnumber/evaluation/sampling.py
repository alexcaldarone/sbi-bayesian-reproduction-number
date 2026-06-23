"""Posterior sampling helpers for the joint (L, τ²) sequence posterior.

The joint target is [L_0..L_{N_DYN-1}, τ²]; τ² lives in the last column and is already a
variance (no squaring). These helpers split a raw sbi posterior over that target; the
`JointSequenceEstimator.posterior` is exactly such an object.
"""

from __future__ import annotations

import numpy as np
import torch

from ..simulator.constants import N_DYN


def sample_post_tau2(posterior, D_obs: torch.Tensor, n: int) -> np.ndarray:
    """Sample the joint (L, τ²) posterior; return the τ² marginal (n,)."""
    s = posterior.sample((n,), x=D_obs)
    if s.is_cuda:
        s = s.cpu()
    return s[:, N_DYN].clamp(min=0.0).numpy()


def sample_post_full(posterior, D_obs: torch.Tensor,
                     n: int) -> tuple[np.ndarray, np.ndarray]:
    """Sample the joint (L, τ²) posterior; return (τ² (n,), L (n, N_DYN))."""
    s = posterior.sample((n,), x=D_obs)
    if s.is_cuda:
        s = s.cpu()
    s = s.numpy()
    return s[:, N_DYN].clip(min=0.0), s[:, :N_DYN]
