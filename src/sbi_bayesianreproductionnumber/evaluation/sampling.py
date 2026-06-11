"""Posterior sampling helpers for joint (tau, log_R0) inference."""

from __future__ import annotations

import numpy as np
import torch


def sample_post_tau2(posterior, D_obs: torch.Tensor, n: int) -> np.ndarray:
    """Sample joint posterior and return marginal tau^2."""
    s = posterior.sample((n,), x=D_obs)
    if s.is_cuda:
        s = s.cpu()
    return (s[:, 0] ** 2).numpy()


def sample_post_full(posterior, D_obs: torch.Tensor, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Sample joint posterior and return (tau^2, log_R0) arrays."""
    s = posterior.sample((n,), x=D_obs)
    if s.is_cuda:
        s = s.cpu()
    s = s.numpy()
    return s[:, 0] ** 2, s[:, 1]
