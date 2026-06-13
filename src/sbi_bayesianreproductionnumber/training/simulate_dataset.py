"""Bulk simulation of training pairs (theta, D) and trajectory pairs (L, D) / (joint, D)."""

from __future__ import annotations

import numpy as np
import torch

from ..simulator.constants import N_DYN
from ..simulator.epidemic import simulate_D, simulate_L_D


def simulate_theta_D(theta_samples: torch.Tensor, lam0_seed: float,
                     observation: str = "poisson", gamma: float | None = None,
                     seed: int = 0, log_every: int = 5_000,
                     latent: str = "rw", latent_params: dict | None = None) -> torch.Tensor:
    """For each row of theta_samples (N, 2), simulate D and stack to (N, T)."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    out = []
    for i, theta in enumerate(theta_samples):
        out.append(simulate_D(theta, lam0_seed,
                              observation=observation, gamma=gamma,
                              latent=latent, latent_params=latent_params))
        if log_every and (i + 1) % log_every == 0:
            print(f"  {i + 1}/{len(theta_samples)}")
    return torch.stack(out).float()


def simulate_L_D_batch(theta_samples: torch.Tensor, lam0_seed: float,
                       observation: str = "poisson", gamma: float | None = None,
                       seed: int = 0, log_every: int = 5_000,
                       latent: str = "rw", latent_params: dict | None = None
                       ) -> tuple[torch.Tensor, torch.Tensor]:
    """For each row of theta_samples (N, 2), return (L_stack (N, N_DYN), D_stack (N, T)).

    For stationary priors (latent != "rw") theta rows are unused as drivers — pass a
    dummy (e.g. torch.zeros(N, 2)); each L is drawn from the latent process and recorded.
    """
    np.random.seed(seed)
    torch.manual_seed(seed)
    L_list, D_list = [], []
    for i, theta in enumerate(theta_samples):
        L, D = simulate_L_D(theta, lam0_seed,
                            observation=observation, gamma=gamma,
                            latent=latent, latent_params=latent_params)
        L_list.append(L)
        D_list.append(D)
        if log_every and (i + 1) % log_every == 0:
            print(f"  {i + 1}/{len(theta_samples)}")
    return torch.stack(L_list).float(), torch.stack(D_list).float()


def stack_joint_L_tau(L: torch.Tensor, tau: torch.Tensor) -> torch.Tensor:
    """Concatenate (N, N_DYN) L with (N,) tau -> (N, N_DYN + 1) joint theta."""
    assert L.shape[1] == N_DYN
    return torch.cat([L, tau.view(-1, 1)], dim=1)
