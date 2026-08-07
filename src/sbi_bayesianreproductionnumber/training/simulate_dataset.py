"""Bulk simulation of training pairs (theta, D) and trajectory pairs (L, D) / (joint, D)."""

from __future__ import annotations

import numpy as np
import torch

from ..simulator.constants import LAM_NUMERIC_CAP, N_DYN
from ..simulator.epidemic import simulate_D, simulate_L_D, simulate_L_I_D


def is_degenerate(I, D, cap_fraction: float = 0.5) -> bool:
    """Return whether a simulated epidemic is extinct or numerically capped."""
    return float(D.sum()) == 0.0 or float(I.max()) >= cap_fraction * LAM_NUMERIC_CAP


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


def simulate_L_I_D_batch(theta_samples: torch.Tensor, lam0_seed: float,
                         observation: str = "poisson", gamma: float | None = None,
                         seed: int = 0, log_every: int = 5_000,
                         latent: str = "rw", latent_params: dict | None = None
                         ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """For each row of theta_samples (N, 2), return
    (L_stack (N, N_DYN), I_stack (N, N_DYN), D_stack (N, T)) — W1.

    I_stack[i] is the latent infection trajectory I[K_w:], index-aligned with L.
    For stationary priors (latent != "rw") theta rows are unused as drivers — pass a
    dummy (e.g. torch.zeros(N, 2)).
    """
    np.random.seed(seed)
    torch.manual_seed(seed)
    L_list, I_list, D_list = [], [], []
    for i, theta in enumerate(theta_samples):
        L, I, D = simulate_L_I_D(theta, lam0_seed,
                                 observation=observation, gamma=gamma,
                                 latent=latent, latent_params=latent_params)
        L_list.append(L)
        I_list.append(I)
        D_list.append(D)
        if log_every and (i + 1) % log_every == 0:
            print(f"  {i + 1}/{len(theta_samples)}")
    return (torch.stack(L_list).float(), torch.stack(I_list).float(),
            torch.stack(D_list).float())


def stack_joint_L_tau2(L: torch.Tensor, tau2: torch.Tensor,
                       n_dyn: int = N_DYN) -> torch.Tensor:
    """Concatenate (N, N_DYN) L with (N,) τ² -> (N, N_DYN + 1) joint target [L, τ²]."""
    assert L.shape[1] == n_dyn
    return torch.cat([L, tau2.view(-1, 1)], dim=1)


def stack_joint_L_y(L: torch.Tensor, I: torch.Tensor,
                    n_dyn: int = N_DYN) -> torch.Tensor:
    """Concatenate (N, N_DYN) L with y = log1p(I) -> (N, 2*N_DYN) joint target [L, log1p(I)].

    The infection block is modelled in y = log1p(I) space (counts are large and over-dispersed),
    matching the autoregressive `LIFlow`; recover I = expm1(y) at sampling time. L and I are
    index-aligned on the N_DYN grid (I is the dynamic block I[K_w:]; see `simulate_L_I_D`).
    """
    assert L.shape[1] == n_dyn and I.shape[1] == n_dyn
    y = torch.log1p(I.clamp(min=0.0))
    return torch.cat([L, y], dim=1)
