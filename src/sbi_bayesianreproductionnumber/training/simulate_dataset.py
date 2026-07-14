"""Bulk simulation of training pairs (theta, D) and trajectory pairs (L, D) / (joint, D)."""

from __future__ import annotations

import numpy as np
import torch

from ..simulator.constants import LAM_NUMERIC_CAP, N_DYN
from ..simulator.epidemic import simulate_D, simulate_L_D, simulate_L_I_D

# A simulated (L, I, D) triplet is unusable for training if it is extinct (no detections)
# or explosive (the infection rate hit the numeric cap, so the path stopped following the
# renewal dynamics). Used to reject-and-resample when sigma is drawn per trajectory.
DEGEN_CAP_FRAC = 0.5


def is_degenerate(I, D, cap_frac: float = DEGEN_CAP_FRAC) -> bool:
    """True if the trajectory is extinct (``D.sum()==0``) or explosive (``I`` near the cap)."""
    return (float(D.sum()) == 0.0) or (float(I.max()) >= cap_frac * LAM_NUMERIC_CAP)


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
                         latent: str = "rw", latent_params: dict | None = None,
                         sigmas: np.ndarray | None = None,
                         phis: np.ndarray | None = None,
                         max_resample: int = 20
                         ) -> tuple[torch.Tensor, ...]:
    """For each row of theta_samples (N, 2), return
    (L_stack (N, N_DYN), I_stack (N, N_DYN), D_stack (N, T)) — W1.

    I_stack[i] is the latent infection trajectory I[K_w:], index-aligned with L.
    For stationary priors (latent != "rw") theta rows are unused as drivers — pass a
    dummy (e.g. torch.zeros(N, 2)).

    ``sigmas`` / ``phis`` (N,): if given, override the corresponding AR(1)
    hyperparameter per row. Explosive/extinct draws are rejected and redrawn at
    the same hyperparameters up to ``max_resample`` times. Return order is
    ``(L,I,D[,phi][,sigma])`` so scalar targets have the stable phi-then-sigma
    order used by the estimator.
    """
    np.random.seed(seed)
    torch.manual_seed(seed)
    base_params = dict(latent_params or {})
    L_list, I_list, D_list, phi_list, sig_list = [], [], [], [], []
    for i, theta in enumerate(theta_samples):
        lp = base_params
        if sigmas is not None or phis is not None:
            lp = dict(base_params)
            if phis is not None:
                lp["phi"] = float(phis[i])
            if sigmas is not None:
                lp["sigma"] = float(sigmas[i])
        L, I, D = simulate_L_I_D(theta, lam0_seed,
                                 observation=observation, gamma=gamma,
                                 latent=latent, latent_params=lp)
        if sigmas is not None or phis is not None:
            attempts = 0
            while is_degenerate(I, D) and attempts < max_resample:
                L, I, D = simulate_L_I_D(theta, lam0_seed,
                                         observation=observation, gamma=gamma,
                                         latent=latent, latent_params=lp)
                attempts += 1
            if phis is not None:
                phi_list.append(float(lp["phi"]))
        if sigmas is not None:
            sig_list.append(float(lp["sigma"]))
        L_list.append(L)
        I_list.append(I)
        D_list.append(D)
        if log_every and (i + 1) % log_every == 0:
            print(f"  {i + 1}/{len(theta_samples)}")
    stacks = (torch.stack(L_list).float(), torch.stack(I_list).float(),
              torch.stack(D_list).float())
    extras = []
    if phis is not None:
        extras.append(torch.tensor(phi_list, dtype=torch.float32))
    if sigmas is not None:
        extras.append(torch.tensor(sig_list, dtype=torch.float32))
    if extras:
        return (*stacks, *extras)
    return stacks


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


def stack_joint_L_y_sigma(L: torch.Tensor, I: torch.Tensor, sigma: torch.Tensor,
                          n_dyn: int = N_DYN) -> torch.Tensor:
    """Concatenate (N, N_DYN) L, y=log1p(I), and (N,) log(sigma) -> (N, 2*N_DYN + 1) joint
    target [L, log1p(I), log sigma].

    Extends `stack_joint_L_y` with a trailing scalar coordinate for the AR(1) innovation SD,
    modelled in log space (the network target `t = log sigma`, matching `build_sigma_prior`).
    Recover sigma = exp(last coord) at sampling time.
    """
    assert L.shape[1] == n_dyn and I.shape[1] == n_dyn
    y = torch.log1p(I.clamp(min=0.0))
    log_sigma = torch.log(sigma.clamp(min=1e-30)).view(-1, 1)
    return torch.cat([L, y, log_sigma], dim=1)


def stack_joint_L_y_ar1(
    L: torch.Tensor,
    I: torch.Tensor,
    *,
    phi: torch.Tensor | None = None,
    sigma: torch.Tensor | None = None,
    n_dyn: int = N_DYN,
) -> torch.Tensor:
    """Pack ``[L, log1p(I), phi?, log(sigma)?]`` for joint NPE.

    The optional scalar order is always phi followed by log-sigma.
    """
    blocks = [stack_joint_L_y(L, I, n_dyn=n_dyn)]
    if phi is not None:
        blocks.append(phi.view(-1, 1))
    if sigma is not None:
        blocks.append(torch.log(sigma.clamp(min=1e-30)).view(-1, 1))
    return torch.cat(blocks, dim=1)
