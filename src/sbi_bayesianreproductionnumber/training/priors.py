"""Factory functions for SBI priors used in the K&S study.

Paper-faithful:
- log_R0 ~ N(0, 1.5^2) (main.tex 668)
- L_t    ~ N(0, sd^2) per coord — used as the SBI prior on L (Phase 2/3).
  This is a per-coordinate approximation; the true paper prior on L is a
  multivariate Normal with the random-walk tridiagonal covariance. The
  SBI density estimator learns the correlation structure from data; using
  per-coord Normal keeps sbi compatible without an MVN prior.
- τ      ~ U(sqrt(low_tau2), sqrt(high_tau2))  — kept as in earlier revisions.
"""

from __future__ import annotations

import math

import torch
from sbi.utils import BoxUniform, MultipleIndependent
from torch.distributions import Independent, MultivariateNormal, Normal

from ..simulator.constants import N_DYN
from ..simulator.latent_process import ou_stationary_cov, prior_mean_curve


def build_joint_prior(low_tau2: float = 1e-5, high_tau2: float = 1e-2,
                      log_R0_mean: float = 0.0, log_R0_sd: float = 1.5,
                      device: str = "cpu") -> MultipleIndependent:
    """Phase 1 prior on (τ, log_R0)."""
    prior_tau = BoxUniform(
        low=torch.tensor([math.sqrt(low_tau2)]),
        high=torch.tensor([math.sqrt(high_tau2)]),
        device=device,
    )
    prior_log_R0 = Independent(
        Normal(loc=torch.tensor([log_R0_mean], device=device),
               scale=torch.tensor([log_R0_sd], device=device)),
        1,
    )
    return MultipleIndependent([prior_tau, prior_log_R0])


def build_logR0_prior(mean: float = 0.0, sd: float = 1.5,
                      device: str = "cpu") -> Independent:
    """1-D Normal prior on log_R0."""
    return Independent(
        Normal(loc=torch.tensor([mean], device=device),
               scale=torch.tensor([sd], device=device)),
        1,
    )


def build_L_prior(sd: float = 1.5, device: str = "cpu") -> Independent:
    """Phase 2 prior over the N_DYN-dim L trajectory: per-coord N(0, sd^2)."""
    return Independent(
        Normal(loc=torch.zeros(N_DYN, device=device),
               scale=torch.full((N_DYN,), sd, device=device)),
        1,
    )


def build_L_prior_ou(phi: float = 0.9, sigma: float = 0.05,
                     mean_kind: str = "flat", mu=None,
                     n_dyn: int = N_DYN, jitter: float = 1e-6,
                     device: str = "cpu") -> MultivariateNormal:
    """Stationary AR(1)/OU prior over the N_DYN-dim L trajectory (exact MVN).

    Covariance ``C_ij = sigma^2/(1-phi^2) * phi^{|i-j|}`` (see
    ``simulator.latent_process.ou_stationary_cov``) — the exact stationary covariance of
    the data-generating process used by ``simulate_*(latent="ou", ...)``. Unlike the
    per-coordinate ``build_L_prior``, this matches the simulator, so SBC/coverage on the
    L path are meaningful. ``mean_kind`` selects the prior mean curve ("flat" -> mu=0,
    "smooth" -> generic non-data hump); pass an explicit ``mu`` vector to override.
    """
    cov = ou_stationary_cov(n_dyn, phi, sigma)
    mu_vec = prior_mean_curve(mean_kind, n_dyn) if mu is None else mu
    cov_t = torch.as_tensor(cov, dtype=torch.float32, device=device)
    cov_t = cov_t + jitter * torch.eye(n_dyn, dtype=torch.float32, device=device)
    mu_t = torch.as_tensor(mu_vec, dtype=torch.float32, device=device)
    return MultivariateNormal(loc=mu_t, covariance_matrix=cov_t)


def build_L_tau_prior(L_sd: float = 1.5,
                      low_tau: float = 0.005, high_tau: float = 1.0,
                      device: str = "cpu") -> MultipleIndependent:
    """Phase 3 prior over (L_{1..N_DYN}, τ)."""
    prior_L = build_L_prior(sd=L_sd, device=device)
    prior_tau = BoxUniform(
        low=torch.tensor([low_tau]),
        high=torch.tensor([high_tau]),
        device=device,
    )
    return MultipleIndependent([prior_L, prior_tau])
