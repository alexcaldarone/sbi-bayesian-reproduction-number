"""Factory functions for SBI priors used in the K&S study.

Paper-faithful:
- log_R0 ~ N(0, 1.5^2) (main.tex 668)
- L_t    ~ N(0, sd^2) per coord — used as the SBI prior on L.
  This is a per-coordinate approximation; the true paper prior on L is a
  multivariate Normal with the random-walk tridiagonal covariance. The
  SBI density estimator learns the correlation structure from data; using
  per-coord Normal keeps sbi compatible without an MVN prior.
- τ²     ~ InverseGamma(concentration, rate). The inverse-gamma is the conjugate
  prior for a Gaussian variance; we estimate the random-walk innovation variance
  τ² (not the std τ). The simulator consumes τ = sqrt(τ²) at the generation boundary.
"""

from __future__ import annotations

import math

import numpy as np
import torch
from sbi.utils import MultipleIndependent
from torch.distributions import (
    Independent,
    InverseGamma,
    MultivariateNormal,
    Normal,
    Uniform,
)

from ..simulator.constants import N_DYN
from ..simulator.latent_process import ou_stationary_cov, prior_mean_curve

# Bounds of the log-Uniform prior on the AR(1) innovation SD sigma. Locked by the
# Phase 0 prior-predictive gate: hi=0.25 keeps the known-good band (0.08-0.15) and the
# real-data target (<=0.20) interior; explosive tail sims are removed by reject-and-
# resample at simulation time (see training.simulate_dataset.is_degenerate).
SIGMA_PRIOR_LO = 0.03
SIGMA_PRIOR_HI = 0.25

# Positive, persistent stationary AR(1) dynamics.  The upper endpoint stays
# below one so every simulated process is stationary; the interval contains the
# fixed value phi=0.95 used by the main experiments comfortably in its interior.
PHI_PRIOR_LO = 0.80
PHI_PRIOR_HI = 0.99


def build_tau2_prior(concentration: float = 3.0, rate: float = 3e-3,
                     device: str = "cpu") -> Independent:
    """InverseGamma prior over the random-walk innovation variance τ².

    InverseGamma(α, β) has mode β/(α+1) and (for α>1) mean β/(α-1). The defaults
    (α=3, β=3e-3 → mode≈7.5e-4, mean≈1.5e-3, i.e. τ≈0.03) place mass on roughly the
    same band as the earlier U(τ²∈[1e-5, 1e-2]); they are weakly-informative and should
    be validated with the prior-predictive check. Wrapped in `Independent(..., 1)` so it
    carries a 1-D event shape and composes inside `MultipleIndependent`.
    """
    return Independent(
        InverseGamma(
            concentration=torch.tensor([concentration], device=device),
            rate=torch.tensor([rate], device=device),
        ),
        1,
    )


def build_sigma_prior(lo: float = SIGMA_PRIOR_LO, hi: float = SIGMA_PRIOR_HI,
                      device: str = "cpu") -> Independent:
    """log-Uniform prior on the AR(1) innovation SD ``sigma``.

    Realized over the network coordinate ``t = log(sigma)``: ``t ~ Uniform(log lo, log hi)``,
    i.e. ``sigma`` is log-Uniform on ``[lo, hi]`` — the scale-free prior for a positive scale
    parameter. Wrapped in ``Independent(..., 1)`` so it carries a 1-D event shape and composes
    inside ``MultipleIndependent`` (used as the last coordinate of the discrete-flow target).
    """
    return Independent(
        Uniform(low=torch.tensor([math.log(lo)], device=device),
                high=torch.tensor([math.log(hi)], device=device)),
        1,
    )


def draw_sigma(n: int, rng: np.random.Generator,
               lo: float = SIGMA_PRIOR_LO, hi: float = SIGMA_PRIOR_HI) -> np.ndarray:
    """Draw ``n`` innovation SDs ``sigma ~ log-Uniform(lo, hi)`` (simulator space).

    Matches :func:`build_sigma_prior`: uniform in ``log sigma``, exponentiated back to
    ``sigma``. Pass a ``np.random.Generator`` so the draw is reproducible with the sim seed.
    """
    return np.exp(rng.uniform(math.log(lo), math.log(hi), size=n))


def build_phi_prior(lo: float = PHI_PRIOR_LO, hi: float = PHI_PRIOR_HI,
                    device: str = "cpu") -> Independent:
    """Uniform prior over the stationary AR(1) persistence ``phi``.

    The target coordinate is phi itself.  Directly using the bounded scalar
    keeps posterior summaries interpretable and lets ``sbi`` enforce the same
    support used by the simulator.
    """
    return Independent(
        Uniform(low=torch.tensor([lo], device=device),
                high=torch.tensor([hi], device=device)),
        1,
    )


def draw_phi(n: int, rng: np.random.Generator,
             lo: float = PHI_PRIOR_LO, hi: float = PHI_PRIOR_HI) -> np.ndarray:
    """Draw ``n`` persistence values ``phi ~ Uniform(lo, hi)``."""
    return rng.uniform(lo, hi, size=n)


def build_logR0_prior(mean: float = 0.0, sd: float = 1.5,
                      device: str = "cpu") -> Independent:
    """1-D Normal prior on log_R0."""
    return Independent(
        Normal(loc=torch.tensor([mean], device=device),
               scale=torch.tensor([sd], device=device)),
        1,
    )


def build_L_prior(sd: float = 1.5, device: str = "cpu",
                  n_dyn: int = N_DYN) -> Independent:
    """Phase 2 prior over the N_DYN-dim L trajectory: per-coord N(0, sd^2)."""
    return Independent(
        Normal(loc=torch.zeros(n_dyn, device=device),
               scale=torch.full((n_dyn,), sd, device=device)),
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


def build_L_tau2_prior(L_sd: float = 1.5,
                       concentration: float = 3.0, rate: float = 3e-3,
                       device: str = "cpu", n_dyn: int = N_DYN) -> MultipleIndependent:
    """Joint prior over (L_{1..N_DYN}, τ²).

    The target of both the joint and the factorized sequence estimators: the full
    log-R path L plus the random-walk innovation variance τ². Event shape N_DYN + 1,
    with the last coordinate τ² ~ InverseGamma (see `build_tau2_prior`).
    """
    prior_L = build_L_prior(sd=L_sd, device=device, n_dyn=n_dyn)
    prior_tau2 = build_tau2_prior(concentration=concentration, rate=rate, device=device)
    return MultipleIndependent([prior_L, prior_tau2], device=device)


def build_L_y_prior_ou(phi: float = 0.9, sigma: float = 0.05,
                       mean_kind: str = "flat", mu=None,
                       n_dyn: int = N_DYN, y_sd: float = 10.0,
                       jitter: float = 1e-6, device: str = "cpu") -> MultipleIndependent:
    """Joint prior over [L, y=log1p(I)] for the OU (L, I) normalizing flow — event 2*N_DYN.

    The L block is the exact stationary OU MVN (``build_L_prior_ou``), matching the simulator so
    SBC/coverage on the L path stay meaningful. The infections I are a deterministic-ish function
    of L (renewal dynamics driven by R=exp(L)), NOT an independent latent, so there is no
    closed-form marginal prior over y. Under single-round NPE the ``prior`` object is used only to
    define the parameter space and for leakage correction at sampling; with full (unbounded)
    support that correction is vacuous and the learned posterior is correct w.r.t. the true joint
    p(L)·p(I|L) — the training pairs are simulated from the true OU process, not drawn from this
    prior. The y block is therefore a broad full-support Normal placeholder (``y_sd`` wide), not a
    claim about the true I marginal.
    """
    prior_L = build_L_prior_ou(phi=phi, sigma=sigma, mean_kind=mean_kind, mu=mu,
                               n_dyn=n_dyn, jitter=jitter, device=device)
    prior_y = Independent(
        Normal(loc=torch.zeros(n_dyn, device=device),
               scale=torch.full((n_dyn,), y_sd, device=device)),
        1,
    )
    return MultipleIndependent([prior_L, prior_y], device=device)


def build_L_y_sigma_prior_ou(phi: float = 0.9, sigma: float = SIGMA_PRIOR_HI,
                             mean_kind: str = "flat", mu=None, n_dyn: int = N_DYN,
                             y_sd: float = 10.0, sigma_lo: float = SIGMA_PRIOR_LO,
                             sigma_hi: float = SIGMA_PRIOR_HI, jitter: float = 1e-6,
                             device: str = "cpu") -> MultipleIndependent:
    """Joint prior over [L, y=log1p(I), log sigma] with the innovation SD inferred — event 2*N_DYN+1.

    Extends ``build_L_y_prior_ou`` with a trailing log-Uniform(``sigma_lo``, ``sigma_hi``)
    coordinate for the AR(1) innovation SD (network coordinate ``log sigma``; see
    ``build_sigma_prior``). The L-block placeholder OU covariance is built at ``sigma=sigma_hi``
    (the widest) so its stationary support contains the most volatile training L paths, i.e.
    single-round-NPE leakage correction never clips a valid high-sigma path.
    """
    prior_L = build_L_prior_ou(phi=phi, sigma=sigma, mean_kind=mean_kind, mu=mu,
                               n_dyn=n_dyn, jitter=jitter, device=device)
    prior_y = Independent(
        Normal(loc=torch.zeros(n_dyn, device=device),
               scale=torch.full((n_dyn,), y_sd, device=device)),
        1,
    )
    prior_sigma = build_sigma_prior(lo=sigma_lo, hi=sigma_hi, device=device)
    return MultipleIndependent([prior_L, prior_y, prior_sigma], device=device)


def build_L_y_ar1_prior_ou(
    phi: float = 0.9,
    sigma: float = 0.05,
    *,
    infer_phi: bool = False,
    infer_sigma: bool = False,
    phi_lo: float = PHI_PRIOR_LO,
    phi_hi: float = PHI_PRIOR_HI,
    sigma_lo: float = SIGMA_PRIOR_LO,
    sigma_hi: float = SIGMA_PRIOR_HI,
    mean_kind: str = "flat",
    mu=None,
    n_dyn: int = N_DYN,
    y_sd: float = 10.0,
    jitter: float = 1e-6,
    device: str = "cpu",
) -> MultipleIndependent:
    """Prior object for ``[L, log1p(I), phi?, log sigma?]``.

    Scalar coordinates are appended in the stable order ``phi`` then
    ``log(sigma)``.  The L block is only a full-support placeholder for
    single-round NPE.  When hyperparameters are inferred it is constructed at
    their upper bounds to avoid an unnecessarily narrow reference covariance;
    the actual joint prior is defined by the simulated training pairs.
    """
    placeholder_phi = phi_hi if infer_phi else phi
    placeholder_sigma = sigma_hi if infer_sigma else sigma
    prior_L = build_L_prior_ou(
        phi=placeholder_phi,
        sigma=placeholder_sigma,
        mean_kind=mean_kind,
        mu=mu,
        n_dyn=n_dyn,
        jitter=jitter,
        device=device,
    )
    parts = [
        prior_L,
        Independent(
            Normal(loc=torch.zeros(n_dyn, device=device),
                   scale=torch.full((n_dyn,), y_sd, device=device)),
            1,
        ),
    ]
    if infer_phi:
        parts.append(build_phi_prior(phi_lo, phi_hi, device))
    if infer_sigma:
        parts.append(build_sigma_prior(sigma_lo, sigma_hi, device))
    return MultipleIndependent(parts, device=device)
