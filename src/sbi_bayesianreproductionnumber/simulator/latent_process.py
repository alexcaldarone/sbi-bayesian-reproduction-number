"""Latent log-reproduction-number processes for the epidemic simulator.

The paper-faithful prior is a Gaussian *random walk* on ``L_t = log R_t`` (process
``"rw"``). That prior is non-stationary: the integrated path has
``Var(sum_s L_s) ~ tau^2 T^3 / 3`` (super-diffusive), so prior-predictive epidemics
almost surely explode or go extinct (branching dichotomy). See
``.claude/notes/degeneration-proof.md`` for the full argument.

This module adds a **stationary** AR(1)/Ornstein-Uhlenbeck process (``"ou"``) on ``L``
anchored to a *prior mean* (not to real data). With a mean-reverting prior the integrated
variance is only diffusive, ``Var(sum_s L_s) = 1^T C 1 = O(T)``, so trajectories stay in a
realistic band at the finite horizons of interest without any real-data grounding.
"""

from __future__ import annotations

import numpy as np


def prior_mean_curve(kind: str, n_dyn: int, *, amp: float = 0.15,
                     peak_frac: float = 0.5, width_frac: float = 0.22) -> np.ndarray:
    """Prior mean for the log-R path ``L`` (length ``n_dyn``).

    ``"flat"``   -> zeros (mu = 0, i.e. R ~ 1; no shape information).
    ``"smooth"`` -> a generic, non-data hump in log-R space,
                    ``amp * exp(-0.5 ((t - peak) / width)^2)``, with peak at
                    ``peak_frac`` of the window and width ``width_frac * n_dyn``.
                    The constants are generic and are NOT fit to the MCMC ``R_true``;
                    this encodes a weak "rise-then-return" shape only. Note: ``amp``
                    must stay gentle (peak R = e^amp ~ 1.16) — a mean that sustains
                    R>1 over a wide window drives exponential growth (see the Lambda_t
                    accumulation in .claude/notes/degeneration-proof.md).
    """
    if kind == "flat":
        return np.zeros(n_dyn)
    if kind == "smooth":
        t = np.arange(n_dyn, dtype=float)
        peak = peak_frac * (n_dyn - 1)
        width = max(width_frac * n_dyn, 1.0)
        return amp * np.exp(-0.5 * ((t - peak) / width) ** 2)
    raise ValueError(f"unknown prior-mean kind: {kind!r}")


def ou_stationary_cov(n_dyn: int, phi: float, sigma: float) -> np.ndarray:
    """Exact stationary covariance of the AR(1) process on ``L``.

    ``C_ij = sigma^2 / (1 - phi^2) * phi^{|i-j|}``. This matches the data-generating
    process used by ``sample_log_R_path(..., process="ou")`` and is the covariance of the
    MultivariateNormal prior in ``training/priors.build_L_prior_ou``.
    """
    if not -1.0 < phi < 1.0:
        raise ValueError(f"phi must lie in (-1, 1), got {phi}")
    if sigma <= 0:
        raise ValueError(f"sigma must be positive, got {sigma}")
    idx = np.arange(n_dyn)
    lag = np.abs(idx[:, None] - idx[None, :])
    stat_var = sigma ** 2 / (1.0 - phi ** 2)
    return stat_var * phi ** lag


def integrated_sd(cov: np.ndarray) -> float:
    """Standard deviation of ``sum_t L_t`` under a Gaussian prior with covariance ``cov``.

    Equals ``sqrt(1^T C 1)``. For the stationary AR(1) this is ``O(sqrt(T))``; compare with
    the random-walk value ``tau * sqrt(T(T+1)(2T+1)/6) = O(T^{3/2})``.
    """
    ones = np.ones(cov.shape[0])
    return float(np.sqrt(ones @ cov @ ones))


def _as_mean_vector(mu, n_dyn: int) -> np.ndarray:
    if mu is None:
        return np.zeros(n_dyn)
    mu = np.asarray(mu, dtype=float)
    if mu.ndim == 0:
        return np.full(n_dyn, float(mu))
    if mu.shape != (n_dyn,):
        raise ValueError(f"mu must be scalar or shape ({n_dyn},), got {mu.shape}")
    return mu


def sample_log_R_path(n_dyn: int, *, process: str = "rw", rng=None, **params) -> np.ndarray:
    """Sample a log-reproduction-number path ``L`` of length ``n_dyn``.

    process="rw":  params ``log_R0``, ``tau``. Cumulative random walk
                   ``L[0]=log_R0``, ``L[1:]=L[0]+cumsum(tau * N(0,1))``. This reproduces
                   the original ``epidemic.py`` behaviour bit-for-bit (same RNG draw).
    process="ou":  params ``phi``, ``sigma``, ``mu`` (scalar or length-``n_dyn`` curve).
                   Stationary AR(1): stationary initial draw
                   ``L[0]=mu[0]+sigma/sqrt(1-phi^2) * z`` then
                   ``L[t]=mu[t]+phi (L[t-1]-mu[t-1]) + sigma z_t``.
    """
    if rng is None:
        rng = np.random

    if process == "rw":
        log_R0 = float(params["log_R0"])
        tau = float(params["tau"])
        L = np.zeros(n_dyn)
        L[0] = log_R0
        if n_dyn > 1:
            L[1:] = L[0] + np.cumsum(tau * rng.standard_normal(n_dyn - 1))
        return L

    if process == "ou":
        phi = float(params["phi"])
        sigma = float(params["sigma"])
        if not -1.0 < phi < 1.0:
            raise ValueError(f"phi must lie in (-1, 1), got {phi}")
        if sigma <= 0:
            raise ValueError(f"sigma must be positive, got {sigma}")
        mu = _as_mean_vector(params.get("mu"), n_dyn)
        stat_sd = sigma / np.sqrt(1.0 - phi ** 2)
        z = rng.standard_normal(n_dyn)
        L = np.empty(n_dyn)
        L[0] = mu[0] + stat_sd * z[0]
        for t in range(1, n_dyn):
            L[t] = mu[t] + phi * (L[t - 1] - mu[t - 1]) + sigma * z[t]
        return L

    raise ValueError(f"unknown latent process: {process!r}")
