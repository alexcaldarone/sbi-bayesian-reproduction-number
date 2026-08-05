"""Public epidemic simulation API."""

from __future__ import annotations

import numpy as np

from .simulator.epidemic import simulate_epidemic_np
from .simulator.latent_process import prior_mean_curve
from .types import EpidemicBatch, EpidemicConfig


def simulate_epidemics(config: EpidemicConfig, n: int, seed: int) -> EpidemicBatch:
    """Simulate ``n`` independent epidemics using a local deterministic RNG."""

    if n < 1:
        raise ValueError("n must be positive")
    rng = np.random.default_rng(seed)
    L = np.empty((n, config.n_dyn), dtype=np.float32)
    I = np.empty_like(L)
    D = np.empty((n, config.observation_length), dtype=np.float32)
    phi_values = (
        rng.uniform(*config.phi_range, size=n) if config.infer_phi else np.full(n, config.phi)
    )
    sigma_values = (
        np.exp(rng.uniform(np.log(config.sigma_range[0]), np.log(config.sigma_range[1]), size=n))
        if config.infer_sigma
        else np.full(n, config.sigma)
    )
    mean = prior_mean_curve(config.mean_kind, config.n_dyn)
    for index in range(n):
        reproduction, infections, detections = simulate_epidemic_np(
            np.zeros(2),
            config.lam0,
            T=config.observation_length,
            K_w=config.k_w,
            K_m=config.k_m,
            observation=config.observation,
            gamma=config.gamma,
            rng=rng,
            latent=config.latent,
            latent_params={
                "phi": float(phi_values[index]),
                "sigma": float(sigma_values[index]),
                "mu": mean,
            },
        )
        L[index] = np.log(np.maximum(reproduction, 1e-30))
        I[index] = infections[config.k_w:]
        D[index] = detections
    return EpidemicBatch(
        L=L,
        I=I,
        D=D,
        config=config,
        seed=seed,
        phi=phi_values if config.infer_phi else None,
        sigma=sigma_values if config.infer_sigma else None,
    )
