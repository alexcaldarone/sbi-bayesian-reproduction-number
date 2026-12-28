"""Public epidemic simulation API."""

from __future__ import annotations

import numpy as np
import torch

from .simulator.epidemic import simulate_epidemic_np
from .simulator.constants import LAM_NUMERIC_CAP
from .simulator.latent_process import prior_mean_curve
from .types import EpidemicBatch, EpidemicConfig, EpidemicTrajectory


def simulate_epidemics(
    config: EpidemicConfig, n: int, seed: int, *, archive_draw_order: bool = False, legacy_rng: bool = True
) -> EpidemicBatch:
    """Simulate ``n`` independent epidemics using a local deterministic RNG."""

    if n < 1:
        raise ValueError("n must be positive")
    # The baseline training loop used np.random.seed. Horizon and window jobs
    # used a Generator with the same historical multinomial draw order.
    rng = np.random.RandomState(seed) if archive_draw_order and legacy_rng else np.random.default_rng(seed)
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
        attempts = 0
        while True:
            reproduction, infections, detections = simulate_epidemic_np(
                np.zeros(2),
                config.lam0,
                T=config.observation_length,
                K_w=config.k_w,
                K_m=config.k_m,
                observation=config.observation,
                gamma=config.gamma,
                rng=rng,
                archive_draw_order=archive_draw_order,
                latent=config.latent,
                latent_params={
                    "phi": float(phi_values[index]),
                    "sigma": float(sigma_values[index]),
                    "mu": mean,
                },
            )
            dynamic_infections = infections[config.k_w:]
            degenerate = detections.sum() == 0 or dynamic_infections.max() >= 0.5 * LAM_NUMERIC_CAP
            if not (config.infer_phi or config.infer_sigma) or not degenerate or attempts >= 20:
                break
            attempts += 1
        L[index] = (torch.log(torch.as_tensor(reproduction, dtype=torch.float32).clamp_min(1e-30)).numpy()
                    if archive_draw_order else np.log(np.maximum(reproduction, 1e-30)))
        I[index] = dynamic_infections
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


def simulate_variable_length_epidemics(
    config: EpidemicConfig,
    n: int,
    minimum_length: int,
    maximum_length: int,
    seed: int,
    max_resample: int = 20,
    *, archive_draw_order: bool = False,
) -> list[EpidemicTrajectory]:
    """Simulate variable-length CFM trajectories and optional AR(1) targets."""

    if n < 1:
        raise ValueError("n must be positive")
    if minimum_length < 1 or maximum_length < minimum_length:
        raise ValueError("require 1 <= minimum_length <= maximum_length")
    if max_resample < 0:
        raise ValueError("max_resample must be non-negative")

    rng = np.random.default_rng(seed)
    trajectories: list[EpidemicTrajectory] = []
    for _ in range(n):
        observation_length = int(rng.integers(minimum_length, maximum_length + 1))
        n_dyn = observation_length + config.k_m - 1
        mean = prior_mean_curve(config.mean_kind, n_dyn)
        phi = float(rng.uniform(*config.phi_range)) if config.infer_phi else config.phi
        sigma = (
            float(np.exp(rng.uniform(np.log(config.sigma_range[0]), np.log(config.sigma_range[1]))))
            if config.infer_sigma
            else config.sigma
        )
        attempts = 0
        while True:
            reproduction, infections, detections = simulate_epidemic_np(
                np.zeros(2),
                config.lam0,
                T=observation_length,
                K_w=config.k_w,
                K_m=config.k_m,
                observation=config.observation,
                gamma=config.gamma,
                rng=rng,
                archive_draw_order=archive_draw_order,
                latent=config.latent,
                latent_params={"phi": phi, "sigma": sigma, "mu": mean},
            )
            dynamic_infections = infections[config.k_w:]
            degenerate = (
                detections.sum() == 0
                or dynamic_infections.max() >= 0.5 * LAM_NUMERIC_CAP
            )
            if not (config.infer_phi or config.infer_sigma) or not degenerate:
                break
            if attempts >= max_resample:
                break
            attempts += 1
        trajectories.append(EpidemicTrajectory(
            L=(torch.log(torch.as_tensor(reproduction, dtype=torch.float32).clamp_min(1e-30)).numpy()
               if archive_draw_order else np.log(np.maximum(reproduction, 1e-30))),
            I=dynamic_infections,
            D=detections,
            phi=phi if config.infer_phi else None,
            sigma=sigma if config.infer_sigma else None,
            resample_attempts=attempts,
            degenerate=bool(degenerate),
        ))
    return trajectories


def variable_length_simulation_quality(
    trajectories: list[EpidemicTrajectory],
) -> dict[str, float | int]:
    """Summarize rejection effort and residual pathological simulations."""

    if not trajectories:
        raise ValueError("cannot summarize an empty trajectory collection")
    attempts = np.asarray([item.resample_attempts for item in trajectories])
    residual = np.asarray([item.degenerate for item in trajectories], dtype=bool)
    return {
        "n_trajectories": int(len(trajectories)),
        "mean_resample_attempts": float(attempts.mean()),
        "max_resample_attempts": int(attempts.max()),
        "residual_degenerate_count": int(residual.sum()),
        "residual_degenerate_fraction": float(residual.mean()),
    }
