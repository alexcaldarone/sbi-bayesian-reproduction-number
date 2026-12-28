from __future__ import annotations

import torch

from sbi_bayesianreproductionnumber.simulation import (
    simulate_variable_length_epidemics,
    variable_length_simulation_quality,
)
from sbi_bayesianreproductionnumber.training.api import (
    CFMTrainingConfig,
    collate_variable_trajectories,
    train_variable_length_cfm,
)
from sbi_bayesianreproductionnumber.types import EpidemicConfig


def test_variable_length_cfm_trains_with_joint_ar1_targets():
    config = EpidemicConfig(
        observation_length=10,
        k_m=3,
        k_w=4,
        lam0=300.0,
        mean_kind="smooth",
        infer_phi=True,
        phi_range=(0.90, 0.96),
        infer_sigma=True,
        sigma_range=(0.05, 0.10),
    )
    trajectories = simulate_variable_length_epidemics(
        config,
        n=3,
        minimum_length=8,
        maximum_length=10,
        seed=4,
    )
    L, I, D, latent_mask, observed_mask, phi, sigma = collate_variable_trajectories(
        trajectories
    )
    assert L.shape == I.shape == latent_mask.shape
    assert D.shape == observed_mask.shape
    assert torch.all((0.90 <= phi) & (phi <= 0.96))
    assert torch.all((0.05 <= sigma) & (sigma <= 0.10))
    quality = variable_length_simulation_quality(trajectories)
    assert quality["n_trajectories"] == 3
    assert 0.0 <= quality["residual_degenerate_fraction"] <= 1.0

    settings = CFMTrainingConfig(
        d_model=8,
        n_heads=2,
        n_encoder_layers=1,
        n_vector_layers=1,
        dim_feedforward=16,
        dropout=0.0,
        epochs=1,
        batch_size=3,
        physical_batch_size=3,
        device="cpu",
        seed=5,
    )
    model = train_variable_length_cfm(
        trajectories,
        settings,
        k_m=config.k_m,
        infer_phi=True,
        infer_sigma=True,
        phi_range=config.phi_range,
        sigma_range=config.sigma_range,
    )
    assert "global_loss" in model.training_history[0]
    samples = model.sample_joint(torch.rand(9), n_samples=2, n_steps=2)
    assert samples.phi.shape == samples.sigma.shape == (2,)
