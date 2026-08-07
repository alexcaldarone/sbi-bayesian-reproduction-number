from __future__ import annotations

import torch

from scripts.train_flow_matching_ou_li import (
    collate_trajectories,
    simulate_variable_li_set,
    simulation_quality,
)


def test_variable_length_simulation_carries_ar1_targets():
    data = simulate_variable_li_set(
        3,
        min_T=8,
        max_T=10,
        lam0=300.0,
        phi=0.95,
        sigma=0.08,
        mean_kind="smooth",
        observation="poisson",
        gamma=None,
        seed=4,
        infer_phi=True,
        infer_sigma=True,
        phi_lo=0.90,
        phi_hi=0.96,
        sigma_lo=0.05,
        sigma_hi=0.10,
    )
    L, I, D, theta_mask, d_mask, phi, sigma = collate_trajectories(data)
    assert L.shape == I.shape == theta_mask.shape
    assert D.shape == d_mask.shape
    assert torch.all((0.90 <= phi) & (phi <= 0.96))
    assert torch.all((0.05 <= sigma) & (sigma <= 0.10))
    for row, item in enumerate(data):
        assert int(d_mask[row].sum()) == item.D.numel()
        assert int(theta_mask[row].sum()) == item.L.numel()
    quality = simulation_quality(data)
    assert quality["n_trajectories"] == 3
    assert 0.0 <= quality["residual_degenerate_fraction"] <= 1.0
