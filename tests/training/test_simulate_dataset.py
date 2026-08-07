"""Tests for the bulk dataset-simulation helpers."""

import pytest
import torch

from sbi_bayesianreproductionnumber.simulator.constants import N_DYN, T
from sbi_bayesianreproductionnumber.training.simulate_dataset import (
    is_degenerate,
    simulate_L_D_batch,
    simulate_L_I_D_batch,
    simulate_theta_D,
    stack_joint_L_tau2,
)

LAM0 = 150.0


def test_simulate_theta_D_shape_and_determinism():
    theta = torch.tensor([[0.05, 0.0], [0.06, 0.1], [0.04, -0.1]])
    D1 = simulate_theta_D(theta, LAM0, seed=0, log_every=0)
    D2 = simulate_theta_D(theta, LAM0, seed=0, log_every=0)
    assert D1.shape == (3, T)
    assert D1.dtype == torch.float32
    assert torch.equal(D1, D2)  # global-seeded -> reproducible


def test_simulate_L_D_batch_shapes():
    theta = torch.zeros(3, 2)
    L, D = simulate_L_D_batch(
        theta, LAM0, seed=0, log_every=0,
        latent="ou", latent_params={"phi": 0.9, "sigma": 0.05, "mu": 0.0},
    )
    assert L.shape == (3, N_DYN)
    assert D.shape == (3, T)
    assert torch.isfinite(L).all()


def test_simulate_L_I_D_batch_shapes():
    theta = torch.tensor([[0.05, 0.0], [0.06, 0.1]])
    L, I, D = simulate_L_I_D_batch(theta, LAM0, seed=0, log_every=0)
    assert L.shape == (2, N_DYN)
    assert I.shape == (2, N_DYN)
    assert D.shape == (2, T)
    assert L.dtype == torch.float32
    assert I.dtype == torch.float32
    assert (I >= 0).all()
    assert torch.isfinite(L).all()


def test_stack_joint_L_tau2():
    L = torch.randn(5, N_DYN)
    tau2 = torch.arange(5, dtype=torch.float32)
    joint = stack_joint_L_tau2(L, tau2)
    assert joint.shape == (5, N_DYN + 1)
    assert torch.equal(joint[:, N_DYN], tau2)
    assert torch.equal(joint[:, :N_DYN], L)


def test_stack_joint_L_tau2_rejects_wrong_L_width():
    with pytest.raises(AssertionError):
        stack_joint_L_tau2(torch.randn(5, N_DYN - 1), torch.zeros(5))


def test_is_degenerate_detects_extinction():
    assert is_degenerate(torch.ones(4), torch.zeros(3))
    assert not is_degenerate(torch.ones(4), torch.ones(3))
