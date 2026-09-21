"""Tests for the bulk dataset-simulation helpers."""

import torch

from sbi_bayesianreproductionnumber.simulator.constants import N_DYN, T
from sbi_bayesianreproductionnumber.training.simulate_dataset import (
    is_degenerate,
    simulate_L_I_D_batch,
)

LAM0 = 150.0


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


def test_is_degenerate_detects_extinction():
    assert is_degenerate(torch.ones(4), torch.zeros(3))
    assert not is_degenerate(torch.ones(4), torch.ones(3))
