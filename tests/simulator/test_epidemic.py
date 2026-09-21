"""Tests for the paper-faithful epidemic simulator.

The module caches the kernels at import time at the paper defaults K_w=12, K_m=28,
so tests keep those (the K_w/K_m args are not independently overridable). T is reduced
for speed; lam0_seed is kept reasonably large with a small tau to keep epidemics alive.
"""

import numpy as np
import pytest
import torch

from sbi_bayesianreproductionnumber.simulator.constants import K_w
from sbi_bayesianreproductionnumber.simulator.epidemic import (
    simulate_D,
    simulate_L_D,
    simulate_L_I_D,
    simulate_epidemic,
    simulate_epidemic_given_L_np,
    simulate_epidemic_np,
)

T = 30
N_DYN = T + 28 - 1  # K_m = 28
THETA = (0.05, 0.0)  # [tau, log_R0]
LAM0 = 150.0


def test_simulate_epidemic_np_shapes_and_invariants():
    R_e, I, D = simulate_epidemic_np(THETA, LAM0, T=T, rng=np.random.default_rng(0))
    assert R_e.shape == (N_DYN,)
    assert I.shape == (K_w + N_DYN,)
    assert D.shape == (T,)
    assert (R_e > 0).all()
    assert (D >= 0).all()
    assert np.allclose(D, np.round(D))            # integer counts
    assert D.sum() <= I.sum() + 1e-6              # detections <= infections


def test_simulate_epidemic_np_is_seed_reproducible():
    a = simulate_epidemic_np(THETA, LAM0, T=T, rng=np.random.default_rng(7))
    b = simulate_epidemic_np(THETA, LAM0, T=T, rng=np.random.default_rng(7))
    c = simulate_epidemic_np(THETA, LAM0, T=T, rng=np.random.default_rng(8))
    for x, y in zip(a, b):
        np.testing.assert_array_equal(x, y)
    assert not np.array_equal(a[2], c[2])  # D differs across seeds


def test_simulate_given_L_is_reproducible_and_aligned():
    L = np.linspace(-0.1, 0.1, N_DYN)
    first = simulate_epidemic_given_L_np(L, LAM0, T=T, rng=np.random.default_rng(19))
    second = simulate_epidemic_given_L_np(L, LAM0, T=T, rng=np.random.default_rng(19))
    np.testing.assert_array_equal(first[0], second[0])
    np.testing.assert_array_equal(first[1], second[1])
    assert first[0].shape == (N_DYN,)
    assert first[1].shape == (T,)


def test_negbin_observation_runs_and_requires_gamma():
    R_e, I, D = simulate_epidemic_np(
        THETA, LAM0, T=T, observation="negbin", gamma=5.0,
        rng=np.random.default_rng(0),
    )
    assert D.shape == (T,)
    with pytest.raises(ValueError):
        simulate_epidemic_np(THETA, LAM0, T=T, observation="negbin", gamma=None,
                             rng=np.random.default_rng(0))


def test_unknown_observation_raises():
    with pytest.raises(ValueError):
        simulate_epidemic_np(THETA, LAM0, T=T, observation="weird",
                             rng=np.random.default_rng(0))


def test_latent_ou_runs_with_params():
    R_e, I, D = simulate_epidemic_np(
        THETA, LAM0, T=T, latent="ou",
        latent_params={"phi": 0.9, "sigma": 0.05, "mu": 0.0},
        rng=np.random.default_rng(0),
    )
    assert R_e.shape == (N_DYN,)
    assert D.shape == (T,)


def test_torch_wrapper_dtype_and_matches_numpy_backend():
    R_e, I, D = simulate_epidemic(THETA, LAM0, T=T, rng=np.random.default_rng(0))
    assert R_e.dtype == torch.float32
    assert I.dtype == torch.float32
    assert D.dtype == torch.float32

    R_np, I_np, D_np = simulate_epidemic_np(THETA, LAM0, T=T,
                                            rng=np.random.default_rng(0))
    assert np.allclose(D.numpy(), D_np)
    assert np.allclose(R_e.numpy(), R_np)


def test_torch_wrapper_accepts_tensor_theta():
    theta = torch.tensor([0.05, 0.0], dtype=torch.float32)
    R_e, I, D = simulate_epidemic(theta, LAM0, T=T, rng=np.random.default_rng(0))
    assert D.shape == (T,)


def test_simulate_D_returns_only_D():
    D = simulate_D(THETA, LAM0, T=T, rng=np.random.default_rng(0))
    assert isinstance(D, torch.Tensor)
    assert D.shape == (T,)


def test_simulate_L_D_returns_finite_log_of_R():
    L, D = simulate_L_D(THETA, LAM0, rng=np.random.default_rng(0))
    # default T -> N_DYN = 100 + 28 - 1 = 127
    assert L.shape == (127,)
    assert D.shape == (100,)
    assert torch.isfinite(L).all()  # clamp(min=1e-30) prevents -inf


def test_simulate_L_I_D_aligned_shapes():
    # I_dyn = I[K_w:] is index-aligned with L (both length N_DYN at default T).
    L, I, D = simulate_L_I_D(THETA, LAM0, rng=np.random.default_rng(0))
    assert L.shape == (127,)
    assert I.shape == (127,)
    assert D.shape == (100,)
    assert torch.isfinite(L).all()
    assert (I >= 0).all()
    assert D.sum() <= I.sum() + 1e-6  # detections come from these infections
