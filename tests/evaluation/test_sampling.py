"""Tests for posterior-sampling helpers and the per-observation tau evaluation.

These use the ``fake_posterior`` fixture (a deterministic stand-in for an sbi
posterior) so no inference backend is exercised.
"""

import numpy as np
import torch

from sbi_bayesianreproductionnumber.evaluation.sampling import (
    sample_post_full,
    sample_post_tau2,
)
from sbi_bayesianreproductionnumber.evaluation.tau_evaluation import evaluate


def test_sample_post_tau2(fake_posterior):
    D_obs = torch.zeros(100)
    out = sample_post_tau2(fake_posterior, D_obs, n=64)
    assert isinstance(out, np.ndarray)
    assert out.shape == (64,)
    expected = (fake_posterior.sample((64,))[:, 0] ** 2).numpy()
    assert np.allclose(out, expected)


def test_sample_post_full(fake_posterior):
    D_obs = torch.zeros(100)
    tau2, log_R0 = sample_post_full(fake_posterior, D_obs, n=32)
    assert tau2.shape == (32,)
    assert log_R0.shape == (32,)
    assert (tau2 >= 0).all()


def test_evaluate_bundle_shapes_and_ranks(fake_posterior):
    theta_test = torch.tensor([[0.05, 0.0], [0.06, 0.1], [0.04, -0.1]])
    D_test = torch.zeros(3, 100)
    n_samples = 64
    out = evaluate(fake_posterior, theta_test, D_test, n_samples=n_samples, max_obs=2)

    assert set(out) == {"mean", "true", "q025", "q975", "ranks", "n_samples"}
    for key in ("mean", "true", "q025", "q975", "ranks"):
        assert out[key].shape == (2,)            # max_obs honored
    assert out["n_samples"] == n_samples
    assert out["ranks"].dtype.kind in "iu"
    assert ((out["ranks"] >= 0) & (out["ranks"] <= n_samples)).all()
    # true is tau^2 of the first two test thetas
    assert np.allclose(out["true"], theta_test[:2, 0].numpy() ** 2)
