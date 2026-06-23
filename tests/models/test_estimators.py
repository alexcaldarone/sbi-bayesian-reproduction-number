"""Fit/sample contract tests for the two sequence estimators.

Kept fast: a tiny simulated batch, a small network, and 1-2 training epochs. The point is
the (L, τ²) interface and shapes, not fit quality.
"""

import torch

from sbi_bayesianreproductionnumber.models.estimators import (
    FactorizedSequenceEstimator,
    JointSequenceEstimator,
)
from sbi_bayesianreproductionnumber.simulator.constants import N_DYN
from sbi_bayesianreproductionnumber.training.priors import build_tau2_prior
from sbi_bayesianreproductionnumber.training.simulate_dataset import simulate_L_D_batch


def _tiny_dataset(n: int = 96, seed: int = 0):
    """Return (L (n, N_DYN), τ² (n,), D (n, T)) from the RW simulator."""
    torch.manual_seed(seed)
    tau2 = build_tau2_prior().sample((n,)).squeeze(-1)
    log_R0 = torch.randn(n) * 1.5
    theta = torch.stack([tau2.sqrt(), log_R0], dim=1)  # simulator takes τ = sqrt(τ²)
    L, D = simulate_L_D_batch(theta, lam0_seed=150.0, seed=seed, log_every=0)
    return L, tau2, D


def test_factorized_estimator_fit_and_sample():
    L, tau2, D = _tiny_dataset()
    est = FactorizedSequenceEstimator(lstm_hidden=8, gru_hidden=8)
    assert est.target_dim == N_DYN + 1
    est.fit(L, tau2, D, n_epochs=1, batch=32, log_every=0)

    L_s, tau2_s = est.sample_posterior(5, D[0])
    assert L_s.shape == (5, N_DYN)
    assert tau2_s.shape == (5,)
    assert (tau2_s > 0).all()
    assert est.log_prob(L[:2], tau2[:2], D[:2]).shape == (2,)


def test_joint_estimator_fit_and_sample():
    L, tau2, D = _tiny_dataset()
    est = JointSequenceEstimator(
        summary_dim=8, lstm_hidden=8, hidden_features=8, num_transforms=2)
    assert est.target_dim == N_DYN + 1
    est.fit(L, tau2, D, training_batch_size=32, show_train_summary=False,
            max_num_epochs=2)

    L_s, tau2_s = est.sample_posterior(5, D[0])
    assert L_s.shape == (5, N_DYN)
    assert tau2_s.shape == (5,)
    assert (tau2_s > 0).all()
