"""Fit/sample contract tests for the two sequence estimators.

Kept fast: a tiny simulated batch, a small network, and 1-2 training epochs. The point is
the (L, τ²) interface and shapes, not fit quality.
"""

import torch

from sbi_bayesianreproductionnumber.models.estimators import (
    FactorizedSequenceEstimator,
    JointLISequenceEstimator,
    JointSequenceEstimator,
)
from sbi_bayesianreproductionnumber.simulator.constants import N_DYN
from sbi_bayesianreproductionnumber.training.priors import build_tau2_prior
from sbi_bayesianreproductionnumber.training.simulate_dataset import (
    simulate_L_D_batch,
    simulate_L_I_D_batch,
)


def _tiny_dataset(n: int = 96, seed: int = 0):
    """Return (L (n, N_DYN), τ² (n,), D (n, T)) from the RW simulator."""
    torch.manual_seed(seed)
    tau2 = build_tau2_prior().sample((n,)).squeeze(-1)
    log_R0 = torch.randn(n) * 1.5
    theta = torch.stack([tau2.sqrt(), log_R0], dim=1)  # simulator takes τ = sqrt(τ²)
    L, D = simulate_L_D_batch(theta, lam0_seed=150.0, seed=seed, log_every=0)
    return L, tau2, D


def _tiny_li_ou_dataset(n: int = 96, seed: int = 0):
    """Return (L (n, N_DYN), I (n, N_DYN), D (n, T)) from the OU simulator."""
    dummy_theta = torch.zeros(n, 2)
    latent_params = {"phi": 0.9, "sigma": 0.05, "mu": 0.0}
    return simulate_L_I_D_batch(
        dummy_theta, lam0_seed=150.0, seed=seed, log_every=0,
        latent="ou", latent_params=latent_params,
    )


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


def test_joint_li_estimator_fit_and_sample():
    L, I, D = _tiny_li_ou_dataset()
    est = JointLISequenceEstimator(
        summary_dim=8, lstm_hidden=8, hidden_features=8, num_transforms=2,
        phi=0.9, sigma=0.05)
    assert est.target_dim == 2 * N_DYN
    est.fit(L, I, D, training_batch_size=32, show_train_summary=False, max_num_epochs=2)

    L_s, I_s = est.sample_posterior(5, D[0])
    assert L_s.shape == (5, N_DYN)
    assert I_s.shape == (5, N_DYN)
    assert (I_s >= 0).all()
    assert torch.isfinite(L_s).all()
    # sbi DirectPosterior.log_prob takes a single observation x; eval 2 thetas against D[0].
    assert est.log_prob(L[:2], I[:2], D[0]).shape == (2,)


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
