"""Fit/sample contract tests for the supported BayesFlow estimator."""

import torch

from sbi_bayesianreproductionnumber.models.estimators import JointLISequenceEstimator
from sbi_bayesianreproductionnumber.simulator.constants import N_DYN
from sbi_bayesianreproductionnumber.training.simulate_dataset import simulate_L_I_D_batch


def _tiny_li_ou_dataset(n: int = 96, seed: int = 0):
    dummy_theta = torch.zeros(n, 2)
    return simulate_L_I_D_batch(
        dummy_theta,
        lam0_seed=150.0,
        seed=seed,
        log_every=0,
        latent="ou",
        latent_params={"phi": 0.9, "sigma": 0.05, "mu": 0.0},
    )


def test_joint_li_estimator_fit_and_sample():
    L, I, D = _tiny_li_ou_dataset()
    estimator = JointLISequenceEstimator(
        summary_dim=8,
        lstm_hidden=8,
        hidden_features=8,
        num_transforms=2,
        phi=0.9,
        sigma=0.05,
    )
    assert estimator.target_dim == 2 * N_DYN
    estimator.fit(
        L,
        I,
        D,
        training_batch_size=32,
        show_train_summary=False,
        max_num_epochs=2,
    )
    L_samples, I_samples = estimator.sample_posterior(5, D[0])
    assert L_samples.shape == I_samples.shape == (5, N_DYN)
    assert (I_samples >= 0).all()
    assert torch.isfinite(L_samples).all()
    assert estimator.log_prob(L[:2], I[:2], D[0]).shape == (2,)
