"""Tests for the SBI prior factory functions."""

import math

import numpy as np
import pytest
import torch
from torch.distributions import MultivariateNormal

from sbi_bayesianreproductionnumber.simulator.constants import N_DYN
from sbi_bayesianreproductionnumber.simulator.latent_process import (
    ou_stationary_cov,
    prior_mean_curve,
)
from sbi_bayesianreproductionnumber.training.priors import (
    build_joint_prior,
    build_L_prior,
    build_L_prior_ou,
    build_L_tau_prior,
    build_logR0_prior,
)


def test_build_joint_prior_sample_shape_and_tau_range():
    low_tau2, high_tau2 = 1e-5, 1e-2
    prior = build_joint_prior(low_tau2=low_tau2, high_tau2=high_tau2)
    s = prior.sample((256,))
    assert s.shape == (256, 2)
    tau = s[:, 0]
    assert tau.min() >= math.sqrt(low_tau2) - 1e-6
    assert tau.max() <= math.sqrt(high_tau2) + 1e-6
    assert torch.isfinite(prior.log_prob(s)).all()


def test_build_logR0_prior_event_shape():
    prior = build_logR0_prior(mean=0.0, sd=1.5)
    s = prior.sample((16,))
    assert s.shape == (16, 1)


def test_build_L_prior_event_shape():
    prior = build_L_prior(sd=1.5)
    s = prior.sample((8,))
    assert s.shape == (8, N_DYN)


def test_build_L_prior_ou_matches_simulator_covariance():
    phi, sigma, jitter = 0.9, 0.05, 1e-6
    prior = build_L_prior_ou(phi=phi, sigma=sigma, mean_kind="flat", jitter=jitter)
    assert isinstance(prior, MultivariateNormal)

    expected_cov = ou_stationary_cov(N_DYN, phi, sigma) + jitter * np.eye(N_DYN)
    assert np.allclose(prior.covariance_matrix.numpy(), expected_cov, atol=1e-5)
    assert np.allclose(prior.loc.numpy(), prior_mean_curve("flat", N_DYN), atol=1e-6)
    assert prior.sample((4,)).shape == (4, N_DYN)


def test_build_L_prior_ou_smooth_mean():
    prior = build_L_prior_ou(phi=0.9, sigma=0.05, mean_kind="smooth")
    assert np.allclose(prior.loc.numpy(), prior_mean_curve("smooth", N_DYN), atol=1e-6)


def test_build_L_prior_ou_rejects_bad_params():
    with pytest.raises(ValueError):
        build_L_prior_ou(phi=1.5, sigma=0.05)
    with pytest.raises(ValueError):
        build_L_prior_ou(phi=0.9, sigma=0.0)


def test_build_L_tau_prior_sample_shape():
    prior = build_L_tau_prior(L_sd=1.5, low_tau=0.005, high_tau=1.0)
    s = prior.sample((10,))
    assert s.shape == (10, N_DYN + 1)
