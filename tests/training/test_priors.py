"""Tests for the SBI prior factory functions."""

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
    build_L_prior,
    build_L_prior_ou,
    build_L_tau2_prior,
    build_logR0_prior,
    build_tau2_prior,
    draw_phi,
    draw_sigma,
)


def test_build_tau2_prior_is_inverse_gamma():
    from torch.distributions import Independent, InverseGamma

    prior = build_tau2_prior(concentration=3.0, rate=3e-3)
    assert isinstance(prior, Independent)
    assert isinstance(prior.base_dist, InverseGamma)
    s = prior.sample((512,))
    assert s.shape == (512, 1)
    assert (s > 0).all()  # variance is strictly positive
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


def test_build_L_tau2_prior_sample_shape():
    prior = build_L_tau2_prior(L_sd=1.5, concentration=3.0, rate=3e-3)
    s = prior.sample((10,))
    assert s.shape == (10, N_DYN + 1)
    assert (s[:, N_DYN] > 0).all()  # τ² coordinate is positive


def test_build_L_tau2_prior_passes_process_prior():
    from sbi.utils.user_input_checks import process_prior

    _, ndim, _ = process_prior(build_L_tau2_prior())
    assert ndim == N_DYN + 1


def test_ar1_parameter_draws_are_reproducible_and_supported():
    phi_1 = draw_phi(100, np.random.default_rng(12), lo=0.8, hi=0.99)
    phi_2 = draw_phi(100, np.random.default_rng(12), lo=0.8, hi=0.99)
    sigma = draw_sigma(100, np.random.default_rng(34), lo=0.03, hi=0.25)
    assert np.array_equal(phi_1, phi_2)
    assert np.all((0.8 <= phi_1) & (phi_1 <= 0.99))
    assert np.all((0.03 <= sigma) & (sigma <= 0.25))


@pytest.mark.parametrize(
    ("draw", "lo", "hi"),
    ((draw_phi, 0.99, 0.8), (draw_phi, -1.0, 0.8),
     (draw_sigma, 0.0, 0.25), (draw_sigma, 0.25, 0.03)),
)
def test_ar1_parameter_draws_reject_invalid_bounds(draw, lo, hi):
    with pytest.raises(ValueError):
        draw(1, np.random.default_rng(0), lo=lo, hi=hi)
