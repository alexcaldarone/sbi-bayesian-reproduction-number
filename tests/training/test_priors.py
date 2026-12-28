"""Tests for stationary AR(1) priors and optional scalar targets."""

import numpy as np
import pytest
from torch.distributions import MultivariateNormal

from sbi_bayesianreproductionnumber.simulator.constants import N_DYN
from sbi_bayesianreproductionnumber.simulator.latent_process import ou_stationary_cov, prior_mean_curve
from sbi_bayesianreproductionnumber.training.priors import (
    build_L_prior_ou,
    build_L_y_ar1_prior_ou,
    draw_phi,
    draw_sigma,
)


def test_build_L_prior_ou_matches_simulator_covariance():
    phi, sigma, jitter = 0.9, 0.05, 1e-6
    prior = build_L_prior_ou(phi=phi, sigma=sigma, mean_kind="flat", jitter=jitter)
    assert isinstance(prior, MultivariateNormal)
    expected = ou_stationary_cov(N_DYN, phi, sigma) + jitter * np.eye(N_DYN)
    np.testing.assert_allclose(prior.covariance_matrix.numpy(), expected, atol=1e-5)
    np.testing.assert_allclose(prior.loc.numpy(), prior_mean_curve("flat", N_DYN), atol=1e-6)


def test_build_L_prior_ou_rejects_bad_params():
    with pytest.raises(ValueError):
        build_L_prior_ou(phi=1.5, sigma=0.05)
    with pytest.raises(ValueError):
        build_L_prior_ou(phi=0.9, sigma=0.0)


def test_joint_ar1_prior_scalar_target_order_and_draws():
    prior = build_L_y_ar1_prior_ou(infer_phi=True, infer_sigma=True)
    assert prior.sample((3,)).shape == (3, 2 * N_DYN + 2)
    rng = np.random.default_rng(4)
    phi = draw_phi(10, rng)
    sigma = draw_sigma(10, rng)
    assert np.all((0.80 <= phi) & (phi <= 0.99))
    assert np.all((0.03 <= sigma) & (sigma <= 0.25))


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
