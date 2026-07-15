from __future__ import annotations

import numpy as np
import pytest
from scipy.stats import multivariate_normal, nbinom, poisson

from sbi_bayesianreproductionnumber.evaluation.mcmc import (
    ar1_log_density,
    ar1_precision,
    matched_random_walk_scales,
    negative_binomial_logpmf,
)


def test_ar1_precision_is_inverse_stationary_covariance():
    n = 7
    phi = 0.83
    sigma = 0.17
    stationary_variance = sigma**2 / (1 - phi**2)
    indices = np.arange(n)
    covariance = stationary_variance * phi ** np.abs(indices[:, None] - indices[None, :])
    np.testing.assert_allclose(
        ar1_precision(n, phi, sigma), np.linalg.inv(covariance), rtol=1e-11, atol=1e-12
    )


def test_ar1_log_density_matches_scipy_with_nonconstant_mean():
    path = np.array([-0.1, 0.2, 0.3, 0.15])
    mean = np.array([0.0, 0.05, 0.1, 0.15])
    phi = 0.91
    sigma = 0.08
    precision = ar1_precision(len(path), phi, sigma)
    expected = multivariate_normal.logpdf(path, mean=mean, cov=np.linalg.inv(precision))
    actual = ar1_log_density(path, phi=phi, innovation_sigma=sigma, mean=mean)
    np.testing.assert_allclose(actual, expected, rtol=1e-11)


def test_random_walk_scale_matching_defaults():
    initial, increment = matched_random_walk_scales()
    np.testing.assert_allclose(initial, 0.2562050461)
    np.testing.assert_allclose(increment, 0.08 * np.sqrt(2 / 1.95))


def test_negative_binomial_logpmf_matches_scipy_parameterization():
    counts = np.array([0, 1, 12, 37])
    means = np.array([0.0, 2.5, 17.3, 100.0])
    gamma = 30.0
    expected = nbinom.logpmf(counts, gamma, gamma / (means + gamma))
    np.testing.assert_allclose(negative_binomial_logpmf(counts, means, gamma), expected)


def test_negative_binomial_logpmf_poisson_limit_and_zero_mean():
    counts = np.array([0, 1, 12])
    means = np.array([0.0, 2.5, 17.3])
    np.testing.assert_allclose(
        negative_binomial_logpmf(counts, means, np.inf),
        poisson.logpmf(counts, means),
        atol=1e-12,
    )
    assert np.isneginf(negative_binomial_logpmf(1, 0.0, 10.0))


@pytest.mark.parametrize("bad_phi", [-1.0, 1.0, np.nan])
def test_ar1_log_density_rejects_nonstationary_phi(bad_phi):
    with pytest.raises(ValueError):
        ar1_log_density(np.zeros(3), phi=bad_phi, innovation_sigma=0.08)
