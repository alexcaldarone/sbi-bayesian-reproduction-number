from __future__ import annotations

import numpy as np
from scipy.stats import multivariate_normal

from sbi_bayesianreproductionnumber.evaluation.mcmc import (
    ar1_log_density,
    ar1_precision,
    matched_random_walk_scales,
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
