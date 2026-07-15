from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from scripts.experiment_smoothness_ood import generate_shared, sigma_for_stationary_sd
from sbi_bayesianreproductionnumber.simulator.latent_process import prior_mean_curve
from sbi_bayesianreproductionnumber.simulator.constants import N_DYN


def test_sigma_levels_preserve_stationary_variance():
    stationary_sd = 0.08 / np.sqrt(1 - 0.95**2)
    for phi in (0.95, 0.975, 0.99):
        sigma = sigma_for_stationary_sd(phi, stationary_sd)
        np.testing.assert_allclose(sigma**2 / (1 - phi**2), stationary_sd**2)


def test_levels_use_identical_standard_normal_innovations():
    args = SimpleNamespace(
        training_phi=0.95, training_sigma=0.08, phis=[0.95, 0.99],
        n_datasets=1, seed=37, lam0=100.0,
    )
    levels, stationary_sd = generate_shared(args)
    mu = prior_mean_curve("smooth", N_DYN)
    recovered = []
    for phi, bundle in levels.items():
        sigma = bundle["sigma"]
        L = bundle["L"][0]
        z = np.empty(N_DYN)
        z[0] = (L[0] - mu[0]) / stationary_sd
        z[1:] = (L[1:] - mu[1:] - phi * (L[:-1] - mu[:-1])) / sigma
        recovered.append(z)
    np.testing.assert_allclose(recovered[0], recovered[1], atol=1e-12)
