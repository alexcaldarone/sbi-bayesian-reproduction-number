"""Tests for the latent log-reproduction-number processes and the paper constants."""

import numpy as np
import pytest

from sbi_bayesianreproductionnumber.simulator.constants import K_m, N_DYN, T
from sbi_bayesianreproductionnumber.simulator.latent_process import (
    integrated_sd,
    ou_stationary_cov,
    prior_mean_curve,
    sample_log_R_path,
)


def test_constants_relationship():
    assert N_DYN == T + K_m - 1


# --- prior_mean_curve ----------------------------------------------------------

def test_prior_mean_curve_flat_is_zeros():
    assert np.array_equal(prior_mean_curve("flat", 100), np.zeros(100))


def test_prior_mean_curve_smooth_is_a_centered_nonneg_hump():
    smooth = prior_mean_curve("smooth", 100)
    assert smooth.shape == (100,)
    assert smooth.min() >= 0.0
    assert smooth.argmax() == pytest.approx(100 // 2, abs=2)


def test_prior_mean_curve_unknown_kind_raises():
    with pytest.raises(ValueError):
        prior_mean_curve("nonsense", 50)


# --- ou_stationary_cov ---------------------------------------------------------

def test_ou_stationary_cov_structure():
    n, phi, sigma = 50, 0.9, 0.08
    C = ou_stationary_cov(n, phi, sigma)
    stat_var = sigma**2 / (1 - phi**2)
    assert C.shape == (n, n)
    assert np.allclose(np.diag(C), stat_var)
    assert np.isclose(C[0, 1], stat_var * phi)
    assert np.isclose(C[0, 5], stat_var * phi**5)
    assert np.allclose(C, C.T)  # symmetric


def test_ou_stationary_cov_is_positive_definite():
    C = ou_stationary_cov(30, 0.85, 0.1)
    assert np.linalg.eigvalsh(C).min() > 0


def test_ou_stationary_cov_rejects_bad_params():
    with pytest.raises(ValueError):
        ou_stationary_cov(10, phi=1.0, sigma=0.1)
    with pytest.raises(ValueError):
        ou_stationary_cov(10, phi=-1.0, sigma=0.1)
    with pytest.raises(ValueError):
        ou_stationary_cov(10, phi=0.9, sigma=0.0)


# --- integrated_sd -------------------------------------------------------------

def test_integrated_sd_equals_quadratic_form():
    C = ou_stationary_cov(40, 0.9, 0.1)
    ones = np.ones(C.shape[0])
    assert np.isclose(integrated_sd(C), np.sqrt(ones @ C @ ones))


def _rw_integrated_sd(n, tau):
    return tau * np.sqrt((n - 1) * n * (2 * n - 1) / 6.0)


def test_integrated_sd_scaling_ou_diffusive_vs_rw_superdiffusive():
    """OU integrated sd grows like sqrt(T); RW like T^{3/2}. Check via T -> 4T."""
    phi, sigma, tau, n = 0.92, 0.08, 0.1, 100
    ou_ratio = integrated_sd(ou_stationary_cov(4 * n, phi, sigma)) / \
        integrated_sd(ou_stationary_cov(n, phi, sigma))
    rw_ratio = _rw_integrated_sd(4 * n, tau) / _rw_integrated_sd(n, tau)
    assert 1.7 < ou_ratio < 2.3   # sqrt(4) = 2
    assert 7.0 < rw_ratio < 9.0   # 4^{3/2} = 8


# --- sample_log_R_path ---------------------------------------------------------

def test_rw_path_bit_identical_to_cumsum_formula():
    n, tau, log_R0 = 127, 0.1, 0.3
    L_new = sample_log_R_path(
        n, process="rw", rng=np.random.default_rng(0), tau=tau, log_R0=log_R0
    )
    rng_ref = np.random.default_rng(0)
    L_ref = np.zeros(n)
    L_ref[0] = log_R0
    L_ref[1:] = L_ref[0] + np.cumsum(tau * rng_ref.standard_normal(n - 1))
    np.testing.assert_array_equal(L_new, L_ref)


def test_rw_single_step_is_just_log_R0():
    L = sample_log_R_path(1, process="rw", rng=np.random.default_rng(0),
                          tau=0.1, log_R0=0.7)
    assert L.shape == (1,)
    assert L[0] == 0.7


def test_sample_log_R_path_is_seed_reproducible():
    kw = dict(process="ou", phi=0.9, sigma=0.1, mu=0.0)
    a = sample_log_R_path(80, rng=np.random.default_rng(3), **kw)
    b = sample_log_R_path(80, rng=np.random.default_rng(3), **kw)
    c = sample_log_R_path(80, rng=np.random.default_rng(4), **kw)
    np.testing.assert_array_equal(a, b)
    assert not np.array_equal(a, c)


def test_ou_path_shape_and_param_validation():
    L = sample_log_R_path(60, process="ou", rng=np.random.default_rng(0),
                          phi=0.9, sigma=0.05, mu=0.0)
    assert L.shape == (60,)
    with pytest.raises(ValueError):
        sample_log_R_path(10, process="ou", phi=1.5, sigma=0.1)
    with pytest.raises(ValueError):
        sample_log_R_path(10, process="ou", phi=0.9, sigma=-0.1)


def test_unknown_process_raises():
    with pytest.raises(ValueError):
        sample_log_R_path(10, process="banana")


def test_ou_samples_match_stationary_moments():
    n, phi, sigma = 80, 0.9, 0.1
    rng = np.random.default_rng(1)
    paths = np.stack([
        sample_log_R_path(n, process="ou", rng=rng, phi=phi, sigma=sigma, mu=0.0)
        for _ in range(4000)
    ])
    stat_var = sigma**2 / (1 - phi**2)
    assert np.abs(paths.mean(axis=0)).max() < 0.05
    assert np.allclose(paths.var(axis=0).mean(), stat_var, rtol=0.1)
