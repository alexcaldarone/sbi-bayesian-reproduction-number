from __future__ import annotations

import numpy as np

from sbi_bayesianreproductionnumber.evaluation.ar1_parameter_recovery import (
    joint_phi_sigma_metrics,
    scalar_recovery_by_length,
    scalar_recovery_metrics,
)


def test_scalar_recovery_metrics_contains_accuracy_and_calibration():
    rng = np.random.default_rng(0)
    truth = np.linspace(0.82, 0.98, 12)
    samples = truth[:, None] + rng.normal(0, 0.01, size=(12, 100))
    metrics = scalar_recovery_metrics(truth, samples, prior_width=0.19)
    assert metrics["rmse_median"] < 0.01
    assert metrics["normalized_rmse"] < 0.1
    assert 0.0 <= metrics["coverage_90"] <= 1.0


def test_scalar_recovery_can_be_stratified_by_length():
    truth = np.array([0.04, 0.05, 0.06, 0.07])
    samples = np.repeat(truth[:, None], 20, axis=1)
    lengths = np.array([60, 89, 120, 180])
    result = scalar_recovery_by_length(
        truth, samples, lengths, ((60, 89), (90, 119), (120, 149), (150, 180)),
    )
    assert set(result) == {"60-89", "120-149", "150-180"}


def test_joint_metrics_report_stationary_sd_and_dependence():
    rng = np.random.default_rng(1)
    phi_truth = np.array([0.85, 0.90, 0.95])
    sigma_truth = np.array([0.04, 0.08, 0.12])
    phi_samples = phi_truth[:, None] + rng.normal(0, 0.005, size=(3, 50))
    sigma_samples = sigma_truth[:, None] + rng.normal(0, 0.005, size=(3, 50))
    metrics = joint_phi_sigma_metrics(
        phi_truth, sigma_truth, phi_samples, sigma_samples,
    )
    assert "stationary_sd" in metrics
    assert "mean_posterior_phi_sigma_correlation" in metrics
