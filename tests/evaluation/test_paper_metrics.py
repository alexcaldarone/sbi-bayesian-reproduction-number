from __future__ import annotations

import numpy as np

from sbi_bayesianreproductionnumber.evaluation.metrics import (
    posterior_agreement,
    sliced_wasserstein,
    trajectory_metrics,
)


def test_identical_posteriors_have_perfect_agreement():
    rng = np.random.default_rng(4)
    draws = rng.normal(size=(2, 50, 5))
    agreement = posterior_agreement(draws, draws.copy())
    assert agreement["median_rmse"] == 0
    assert agreement["wasserstein1"] == 0
    assert agreement["interval_overlap90"] == 1
    assert agreement["reference_median_in_band90"] == 1


def test_trajectory_metrics_quantile_contract():
    truth = np.zeros((1, 2))
    draws = np.array([[[-2, -2], [-1, -1], [0, 0], [1, 1], [2, 2]]], dtype=float)
    metrics = trajectory_metrics(truth, draws)
    assert metrics["rmse"] == 0
    assert metrics["coverage90"] == 1
    assert metrics["width90"] > 0
    assert 0 <= metrics["rank_ks"] <= 1
    assert 0 <= metrics["rank_ks_pvalue"] <= 1


def test_sliced_wasserstein_detects_shift():
    rng = np.random.default_rng(8)
    draws = rng.normal(size=(100, 8))
    same = sliced_wasserstein(draws, draws, n_projections=16)
    shifted = sliced_wasserstein(draws + 2, draws, n_projections=16)
    assert same == 0
    assert shifted > 0.1
