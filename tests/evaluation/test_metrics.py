"""Tests for evaluation metrics and per-timestep trajectory coverage."""

import numpy as np
import pytest
import torch

from sbi_bayesianreproductionnumber.evaluation.metrics import (
    evaluate_multi_coverage,
    point_estimator_metrics,
    summary,
)
from sbi_bayesianreproductionnumber.evaluation.trajectory import coverage_per_t


def _bundle():
    return dict(
        mean=np.array([1.0, 2.0, 3.0]),
        true=np.array([1.5, 2.0, 2.0]),
        q025=np.array([0.0, 1.0, 2.5]),
        q975=np.array([2.0, 3.0, 4.0]),
        ranks=np.array([10, 50, 90]),
        n_samples=100,
    )


def test_summary_matches_hand_computation():
    out = summary(_bundle())
    assert out["bias"] == pytest.approx(0.5 / 3)
    assert out["rmse"] == pytest.approx(np.sqrt(1.25 / 3))
    assert out["cov95"] == pytest.approx(2 / 3)   # 3rd obs: 2.0 < q025=2.5
    assert out["width95"] == pytest.approx(5.5 / 3)


def test_evaluate_multi_coverage_direct_and_rank_paths():
    cov = evaluate_multi_coverage(_bundle(), levels=(0.5, 0.8, 0.95))
    assert cov[0.95] == pytest.approx(2 / 3)     # uses q025/q975 directly
    assert cov[0.8] == pytest.approx(1.0)        # ranks all within [10, 90]
    assert cov[0.5] == pytest.approx(1 / 3)      # only rank 50 within [25, 75]


def test_point_estimator_metrics_keys_and_perfect_prediction():
    class StubModel(torch.nn.Module):
        def forward(self, D):
            return torch.full((D.shape[0],), 0.05)

    D_test = torch.zeros(4, 100)
    theta_test = torch.tensor([[0.05, 0.0]] * 4)
    m = point_estimator_metrics(StubModel(), D_test, theta_test)
    assert set(m) == {"rmse_tau", "rmse_tau2", "bias_tau2"}
    assert m["rmse_tau"] == 0.0
    assert m["rmse_tau2"] == 0.0
    assert m["bias_tau2"] == 0.0


def test_coverage_per_t_all_inside_is_one():
    truth = np.ones((2, 4))
    samples = np.broadcast_to(truth[:, None, :], (2, 50, 4)).copy()
    out = coverage_per_t(samples, torch.tensor(truth), levels=(0.5, 0.9, 0.95))
    assert set(out) == {0.5, 0.9, 0.95}
    for lev, arr in out.items():
        assert arr.shape == (4,)
        assert np.allclose(arr, 1.0)


def test_coverage_per_t_truth_outside_is_zero():
    rng = np.random.default_rng(0)
    samples = rng.standard_normal((2, 200, 4))          # centered near 0
    truth = np.full((2, 4), 100.0)                       # far outside the band
    out = coverage_per_t(samples, torch.tensor(truth), levels=(0.9,))
    assert np.allclose(out[0.9], 0.0)
