"""Tests for evaluation metrics and per-timestep trajectory coverage."""

import numpy as np
import pytest
import torch

from sbi_bayesianreproductionnumber.evaluation.metrics import (
    crossing_lag,
    evaluate_multi_coverage,
    point_summary,
    sbc_ranks,
    sbc_rank_ks,
    summary,
    trajectory_summary,
    window_summary,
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


# --------------------------------------------------------------- canonical framework metrics

def test_point_summary_hand_computed():
    truth = np.array([[1.0, 1.0]])                        # (N=1, n_t=2)
    samples = np.array([[[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]]])  # (1, S=3, 2)
    out, pe = point_summary(truth, samples, levels=(0.5, 0.95), per_example=True)
    assert out["rmse"] == pytest.approx(0.0)             # median == truth
    assert out["bias"] == pytest.approx(0.0)
    assert out["coverage_50"] == pytest.approx(1.0)
    assert out["width_50"] == pytest.approx(1.0)         # q75-q25 of {0,1,2} = 1.5-0.5
    assert out["width_95"] == pytest.approx(1.9)         # q975-q025 = 1.95-0.05
    assert pe["rmse"].shape == (1,)


def test_trajectory_summary_matches_point_summary():
    rng = np.random.default_rng(3)
    truth = rng.standard_normal((5, 6))
    samples = rng.standard_normal((5, 50, 6))
    ts = trajectory_summary(truth, samples)
    ps = point_summary(truth, samples, levels=(0.95,))
    assert ts["rmse"] == pytest.approx(ps["rmse"])
    assert ts["cov95"] == pytest.approx(ps["coverage_95"])
    assert ts["width95"] == pytest.approx(ps["width_95"])


def test_sbc_ranks_and_ks():
    truth = np.array([[1.0, 1.0]])
    samples = np.array([[[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]]])
    ranks = sbc_ranks(truth, samples)
    assert ranks.tolist() == [[1, 1]]                    # one draw strictly below 1.0
    stat, pval = sbc_rank_ks(np.array([0, 50, 99]), n_post=100)
    assert 0.0 <= stat <= 1.0 and 0.0 <= pval <= 1.0


def test_crossing_lag_detects_late_crossing():
    # truth crosses R<1 at t=1; posterior median crosses at t=2 -> lag = +1.
    L_truth = np.array([[0.5, -0.5, -0.5]])
    L_samples = np.array([[[0.5, 0.5, -0.5]]])           # (1, S=1, 3)
    assert crossing_lag(L_truth, L_samples) == pytest.approx(1.0)


def test_window_summary_keys_and_restriction():
    truth = np.zeros((2, 5))
    samples = np.ones((2, 4, 5))                          # median 1 everywhere
    out = window_summary(truth, samples, windows=(2,), levels=(0.95,))
    assert "last2_rmse" in out and "last2_coverage_95" in out
    assert out["last2_rmse"] == pytest.approx(1.0)        # |1 - 0| over the window
