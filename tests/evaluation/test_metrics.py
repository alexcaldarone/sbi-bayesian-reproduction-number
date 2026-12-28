"""Tests for evaluation metrics and per-timestep trajectory coverage."""

import numpy as np
import torch

from sbi_bayesianreproductionnumber.evaluation.metrics import (
    per_time_coverage,
)


def test_coverage_per_t_all_inside_is_one():
    truth = np.ones((2, 4))
    samples = np.broadcast_to(truth[:, None, :], (2, 50, 4)).copy()
    out = per_time_coverage(torch.tensor(truth), samples, levels=(0.5, 0.9, 0.95))
    assert set(out) == {0.5, 0.9, 0.95}
    for lev, arr in out.items():
        assert arr.shape == (4,)
        assert np.allclose(arr, 1.0)


def test_coverage_per_t_truth_outside_is_zero():
    rng = np.random.default_rng(0)
    samples = rng.standard_normal((2, 200, 4))          # centered near 0
    truth = np.full((2, 4), 100.0)                       # far outside the band
    out = per_time_coverage(torch.tensor(truth), samples, levels=(0.9,))
    assert np.allclose(out[0.9], 0.0)
