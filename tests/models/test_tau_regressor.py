"""Shape/contract tests for the TauRegressor neural point estimator."""

import torch

from sbi_bayesianreproductionnumber.models.neural_point_estimation.tau_regressor import (
    TauRegressor,
)

T = 30


def test_forward_batched_and_unbatched():
    model = TauRegressor(T=T, hidden=16).eval()
    with torch.no_grad():
        out = model(torch.rand(5, T) * 10)
        assert out.shape == (5,)
        scalar = model(torch.rand(T) * 10)
        assert scalar.shape == ()


def test_forward_handles_zeros_without_nan():
    model = TauRegressor(T=T, hidden=16).eval()
    with torch.no_grad():
        out = model(torch.zeros(3, T))  # log1p(0) = 0
    assert torch.isfinite(out).all()
