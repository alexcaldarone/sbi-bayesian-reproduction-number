import numpy as np
import pytest
import torch

from sbi_bayesianreproductionnumber.evaluation.rolling_windows import (
    RollingWindowConfig,
    marginal_crps,
    rolling_marginal_posterior,
)


def _deterministic_sampler(D, n_samples):
    n_dyn = D.numel() + 2
    base = float(D[0]) * 100
    values = torch.arange(n_dyn).float() + base
    return values.repeat(n_samples, 1), (values + 1000).repeat(n_samples, 1)


def test_rolling_update_uses_only_the_later_half():
    config = RollingWindowConfig(window_size=4, stable_days=2, stride=1, k_m=3)
    result = rolling_marginal_posterior(
        torch.arange(6).float(),
        _deterministic_sampler,
        n_samples=3,
        config=config,
    )
    assert result.L_samples_by_day.shape == (8, 3)
    assert result.source_window_start.tolist() == [0, 0, 0, 0, 0, 1, 2, 2]
    assert result.source_local_latent_index.tolist() == [0, 1, 2, 3, 4, 4, 4, 5]
    assert result.warm_start_mask.tolist() == [True, True, True, True, False, False, False, False]
    assert result.nowcast_mask.tolist() == [False] * 6 + [True, True]
    assert result.settled_mask.tolist() == [False] * 4 + [True, True, False, False]
    assert torch.all(result.L_samples_by_day[5] == 104)
    assert torch.all(result.L_samples_by_day[6] == 204)


def test_window_transform_is_local_and_shape_checked():
    seen = []

    def transform(window):
        seen.append(window.clone())
        return window

    rolling_marginal_posterior(
        torch.arange(5).float(),
        _deterministic_sampler,
        n_samples=2,
        config=RollingWindowConfig(window_size=4, stable_days=2, k_m=3),
        window_transform=transform,
    )
    assert len(seen) == 2
    assert seen[0].tolist() == [0, 1, 2, 3]
    assert seen[1].tolist() == [1, 2, 3, 4]


def test_rolling_validation_and_marginal_crps():
    with pytest.raises(ValueError, match="at least 4"):
        rolling_marginal_posterior(
            torch.ones(3),
            _deterministic_sampler,
            n_samples=2,
            config=RollingWindowConfig(window_size=4, stable_days=2, k_m=3),
        )

    truth = np.array([0.0, 1.0])
    exact = np.array([[0.0, 0.0], [1.0, 1.0]])
    assert np.allclose(marginal_crps(truth, exact), 0.0)
