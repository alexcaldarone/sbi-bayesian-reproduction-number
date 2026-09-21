import numpy as np

from sbi_bayesianreproductionnumber.evaluation.metrics import (
    horizon_index,
    per_horizon_metrics,
    right_edge_summary,
)
from sbi_bayesianreproductionnumber.evaluation.metrics import crps_per_day


def test_horizon_index_counts_from_the_right_edge():
    assert list(horizon_index(5)) == [4, 3, 2, 1, 0]


def test_per_horizon_metrics_shapes_and_calibration():
    rng = np.random.default_rng(1)
    N, S, n_dyn = 20, 200, 60
    mu = rng.normal(size=(N, n_dyn))
    truth = mu + rng.normal(size=(N, n_dyn))              # one draw from the same law
    samples = mu[:, None, :] + rng.normal(size=(N, S, n_dyn))
    ph = per_horizon_metrics(truth, samples)

    assert ph["rmse_day"].shape == (n_dyn,)
    assert ph["width90_day"].shape == (n_dyn,)
    assert ph["crps_day"].shape == (n_dyn,)
    assert set(ph["coverage_day"]) == {0.5, 0.8, 0.9, 0.95}
    assert ph["coverage_day"][0.9].shape == (n_dyn,)
    q05, q95 = np.quantile(samples, [0.05, 0.95], axis=1)
    np.testing.assert_allclose(ph["width90_day"], (q95 - q05).mean(axis=0))
    # truth and samples share a law -> well calibrated
    assert abs(ph["coverage_day"][0.9].mean() - 0.9) < 0.05

    re = right_edge_summary(ph)
    assert re["right_edge_horizons"] > 0
    assert np.isfinite(re["right_edge_crps"])


def test_crps_nonnegative_and_rewards_sharpness_at_equal_calibration():
    rng = np.random.default_rng(2)
    N, S, n_t = 5, 400, 3
    truth = np.zeros((N, n_t))
    sharp = rng.normal(scale=0.5, size=(N, S, n_t))       # centred, narrow
    broad = rng.normal(scale=3.0, size=(N, S, n_t))       # centred, wide
    crps_sharp = crps_per_day(truth, sharp).mean()
    crps_broad = crps_per_day(truth, broad).mean()
    assert crps_sharp >= -1e-9
    assert crps_sharp < crps_broad
