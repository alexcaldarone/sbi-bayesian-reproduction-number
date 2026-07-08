import numpy as np
import pytest

from sbi_bayesianreproductionnumber.evaluation.scripted_metrics import (
    break_window_metrics,
    detection_lag,
    peak_attenuation,
)


def test_detection_lag_down_step_measures_delay():
    truth = np.concatenate([np.full(50, 1.6), np.full(50, 0.7)])
    med = np.concatenate([np.full(55, 1.6), np.full(45, 0.7)])[None, :]  # drops 5 days late
    out = detection_lag(truth, med, change_day=50, direction="down", level_frac=0.5)
    assert out["threshold"] == pytest.approx(1.15)  # 1.6 - 0.5*(1.6-0.7)
    assert out["mean_lag_days"] == 5.0
    assert out["detect_fraction"] == 1.0


def test_detection_lag_up_step():
    truth = np.concatenate([np.full(50, 0.8), np.full(50, 1.6)])
    med = np.concatenate([np.full(53, 0.8), np.full(47, 1.6)])[None, :]
    out = detection_lag(truth, med, change_day=50, direction="up", level_frac=0.5)
    assert out["mean_lag_days"] == 3.0


def test_detection_lag_never_detected_is_none():
    truth = np.concatenate([np.full(50, 1.6), np.full(50, 0.7)])
    med = np.full((3, 100), 1.6)  # never drops
    out = detection_lag(truth, med, change_day=50, direction="down")
    assert out["mean_lag_days"] is None
    assert out["detect_fraction"] == 0.0


def test_detection_lag_rejects_bad_direction():
    with pytest.raises(ValueError):
        detection_lag(np.ones(10), np.ones((1, 10)), change_day=5, direction="sideways")


def test_break_window_metrics_detects_width_inflation():
    N, S, n_t = 8, 60, 127
    change_idx = 77
    rng = np.random.default_rng(0)
    truth = np.zeros((N, n_t))
    samples = rng.normal(size=(N, S, n_t))
    samples[:, :, change_idx] *= 5.0  # blow up uncertainty at the break
    bw = break_window_metrics(truth, samples, change_idx=change_idx, window=10)
    assert len(bw["offsets"]) == len(bw["signed_bias_profile"]) == len(bw["width_profile"])
    assert bw["offsets"][10] == 0  # centred
    assert bw["width_at_break"] > bw["width_baseline"]
    assert bw["width_inflation_ratio"] > 1.5


def test_peak_attenuation_positive_when_underestimated():
    N, S, n_t = 4, 30, 50
    truth = np.zeros((N, n_t))
    truth[:, 25] = 3.0
    samples = np.zeros((N, S, n_t))
    samples[:, :, 25] = 1.0  # median peak 1.0 vs true 3.0
    out = peak_attenuation(truth, samples)
    assert out["true_peak"] == pytest.approx(3.0)
    assert out["peak_attenuation"] == pytest.approx(1.0 - 1.0 / 3.0, abs=1e-6)
