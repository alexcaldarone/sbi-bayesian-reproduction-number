"""Tests for real-data loading, lam0 seed, and STL smoothing."""

from datetime import timedelta

import pytest
import torch

from sbi_bayesianreproductionnumber.simulator.data import (
    compute_lam0_seed,
    load_ch_range,
    load_ch_window,
    stl_smooth,
)


def test_load_ch_window_returns_requested_values(tmp_ch_csv):
    path, info = tmp_ch_csv
    T = 10
    D = load_ch_window(path, window_start=info["start"], T=T)
    assert isinstance(D, torch.Tensor)
    assert D.dtype == torch.float32
    assert D.shape == (T,)
    # entries = 100 + day_offset; non-CH (ZH=999) rows must be ignored
    expected = [info["entries_of"](info["start"] + timedelta(days=k)) for k in range(T)]
    assert torch.allclose(D, torch.tensor(expected, dtype=torch.float32))


def test_load_ch_range_is_inclusive_and_returns_dates(tmp_ch_csv):
    path, info = tmp_ch_csv
    end = info["start"] + timedelta(days=4)
    dates, D = load_ch_range(path, info["start"], end)
    assert dates[0] == info["start"]
    assert dates[-1] == end
    assert D.tolist() == [100, 101, 102, 103, 104]


def test_load_ch_window_missing_entry_asserts(tmp_ch_csv):
    path, info = tmp_ch_csv
    # window starting 5 days before the hole, length 10, straddles the missing day
    window_start = info["missing_day"] - timedelta(days=5)
    with pytest.raises(AssertionError):
        load_ch_window(path, window_start=window_start, T=10)


def test_compute_lam0_seed_is_mean_of_prior_week(tmp_ch_csv):
    path, info = tmp_ch_csv
    window_start = info["start"] + timedelta(days=9)
    got = compute_lam0_seed(path, window_start)
    expected = sum(
        info["entries_of"](window_start - timedelta(days=k)) for k in range(7, 0, -1)
    ) / 7.0
    assert got == pytest.approx(expected)


def test_stl_smooth_preserves_length_and_total(tmp_ch_csv):
    path, info = tmp_ch_csv
    raw = load_ch_window(path, window_start=info["start"], T=20)
    smooth, label = stl_smooth(raw, period=7)
    assert smooth.shape == raw.shape
    assert label in ("STL", "7-day MA (statsmodels not installed)")
    if label == "STL":
        # multiplicative rescaling keeps the total invariant
        assert float(smooth.sum()) == pytest.approx(float(raw.sum()), rel=1e-4)
