"""Real Swiss CH detections — loading, STL smoothing, lam0 seed.

Per appendix B (line 196), lambda^0_s is constant = mean(D_{-6..0}) — the 7 days
immediately preceding the analysis window. STL is on the log scale with period 7
(paper main.tex 600-610); a multiplicative re-scaling keeps total counts invariant.
"""

import csv
import warnings
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import torch

from .constants import T as _T_DEFAULT


def _load_ch_series(csv_path: Path) -> dict[date, float]:
    series: dict[date, float] = {}
    with Path(csv_path).open() as f:
        for r in csv.DictReader(f):
            if r["geoRegion"] != "CH":
                continue
            try:
                d = date.fromisoformat(r["datum"])
                e = float(r["entries"]) if r["entries"] not in ("", "NA") else float("nan")
            except (ValueError, KeyError):
                continue
            series[d] = e
    return series


def load_ch_window(csv_path: Path, window_start: date, T: int = _T_DEFAULT) -> torch.Tensor:
    """Return D over T days starting at window_start. Asserts no missing entries."""
    series = _load_ch_series(csv_path)
    window_dates = [window_start + timedelta(days=k) for k in range(T)]
    D_real_raw = torch.tensor(
        [series.get(d, float("nan")) for d in window_dates],
        dtype=torch.float32,
    )
    assert not torch.isnan(D_real_raw).any(), "missing entries in window"
    return D_real_raw


def compute_lam0_seed(csv_path: Path, window_start: date) -> float:
    """lambda^0_s = mean(D_{-6..0}) — 7 days immediately before window_start."""
    series = _load_ch_series(csv_path)
    pre_dates = [window_start - timedelta(days=k) for k in range(7, 0, -1)]
    return float(np.mean([series[d] for d in pre_dates]))


def stl_smooth(D_real_raw: torch.Tensor, period: int = 7) -> tuple[torch.Tensor, str]:
    """STL on log scale, period=7, robust; multiplicative re-scaling to match sums.

    Returns (D_smooth, method_label). Falls back to a centered 7-day MA if
    statsmodels is unavailable.
    """
    try:
        from statsmodels.tsa.seasonal import STL
        log_D = np.log1p(D_real_raw.numpy())
        stl_res = STL(log_D, period=period, robust=True).fit()
        deseason_log = log_D - stl_res.seasonal
        D_smooth_unscaled = np.expm1(deseason_log)
        scale = D_real_raw.numpy().sum() / D_smooth_unscaled.sum()
        return (
            torch.tensor(D_smooth_unscaled * scale, dtype=torch.float32),
            "STL",
        )
    except ImportError:
        pad = 3
        padded = np.pad(D_real_raw.numpy(), pad, mode="reflect")
        warnings.warn("statsmodels not available; falling back to 7-day MA")
        return (
            torch.tensor(
                np.convolve(padded, np.ones(2 * pad + 1) / (2 * pad + 1), mode="valid"),
                dtype=torch.float32,
            ),
            "7-day MA (statsmodels not installed)",
        )
