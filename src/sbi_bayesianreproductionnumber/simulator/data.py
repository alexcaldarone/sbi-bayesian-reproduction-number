"""Real Swiss CH detections — loading, STL smoothing, lam0 seed.

Per appendix B (line 196), lambda^0_s is constant = mean(D_{-6..0}) — the 7 days
immediately preceding the analysis window. STL is on the log scale with period 7
(paper main.tex 600-610); a multiplicative re-scaling keeps total counts invariant.
"""

import csv
import warnings
from datetime import date, datetime, timedelta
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


def load_ch_range(
    csv_path: Path, start: date, end: date
) -> tuple[list[date], torch.Tensor]:
    """Return one inclusive, contiguous Swiss detection range with its dates."""
    if end < start:
        raise ValueError("end must not precede start")
    series = _load_ch_series(csv_path)
    dates = [start + timedelta(days=k) for k in range((end - start).days + 1)]
    values = torch.tensor(
        [series.get(day, float("nan")) for day in dates], dtype=torch.float32
    )
    if torch.isnan(values).any():
        missing = [str(day) for day, value in zip(dates, values) if torch.isnan(value)]
        raise ValueError(f"Swiss range has missing observations: {missing[:5]}")
    return dates, values


def compute_lam0_seed(csv_path: Path, window_start: date) -> float:
    """lambda^0_s = mean(D_{-6..0}) — 7 days immediately before window_start."""
    series = _load_ch_series(csv_path)
    pre_dates = [window_start - timedelta(days=k) for k in range(7, 0, -1)]
    return float(np.mean([series[d] for d in pre_dates]))


# --------------------------------------------------------------------------- ECDC (EU)
# Generalised loader for the multi-country ECDC schema
# (data/raw/eu_data.csv: dateRep,day,month,year,cases,deaths,countriesAndTerritories,...).
# Mirrors the CH helpers above but keys on a country column and a DD/MM/YYYY date.


def _load_country_series(
    csv_path: Path,
    country: str,
    *,
    country_col: str = "countriesAndTerritories",
    date_col: str = "dateRep",
    value_col: str = "cases",
    date_fmt: str = "%d/%m/%Y",
    clip_negative: bool = True,
) -> dict[date, float]:
    """{date: cases} for one country. Negative corrections clipped to 0 by default."""
    series: dict[date, float] = {}
    with Path(csv_path).open() as f:
        for r in csv.DictReader(f):
            if r[country_col] != country:
                continue
            try:
                d = datetime.strptime(r[date_col], date_fmt).date()
                v = float(r[value_col]) if r[value_col] not in ("", "NA") else float("nan")
            except (ValueError, KeyError):
                continue
            if clip_negative and v < 0:
                v = 0.0
            series[d] = v
    return series


def load_country_window(
    csv_path: Path,
    country: str,
    window_start: date,
    T: int = _T_DEFAULT,
    *,
    country_col: str = "countriesAndTerritories",
    date_col: str = "dateRep",
    value_col: str = "cases",
    date_fmt: str = "%d/%m/%Y",
    clip_negative: bool = True,
) -> torch.Tensor:
    """Return D over T days from window_start for one ECDC country.

    Missing interior days are linearly interpolated (with a warning); a missing
    endpoint or an unparsable/empty country leaves a NaN, which is asserted away
    (same contract as load_ch_window).
    """
    series = _load_country_series(
        csv_path, country, country_col=country_col, date_col=date_col,
        value_col=value_col, date_fmt=date_fmt, clip_negative=clip_negative,
    )
    window_dates = [window_start + timedelta(days=k) for k in range(T)]
    values = np.array([series.get(d, float("nan")) for d in window_dates], dtype=np.float64)

    nan_mask = np.isnan(values)
    if nan_mask.any() and not nan_mask.all() and not (nan_mask[0] or nan_mask[-1]):
        idx = np.arange(T)
        warnings.warn(
            f"{country}: {int(nan_mask.sum())} missing day(s) in window — "
            "linearly interpolating interior gaps"
        )
        values[nan_mask] = np.interp(idx[nan_mask], idx[~nan_mask], values[~nan_mask])

    D_real_raw = torch.tensor(values, dtype=torch.float32)
    assert not torch.isnan(D_real_raw).any(), (
        f"window for {country} not fully covered (missing endpoint or unknown country)"
    )
    return D_real_raw


def list_eu_countries(
    csv_path: Path, *, country_col: str = "countriesAndTerritories"
) -> list[str]:
    """Sorted unique country names in an ECDC CSV (drives the all-countries loop)."""
    countries: set[str] = set()
    with Path(csv_path).open() as f:
        for r in csv.DictReader(f):
            name = r.get(country_col)
            if name:
                countries.add(name)
    return sorted(countries)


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
