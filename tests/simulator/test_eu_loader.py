"""Tests for the ECDC multi-country loader (load_country_window, list_eu_countries)."""

import csv
import warnings
from datetime import date, timedelta

import pytest
import torch

from sbi_bayesianreproductionnumber.simulator.data import (
    list_eu_countries,
    load_country_window,
)


@pytest.fixture
def tmp_eu_csv(tmp_path):
    """Write a small ECDC-style CSV and return ``(path, info)``.

    Layout matches ``simulator.data._load_country_series``: ECDC columns with
    ``dateRep`` in DD/MM/YYYY and one row per country-day. ``cases`` increase by
    day so windows are easy to assert against. Quirks baked in for the tests:

    - ``Germany``: contiguous run; one interior day's cases are negative (a
      correction) so clipping can be checked; one interior day is *absent* so
      interpolation can be checked.
    - ``Austria``: a short run that does not cover the late window (endpoint hole).
    """
    countries = {"Germany": 50, "Austria": 10, "Czechia": 5}  # base offsets
    start = date(2020, 8, 1)
    n_days = 40
    missing_day = start + timedelta(days=20)        # absent interior Germany day
    negative_day = start + timedelta(days=10)       # negative correction -> clip to 0

    header = ["dateRep", "day", "month", "year", "cases", "deaths",
              "countriesAndTerritories", "geoId", "countryterritoryCode",
              "popData2020", "continentExp"]

    path = tmp_path / "eu.csv"
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        for country, base in countries.items():
            run = 12 if country == "Austria" else n_days  # Austria stops early
            for k in range(run):
                d = start + timedelta(days=k)
                if country == "Germany" and d == missing_day:
                    continue  # leave a hole to interpolate
                cases = float(base + k)
                if country == "Germany" and d == negative_day:
                    cases = -7.0  # correction day -> should clip to 0
                # ECDC writes rows newest-first; emulate that to exercise sorting.
                writer.writerow([d.strftime("%d/%m/%Y"), d.day, d.month, d.year,
                                 cases, 0, country, "XX", "XXX", 1000, "Europe"])

    info = {
        "start": start,
        "n_days": n_days,
        "missing_day": missing_day,
        "negative_day": negative_day,
        "cases_of": lambda country, d: float(countries[country] + (d - start).days),
        "countries": sorted(countries),
    }
    return path, info


def test_window_length_dtype_and_order(tmp_eu_csv):
    path, info = tmp_eu_csv
    T = 8
    D = load_country_window(path, "Germany", info["start"], T=T)
    assert isinstance(D, torch.Tensor)
    assert D.dtype == torch.float32
    assert D.shape == (T,)
    # values are base(50) + day_offset, ascending — confirms sort + alignment
    expected = [info["cases_of"]("Germany", info["start"] + timedelta(days=k))
                for k in range(T)]
    assert torch.allclose(D, torch.tensor(expected, dtype=torch.float32))


def test_negative_cases_are_clipped_to_zero(tmp_eu_csv):
    path, info = tmp_eu_csv
    # window straddling the negative correction day
    window_start = info["negative_day"] - timedelta(days=3)
    D = load_country_window(path, "Germany", window_start, T=7)
    assert (D >= 0).all()
    neg_idx = (info["negative_day"] - window_start).days
    assert float(D[neg_idx]) == pytest.approx(0.0)


def test_clip_negative_can_be_disabled(tmp_eu_csv):
    path, info = tmp_eu_csv
    window_start = info["negative_day"] - timedelta(days=3)
    D = load_country_window(path, "Germany", window_start, T=7, clip_negative=False)
    neg_idx = (info["negative_day"] - window_start).days
    assert float(D[neg_idx]) == pytest.approx(-7.0)


def test_missing_interior_day_is_interpolated(tmp_eu_csv):
    path, info = tmp_eu_csv
    window_start = info["missing_day"] - timedelta(days=2)
    with pytest.warns(UserWarning, match="missing day"):
        D = load_country_window(path, "Germany", window_start, T=5)
    assert not torch.isnan(D).any()
    miss_idx = (info["missing_day"] - window_start).days
    # linear interpolation between the two neighbours of a strictly-increasing run
    neighbour_mean = 0.5 * (float(D[miss_idx - 1]) + float(D[miss_idx + 1]))
    assert float(D[miss_idx]) == pytest.approx(neighbour_mean)


def test_uncovered_window_raises(tmp_eu_csv):
    path, info = tmp_eu_csv
    # Austria's series stops at day 11; a late window has a missing endpoint
    window_start = info["start"] + timedelta(days=30)
    with pytest.raises(AssertionError):
        load_country_window(path, "Austria", window_start, T=10)


def test_unknown_country_raises(tmp_eu_csv):
    path, _ = tmp_eu_csv
    with pytest.raises(AssertionError):
        load_country_window(path, "Atlantis", date(2020, 8, 1), T=5)


def test_list_eu_countries_sorted_unique(tmp_eu_csv):
    path, info = tmp_eu_csv
    assert list_eu_countries(path) == info["countries"]


def test_fully_covered_window_does_not_warn(tmp_eu_csv):
    path, info = tmp_eu_csv
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # any warning fails the test
        D = load_country_window(path, "Germany", info["start"], T=5)
    assert D.shape == (5,)
