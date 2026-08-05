"""Shared test fixtures and helpers.

Also makes the ``src/`` package importable when running tests without an
editable install (``sbi_bayesianreproductionnumber`` lives under ``src/``).
"""

from __future__ import annotations

import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import numpy as np  # noqa: E402
import pytest  # noqa: E402


@pytest.fixture
def rng():
    """A seeded NumPy Generator for reproducible stochastic tests."""
    return np.random.default_rng(0)


@pytest.fixture
def tmp_ch_csv(tmp_path):
    """Write a small COVID-style CH CSV and return ``(path, info)``.

    Layout matches ``simulator.data._load_ch_series``: columns
    ``geoRegion,datum,entries`` with a contiguous run of CH dates (plus a few
    non-CH rows that must be ignored). ``entries`` increase by day so windows are
    easy to assert against. One CH date in the middle is intentionally absent so a
    window over it triggers the missing-entry assertion.
    """
    import csv
    from datetime import date, timedelta

    start = date(2020, 8, 1)
    n_days = 40
    missing_day = start + timedelta(days=25)  # a hole in the CH series

    path = tmp_path / "ch.csv"
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["geoRegion", "datum", "entries"])
        for k in range(n_days):
            d = start + timedelta(days=k)
            entries = 100.0 + k  # deterministic, strictly increasing
            if d != missing_day:
                writer.writerow(["CH", d.isoformat(), entries])
            # a non-CH row on the same day that must be ignored
            writer.writerow(["ZH", d.isoformat(), 999.0])

    info = {
        "start": start,
        "n_days": n_days,
        "missing_day": missing_day,
        "entries_of": lambda d: 100.0 + (d - start).days,
    }
    return path, info
