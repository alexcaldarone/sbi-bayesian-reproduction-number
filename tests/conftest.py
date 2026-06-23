"""Shared test fixtures and helpers.

Also makes the ``src/`` package importable when running tests without an
editable install (``sbi_bayesianreproductionnumber`` lives under ``src/``).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

from sbi_bayesianreproductionnumber.simulator.constants import N_DYN  # noqa: E402


@pytest.fixture
def rng():
    """A seeded NumPy Generator for reproducible stochastic tests."""
    return np.random.default_rng(0)


@pytest.fixture
def tmp_dataset_dir(tmp_path):
    """Write a tiny simulated-dataset dir (epidemics.csv + metadata.json).

    Returns ``(dir_path, info)`` where ``info`` records the shapes/values written
    so tests can assert against them. Includes ``L_*`` columns.
    """
    n, t, n_dyn = 4, 5, 7
    lam0_seed = 123.5
    header = (
        ["tau2", "log_R0"]
        + [f"L_{i}" for i in range(n_dyn)]
        + [f"D_{i}" for i in range(t)]
    )
    rng = np.random.default_rng(1)
    rows = []
    for _ in range(n):
        tau2 = float(rng.uniform(1e-4, 1e-2))
        log_R0 = float(rng.normal())
        L = rng.normal(size=n_dyn)
        D = rng.integers(0, 50, size=t)
        rows.append([tau2, log_R0, *L.tolist(), *D.tolist()])

    dir_path = tmp_path / "dataset"
    dir_path.mkdir()
    lines = [",".join(header)]
    lines += [",".join(str(v) for v in row) for row in rows]
    (dir_path / "epidemics.csv").write_text("\n".join(lines) + "\n")
    (dir_path / "metadata.json").write_text(
        json.dumps({"lam0_seed": lam0_seed, "note": "tiny test dataset"})
    )
    info = {"n": n, "T": t, "n_dyn": n_dyn, "lam0_seed": lam0_seed}
    return dir_path, info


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


class FakePosterior:
    """Minimal stand-in for an sbi posterior over the joint (L, τ²) target.

    ``sample((n,), x=...)`` returns a deterministic ``(n, N_DYN + 1)`` float tensor
    laid out as ``[L_0..L_{N_DYN-1}, τ²]`` with τ² > 0 in the last column. Accepts
    (and ignores) extra kwargs such as ``show_progress_bars``.
    """

    def __init__(self, seed: int = 0):
        self.seed = seed

    def sample(self, shape, x=None, **kwargs):
        n = shape[0]
        g = torch.Generator().manual_seed(self.seed)
        L = torch.randn(n, N_DYN, generator=g)
        tau2 = torch.rand(n, generator=g) * 0.01 + 1e-4  # τ² in (0, ~0.01]
        return torch.cat([L, tau2.unsqueeze(1)], dim=1)


@pytest.fixture
def fake_posterior():
    return FakePosterior(seed=0)
