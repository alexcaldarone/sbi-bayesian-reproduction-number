"""Evaluator + EvalResult: schema stability and the standard output files."""

from __future__ import annotations

import json

import numpy as np
import torch

from sbi_bayesianreproductionnumber.evaluation.datasets import EvalDataset
from sbi_bayesianreproductionnumber.evaluation.posteriors import PosteriorAdapter
from sbi_bayesianreproductionnumber.evaluation.runner import Evaluator
from sbi_bayesianreproductionnumber.simulator.constants import N_DYN, T


class _FakeLIAdapter(PosteriorAdapter):
    """Deterministic (L, I) adapter — draws are independent of D (schema test)."""

    targets = {"L", "I"}
    kind = "fake_li"

    def __init__(self, seed: int = 0):
        self.rng = np.random.default_rng(seed)

    def sample_paths(self, D, n):
        return {
            "L": self.rng.standard_normal((n, N_DYN)).astype("float32"),
            "I": np.abs(self.rng.standard_normal((n, N_DYN))).astype("float32"),
        }


def _dataset(n=3):
    rng = np.random.default_rng(1)
    return EvalDataset(
        name="fake",
        D=torch.zeros(n, T),
        L=torch.tensor(rng.standard_normal((n, N_DYN)), dtype=torch.float32),
        I=torch.tensor(np.abs(rng.standard_normal((n, N_DYN))), dtype=torch.float32),
        theta=torch.tensor(rng.uniform(1e-3, 1e-2, size=(n, 2)), dtype=torch.float32),
    )


def test_evaluator_produces_expected_schema():
    ds = _dataset(n=3)
    ev = Evaluator(levels=(0.5, 0.95), n_post=20, seed=0)
    res = ev.run(_FakeLIAdapter(), ds, model_label="fake",
                 metrics=("point_summary", "per_time_coverage", "sbc",
                          "window_summary", "crossing_lag"),
                 targets=("L", "R", "I", "log1p_I", "tau2"))

    # tau2 has dataset truth but the adapter does not produce it -> not evaluated
    assert set(res.meta["targets"]) == {"L", "R", "I", "log1p_I"}

    # summary scalars (namespaced) for derived views
    for key in ("L.rmse", "R.coverage_95", "L.sbc_ks_p", "L.mean_coverage_50",
                "R.last7_rmse"):
        assert key in res.summary, key

    # curves are per-time arrays
    assert res.curves["L.coverage_50"].shape == (N_DYN,)
    # per-example arrays length N (for paired comparison)
    assert res.per_example["L.rmse"].shape == (3,)
    # raw samples + ranks retained
    assert res.samples["R"].shape == (3, 20, N_DYN)
    assert res.ranks["L"].shape == (3, N_DYN)


def test_eval_result_to_dir(tmp_path):
    ds = _dataset(n=2)
    res = Evaluator(levels=(0.9,), n_post=10).run(
        _FakeLIAdapter(), ds, model_label="m1")
    out = res.to_dir(tmp_path / "m1")

    assert (out / "metrics.json").exists()
    assert (out / "summary.csv").exists()
    assert (out / "coverage_per_time.csv").exists()
    assert (out / "posterior_test_raw.npz").exists()

    meta = json.loads((out / "metrics.json").read_text())
    assert meta["meta"]["model_label"] == "m1"
    assert meta["summary"]["L.rmse"] >= 0
    row = res.summary_row()
    assert row["model"] == "m1" and row["dataset"] == "fake"
