"""Statistical model comparison: paired bootstrap, Wilcoxon, compare_results."""

from __future__ import annotations

import numpy as np

from sbi_bayesianreproductionnumber.evaluation.compare import (
    compare_results,
    paired_bootstrap,
    wilcoxon_test,
)
from sbi_bayesianreproductionnumber.evaluation.runner import EvalResult


def test_paired_bootstrap_constant_difference():
    a = np.array([1.0, 1.0, 1.0, 1.0])
    b = np.array([2.0, 2.0, 2.0, 2.0])
    out = paired_bootstrap(a, b, n_boot=200, seed=0)
    assert out["mean_diff"] == -1.0
    assert out["ci_low"] == -1.0 and out["ci_high"] == -1.0   # zero variance
    assert out["n"] == 4


def test_wilcoxon_identical_is_one():
    a = np.arange(10.0)
    assert wilcoxon_test(a, a)["pvalue"] == 1.0


def test_wilcoxon_detects_shift():
    rng = np.random.default_rng(0)
    base = rng.standard_normal(50)
    a = base
    b = base + 1.0                                            # consistently larger
    assert wilcoxon_test(a, b)["pvalue"] < 0.01


def _result(label, rmse_vec):
    return EvalResult(meta={"model_label": label, "dataset_name": "ds"},
                      per_example={"L.rmse": np.asarray(rmse_vec)})


def test_compare_results_vs_baseline():
    base = _result("baseline", [1.0, 1.0, 1.0, 1.0])
    cand = _result("candidate", [0.5, 0.5, 0.5, 0.5])       # better (lower rmse)
    rows = compare_results({"baseline": base, "candidate": cand}, baseline="baseline")
    assert len(rows) == 1
    row = rows[0]
    assert row["model"] == "candidate" and row["metric"] == "L.rmse"
    assert row["mean_diff"] == -0.5                          # candidate - baseline
    assert "wilcoxon_p" in row
