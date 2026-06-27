"""Statistical comparison of models on shared, paired per-example metrics.

Because every model is scored on the *same* frozen test set (same cases, same order), the
per-example metric vectors in ``EvalResult.per_example`` are paired across models. This lets us
report not just point differences but uncertainty on them:

* :func:`paired_bootstrap` — bootstrap CI on the mean paired difference ``A - B``.
* :func:`wilcoxon_test`    — Wilcoxon signed-rank p-value (nonparametric paired test).

:func:`compare_results` builds a tidy table comparing each model against a baseline over every
shared per-example metric.
"""

from __future__ import annotations

import numpy as np


def paired_bootstrap(a, b, *, n_boot: int = 10_000, seed: int = 0,
                     alpha: float = 0.05) -> dict:
    """Bootstrap CI for the mean paired difference ``mean(a - b)``.

    ``a``, ``b`` are length-N per-example metric arrays (lower-is-better metrics like rmse:
    a negative ``mean_diff`` means ``a`` beats ``b``).
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    d = a - b
    n = len(d)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = d[idx].mean(axis=1)
    lo, hi = np.quantile(boot_means, [alpha / 2, 1 - alpha / 2])
    return {
        "mean_diff": float(d.mean()),
        "ci_low": float(lo),
        "ci_high": float(hi),
        "n": int(n),
    }


def wilcoxon_test(a, b) -> dict:
    """Wilcoxon signed-rank test on paired per-example metrics; returns statistic + p-value."""
    from scipy.stats import wilcoxon

    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if np.allclose(a, b):
        return {"statistic": float("nan"), "pvalue": 1.0}
    stat, pvalue = wilcoxon(a, b)
    return {"statistic": float(stat), "pvalue": float(pvalue)}


def compare_results(results_by_label: dict, *, baseline: str,
                    tests=("paired_bootstrap", "wilcoxon"),
                    metrics: list[str] | None = None,
                    seed: int = 0) -> list[dict]:
    """Compare every non-baseline model against ``baseline`` over shared per-example metrics.

    ``results_by_label`` maps label -> :class:`EvalResult`. Returns a list of row dicts
    (model, baseline, metric, mean_diff, ci_low, ci_high, wilcoxon_p, n).
    """
    if baseline not in results_by_label:
        raise KeyError(f"baseline {baseline!r} not among results {list(results_by_label)}")
    base = results_by_label[baseline]
    rows: list[dict] = []

    for label, res in results_by_label.items():
        if label == baseline:
            continue
        shared = set(base.per_example) & set(res.per_example)
        keys = sorted(shared if metrics is None else (shared & set(metrics)))
        for metric in keys:
            a = res.per_example[metric]          # candidate model
            b = base.per_example[metric]         # baseline
            if len(a) != len(b):
                continue                         # not paired -> skip
            row = {"model": label, "baseline": baseline, "metric": metric}
            if "paired_bootstrap" in tests:
                row.update(paired_bootstrap(a, b, seed=seed))
            if "wilcoxon" in tests:
                row["wilcoxon_p"] = wilcoxon_test(a, b)["pvalue"]
            rows.append(row)
    return rows


def comparison_dataframe(rows: list[dict]):
    """Convenience: rows -> pandas DataFrame (sorted by metric, model)."""
    import pandas as pd
    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values(["metric", "model"]).reset_index(drop=True)
    return df


__all__ = ["paired_bootstrap", "wilcoxon_test", "compare_results", "comparison_dataframe"]
