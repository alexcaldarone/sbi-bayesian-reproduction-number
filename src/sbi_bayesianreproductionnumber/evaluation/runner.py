"""The evaluation runner: score one model on one frozen dataset into a stable result object.

``Evaluator.run(adapter, dataset, ...)`` draws ``n_post`` posterior paths for every test case,
derives the standard target *views* (``L``, ``R = exp(L)``, ``I``, ``log1p_I``, ``tau2``) for
whichever the model produces *and* the dataset has truth for, then applies the requested metrics.
It returns an :class:`EvalResult` with three dictionaries:

* ``summary``    — flat ``{f"{view}.{metric}": float}`` scalars (one leaderboard row).
* ``curves``     — ``{f"{view}.coverage_{pct}": (n_t,)}`` per-time arrays (figures).
* ``per_example``— ``{f"{view}.{metric}": (N,)}`` arrays for paired statistical comparison.

The raw posterior view samples and SBC ranks are retained on the result for plotting and written
to ``posterior_test_raw.npz`` by ``to_dir``.
"""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np

from . import metrics as M
from .datasets import EvalDataset
from .posteriors import PosteriorAdapter

DEFAULT_LEVELS = (0.5, 0.8, 0.9, 0.95)
DEFAULT_METRICS = ("point_summary", "per_time_coverage", "sbc")
DEFAULT_TARGETS = ("L", "R", "I", "log1p_I", "tau2")


def _git_sha() -> str | None:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=Path(__file__).resolve().parent, stderr=subprocess.DEVNULL,
        ).decode().strip()
    except Exception:  # noqa: BLE001 - best effort provenance
        return None


@dataclass
class EvalResult:
    meta: dict
    summary: dict[str, float] = field(default_factory=dict)
    curves: dict[str, np.ndarray] = field(default_factory=dict)
    per_example: dict[str, np.ndarray] = field(default_factory=dict)
    samples: dict[str, np.ndarray] = field(default_factory=dict)   # view -> (N, S, n_t)
    ranks: dict[str, np.ndarray] = field(default_factory=dict)     # view -> (N, n_t)

    @property
    def label(self) -> str:
        return self.meta.get("model_label", "model")

    def summary_row(self) -> dict:
        """Flat dict for the leaderboard: identifying columns + all summary scalars."""
        return {
            "model": self.label,
            "kind": self.meta.get("model_kind"),
            "dataset": self.meta.get("dataset_name"),
            **self.summary,
        }

    def to_dir(self, out_dir, *, save_samples: bool = True) -> Path:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        with (out_dir / "metrics.json").open("w") as f:
            json.dump({
                "meta": self.meta,
                "summary": self.summary,
                "curves": {k: np.asarray(v).tolist() for k, v in self.curves.items()},
            }, f, indent=2, default=str)

        # one-row leaderboard fragment
        import csv
        row = self.summary_row()
        with (out_dir / "summary.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(row))
            w.writeheader()
            w.writerow(row)

        if self.curves:
            n_t = len(next(iter(self.curves.values())))
            with (out_dir / "coverage_per_time.csv").open("w", newline="") as f:
                fields = ["t", *self.curves]
                w = csv.DictWriter(f, fieldnames=fields)
                w.writeheader()
                for t in range(n_t):
                    w.writerow({"t": t, **{k: float(v[t]) for k, v in self.curves.items()}})

        if save_samples and self.samples:
            np.savez_compressed(
                out_dir / "posterior_test_raw.npz",
                **{f"samples_{k}": v for k, v in self.samples.items()},
                **{f"ranks_{k}": v for k, v in self.ranks.items()},
            )
        return out_dir


def _derive_views(samples: dict, dataset: EvalDataset) -> dict[str, tuple]:
    """Map adapter outputs + dataset truth to {view: (truth (N, n_t), samples (N, S, n_t))}."""
    views: dict[str, tuple] = {}
    if "L" in samples and dataset.L is not None:
        L_t = dataset.L_np
        views["L"] = (L_t, samples["L"])
        views["R"] = (np.exp(L_t), np.exp(samples["L"]))
    if "I" in samples and dataset.I is not None:
        I_t = dataset.I_np
        views["I"] = (I_t, samples["I"])
        views["log1p_I"] = (np.log1p(np.clip(I_t, 0.0, None)),
                            np.log1p(np.clip(samples["I"], 0.0, None)))
    if "tau2" in samples and dataset.theta is not None:
        tau2_t = dataset.theta.cpu().numpy()[:, 0:1]              # (N, 1)
        views["tau2"] = (tau2_t, samples["tau2"][:, :, None])
    return views


class Evaluator:
    """Score a :class:`PosteriorAdapter` on an :class:`EvalDataset`."""

    def __init__(self, *, levels=DEFAULT_LEVELS, n_post: int = 1000, seed: int = 0,
                 windows=(7, 14, 28), window_anchor: int | None = None):
        self.levels = tuple(levels)
        self.n_post = n_post
        self.seed = seed
        self.windows = tuple(windows)
        self.window_anchor = window_anchor

    def run(self, adapter: PosteriorAdapter, dataset: EvalDataset, *,
            model_label: str, metrics=DEFAULT_METRICS, targets=DEFAULT_TARGETS,
            checkpoint: str | None = None) -> EvalResult:
        import torch
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)

        raw = adapter.sample_paths_batch(dataset.D, self.n_post)
        views = _derive_views(raw, dataset)
        wanted = [t for t in targets if t in views]

        meta = {
            "model_label": model_label,
            "model_kind": adapter.kind,
            "checkpoint": str(checkpoint) if checkpoint else None,
            "dataset_name": dataset.name,
            "n_post": self.n_post,
            "n_test": len(dataset),
            "seed": self.seed,
            "levels": list(self.levels),
            "targets": wanted,
            "metrics": list(metrics),
            "git_sha": _git_sha(),
            "created_at": datetime.now().isoformat(),
        }
        result = EvalResult(meta=meta)

        for view in wanted:
            truth, samp = views[view]
            result.samples[view] = samp

            if "point_summary" in metrics:
                summ, pe = M.point_summary(truth, samp, levels=self.levels, per_example=True)
                result.summary.update({f"{view}.{k}": v for k, v in summ.items()})
                result.per_example.update({f"{view}.{k}": v for k, v in pe.items()})

            if "window_summary" in metrics and view in ("R", "log1p_I", "L", "I"):
                ws = M.window_summary(truth, samp, windows=self.windows,
                                      anchor=self.window_anchor, levels=(0.95,))
                result.summary.update({f"{view}.{k}": v for k, v in ws.items()})

            if "per_time_coverage" in metrics:
                cov = M.per_time_coverage(truth, samp, levels=self.levels)
                for lev, arr in cov.items():
                    result.curves[f"{view}.coverage_{M._pct(lev)}"] = arr
                    result.summary[f"{view}.mean_coverage_{M._pct(lev)}"] = float(arr.mean())

            if "sbc" in metrics:
                ranks = M.sbc_ranks(truth, samp)
                result.ranks[view] = ranks
                stat, pval = M.sbc_rank_ks(ranks, self.n_post)
                result.summary[f"{view}.sbc_ks_stat"] = stat
                result.summary[f"{view}.sbc_ks_p"] = pval

            if "crossing_lag" in metrics and view == "L":
                lag = M.crossing_lag(truth, samp)
                if lag is not None:
                    result.summary["L.crossing_lag_days"] = lag

        return result


__all__ = ["Evaluator", "EvalResult", "DEFAULT_LEVELS", "DEFAULT_METRICS", "DEFAULT_TARGETS"]
