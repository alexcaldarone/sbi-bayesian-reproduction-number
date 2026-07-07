"""Aggregate train_sbi_ou_li runs into one tidy CSV for tables/plots.

For each matched run dir it reads config.json + sbc_ou_li_metrics.json (SBC), the held-out
posterior_test_raw.npz (informativeness — the columns SBC coverage can't give), and the
real-data L posterior vs the cached MCMC R_true (real-data fit). One row per run.

Why informativeness columns: a collapsed embedding returns the prior and still passes SBC with
nominal coverage, so KS/coverage alone cannot tell a working model from a useless one. The
held-out L band width / RMSE and the contraction ratio (band / prior_band) do.

Usage:
  .venv/bin/python -m scripts.aggregate_li_experiments \
      --glob 'results/2026-06-2[78]-*sbi-ou-li*' \
      --out results/summary/transformer_ablation.csv
"""
from __future__ import annotations

import argparse
import glob as globmod
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

LEVELS = ("0.50", "0.80", "0.90", "0.95")


def _safe_json(path: Path):
    try:
        with open(path) as f:
            return json.load(f)
    except Exception:
        return None


def _informativeness(run: Path, sigma, phi):
    """Held-out L band width, median-vs-true RMSE, contraction vs the OU stationary prior."""
    out = {"L_band": np.nan, "L_rmse": np.nan, "contraction": np.nan, "cov80_indist": np.nan}
    npz = run / "posterior_test_raw.npz"
    if not npz.exists():
        return out
    try:
        z = np.load(npz)
        sL, Lt = z["samples_L"], z["L_test"]               # (n_test, n_post, N_DYN), (n_test, N_DYN)
        q10, q50, q90 = (np.percentile(sL, p, axis=1) for p in (10, 50, 90))
        out["L_band"] = float((q90 - q10).mean())
        out["L_rmse"] = float(np.sqrt(np.mean((q50 - Lt) ** 2)))
        out["cov80_indist"] = float(np.mean((Lt >= q10) & (Lt <= q90)))
        if sigma and phi is not None and abs(phi) < 1:
            prior_band = 2 * 1.2816 * math.sqrt(sigma ** 2 / (1 - phi ** 2))
            out["contraction"] = out["L_band"] / prior_band
    except Exception:
        pass
    return out


def _real_data_fit(run: Path, r_true_cache: Path):
    """Real-data L median vs log(R_true): RMSE + reference-in-10-90% coverage over the truth window."""
    out = {"real_L_rmse": np.nan, "real_L_refcov": np.nan, "real_n_ref": np.nan}
    csv = run / "posterior_samples_real_D_L.csv"
    if not csv.exists() or not r_true_cache.exists():
        return out
    try:
        ref = np.asarray(json.load(open(r_true_cache))["R.true"], dtype=float)
        logref = np.log(ref)
        m = len(logref)
        df = pd.read_csv(csv)
        L = df[[c for c in df.columns if c.startswith("day_")]].to_numpy()
        q10, q50, q90 = (np.percentile(L, p, axis=0) for p in (10, 50, 90))
        out["real_L_rmse"] = float(np.sqrt(np.mean((q50[:m] - logref) ** 2)))
        out["real_L_refcov"] = float(np.mean((logref >= q10[:m]) & (logref <= q90[:m])))
        out["real_n_ref"] = int(m)
    except Exception:
        pass
    return out


def _row(run: Path, r_true_cache: Path):
    cfg = _safe_json(run / "config.json")
    met = _safe_json(run / "sbc_ou_li_metrics.json")
    if cfg is None and met is None:
        return None
    cfg = cfg or {}
    emb = cfg.get("embedding") or "cnn_lstm"      # older runs predate the flag -> default cnn_lstm
    sigma, phi = cfg.get("sigma"), cfg.get("phi")
    row = {
        "run": run.name,
        "tag": cfg.get("tag"),
        "embedding": emb,
        "density": cfg.get("density_estimator"),
        "lr": cfg.get("learning_rate"),
        "enc": cfg.get("n_encoder_layers"),
        "cross": cfg.get("n_cross_layers"),
        "observation": cfg.get("observation"),
        "gamma": cfg.get("gamma"),
        "n_sims": cfg.get("n_sims"),
        "sigma": sigma,
        "phi": phi,
        "mean_kind": cfg.get("mean_kind"),
        "seed": cfg.get("seed"),
    }
    if met:
        for blk in ("L", "I"):
            b = met.get(blk, {})
            row[f"{blk}_ks"] = b.get("ks_statistic_ranks_vs_uniform")
            cov = b.get("mean_coverage_per_level", {})
            for lv in LEVELS:
                row[f"{blk}_cov{int(float(lv) * 100)}"] = cov.get(lv)
    row.update(_informativeness(run, sigma, phi))
    row.update(_real_data_fit(run, r_true_cache))
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--glob", nargs="+", required=True,
                   help="one or more shell globs of run dirs, e.g. 'results/*sbi-ou-li*'")
    p.add_argument("--out", default="results/summary/li_experiments.csv")
    p.add_argument("--r-true-cache", default="data/raw/R_true_cache.json")
    args = p.parse_args()

    dirs = sorted({Path(d) for pat in args.glob for d in globmod.glob(pat) if Path(d).is_dir()})
    if not dirs:
        raise SystemExit(f"no run dirs matched: {args.glob}")
    r_true_cache = Path(args.r_true_cache)
    rows = [r for r in (_row(d, r_true_cache) for d in dirs) if r is not None]
    df = pd.DataFrame(rows)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"aggregated {len(df)} runs -> {out}")
    cols = ["run", "embedding", "density", "lr", "enc", "L_ks", "L_band",
            "contraction", "real_L_rmse", "real_L_refcov"]
    with pd.option_context("display.max_columns", None, "display.width", 200):
        print(df[[c for c in cols if c in df.columns]].to_string(index=False))


if __name__ == "__main__":
    main()
