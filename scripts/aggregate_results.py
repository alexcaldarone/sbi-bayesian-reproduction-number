"""Aggregate per-model `summary.csv` rows across many eval runs into one leaderboard.

Each `scripts/evaluate.py` run writes `<run>/<label>/summary.csv` (one row). This collects all
of them — across as many run dirs as you pass — into a single table, adding the dataset/run as
columns so you can pivot model × scenario for the paper.

    .venv/bin/python -m scripts.aggregate_results results/2026-* --out results/leaderboard.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def collect(run_dirs: list[Path]) -> pd.DataFrame:
    frames = []
    for d in run_dirs:
        for summary_csv in sorted(Path(d).rglob("summary.csv")):
            df = pd.read_csv(summary_csv)
            df.insert(0, "run", summary_csv.parent.parent.name)
            frames.append(df)
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("run_dirs", nargs="+", help="eval run dirs (globs expanded by the shell)")
    p.add_argument("--out", default=None, help="write the combined leaderboard CSV here")
    args = p.parse_args()

    df = collect([Path(d) for d in args.run_dirs])
    if df.empty:
        raise SystemExit("no summary.csv files found under the given dirs")

    key_cols = ["run", "model", "dataset"] + [
        c for c in df.columns if c.endswith((".rmse", ".coverage_95", ".sbc_ks_p"))]
    key_cols = [c for c in key_cols if c in df.columns]
    with pd.option_context("display.width", 220, "display.max_columns", None):
        print(df[key_cols].to_string(index=False))

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(args.out, index=False)
        print(f"\nWrote {args.out}  ({len(df)} rows)")


if __name__ == "__main__":
    main()
