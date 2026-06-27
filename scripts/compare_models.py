"""Ad-hoc model comparison on a held-out dataset — a thin CLI over the evaluation framework.

Compares any number of trained models (flows or pickled sbi posteriors) on one frozen dataset,
printing a leaderboard and writing per-model results + figures. For repeatable, config-driven
comparisons (with the paired statistical tests) prefer ``scripts/evaluate.py``.

    .venv/bin/python -m scripts.compare_models --dataset-path data/simulated/li_ou_test \
        --model li_flow=results/<run>/checkpoints/li_flow.pt \
        --model transformer=results/<run>/checkpoints/li_transformer_flow.pt
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import pandas as pd

from _common import REPO_ROOT, make_results_dir, resolve_device


def _resolve(path: str) -> Path:
    p = Path(path)
    return p if p.is_absolute() else REPO_ROOT / p


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset-path", required=True)
    p.add_argument("--model", action="append", default=[], metavar="LABEL=CKPT[:KIND]",
                   help="repeatable; e.g. li_flow=results/run/ckpt.pt or joint=post.pkl:sbi")
    p.add_argument("--n-test", type=int, default=200)
    p.add_argument("--n-post", type=int, default=500)
    p.add_argument("--device", default="auto")
    p.add_argument("--results-dir", default=None)
    p.add_argument("--no-plots", action="store_true")
    args = p.parse_args()

    if not args.model:
        raise SystemExit("pass at least one --model LABEL=CKPT")

    device = resolve_device(args.device)
    results_dir = (Path(args.results_dir) if args.results_dir
                   else make_results_dir(suffix="compare_models"))

    from sbi_bayesianreproductionnumber.evaluation.datasets import from_simulated_dir
    from sbi_bayesianreproductionnumber.evaluation.plots import make_model_figures
    from sbi_bayesianreproductionnumber.evaluation.posteriors import load_posterior
    from sbi_bayesianreproductionnumber.evaluation.runner import Evaluator

    dataset = from_simulated_dir(_resolve(args.dataset_path), max_n=args.n_test)
    print(f"Comparing on {len(dataset)} held-out cases (n_post={args.n_post})")

    evaluator = Evaluator(n_post=args.n_post)
    rows = []
    for spec in args.model:
        label, _, rest = spec.partition("=")
        ckpt, _, kind = rest.partition(":")
        adapter = load_posterior(_resolve(ckpt), kind=kind or "auto", device=device)
        res = evaluator.run(adapter, dataset, model_label=label, checkpoint=ckpt)
        res.to_dir(results_dir / label)
        if not args.no_plots:
            make_model_figures(res, dataset, results_dir / label)
        rows.append(res.summary_row())
        print(f"[{label}] " + "  ".join(
            f"{k}={res.summary[k]:.3f}" for k in res.summary
            if k.endswith((".rmse", ".coverage_95"))))

    pd.DataFrame(rows).to_csv(results_dir / "leaderboard.csv", index=False)
    print(f"\nRun dir: {results_dir}")


if __name__ == "__main__":
    main()
