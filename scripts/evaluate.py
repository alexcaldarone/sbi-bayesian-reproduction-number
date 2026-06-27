"""Config-driven model comparison — the framework entry point.

Scores every model listed in an eval config on one frozen dataset with identical metrics and
settings, then writes, into one timestamped run dir:

    <run>/<label>/metrics.json, summary.csv, coverage_per_time.csv, posterior_test_raw.npz,
                  plots/*.png            (per model: recovery grids, coverage, SBC ranks)
    <run>/leaderboard.csv               (one row per model — the paper table)
    <run>/model_comparison.csv          (paired bootstrap CI + Wilcoxon vs the baseline)
    <run>/eval_config.json              (resolved config for provenance)

Run as a module so `scripts._common` resolves:
    .venv/bin/python -m scripts.evaluate --config configs/evaluation/li_compare.yaml
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import pandas as pd

from _common import REPO_ROOT, load_yaml, make_timestamped_dir, resolve_device


def _resolve(path: str) -> Path:
    p = Path(path)
    return p if p.is_absolute() else REPO_ROOT / p


def _load_dataset(cfg: dict):
    from sbi_bayesianreproductionnumber.evaluation.datasets import from_simulated_dir, real_ch
    ds_cfg = cfg["dataset"]
    if "real_ch" in ds_cfg:
        return real_ch(**(ds_cfg["real_ch"] or {}))
    return from_simulated_dir(_resolve(ds_cfg["path"]), max_n=ds_cfg.get("max_n"),
                              name=ds_cfg.get("name"))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--results-dir", default=None)
    p.add_argument("--n-post", type=int, default=None, help="override config n_post")
    p.add_argument("--max-n", type=int, default=None, help="override dataset max_n")
    p.add_argument("--no-plots", action="store_true")
    args = p.parse_args()

    cfg = load_yaml(args.config)
    if args.n_post is not None:
        cfg["n_post"] = args.n_post
    if args.max_n is not None:
        cfg.setdefault("dataset", {})["max_n"] = args.max_n

    device = resolve_device(cfg.get("device"))
    run_dir = (Path(args.results_dir) if args.results_dir
               else make_timestamped_dir("results", suffix=cfg.get("name", "eval")))
    run_dir.mkdir(parents=True, exist_ok=True)
    make_plots = cfg.get("plots", True) and not args.no_plots

    from sbi_bayesianreproductionnumber.evaluation.compare import (
        comparison_dataframe,
        compare_results,
    )
    from sbi_bayesianreproductionnumber.evaluation.plots import (
        make_model_figures,
        plot_real_recovery,
    )
    from sbi_bayesianreproductionnumber.evaluation.posteriors import load_posterior
    from sbi_bayesianreproductionnumber.evaluation.runner import (
        DEFAULT_METRICS,
        DEFAULT_TARGETS,
        Evaluator,
    )

    dataset = _load_dataset(cfg)
    print(f"Dataset '{dataset.name}': N={len(dataset)}  truth={sorted(dataset.available_truth)}"
          f"  real={dataset.is_real}")

    evaluator = Evaluator(
        levels=tuple(cfg.get("levels", (0.5, 0.8, 0.9, 0.95))),
        n_post=int(cfg.get("n_post", 1000)),
        seed=int(cfg.get("seed", 0)),
        windows=tuple(cfg.get("windows", (7, 14, 28))),
        window_anchor=cfg.get("window_anchor"),
    )
    metrics = tuple(cfg.get("metrics", DEFAULT_METRICS))
    targets = tuple(cfg.get("targets", DEFAULT_TARGETS))

    results: dict = {}
    rows: list[dict] = []
    real_metrics: dict = {}
    for spec in cfg["models"]:
        label = spec["label"]
        ckpt = _resolve(spec["checkpoint"])
        print(f"\n=== {label} ({ckpt.name}) ===")
        adapter = load_posterior(ckpt, kind=spec.get("kind", "auto"), device=device)

        if dataset.is_real:
            samples = adapter.sample_paths_batch(dataset.D, evaluator.n_post)
            rm = plot_real_recovery(samples, dataset, run_dir / label, label=label)
            real_metrics[label] = rm
            print(f"  real-data metrics: {rm}")
            continue

        res = evaluator.run(adapter, dataset, model_label=label, metrics=metrics,
                            targets=targets, checkpoint=str(ckpt))
        res.to_dir(run_dir / label)
        results[label] = res
        rows.append(res.summary_row())
        if make_plots:
            make_model_figures(res, dataset, run_dir / label)
        head = {k: round(v, 4) for k, v in res.summary.items()
                if k.endswith((".rmse", ".coverage_95", ".sbc_ks_p"))}
        print(f"  {head}")

    if dataset.is_real:
        with (run_dir / "real_metrics.json").open("w") as f:
            json.dump(real_metrics, f, indent=2)
        print(f"\nRun dir: {run_dir}")
        return

    leaderboard = pd.DataFrame(rows)
    leaderboard.to_csv(run_dir / "leaderboard.csv", index=False)
    print("\n=== leaderboard ===")
    key_cols = ["model"] + [c for c in leaderboard.columns
                            if c.endswith((".rmse", ".coverage_95", ".sbc_ks_p"))]
    with pd.option_context("display.width", 200, "display.max_columns", None):
        print(leaderboard[key_cols].to_string(index=False))

    cmp_cfg = cfg.get("compare")
    if cmp_cfg and len(results) > 1:
        cmp_rows = compare_results(
            results, baseline=cmp_cfg["baseline"],
            tests=tuple(cmp_cfg.get("tests", ("paired_bootstrap", "wilcoxon"))),
            metrics=cmp_cfg.get("metrics"), seed=int(cfg.get("seed", 0)))
        comparison_dataframe(cmp_rows).to_csv(run_dir / "model_comparison.csv", index=False)
        print(f"\nWrote model_comparison.csv ({len(cmp_rows)} rows vs "
              f"baseline '{cmp_cfg['baseline']}')")

    with (run_dir / "eval_config.json").open("w") as f:
        json.dump(cfg, f, indent=2, default=str)
    print(f"\nRun dir: {run_dir}")


if __name__ == "__main__":
    main()
