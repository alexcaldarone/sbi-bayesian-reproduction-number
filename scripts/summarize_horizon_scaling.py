#!/usr/bin/env python3
"""Aggregate fixed-horizon runs and create paper-ready scaling figures."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from scripts._common import REPO_ROOT


COLORS = {"bayesflow": "#1f77b4", "cfm": "#ff7f0e", "mcmc": "#2ca02c"}
LABELS = {"bayesflow": "BayesFlow CNN–LSTM–MAF", "cfm": "CFM", "mcmc": "MCMC"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results-root", type=Path,
        default=REPO_ROOT / "results" / "horizon_scaling",
    )
    parser.add_argument(
        "--data-root", type=Path,
        default=REPO_ROOT / "data" / "simulated" / "horizon_scaling",
    )
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument(
        "--mcmc-quantiles", type=Path,
        default=REPO_ROOT / "data" / "raw" / "long_period" / "mcmc_tau_quantiles.csv",
    )
    parser.add_argument("--mcmc-tau", type=float, default=0.025)
    parser.add_argument(
        "--rolling-marginal",
        action="append",
        default=[],
        metavar="LABEL=CSV",
        help=(
            "optional rolling-window marginal CSV to overlay with the direct "
            "T=308 seed-0 analysis; may be supplied more than once"
        ),
    )
    parser.add_argument("--bootstrap-repetitions", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20260731)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.output_dir is None:
        args.output_dir = args.results_root / "summary"
    if args.smoke:
        args.bootstrap_repetitions = min(args.bootstrap_repetitions, 50)
    return args


def setup_style() -> None:
    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "legend.fontsize": 8.5,
        "figure.dpi": 120,
        "savefig.dpi": 220,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.18,
        "grid.linewidth": 0.6,
    })


def save_figure(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path.with_suffix(".png"), bbox_inches="tight")
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def concat_csv(paths: list[Path]) -> pd.DataFrame:
    frames = [pd.read_csv(path) for path in paths if path.exists()]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def _metric_stat(values: np.ndarray, metric: str) -> float:
    finite = values[np.isfinite(values)]
    if not finite.size:
        return float("nan")
    if metric == "rmse":
        return float(np.sqrt(finite.mean()))
    return float(finite.mean())


def hierarchical_metric(
    frame: pd.DataFrame,
    value_column: str,
    metric: str,
    *,
    repetitions: int,
    rng: np.random.Generator,
) -> tuple[float, float]:
    """Estimate and bootstrap SE over training seeds and paired epidemics."""
    pivot = frame.pivot_table(
        index="epidemic_id", columns="training_seed", values=value_column, aggfunc="first"
    )
    estimate = _metric_stat(pivot.to_numpy().reshape(-1), metric)
    if pivot.empty or repetitions < 2:
        return estimate, float("nan")
    values = pivot.to_numpy(dtype=float)
    n_cases, n_seeds = values.shape
    bootstrap = np.empty(repetitions)
    for index in range(repetitions):
        sampled_cases = rng.integers(0, n_cases, size=n_cases)
        sampled_seeds = rng.integers(0, n_seeds, size=n_seeds)
        draw = values[np.ix_(sampled_cases, sampled_seeds)].reshape(-1)
        bootstrap[index] = _metric_stat(draw, metric)
    return estimate, float(np.nanstd(bootstrap, ddof=1))


def aggregate_accuracy(
    per_case: pd.DataFrame,
    *,
    repetitions: int,
    seed: int,
) -> pd.DataFrame:
    if per_case.empty:
        return pd.DataFrame()
    rng = np.random.default_rng(seed)
    metrics = {
        "rmse": ("mse", "rmse"),
        "crps": ("crps", "mean"),
        "coverage90": ("coverage90", "mean"),
        "width90": ("width90", "mean"),
        "nonfinite_rate": ("nonfinite_rate", "mean"),
    }
    records = []
    for keys, group in per_case.groupby(["method", "T", "target", "region"], sort=True):
        method, T, target, region = keys
        for stratum in ("all", "regular", "extinct", "capped"):
            if stratum == "all":
                selected = group
            elif stratum == "regular":
                selected = group[group["status"] == "regular"]
            else:
                selected = group[group[stratum].astype(bool)]
            if selected.empty:
                continue
            for metric, (column, reduction) in metrics.items():
                estimate, standard_error = hierarchical_metric(
                    selected,
                    column,
                    reduction,
                    repetitions=repetitions,
                    rng=rng,
                )
                records.append({
                    "method": method,
                    "T": int(T),
                    "target": target,
                    "region": region,
                    "stratum": stratum,
                    "metric": metric,
                    "estimate": estimate,
                    "standard_error": standard_error,
                    "n_training_seeds": int(selected["training_seed"].nunique()),
                    "n_epidemics": int(selected["epidemic_id"].nunique()),
                })
    return pd.DataFrame(records)


def collect_training(results_root: Path) -> pd.DataFrame:
    rows = []
    for path in sorted((results_root / "models").glob("T*/**/training_metrics.json")):
        payload = json.loads(path.read_text())
        timing = payload["timing"]
        rows.append({
            "method": payload["method"],
            "T": int(payload["T"]),
            "training_seed": int(payload["seed"]),
            "n_dyn": int(payload["n_dyn"]),
            "target_dim": int(payload["target_dim"]),
            "model_construction_seconds": timing["model_construction_seconds"],
            "training_seconds": timing["training_seconds"],
            "data_loading_seconds": timing["data_loading_seconds"],
            "trainable_parameters": payload["trainable_parameters"],
            "peak_gpu_memory_bytes": payload["peak_gpu_memory_bytes"],
            "physical_batch_size": payload["training"]["physical_batch_size"],
            "effective_batch_size": payload["training"]["effective_batch_size"],
            "gpu_name": payload["hardware"].get("gpu_name"),
            "slurm_job_id": payload["hardware"].get("slurm_job_id"),
        })
    return pd.DataFrame(rows)


def collect_simulator(data_root: Path) -> pd.DataFrame:
    rows = []
    for path in sorted(data_root.glob("T*/metadata.json")):
        payload = json.loads(path.read_text())
        for split, status in payload["status"].items():
            rows.append({
                "T": int(payload["T"]),
                "split": split,
                "n": status["n"],
                "simulation_seconds": payload["simulation_seconds"][split],
                **{key: value for key, value in status.items() if key != "n"},
            })
    return pd.DataFrame(rows)


def load_mcmc_quantiles(path: Path, tau: float) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    frame = pd.read_csv(path)
    if {"ql", "median", "qu", "Date", "tau", "quantity"}.issubset(frame):
        numeric_tau = frame["tau"].astype(str).str.replace("tau=", "", regex=False).astype(float)
        frame = frame[np.isclose(numeric_tau, tau)].copy()
        frame["date"] = pd.to_datetime(frame["Date"])
        return frame.rename(columns={"ql": "lower", "median": "center", "qu": "upper"})[
            ["date", "quantity", "lower", "center", "upper"]
        ]
    raise ValueError(f"unrecognized long-period MCMC quantile schema in {path}")


def interval_overlap(lower_a, upper_a, lower_b, upper_b) -> np.ndarray:
    intersection = np.maximum(0.0, np.minimum(upper_a, upper_b) - np.maximum(lower_a, lower_b))
    union = np.maximum(upper_a, upper_b) - np.minimum(lower_a, lower_b)
    return np.divide(intersection, union, out=np.zeros_like(intersection), where=union > 0)


def swiss_agreement(eval_root: Path, mcmc: pd.DataFrame) -> pd.DataFrame:
    rows = []
    if mcmc.empty:
        return pd.DataFrame()
    for path in sorted(eval_root.glob("T0308/**/swiss_quantiles.csv")):
        parts = path.relative_to(eval_root).parts
        method = parts[1]
        training_seed = int(parts[2].replace("seed", ""))
        neural = pd.read_csv(path)
        neural["date"] = pd.to_datetime(neural["date"])
        for target in ("R", "I"):
            reference = mcmc[mcmc["quantity"] == target]
            merged = neural.merge(reference, on="date", how="inner")
            if merged.empty:
                continue
            q50 = merged[f"{target}_q50"].to_numpy(dtype=float)
            center = merged["center"].to_numpy(dtype=float)
            lower = merged[f"{target}_q05"].to_numpy(dtype=float)
            upper = merged[f"{target}_q95"].to_numpy(dtype=float)
            rows.append({
                "method": method,
                "T": 308,
                "training_seed": training_seed,
                "target": target,
                "n_dates": len(merged),
                "median_rmse_vs_mcmc": float(np.sqrt(np.mean((q50 - center) ** 2))),
                "median_mae_vs_mcmc": float(np.mean(np.abs(q50 - center))),
                "mcmc_median_in_neural90": float(np.mean((lower <= center) & (center <= upper))),
                "mean_interval_overlap": float(interval_overlap(
                    lower,
                    upper,
                    merged["lower"].to_numpy(dtype=float),
                    merged["upper"].to_numpy(dtype=float),
                ).mean()),
            })
    return pd.DataFrame(rows)


def mean_se(values: pd.Series) -> tuple[float, float]:
    values = values.dropna().to_numpy(dtype=float)
    if not values.size:
        return float("nan"), float("nan")
    se = np.std(values, ddof=1) / np.sqrt(values.size) if values.size > 1 else float("nan")
    return float(np.mean(values)), float(se)


def aggregate_training_scaling(training: pd.DataFrame) -> pd.DataFrame:
    records = []
    if training.empty:
        return pd.DataFrame()
    metrics = (
        "data_loading_seconds",
        "model_construction_seconds",
        "training_seconds",
        "trainable_parameters",
        "peak_gpu_memory_bytes",
    )
    for (method, T), group in training.groupby(["method", "T"], sort=True):
        record = {
            "method": method,
            "T": int(T),
            "n_training_seeds": int(group["training_seed"].nunique()),
        }
        for metric in metrics:
            mean, standard_error = mean_se(group[metric])
            record[f"{metric}_mean"] = mean
            record[f"{metric}_standard_error"] = standard_error
        records.append(record)
    return pd.DataFrame(records)


def aggregate_inference_timings(timings: pd.DataFrame) -> pd.DataFrame:
    records = []
    if timings.empty:
        return pd.DataFrame()
    for (method, T), group in timings.groupby(["method", "T"], sort=True):
        values = group["seconds_per_dataset"].dropna().to_numpy(dtype=float)
        records.append({
            "method": method,
            "T": int(T),
            "n_training_seeds": int(group["training_seed"].nunique()),
            "n_timing_repetitions": int(len(values)),
            "n_datasets_per_repetition": int(group["n_datasets"].iloc[0]),
            "n_posterior_draws": int(group["n_post"].iloc[0]),
            "n_ode_steps": (
                int(group["n_ode_steps"].dropna().iloc[0])
                if group["n_ode_steps"].notna().any() else np.nan
            ),
            "mean_seconds_per_dataset": float(values.mean()),
            "standard_error_seconds_per_dataset": (
                float(values.std(ddof=1) / np.sqrt(values.size))
                if values.size > 1 else float("nan")
            ),
            "median_seconds_per_dataset": float(np.median(values)),
            "iqr_seconds_per_dataset": float(
                np.quantile(values, 0.75) - np.quantile(values, 0.25)
            ),
        })
    return pd.DataFrame(records)


def plot_accuracy(
    aggregate: pd.DataFrame,
    out_dir: Path,
    *,
    stratum: str = "all",
    stem: str = "accuracy_vs_horizon",
) -> None:
    selected = aggregate[
        (aggregate["region"] == "whole") & (aggregate["stratum"] == stratum)
    ]
    fig, axes = plt.subplots(2, 2, figsize=(9.2, 8.2), sharex=True)
    for row, target in enumerate(("L", "log1p_I")):
        for column, metric in enumerate(("rmse", "coverage90")):
            ax = axes[row, column]
            data = selected[(selected["target"] == target) & (selected["metric"] == metric)]
            for method in ("bayesflow", "cfm"):
                values = data[data["method"] == method].sort_values("T")
                if values.empty:
                    continue
                ax.errorbar(
                    values["T"], values["estimate"], yerr=values["standard_error"],
                    marker="o", capsize=3, color=COLORS[method], label=LABELS[method],
                )
            if metric == "coverage90":
                ax.axhline(0.9, color="0.35", linestyle="--", linewidth=1)
                ax.set_ylim(0, 1)
                ax.set_ylabel("empirical 90% coverage")
            else:
                ax.set_ylabel("posterior-median RMSE")
            ax.set_title(f"{target.replace('_', ' ')}: {metric}")
            ax.set_xlabel("observation length T")
    axes[0, 0].legend(frameon=False)
    fig.tight_layout()
    save_figure(fig, out_dir / "figures" / stem)


def plot_compute(training: pd.DataFrame, timings: pd.DataFrame, out_dir: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(9.2, 8.2), sharex=True)
    panels = (
        (axes[0, 0], "training_seconds", "training time (hours)", 1 / 3600),
        (axes[0, 1], "trainable_parameters", "trainable parameters (millions)", 1e-6),
        (axes[1, 0], "peak_gpu_memory_bytes", "peak GPU memory (GiB)", 1 / 1024**3),
    )
    for ax, column, ylabel, scale in panels:
        for method in ("bayesflow", "cfm"):
            subset = training[training["method"] == method]
            records = []
            for T, group in subset.groupby("T"):
                mean, se = mean_se(group[column])
                records.append((T, mean * scale, se * scale))
            if records:
                values = np.asarray(records)
                ax.errorbar(values[:, 0], values[:, 1], yerr=values[:, 2], marker="o",
                            capsize=3, color=COLORS[method], label=LABELS[method])
        ax.set_ylabel(ylabel)
        ax.set_xlabel("observation length T")
    ax = axes[1, 1]
    for method in ("bayesflow", "cfm"):
        subset = timings[timings["method"] == method]
        records = []
        for T, group in subset.groupby("T"):
            mean, se = mean_se(group["seconds_per_dataset"])
            records.append((T, mean, se))
        if records:
            values = np.asarray(records)
            ax.errorbar(values[:, 0], values[:, 1], yerr=values[:, 2], marker="o",
                        capsize=3, color=COLORS[method], label=LABELS[method])
    ax.set_ylabel("inference time per dataset (seconds)")
    ax.set_xlabel("observation length T")
    axes[0, 0].legend(frameon=False)
    fig.tight_layout()
    save_figure(fig, out_dir / "figures" / "compute_vs_horizon")


def plot_simulator(simulator: pd.DataFrame, out_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    train = simulator[simulator["split"] == "train"]
    for status, color, label in (
        ("extinct", "#4c78a8", "terminal extinction"),
        ("capped", "#e45756", "numerical cap"),
        ("nonfinite", "#7a5195", "non-finite"),
    ):
        values = train.sort_values("T")
        ax.errorbar(
            values["T"],
            100 * values[f"{status}_rate"],
            yerr=100 * values[f"{status}_se"],
            marker="o",
            capsize=3,
            color=color,
            label=label,
        )
    ax.set_xlabel("observation length T")
    ax.set_ylabel("prior-predictive trajectories (%)")
    ax.set_ylim(bottom=0)
    ax.legend(frameon=False)
    fig.tight_layout()
    save_figure(fig, out_dir / "figures" / "simulator_stability_vs_horizon")


def format_dates(ax: plt.Axes) -> None:
    locator = mdates.AutoDateLocator(minticks=4, maxticks=7)
    ax.xaxis.set_major_locator(locator)
    ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))


def load_rolling_marginals(specifications: list[str]) -> dict[str, pd.DataFrame]:
    output = {}
    for specification in specifications:
        if "=" not in specification:
            raise ValueError(
                f"rolling marginal must use LABEL=CSV syntax, got {specification!r}"
            )
        label, raw_path = specification.split("=", 1)
        frame = pd.read_csv(Path(raw_path).expanduser())
        required = {
            "date", "R_q05", "R_q50", "R_q95", "I_q05", "I_q50", "I_q95"
        }
        missing = required.difference(frame.columns)
        if missing:
            raise ValueError(
                f"rolling marginal {raw_path} is missing columns {sorted(missing)}"
            )
        frame["date"] = pd.to_datetime(frame["date"])
        output[label.strip()] = frame
    return output


def plot_swiss_seed(
    eval_root: Path,
    mcmc: pd.DataFrame,
    seed: int,
    path: Path,
) -> bool:
    neural = {}
    for method in ("bayesflow", "cfm"):
        csv_path = eval_root / "T0308" / method / f"seed{seed}" / "swiss_quantiles.csv"
        if not csv_path.exists():
            return False
        frame = pd.read_csv(csv_path)
        frame["date"] = pd.to_datetime(frame["date"])
        neural[method] = frame
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 5.2))
    for ax, target, ylabel in (
        (axes[0], "R", r"effective reproduction number $R_{e,t}$"),
        (axes[1], "I", "latent daily infections"),
    ):
        common_dates = pd.DatetimeIndex(neural["bayesflow"]["date"]).intersection(
            pd.DatetimeIndex(neural["cfm"]["date"])
        )
        reference = mcmc[mcmc["quantity"] == target]
        if not reference.empty:
            common_dates = common_dates.intersection(pd.DatetimeIndex(reference["date"]))
        for method in ("bayesflow", "cfm"):
            frame = neural[method].set_index("date").reindex(common_dates).reset_index()
            ax.fill_between(
                frame["date"], frame[f"{target}_q05"], frame[f"{target}_q95"],
                color=COLORS[method], alpha=0.12,
            )
            ax.plot(frame["date"], frame[f"{target}_q50"], color=COLORS[method],
                    linewidth=1.5, label=LABELS[method])
        if not reference.empty:
            reference = reference.set_index("date").reindex(common_dates).reset_index()
            ax.fill_between(reference["date"], reference["lower"], reference["upper"],
                            color=COLORS["mcmc"], alpha=0.10)
            ax.plot(reference["date"], reference["center"], color=COLORS["mcmc"],
                    linewidth=1.7, label=LABELS["mcmc"])
        ax.set_ylabel(ylabel)
        ax.set_xlabel("date")
        ax.set_box_aspect(1)
        format_dates(ax)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False)
    fig.subplots_adjust(left=0.08, right=0.985, top=0.96, bottom=0.18, wspace=0.24)
    save_figure(fig, path)
    return True


def plot_swiss_rolling_comparison(
    eval_root: Path,
    mcmc: pd.DataFrame,
    rolling: dict[str, pd.DataFrame],
    path: Path,
) -> bool:
    """Optionally compare direct seed-0 posteriors with rolling marginals."""
    if not rolling:
        return False
    direct = {}
    for method in ("bayesflow", "cfm"):
        csv_path = eval_root / "T0308" / method / "seed0" / "swiss_quantiles.csv"
        if not csv_path.exists():
            return False
        frame = pd.read_csv(csv_path)
        frame["date"] = pd.to_datetime(frame["date"])
        direct[method] = frame

    rolling_colors = plt.get_cmap("Dark2").colors
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 5.2))
    for ax, target, ylabel in (
        (axes[0], "R", r"effective reproduction number $R_{e,t}$"),
        (axes[1], "I", "latent daily infections"),
    ):
        common_dates = pd.DatetimeIndex(direct["bayesflow"]["date"]).intersection(
            pd.DatetimeIndex(direct["cfm"]["date"])
        )
        for frame in rolling.values():
            common_dates = common_dates.intersection(pd.DatetimeIndex(frame["date"]))
        reference = mcmc[mcmc["quantity"] == target]
        if not reference.empty:
            common_dates = common_dates.intersection(pd.DatetimeIndex(reference["date"]))
        for method in ("bayesflow", "cfm"):
            frame = direct[method].set_index("date").reindex(common_dates).reset_index()
            ax.plot(
                frame["date"], frame[f"{target}_q50"], color=COLORS[method],
                linewidth=1.5, label=f"{LABELS[method]} direct",
            )
        for index, (label, frame) in enumerate(rolling.items()):
            frame = frame.set_index("date").reindex(common_dates).reset_index()
            ax.plot(
                frame["date"], frame[f"{target}_q50"],
                color=rolling_colors[index % len(rolling_colors)], linestyle="--",
                linewidth=1.2, label=f"{label} rolling",
            )
        if not reference.empty:
            reference = reference.set_index("date").reindex(common_dates).reset_index()
            ax.plot(
                reference["date"], reference["center"], color=COLORS["mcmc"],
                linewidth=1.7, label=LABELS["mcmc"],
            )
        ax.set_ylabel(ylabel)
        ax.set_xlabel("date")
        ax.set_box_aspect(1)
        format_dates(ax)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False)
    fig.subplots_adjust(left=0.08, right=0.985, top=0.96, bottom=0.22, wspace=0.24)
    save_figure(fig, path)
    return True


def plot_recovery_examples(eval_root: Path, T: int, out_dir: Path) -> None:
    roots = {
        method: eval_root / f"T{T:04d}" / method / "seed0" / "examples"
        for method in ("bayesflow", "cfm")
    }
    common = sorted(
        set(path.name for path in roots["bayesflow"].glob("*.npz"))
        & set(path.name for path in roots["cfm"].glob("*.npz"))
    )
    if not common:
        return
    fig, axes = plt.subplots(len(common), 2, figsize=(10.8, 3.0 * len(common)), squeeze=False)
    for row, filename in enumerate(common):
        bundles = {method: np.load(root / filename) for method, root in roots.items()}
        truth_bundle = bundles["bayesflow"]
        for column, (target, truth, transform, ylabel) in enumerate((
            ("L", truth_bundle["L_truth"], np.exp, r"$R_{e,t}$"),
            ("I", truth_bundle["I_truth"], lambda x: x, "infections"),
        )):
            ax = axes[row, column]
            days = np.arange(len(truth))
            ax.plot(days, transform(truth), color="0.1", linewidth=1.4, label="truth")
            for method, bundle in bundles.items():
                samples = transform(bundle[f"{target}_samples"])
                q05, q50, q95 = np.quantile(samples, [0.05, 0.5, 0.95], axis=0)
                ax.fill_between(days, q05, q95, color=COLORS[method], alpha=0.10)
                ax.plot(days, q50, color=COLORS[method], linewidth=1.3, label=LABELS[method])
            ax.set_ylabel(ylabel)
            ax.set_xlabel("latent day")
            ax.set_title(f"epidemic {int(truth_bundle['epidemic_id'])}")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False)
    fig.tight_layout(rect=(0, 0.035, 1, 1))
    save_figure(fig, out_dir / "figures" / f"recovery_examples_T{T:04d}")


def run(args: argparse.Namespace) -> Path:
    setup_style()
    out_dir = args.output_dir.resolve()
    (out_dir / "figures").mkdir(parents=True, exist_ok=True)
    eval_root = args.results_root / "evaluation"

    per_case = concat_csv(sorted(eval_root.glob("T*/**/per_epidemic_metrics.csv")))
    per_run = concat_csv(sorted(eval_root.glob("T*/**/per_run_summary.csv")))
    timings = concat_csv(sorted(eval_root.glob("T*/**/inference_timings.csv")))
    aggregate = aggregate_accuracy(
        per_case,
        repetitions=args.bootstrap_repetitions,
        seed=args.seed,
    )
    training = collect_training(args.results_root)
    training_summary = aggregate_training_scaling(training)
    timing_summary = aggregate_inference_timings(timings)
    simulator = collect_simulator(args.data_root)
    mcmc_quantiles = load_mcmc_quantiles(args.mcmc_quantiles, args.mcmc_tau)
    rolling = load_rolling_marginals(args.rolling_marginal)
    swiss = swiss_agreement(eval_root, mcmc_quantiles)

    per_case.to_csv(out_dir / "per_epidemic_metrics.csv", index=False)
    per_run.to_csv(out_dir / "per_run_summary.csv", index=False)
    aggregate.to_csv(out_dir / "aggregate_accuracy.csv", index=False)
    training.to_csv(out_dir / "training_scaling.csv", index=False)
    training_summary.to_csv(out_dir / "training_scaling_summary.csv", index=False)
    timings.to_csv(out_dir / "inference_timings.csv", index=False)
    timing_summary.to_csv(out_dir / "inference_timing_summary.csv", index=False)
    simulator.to_csv(out_dir / "simulator_status.csv", index=False)
    swiss.to_csv(out_dir / "swiss_summary.csv", index=False)

    if not aggregate.empty:
        plot_accuracy(aggregate, out_dir)
        plot_accuracy(
            aggregate,
            out_dir,
            stratum="regular",
            stem="accuracy_vs_horizon_regular",
        )
    if not training.empty and not timings.empty:
        plot_compute(training, timings, out_dir)
    if not simulator.empty:
        plot_simulator(simulator, out_dir)
    seeds = sorted(per_case["training_seed"].unique()) if not per_case.empty else []
    for seed in seeds:
        if plot_swiss_seed(
            eval_root,
            mcmc_quantiles,
            int(seed),
            out_dir / "figures" / f"swiss_T308_direct_comparison_seed{int(seed)}",
        ) and int(seed) == 0:
            plot_swiss_seed(
                eval_root,
                mcmc_quantiles,
                int(seed),
                out_dir / "figures" / "swiss_T308_direct_comparison",
            )
    plot_swiss_rolling_comparison(
        eval_root,
        mcmc_quantiles,
        rolling,
        out_dir / "figures" / "swiss_T308_direct_vs_rolling",
    )
    for T in (100, 308, 500):
        plot_recovery_examples(eval_root, T, out_dir)

    manifest = {
        "bootstrap_repetitions": args.bootstrap_repetitions,
        "bootstrap_seed": args.seed,
        "mcmc_tau": args.mcmc_tau,
        "rolling_marginals": args.rolling_marginal,
        "n_evaluation_runs": int(per_case[["method", "T", "training_seed"]].drop_duplicates().shape[0])
        if not per_case.empty else 0,
    }
    (out_dir / "summary_config.json").write_text(json.dumps(manifest, indent=2))
    (out_dir / "completed.flag").write_text("complete\n")
    print(f"saved horizon-scaling summary -> {out_dir}")
    return out_dir


def main() -> None:
    run(parse_args())


if __name__ == "__main__":
    main()
