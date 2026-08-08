"""Paper figures for fixed-horizon scaling."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import shutil

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sbi_bayesianreproductionnumber.evaluation.publication import (
    BAYESFLOW_COLOR,
    CFM_COLOR,
    MCMC_COLOR,
    TRUTH_COLOR,
    apply_publication_style,
    format_date_axis,
    save_pdf,
)


METHODS = (
    ("bayesflow", "BayesFlow CNN–LSTM–MAF", BAYESFLOW_COLOR),
    ("cfm", "CFM", CFM_COLOR),
)
PAPER_FIGSIZES = {
    "swiss": (769.494 / 72, 565.824 / 72),
    "accuracy": (654.137 / 72, 580.903 / 72),
    "compute": (654.137 / 72, 580.324 / 72),
    "recovery": (777.103 / 72, 917.309 / 72),
}
PAPER_RECOVERY_ROWS = 5


def _rows(path: Path) -> list[dict[str, str]]:
    with path.open() as handle:
        return list(csv.DictReader(handle))


def _selected(
    rows: list[dict[str, str]], target: str, metric: str, method: str
) -> list[dict[str, str]]:
    return sorted(
        [
            row for row in rows
            if row["target"] == target
            and row["metric"] == metric
            and row["method"] == method
        ],
        key=lambda row: int(row["T"]),
    )


def plot_accuracy(output: Path) -> Path:
    rows = _rows(output / "horizon_metrics.csv")
    fig, axes = plt.subplots(
        2, 2, figsize=PAPER_FIGSIZES["accuracy"], sharex=True
    )
    for row_index, target in enumerate(("L", "log1p_I")):
        for column, metric in enumerate(("rmse", "coverage90")):
            ax = axes[row_index, column]
            for method, label, color in METHODS:
                values = _selected(rows, target, metric, method)
                ax.errorbar(
                    [int(item["T"]) for item in values],
                    [float(item["estimate"]) for item in values],
                    yerr=[float(item["standard_error"]) for item in values],
                    marker="o",
                    capsize=3,
                    color=color,
                    label=label,
                )
            if metric == "coverage90":
                ax.axhline(0.9, color="0.35", linestyle="--", linewidth=1)
                ax.set_ylim(0, 1)
                ax.set_ylabel("empirical 90% coverage")
            else:
                ax.set_ylabel("posterior-median RMSE")
            ax.set_title(f"{target.replace('_', ' ')}: {metric}")
            ax.set_xlabel("observation length T")
    axes[0, 0].legend(loc="upper left")
    fig.tight_layout()
    return save_pdf(
        fig,
        output / "accuracy_vs_horizon_regular.pdf",
        preserve_page_size=True,
    )


def _mean(rows: list[dict[str, str]], method: str, horizon: int, column: str) -> float:
    values = [
        float(row[column]) for row in rows
        if row["method"] == method and int(row["T"]) == horizon
    ]
    return float(np.mean(values)) if values else float("nan")


def plot_compute(config: dict, output: Path) -> Path:
    training = _rows(output / "training_times.csv")
    inference = _rows(output / "inference_times.csv")
    horizons = [int(value) for value in config["evaluation"]["horizons"]]
    fig, axes = plt.subplots(
        2, 2, figsize=PAPER_FIGSIZES["compute"], sharex=True
    )
    panels = (
        (axes[0, 0], training, "training_seconds", 1 / 3600, "training time (hours)"),
        (axes[0, 1], training, "trainable_parameters", 1e-6, "trainable parameters (millions)"),
        (axes[1, 0], training, "peak_gpu_memory_bytes", 1 / 1024**3, "peak GPU memory (GiB)"),
        (axes[1, 1], inference, "seconds_per_case", 1.0, "inference time per dataset (seconds)"),
    )
    for ax, rows, column, scale, ylabel in panels:
        for method, label, color in METHODS:
            values = [_mean(rows, method, horizon, column) * scale for horizon in horizons]
            ax.plot(horizons, values, marker="o", color=color, label=label)
        ax.set_xlabel("observation length T")
        ax.set_ylabel(ylabel)
    axes[0, 0].legend(loc="upper left")
    fig.tight_layout()
    return save_pdf(
        fig,
        output / "compute_vs_horizon.pdf",
        preserve_page_size=True,
    )


def plot_recovery(config: dict, output: Path) -> Path:
    horizons = [int(value) for value in config["evaluation"]["horizons"]]
    if len(horizons) > PAPER_RECOVERY_ROWS:
        raise ValueError(
            f"paper recovery grid has {PAPER_RECOVERY_ROWS} rows, got {len(horizons)} horizons"
        )
    seed = int(config["training"]["seeds"][0])
    fig, axes = plt.subplots(
        PAPER_RECOVERY_ROWS,
        2,
        figsize=PAPER_FIGSIZES["recovery"],
        squeeze=False,
    )
    for row_index, horizon in enumerate(horizons):
        payloads = {
            method: json.loads(
                (output / f"evaluations/T{horizon:04d}/{method}_seed{seed}.json").read_text()
            )
            for method, _, _ in METHODS
        }
        for column, target in enumerate(("R", "I")):
            ax = axes[row_index, column]
            truth = np.asarray(payloads["bayesflow"]["curves"][target]["truth"][0])
            days = np.arange(truth.size)
            ax.plot(days, truth, color=TRUTH_COLOR, linewidth=1.4, label="truth")
            for method, label, color in METHODS:
                curve = payloads[method]["curves"][target]
                lower = np.asarray(curve["lower"][0])
                median = np.asarray(curve["median"][0])
                upper = np.asarray(curve["upper"][0])
                ax.fill_between(days, lower, upper, color=color, alpha=0.10, linewidth=0)
                ax.plot(days, median, color=color, linewidth=1.3, label=label)
            ax.set_title(f"T={horizon}")
            ax.set_xlabel("latent day")
            ax.set_ylabel(r"$R_{e,t}$" if target == "R" else "infections")
    for ax in axes[len(horizons):].flat:
        ax.axis("off")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3)
    fig.tight_layout(rect=(0, 0.035, 1, 1))
    return save_pdf(
        fig,
        output / "posterior_recovery_by_horizon.pdf",
        preserve_page_size=True,
    )


def _load_quantiles(path: Path) -> tuple[pd.DatetimeIndex, dict[str, np.ndarray]]:
    with np.load(path) as data:
        dates = pd.DatetimeIndex(pd.to_datetime(data["dates"].astype(str)))
        values = {target: np.asarray(data[target], dtype=float) for target in ("R", "I")}
    return dates, values


def _load_mcmc(path: Path) -> dict[str, pd.DataFrame]:
    if not path.exists():
        return {}
    frame = pd.read_csv(path)
    if {"date", "target", "q05", "q50", "q95"} <= set(frame.columns):
        frame["date"] = pd.to_datetime(frame["date"])
        return {
            target: frame[frame["target"] == target].sort_values("date")
            for target in ("R", "I")
        }
    if {"Date", "quantity", "ql", "median", "qu"} <= set(frame.columns):
        frame["date"] = pd.to_datetime(frame["Date"])
        frame = frame.rename(columns={"ql": "q05", "median": "q50", "qu": "q95"})
        return {
            target: frame[frame["quantity"] == target].sort_values("date")
            for target in ("R", "I")
        }
    raise ValueError(f"unrecognized MCMC quantile schema in {path}")


def plot_swiss_comparison(output: Path, rolling_output: Path) -> Path:
    direct_paths = {method: output / f"swiss_direct_{method}.npz" for method, _, _ in METHODS}
    rolling_paths = {method: rolling_output / f"rolling_{method}.npz" for method, _, _ in METHODS}
    if not all(path.exists() for path in (*direct_paths.values(), *rolling_paths.values())):
        fig, axes = plt.subplots(2, 2, figsize=PAPER_FIGSIZES["swiss"])
        for ax in axes.flat:
            ax.axis("off")
        axes[0, 0].text(
            0.5, 0.5,
            "The T=308 Swiss panel is skipped by the smoke configuration.",
            ha="center", va="center",
        )
        return save_pdf(
            fig,
            output / "swiss_T0308_direct_vs_rolling_by_method_with_mcmc.pdf",
            preserve_page_size=True,
        )

    direct = {method: _load_quantiles(path) for method, path in direct_paths.items()}
    rolling = {method: _load_quantiles(path) for method, path in rolling_paths.items()}
    mcmc = _load_mcmc(rolling_output / "mcmc_quantiles.csv")
    fig, axes = plt.subplots(
        2, 2, figsize=PAPER_FIGSIZES["swiss"], sharex="col"
    )
    for column, (method, title, color) in enumerate(METHODS):
        for row_index, target in enumerate(("R", "I")):
            ax = axes[row_index, column]
            common = direct[method][0].intersection(rolling[method][0])
            if target in mcmc and not mcmc[target].empty:
                common = common.intersection(pd.DatetimeIndex(mcmc[target]["date"]))
            direct_values = direct[method][1][target][:, direct[method][0].get_indexer(common)]
            rolling_values = rolling[method][1][target][:, rolling[method][0].get_indexer(common)]
            ax.fill_between(
                common, direct_values[0], direct_values[2], color=color, alpha=0.14,
                linewidth=0,
            )
            ax.plot(
                common, direct_values[1], color=color, linewidth=1.6,
                label=f"{title} posterior (whole sequence)",
            )
            ax.plot(
                common, rolling_values[1], color=color, linewidth=1.45, linestyle=":",
                label=f"{title} rolling-window posterior",
            )
            if target in mcmc and not mcmc[target].empty:
                frame = mcmc[target].set_index("date").reindex(common)
                ax.plot(
                    common, frame["q50"], color=MCMC_COLOR, linewidth=1.7,
                    label="MCMC",
                )
            ax.set_ylabel(
                r"effective reproduction number $R_{e,t}$"
                if target == "R" else "latent daily infections"
            )
            format_date_axis(ax, min_ticks=4, max_ticks=7)
        axes[0, column].set_title(title)
        axes[0, column].legend(loc="upper left")
        axes[1, column].set_xlabel("date")
    fig.suptitle("Swiss posterior: direct T=308 analysis and rolling windows")
    fig.tight_layout()
    return save_pdf(
        fig,
        output / "swiss_T0308_direct_vs_rolling_by_method_with_mcmc.pdf",
        preserve_page_size=True,
    )


def render_paper_figures(config: dict, output: Path, rolling_output: Path) -> list[Path]:
    apply_publication_style()
    paths = [
        plot_swiss_comparison(output, rolling_output),
        plot_accuracy(output),
        plot_compute(config, output),
        plot_recovery(config, output),
    ]
    shutil.copyfile(paths[-1], output / "smoke_preview.pdf")
    return paths
