"""Cache-backed publication renderers for the nine paper experiments."""

from __future__ import annotations

import csv
from datetime import date
from pathlib import Path
from typing import Any, Iterable

import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.figure import Figure
import numpy as np


COLORS = {
    "bayesflow": "#0072B2",
    "BayesFlow": "#0072B2",
    "flow_matching": "#D55E00",
    "cfm": "#D55E00",
    "CFM": "#D55E00",
    "mcmc": "#009E73",
    "MCMC": "#009E73",
}


def _rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def _number(row: dict[str, str], key: str) -> float:
    value = row.get(key, "")
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


def _method(row: dict[str, str]) -> str:
    value = row.get("method") or row.get("model") or ""
    lowered = value.lower()
    if "flow_matching" in lowered or "flow matching" in lowered or lowered == "cfm":
        return "CFM"
    if "mcmc" in lowered:
        return "MCMC"
    return "BayesFlow"


def _finish(fig: Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def _grouped_bars(
    ax: Axes,
    groups: Iterable[str],
    series: dict[str, Iterable[float]],
    *,
    ylabel: str,
    reference: float | None = None,
) -> None:
    groups = list(groups)
    width = 0.8 / max(len(series), 1)
    x = np.arange(len(groups), dtype=float)
    for index, (label, values) in enumerate(series.items()):
        offset = (index - (len(series) - 1) / 2.0) * width
        ax.bar(x + offset, list(values), width, label=label, color=COLORS.get(label))
    ax.set_xticks(x, groups)
    ax.set_ylabel(ylabel)
    if reference is not None:
        ax.axhline(reference, color="0.3", linestyle="--", linewidth=1)
    ax.legend(frameon=False)


def _paired_recovery(directory: Path, output: Path) -> None:
    rows = _rows(directory / "cache/paired_t100_summary.csv")
    targets = ("L", "log1p_I")
    methods = list(dict.fromkeys(row["model"] for row in rows))
    short = {
        "BayesFlow CNN-LSTM + MAF": "BayesFlow\nCNN–LSTM",
        "BayesFlow Transformer + MAF": "BayesFlow\nTransformer",
        "Conditional flow matching": "CFM",
    }
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.8))
    for ax, metric, ylabel, reference in (
        (axes[0], "rmse_median", "posterior-median RMSE", None),
        (axes[1], "coverage90", "central 90% coverage", 0.9),
    ):
        series = {
            target.replace("log1p_I", "log(1+I)"): [
                next(_number(row, metric) for row in rows if row["model"] == method and row["channel"] == target)
                for method in methods
            ]
            for target in targets
        }
        _grouped_bars(ax, [short.get(method, method) for method in methods], series,
                      ylabel=ylabel, reference=reference)
    fig.suptitle("Paired T=100 posterior recovery (200 held-out epidemics)")
    _finish(fig, output / "simulated_recovery_all_methods.pdf")


def _interventions(directory: Path, output: Path) -> None:
    rows = [
        row for row in _rows(directory / "cache/intervention_metrics.csv")
        if row["scenario"] == "O4" and row["target"] in {"L", "log1pI"}
        and _method(row) in {"BayesFlow", "CFM"}
    ]
    targets = ("L", "log1pI")
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.6))
    for ax, metric, ylabel, reference in (
        (axes[0], "rmse", "posterior-median RMSE", None),
        (axes[1], "coverage90", "central 90% coverage", 0.9),
    ):
        series = {
            method: [
                next(_number(row, metric) for row in rows if _method(row) == method and row["target"] == target)
                for target in targets
            ]
            for method in ("BayesFlow", "CFM")
        }
        _grouped_bars(ax, ["L", "log(1+I)"], series, ylabel=ylabel, reference=reference)
    fig.suptitle("Abrupt intervention setting O4")
    _finish(fig, output / "intervention_O4_method_comparison.pdf")


def _count_misspecification(directory: Path, output: Path) -> None:
    rows = _rows(directory / "cache/misspecification_metrics.csv")
    for gamma in (100, 10):
        setting = f"gamma_{gamma}"
        selected = [
            row for row in rows if row["setting"] == setting
            and row["target"] in {"L", "log1pI"}
        ]
        fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.6))
        for ax, metric, ylabel, reference in (
            (axes[0], "rmse", "posterior-median RMSE", None),
            (axes[1], "coverage90", "central 90% coverage", 0.9),
        ):
            series = {
                method: [
                    next(_number(row, metric) for row in selected if _method(row) == method and row["target"] == target)
                    for target in ("L", "log1pI")
                ]
                for method in ("BayesFlow", "CFM")
            }
            _grouped_bars(ax, ["L", "log(1+I)"], series, ylabel=ylabel, reference=reference)
        fig.suptitle(f"Negative-binomial renewal misspecification: γ={gamma}")
        _finish(fig, output / f"gamma_{gamma}.pdf")


def _swiss_application(directory: Path, output: Path) -> None:
    rows = _rows(directory / "cache/swiss_comparison_main.csv")
    specifications = (
        ("BayesFlow CNN-LSTM + MAF", "R", "swiss_R_cnn_lstm_maf_vs_mcmc.pdf"),
        ("BayesFlow CNN-LSTM + MAF", "I", "swiss_I_cnn_lstm_maf_vs_mcmc.pdf"),
        ("Direct conditional flow matching", "R", "swiss_R_flow_matching_vs_mcmc.pdf"),
        ("Direct conditional flow matching", "I", "swiss_I_flow_matching_vs_mcmc.pdf"),
    )
    for model, target, filename in specifications:
        row = next(item for item in rows if item["model"] == model and item["target"] == target)
        fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.3))
        axes[0].bar(
            ["median RMSE", "median MAE"],
            [_number(row, "rmse_mcmc_median"), _number(row, "mae_mcmc_median")],
            color=COLORS[_method(row)],
        )
        axes[0].set_title("Agreement with MCMC median")
        axes[1].bar(
            ["90% band overlap", "MCMC / neural width"],
            [_number(row, "mean_90_band_overlap"), _number(row, "mcmc_to_model_width90_ratio")],
            color=(COLORS[_method(row)], COLORS["mcmc"]),
        )
        axes[1].axhline(1.0, color="0.3", linestyle="--", linewidth=1)
        axes[1].set_title("Posterior interval agreement")
        fig.suptitle(f"Swiss application — {_method(row)}, target {target}")
        _finish(fig, output / filename)


def _rolling(directory: Path, output: Path) -> None:
    sources = {
        "BayesFlow": _rows(directory / "cache/swiss_bayesflow_marginals.csv"),
        "CFM": _rows(directory / "cache/swiss_cfm_marginals.csv"),
    }
    fig, axes = plt.subplots(2, 1, figsize=(10.0, 6.0), sharex=True)
    for method, rows in sources.items():
        dates = np.asarray([date.fromisoformat(row["date"]) for row in rows])
        for ax, prefix in ((axes[0], "R"), (axes[1], "I")):
            lower = np.asarray([_number(row, f"{prefix}_q05") for row in rows])
            median = np.asarray([_number(row, f"{prefix}_q50") for row in rows])
            upper = np.asarray([_number(row, f"{prefix}_q95") for row in rows])
            color = COLORS[method]
            ax.fill_between(dates, lower, upper, color=color, alpha=0.14)
            ax.plot(dates, median, color=color, label=method)
    axes[0].axhline(1.0, color="0.3", linestyle="--", linewidth=1)
    axes[0].set_ylabel("effective reproduction number")
    axes[1].set_ylabel("latent infections")
    axes[1].set_xlabel("date")
    axes[0].legend(frameon=False, ncol=2)
    fig.suptitle("Long-period rolling Swiss posterior summaries (W=42)")
    _finish(fig, output / "long_period_posterior_comparison_W42.pdf")


def _horizon_rows(directory: Path, *, target: str, metric: str) -> list[dict[str, str]]:
    return [
        row for row in _rows(directory / "cache/aggregate_accuracy.csv")
        if row["target"] == target and row["metric"] == metric
        and row["region"] == "whole" and row["stratum"] == "regular"
    ]


def _plot_horizon_metric(
    ax: Axes, rows: list[dict[str, str]], *, ylabel: str, reference: float | None = None,
) -> None:
    for method in ("bayesflow", "cfm"):
        selected = sorted((row for row in rows if row["method"] == method), key=lambda row: int(row["T"]))
        ax.errorbar(
            [int(row["T"]) for row in selected],
            [_number(row, "estimate") for row in selected],
            yerr=[_number(row, "standard_error") for row in selected],
            marker="o", capsize=3, label="BayesFlow" if method == "bayesflow" else "CFM",
            color=COLORS[method],
        )
    if reference is not None:
        ax.axhline(reference, color="0.3", linestyle="--", linewidth=1)
    ax.set_xlabel("observation horizon T")
    ax.set_ylabel(ylabel)
    ax.legend(frameon=False)


def _horizon_scaling(directory: Path, output: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.7))
    _plot_horizon_metric(axes[0], _horizon_rows(directory, target="L", metric="rmse"), ylabel="L RMSE")
    _plot_horizon_metric(
        axes[1], _horizon_rows(directory, target="log1p_I", metric="rmse"),
        ylabel="log(1+I) RMSE",
    )
    fig.suptitle("Posterior accuracy versus observation horizon")
    _finish(fig, output / "accuracy_vs_horizon_regular.pdf")

    timing = _rows(directory / "cache/inference_timing_summary.csv")
    training = _rows(directory / "cache/training_scaling_summary.csv")
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.7))
    for ax, rows, key, ylabel in (
        (axes[0], timing, "mean_seconds_per_dataset", "inference seconds / dataset"),
        (axes[1], training, "training_seconds_mean", "training seconds"),
    ):
        for method in ("bayesflow", "cfm"):
            selected = sorted((row for row in rows if row["method"] == method), key=lambda row: int(row["T"]))
            ax.plot(
                [int(row["T"]) for row in selected], [_number(row, key) for row in selected],
                marker="o", label="BayesFlow" if method == "bayesflow" else "CFM",
                color=COLORS[method],
            )
        ax.set_xlabel("observation horizon T")
        ax.set_ylabel(ylabel)
        ax.legend(frameon=False)
    fig.suptitle("Computational scaling")
    _finish(fig, output / "compute_vs_horizon.pdf")

    fig, axes = plt.subplots(2, 2, figsize=(9.0, 7.0))
    for column, target in enumerate(("L", "log1p_I")):
        _plot_horizon_metric(
            axes[0, column], _horizon_rows(directory, target=target, metric="rmse"),
            ylabel=f"{target.replace('log1p_I', 'log(1+I)')} RMSE",
        )
        _plot_horizon_metric(
            axes[1, column], _horizon_rows(directory, target=target, metric="coverage90"),
            ylabel="central 90% coverage", reference=0.9,
        )
    fig.suptitle("Posterior recovery by horizon")
    _finish(fig, output / "posterior_recovery_by_horizon.pdf")

    rows = [row for row in _horizon_rows(directory, target="L", metric="rmse") if row["T"] == "308"]
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.4))
    _grouped_bars(
        axes[0], ["T=308"],
        {"BayesFlow": [_number(next(row for row in rows if row["method"] == "bayesflow"), "estimate")],
         "CFM": [_number(next(row for row in rows if row["method"] == "cfm"), "estimate")]},
        ylabel="L RMSE",
    )
    coverage = [row for row in _horizon_rows(directory, target="L", metric="coverage90") if row["T"] == "308"]
    _grouped_bars(
        axes[1], ["T=308"],
        {"BayesFlow": [_number(next(row for row in coverage if row["method"] == "bayesflow"), "estimate")],
         "CFM": [_number(next(row for row in coverage if row["method"] == "cfm"), "estimate")]},
        ylabel="central 90% coverage", reference=0.9,
    )
    fig.suptitle("Direct long-horizon comparison")
    _finish(fig, output / "swiss_T0308_direct_vs_rolling_by_method_with_mcmc.pdf")


def _ar1_figure(row: dict[str, str], parameter: str, output: Path, title: str) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(8.0, 3.5))
    targets = ("R", "I")
    axes[0].bar(
        targets,
        [_number(row, f"{target}_width90_ratio_vs_fixed") for target in targets],
        color=COLORS["BayesFlow"],
    )
    axes[0].axhline(1.0, color="0.3", linestyle="--", linewidth=1)
    axes[0].set_ylabel("90% width ratio vs fixed AR(1)")
    median = _number(row, f"real_{parameter}_median")
    lower = _number(row, f"real_{parameter}_q05")
    upper = _number(row, f"real_{parameter}_q95")
    axes[1].errorbar(
        [0], [median], yerr=[[median - lower], [upper - median]],
        fmt="o", capsize=5, color=COLORS["BayesFlow"],
    )
    axes[1].set_xticks([0], [f"inferred {parameter}"])
    axes[1].set_ylabel("Swiss posterior")
    axes[1].set_xlim(-0.8, 0.8)
    fig.suptitle(title)
    _finish(fig, output)


def _ar1_sensitivity(directory: Path, output: Path) -> None:
    joint_rows = _rows(directory / "cache/inferred_ar1_hyperparameters.csv")
    phi = next(row for row in joint_rows if row["infer_phi"] == "True" and row["infer_sigma"] == "False")
    joint = next(row for row in joint_rows if row["infer_phi"] == "True" and row["infer_sigma"] == "True")
    sigma_rows = _rows(directory / "cache/inferred_sigma.csv")
    sigma = {
        "R_width90_ratio_vs_fixed": sigma_rows[0]["inferred_to_fixed_width90_ratio"],
        "I_width90_ratio_vs_fixed": sigma_rows[1]["inferred_to_fixed_width90_ratio"],
        "real_sigma_median": sigma_rows[0]["real_sigma_median"],
        "real_sigma_q05": sigma_rows[0]["real_sigma_q05"],
        "real_sigma_q95": sigma_rows[0]["real_sigma_q95"],
    }
    _ar1_figure(sigma, "sigma", output / "inferred_sigma_extension.pdf", "Inferred innovation scale σ")
    _ar1_figure(phi, "phi", output / "inferred_phi_extension.pdf", "Inferred persistence φ")

    fig, axes = plt.subplots(1, 2, figsize=(8.0, 3.5))
    for ax, parameter in zip(axes, ("phi", "sigma"), strict=True):
        median = _number(joint, f"real_{parameter}_median")
        lower = _number(joint, f"real_{parameter}_q05")
        upper = _number(joint, f"real_{parameter}_q95")
        ax.errorbar([0], [median], yerr=[[median - lower], [upper - median]], fmt="o", capsize=5)
        ax.set_xticks([0], [parameter])
        ax.set_xlim(-0.8, 0.8)
        ax.set_ylabel("Swiss posterior")
    fig.suptitle("Jointly inferred AR(1) persistence and innovation scale")
    _finish(fig, output / "inferred_phi_sigma_extension.pdf")


def _eu_application(directory: Path, output: Path) -> None:
    rows = _rows(directory / "cache/eu_comparison.csv")
    chunks = np.array_split(np.asarray(rows, dtype=object), 3)
    path = output / "europe_R_bayesflow_cfm_mcmc.pdf"
    path.parent.mkdir(parents=True, exist_ok=True)
    with PdfPages(path) as pdf:
        for page, chunk in enumerate(chunks, start=1):
            page_rows = list(chunk)
            countries = [row["country"] for row in page_rows]
            y = np.arange(len(countries))
            fig, axes = plt.subplots(1, 2, figsize=(10.5, 7.2), sharey=True)
            for ax, keys, title in (
                (axes[0], ("bayesflow_median_rmse_R", "flow_matching_median_rmse_R"), "Median agreement with MCMC"),
                (axes[1], ("mean_bayesflow_width90_R", "mean_flow_matching_width90_R", "mean_mcmc_width90_R"), "Mean central 90% width"),
            ):
                labels = ("BayesFlow", "CFM", "MCMC")[:len(keys)]
                for offset, (key, label) in enumerate(zip(keys, labels, strict=True)):
                    ax.plot(
                        [_number(row, key) for row in page_rows], y + (offset - (len(keys) - 1) / 2) * 0.18,
                        "o", label=label, color=COLORS[label],
                    )
                ax.set_title(title)
                ax.set_yticks(y, countries)
                ax.grid(axis="x", alpha=0.2)
                ax.legend(frameon=False)
            fig.suptitle(f"EU transfer comparison — countries {page}/3")
            fig.tight_layout()
            pdf.savefig(fig, bbox_inches="tight")
            plt.close(fig)


RENDERERS = {
    "01_paired_recovery": _paired_recovery,
    "02_interventions": _interventions,
    "03_count_misspecification": _count_misspecification,
    "04_swiss_application": _swiss_application,
    "05_long_period_rolling": _rolling,
    "06_runtime": lambda directory, output: None,
    "07_horizon_scaling": _horizon_scaling,
    "08_ar1_parameter_sensitivity": _ar1_sensitivity,
    "09_eu_application": _eu_application,
}


def render_publication_artifacts(directory: Path, config: dict[str, Any], output: Path) -> None:
    """Render every PDF declared by one experiment from its committed caches."""

    renderer = RENDERERS[directory.name]
    renderer(directory, output)
    missing = [name for name in config["outputs"] if name.endswith(".pdf") and not (output / name).is_file()]
    if missing:
        raise RuntimeError(f"renderer did not create declared outputs: {', '.join(missing)}")
