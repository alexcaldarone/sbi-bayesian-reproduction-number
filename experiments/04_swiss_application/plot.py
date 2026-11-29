"""Paper figures for the fixed-period Swiss application."""

from __future__ import annotations

import csv
from datetime import date, timedelta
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
    SQUARE_FIGSIZE,
    apply_publication_style,
    format_date_axis,
    save_pdf,
)


FIGURES = (
    ("bayesflow_cnn_lstm", "BayesFlow CNN–LSTM–MAF", BAYESFLOW_COLOR, "R", "swiss_R_cnn_lstm_maf_vs_mcmc.pdf"),
    ("bayesflow_cnn_lstm", "BayesFlow CNN–LSTM–MAF", BAYESFLOW_COLOR, "I", "swiss_I_cnn_lstm_maf_vs_mcmc.pdf"),
    ("cfm", "Conditional flow matching", CFM_COLOR, "R", "swiss_R_flow_matching_vs_mcmc.pdf"),
    ("cfm", "Conditional flow matching", CFM_COLOR, "I", "swiss_I_flow_matching_vs_mcmc.pdf"),
)


def _rows(all_rows: list[dict[str, str]], method: str, target: str) -> list[dict[str, str]]:
    return sorted(
        [row for row in all_rows if row["method"] == method and row["target"] == target],
        key=lambda row: int(row["index"]),
    )


def render_paper_figures(config: dict, output: Path) -> list[Path]:
    """Write the legacy-layout panels; the revised manuscript uses report_matched_swiss.py."""

    apply_publication_style()
    with (output / "swiss_comparison.csv").open() as handle:
        all_rows = list(csv.DictReader(handle))
    latent_start = date.fromisoformat(str(config["evaluation"]["start_date"])) - timedelta(
        days=int(config["simulator"]["k_m"])
    )
    outputs = []
    for method, label, color, target, filename in FIGURES:
        method_rows = _rows(all_rows, method, target)
        if not method_rows:
            raise ValueError(f"no {method} {target} rows in swiss_comparison.csv")
        mcmc_rows = _rows(all_rows, "mcmc", target)
        n = min(len(method_rows), len(mcmc_rows)) if mcmc_rows else len(method_rows)
        method_rows = method_rows[:n]
        mcmc_rows = mcmc_rows[:n]
        dates = pd.date_range(latent_start, periods=n, freq="D")

        fig, ax = plt.subplots(figsize=SQUARE_FIGSIZE)
        lower = np.asarray([float(row["q05"]) for row in method_rows])
        median = np.asarray([float(row["q50"]) for row in method_rows])
        upper = np.asarray([float(row["q95"]) for row in method_rows])
        ax.fill_between(dates, lower, upper, color=color, alpha=0.18, linewidth=0, zorder=2)
        ax.plot(dates, median, color=color, linewidth=1.8, zorder=3, label=f"{label} median")
        if mcmc_rows:
            lower = np.asarray([float(row["q05"]) for row in mcmc_rows])
            median = np.asarray([float(row["q50"]) for row in mcmc_rows])
            upper = np.asarray([float(row["q95"]) for row in mcmc_rows])
            ax.fill_between(
                dates, lower, upper, color=MCMC_COLOR, alpha=0.10, linewidth=0, zorder=1
            )
            ax.plot(
                dates,
                median,
                color=MCMC_COLOR,
                linewidth=0.9,
                linestyle="--",
                label="MCMC median",
                zorder=1,
            )
        ax.set_ylabel(r"$R_{e,t}$" if target == "R" else "Infections")
        ax.set_xlabel("Date")
        ax.legend(ncol=1, loc="upper left")
        ax.set_box_aspect(1)
        format_date_axis(ax, min_ticks=4, max_ticks=7)
        fig.tight_layout()
        path = save_pdf(fig, output / filename, preserve_page_size=True)
        outputs.append(path)
        if method == "bayesflow_cnn_lstm" and target == "R":
            shutil.copyfile(path, output / "smoke_preview.pdf")
    return outputs
