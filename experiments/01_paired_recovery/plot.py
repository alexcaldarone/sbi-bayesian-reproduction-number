"""Paper figure for Experiment 01."""

from __future__ import annotations

from datetime import date, timedelta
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
    TRUTH_COLOR,
    apply_publication_style,
    format_date_axis,
    save_pdf,
)


# MediaBox of the figure included by the submitted manuscript, in inches.
PAPER_FIGSIZE = (502.408 / 72, 308.341 / 72)


def render_paper_figure(config: dict, output: Path) -> Path:
    """Reproduce the four-panel simulated-recovery figure in the paper."""

    apply_publication_style()
    payload = json.loads(
        (output / "evaluations/bayesflow_cnn_lstm.json").read_text()
    )
    curves = payload["curves"]["R"]
    n_cases = min(int(config["evaluation"]["plotted_cases"]), len(curves["truth"]))
    n_columns = 2
    n_rows = 2
    latent_start = date(2020, 8, 31) - timedelta(
        days=int(config["simulator"]["k_m"]) - 1
    )

    fig, axes = plt.subplots(
        n_rows,
        n_columns,
        figsize=PAPER_FIGSIZE,
        squeeze=False,
    )
    for case, ax in enumerate(axes.flat[:n_cases]):
        truth = np.asarray(curves["truth"][case], dtype=float)
        lower = np.asarray(curves["lower"][case], dtype=float)
        median = np.asarray(curves["median"][case], dtype=float)
        upper = np.asarray(curves["upper"][case], dtype=float)
        dates = pd.date_range(latent_start, periods=truth.size, freq="D")
        ax.fill_between(
            dates,
            lower,
            upper,
            color=BAYESFLOW_COLOR,
            alpha=0.22,
            linewidth=0,
        )
        ax.plot(
            dates,
            median,
            color=BAYESFLOW_COLOR,
            linewidth=1.7,
            label="BayesFlow 90% posterior",
        )
        ax.plot(
            dates,
            truth,
            color=TRUTH_COLOR,
            linewidth=1.4,
            label="true trajectory",
        )
        ax.set_ylabel(r"$R_{e,t}$")
        format_date_axis(ax, min_ticks=4, max_ticks=7)
    for ax in axes.flat[n_cases:]:
        ax.axis("off")
    axes.flat[0].legend(loc="upper left")
    fig.suptitle("BayesFlow posterior recovery on held-out simulated epidemics")
    fig.tight_layout()

    path = save_pdf(
        fig,
        output / "simulated_recovery_all_methods.pdf",
        preserve_page_size=True,
    )
    shutil.copyfile(path, output / "smoke_preview.pdf")
    return path
