"""Paper figure for the representative O4 intervention."""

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
    CFM_COLOR,
    NEUTRAL_COLOR,
    TRUTH_COLOR,
    apply_publication_style,
    format_date_axis,
    save_pdf,
)


PAPER_FIGSIZE = (496.026 / 72, 418.651 / 72)


METHODS = (
    ("bayesflow_cnn_lstm", "BayesFlow 90% posterior", BAYESFLOW_COLOR),
    ("cfm", "CFM 90% posterior", CFM_COLOR),
)


def _curve(output: Path, method: str, target: str) -> dict[str, np.ndarray]:
    payload = json.loads((output / f"evaluations/O4/{method}.json").read_text())
    return {
        name: np.asarray(values[0], dtype=float)
        for name, values in payload["curves"][target].items()
    }


def render_paper_figure(config: dict, output: Path, mean_R: np.ndarray) -> Path:
    """Plot intervention mean, R and I exactly as arranged in the paper."""

    apply_publication_style()
    mean_R = np.exp(np.asarray(mean_R, dtype=float))
    curves = {
        method: {target: _curve(output, method, target) for target in ("R", "I")}
        for method, _, _ in METHODS
    }
    reference = curves["bayesflow_cnn_lstm"]
    for method in ("cfm",):
        for target in ("R", "I"):
            if not np.allclose(reference[target]["truth"], curves[method][target]["truth"]):
                raise ValueError(f"O4 {target} truth differs between methods")

    n = min(
        len(mean_R),
        *(len(curves[method][target]["median"])
          for method, _, _ in METHODS for target in ("R", "I")),
    )
    observed_start = date(2020, 8, 31)
    latent_start = observed_start - timedelta(days=int(config["simulator"]["k_m"]) - 1)
    dates = pd.date_range(latent_start, periods=n, freq="D")
    change_day = min(
        int(config["evaluation"]["change_day"]),
        int(config["simulator"]["observation_length"]) // 2,
    )
    change_date = pd.Timestamp(observed_start) + pd.Timedelta(days=change_day)

    fig, axes = plt.subplots(
        3, 1, figsize=PAPER_FIGSIZE, sharex=True
    )
    axes[0].plot(
        dates,
        mean_R[:n],
        color=TRUTH_COLOR,
        linewidth=1.8,
        label=r"deterministic mean $\exp(\mu_t)$",
    )
    axes[0].axvline(
        change_date,
        color=NEUTRAL_COLOR,
        linewidth=1.0,
        linestyle="--",
        label="intervention begins",
    )
    axes[0].set_ylabel(r"mean $R_{e,t}=\exp(\mu_t)$")
    axes[0].legend(ncol=2, loc="center left")

    for ax, target, ylabel in (
        (axes[1], "R", r"$R_{e,t}$"),
        (axes[2], "I", "infections"),
    ):
        for method, label, color in METHODS:
            values = curves[method][target]
            ax.fill_between(
                dates,
                values["lower"][:n],
                values["upper"][:n],
                color=color,
                alpha=0.13,
                linewidth=0,
            )
            ax.plot(
                dates,
                values["median"][:n],
                color=color,
                linewidth=1.8,
                label=label,
            )
        ax.plot(
            dates,
            reference[target]["truth"][:n],
            color=TRUTH_COLOR,
            linewidth=1.4,
            label="actual trajectory",
        )
        ax.axvline(
            change_date,
            color=NEUTRAL_COLOR,
            linewidth=1.0,
            linestyle="--",
            label="intervention begins",
        )
        ax.set_ylabel(ylabel)
        ax.legend(
            ncol=4,
            loc="upper left",
            fontsize=6.5,
            columnspacing=1.2,
            handlelength=2.1,
        )
    axes[2].set_xlabel("date")
    format_date_axis(axes[2], min_ticks=4, max_ticks=7)
    fig.suptitle("Intervention Simulation")
    fig.subplots_adjust(
        left=0.09,
        right=0.915,
        top=0.94,
        bottom=0.08,
        hspace=0.13,
    )

    path = save_pdf(
        fig,
        output / "intervention_O4_method_comparison.pdf",
        preserve_page_size=True,
    )
    shutil.copyfile(path, output / "smoke_preview.pdf")
    return path
