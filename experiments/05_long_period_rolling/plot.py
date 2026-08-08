"""Paper figure for the long-period rolling Swiss analysis."""

from __future__ import annotations

import csv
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
    NEUTRAL_COLOR,
    apply_publication_style,
    format_date_axis,
    save_pdf,
)


PAPER_FIGSIZE = (516.084 / 72, 266.020 / 72)


def _load_neural(path: Path) -> tuple[pd.DatetimeIndex, dict[str, np.ndarray]]:
    with np.load(path) as data:
        dates = pd.to_datetime(data["dates"].astype(str))
        values = {target: np.asarray(data[target], dtype=float) for target in ("R", "I")}
    return pd.DatetimeIndex(dates), values


def _load_mcmc(path: Path) -> dict[str, pd.DataFrame]:
    if not path.exists():
        return {}
    with path.open() as handle:
        rows = list(csv.DictReader(handle))
    result = {}
    if rows and {"date", "target", "q05", "q50", "q95"} <= set(rows[0]):
        frame = pd.DataFrame(rows)
        frame["date"] = pd.to_datetime(frame["date"])
        for column in ("q05", "q50", "q95"):
            frame[column] = frame[column].astype(float)
        for target in ("R", "I"):
            result[target] = frame[frame["target"] == target].sort_values("date")
    elif rows and {"Date", "quantity", "ql", "median", "qu"} <= set(rows[0]):
        frame = pd.DataFrame(rows)
        frame["date"] = pd.to_datetime(frame["Date"])
        for column in ("ql", "median", "qu"):
            frame[column] = frame[column].astype(float)
        frame = frame.rename(columns={"ql": "q05", "median": "q50", "qu": "q95"})
        for target in ("R", "I"):
            result[target] = frame[frame["quantity"] == target].sort_values("date")
    else:
        raise ValueError(f"unrecognized MCMC quantile schema in {path}")
    return result


def _aligned(
    dates: pd.DatetimeIndex,
    values: np.ndarray,
    common: pd.DatetimeIndex,
) -> np.ndarray:
    return values[:, dates.get_indexer(common)]


def render_paper_figure(config: dict, output: Path) -> Path:
    """Plot rolling BayesFlow, rolling CFM and sequential MCMC side by side."""

    del config
    apply_publication_style()
    neural = {
        "bayesflow": _load_neural(output / "rolling_bayesflow.npz"),
        "cfm": _load_neural(output / "rolling_cfm.npz"),
    }
    mcmc = _load_mcmc(output / "mcmc_quantiles.csv")
    fig, axes = plt.subplots(1, 2, figsize=PAPER_FIGSIZE)
    for ax, target, title, ylabel in (
        (axes[0], "R", "(a) Effective reproduction number", r"$R_{e,t}$"),
        (axes[1], "I", "(b) Latent infections", "infections"),
    ):
        common = neural["bayesflow"][0].intersection(neural["cfm"][0])
        if target in mcmc and not mcmc[target].empty:
            common = common.intersection(pd.DatetimeIndex(mcmc[target]["date"]))
        for method, label, color, zorder in (
            ("bayesflow", "rolling BayesFlow", BAYESFLOW_COLOR, 1),
            ("cfm", "rolling conditional flow matching", CFM_COLOR, 3),
        ):
            dates, targets = neural[method]
            values = _aligned(dates, targets[target], common)
            ax.fill_between(
                common, values[0], values[2], color=color, alpha=0.11,
                linewidth=0, zorder=zorder,
            )
            ax.plot(
                common, values[1], color=color, linewidth=1.65,
                label=label, zorder=zorder + 1,
            )
        if target in mcmc and not mcmc[target].empty:
            frame = mcmc[target].set_index("date").reindex(common)
            ax.fill_between(
                common, frame["q05"], frame["q95"], color=MCMC_COLOR,
                alpha=0.10, linewidth=0, zorder=5,
            )
            ax.plot(
                common, frame["q50"], color=MCMC_COLOR, linewidth=2.0,
                label="sequential MCMC", zorder=6,
            )
        if target == "R":
            ax.axhline(1.0, color=NEUTRAL_COLOR, linestyle="--", linewidth=0.9)
        ax.set_title(title)
        ax.set_xlabel("date")
        ax.set_ylabel(ylabel)
        ax.set_xlim(common[0], common[-1])
        ax.set_box_aspect(1)
        format_date_axis(ax, min_ticks=4, max_ticks=7)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.01), ncol=3)
    fig.subplots_adjust(left=0.08, right=0.985, top=0.95, bottom=0.18, wspace=0.24)

    path = save_pdf(
        fig,
        output / "long_period_posterior_comparison_W42.pdf",
        preserve_page_size=True,
    )
    shutil.copyfile(path, output / "smoke_preview.pdf")
    return path
