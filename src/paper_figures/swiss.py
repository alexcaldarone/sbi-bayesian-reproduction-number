"""Draw the matched and long-period Swiss comparisons from saved quantiles."""

from pathlib import Path

import matplotlib.colors as mcolors
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.legend_handler import HandlerTuple
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter, MaxNLocator, StrMethodFormatter

from paper_metrics.swiss import LONG_DATES, SHORT_DATES, days

from .publication import (
    apply_publication_style,
    method_line_style,
    save_pdf,
)

LABELS = {
    "bayesflow": "BayesFlow CNN–LSTM",
    "transformer": "BayesFlow Transformer",
    "cfm": "CFM",
    "mcmc": "MCMC",
}


def matched(curves, output: Path, *, strict=True):
    """Figure 7. Retain the paper limits unless fresh estimates need more space."""
    apply_publication_style()
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.4), layout="constrained")
    for ax, target in zip(axes, ("R", "I")):
        dates = days(SHORT_DATES, target)[: curves["bayesflow"][target].shape[1]]
        if target == "R":
            ax.set(ylabel="Reproduction number", ylim=(0.4, 2.6), yticks=[0.5, 1, 1.5, 2, 2.5])
        else:
            ax.set(ylabel="Daily infections", ylim=(0, 13600), yticks=[0, 3000, 6000, 9000, 12000])
            ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
        low, high = ax.get_ylim()
        for method, targets in curves.items():
            ref = method == "mcmc"
            lo, mid, hi = targets[target]
            if lo.min() < low or hi.max() > high:
                if strict:
                    raise ValueError(f"{method} {target} would be clipped")
                low, high = min(low, lo.min()), max(high, hi.max())
                ax.set_ylim(low, high)
                ax.yaxis.set_major_locator(MaxNLocator(5))
            style = method_line_style(method, layout="swiss")
            ax.fill_between(
                dates,
                lo,
                hi,
                color=style["color"],
                alpha=0.19 if ref else 0.12,
                linewidth=0,
                zorder=1 if ref else 1.1,
            )
            ax.plot(dates, mid, label=LABELS[method], **style)
        ax.xaxis.set_major_locator(mdates.MonthLocator())
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
        ax.set_xlim(dates[0] - pd.Timedelta(days=3), dates[-1] + pd.Timedelta(days=3))
        ax.set_xlabel("Date (2020)", labelpad=2.5)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="outside upper center",
        ncol=len(curves),
        fontsize=8.4,
        handlelength=2.4,
        handletextpad=0.55,
        columnspacing=1.65,
        borderaxespad=0.15,
    )
    return save_pdf(fig, output)


def _styles(method, rolling=False):
    line = method_line_style(method, rolling=rolling)
    color = line["color"]
    if rolling:
        tint = 0.58 * np.array(mcolors.to_rgb(color)) + 0.42
        band = {
            "facecolor": mcolors.to_rgba(color, 0.07),
            "edgecolor": tint,
            "hatch": "///",
            "linewidth": 0.45,
        }
    else:
        alpha = 0.19 if method == "mcmc" else 0.16
        band = {"facecolor": mcolors.to_rgba(color, alpha), "edgecolor": "none", "linewidth": 0}
    return line, band


def long_period(curves, output: Path):
    """Figure 9. Keep 90% neural and 95% sequential MCMC bands distinct."""
    apply_publication_style()
    plt.rcParams["hatch.linewidth"] = 0.35
    methods = (("bayesflow", "BayesFlow"), ("cfm", "CFM"))
    figure, axes = plt.subplots(2, 2, sharex=True, sharey="row", figsize=(7.2, 5.85))
    entries = {}
    for column, (method, name) in enumerate(methods):
        axes[0, column].set_title(name)
        for row, target in enumerate(("R", "I")):
            ax = axes[row, column]
            dates = days(LONG_DATES, target)
            series = (
                (f"Direct {name}", f"direct_{method}", *_styles(method)),
                (f"Rolling {name}", f"rolling_{method}", *_styles(method, rolling=True)),
                ("Sequential MCMC", "mcmc", *_styles("mcmc")),
            )
            for label, key, line, band in series:
                lower, median, upper = curves[key][target]
                ax.fill_between(dates, lower, upper, zorder=1, **band)
                ax.plot(dates, median, **line)
                if label not in entries:
                    entries[label] = (Patch(**band), Line2D([], [], **line))
            ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=(1, 3, 5, 7, 9, 11)))
            ax.xaxis.set_major_formatter(mdates.DateFormatter("%b '%y"))
            plt.setp(ax.get_xticklabels(), rotation=35, ha="right", rotation_mode="anchor")
    axes[0, 0].set_ylabel(r"$R_{e,t}$")
    axes[1, 0].set_ylabel("Daily infections")
    axes[1, 0].set_ylim(bottom=0)
    axes[1, 0].yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:,.0f}"))
    axes[1, 0].set_xlim(LONG_DATES[0], LONG_DATES[-1])
    for axis in axes[1]:
        axis.set_xlabel("Date")
    ordered = [
        "Direct BayesFlow",
        "Rolling BayesFlow",
        "Direct CFM",
        "Rolling CFM",
        "Sequential MCMC",
    ]
    figure.legend(
        [entries[label] for label in ordered],
        ordered,
        ncol=3,
        loc="lower center",
        bbox_to_anchor=(0.51, 0.012),
        columnspacing=2,
        handlelength=2.8,
        handler_map={tuple: HandlerTuple(ndivide=1)},
    )
    figure.subplots_adjust(
        left=0.112, right=0.985, top=0.94, bottom=0.212, wspace=0.12, hspace=0.15
    )
    return save_pdf(figure, output, preserve_page_size=True)
