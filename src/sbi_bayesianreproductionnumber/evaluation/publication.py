"""Shared publication style for figures used in the paper.

The color mapping encodes the estimator, never the target.  Keeping this module
small and dependency-free lets scripts use the same style without importing the
paper-artifact builder.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure


# Color-blind-safe Okabe-Ito colors. These identities are stable throughout the
# manuscript and appendix.
BAYESFLOW_COLOR = "#0072B2"
CFM_COLOR = "#D55E00"
MCMC_COLOR = "#777777"
TRANSFORMER_COLOR = "#CC79A7"
SIMFORMER_COLOR = "#56B4E9"
TRUTH_COLOR = "#222222"
NEUTRAL_COLOR = "#666666"
SIGMA_COLOR = "#8E6BBE"
# Sensitivity-analysis colors are intentionally separate from the estimator
# identities above, so an inferred AR parameter is never mistaken for CFM.
PHI_COLOR = "#A6761D"
PHI_SIGMA_COLOR = "#7B3294"

MODEL_COLORS = {
    "bayesflow": BAYESFLOW_COLOR,
    "cnn_lstm_maf": BAYESFLOW_COLOR,
    "flow_matching": CFM_COLOR,
    "cfm": CFM_COLOR,
    "mcmc": MCMC_COLOR,
    "transformer": TRANSFORMER_COLOR,
    "simformer": SIMFORMER_COLOR,
    "truth": TRUTH_COLOR,
}

# Sized close to a 0.48\textwidth LaTeX subfigure so typography is not
# downscaled to unreadably small point sizes when two panels share a row.
SQUARE_FIGSIZE = (3.45, 3.45)
DOUBLE_COLUMN_FIGSIZE = (7.2, 4.4)
TWO_PANEL_FIGSIZE = (7.2, 3.7)


def apply_publication_style() -> None:
    """Apply a compact vector-figure style suitable for journal typesetting."""
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["DejaVu Serif"],
            "mathtext.fontset": "dejavuserif",
            "font.size": 9.5,
            "axes.titlesize": 10,
            "axes.labelsize": 9.5,
            "axes.linewidth": 0.75,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.color": "#C7C7C7",
            "grid.alpha": 0.38,
            "grid.linewidth": 0.5,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "xtick.major.width": 0.7,
            "ytick.major.width": 0.7,
            "lines.linewidth": 1.5,
            "legend.fontsize": 7.5,
            "legend.frameon": False,
            "figure.dpi": 120,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.04,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def format_date_axis(ax: Axes, *, min_ticks: int = 3, max_ticks: int = 6) -> None:
    """Use concise calendar labels with the same density in every time-series plot."""
    locator = mdates.AutoDateLocator(minticks=min_ticks, maxticks=max_ticks)
    ax.xaxis.set_major_locator(locator)
    ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
    ax.tick_params(axis="x", rotation=0)


def save_pdf(
    fig: Figure,
    path: str | Path,
    *,
    preserve_page_size: bool = False,
) -> Path:
    """Save a vector PDF and close the figure."""
    output = Path(path)
    if output.suffix.lower() != ".pdf":
        output = output.with_suffix(".pdf")
    output.parent.mkdir(parents=True, exist_ok=True)
    if preserve_page_size:
        # ``savefig.bbox = tight`` can turn a square figure into a slightly
        # rectangular PDF page. Disable it for LaTeX subfigures whose page
        # geometry is part of the layout contract.
        with plt.rc_context({"savefig.bbox": None, "savefig.pad_inches": 0.0}):
            fig.savefig(output, bbox_inches=None)
    else:
        fig.savefig(output)
    plt.close(fig)
    return output


METHOD_ORDER = ("bayesflow", "transformer", "cfm", "mcmc")

def method_line_style(method: str) -> dict:
    """Stable line identity for matched comparison figures."""
    return {"color": MODEL_COLORS[method], "linestyle": "--" if method == "mcmc" else "-",
            "linewidth": 0.9 if method == "mcmc" else 1.5,
            "zorder": 2 if method == "mcmc" else 3}
