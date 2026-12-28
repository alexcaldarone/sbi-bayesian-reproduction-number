"""Shared publication style for figures used in the paper.

The color mapping encodes the estimator, never the target.  Keeping this module
small and dependency-free lets scripts use the same style without importing the
paper-artifact builder.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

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
    "bayesflow_cnn_lstm": BAYESFLOW_COLOR,
    "cnn_lstm_maf": BAYESFLOW_COLOR,
    "flow_matching": CFM_COLOR,
    "cfm": CFM_COLOR,
    "mcmc": MCMC_COLOR,
    "transformer": TRANSFORMER_COLOR,
    "simformer": SIMFORMER_COLOR,
    "infer_phi": PHI_COLOR,
    "infer_sigma": SIGMA_COLOR,
    "infer_phi_sigma": PHI_SIGMA_COLOR,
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


TRUTH_LABEL = "Simulated truth"

# Match the existing print sizes and contrast in each layout. All layouts
# share the same line hierarchy, including when MCMC is plotted last.
#                    reference grey, reference width, neural width (points)
_LINE_SIZES = {
    "default": (MCMC_COLOR, 0.9, 1.5),
    "simulation": ("#54575D", 1.23, 1.65),
    "swiss": ("#414141", 1.05, 1.55),
    "europe": (NEUTRAL_COLOR, 0.95, 1.6),
}


def method_line_style(method: str, *, layout: str = "default", rolling: bool = False) -> dict:
    """Style a median above its band, with the reference behind both estimates.

    Use rolling only to distinguish a rolling estimate from a direct estimate
    in the same panel. Simulated truth has a separate legend entry.
    """
    grey, reference_width, neural_width = _LINE_SIZES[layout]
    if rolling and method in ("mcmc", "truth"):
        raise ValueError("Only a neural estimate can have a rolling counterpart")
    if method == "mcmc":
        return {
            "color": grey,
            "linewidth": reference_width,
            "zorder": 2,
            "linestyle": (0, (4.2, 2.3)) if layout == "simulation" else "--",
        }
    if method == "truth":
        return {
            "color": "#111111" if layout == "simulation" else TRUTH_COLOR,
            "linewidth": 1.0,
            "linestyle": "-",
            "zorder": 5,
            "solid_capstyle": "round",
        }
    if rolling:
        return {
            "color": MODEL_COLORS[method],
            "linewidth": 1.7,
            "linestyle": ":",
            "dash_capstyle": "round",
            "zorder": 4,
        }
    return {
        "color": MODEL_COLORS[method],
        "linewidth": neural_width,
        "linestyle": "-",
        "zorder": 3,
        "solid_capstyle": "round" if layout == "simulation" else "projecting",
    }


def simulation_legend(fig: Figure, ax: Axes, *, height: float) -> None:
    """Group fitted methods and the generating trajectory separately."""
    handles, labels = ax.get_legend_handles_labels()
    truth = labels.index(TRUTH_LABEL)
    trajectory = handles.pop(truth)
    options = {"loc": "center", "handlelength": 2.2, "handletextpad": 0.58, "borderaxespad": 0}
    fig.legend(
        handles=handles,
        bbox_to_anchor=(0.378, height),
        ncol=len(handles),
        columnspacing=1.55,
        **options,
    )
    fig.legend(handles=[trajectory], bbox_to_anchor=(0.813, height), **options)
    half = 0.072 / fig.get_figheight()
    fig.add_artist(
        Line2D(
            [0.685, 0.685],
            [height - half, height + half],
            transform=fig.transFigure,
            color="#ACB2B7",
            lw=0.7,
        )
    )


METHODS = (
    ("bayesflow", "BayesFlow (CNN–LSTM)"),
    ("cfm", "Conditional flow matching (CFM)"),
)

# Exact MediaBox of the appendix figure in the submitted manuscript.
PAPER_FIGSIZE = (595.440 / 72, 756.000 / 72)
PAPER_ROWS = 5
PAPER_COLUMNS = 2


def european_panels(
    path, output, latent_start, *, n_countries=30, n_days=127, require_reference=True
):
    """Figures 10–12. Both sources store country × quantile × latent day."""
    import pandas as pd
    from matplotlib.backends.backend_pdf import PdfPages

    with np.load(path) as data:
        countries = data["countries"].tolist()
        if len(countries) != n_countries or len(set(countries)) != n_countries:
            raise ValueError(f"Expected {n_countries} unique countries")
        methods = list(METHODS)
        if "mcmc" in data:
            methods.append(("mcmc", "MCMC"))
        elif require_reference:
            raise ValueError("Missing European reference bands. Run summarize after the MCMC fits.")
        curves = {key: data[key] for key, _ in methods}
    for key, q in curves.items():
        if (
            q.shape != (n_countries, 3, n_days)
            or not np.isfinite(q).all()
            or (np.diff(q, axis=1) < 0).any()
        ):
            raise ValueError(f"Invalid European quantiles: {key}")
    dates = pd.date_range(latent_start, periods=n_days, freq="D")
    apply_publication_style()
    output_path = output / "europe_R_bayesflow_cfm_mcmc.pdf"
    page_size = PAPER_ROWS * PAPER_COLUMNS
    with PdfPages(output_path) as pdf:
        for start in range(0, len(countries), page_size):
            page_countries = countries[start : start + page_size]
            # GUI backends round the page width to screen pixels on macOS.
            fig = Figure(figsize=PAPER_FIGSIZE)
            axes = fig.subplots(PAPER_ROWS, PAPER_COLUMNS, squeeze=False)
            for local_index, (ax, country) in enumerate(zip(axes.flat, page_countries)):
                country_index = start + local_index
                for method, label in methods:
                    style = method_line_style(method, layout="europe")
                    q05, q50, q95 = curves[method][country_index]
                    ax.fill_between(
                        dates,
                        q05,
                        q95,
                        color=style["color"],
                        alpha=0.10 if method == "mcmc" else 0.12,
                        linewidth=0,
                    )
                    ax.plot(dates, q50, label=label, **style)
                ax.set_title(country)
                ax.set_ylabel(r"$R_{e,t}$")
                format_date_axis(ax, min_ticks=3, max_ticks=5)
            for ax in axes.flat[len(page_countries) :]:
                ax.axis("off")
            handles, labels = axes.flat[0].get_legend_handles_labels()
            fig.legend(handles, labels, loc="upper center", ncol=3, fontsize=10)
            fig.subplots_adjust(
                left=0.075,
                right=0.98,
                top=0.935,
                bottom=0.05,
                hspace=0.57,
                wspace=0.24,
            )
            with plt.rc_context({"savefig.bbox": None, "savefig.pad_inches": 0.0}):
                pdf.savefig(fig, bbox_inches=None)
            plt.close(fig)
    return output_path
