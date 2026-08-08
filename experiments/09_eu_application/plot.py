"""Three-page European posterior figure used in the appendix."""

from __future__ import annotations

import csv
from datetime import date, timedelta
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
import pandas as pd

from sbi_bayesianreproductionnumber.evaluation.publication import (
    BAYESFLOW_COLOR,
    CFM_COLOR,
    MCMC_COLOR,
    apply_publication_style,
    format_date_axis,
)


METHODS = (
    ("bayesflow_cnn_lstm", "BayesFlow", BAYESFLOW_COLOR),
    ("cfm", "Conditional flow matching", CFM_COLOR),
)

# Exact MediaBox of the appendix figure in the submitted manuscript.
PAPER_FIGSIZE = (595.440 / 72, 756.000 / 72)
PAPER_ROWS = 4
PAPER_COLUMNS = 3


def _mcmc(output: Path, country: str) -> dict[str, np.ndarray] | None:
    path = output / f"mcmc/{country}/quantiles.csv"
    if not path.exists():
        return None
    with path.open() as handle:
        rows = [row for row in csv.DictReader(handle) if row["target"] == "R"]
    rows.sort(key=lambda row: int(row["index"]))
    if not rows:
        return None
    return {
        quantile: np.asarray([float(row[quantile]) for row in rows])
        for quantile in ("q05", "q50", "q95")
    }


def render_paper_figure(config: dict, output: Path) -> Path:
    """Render country-level R trajectories as ten small multiples per page."""

    apply_publication_style()
    with np.load(output / "eu_observations.npz") as data:
        countries = data["countries"].astype(str).tolist()
    posterior = {}
    for method, _, _ in METHODS:
        with np.load(output / f"posteriors/{method}.npz") as samples:
            posterior[method] = np.exp(np.asarray(samples["L"], dtype=float))

    latent_start = date.fromisoformat(str(config["evaluation"]["window_start"])) - timedelta(
        days=int(config["simulator"]["k_m"]) - 1
    )
    output_path = output / "europe_R_bayesflow_cfm_mcmc.pdf"
    page_size = 10
    with PdfPages(output_path) as pdf:
        for page_number, start in enumerate(range(0, len(countries), page_size)):
            page_countries = countries[start:start + page_size]
            fig, axes = plt.subplots(
                PAPER_ROWS,
                PAPER_COLUMNS,
                figsize=PAPER_FIGSIZE,
                sharex=True,
                sharey=False,
                squeeze=False,
            )
            for local_index, (ax, country) in enumerate(zip(axes.flat, page_countries)):
                country_index = start + local_index
                n = posterior["bayesflow_cnn_lstm"].shape[2]
                reference = _mcmc(output, country)
                if reference is not None:
                    n = min(n, len(reference["q50"]))
                dates = pd.date_range(latent_start, periods=n, freq="D")
                for method, label, color in METHODS:
                    values = posterior[method][country_index, :, :n]
                    q05, q50, q95 = np.quantile(values, [0.05, 0.5, 0.95], axis=0)
                    ax.fill_between(
                        dates, q05, q95, color=color, alpha=0.12,
                        linewidth=0,
                    )
                    ax.plot(dates, q50, color=color, linewidth=1.3, label=label)
                if reference is not None:
                    ax.fill_between(
                        dates,
                        reference["q05"][:n],
                        reference["q95"][:n],
                        color=MCMC_COLOR,
                        alpha=0.10,
                        linewidth=0,
                    )
                    ax.plot(
                        dates,
                        reference["q50"][:n],
                        color=MCMC_COLOR,
                        linewidth=1.35,
                        label="MCMC",
                    )
                ax.set_title(country)
                ax.set_ylabel(r"$R_{e,t}$")
                format_date_axis(ax, min_ticks=3, max_ticks=5)
            for ax in axes.flat[len(page_countries):]:
                ax.axis("off")
            handles, labels = axes.flat[0].get_legend_handles_labels()
            fig.legend(handles, labels, loc="upper center", ncol=3)
            fig.subplots_adjust(
                left=0.075,
                right=0.98,
                top=0.925,
                bottom=0.055,
                hspace=0.43,
                wspace=0.33,
            )
            with plt.rc_context({"savefig.bbox": None, "savefig.pad_inches": 0.0}):
                pdf.savefig(fig, bbox_inches=None)
                if page_number == 0:
                    fig.savefig(output / "smoke_preview.pdf", bbox_inches=None)
            plt.close(fig)
    return output_path
