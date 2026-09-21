"""Paper figures for the count-misspecification experiment."""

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

from sbi_bayesianreproductionnumber.evaluation.mcmc import load_mcmc_posterior
from sbi_bayesianreproductionnumber.evaluation.publication import (
    BAYESFLOW_COLOR,
    CFM_COLOR,
    MCMC_COLOR,
    TRUTH_COLOR,
    apply_publication_style,
    format_date_axis,
    save_pdf,
)


PAPER_FIGSIZES = {
    100: (499.822 / 72, 267.618 / 72),
    10: (502.447 / 72, 267.618 / 72),
}


NEURAL_METHODS = (
    ("bayesflow_cnn_lstm", "BayesFlow", BAYESFLOW_COLOR),
    ("cfm", "CFM", CFM_COLOR),
)


def _curve(output: Path, setting: str, method: str, target: str) -> dict[str, np.ndarray]:
    payload = json.loads(
        (output / f"evaluations/{setting}/{method}.json").read_text()
    )
    return {
        name: np.asarray(values[0], dtype=float)
        for name, values in payload["curves"][target].items()
    }


def _mcmc_curves(output: Path, setting: str) -> dict[str, dict[str, np.ndarray]] | None:
    directory = output / f"mcmc/assumed_poisson/{setting}/000"
    if not (directory / "completed.flag").exists():
        return None
    posterior = load_mcmc_posterior(directory)
    result = {}
    for target, samples in (("R", np.exp(posterior.L)), ("I", posterior.I)):
        q05, q50, q95 = np.quantile(samples, [0.05, 0.5, 0.95], axis=0)
        result[target] = {"lower": q05, "median": q50, "upper": q95}
    return result


def render_paper_figures(config: dict, output: Path) -> list[Path]:
    """Reproduce the paired R/I example figures used in the paper."""

    apply_publication_style()
    latent_start = date(2020, 8, 31) - timedelta(
        days=int(config["simulator"]["k_m"]) - 1
    )
    outputs = []
    for gamma in (100, 10):
        setting = f"gamma_{gamma}"
        neural = {
            method: {target: _curve(output, setting, method, target) for target in ("R", "I")}
            for method, _, _ in NEURAL_METHODS
        }
        mcmc = _mcmc_curves(output, setting)
        fig, axes = plt.subplots(1, 2, figsize=PAPER_FIGSIZES[gamma])
        for ax, target in zip(axes, ("R", "I"), strict=True):
            truth = neural["bayesflow_cnn_lstm"][target]["truth"]
            n = min(
                len(truth),
                *(len(neural[method][target]["median"]) for method, _, _ in NEURAL_METHODS),
                *([len(mcmc[target]["median"])] if mcmc is not None else []),
            )
            dates = pd.date_range(latent_start, periods=n, freq="D")
            ax.plot(
                dates,
                truth[:n],
                color=TRUTH_COLOR,
                linewidth=1.4,
                label="simulated truth",
            )
            for method, label, color in NEURAL_METHODS:
                values = neural[method][target]
                ax.fill_between(
                    dates,
                    values["lower"][:n],
                    values["upper"][:n],
                    color=color,
                    alpha=0.11,
                    linewidth=0,
                )
                ax.plot(
                    dates,
                    values["median"][:n],
                    color=color,
                    linewidth=1.35,
                    label=label,
                )
            if mcmc is not None:
                values = mcmc[target]
                ax.fill_between(
                    dates,
                    values["lower"][:n],
                    values["upper"][:n],
                    color=MCMC_COLOR,
                    alpha=0.045,
                    linewidth=0,
                )
                ax.plot(
                    dates,
                    values["median"][:n],
                    color=MCMC_COLOR,
                    linewidth=1.35,
                    label="MCMC (Poisson)",
                )
            ax.set_ylabel(r"$R_{e,t}$" if target == "R" else "infections")
            ax.set_xlabel("date")
            ax.set_box_aspect(1)
            format_date_axis(ax)
        axes[0].legend(ncol=1, loc="upper left")
        fig.suptitle(rf"NegBin $\gamma={gamma}$")
        fig.tight_layout()
        path = save_pdf(
            fig,
            output / f"gamma_{gamma}.pdf",
            preserve_page_size=True,
        )
        outputs.append(path)
        if gamma == 10:
            shutil.copyfile(path, output / "smoke_preview.pdf")
    return outputs
