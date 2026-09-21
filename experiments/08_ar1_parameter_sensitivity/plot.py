"""Paper-style Swiss appendix figures for inferred AR(1) parameters."""

from __future__ import annotations

import csv
from dataclasses import dataclass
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
    PHI_COLOR,
    PHI_SIGMA_COLOR,
    SIGMA_COLOR,
    TRUTH_COLOR,
    apply_publication_style,
    format_date_axis,
    save_pdf,
)


@dataclass
class Samples:
    L: np.ndarray
    I: np.ndarray
    phi: np.ndarray | None = None
    sigma: np.ndarray | None = None

    @property
    def R(self) -> np.ndarray:
        return np.exp(self.L)


def _load(path: Path, *, swiss: bool) -> Samples:
    with np.load(path) as data:
        prefix = "swiss_" if swiss else ""
        return Samples(
            L=np.asarray(data[f"{prefix}L"], dtype=float),
            I=np.asarray(data[f"{prefix}I"], dtype=float),
            phi=np.asarray(data[f"{prefix}phi"], dtype=float)
            if f"{prefix}phi" in data else None,
            sigma=np.asarray(data[f"{prefix}sigma"], dtype=float)
            if f"{prefix}sigma" in data else None,
        )


def _mcmc(reference_output: Path) -> dict[str, pd.DataFrame]:
    path = reference_output / "swiss_comparison.csv"
    if not path.exists():
        return {}
    with path.open() as handle:
        rows = list(csv.DictReader(handle))
    if not rows or not {"method", "target", "index", "q05", "q50", "q95"} <= set(rows[0]):
        return {}
    result = {}
    for target in ("R", "I"):
        selected = sorted(
            [row for row in rows if row["method"] == "mcmc" and row["target"] == target],
            key=lambda row: int(row["index"]),
        )
        if selected:
            result[target] = pd.DataFrame({
                "q05": [float(row["q05"]) for row in selected],
                "q50": [float(row["q50"]) for row in selected],
                "q95": [float(row["q95"]) for row in selected],
            })
    return result


def _band(ax, dates, samples, *, label: str, color: str) -> None:
    q05, q50, q95 = np.quantile(samples, [0.05, 0.5, 0.95], axis=0)
    ax.fill_between(dates, q05, q95, color=color, alpha=0.18, linewidth=0)
    ax.plot(dates, q50, color=color, linewidth=1.7, label=label)


def _trajectories(
    axes,
    fixed: Samples,
    inferred: Samples,
    mcmc: dict[str, pd.DataFrame],
    dates: pd.DatetimeIndex,
    *,
    method_label: str,
    fixed_color: str,
    inferred_label: str,
    inferred_color: str,
) -> None:
    for ax, target, fixed_values, inferred_values, ylabel in (
        (axes[0], "R", fixed.R, inferred.R, r"$R_{e,t}$"),
        (axes[1], "I", fixed.I, inferred.I, "infections"),
    ):
        n = min(
            len(dates), fixed_values.shape[1], inferred_values.shape[1],
            len(mcmc[target]) if target in mcmc else len(dates),
        )
        common = dates[:n]
        _band(
            ax, common, fixed_values[:, :n],
            label=method_label + r", fixed $\phi,\sigma$", color=fixed_color,
        )
        _band(
            ax, common, inferred_values[:, :n],
            label=inferred_label, color=inferred_color,
        )
        if target in mcmc:
            frame = mcmc[target].iloc[:n]
            ax.fill_between(
                common, frame["q05"], frame["q95"], color=MCMC_COLOR,
                alpha=0.12, linewidth=0,
            )
            ax.plot(
                common, frame["q50"], color=MCMC_COLOR, linewidth=1.7,
                label="MCMC median",
            )
        ax.set_ylabel(ylabel)
        ax.legend(ncol=2, loc="upper left")
        format_date_axis(ax, min_ticks=4, max_ticks=6)


def _scalar(
    ax,
    samples: np.ndarray,
    *,
    xlabel: str,
    limits: tuple[float, float],
    fixed_value: float | None,
    color: str,
) -> None:
    samples = np.asarray(samples).reshape(-1)
    ax.hist(samples, bins=35, density=True, color=color, alpha=0.65, label="Swiss posterior")
    median = float(np.median(samples))
    q05, q95 = np.quantile(samples, [0.05, 0.95])
    ax.axvline(
        median, color=color, linewidth=1.8,
        label=f"posterior median {median:.3f} (90%: {q05:.3f}–{q95:.3f})",
    )
    if fixed_value is not None:
        ax.axvline(
            fixed_value, color=TRUTH_COLOR, linewidth=1.3, linestyle="--",
            label=f"fixed-model value {fixed_value:.2f}",
        )
    ax.set_xlim(*limits)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("density")
    ax.legend(ncol=1, loc="upper left")


def _one_figure(
    config: dict,
    output: Path,
    reference_output: Path,
    method: str,
    variant: str,
) -> Path:
    method_label = "BayesFlow" if method == "bayesflow" else "CFM"
    fixed_color = BAYESFLOW_COLOR if method == "bayesflow" else CFM_COLOR
    fixed = _load(output / f"fixed_swiss_{method}.npz", swiss=False)
    inferred = _load(output / f"posteriors/{method}_{variant}.npz", swiss=True)
    reference = _mcmc(reference_output)
    latent_start = date.fromisoformat(str(config["evaluation"]["swiss_start_date"])) - timedelta(
        days=int(config["simulator"]["k_m"]) - 1
    )
    dates = pd.date_range(latent_start, periods=fixed.L.shape[1], freq="D")
    parameters = {
        "infer_sigma": ("sigma",),
        "infer_phi": ("phi",),
        "infer_phi_sigma": ("phi", "sigma"),
    }[variant]
    figure_height = 6.6 if len(parameters) == 1 else 7.8
    fig, axes = plt.subplots(
        2 + len(parameters),
        1,
        figsize=(5.4, figure_height),
        gridspec_kw={"height_ratios": [1.0, 1.0] + [0.85] * len(parameters)},
    )
    inferred_color = {
        "infer_sigma": SIGMA_COLOR,
        "infer_phi": PHI_COLOR,
        "infer_phi_sigma": PHI_SIGMA_COLOR,
    }[variant]
    parameter_text = r"$\sigma$" if variant == "infer_sigma" else (
        r"$\phi$" if variant == "infer_phi" else r"$\phi,\sigma$"
    )
    _trajectories(
        axes, fixed, inferred, reference, dates,
        method_label=method_label,
        fixed_color=fixed_color,
        inferred_label=f"{method_label}, inferred {parameter_text}",
        inferred_color=inferred_color,
    )
    simulator = config["simulator"]
    for ax, parameter in zip(axes[2:], parameters, strict=True):
        if parameter == "phi":
            _scalar(
                ax, inferred.phi, xlabel=r"AR(1) persistence $\phi$",
                limits=tuple(simulator["phi_range"]), fixed_value=float(simulator["phi"]),
                color=PHI_COLOR,
            )
        else:
            _scalar(
                ax, inferred.sigma,
                xlabel=r"AR(1) innovation standard deviation $\sigma$",
                limits=tuple(simulator["sigma_range"]),
                fixed_value=None if variant == "infer_sigma" else float(simulator["sigma"]),
                color=SIGMA_COLOR,
            )
    fig.tight_layout(pad=0.8)
    stem = variant.removeprefix("infer_")
    return save_pdf(
        fig, output / f"{method}_inferred_{stem}_extension.pdf",
        preserve_page_size=True,
    )


def render_paper_figures(
    config: dict,
    output: Path,
    reference_output: Path,
) -> list[Path]:
    apply_publication_style()
    outputs = []
    for method in ("bayesflow", "cfm"):
        for variant in ("infer_sigma", "infer_phi", "infer_phi_sigma"):
            outputs.append(_one_figure(config, output, reference_output, method, variant))
    for parameter in ("sigma", "phi", "phi_sigma"):
        shutil.copyfile(
            output / f"bayesflow_inferred_{parameter}_extension.pdf",
            output / f"inferred_{parameter}_extension.pdf",
        )
    shutil.copyfile(output / "inferred_phi_sigma_extension.pdf", output / "smoke_preview.pdf")
    return outputs
