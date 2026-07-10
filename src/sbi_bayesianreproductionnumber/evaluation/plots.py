"""Plot helpers: rank histograms, true-vs-mean scatter, posterior bands, L-bands."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.figure import Figure
import numpy as np
import plotly.graph_objects as go
import torch

from .figure_io import save_vector


def plot_rank_histogram(ax, ranks: np.ndarray, n_samples: int, *,
                        bins: int = 20, color: str = "steelblue",
                        title: str | None = None) -> None:
    ax.hist(ranks, bins=bins, range=(0, n_samples), density=True, color=color)
    ax.axhline(1.0 / n_samples * (n_samples / bins), color="black", ls="--", lw=1)
    if title:
        ax.set_title(title)
    ax.set_xlabel(r"rank of true $\tau$ in posterior")


def plot_true_vs_posterior_mean(ax, out: dict, *, label: str = "") -> None:
    ax.scatter(out["true"], out["mean"], s=10, alpha=0.5)
    ax.errorbar(out["true"], out["mean"],
                yerr=[out["mean"] - out["q025"], out["q975"] - out["mean"]],
                fmt="none", alpha=0.2, lw=0.5)
    lim = max(out["true"].max(), out["mean"].max())
    ax.plot([0, lim], [0, lim], "k--", lw=1, label="y=x")
    if label:
        ax.set_title(label)
    ax.set_xlabel(r"true $\tau^2$")
    ax.set_ylabel(r"posterior mean $\tau^2$")
    ax.legend()


def plot_tau2_posterior_hist(ax, samples: np.ndarray, true_tau2: float, *,
                             color: str = "steelblue",
                             title: str | None = None) -> None:
    ax.hist(samples, bins=50, density=True, alpha=0.75, color=color)
    ax.axvline(true_tau2, color="black", lw=1.5,
               label=rf"true $\tau^2$ = {true_tau2:.4f}")
    if title:
        ax.set_title(title)
    ax.set_xlabel(r"$\tau^2$")
    ax.legend(fontsize=8)


def plot_L_band(ax, samples: np.ndarray, *, n_dyn: int | None = None,
                color: str = "steelblue", label: str = "",
                L_true: np.ndarray | None = None) -> None:
    """samples: (n_samples, n_dyn) or (n_samples, n_dyn + extra). Plots median + 95% band."""
    if n_dyn is None:
        n_dyn = samples.shape[-1]
    L_only = samples[:, :n_dyn]
    med = np.quantile(L_only, 0.5, axis=0)
    lo = np.quantile(L_only, 0.025, axis=0)
    hi = np.quantile(L_only, 0.975, axis=0)
    ax.fill_between(range(n_dyn), lo, hi, alpha=0.25, color=color)
    ax.plot(med, color=color, lw=2, label=label)
    if L_true is not None:
        ax.plot(L_true, color="black", lw=2, label="true")
    ax.set_xlabel("paper day index")
    ax.set_ylabel(r"$L_t = \log R_e(t)$")


def savefig(fig: Figure | go.Figure, path: str | Path) -> None:
    """Save a figure to ``path``.

    Plotly figures are routed through :func:`figure_io.save_vector` (PDF + SVG + PNG,
    thesis style). Matplotlib figures fall back to the legacy PNG export so scripts
    not yet migrated keep working.
    """
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    if isinstance(fig, go.Figure):
        save_vector(fig, path)
    else:
        fig.savefig(path, dpi=100, bbox_inches="tight")
