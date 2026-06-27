"""Plot helpers: rank histograms, true-vs-mean scatter, posterior bands, L-bands."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.figure import Figure
import numpy as np
import torch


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


def savefig(fig: Figure, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=100, bbox_inches="tight")


# --------------------------------------------------------------- framework-level figures
# These consume the standard view samples / truth so every model is plotted identically.

_VIEW_YLABEL = {
    "L": r"$L_t = \log R_e(t)$",
    "R": r"$R_e(t)$",
    "I": "infections $I_t$",
    "log1p_I": r"$\log(1 + I_t)$",
    "tau2": r"$\tau^2$",
}


def truth_for_view(view: str, dataset):
    """Ground-truth array (N, n_t) for a standard view, derived from an EvalDataset."""
    if view == "L":
        return dataset.L_np
    if view == "R":
        return None if dataset.L_np is None else np.exp(dataset.L_np)
    if view == "I":
        return dataset.I_np
    if view == "log1p_I":
        return None if dataset.I_np is None else np.log1p(np.clip(dataset.I_np, 0.0, None))
    if view == "tau2":
        return None if dataset.theta_np is None else dataset.theta_np[:, 0:1]
    return None


def plot_recovery_grid(samples: np.ndarray, truth: np.ndarray, *,
                       idxs=None, n_show: int = 9, ylabel: str = "",
                       title: str = "", hline: float | None = None) -> Figure:
    """Grid of posterior bands (median + 10-90% + 5-95%) vs truth for several cases.

    samples: (N, S, n_t); truth: (N, n_t).
    """
    n = samples.shape[0]
    if idxs is None:
        n_show = min(n_show, n)
        idxs = np.linspace(0, n - 1, n_show, dtype=int)
    side = int(np.ceil(np.sqrt(len(idxs))))
    fig, axes = plt.subplots(side, side, figsize=(4.2 * side, 3.0 * side), squeeze=False)
    days = np.arange(samples.shape[-1])
    for k, idx in enumerate(idxs):
        ax = axes[k // side, k % side]
        s = samples[idx]
        q05, q10, q50, q90, q95 = np.percentile(s, [5, 10, 50, 90, 95], axis=0)
        ax.fill_between(days, q05, q95, color="C0", alpha=0.15)
        ax.fill_between(days, q10, q90, color="C0", alpha=0.30, label="post 10-90%")
        ax.plot(days, q50, color="C0", lw=1.6, label="post median")
        ax.plot(days, truth[idx], color="C1", lw=1.6, label="true")
        if hline is not None:
            ax.axhline(hline, color="black", lw=0.7, ls="--")
        ax.set_title(f"case {int(idx)}", fontsize=9)
        if k == 0:
            ax.legend(fontsize=7)
            ax.set_ylabel(ylabel)
    for k in range(len(idxs), side * side):
        axes[k // side, k % side].axis("off")
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    return fig


def plot_coverage_curves(curves: dict, *, title: str = "") -> Figure:
    """Per-time empirical coverage vs nominal level. ``curves`` = {pct: (n_t,) array}."""
    fig, ax = plt.subplots(figsize=(9, 4))
    for pct, arr in sorted(curves.items()):
        line, = ax.plot(arr, lw=1.8, label=f"nominal {pct}%")
        ax.axhline(pct / 100, color=line.get_color(), ls=":", lw=0.7)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("day index")
    ax.set_ylabel("empirical coverage")
    if title:
        ax.set_title(title)
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    return fig


def plot_rank_hist(ranks: np.ndarray, n_post: int, *, title: str = "",
                   bins: int = 40) -> Figure:
    """SBC rank histogram (aggregated over cases and time) with the uniform reference."""
    agg = np.asarray(ranks).reshape(-1)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.hist(agg, bins=bins, range=(0, n_post), color="C0", alpha=0.8, edgecolor="white")
    ax.axhline(len(agg) / bins, color="C1", ls="--", label="uniform")
    ax.set_xlabel(f"rank among {n_post} samples")
    ax.set_ylabel("count")
    if title:
        ax.set_title(title)
    ax.legend(fontsize=8)
    fig.tight_layout()
    return fig


def make_model_figures(result, dataset, out_dir, *, n_show: int = 9) -> None:
    """Write the standard per-model figure set (recovery grids, coverage, SBC ranks)."""
    out_dir = Path(out_dir)
    label = result.label

    for view, samp in result.samples.items():
        truth = truth_for_view(view, dataset)
        if truth is None or view == "tau2":
            continue
        fig = plot_recovery_grid(
            samp, truth, n_show=n_show, ylabel=_VIEW_YLABEL.get(view, view),
            title=f"{label}: {view} recovery", hline=1.0 if view == "R" else None)
        savefig(fig, out_dir / "plots" / f"recovery_{view}.png")
        plt.close(fig)

    # coverage curves: group result.curves by view
    by_view: dict[str, dict[int, np.ndarray]] = {}
    for key, arr in result.curves.items():
        view, _, suffix = key.partition(".")
        if suffix.startswith("coverage_"):
            by_view.setdefault(view, {})[int(suffix.split("_")[1])] = arr
    for view, curves in by_view.items():
        fig = plot_coverage_curves(curves, title=f"{label}: per-time coverage ({view})")
        savefig(fig, out_dir / "plots" / f"coverage_{view}.png")
        plt.close(fig)

    n_post = result.meta.get("n_post", 1000)
    for view, ranks in result.ranks.items():
        fig = plot_rank_hist(ranks, n_post, title=f"{label}: SBC ranks ({view})")
        savefig(fig, out_dir / "plots" / f"sbc_ranks_{view}.png")
        plt.close(fig)


def _band_panel(ax, samples_1case, truth_ref, *, ylabel, title, hline=None):
    """One posterior-band panel vs a (possibly shorter) reference truth curve."""
    days = np.arange(samples_1case.shape[-1])
    q05, q50, q95 = np.percentile(samples_1case, [5, 50, 95], axis=0)
    ax.fill_between(days, q05, q95, color="C0", alpha=0.3, label="post 5-95%")
    ax.plot(days, q50, color="C0", lw=1.8, label="post median")
    if truth_ref is not None:
        n_ref = min(len(truth_ref), len(days))
        ax.plot(np.arange(n_ref), truth_ref[:n_ref], color="C1", lw=2, label="reference")
    if hline is not None:
        ax.axhline(hline, color="black", lw=0.8, ls="--")
    ax.set_xlabel("day index")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend(fontsize=8)


def plot_real_recovery(samples: dict, dataset, out_dir, *, label: str = "") -> dict:
    """Posterior R (+ I) bands at the real window vs the MCMC reference; returns point metrics.

    ``samples`` is the single-case adapter output ({"L":(1,S,nd), "I":(1,S,nd)|...}).
    """
    out_dir = Path(out_dir)
    have_I = "I" in samples and dataset.I_true is not None
    ncol = 2 if have_I else 1
    fig, axes = plt.subplots(1, ncol, figsize=(7 * ncol, 4.5), squeeze=False)

    R_samp = np.exp(samples["L"][0]) if "L" in samples else None
    metrics: dict = {}
    if R_samp is not None:
        _band_panel(axes[0, 0], R_samp, dataset.R_true,
                    ylabel=r"$R_e(t)$", title=f"{label}: R at real D", hline=1.0)
        if dataset.R_true is not None:
            n_ref = min(len(dataset.R_true), R_samp.shape[-1])
            R_q05, R_q50, R_q95 = np.percentile(R_samp[:, :n_ref], [5, 50, 95], axis=0)
            ref = dataset.R_true[:n_ref]
            metrics = {
                "n_ref": int(n_ref),
                "rmse_R_vs_R_true": float(np.sqrt(np.mean((R_q50 - ref) ** 2))),
                "bias_R_vs_R_true": float(np.mean(R_q50 - ref)),
                "coverage90_R_true": float(np.mean((R_q05 <= ref) & (ref <= R_q95))),
            }
    if have_I:
        _band_panel(axes[0, 1], samples["I"][0], dataset.I_true,
                    ylabel="infections $I_t$", title=f"{label}: I at real D")
    fig.tight_layout()
    savefig(fig, out_dir / "plots" / f"real_recovery_{label}.png")
    plt.close(fig)
    return metrics
