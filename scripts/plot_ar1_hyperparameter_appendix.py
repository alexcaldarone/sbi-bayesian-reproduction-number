"""Rebuild the AR(1) hyperparameter appendix figures from cached draws.

This script performs no posterior evaluation.  It uses the cached Swiss
posterior draws produced by the paper-artifact pipeline and writes portrait
vector figures whose time-series panels are less horizontally stretched.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402


REPO_ROOT = Path(__file__).resolve().parents[1]
OBSERVED_START = date(2020, 8, 31)
LATENT_START = OBSERVED_START - timedelta(days=27)

COLORS = {
    "fixed": "#0072B2",
    "mcmc": "#009E73",
    "sigma": "#8E6BBE",
    "phi": "#A6761D",
    "phi_sigma": "#7B3294",
    "reference": "#222222",
}


@dataclass
class PosteriorSamples:
    L: np.ndarray
    I: np.ndarray
    phi: np.ndarray | None = None
    sigma: np.ndarray | None = None

    @property
    def R(self) -> np.ndarray:
        return np.exp(self.L)


def _resolve(path: str | Path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else REPO_ROOT / path


def _load_samples(path: str | Path) -> PosteriorSamples:
    with np.load(_resolve(path)) as data:
        return PosteriorSamples(
            L=np.asarray(data["L"], dtype=float),
            I=np.asarray(data["I"], dtype=float),
            phi=np.asarray(data["phi"], dtype=float) if "phi" in data else None,
            sigma=np.asarray(data["sigma"], dtype=float) if "sigma" in data else None,
        )


def _read_config(path: str | Path) -> dict[str, object]:
    with _resolve(path).open(encoding="utf-8") as handle:
        return json.load(handle)


def _mean_mcmc_quantiles(path: str | Path) -> pd.DataFrame:
    frame = pd.read_csv(_resolve(path))
    frame = frame.loc[frame["method"].eq("MCMC")].copy()
    if frame.empty:
        raise ValueError(f"no MCMC rows found in {path}")
    frame["date"] = pd.to_datetime(frame["date"])
    averaged = (
        frame.groupby("date", as_index=False)[["center", "lower", "upper"]]
        .mean()
        .sort_values("date")
    )
    averaged["n_replicates"] = int(frame["isim"].nunique())
    return averaged


def _apply_style() -> None:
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
            "legend.fontsize": 7.2,
            "legend.frameon": False,
            "pdf.fonttype": 42,
        }
    )


def _latent_dates(n: int) -> pd.DatetimeIndex:
    return pd.date_range(LATENT_START, periods=n, freq="D")


def _format_dates(ax: plt.Axes) -> None:
    locator = mdates.AutoDateLocator(minticks=4, maxticks=6)
    ax.xaxis.set_major_locator(locator)
    ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))


def _plot_band(
    ax: plt.Axes,
    dates: pd.DatetimeIndex,
    samples: np.ndarray,
    *,
    label: str,
    color: str,
) -> None:
    q05, q50, q95 = np.quantile(samples, (0.05, 0.50, 0.95), axis=0)
    ax.fill_between(dates, q05, q95, color=color, alpha=0.18, linewidth=0)
    ax.plot(dates, q50, color=color, linewidth=1.7, label=label)


def _plot_trajectory_panels(
    axes: np.ndarray,
    fixed: PosteriorSamples,
    inferred: PosteriorSamples,
    r_mcmc: pd.DataFrame,
    i_mcmc: pd.DataFrame,
    *,
    inferred_label: str,
    inferred_color: str,
) -> None:
    for ax, fixed_raw, inferred_raw, mcmc, ylabel in (
        (axes[0], fixed.R, inferred.R, r_mcmc, r"$R_{e,t}$"),
        (axes[1], fixed.I, inferred.I, i_mcmc, "infections"),
    ):
        fixed_dates = _latent_dates(fixed_raw.shape[1])
        inferred_dates = _latent_dates(inferred_raw.shape[1])
        mcmc_dates = pd.DatetimeIndex(mcmc["date"])
        dates = fixed_dates.intersection(inferred_dates).intersection(mcmc_dates)
        fixed_aligned = fixed_raw[:, fixed_dates.get_indexer(dates)]
        inferred_aligned = inferred_raw[:, inferred_dates.get_indexer(dates)]
        mcmc_aligned = mcmc.set_index("date").reindex(dates)

        _plot_band(
            ax,
            dates,
            fixed_aligned,
            label=r"BayesFlow, fixed $\phi,\sigma$",
            color=COLORS["fixed"],
        )
        _plot_band(
            ax,
            dates,
            inferred_aligned,
            label=inferred_label,
            color=inferred_color,
        )
        n_replicates = int(mcmc_aligned["n_replicates"].iloc[0])
        ax.fill_between(
            dates,
            mcmc_aligned["lower"],
            mcmc_aligned["upper"],
            color=COLORS["mcmc"],
            alpha=0.12,
            linewidth=0,
            label=f"MCMC 90% interval (mean of {n_replicates} runs)",
        )
        ax.plot(
            dates,
            mcmc_aligned["center"],
            color=COLORS["mcmc"],
            linewidth=1.7,
            label=f"MCMC median (mean of {n_replicates} runs)",
        )
        ax.set_ylabel(ylabel)
        ax.legend(ncol=2, loc="upper left")
        _format_dates(ax)


def _plot_scalar(
    ax: plt.Axes,
    samples: np.ndarray,
    *,
    xlabel: str,
    prior_limits: tuple[float, float],
    fixed_value: float | None,
    color: str,
) -> None:
    ax.hist(samples, bins=35, density=True, color=color, alpha=0.65,
            label="Swiss posterior")
    median = float(np.median(samples))
    q05, q95 = np.quantile(samples, (0.05, 0.95))
    ax.axvline(
        median,
        color=color,
        linewidth=1.8,
        label=f"posterior median {median:.3f} (90%: {q05:.3f}-{q95:.3f})",
    )
    if fixed_value is not None:
        ax.axvline(
            fixed_value,
            color=COLORS["reference"],
            linewidth=1.3,
            linestyle="--",
            label=f"fixed-model value {fixed_value:.2f}",
        )
    ax.set_xlim(*prior_limits)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("density")
    ax.legend(ncol=1, loc="upper left")


def _save(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches=None, pad_inches=0)
    plt.close(fig)


def plot_sigma(
    fixed: PosteriorSamples,
    inferred: PosteriorSamples,
    r_mcmc: pd.DataFrame,
    i_mcmc: pd.DataFrame,
    config: dict[str, object],
    output: Path,
) -> None:
    if inferred.sigma is None:
        raise ValueError("the inferred-sigma cache contains no sigma draws")
    fig, axes = plt.subplots(
        3,
        1,
        figsize=(5.4, 6.6),
        gridspec_kw={"height_ratios": [1.0, 1.0, 0.85]},
    )
    _plot_trajectory_panels(
        axes,
        fixed,
        inferred,
        r_mcmc,
        i_mcmc,
        inferred_label=r"BayesFlow, inferred $\sigma$",
        inferred_color=COLORS["sigma"],
    )
    _plot_scalar(
        axes[2],
        inferred.sigma,
        xlabel=r"AR(1) innovation standard deviation $\sigma$",
        prior_limits=(float(config["sigma_lo"]), float(config["sigma_hi"])),
        fixed_value=None,
        color=COLORS["sigma"],
    )
    fig.tight_layout(pad=0.8)
    _save(fig, output)


def plot_phi(
    fixed: PosteriorSamples,
    inferred: PosteriorSamples,
    r_mcmc: pd.DataFrame,
    i_mcmc: pd.DataFrame,
    config: dict[str, object],
    output: Path,
) -> None:
    if inferred.phi is None:
        raise ValueError("the inferred-phi cache contains no phi draws")
    fig, axes = plt.subplots(
        3,
        1,
        figsize=(5.4, 6.6),
        gridspec_kw={"height_ratios": [1.0, 1.0, 0.85]},
    )
    _plot_trajectory_panels(
        axes,
        fixed,
        inferred,
        r_mcmc,
        i_mcmc,
        inferred_label=r"BayesFlow, inferred $\phi$",
        inferred_color=COLORS["phi"],
    )
    _plot_scalar(
        axes[2],
        inferred.phi,
        xlabel=r"AR(1) persistence $\phi$",
        prior_limits=(float(config["phi_lo"]), float(config["phi_hi"])),
        fixed_value=float(config.get("phi", 0.95)),
        color=COLORS["phi"],
    )
    fig.tight_layout(pad=0.8)
    _save(fig, output)


def plot_phi_sigma(
    fixed: PosteriorSamples,
    inferred: PosteriorSamples,
    r_mcmc: pd.DataFrame,
    i_mcmc: pd.DataFrame,
    config: dict[str, object],
    output: Path,
) -> None:
    if inferred.phi is None or inferred.sigma is None:
        raise ValueError("the joint cache must contain phi and sigma draws")
    fig, axes = plt.subplots(
        4,
        1,
        figsize=(5.4, 7.8),
        gridspec_kw={"height_ratios": [1.0, 1.0, 0.85, 0.85]},
    )
    _plot_trajectory_panels(
        axes,
        fixed,
        inferred,
        r_mcmc,
        i_mcmc,
        inferred_label=r"BayesFlow, inferred $\phi,\sigma$",
        inferred_color=COLORS["phi_sigma"],
    )
    _plot_scalar(
        axes[2],
        inferred.phi,
        xlabel=r"AR(1) persistence $\phi$",
        prior_limits=(float(config["phi_lo"]), float(config["phi_hi"])),
        fixed_value=float(config.get("phi", 0.95)),
        color=COLORS["phi"],
    )
    _plot_scalar(
        axes[3],
        inferred.sigma,
        xlabel=r"AR(1) innovation standard deviation $\sigma$",
        prior_limits=(float(config["sigma_lo"]), float(config["sigma_hi"])),
        fixed_value=float(config.get("sigma", 0.08)),
        color=COLORS["sigma"],
    )
    fig.tight_layout(pad=0.8)
    _save(fig, output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cache-dir", default="results/paper_artifacts/cache"
    )
    parser.add_argument(
        "--output-dir", default="results/paper_artifacts/figures"
    )
    parser.add_argument(
        "--sigma-config",
        default="results/2026-07-12-1826-sbi-ou-li-smooth-6843824/config.json",
    )
    parser.add_argument(
        "--phi-config",
        default="results/2026-07-14-1600-sbi-ou-li-smooth-7084010/config.json",
    )
    parser.add_argument(
        "--phi-sigma-config",
        default="results/2026-07-14-1600-sbi-ou-li-smooth-7084000/config.json",
    )
    parser.add_argument("--mcmc-r", default="data/raw/posterior_R_quantiles.csv")
    parser.add_argument("--mcmc-i", default="data/raw/posterior_I_quantiles.csv")
    args = parser.parse_args()

    cache = _resolve(args.cache_dir)
    output = _resolve(args.output_dir)
    fixed = _load_samples(cache / "sigma_fixed_real_samples.npz")
    sigma = _load_samples(cache / "sigma_inferred_real_samples.npz")
    phi = _load_samples(
        cache / "bayesflow_real_samples_2026-07-14-1600-sbi-ou-li-smooth-7084010.npz"
    )
    phi_sigma = _load_samples(
        cache / "bayesflow_real_samples_2026-07-14-1600-sbi-ou-li-smooth-7084000.npz"
    )
    r_mcmc = _mean_mcmc_quantiles(args.mcmc_r)
    i_mcmc = _mean_mcmc_quantiles(args.mcmc_i)

    _apply_style()
    plot_sigma(
        fixed,
        sigma,
        r_mcmc,
        i_mcmc,
        _read_config(args.sigma_config),
        output / "inferred_sigma_extension.pdf",
    )
    plot_phi(
        fixed,
        phi,
        r_mcmc,
        i_mcmc,
        _read_config(args.phi_config),
        output / "inferred_phi_extension.pdf",
    )
    plot_phi_sigma(
        fixed,
        phi_sigma,
        r_mcmc,
        i_mcmc,
        _read_config(args.phi_sigma_config),
        output / "inferred_phi_sigma_extension.pdf",
    )
    print(f"wrote AR(1) appendix figures to {output}")


if __name__ == "__main__":
    main()
