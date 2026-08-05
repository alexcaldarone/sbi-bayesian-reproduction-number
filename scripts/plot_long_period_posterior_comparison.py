#!/usr/bin/env python3
"""Plot long-period Swiss posteriors from MCMC and rolling neural methods.

The neural summaries are aligned to the MCMC summaries by calendar date.  The
resulting paper figure compares pointwise 5%, 50%, and 95% posterior quantiles
for the effective reproduction number and latent infections.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ROLLING_RUN = (
    REPO_ROOT
    / "results"
    / "rolling_window_evaluation"
    / "2026-07-16-1554-W70_evaluation"
)
DEFAULT_MCMC = REPO_ROOT / "data" / "raw" / "long_period" / "mcmc_tau_quantiles.csv"
DEFAULT_OUTPUT = (
    REPO_ROOT
    / "results"
    / "paper_artifacts"
    / "figures"
    / "long_period_posterior_comparison"
)

COLORS = {
    "bayesflow": "#1f77b4",
    "flow_matching": "#d95f02",
    "mcmc": "#2ca02c",
}


def _resolve(path: str | Path) -> Path:
    path = Path(path).expanduser()
    return path if path.is_absolute() else REPO_ROOT / path


def _setup_style() -> None:
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "legend.fontsize": 8.5,
            "figure.dpi": 120,
            "savefig.dpi": 220,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.18,
            "grid.linewidth": 0.6,
        }
    )


def _format_dates(axis: plt.Axes) -> None:
    locator = mdates.AutoDateLocator(minticks=4, maxticks=7)
    axis.xaxis.set_major_locator(locator)
    axis.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))


def _validate_quantiles(
    frame: pd.DataFrame,
    *,
    lower: str,
    median: str,
    upper: str,
    label: str,
) -> None:
    values = frame[[lower, median, upper]].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError(f"{label} contains non-finite posterior quantiles")
    if np.any(values[:, 0] > values[:, 1]) or np.any(values[:, 1] > values[:, 2]):
        raise ValueError(f"{label} posterior quantiles are not ordered")
    if frame["date"].duplicated().any():
        raise ValueError(f"{label} contains duplicate dates")


def _load_neural(path: Path, label: str) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"{label} posterior summary not found: {path}")
    frame = pd.read_csv(path)
    required = {
        "date",
        "R_q05",
        "R_q50",
        "R_q95",
        "I_q05",
        "I_q50",
        "I_q95",
    }
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"{path} is missing columns: {sorted(missing)}")
    frame["date"] = pd.to_datetime(frame["date"])
    for target in ("R", "I"):
        _validate_quantiles(
            frame,
            lower=f"{target}_q05",
            median=f"{target}_q50",
            upper=f"{target}_q95",
            label=f"{label} {target}",
        )
    return frame.sort_values("date")


def _load_mcmc(path: Path, tau: float) -> dict[str, pd.DataFrame]:
    if not path.exists():
        raise FileNotFoundError(f"MCMC posterior summary not found: {path}")
    frame = pd.read_csv(path)
    required = {"Date", "tau", "quantity", "ql", "median", "qu"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"{path} is missing columns: {sorted(missing)}")

    tau_numeric = pd.to_numeric(
        frame["tau"].astype(str).str.replace("tau=", "", regex=False),
        errors="coerce",
    )
    frame = frame[np.isclose(tau_numeric, tau)].copy()
    if frame.empty:
        available = sorted(pd.read_csv(path)["tau"].astype(str).unique())
        raise ValueError(f"tau={tau:g} is unavailable; found {available}")

    frame["date"] = pd.to_datetime(frame["Date"])
    result: dict[str, pd.DataFrame] = {}
    for target in ("R", "I"):
        subset = frame[frame["quantity"].eq(target)][
            ["date", "ql", "median", "qu"]
        ].sort_values("date")
        if subset.empty:
            raise ValueError(f"MCMC summary has no rows for {target}")
        _validate_quantiles(
            subset,
            lower="ql",
            median="median",
            upper="qu",
            label=f"MCMC {target}",
        )
        result[target] = subset
    return result


def _align(
    neural: dict[str, pd.DataFrame],
    mcmc: pd.DataFrame,
    target: str,
) -> pd.DataFrame:
    columns = ["date", f"{target}_q05", f"{target}_q50", f"{target}_q95"]
    aligned: pd.DataFrame | None = None
    for method, frame in neural.items():
        renamed = frame[columns].rename(
            columns={
                f"{target}_q05": f"{target}_q05_{method}",
                f"{target}_q50": f"{target}_q50_{method}",
                f"{target}_q95": f"{target}_q95_{method}",
            }
        )
        if aligned is None:
            aligned = renamed
        else:
            aligned = aligned.merge(
                renamed,
                on="date",
                how="inner",
                validate="one_to_one",
            )
    assert aligned is not None
    aligned = aligned.merge(
        mcmc,
        on="date",
        how="inner",
        validate="one_to_one",
    )
    if aligned.empty:
        raise ValueError(f"the neural and MCMC {target} summaries have no common dates")
    return aligned.sort_values("date")


def _plot_band(
    axis: plt.Axes,
    dates: pd.Series,
    lower: pd.Series,
    median: pd.Series,
    upper: pd.Series,
    *,
    color: str,
    label: str,
    alpha: float,
    linewidth: float,
    zorder: int,
) -> None:
    axis.fill_between(
        dates,
        lower,
        upper,
        color=color,
        alpha=alpha,
        linewidth=0,
        zorder=zorder,
    )
    axis.plot(
        dates,
        median,
        color=color,
        linewidth=linewidth,
        label=label,
        zorder=zorder + 1,
    )


def build_figure(
    *,
    rolling_run: Path,
    mcmc_path: Path,
    tau: float,
    output_stem: Path,
    allow_missing_flow_matching: bool = False,
) -> tuple[Path, Path]:
    neural = {
        "bayesflow": _load_neural(
            rolling_run / "swiss_discrete_nf_marginals.csv",
            "rolling BayesFlow",
        ),
    }
    flow_path = rolling_run / "swiss_flow_matching_marginals.csv"
    if flow_path.exists():
        neural["flow_matching"] = _load_neural(flow_path, "rolling flow matching")
    elif not allow_missing_flow_matching:
        raise FileNotFoundError(
            f"rolling flow-matching posterior summary not found: {flow_path}; "
            "pass --allow-missing-flow-matching to plot the available methods"
        )
    else:
        print(
            "Warning: rolling flow-matching summary is unavailable; "
            "plotting BayesFlow and MCMC only"
        )
    mcmc = _load_mcmc(mcmc_path, tau)

    _setup_style()
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 5.0))

    for axis, target, title, ylabel in (
        (axes[0], "R", "(a) Effective reproduction number", r"$R_{e,t}$"),
        (axes[1], "I", "(b) Latent infections", "infections"),
    ):
        frame = _align(neural, mcmc[target], target)
        dates = frame["date"]

        _plot_band(
            axis,
            dates,
            frame[f"{target}_q05_bayesflow"],
            frame[f"{target}_q50_bayesflow"],
            frame[f"{target}_q95_bayesflow"],
            color=COLORS["bayesflow"],
            label="rolling BayesFlow",
            alpha=0.11,
            linewidth=1.65,
            zorder=1,
        )
        if "flow_matching" in neural:
            _plot_band(
                axis,
                dates,
                frame[f"{target}_q05_flow_matching"],
                frame[f"{target}_q50_flow_matching"],
                frame[f"{target}_q95_flow_matching"],
                color=COLORS["flow_matching"],
                label="rolling flow matching",
                alpha=0.11,
                linewidth=1.65,
                zorder=3,
            )
        _plot_band(
            axis,
            dates,
            frame["ql"],
            frame["median"],
            frame["qu"],
            color=COLORS["mcmc"],
            label=rf"MCMC ($\tau={tau:g}$)",
            alpha=0.10,
            linewidth=2.0,
            zorder=5,
        )

        axis.set_title(title)
        axis.set_xlabel("date")
        axis.set_ylabel(ylabel)
        axis.set_xlim(dates.iloc[0], dates.iloc[-1])
        axis.set_box_aspect(1)
        _format_dates(axis)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.01),
        ncol=3,
        frameon=False,
    )
    fig.subplots_adjust(left=0.08, right=0.985, top=0.95, bottom=0.18, wspace=0.24)

    output_stem.parent.mkdir(parents=True, exist_ok=True)
    png_path = output_stem.with_suffix(".png")
    pdf_path = output_stem.with_suffix(".pdf")
    fig.savefig(png_path, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)
    return png_path, pdf_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--rolling-run",
        type=_resolve,
        default=DEFAULT_ROLLING_RUN,
        help="rolling-window evaluation directory (default: July 16 W70 run)",
    )
    parser.add_argument(
        "--mcmc-quantiles",
        type=_resolve,
        default=DEFAULT_MCMC,
        help="long-period MCMC quantile CSV",
    )
    parser.add_argument(
        "--mcmc-tau",
        type=float,
        default=0.025,
        help="MCMC random-walk innovation scale to select",
    )
    parser.add_argument(
        "--output-stem",
        type=_resolve,
        default=DEFAULT_OUTPUT,
        help="output path without an extension",
    )
    parser.add_argument(
        "--allow-missing-flow-matching",
        action="store_true",
        help="plot BayesFlow and MCMC when the rolling flow-matching CSV is absent",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    png_path, pdf_path = build_figure(
        rolling_run=args.rolling_run,
        mcmc_path=args.mcmc_quantiles,
        tau=args.mcmc_tau,
        output_stem=args.output_stem,
        allow_missing_flow_matching=args.allow_missing_flow_matching,
    )
    print(f"Saved {png_path}")
    print(f"Saved {pdf_path}")


if __name__ == "__main__":
    main()
