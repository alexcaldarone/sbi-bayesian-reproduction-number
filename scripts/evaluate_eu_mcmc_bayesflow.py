#!/usr/bin/env python3
"""Apply the frozen BayesFlow model and matched AR(1) MCMC to EU countries.

The expensive MCMC fits remain delegated to ``scripts/run_mcmc_reference.py``.
This script only prepares a reusable manifest, samples the frozen BayesFlow
posterior, and plots the two posterior summaries after the manifest has run.

Example
-------
Prepare inputs and sample BayesFlow::

    python scripts/evaluate_eu_mcmc_bayesflow.py --stage prepare
    python scripts/evaluate_eu_mcmc_bayesflow.py --stage bayesflow

Run every row of ``results/eu_mcmc_bayesflow/mcmc_manifest.csv`` with the
existing MCMC launcher, then aggregate::

    python scripts/evaluate_eu_mcmc_bayesflow.py --stage summarize \
        --include-nonconverged-mcmc
"""

from __future__ import annotations

import argparse
from datetime import date, timedelta
import json
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC = REPO_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from _posterior_models import load_model, sample_one_LI, validate_training_config  # noqa: E402
from sbi_bayesianreproductionnumber.evaluation.mcmc import (  # noqa: E402
    load_mcmc_posterior,
    write_mcmc_series,
)
from sbi_bayesianreproductionnumber.simulator.constants import K_m, N_DYN, T  # noqa: E402
from sbi_bayesianreproductionnumber.simulator.data import (  # noqa: E402
    list_eu_countries,
    load_country_window,
    stl_smooth,
)
from sbi_bayesianreproductionnumber.simulator.latent_process import (  # noqa: E402
    prior_mean_curve,
)


BF_COLOR = "#1f77b4"
MCMC_COLOR = "#2ca02c"


def country_slug(country: str) -> str:
    return country.replace(" ", "_").replace("/", "-")


def selected_countries(args: argparse.Namespace) -> list[str]:
    if args.countries.strip().lower() == "all":
        countries = list_eu_countries(args.eu_csv)
    else:
        countries = [item.strip() for item in args.countries.split(",") if item.strip()]
    return countries[:1] if args.smoke else countries


def input_path(args: argparse.Namespace, country: str) -> Path:
    return args.output_dir / "inputs" / country_slug(country) / "input.npz"


def mcmc_path(args: argparse.Namespace, country: str) -> Path:
    return args.output_dir / args.mcmc_dir_name / country_slug(country)


def prepare(args: argparse.Namespace) -> None:
    """Create one common rounded STL input and one MCMC manifest row per country."""
    mu = prior_mean_curve(args.mean_kind, N_DYN)
    rows: list[dict] = []
    input_rows: list[dict] = []
    for index, country in enumerate(selected_countries(args)):
        raw = load_country_window(args.eu_csv, country, args.window_start, T)
        smoothed, smoothing_method = stl_smooth(raw)
        # MCMC is a count model and rounds internally. Supplying the same rounded
        # nonnegative series to BayesFlow keeps the method comparison exact.
        detections = np.rint(np.clip(smoothed.numpy(), 0, None)).astype(np.int64)
        folder = input_path(args, country).parent
        folder.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            input_path(args, country),
            country=country,
            raw=raw.numpy(),
            smoothed=smoothed.numpy(),
            D=detections,
            smoothing_method=smoothing_method,
        )
        d_path = write_mcmc_series(folder / "D.csv", detections, "D")
        mu_path = write_mcmc_series(folder / "mu.csv", mu, "mu")
        fit_dir = mcmc_path(args, country)
        rows.append({
            "dataset_id": country_slug(country),
            "country": country,
            "detections_path": str(d_path.resolve()),
            "mean_path": str(mu_path.resolve()),
            "output_dir": str(fit_dir.resolve()),
            "latent_prior": "ar1",
            "obs_model": "poisson",
            "gamma": "Inf",
            "phi": args.phi,
            "innovation_sigma": args.sigma,
            "lam0": args.lam0,
            "seed": args.seed + index,
        })
        input_rows.append({
            "country": country,
            "smoothing_method": smoothing_method,
            "raw_total": float(raw.sum()),
            "rounded_smoothed_total": int(detections.sum()),
            "initial_7_day_mean": float(detections[:7].mean()),
        })

    args.output_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.output_dir / "mcmc_manifest.csv", index=False)
    pd.DataFrame(input_rows).to_csv(args.output_dir / "input_summary.csv", index=False)
    config = {
        **vars(args),
        "countries": selected_countries(args),
        "n_countries": len(rows),
        "input_contract": (
            "identical rounded nonnegative STL-smoothed counts supplied to "
            "BayesFlow and MCMC"
        ),
        "posterior_quantiles": [0.05, 0.5, 0.95],
    }
    (args.output_dir / "config.json").write_text(
        json.dumps(config, indent=2, default=str)
    )
    print(f"Prepared {len(rows)} countries: {args.output_dir / 'mcmc_manifest.csv'}")


@torch.no_grad()
def sample_bayesflow(args: argparse.Namespace) -> None:
    validate_training_config(
        args.bayesflow_checkpoint,
        phi=args.phi,
        sigma=args.sigma,
        mean_kind=args.mean_kind,
        lam0=args.lam0,
        observation="poisson",
    )
    model = load_model(
        "discrete_nf", str(args.bayesflow_checkpoint), args.device
    )
    out = args.output_dir / "posterior" / "bayesflow"
    out.mkdir(parents=True, exist_ok=True)
    countries = selected_countries(args)
    for index, country in enumerate(countries, start=1):
        bundle = np.load(input_path(args, country))
        L, I = sample_one_LI(model, torch.tensor(bundle["D"]), args.n_post)
        np.savez_compressed(
            out / f"{country_slug(country)}.npz",
            L=L.numpy(),
            I=I.numpy(),
            country=country,
        )
        print(f"BayesFlow {index}/{len(countries)}: {country}")


def posterior_quantiles(samples: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    return tuple(np.quantile(samples, [0.05, 0.5, 0.95], axis=0))  # type: ignore[return-value]


def dates_for_window(args: argparse.Namespace) -> pd.DatetimeIndex:
    start = args.window_start - timedelta(days=K_m - 1)
    return pd.date_range(start, periods=N_DYN, freq="D")


def draw_country(
    ax: plt.Axes,
    args: argparse.Namespace,
    country: str,
    *,
    compact: bool = False,
) -> dict | None:
    bf_path = (
        args.output_dir / "posterior" / "bayesflow"
        / f"{country_slug(country)}.npz"
    )
    fit_dir = mcmc_path(args, country)
    if not bf_path.exists() or not (fit_dir / "completed.flag").exists():
        return None

    bf = np.load(bf_path)
    mcmc = load_mcmc_posterior(fit_dir)
    if not mcmc.converged and not args.include_nonconverged_mcmc:
        return None

    dates = dates_for_window(args)
    bf_q05, bf_q50, bf_q95 = posterior_quantiles(np.exp(bf["L"]))
    mc_q05, mc_q50, mc_q95 = posterior_quantiles(np.exp(mcmc.L))
    bf_label = "BayesFlow" if compact else "BayesFlow CNN–LSTM + MAF"
    mcmc_label = "MCMC" if compact else "MCMC AR(1)"

    ax.fill_between(dates, bf_q05, bf_q95, color=BF_COLOR, alpha=0.16)
    ax.plot(dates, bf_q50, color=BF_COLOR, lw=1.5, label=bf_label)
    ax.fill_between(dates, mc_q05, mc_q95, color=MCMC_COLOR, alpha=0.13)
    ax.plot(dates, mc_q50, color=MCMC_COLOR, lw=1.5, label=mcmc_label)
    ax.set_title(country)
    ax.set_ylabel(r"$R_{e,t}$")
    locator = mdates.AutoDateLocator(minticks=3, maxticks=5)
    ax.xaxis.set_major_locator(locator)
    ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
    if compact:
        ax.tick_params(labelsize=7)
    else:
        ax.set_xlabel("date")
        ax.legend(frameon=False, fontsize=8)

    bf_width = bf_q95 - bf_q05
    mc_width = mc_q95 - mc_q05
    return {
        "country": country,
        "mcmc_converged": bool(mcmc.converged),
        "max_rhat": float(mcmc.metadata.get("max_rhat", np.nan)),
        "min_ess": float(mcmc.metadata.get("min_ess", np.nan)),
        "wall_seconds": float(mcmc.metadata.get("wall_seconds", np.nan)),
        "cpu_seconds": float(mcmc.metadata.get("cpu_seconds", np.nan)),
        "median_rmse_R": float(np.sqrt(np.mean((bf_q50 - mc_q50) ** 2))),
        "mean_absolute_median_difference_R": float(np.mean(np.abs(bf_q50 - mc_q50))),
        "mean_bayesflow_width90_R": float(np.mean(bf_width)),
        "mean_mcmc_width90_R": float(np.mean(mc_width)),
        "mcmc_median_in_bayesflow_band90": float(
            np.mean((mc_q50 >= bf_q05) & (mc_q50 <= bf_q95))
        ),
    }


def summarize(args: argparse.Namespace) -> None:
    figures = args.output_dir / "figures"
    country_dir = figures / "countries"
    tables = args.output_dir / "tables"
    country_dir.mkdir(parents=True, exist_ok=True)
    tables.mkdir(parents=True, exist_ok=True)

    rows: list[dict] = []
    plotted: list[str] = []
    for country in selected_countries(args):
        fig, ax = plt.subplots(figsize=(6.0, 5.0))
        row = draw_country(ax, args, country)
        if row is None:
            plt.close(fig)
            continue
        fig.tight_layout()
        stem = country_dir / country_slug(country)
        fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
        fig.savefig(stem.with_suffix(".png"), dpi=180, bbox_inches="tight")
        plt.close(fig)
        rows.append(row)
        plotted.append(country)

    if plotted:
        page_size = 10
        with PdfPages(figures / "europe_R_bayesflow_vs_mcmc.pdf") as pdf:
            for page, start in enumerate(range(0, len(plotted), page_size), start=1):
                subset = plotted[start:start + page_size]
                fig, axes = plt.subplots(2, 5, figsize=(15, 6.5), squeeze=False)
                for ax, country in zip(axes.flat, subset):
                    draw_country(ax, args, country, compact=True)
                for ax in axes.flat[len(subset):]:
                    ax.axis("off")
                handles, labels = axes.flat[0].get_legend_handles_labels()
                fig.legend(
                    handles,
                    labels,
                    loc="upper center",
                    bbox_to_anchor=(0.5, 0.995),
                    ncol=2,
                    frameon=False,
                )
                fig.tight_layout(rect=(0, 0, 1, 0.92))
                pdf.savefig(fig, bbox_inches="tight")
                fig.savefig(
                    figures / f"europe_R_bayesflow_vs_mcmc_page_{page}.png",
                    dpi=180,
                    bbox_inches="tight",
                )
                plt.close(fig)

    metrics = pd.DataFrame(rows)
    metrics.to_csv(tables / "eu_bayesflow_mcmc_comparison.csv", index=False)
    print(
        f"Plotted {len(plotted)}/{len(selected_countries(args))} countries; "
        f"artifacts: {args.output_dir}"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stage",
        choices=("prepare", "bayesflow", "summarize", "all"),
        default="all",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "results" / "eu_mcmc_bayesflow",
    )
    parser.add_argument(
        "--eu-csv",
        type=Path,
        default=REPO_ROOT / "data" / "raw" / "eu_data.csv",
    )
    parser.add_argument("--countries", default="all")
    parser.add_argument(
        "--mcmc-dir-name",
        default="mcmc",
        help="output subdirectory containing one completed MCMC fit per country",
    )
    parser.add_argument("--window-start", type=date.fromisoformat, default=date(2020, 8, 31))
    parser.add_argument(
        "--bayesflow-checkpoint",
        type=Path,
        default=(
            REPO_ROOT
            / "results/2026-06-28-0945-sbi-ou-li-smooth-cnn_maf"
            / "checkpoints/posterior.pkl"
        ),
    )
    parser.add_argument("--n-post", type=int, default=1000)
    parser.add_argument("--phi", type=float, default=0.95)
    parser.add_argument("--sigma", type=float, default=0.08)
    parser.add_argument("--mean-kind", default="smooth")
    parser.add_argument("--lam0", type=float, default=300.0)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=20260719)
    parser.add_argument("--include-nonconverged-mcmc", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.smoke:
        args.n_post = min(args.n_post, 5)
    return args


def main() -> None:
    args = parse_args()
    if args.stage in {"prepare", "all"}:
        prepare(args)
    if args.stage in {"bayesflow", "all"}:
        sample_bayesflow(args)
    if args.stage in {"summarize", "all"}:
        summarize(args)


if __name__ == "__main__":
    main()
