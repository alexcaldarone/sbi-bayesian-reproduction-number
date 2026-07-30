#!/usr/bin/env python3
"""Compare frozen neural posteriors and matched AR(1) MCMC on EU countries.

The expensive MCMC fits remain delegated to ``scripts/run_mcmc_reference.py``.
This script prepares a reusable manifest, samples the frozen BayesFlow and
conditional flow-matching posteriors, and plots posterior summaries after the
MCMC manifest has run.  The three-method stages read the original cached EU
inputs, BayesFlow draws, and MCMC fits, but write to a separate output root so
the original two-method artifacts are never overwritten.

Example
-------
Prepare inputs and sample BayesFlow::

    python scripts/evaluate_eu_mcmc_bayesflow.py --stage prepare
    python scripts/evaluate_eu_mcmc_bayesflow.py --stage bayesflow

Run every row of ``results/eu_mcmc_bayesflow/mcmc_manifest.csv`` with the
existing MCMC launcher, then aggregate::

    python scripts/evaluate_eu_mcmc_bayesflow.py --stage summarize \
        --include-nonconverged-mcmc

Add conditional flow matching and make new three-method artifacts::

    python scripts/evaluate_eu_mcmc_bayesflow.py --stage three \
        --device cuda --mcmc-dir-name mcmc_main_settings \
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
CFM_COLOR = "#d95f02"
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


def source_input_path(args: argparse.Namespace, country: str) -> Path:
    """Input cache used by the non-overwriting three-method comparison."""
    return args.source_dir / "inputs" / country_slug(country) / "input.npz"


def source_mcmc_path(args: argparse.Namespace, country: str) -> Path:
    return args.source_dir / args.mcmc_dir_name / country_slug(country)


def source_bayesflow_path(args: argparse.Namespace, country: str) -> Path:
    return (
        args.source_dir / "posterior" / "bayesflow"
        / f"{country_slug(country)}.npz"
    )


def flow_matching_path(args: argparse.Namespace, country: str) -> Path:
    return (
        args.three_method_output_dir / "posterior" / "flow_matching"
        / f"{country_slug(country)}.npz"
    )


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


def _cached_flow_matching_is_complete(
    path: Path,
    *,
    n_post: int,
    n_dyn: int,
) -> bool:
    if not path.exists():
        return False
    try:
        with np.load(path) as cached:
            return (
                cached["L"].shape == (n_post, n_dyn)
                and cached["I"].shape == (n_post, n_dyn)
                and np.isfinite(cached["L"]).all()
                and np.isfinite(cached["I"]).all()
            )
    except (KeyError, OSError, ValueError):
        return False


@torch.no_grad()
def sample_flow_matching(args: argparse.Namespace) -> None:
    """Sample CFM on the exact cached detections used by BayesFlow and MCMC."""
    checkpoint_config = validate_training_config(
        args.flow_matching_checkpoint,
        phi=args.phi,
        sigma=args.sigma,
        mean_kind=args.mean_kind,
        lam0=args.lam0,
        observation="poisson",
    )
    model = load_model(
        "flow_matching",
        str(args.flow_matching_checkpoint),
        args.device,
        n_steps=args.n_ode_steps,
    )
    out = args.three_method_output_dir / "posterior" / "flow_matching"
    out.mkdir(parents=True, exist_ok=True)
    countries = selected_countries(args)
    for index, country in enumerate(countries, start=1):
        cached_input = source_input_path(args, country)
        if not cached_input.exists():
            raise FileNotFoundError(
                f"cached EU input is missing for {country}: {cached_input}"
            )
        with np.load(cached_input) as bundle:
            detections = np.asarray(bundle["D"], dtype=np.float32)
        expected_dyn = int(detections.size) + K_m - 1
        destination = flow_matching_path(args, country)
        if (
            not args.overwrite_flow_matching
            and _cached_flow_matching_is_complete(
                destination, n_post=args.n_post, n_dyn=expected_dyn
            )
        ):
            print(f"Flow matching {index}/{len(countries)}: {country} (cached)")
            continue

        country_seed = args.seed + index - 1
        torch.manual_seed(country_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(country_seed)
        D_tensor = torch.as_tensor(
            detections, dtype=torch.float32, device=model.device
        )
        L_device, I_device = model.obj.sample(
            D_tensor,
            args.n_post,
            n_steps=args.n_ode_steps,
            max_batch=args.sample_batch,
        )
        L = L_device.detach().cpu()
        I = I_device.detach().cpu()
        np.savez_compressed(
            destination,
            L=L.numpy(),
            I=I.numpy(),
            D=detections,
            country=country,
            seed=country_seed,
            n_ode_steps=args.n_ode_steps,
            checkpoint=str(args.flow_matching_checkpoint),
        )
        print(f"Flow matching {index}/{len(countries)}: {country}")

    args.three_method_output_dir.mkdir(parents=True, exist_ok=True)
    artifact_config = {
        "source_dir": str(args.source_dir),
        "output_dir": str(args.three_method_output_dir),
        "flow_matching_checkpoint": str(args.flow_matching_checkpoint),
        "checkpoint_training_config": checkpoint_config,
        "countries": countries,
        "n_countries": len(countries),
        "n_post": args.n_post,
        "n_ode_steps": args.n_ode_steps,
        "sample_batch": args.sample_batch,
        "device": args.device,
        "seed": args.seed,
        "mcmc_dir_name": args.mcmc_dir_name,
        "posterior_quantiles": [0.05, 0.5, 0.95],
        "input_contract": (
            "same rounded nonnegative STL-smoothed detection arrays used by "
            "BayesFlow and MCMC"
        ),
    }
    (args.three_method_output_dir / "artifact_config.json").write_text(
        json.dumps(artifact_config, indent=2, default=str)
    )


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


def _plot_posterior_band(
    ax: plt.Axes,
    dates: pd.DatetimeIndex,
    quantiles: tuple[np.ndarray, np.ndarray, np.ndarray],
    *,
    color: str,
    label: str,
    alpha: float,
) -> None:
    q05, q50, q95 = quantiles
    ax.fill_between(dates, q05, q95, color=color, alpha=alpha, linewidth=0)
    ax.plot(dates, q50, color=color, lw=1.5, label=label)


def draw_country_three(
    ax: plt.Axes,
    args: argparse.Namespace,
    country: str,
    *,
    compact: bool = False,
) -> dict | None:
    """Draw BayesFlow, conditional flow matching, and MCMC on one axis."""
    bf_path = source_bayesflow_path(args, country)
    cfm_path = flow_matching_path(args, country)
    fit_dir = source_mcmc_path(args, country)
    missing = [
        path for path in (bf_path, cfm_path, fit_dir / "completed.flag")
        if not path.exists()
    ]
    if missing:
        raise FileNotFoundError(
            f"three-method inputs are incomplete for {country}: "
            + ", ".join(str(path) for path in missing)
        )

    with np.load(bf_path) as bf:
        bf_L = np.asarray(bf["L"])
    with np.load(cfm_path) as cfm:
        cfm_L = np.asarray(cfm["L"])
    mcmc = load_mcmc_posterior(fit_dir)
    if not mcmc.converged and not args.include_nonconverged_mcmc:
        return None

    if not (bf_L.shape[1] == cfm_L.shape[1] == mcmc.L.shape[1]):
        raise ValueError(
            f"latent length mismatch for {country}: BayesFlow={bf_L.shape}, "
            f"CFM={cfm_L.shape}, MCMC={mcmc.L.shape}"
        )
    dates = dates_for_window(args)
    if dates.size != bf_L.shape[1]:
        raise ValueError(
            f"date grid has {dates.size} days but {country} has "
            f"{bf_L.shape[1]} latent days"
        )

    bf_q = posterior_quantiles(np.exp(bf_L))
    cfm_q = posterior_quantiles(np.exp(cfm_L))
    mc_q = posterior_quantiles(np.exp(mcmc.L))
    labels = (
        ("BayesFlow", "Conditional flow matching", "MCMC")
        if compact
        else ("BayesFlow CNN-LSTM + MAF", "Conditional flow matching", "MCMC AR(1)")
    )
    _plot_posterior_band(
        ax, dates, bf_q, color=BF_COLOR, label=labels[0], alpha=0.14
    )
    _plot_posterior_band(
        ax, dates, cfm_q, color=CFM_COLOR, label=labels[1], alpha=0.11
    )
    _plot_posterior_band(
        ax, dates, mc_q, color=MCMC_COLOR, label=labels[2], alpha=0.11
    )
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

    bf_q05, bf_q50, bf_q95 = bf_q
    cfm_q05, cfm_q50, cfm_q95 = cfm_q
    mc_q05, mc_q50, mc_q95 = mc_q
    return {
        "country": country,
        "mcmc_converged": bool(mcmc.converged),
        "max_rhat": float(mcmc.metadata.get("max_rhat", np.nan)),
        "min_ess": float(mcmc.metadata.get("min_ess", np.nan)),
        "mcmc_wall_seconds": float(mcmc.metadata.get("wall_seconds", np.nan)),
        "mcmc_cpu_seconds": float(mcmc.metadata.get("cpu_seconds", np.nan)),
        "bayesflow_median_rmse_R": float(
            np.sqrt(np.mean((bf_q50 - mc_q50) ** 2))
        ),
        "flow_matching_median_rmse_R": float(
            np.sqrt(np.mean((cfm_q50 - mc_q50) ** 2))
        ),
        "bayesflow_median_mae_R": float(np.mean(np.abs(bf_q50 - mc_q50))),
        "flow_matching_median_mae_R": float(np.mean(np.abs(cfm_q50 - mc_q50))),
        "bayesflow_flow_matching_median_rmse_R": float(
            np.sqrt(np.mean((bf_q50 - cfm_q50) ** 2))
        ),
        "mean_bayesflow_width90_R": float(np.mean(bf_q95 - bf_q05)),
        "mean_flow_matching_width90_R": float(np.mean(cfm_q95 - cfm_q05)),
        "mean_mcmc_width90_R": float(np.mean(mc_q95 - mc_q05)),
        "mcmc_median_in_bayesflow_band90": float(
            np.mean((mc_q50 >= bf_q05) & (mc_q50 <= bf_q95))
        ),
        "mcmc_median_in_flow_matching_band90": float(
            np.mean((mc_q50 >= cfm_q05) & (mc_q50 <= cfm_q95))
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
                fig, axes = plt.subplots(4, 3, figsize=(8.27, 10.5), squeeze=False)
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
                fig.tight_layout(rect=(0, 0, 1, 0.96))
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


def summarize_three(args: argparse.Namespace) -> None:
    """Write new three-method figures and metrics without replacing old files."""
    figures = args.three_method_output_dir / "figures"
    country_dir = figures / "countries"
    tables = args.three_method_output_dir / "tables"
    country_dir.mkdir(parents=True, exist_ok=True)
    tables.mkdir(parents=True, exist_ok=True)

    rows: list[dict] = []
    plotted: list[str] = []
    skipped_nonconverged: list[str] = []
    countries = selected_countries(args)
    for country in countries:
        fig, ax = plt.subplots(figsize=(6.0, 5.0))
        row = draw_country_three(ax, args, country)
        if row is None:
            plt.close(fig)
            skipped_nonconverged.append(country)
            continue
        fig.tight_layout()
        stem = country_dir / country_slug(country)
        fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
        fig.savefig(stem.with_suffix(".png"), dpi=180, bbox_inches="tight")
        plt.close(fig)
        rows.append(row)
        plotted.append(country)

    if not plotted:
        hint = (
            " Pass --include-nonconverged-mcmc to reproduce the existing paper "
            "comparison."
            if skipped_nonconverged else ""
        )
        raise RuntimeError(f"no countries were eligible for plotting.{hint}")

    page_size = 10
    combined = figures / "europe_R_bayesflow_cfm_mcmc.pdf"
    with PdfPages(combined) as pdf:
        for page, start in enumerate(range(0, len(plotted), page_size), start=1):
            subset = plotted[start:start + page_size]
            fig, axes = plt.subplots(4, 3, figsize=(8.27, 10.5), squeeze=False)
            for ax, country in zip(axes.flat, subset):
                draw_country_three(ax, args, country, compact=True)
            for ax in axes.flat[len(subset):]:
                ax.axis("off")
            handles, labels = axes.flat[0].get_legend_handles_labels()
            fig.legend(
                handles,
                labels,
                loc="upper center",
                bbox_to_anchor=(0.5, 0.995),
                ncol=3,
                frameon=False,
            )
            fig.tight_layout(rect=(0, 0, 1, 0.96))
            # Keep every PDF page at the same portrait size. Tight bounding
            # boxes become inconsistent on the final page, which contains two
            # empty grid cells, and can clip the shared legend or y labels.
            pdf.savefig(fig)
            fig.savefig(
                figures / f"europe_R_bayesflow_cfm_mcmc_page_{page}.png",
                dpi=180,
            )
            plt.close(fig)

    metrics = pd.DataFrame(rows)
    metrics.to_csv(
        tables / "eu_bayesflow_cfm_mcmc_comparison.csv", index=False
    )
    if skipped_nonconverged:
        print(
            "Skipped MCMC fits failing strict diagnostics: "
            + ", ".join(skipped_nonconverged)
        )
    print(
        f"Plotted {len(plotted)}/{len(countries)} countries; "
        f"three-method artifacts: {args.three_method_output_dir}"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stage",
        choices=(
            "prepare",
            "bayesflow",
            "summarize",
            "flow_matching",
            "summarize_three",
            "three",
            "all",
        ),
        default="all",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "results" / "eu_mcmc_bayesflow",
    )
    parser.add_argument(
        "--source-dir",
        type=Path,
        default=REPO_ROOT / "results" / "eu_mcmc_bayesflow",
        help=(
            "existing EU root containing inputs, BayesFlow draws, and MCMC fits "
            "for the non-overwriting three-method stages"
        ),
    )
    parser.add_argument(
        "--three-method-output-dir",
        type=Path,
        default=REPO_ROOT / "results" / "eu_mcmc_bayesflow_cfm_mcmc",
        help="separate destination for CFM caches, three-method plots, and metrics",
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
    parser.add_argument(
        "--flow-matching-checkpoint",
        type=Path,
        default=(
            REPO_ROOT
            / "results/2026-07-12-1745-flow-matching-ou-li-6837651"
            / "checkpoints/flow_matching_li.pt"
        ),
    )
    parser.add_argument("--n-post", type=int, default=1000)
    parser.add_argument("--n-ode-steps", type=int, default=100)
    parser.add_argument("--sample-batch", type=int, default=128)
    parser.add_argument("--phi", type=float, default=0.95)
    parser.add_argument("--sigma", type=float, default=0.08)
    parser.add_argument("--mean-kind", default="smooth")
    parser.add_argument("--lam0", type=float, default=300.0)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=20260719)
    parser.add_argument("--include-nonconverged-mcmc", action="store_true")
    parser.add_argument(
        "--overwrite-flow-matching",
        action="store_true",
        help="replace complete cached CFM draws instead of resuming",
    )
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.n_post < 1:
        parser.error("--n-post must be positive")
    if args.n_ode_steps < 1:
        parser.error("--n-ode-steps must be positive")
    if args.sample_batch < 1:
        parser.error("--sample-batch must be positive")
    if args.smoke:
        args.n_post = min(args.n_post, 5)
        args.n_ode_steps = min(args.n_ode_steps, 2)
    return args


def main() -> None:
    args = parse_args()
    if args.stage in {"prepare", "all"}:
        prepare(args)
    if args.stage in {"bayesflow", "all"}:
        sample_bayesflow(args)
    if args.stage in {"summarize", "all"}:
        summarize(args)
    if args.stage in {"flow_matching", "three"}:
        sample_flow_matching(args)
    if args.stage in {"summarize_three", "three"}:
        summarize_three(args)


if __name__ == "__main__":
    main()
