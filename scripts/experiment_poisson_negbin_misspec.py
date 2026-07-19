#!/usr/bin/env python3
"""Paired Poisson/NegBin misspecification comparison with neural and MCMC posteriors.

Stages mirror the intervention experiment: prepare paired datasets and an MCMC manifest,
sample both frozen neural posteriors, then aggregate once the Slurm MCMC array is complete.
The neural methods and the ``mcmc_ar1_poisson`` fit deliberately retain a Poisson renewal
likelihood; ``mcmc_ar1_oracle`` uses the data-generating NegBin gamma.

Typical execution (the expensive MCMC stage is intentionally separate)::

    python scripts/experiment_poisson_negbin_misspec.py --stage prepare
    sbatch --array=0-399 scripts/run_poisson_negbin_mcmc.sh \
        results/final_negbin/mcmc_manifest.csv
    python scripts/experiment_poisson_negbin_misspec.py --stage neural
    python scripts/experiment_poisson_negbin_misspec.py --stage summarize

The manifest has 400 rows for the default 25 datasets and gamma grid.  Use
``--smoke`` for one paired dataset; ``scripts/run_mcmc_reference.py --smoke``
provides the separate two-chain short-MCMC smoke test.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import date
import json
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC = REPO_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from _posterior_models import load_model, sample_LI, validate_training_config  # noqa: E402
from sbi_bayesianreproductionnumber.evaluation.mcmc import (  # noqa: E402
    load_mcmc_posterior,
    matched_random_walk_scales,
    write_mcmc_series,
)
from sbi_bayesianreproductionnumber.evaluation.paper_metrics import (  # noqa: E402
    posterior_agreement,
    sliced_wasserstein,
    trajectory_metrics,
)
from sbi_bayesianreproductionnumber.simulator.constants import (  # noqa: E402
    K_m,
    LAM_NUMERIC_CAP,
    N_DYN,
)
from sbi_bayesianreproductionnumber.simulator.epidemic import simulate_L_I_D  # noqa: E402
from sbi_bayesianreproductionnumber.simulator.latent_process import prior_mean_curve  # noqa: E402


METHOD_LABELS = {
    "bayesflow": "BayesFlow CNN–LSTM + MAF",
    "flow_matching": "Flow matching",
    "mcmc_ar1_poisson": "MCMC, assumed Poisson",
    "mcmc_ar1_oracle": "MCMC, oracle NegBin",
    "mcmc_rw_poisson": "RW MCMC, assumed Poisson",
    "mcmc_rw_oracle": "RW MCMC, oracle NegBin",
}
COLORS = dict(zip(METHOD_LABELS, ("#1f77b4", "#d95f02", "#2ca02c", "#9467bd", "#8c564b", "#e377c2")))


@dataclass(frozen=True)
class Setting:
    gamma: float | None

    @property
    def observation(self) -> str:
        return "poisson" if self.gamma is None else "negbin"

    @property
    def slug(self) -> str:
        return "poisson" if self.gamma is None else f"gamma_{self.gamma:g}"

    @property
    def label(self) -> str:
        return "Poisson" if self.gamma is None else rf"NegBin $\gamma={self.gamma:g}$"


def _is_degenerate(I: np.ndarray, D: np.ndarray) -> bool:
    return float(D.sum()) == 0.0 or float(I.max()) >= 0.5 * LAM_NUMERIC_CAP


def simulate_paired_grid(
    args,
) -> tuple[np.ndarray, dict[str, tuple[np.ndarray, np.ndarray]], int, list[int]]:
    """Use common random seeds so each gamma setting has exactly the same latent L path."""
    mu = prior_mean_curve("smooth", N_DYN)
    latent_params = {"phi": args.phi, "sigma": args.sigma, "mu": mu}
    L_cases: list[np.ndarray] = []
    I_cases = {setting.slug: [] for setting in args.settings}
    D_cases = {setting.slug: [] for setting in args.settings}
    rejected = 0
    accepted_seeds: list[int] = []
    for case in range(args.n_datasets):
        for attempt in range(args.max_attempts):
            case_seed = args.seed + 10000 * case + attempt
            candidate = {}
            for setting in args.settings:
                L, I, D = simulate_L_I_D(
                    torch.zeros(2), args.lam0,
                    observation=setting.observation, gamma=setting.gamma,
                    rng=np.random.default_rng(case_seed), latent="ou", latent_params=latent_params,
                )
                candidate[setting.slug] = (L.numpy(), I.numpy(), D.numpy())
            reference = candidate[args.settings[0].slug][0]
            if not all(np.array_equal(reference, candidate[item.slug][0]) for item in args.settings):
                raise RuntimeError("common-random-number simulation did not preserve L")
            if any(_is_degenerate(candidate[item.slug][1], candidate[item.slug][2])
                   for item in args.settings):
                rejected += 1
                continue
            L_cases.append(reference)
            accepted_seeds.append(case_seed)
            for setting in args.settings:
                _, I, D = candidate[setting.slug]
                I_cases[setting.slug].append(I)
                D_cases[setting.slug].append(D)
            break
        else:
            raise RuntimeError(f"could not simulate non-degenerate paired dataset {case}")
    paired = {
        setting.slug: (np.asarray(I_cases[setting.slug]), np.asarray(D_cases[setting.slug]))
        for setting in args.settings
    }
    return np.asarray(L_cases), paired, rejected, accepted_seeds


def _dataset_path(root: Path, setting: str, index: int) -> Path:
    return root / "data" / setting / f"dataset_{index:03d}.npz"


def prepare(args) -> None:
    L, paired, rejected, accepted_seeds = simulate_paired_grid(args)
    mu = prior_mean_curve("smooth", N_DYN)
    rows: list[dict] = []
    # The random-walk sensitivity is restricted to the three settings specified in
    # the protocol.  Keeping this list here (rather than adding a flag for each
    # setting) makes the manifest self documenting and avoids accidentally running
    # the much more expensive RW fit for every gamma value.
    sensitivity = {"poisson", "gamma_100", "gamma_10"}
    sigma_rw, tau_rw = matched_random_walk_scales(args.phi, args.sigma)
    for setting in args.settings:
        I, D = paired[setting.slug]
        for index in range(args.n_datasets):
            path = _dataset_path(args.output_dir, setting.slug, index)
            path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                path, L=L[index], I=I[index], D=D[index], setting=setting.slug,
                gamma=np.nan if setting.gamma is None else setting.gamma,
            )
            exchange = args.output_dir / "mcmc_inputs" / setting.slug / f"dataset_{index:03d}"
            d_path = write_mcmc_series(exchange / "D.csv", D[index], "D")
            mu_path = write_mcmc_series(exchange / "mu.csv", mu, "mu")
            base = {
                "dataset_id": f"{setting.slug}_{index:03d}",
                "detections_path": d_path.resolve(), "mean_path": mu_path.resolve(),
                "phi": args.phi, "innovation_sigma": args.sigma, "lam0": args.lam0,
                "sigma_rw": sigma_rw, "tau_rw": tau_rw,
                "simulation_seed": accepted_seeds[index],
                # MCMC initialization uses a separate deterministic stream from
                # the simulator, even when a rejected simulation required a retry.
                "seed": args.seed + index,
            }
            rows.append({
                **base, "fit_label": "mcmc_ar1_poisson", "latent_prior": "ar1",
                "obs_model": "poisson", "gamma": "Inf",
                "output_dir": (args.output_dir / "mcmc/mcmc_ar1_poisson" / setting.slug /
                               f"dataset_{index:03d}").resolve(),
            })
            if setting.gamma is not None:
                rows.append({
                    **base, "fit_label": "mcmc_ar1_oracle", "latent_prior": "ar1",
                    "obs_model": "negbin", "gamma": setting.gamma,
                    "output_dir": (args.output_dir / "mcmc/mcmc_ar1_oracle" / setting.slug /
                                   f"dataset_{index:03d}").resolve(),
                })
            if setting.slug in sensitivity:
                rows.append({
                    **base, "fit_label": "mcmc_rw_poisson", "latent_prior": "rw",
                    "mean_path": "", "obs_model": "poisson", "gamma": "Inf",
                    "output_dir": (args.output_dir / "mcmc/mcmc_rw_poisson" / setting.slug /
                                   f"dataset_{index:03d}").resolve(),
                })
                if setting.gamma is not None:
                    rows.append({
                        **base, "fit_label": "mcmc_rw_oracle", "latent_prior": "rw",
                        "mean_path": "", "obs_model": "negbin", "gamma": setting.gamma,
                        "output_dir": (args.output_dir / "mcmc/mcmc_rw_oracle" / setting.slug /
                                       f"dataset_{index:03d}").resolve(),
                    })
    args.output_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.output_dir / "mcmc_manifest.csv", index=False)
    pd.DataFrame({"dataset_index": np.arange(args.n_datasets), "simulation_seed": accepted_seeds}) \
        .to_csv(args.output_dir / "paired_seeds.csv", index=False)
    config = {**vars(args), "settings": [item.slug for item in args.settings],
              "sigma_rw": sigma_rw, "tau_rw": tau_rw,
              "paired_seed_file": str((args.output_dir / "paired_seeds.csv").resolve()),
              "rejected_common_seeds": rejected,
              "gamma_parameterization": "Var(I_t|past)=lambda_t+lambda_t^2/gamma"}
    (args.output_dir / "experiment_config.json").write_text(json.dumps(config, indent=2, default=str))


def sample_neural(args) -> None:
    specifications = {
        "bayesflow": ("discrete_nf", args.bayesflow_checkpoint, 0),
        "flow_matching": ("flow_matching", args.flow_matching_checkpoint, args.n_ode_steps),
    }
    for method, (kind, checkpoint, steps) in specifications.items():
        validate_training_config(
            checkpoint, phi=args.phi, sigma=args.sigma, mean_kind="smooth",
            lam0=args.lam0, observation="poisson",
        )
        model = load_model(kind, str(checkpoint), args.device, n_steps=steps)
        for setting in args.settings:
            D = np.stack([np.load(_dataset_path(args.output_dir, setting.slug, i))["D"]
                          for i in range(args.n_datasets)])
            L, I = sample_LI(model, torch.tensor(D), args.n_post)
            out = args.output_dir / "posterior" / method
            out.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(out / f"{setting.slug}.npz", L=L, I=I)


def _load_method(args, method: str, setting: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if method in {"bayesflow", "flow_matching"}:
        path = args.output_dir / "posterior" / method / f"{setting}.npz"
        if not path.exists():
            return np.empty((0, 0, N_DYN)), np.empty((0, 0, N_DYN)), np.array([], dtype=int)
        bundle = np.load(path)
        return bundle["L"], bundle["I"], np.arange(args.n_datasets)
    L, I, indices = [], [], []
    for index in range(args.n_datasets):
        path = args.output_dir / "mcmc" / method / setting / f"dataset_{index:03d}"
        if not (path / "completed.flag").exists():
            continue
        posterior = load_mcmc_posterior(path)
        if posterior.converged or args.include_nonconverged_mcmc:
            L.append(posterior.L)
            I.append(posterior.I)
            indices.append(index)
    if not indices:
        return np.empty((0, 0, N_DYN)), np.empty((0, 0, N_DYN)), np.array([], dtype=int)
    return np.stack(L), np.stack(I), np.asarray(indices)


def summarize(args) -> None:
    metric_rows: list[dict] = []
    diagnostic_rows: list[dict] = []
    for setting in args.settings:
        truths = [np.load(_dataset_path(args.output_dir, setting.slug, i))
                  for i in range(args.n_datasets)]
        truth_L = np.stack([item["L"] for item in truths])
        truth_I = np.stack([item["I"] for item in truths])
        available = {}
        for method in METHOD_LABELS:
            L, I, indices = _load_method(args, method, setting.slug)
            if not len(indices):
                continue
            available[method] = (L, I, indices)
            for target, truth, samples in (
                ("L", truth_L[indices], L),
                ("R", np.exp(truth_L[indices]), np.exp(L)),
                ("log1pI", np.log1p(truth_I[indices]), np.log1p(I)),
            ):
                metric_rows.append({"setting": setting.slug, "gamma": setting.gamma,
                                    "method": method, "target": target,
                                    "n_datasets": len(indices), **trajectory_metrics(truth, samples)})

        assumed = available.get("mcmc_ar1_poisson")
        oracle = available.get("mcmc_ar1_oracle")

        def compare_to_reference(reference_name: str, reference) -> None:
            """Add marginal and joint agreement rows against one MCMC fit."""
            ref_L, ref_I, ref_idx = reference
            for method in ("bayesflow", "flow_matching"):
                if method not in available:
                    continue
                L, I, idx = available[method]
                shared, left, right = np.intersect1d(idx, ref_idx, return_indices=True)
                if not len(shared):
                    continue
                for target, candidate, ref_draws in (
                    ("L", L[left], ref_L[right]),
                    ("R", np.exp(L[left]), np.exp(ref_L[right])),
                    ("log1pI", np.log1p(I[left]), np.log1p(ref_I[right])),
                ):
                    metric_rows.append({
                        "setting": setting.slug, "gamma": setting.gamma,
                        "method": method, "target": f"{target}_vs_{reference_name}",
                        "n_datasets": len(shared),
                        **posterior_agreement(candidate, ref_draws),
                    })
                joint = [sliced_wasserstein(
                    np.c_[L[left[j]], np.log1p(I[left[j]])],
                    np.c_[ref_L[right[j]], np.log1p(ref_I[right[j]])],
                    n_projections=args.n_projections,
                    seed=args.seed + int(dataset_id),
                ) for j, dataset_id in enumerate(shared)]
                metric_rows.append({
                    "setting": setting.slug, "gamma": setting.gamma,
                    "method": method, "target": f"joint_vs_{reference_name}",
                    "n_datasets": len(shared),
                    "sliced_wasserstein": float(np.mean(joint)),
                })

        if assumed:
            # This is the clean amortization comparison: both neural methods and
            # this reference assume the Poisson renewal law.
            compare_to_reference("poisson_mcmc", assumed)
        if oracle and setting.gamma is not None:
            # On NB data, also show whether the neural posterior agrees with an
            # oracle likelihood fit.  This is a separate row from the Poisson
            # MCMC comparison and quantifies likelihood misspecification.
            compare_to_reference("oracle_mcmc", oracle)

        if assumed and oracle and setting.gamma is not None:
            aL, aI, ai = assumed
            oL, oI, oi = oracle
            shared, left, right = np.intersect1d(ai, oi, return_indices=True)
            for target, candidate, reference in (
                ("L", aL[left], oL[right]), ("R", np.exp(aL[left]), np.exp(oL[right])),
                ("log1pI", np.log1p(aI[left]), np.log1p(oI[right])),
            ):
                metric_rows.append({"setting": setting.slug, "gamma": setting.gamma,
                                    "method": "mcmc_ar1_poisson",
                                    "target": f"{target}_vs_oracle_mcmc",
                                    "n_datasets": len(shared),
                                    **posterior_agreement(candidate, reference)})
            joint = [sliced_wasserstein(
                np.c_[aL[left[j]], np.log1p(aI[left[j]])],
                np.c_[oL[right[j]], np.log1p(oI[right[j]])],
                n_projections=args.n_projections,
                seed=args.seed + int(dataset_id),
            ) for j, dataset_id in enumerate(shared)]
            metric_rows.append({
                "setting": setting.slug, "gamma": setting.gamma,
                "method": "mcmc_ar1_poisson", "target": "joint_vs_oracle_mcmc",
                "n_datasets": len(shared),
                "sliced_wasserstein": float(np.mean(joint)),
            })

        plot_examples(args, setting, truths[0], available)
        for method in ("mcmc_ar1_poisson", "mcmc_ar1_oracle", "mcmc_rw_poisson", "mcmc_rw_oracle"):
            records: list[dict] = []
            chain_diag: list[pd.DataFrame] = []
            chain_summary: list[pd.DataFrame] = []
            for index in range(args.n_datasets):
                fit_dir = args.output_dir / "mcmc" / method / setting.slug / f"dataset_{index:03d}"
                path = fit_dir / "metadata.json"
                if not path.exists():
                    continue
                records.append(json.loads(path.read_text()))
                diag_path = fit_dir / "chain_diagnostics.csv"
                summary_path = fit_dir / "chain_summary.csv"
                if diag_path.exists():
                    chain_diag.append(pd.read_csv(diag_path))
                if summary_path.exists():
                    chain_summary.append(pd.read_csv(summary_path))
            if records:
                convergence = np.asarray([bool(row.get("converged", False)) for row in records])
                rhat = np.asarray([float(row.get("max_rhat", np.nan)) for row in records])
                ess = np.asarray([float(row.get("min_ess", np.nan)) for row in records])
                wall = np.asarray([float(row.get("wall_seconds", np.nan)) for row in records])
                cpu = np.asarray([float(row.get("cpu_seconds", np.nan)) for row in records])
                mcse_values = [frame["mcse"].to_numpy() for frame in chain_diag if "mcse" in frame]
                acc_l_values = [frame["acceptance_L"].to_numpy()
                                for frame in chain_summary if "acceptance_L" in frame]
                acc_i_values = [frame["acceptance_I"].to_numpy()
                                for frame in chain_summary if "acceptance_I" in frame]
                mcse = np.concatenate(mcse_values) if mcse_values else np.array([])
                acc_l = np.concatenate(acc_l_values) if acc_l_values else np.array([])
                acc_i = np.concatenate(acc_i_values) if acc_i_values else np.array([])
                diagnostic_rows.append({
                    "setting": setting.slug, "method": method,
                    "n_completed": len(records),
                    "n_converged": int(convergence.sum()),
                    "convergence_failure_rate": float(np.mean(~convergence)),
                    "max_rhat_median": float(np.nanmedian(rhat)),
                    "min_ess_median": float(np.nanmedian(ess)),
                    "mcse_median": float(np.nanmedian(mcse)) if mcse.size else np.nan,
                    "acceptance_L_median": float(np.nanmedian(acc_l)) if acc_l.size else np.nan,
                    "acceptance_I_median": float(np.nanmedian(acc_i)) if acc_i.size else np.nan,
                    "wall_seconds_median": float(np.nanmedian(wall)),
                    "cpu_seconds_median": float(np.nanmedian(cpu)),
                })
    tables = args.output_dir / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    metrics = pd.DataFrame(metric_rows)
    metrics.to_csv(tables / "misspecification_metrics.csv", index=False)
    pd.DataFrame(diagnostic_rows).to_csv(tables / "mcmc_diagnostics.csv", index=False)
    plot_metric_curves(args, metrics)


def _dates(args) -> pd.DatetimeIndex:
    return pd.date_range(args.start_date - pd.Timedelta(days=K_m - 1), periods=N_DYN, freq="D")


def plot_examples(args, setting: Setting, truth, methods) -> None:
    if not methods:
        return
    plot_methods = [
        method for method in (
            "bayesflow",
            "flow_matching",
            "mcmc_ar1_poisson",
        )
        if method in methods
    ]
    dates = _dates(args)
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 5.2))
    for ax, target in zip(axes, ("R", "I")):
        truth_values = np.exp(truth["L"]) if target == "R" else truth["I"]
        ax.plot(dates, truth_values, color="black", lw=1.4, label="simulated truth")
        for method in plot_methods:
            L, I, indices = methods[method]
            position = np.flatnonzero(indices == 0)
            if not len(position):
                continue
            samples = np.exp(L[position[0]]) if target == "R" else I[position[0]]
            q05, q50, q95 = np.quantile(samples, [0.05, 0.5, 0.95], axis=0)
            ax.fill_between(dates, q05, q95, color=COLORS[method], alpha=0.09)
            label = METHOD_LABELS[method]
            if method.startswith("mcmc_"):
                metadata_path = (
                    args.output_dir / "mcmc" / method / setting.slug
                    / "dataset_000" / "metadata.json"
                )
                if metadata_path.exists():
                    metadata = json.loads(metadata_path.read_text())
                    if not bool(metadata.get("converged", False)):
                        label += " (diagnostics failed)"
            ax.plot(dates, q50, color=COLORS[method], lw=1.25, label=label)
        ax.set_ylabel(r"$R_{e,t}$" if target == "R" else "infections")
        ax.set_xlabel("date")
        locator = mdates.AutoDateLocator(minticks=3, maxticks=6)
        ax.xaxis.set_major_locator(locator)
        ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
        ax.set_box_aspect(1)
    axes[0].legend(fontsize=6.5)
    fig.suptitle(setting.label)
    fig.tight_layout()
    out = args.output_dir / "figures/examples"
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{setting.slug}.pdf", bbox_inches="tight")
    fig.savefig(out / f"{setting.slug}.png", bbox_inches="tight")
    plt.close(fig)


def plot_metric_curves(args, frame: pd.DataFrame) -> None:
    if frame.empty:
        return
    direct = frame[
        frame["target"].isin(["R", "log1pI"])
        & (frame["method"] != "mcmc_ar1_oracle")
    ]
    order = [setting.slug for setting in args.settings]
    x = np.arange(len(order))
    labels = [setting.label.replace("NegBin ", "") for setting in args.settings]
    fig, axes = plt.subplots(2, 2, figsize=(10, 7.2), sharex=True)
    for method in direct["method"].unique():
        block = direct[direct["method"] == method]
        for row, target in enumerate(("R", "log1pI")):
            target_block = block[block["target"] == target].set_index("setting")
            if target_block.empty:
                continue
            for col, metric in enumerate(("rmse", "coverage90")):
                values = [target_block.loc[item, metric] if item in target_block.index else np.nan
                          for item in order]
                axes[row, col].plot(x, values, marker="o", lw=1.3,
                                    color=COLORS[method], label=METHOD_LABELS[method])
    axes[0, 0].set_title(r"$R$: median RMSE")
    axes[0, 1].set_title(r"$R$: 90% coverage")
    axes[1, 0].set_title(r"$\log(1+I)$: median RMSE")
    axes[1, 1].set_title(r"$\log(1+I)$: 90% coverage")
    for ax in axes[:, 1]:
        ax.axhline(0.9, color="black", lw=0.8, alpha=0.5)
        ax.set_ylim(0, 1)
    for ax in axes[-1]:
        ax.set_xticks(x, labels, rotation=25, ha="right")
    axes[0, 0].legend(fontsize=6.5)
    fig.tight_layout()
    out = args.output_dir / "figures"
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "misspecification_summary.pdf", bbox_inches="tight")
    fig.savefig(out / "misspecification_summary.png", bbox_inches="tight")
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("prepare", "neural", "summarize", "all"), default="all")
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "results/final_negbin")
    parser.add_argument("--gammas", default="1000,300,100,30,10")
    parser.add_argument("--n-datasets", type=int, default=25)
    parser.add_argument("--n-post", type=int, default=1000)
    parser.add_argument("--n-ode-steps", type=int, default=100)
    parser.add_argument("--n-projections", type=int, default=128)
    parser.add_argument("--bayesflow-checkpoint", type=Path,
                        default=REPO_ROOT / "results/2026-06-28-0945-sbi-ou-li-smooth-cnn_maf/checkpoints/posterior.pkl")
    parser.add_argument("--flow-matching-checkpoint", type=Path,
                        default=REPO_ROOT / "results/2026-07-12-1745-flow-matching-ou-li-6837651/checkpoints/flow_matching_li.pt")
    parser.add_argument("--phi", type=float, default=0.95)
    parser.add_argument("--sigma", type=float, default=0.08)
    parser.add_argument("--lam0", type=float, default=300.0)
    parser.add_argument("--start-date", type=date.fromisoformat, default=date(2020, 8, 31))
    parser.add_argument("--max-attempts", type=int, default=50)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=1207)
    parser.add_argument(
        "--include-nonconverged-mcmc",
        action="store_true",
        help=(
            "include completed MCMC fits that failed R-hat/ESS gates in diagnostic "
            "metrics and plots; disabled by default for paper summaries"
        ),
    )
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    gammas = [float(value) for value in args.gammas.split(",") if value.strip()]
    if any(value <= 0 for value in gammas):
        parser.error("gammas must be positive")
    args.settings = [Setting(None)] + [Setting(value) for value in gammas]
    if args.smoke:
        args.settings = [Setting(None), Setting(100.0)]
        args.n_datasets = 1
        args.n_post = min(args.n_post, 5)
        args.n_ode_steps = min(args.n_ode_steps, 2)
        args.n_projections = min(args.n_projections, 4)
    return args


def main() -> None:
    args = parse_args()
    if args.stage in {"prepare", "all"}:
        prepare(args)
    if args.stage in {"neural", "all"}:
        sample_neural(args)
    if args.stage in {"summarize", "all"}:
        summarize(args)
    print(f"Artifacts: {args.output_dir}")


if __name__ == "__main__":
    main()
