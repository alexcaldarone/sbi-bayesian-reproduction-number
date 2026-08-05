#!/usr/bin/env python3
"""Paired intervention evaluation for BayesFlow, flow matching, and MCMC.

The command is intentionally staged because the MCMC fits run as a Slurm array:

1. ``--stage prepare`` writes paired datasets and ``mcmc_manifest.csv``.
2. submit ``scripts/run_mcmc_reference.sh`` with that manifest.
3. ``--stage neural`` samples the two frozen amortized posteriors.
4. ``--stage summarize`` writes paper tables and figures.

``--stage all`` performs prepare, neural, and summarize; it does not execute the expensive
MCMC array itself.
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
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC = REPO_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from _posterior_models import load_model, sample_LI, validate_training_config  # noqa: E402
from intervention_scenarios import SCENARIOS  # noqa: E402
from sbi_bayesianreproductionnumber.evaluation.mcmc import (  # noqa: E402
    load_mcmc_posterior,
    write_mcmc_series,
)
from sbi_bayesianreproductionnumber.evaluation.paper_metrics import (  # noqa: E402
    posterior_agreement,
    sliced_wasserstein,
    trajectory_metrics,
)
from sbi_bayesianreproductionnumber.evaluation.scripted_metrics import (  # noqa: E402
    break_window_metrics,
    detection_lag,
    peak_attenuation,
)
from sbi_bayesianreproductionnumber.simulator.constants import K_m, K_w, N_DYN, T  # noqa: E402
from sbi_bayesianreproductionnumber.simulator.epidemic import simulate_epidemic_np  # noqa: E402
from sbi_bayesianreproductionnumber.simulator.latent_process import prior_mean_curve  # noqa: E402
from sbi_bayesianreproductionnumber.simulator.scripted import (  # noqa: E402
    make_intervention_mean_curve,
)


def _simulate_ou_batch(n: int, lam0: float, *, phi: float, sigma: float,
                       mu: np.ndarray, seed: int) -> tuple[torch.Tensor, ...]:
    """Generate one paired OU intervention batch without importing the SBI stack.

    The preparation stage is also run on CPU-only MCMC nodes.  Calling the
    NumPy simulator directly avoids importing ``sbi`` through the training
    package's ``__init__`` while retaining exactly the same epidemic simulator
    and latent-process implementation used by neural training.
    """
    rng = np.random.default_rng(seed)
    L_list, I_list, D_list = [], [], []
    for _ in range(n):
        r, infections, detections = simulate_epidemic_np(
            np.zeros(2), lam0, observation="poisson", rng=rng, latent="ou",
            latent_params={"phi": phi, "sigma": sigma, "mu": mu},
        )
        L_list.append(np.log(np.maximum(r, 1e-30)).astype(np.float32))
        I_list.append(np.asarray(infections[K_w:], dtype=np.float32))
        D_list.append(np.asarray(detections, dtype=np.float32))
    return (torch.from_numpy(np.stack(L_list)), torch.from_numpy(np.stack(I_list)),
            torch.from_numpy(np.stack(D_list)))


METHOD_LABELS = {
    "bayesflow": "BayesFlow CNN–LSTM + MAF",
    "flow_matching": "Flow matching",
    "mcmc_ar1_assumed": "MCMC AR(1), assumed mean",
    "mcmc_ar1_oracle": "MCMC AR(1), oracle mean",
    "mcmc_rw": "MCMC random walk",
}
COLORS = {
    "bayesflow": "#1f77b4",
    "flow_matching": "#d95f02",
    "mcmc_ar1_assumed": "#2ca02c",
    "mcmc_ar1_oracle": "#9467bd",
    "mcmc_rw": "#8c564b",
}


def _dates(start: date, n: int) -> np.ndarray:
    return np.array([start + timedelta(days=i - (K_m - 1)) for i in range(n)])


def _style() -> None:
    plt.rcParams.update({
        "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.alpha": 0.18, "savefig.dpi": 220,
    })


def _scenario_mu(scenario: str) -> np.ndarray:
    spec = SCENARIOS[scenario]
    if spec.get("type") != "ou_intervention":
        raise ValueError(f"{scenario} is not an OU intervention")
    return make_intervention_mean_curve(
        N_DYN, int(spec["change_day"]) + K_m - 1,
        mu_pre=float(np.log(spec["R_pre"])),
        delta=float(np.log(spec["R_pre"]) - np.log(spec["R_post"])),
        ramp=int(spec.get("ramp", 1)), mode=str(spec["mode"]),
        hold=int(spec.get("hold", 14)), decay=int(spec.get("decay", 14)),
    )


def _dataset_path(root: Path, scenario: str, index: int) -> Path:
    return root / "data" / scenario / f"dataset_{index:03d}.npz"


def prepare(args: argparse.Namespace) -> None:
    rows: list[dict] = []
    assumed_mu = prior_mean_curve("smooth", N_DYN)
    for scenario_index, scenario in enumerate(args.scenarios):
        spec = SCENARIOS[scenario]
        oracle_mu = _scenario_mu(scenario)
        L, I, D = _simulate_ou_batch(
            args.n_datasets, args.lam0, phi=args.phi, sigma=args.sigma,
            mu=oracle_mu, seed=args.seed + 10000 * scenario_index,
        )
        for index in range(args.n_datasets):
            path = _dataset_path(args.output_dir, scenario, index)
            path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                path, L=L[index].numpy(), I=I[index].numpy(), D=D[index].numpy(),
                mu=oracle_mu, scenario=scenario, index=index,
            )
            exchange = args.output_dir / "mcmc_inputs" / scenario / f"dataset_{index:03d}"
            d_path = write_mcmc_series(exchange / "D.csv", D[index].numpy(), "D")
            assumed_path = write_mcmc_series(exchange / "mu_assumed.csv", assumed_mu, "mu")
            oracle_path = write_mcmc_series(exchange / "mu_oracle.csv", oracle_mu, "mu")
            base = {
                "dataset_id": f"{scenario}_{index:03d}", "detections_path": d_path.resolve(),
                "phi": args.phi, "innovation_sigma": args.sigma, "lam0": args.lam0,
                "obs_model": "poisson", "gamma": "Inf",
                # Distinct, reproducible MCMC initializations for each paired
                # dataset while retaining the same seed across the two AR(1)
                # fits (and the optional random-walk fit).
                "seed": args.seed + 10000 * scenario_index + index,
            }
            rows += [
                {**base, "fit_label": "mcmc_ar1_assumed", "latent_prior": "ar1",
                 "mean_path": assumed_path.resolve(),
                 "output_dir": (args.output_dir / "mcmc" / "mcmc_ar1_assumed" / scenario /
                                f"dataset_{index:03d}").resolve()},
                {**base, "fit_label": "mcmc_ar1_oracle", "latent_prior": "ar1",
                 "mean_path": oracle_path.resolve(),
                 "output_dir": (args.output_dir / "mcmc" / "mcmc_ar1_oracle" / scenario /
                                f"dataset_{index:03d}").resolve()},
            ]
            if scenario in {"O1", "O4", "O8"}:
                rows.append({
                    **base, "fit_label": "mcmc_rw", "latent_prior": "rw", "mean_path": "",
                    "output_dir": (args.output_dir / "mcmc" / "mcmc_rw" / scenario /
                                   f"dataset_{index:03d}").resolve(),
                })
        plot_simulation(args, scenario, L[0].numpy(), I[0].numpy(), oracle_mu)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.output_dir / "mcmc_manifest.csv", index=False)
    (args.output_dir / "experiment_config.json").write_text(json.dumps(vars(args), indent=2, default=str))


def plot_simulation(args, scenario: str, L: np.ndarray, I: np.ndarray, mu: np.ndarray) -> None:
    _style()
    dates = _dates(args.start_date, N_DYN)
    fig, axes = plt.subplots(3, 1, figsize=(7.2, 8.0), sharex=True)
    axes[0].plot(dates, mu, color="#4c78a8", lw=1.8)
    axes[0].set_ylabel(r"mean $\mu_t=\mathbb{E}[L_t]$")
    axes[1].plot(dates, np.exp(L), color="#202020", lw=1.4)
    axes[1].set_ylabel(r"$R_{e,t}$")
    axes[2].plot(dates, I, color="#202020", lw=1.4)
    axes[2].set_ylabel("infections")
    axes[2].set_xlabel("date")
    locator = mdates.AutoDateLocator(minticks=4, maxticks=7)
    axes[2].xaxis.set_major_locator(locator)
    axes[2].xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
    fig.suptitle("Intervention Simulation")
    fig.tight_layout()
    out = args.output_dir / "figures" / "simulations"
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{scenario}.pdf", bbox_inches="tight")
    fig.savefig(out / f"{scenario}.png", bbox_inches="tight")
    plt.close(fig)


def sample_neural(args: argparse.Namespace) -> None:
    checkpoints = {
        "bayesflow": ("discrete_nf", args.bayesflow_checkpoint, 0),
        "flow_matching": ("flow_matching", args.flow_matching_checkpoint, args.n_ode_steps),
    }
    for method, (kind, checkpoint, steps) in checkpoints.items():
        validate_training_config(
            checkpoint, phi=args.phi, sigma=args.sigma, mean_kind="smooth",
            lam0=args.lam0, observation="poisson",
        )
        loaded = load_model(kind, str(checkpoint), args.device, n_steps=steps)
        for scenario in args.scenarios:
            D = np.stack([
                np.load(_dataset_path(args.output_dir, scenario, index))["D"]
                for index in range(args.n_datasets)
            ])
            L_samples, I_samples = sample_LI(loaded, torch.tensor(D), args.n_post)
            out = args.output_dir / "posterior" / method
            out.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(out / f"{scenario}.npz", L=L_samples, I=I_samples)


def _load_method(args, method: str, scenario: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if method in {"bayesflow", "flow_matching"}:
        posterior_path = args.output_dir / "posterior" / method / f"{scenario}.npz"
        # A summary can be resumed after only the MCMC array has completed;
        # missing neural artifacts are reported as unavailable rather than
        # aborting the whole scenario grid.
        if not posterior_path.exists():
            return np.empty((0, 0, N_DYN)), np.empty((0, 0, N_DYN)), np.array([], dtype=int)
        loaded = np.load(posterior_path)
        n_available = min(args.n_datasets, loaded["L"].shape[0], loaded["I"].shape[0])
        indices = np.arange(n_available)
        return loaded["L"][:n_available], loaded["I"][:n_available], indices
    L, I, indices = [], [], []
    for index in range(args.n_datasets):
        path = args.output_dir / "mcmc" / method / scenario / f"dataset_{index:03d}"
        if not (path / "completed.flag").exists():
            continue
        posterior = load_mcmc_posterior(path)
        if posterior.converged or args.include_nonconverged_mcmc:
            L.append(posterior.L)
            I.append(posterior.I)
            indices.append(index)
    if not L:
        return np.empty((0, 0, N_DYN)), np.empty((0, 0, N_DYN)), np.array([], dtype=int)
    return np.stack(L), np.stack(I), np.asarray(indices)


def summarize(args: argparse.Namespace) -> None:
    metric_rows: list[dict] = []
    intervention_rows: list[dict] = []
    diagnostic_rows: list[dict] = []
    methods = list(METHOD_LABELS)
    for scenario in args.scenarios:
        truths = [np.load(_dataset_path(args.output_dir, scenario, i)) for i in range(args.n_datasets)]
        truth_L = np.stack([item["L"] for item in truths])
        truth_I = np.stack([item["I"] for item in truths])
        spec = SCENARIOS[scenario]
        ref_R = np.exp(_scenario_mu(scenario))[K_m - 1:K_m - 1 + T]
        loaded_methods: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        for method in methods:
            L_samples, I_samples, indices = _load_method(args, method, scenario)
            if len(indices) == 0:
                continue
            loaded_methods[method] = (L_samples, I_samples, indices)
            for target, target_truth, target_samples in (
                ("L", truth_L[indices], L_samples),
                ("R", np.exp(truth_L[indices]), np.exp(L_samples)),
                ("log1pI", np.log1p(truth_I[indices]), np.log1p(I_samples)),
            ):
                row = {"scenario": scenario, "method": method, "target": target,
                       "n_datasets": len(indices), **trajectory_metrics(target_truth, target_samples)}
                metric_rows.append(row)
            R_samples = np.exp(L_samples)
            R_med_obs = np.median(R_samples, axis=1)[:, K_m - 1:K_m - 1 + T]
            change_idx = int(spec["change_day"]) + K_m - 1
            # Keep the intervention-aligned diagnostics in every inferential
            # space used by the trajectory table.  The unprefixed columns
            # below retain the historical R names for existing paper scripts.
            break_by_target = {
                "L": break_window_metrics(
                    truth_L[indices], L_samples, change_idx=change_idx, level=0.90
                ),
                "R": break_window_metrics(
                    np.exp(truth_L[indices]), R_samples, change_idx=change_idx, level=0.90
                ),
                "log1pI": break_window_metrics(
                    np.log1p(truth_I[indices]), np.log1p(I_samples),
                    change_idx=change_idx, level=0.90,
                ),
            }
            breaks = break_by_target["R"]
            lag50 = detection_lag(ref_R, R_med_obs, change_day=int(spec["change_day"]),
                                  direction=str(spec["direction"]), level_frac=0.5)
            lag90 = detection_lag(ref_R, R_med_obs, change_day=int(spec["change_day"]),
                                  direction=str(spec["direction"]), level_frac=0.9)
            attenuation = peak_attenuation(np.exp(truth_L[indices]), R_samples)
            change_day = int(spec["change_day"])
            ramp = int(spec.get("ramp", 1))
            pre_slice = slice(max(0, change_day - 7), change_day)
            post_start = min(change_day + ramp - 1, T - 1)
            post_slice = slice(post_start, min(post_start + 7, T))
            true_effect = float(ref_R[pre_slice].mean() - ref_R[post_slice].mean())
            estimated_effect = (
                R_med_obs[:, pre_slice].mean(axis=1) - R_med_obs[:, post_slice].mean(axis=1)
            )
            magnitude_attenuation = (
                float(np.mean(1 - estimated_effect / true_effect))
                if abs(true_effect) > 1e-12 else np.nan
            )
            intervention_row = {
                "scenario": scenario, "method": method, "n_datasets": len(indices),
                "break_bias_mean": float(np.nanmean(breaks["signed_bias_profile"])),
                "break_width_mean": float(np.nanmean(breaks["width_profile"])),
                "lag50_mean": lag50["mean_lag_days"], "lag50_detect_fraction": lag50["detect_fraction"],
                "lag90_mean": lag90["mean_lag_days"], "lag90_detect_fraction": lag90["detect_fraction"],
                "peak_attenuation": attenuation.get("peak_attenuation"),
                "magnitude_attenuation": magnitude_attenuation,
            }
            for target, target_break in break_by_target.items():
                prefix = target
                intervention_row.update({
                    f"{prefix}_break_bias_mean": float(
                        np.nanmean(target_break["signed_bias_profile"])
                    ),
                    f"{prefix}_break_width_mean": float(
                        np.nanmean(target_break["width_profile"])
                    ),
                    f"{prefix}_break_width_inflation": target_break[
                        "width_inflation_ratio"
                    ],
                    f"{prefix}_break_bias_integral_post14": target_break[
                        "bias_integral_post14"
                    ],
                })
            intervention_rows.append(intervention_row)
        reference = loaded_methods.get("mcmc_ar1_assumed")
        if reference:
            ref_L, ref_I, ref_indices = reference
            for method in ("bayesflow", "flow_matching"):
                if method not in loaded_methods:
                    continue
                L_s, I_s, indices = loaded_methods[method]
                shared, left, right = np.intersect1d(indices, ref_indices, return_indices=True)
                if not len(shared):
                    continue
                for target, neural, mcmc in (
                    ("L", L_s[left], ref_L[right]),
                    ("R", np.exp(L_s[left]), np.exp(ref_L[right])),
                    ("log1pI", np.log1p(I_s[left]), np.log1p(ref_I[right])),
                ):
                    metric_rows.append({
                        "scenario": scenario, "method": method,
                        "target": f"{target}_vs_mcmc", "n_datasets": len(shared),
                        **posterior_agreement(neural, mcmc),
                    })
                joint = []
                for position, dataset_index in enumerate(shared):
                    neural_joint = np.c_[L_s[left[position]], np.log1p(I_s[left[position]])]
                    mcmc_joint = np.c_[ref_L[right[position]], np.log1p(ref_I[right[position]])]
                    joint.append(sliced_wasserstein(neural_joint, mcmc_joint,
                                                    n_projections=args.n_projections,
                                                    seed=args.seed + int(dataset_index)))
                metric_rows.append({"scenario": scenario, "method": method,
                                    "target": "joint_vs_mcmc", "n_datasets": len(shared),
                                    "sliced_wasserstein": float(np.mean(joint))})
        plot_recovery(args, scenario, truths[0], loaded_methods)
        for method in ("mcmc_ar1_assumed", "mcmc_ar1_oracle", "mcmc_rw"):
            completed = converged = 0
            max_rhats, min_esses, wall_seconds = [], [], []
            cpu_seconds, acceptance_l, acceptance_i, mcses = [], [], [], []
            for index in range(args.n_datasets):
                path = args.output_dir / "mcmc" / method / scenario / f"dataset_{index:03d}"
                metadata_path = path / "metadata.json"
                if not metadata_path.exists():
                    continue
                completed += 1
                metadata = json.loads(metadata_path.read_text())
                converged += int(bool(metadata.get("converged", False)))
                max_rhats.append(float(metadata.get("max_rhat", np.nan)))
                min_esses.append(float(metadata.get("min_ess", np.nan)))
                wall_seconds.append(float(metadata.get("wall_seconds", np.nan)))
                cpu_seconds.append(float(metadata.get("cpu_seconds", np.nan)))
                chain_summary_path = path / "chain_summary.csv"
                if chain_summary_path.exists():
                    chain_summary = pd.read_csv(chain_summary_path)
                    acceptance_l.extend(chain_summary.get("acceptance_L", pd.Series(dtype=float)))
                    acceptance_i.extend(chain_summary.get("acceptance_I", pd.Series(dtype=float)))
                diagnostics_path = path / "chain_diagnostics.csv"
                if diagnostics_path.exists():
                    mcses.extend(pd.read_csv(diagnostics_path).get("mcse", pd.Series(dtype=float)))
            if completed:
                diagnostic_rows.append({
                    "scenario": scenario, "method": method,
                    "n_expected": args.n_datasets, "n_completed": completed,
                    "n_converged": converged,
                    "convergence_failure_rate": 1 - converged / completed,
                    "max_rhat_median": float(np.nanmedian(max_rhats)),
                    "min_ess_median": float(np.nanmedian(min_esses)),
                    "wall_seconds_median": float(np.nanmedian(wall_seconds)),
                    "cpu_seconds_median": float(np.nanmedian(cpu_seconds)),
                    "acceptance_L_median": float(np.nanmedian(acceptance_l))
                    if acceptance_l else np.nan,
                    "acceptance_I_median": float(np.nanmedian(acceptance_i))
                    if acceptance_i else np.nan,
                    "mcse_median": float(np.nanmedian(mcses)) if mcses else np.nan,
                })
    tables = args.output_dir / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(metric_rows).to_csv(tables / "intervention_metrics.csv", index=False)
    pd.DataFrame(intervention_rows).to_csv(tables / "intervention_dynamics.csv", index=False)
    pd.DataFrame(diagnostic_rows).to_csv(tables / "mcmc_diagnostics.csv", index=False)


def plot_recovery(args, scenario: str, truth, methods) -> None:
    _style()
    dates = _dates(args.start_date, N_DYN)
    for target in ("R", "I"):
        fig, ax = plt.subplots(figsize=(7.0, 4.8))
        truth_values = np.exp(truth["L"]) if target == "R" else truth["I"]
        ax.plot(dates, truth_values, color="#202020", lw=1.5, label="simulated truth", zorder=10)
        for method, (L_samples, I_samples, indices) in methods.items():
            where = np.flatnonzero(indices == 0)
            if not len(where):
                continue
            samples = np.exp(L_samples[where[0]]) if target == "R" else I_samples[where[0]]
            q05, q50, q95 = np.quantile(samples, [0.05, 0.5, 0.95], axis=0)
            color = COLORS[method]
            ax.fill_between(dates, q05, q95, color=color, alpha=0.10)
            label = METHOD_LABELS[method]
            if method.startswith("mcmc_"):
                metadata_path = (
                    args.output_dir / "mcmc" / method / scenario
                    / "dataset_000" / "metadata.json"
                )
                if metadata_path.exists():
                    metadata = json.loads(metadata_path.read_text())
                    if not bool(metadata.get("converged", False)):
                        label += " (diagnostics failed)"
            ax.plot(dates, q50, color=color, lw=1.4, label=label)
        ax.set_ylabel(r"$R_{e,t}$" if target == "R" else "infections")
        ax.set_xlabel("date")
        locator = mdates.AutoDateLocator(minticks=4, maxticks=7)
        ax.xaxis.set_major_locator(locator)
        ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
        ax.legend(fontsize=7, ncol=2)
        ax.set_box_aspect(1)
        fig.tight_layout()
        out = args.output_dir / "figures" / "recovery"
        out.mkdir(parents=True, exist_ok=True)
        fig.savefig(out / f"{scenario}_{target}.pdf", bbox_inches="tight")
        fig.savefig(out / f"{scenario}_{target}.png", bbox_inches="tight")
        plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("prepare", "neural", "summarize", "all"), default="all")
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "results/final_intervention")
    parser.add_argument("--scenarios", default="O1,O2,O3,O4,O5,O6,O7,O8")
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
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=20260715)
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
    args.scenarios = [value.strip() for value in args.scenarios.split(",") if value.strip()]
    invalid = set(args.scenarios) - {f"O{i}" for i in range(1, 9)}
    if invalid:
        parser.error(f"only OU intervention scenarios O1-O8 are supported: {sorted(invalid)}")
    if args.smoke:
        args.scenarios = args.scenarios[:1]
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
