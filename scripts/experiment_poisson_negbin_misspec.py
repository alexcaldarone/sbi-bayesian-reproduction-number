"""Evaluate a Poisson-trained joint posterior under NegBin renewal misspecification.

The frozen posterior is never retrained.  For every held-out case, all settings
share the same AR(1) path and initial random seed; only the renewal count law is
changed from Poisson to negative binomial.  This makes degradation across the
gamma grid a paired comparison rather than a comparison of unrelated epidemics.
"""

from __future__ import annotations

import argparse
import io
import json
import pickle
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy.stats import kstest

from scripts._common import REPO_ROOT, dump_config, make_results_dir, resolve_device, seed_all
from sbi_bayesianreproductionnumber.evaluation.metrics import crps_per_day
from sbi_bayesianreproductionnumber.simulator.constants import LAM_NUMERIC_CAP, N_DYN
from sbi_bayesianreproductionnumber.simulator.epidemic import simulate_L_I_D
from sbi_bayesianreproductionnumber.simulator.latent_process import prior_mean_curve


DEFAULT_CHECKPOINT = (
    "results/2026-06-28-0945-sbi-ou-li-smooth-cnn_maf/checkpoints/posterior.pkl"
)
LEVELS = (0.5, 0.8, 0.9, 0.95)


def _is_degenerate(I: np.ndarray, D: np.ndarray) -> bool:
    return float(D.sum()) == 0.0 or float(I.max()) >= 0.5 * LAM_NUMERIC_CAP


@dataclass(frozen=True)
class Setting:
    observation: str
    gamma: float | None

    @property
    def label(self) -> str:
        return "Poisson" if self.gamma is None else rf"NegBin $\gamma={self.gamma:g}$"

    @property
    def slug(self) -> str:
        return "poisson" if self.gamma is None else f"negbin_gamma_{self.gamma:g}"


def _resolve(path: str | Path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else REPO_ROOT / path


def _load_posterior_cpu_safe(path: Path, device: str):
    """Load CUDA-pickled sbi posterior on CPU-only login nodes as well as GPUs."""
    if device != "cpu":
        with path.open("rb") as handle:
            posterior = pickle.load(handle)
    else:
        import torch.storage as torch_storage
        original = torch_storage._load_from_bytes
        torch_storage._load_from_bytes = lambda b: torch.load(
            io.BytesIO(b), map_location="cpu", weights_only=False
        )
        try:
            with path.open("rb") as handle:
                posterior = pickle.load(handle)
        finally:
            torch_storage._load_from_bytes = original
    if hasattr(posterior, "posterior_estimator"):
        posterior.posterior_estimator.to(device).eval()
    if hasattr(posterior, "_device"):
        posterior._device = device
    return posterior


def _checkpoint_config(checkpoint: Path) -> dict:
    config_path = checkpoint.parent.parent / "config.json"
    return json.loads(config_path.read_text()) if config_path.exists() else {}


def simulate_paired_grid(
    n_test: int,
    settings: list[Setting],
    *,
    lam0: float,
    phi: float,
    sigma: float,
    mean_kind: str,
    seed: int,
    max_attempts: int = 50,
) -> tuple[np.ndarray, dict[str, tuple[np.ndarray, np.ndarray]], int]:
    """Simulate matched latent L paths for every observation-law setting."""
    mu = prior_mean_curve(mean_kind, N_DYN)
    latent_params = {"phi": phi, "sigma": sigma, "mu": mu}
    L_cases: list[np.ndarray] = []
    I_cases = {s.slug: [] for s in settings}
    D_cases = {s.slug: [] for s in settings}
    rejected = 0
    for case in range(n_test):
        accepted = False
        for attempt in range(max_attempts):
            case_seed = seed + 10_000 * case + attempt
            candidate = {}
            for setting in settings:
                rng = np.random.default_rng(case_seed)
                L, I, D = simulate_L_I_D(
                    torch.zeros(2), lam0,
                    observation=setting.observation, gamma=setting.gamma, rng=rng,
                    latent="ou", latent_params=latent_params,
                )
                candidate[setting.slug] = (L.numpy(), I.numpy(), D.numpy())
            # L is sampled before renewal counts, hence identical under the shared seed.
            reference_L = candidate[settings[0].slug][0]
            if not all(np.array_equal(reference_L, candidate[s.slug][0]) for s in settings):
                raise RuntimeError("paired simulation failed to preserve the latent L path")
            if any(_is_degenerate(candidate[s.slug][1], candidate[s.slug][2]) for s in settings):
                rejected += 1
                continue
            L_cases.append(reference_L)
            for setting in settings:
                _, I, D = candidate[setting.slug]
                I_cases[setting.slug].append(I)
                D_cases[setting.slug].append(D)
            accepted = True
            break
        if not accepted:
            raise RuntimeError(f"could not simulate a valid paired case {case}")
    paired = {
        s.slug: (
            np.asarray(I_cases[s.slug], dtype=np.float32),
            np.asarray(D_cases[s.slug], dtype=np.float32),
        ) for s in settings
    }
    return np.asarray(L_cases, dtype=np.float32), paired, rejected


@torch.no_grad()
def sample_posterior(
    posterior,
    D: np.ndarray,
    *,
    n_post: int,
    device: str,
) -> tuple[np.ndarray, np.ndarray]:
    L_out = np.empty((len(D), n_post, N_DYN), dtype=np.float32)
    I_out = np.empty_like(L_out)
    for i, row in enumerate(D):
        x = torch.as_tensor(row, dtype=torch.float32, device=device).unsqueeze(0)
        draws = posterior.sample((n_post,), x=x, show_progress_bars=False)
        draws = draws.detach().cpu().numpy()
        L_out[i] = draws[:, :N_DYN]
        I_out[i] = np.expm1(draws[:, N_DYN:2 * N_DYN]).clip(min=0.0)
        if (i + 1) % max(1, len(D) // 5) == 0:
            print(f"  posterior {i + 1}/{len(D)}")
    return L_out, I_out


def trajectory_metrics(truth: np.ndarray, samples: np.ndarray) -> dict:
    median = np.median(samples, axis=1)
    error = median - truth
    ranks = (samples < truth[:, None, :]).sum(axis=1).reshape(-1)
    ks_stat, ks_p = kstest(ranks / samples.shape[1], "uniform")
    out = {
        "bias_median": float(error.mean()),
        "mae_median": float(np.abs(error).mean()),
        "rmse_median": float(np.sqrt(np.mean(error ** 2))),
        "mean_crps": float(crps_per_day(truth, samples).mean()),
        "ks_statistic_ranks_vs_uniform": float(ks_stat),
        "ks_pvalue_ranks_vs_uniform": float(ks_p),
    }
    for level in LEVELS:
        lo_q = (1 - level) / 2
        lo, hi = np.quantile(samples, [lo_q, 1 - lo_q], axis=1)
        suffix = int(round(level * 100))
        out[f"coverage_{suffix}"] = float(np.mean((lo <= truth) & (truth <= hi)))
        out[f"mean_width_{suffix}"] = float(np.mean(hi - lo))
    return out


def evaluate_setting(
    L_true: np.ndarray,
    I_true: np.ndarray,
    L_samples: np.ndarray,
    I_samples: np.ndarray,
) -> dict:
    return {
        "L": trajectory_metrics(L_true, L_samples),
        "R": trajectory_metrics(np.exp(L_true), np.exp(L_samples)),
        "log1p_I": trajectory_metrics(np.log1p(I_true), np.log1p(I_samples)),
        "I": trajectory_metrics(I_true, I_samples),
    }


def _dates(start: str) -> pd.DatetimeIndex:
    return pd.date_range(date.fromisoformat(start), periods=N_DYN, freq="D")


def plot_setting_examples(
    out: Path,
    setting: Setting,
    L_true: np.ndarray,
    I_true: np.ndarray,
    L_samples: np.ndarray,
    I_samples: np.ndarray,
    dates: pd.DatetimeIndex,
    n_examples: int,
) -> None:
    n = min(n_examples, len(L_true))
    fig, axes = plt.subplots(n, 2, figsize=(8, 4 * n), squeeze=False)
    for i in range(n):
        for ax, truth, samples, ylabel in (
            (axes[i, 0], np.exp(L_true[i]), np.exp(L_samples[i]), r"$R_{e,t}$"),
            (axes[i, 1], I_true[i], I_samples[i], "infections"),
        ):
            lo, med, hi = np.quantile(samples, [0.05, 0.5, 0.95], axis=0)
            ax.fill_between(dates, lo, hi, color="#4c78a8", alpha=0.22)
            ax.plot(dates, med, color="#4c78a8", lw=1.7, label="posterior median")
            ax.plot(dates, truth, color="black", lw=1.25, label="ground truth")
            ax.set_ylabel(ylabel)
            ax.xaxis.set_major_locator(mdates.AutoDateLocator(minticks=3, maxticks=5))
            ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(ax.xaxis.get_major_locator()))
            ax.tick_params(axis="x", rotation=25)
        axes[i, 0].set_title(f"trajectory {i + 1}: R")
        axes[i, 1].set_title(f"trajectory {i + 1}: I")
    axes[0, 0].legend(fontsize=8)
    fig.suptitle(f"Poisson-trained posterior evaluated on {setting.label}")
    fig.tight_layout()
    fig.savefig(out, dpi=170)
    plt.close(fig)


def plot_metric_grid(frame: pd.DataFrame, out: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    x = np.arange(len(frame))
    labels = frame["label"].tolist()
    panels = (
        ("R_rmse_median", "R posterior-median RMSE"),
        ("log1p_I_rmse_median", "log(1+I) posterior-median RMSE"),
        ("R_coverage_90", "R empirical 90% coverage"),
        ("log1p_I_coverage_90", "log(1+I) empirical 90% coverage"),
    )
    for ax, (column, title) in zip(axes.flat, panels):
        ax.plot(x, frame[column], "o-", color="#4c78a8")
        if "coverage" in column:
            ax.axhline(0.9, color="black", ls="--", lw=1, label="nominal 0.90")
            ax.set_ylim(0, 1)
        ax.set_xticks(x, labels, rotation=25, ha="right")
        ax.set_title(title)
        ax.grid(alpha=0.2)
    fig.suptitle("Poisson-to-negative-binomial misspecification")
    fig.tight_layout()
    fig.savefig(out, dpi=170)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    parser.add_argument("--gammas", default="1000,300,100,30,10")
    parser.add_argument("--n-test", type=int, default=200)
    parser.add_argument("--n-post", type=int, default=1000)
    parser.add_argument("--n-examples", type=int, default=2)
    parser.add_argument("--phi", type=float, default=None)
    parser.add_argument("--sigma", type=float, default=None)
    parser.add_argument("--mean-kind", choices=["flat", "smooth"], default=None)
    parser.add_argument("--lam0", type=float, default=None)
    parser.add_argument("--start-date", default="2020-08-04")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=1207)
    parser.add_argument("--tag", default="")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    if args.smoke:
        args.n_test = min(args.n_test, 3)
        args.n_post = min(args.n_post, 20)
        args.n_examples = min(args.n_examples, 1)
        args.gammas = "100,10"
    seed_all(args.seed)
    device = resolve_device(args.device)
    checkpoint = _resolve(args.checkpoint)
    if not checkpoint.exists():
        parser.error(f"checkpoint does not exist: {checkpoint}")
    config = _checkpoint_config(checkpoint)
    if config.get("observation", "poisson") != "poisson":
        parser.error("the checkpoint must have been trained with Poisson renewal counts")
    phi = args.phi if args.phi is not None else float(config.get("phi", 0.95))
    sigma = args.sigma if args.sigma is not None else float(config.get("sigma", 0.08))
    mean_kind = args.mean_kind or config.get("mean_kind", "smooth")
    lam0 = args.lam0 if args.lam0 is not None else float(config.get("lam0", 300.0))
    gammas = [float(x) for x in args.gammas.split(",") if x.strip()]
    if any(g <= 0 for g in gammas):
        parser.error("all gamma values must be positive")
    settings = [Setting("poisson", None)] + [Setting("negbin", g) for g in gammas]

    suffix = "poisson-negbin-misspec" + (f"-{args.tag}" if args.tag else "")
    out_dir = make_results_dir(suffix=suffix)
    print(f"results: {out_dir}\ndevice: {device}\ncheckpoint: {checkpoint}")
    posterior = _load_posterior_cpu_safe(checkpoint, device)
    L_true, paired, rejected = simulate_paired_grid(
        args.n_test, settings, lam0=lam0, phi=phi, sigma=sigma,
        mean_kind=mean_kind, seed=args.seed,
    )

    metrics = {}
    rows = []
    dates = _dates(args.start_date)
    for setting in settings:
        print(f"evaluating {setting.label}")
        I_true, D = paired[setting.slug]
        L_samples, I_samples = sample_posterior(
            posterior, D, n_post=args.n_post, device=device,
        )
        setting_metrics = evaluate_setting(L_true, I_true, L_samples, I_samples)
        metrics[setting.slug] = setting_metrics
        row = {"setting": setting.slug, "label": setting.label,
               "observation": setting.observation, "gamma": setting.gamma}
        for target, target_metrics in setting_metrics.items():
            row.update({f"{target}_{key}": value for key, value in target_metrics.items()})
        rows.append(row)
        plot_setting_examples(
            out_dir / "plots" / f"{setting.slug}_posterior_examples.png",
            setting, L_true, I_true, L_samples, I_samples, dates, args.n_examples,
        )
        np.savez_compressed(
            out_dir / f"{setting.slug}_example_samples.npz",
            L_true=L_true[:args.n_examples], I_true=I_true[:args.n_examples],
            D=D[:args.n_examples], L_samples=L_samples[:args.n_examples],
            I_samples=I_samples[:args.n_examples],
        )

    frame = pd.DataFrame(rows)
    baseline = frame.iloc[0]
    for target in ("R", "log1p_I"):
        column = f"{target}_rmse_median"
        frame[f"{target}_rmse_ratio_to_poisson"] = frame[column] / baseline[column]
    frame.to_csv(out_dir / "misspecification_summary.csv", index=False)
    plot_metric_grid(frame, out_dir / "plots" / "misspecification_summary.png")
    payload = {
        "experiment": {
            "checkpoint": str(checkpoint), "checkpoint_config": config,
            "phi": phi, "sigma": sigma, "mean_kind": mean_kind, "lam0": lam0,
            "n_test": args.n_test, "n_post": args.n_post,
            "paired_latent_paths": True, "rejected_case_seeds": rejected,
            "gamma_parameterization": "Var(I_t|past)=lambda_t+lambda_t^2/gamma",
        },
        "by_setting": metrics,
    }
    (out_dir / "metrics.json").write_text(json.dumps(payload, indent=2))
    dump_config(out_dir, vars(args), extras=payload["experiment"])
    print(f"done: {out_dir}")


if __name__ == "__main__":
    main()
