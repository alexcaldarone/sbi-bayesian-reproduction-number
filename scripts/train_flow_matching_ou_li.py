"""Train a variable-length flow-matching posterior for joint epidemic inference.

The target is ``q(L, I, phi?, sigma? | D)``.  Optional AR(1) parameters are
transported jointly with the latent trajectory, preserving their posterior
dependence.  Training lengths are sampled independently from the inclusive
range ``[min_T, max_T]``; by default this matches the fixed-parameter CFM
experiment's ``T ~ DiscreteUniform(60, 180)`` design.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import kstest
from torch.utils.data import DataLoader, Dataset

from scripts._common import dump_config, make_results_dir, resolve_device, seed_all
from scripts.train_sbi_ou import (
    LAM0_SEED_DEFAULT,
    load_R_true_reference,
    real_ch_observation,
)
from scripts.train_sbi_ou_li import load_I_true_reference
from sbi_bayesianreproductionnumber.evaluation.ar1_parameter_recovery import (
    joint_phi_sigma_metrics,
    plot_joint_phi_sigma,
    plot_scalar_recovery,
    scalar_recovery_by_length,
    scalar_recovery_metrics,
)
from sbi_bayesianreproductionnumber.models.sbi import LIFlowMatchingPosterior
from sbi_bayesianreproductionnumber.simulator.constants import K_m, K_w
from sbi_bayesianreproductionnumber.simulator.epidemic import simulate_epidemic
from sbi_bayesianreproductionnumber.simulator.latent_process import prior_mean_curve
from sbi_bayesianreproductionnumber.training.priors import (
    PHI_PRIOR_HI,
    PHI_PRIOR_LO,
    SIGMA_PRIOR_HI,
    SIGMA_PRIOR_LO,
    draw_phi,
    draw_sigma,
)
from sbi_bayesianreproductionnumber.training.simulate_dataset import is_degenerate

LEVELS = (0.5, 0.8, 0.9, 0.95)


@dataclass
class Trajectory:
    L: torch.Tensor
    I: torch.Tensor
    D: torch.Tensor
    phi: float
    sigma: float
    resample_attempts: int
    degenerate: bool


class TrajectoryDataset(Dataset):
    def __init__(self, trajectories: list[Trajectory]):
        self.trajectories = trajectories

    def __len__(self):
        return len(self.trajectories)

    def __getitem__(self, idx):
        return self.trajectories[idx]


def simulate_variable_li_set(n: int, *, min_T: int, max_T: int, lam0: float,
                             phi: float, sigma: float, mean_kind: str,
                             observation: str, gamma: float | None,
                             seed: int, infer_phi: bool = False,
                             infer_sigma: bool = False,
                             phi_lo: float = PHI_PRIOR_LO,
                             phi_hi: float = PHI_PRIOR_HI,
                             sigma_lo: float = SIGMA_PRIOR_LO,
                             sigma_hi: float = SIGMA_PRIOR_HI,
                             max_resample: int = 20) -> list[Trajectory]:
    """Simulate variable-length trajectories and optional AR(1) targets.

    Hyperparameters are held fixed across rejection attempts. Rejection is
    enabled only for inferred-parameter experiments. If all attempts fail, the
    final draw is retained and marked so a rare pathological parameter cannot
    abort a long cluster job; the residual fraction is recorded in the metrics.
    """
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        T_i = int(rng.integers(min_T, max_T + 1))
        n_dyn = T_i + K_m - 1
        mu = prior_mean_curve(mean_kind, n_dyn)
        phi_i = float(draw_phi(1, rng, phi_lo, phi_hi)[0]) if infer_phi else phi
        sigma_i = float(draw_sigma(1, rng, sigma_lo, sigma_hi)[0]) if infer_sigma else sigma
        latent_params = {"phi": phi_i, "sigma": sigma_i, "mu": mu}
        for attempt in range(max_resample + 1):
            R_e, I_full, D = simulate_epidemic(
                torch.zeros(2),
                lam0,
                T=T_i,
                observation=observation,
                gamma=gamma,
                rng=rng,
                latent="ou",
                latent_params=latent_params,
            )
            if not (infer_phi or infer_sigma) or not is_degenerate(I_full, D):
                break
        L = torch.log(R_e.clamp(min=1e-30)).float()
        I = I_full[K_w:].float()
        out.append(Trajectory(
            L=L,
            I=I,
            D=D.float(),
            phi=phi_i,
            sigma=sigma_i,
            resample_attempts=attempt,
            degenerate=is_degenerate(I_full, D),
        ))
    return out


def simulation_quality(data: list[Trajectory]) -> dict[str, float | int]:
    """Summarize rejection effort and residual pathological simulations."""
    attempts = np.asarray([item.resample_attempts for item in data], dtype=float)
    residual = np.asarray([item.degenerate for item in data], dtype=bool)
    return {
        "n_trajectories": int(len(data)),
        "mean_resample_attempts": float(attempts.mean()),
        "max_resample_attempts": int(attempts.max()),
        "residual_degenerate_count": int(residual.sum()),
        "residual_degenerate_fraction": float(residual.mean()),
    }


def collate_trajectories(batch: list[Trajectory]):
    b = len(batch)
    t_max = max(x.D.numel() for x in batch)
    n_max = max(x.L.numel() for x in batch)
    D = torch.zeros(b, t_max)
    L = torch.zeros(b, n_max)
    I = torch.zeros(b, n_max)
    d_mask = torch.zeros(b, t_max, dtype=torch.bool)
    theta_mask = torch.zeros(b, n_max, dtype=torch.bool)
    phi = torch.empty(b)
    sigma = torch.empty(b)
    for i, item in enumerate(batch):
        t = item.D.numel()
        n = item.L.numel()
        D[i, :t] = item.D
        L[i, :n] = item.L
        I[i, :n] = item.I
        d_mask[i, :t] = True
        theta_mask[i, :n] = True
        phi[i] = item.phi
        sigma[i] = item.sigma
    return L, I, D, theta_mask, d_mask, phi, sigma


def train_model(model, train_data, *, n_epochs, lr, batch_size, device):
    all_L, all_I, _, all_theta_mask, _, all_phi, all_sigma = collate_trajectories(train_data)
    model.fit_standardizer(
        all_L.to(device), all_I.to(device), all_theta_mask.to(device),
        phi=all_phi.to(device) if model.infer_phi else None,
        sigma=all_sigma.to(device) if model.infer_sigma else None,
    )

    loader = DataLoader(
        TrajectoryDataset(train_data),
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate_trajectories,
    )
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    for ep in range(n_epochs):
        model.train()
        totals = {"total": 0.0, "trajectory": 0.0, "global": 0.0}
        seen = 0
        for L, I, D, theta_mask, d_mask, phi, sigma in loader:
            L = L.to(device)
            I = I.to(device)
            D = D.to(device)
            theta_mask = theta_mask.to(device)
            d_mask = d_mask.to(device)
            terms = model.loss(
                L, I, D, theta_mask, d_mask,
                phi=phi.to(device) if model.infer_phi else None,
                sigma=sigma.to(device) if model.infer_sigma else None,
                return_terms=True,
            )
            loss = terms["total"]
            opt.zero_grad()
            loss.backward()
            opt.step()
            bs = L.shape[0]
            for name, value in terms.items():
                totals[name] += value.item() * bs
            seen += bs
        denom = max(seen, 1)
        message = (f"  epoch {ep + 1}/{n_epochs}  total={totals['total'] / denom:.4f}  "
                   f"trajectory={totals['trajectory'] / denom:.4f}")
        if model.n_global:
            message += f"  global={totals['global'] / denom:.4f}"
        print(message)
    return model


@torch.no_grad()
def evaluate(model, test_data, *, n_post, n_steps, device, sample_batch=128):
    metrics = {
        "L_ranks": [],
        "I_ranks": [],
        "L_truth": [],
        "I_truth": [],
        "L_median": [],
        "I_median": [],
        "L_width95": [],
        "I_width95": [],
        "coverage": {"L": {level: [] for level in LEVELS},
                     "I": {level: [] for level in LEVELS}},
        "lengths": [],
        "phi_truth": [],
        "sigma_truth": [],
        "phi_samples": [],
        "sigma_samples": [],
        "examples": [],
    }
    model.eval()
    for idx, item in enumerate(test_data):
        D = item.D.to(device)
        samples = model.sample_joint(D, n_post, n_steps=n_steps, max_batch=sample_batch)
        L_s_np = samples.L.cpu().numpy()
        I_s_np = samples.I.cpu().numpy()
        L_true = item.L.numpy()
        I_true = item.I.numpy()

        metrics["L_ranks"].append((L_s_np < L_true[None, :]).sum(axis=0))
        metrics["I_ranks"].append((I_s_np < I_true[None, :]).sum(axis=0))
        metrics["L_truth"].append(L_true)
        metrics["I_truth"].append(I_true)
        metrics["L_median"].append(np.median(L_s_np, axis=0))
        metrics["I_median"].append(np.median(I_s_np, axis=0))
        metrics["L_width95"].append(np.quantile(L_s_np, 0.975, axis=0)
                                    - np.quantile(L_s_np, 0.025, axis=0))
        metrics["I_width95"].append(np.quantile(I_s_np, 0.975, axis=0)
                                    - np.quantile(I_s_np, 0.025, axis=0))
        metrics["lengths"].append(int(item.D.numel()))
        if model.infer_phi:
            metrics["phi_truth"].append(item.phi)
            metrics["phi_samples"].append(samples.phi.cpu().numpy())
        if model.infer_sigma:
            metrics["sigma_truth"].append(item.sigma)
            metrics["sigma_samples"].append(samples.sigma.cpu().numpy())
        for level in LEVELS:
            lo = (1.0 - level) / 2.0
            hi = 1.0 - lo
            L_lo, L_hi = np.quantile(L_s_np, [lo, hi], axis=0)
            I_lo, I_hi = np.quantile(I_s_np, [lo, hi], axis=0)
            metrics["coverage"]["L"][level].append((L_true >= L_lo) & (L_true <= L_hi))
            metrics["coverage"]["I"][level].append((I_true >= I_lo) & (I_true <= I_hi))
        if idx < 4:
            metrics["examples"].append((item, L_s_np, I_s_np))
    return metrics


def _concat(values):
    return np.concatenate([np.asarray(v).reshape(-1) for v in values])


def _length_bins(lengths: np.ndarray, width: int = 30) -> tuple[tuple[int, int], ...]:
    start, stop = int(lengths.min()), int(lengths.max())
    return tuple((lo, min(lo + width - 1, stop)) for lo in range(start, stop + 1, width))


def summarize_metrics(eval_out, n_post: int, model: LIFlowMatchingPosterior):
    L_truth = _concat(eval_out["L_truth"])
    I_truth = _concat(eval_out["I_truth"])
    L_median = _concat(eval_out["L_median"])
    I_median = _concat(eval_out["I_median"])
    L_ranks = _concat(eval_out["L_ranks"])
    I_ranks = _concat(eval_out["I_ranks"])
    L_ks_stat, L_ks_p = kstest(L_ranks / n_post, "uniform")
    I_ks_stat, I_ks_p = kstest(I_ranks / n_post, "uniform")
    metrics = {
        "L": {
            "ks_statistic_ranks_vs_uniform": float(L_ks_stat),
            "ks_pvalue_ranks_vs_uniform": float(L_ks_p),
            "rmse_median": float(np.sqrt(np.mean((L_median - L_truth) ** 2))),
            "mean_width95": float(_concat(eval_out["L_width95"]).mean()),
            "coverage": {
                f"{level:.2f}": float(_concat(eval_out["coverage"]["L"][level]).mean())
                for level in LEVELS
            },
        },
        "I": {
            "ks_statistic_ranks_vs_uniform": float(I_ks_stat),
            "ks_pvalue_ranks_vs_uniform": float(I_ks_p),
            "rmse_median": float(np.sqrt(np.mean((I_median - I_truth) ** 2))),
            "mean_width95": float(_concat(eval_out["I_width95"]).mean()),
            "coverage": {
                f"{level:.2f}": float(_concat(eval_out["coverage"]["I"][level]).mean())
                for level in LEVELS
            },
        },
    }
    lengths = np.asarray(eval_out["lengths"], dtype=int)
    bins = _length_bins(lengths)
    if model.infer_phi:
        phi_truth = np.asarray(eval_out["phi_truth"])
        phi_samples = np.stack(eval_out["phi_samples"])
        metrics["phi"] = {
            "overall": scalar_recovery_metrics(
                phi_truth, phi_samples, prior_width=model.phi_hi - model.phi_lo,
            ),
            "by_length": scalar_recovery_by_length(phi_truth, phi_samples, lengths, bins),
        }
    if model.infer_sigma:
        sigma_truth = np.asarray(eval_out["sigma_truth"])
        sigma_samples = np.stack(eval_out["sigma_samples"])
        metrics["sigma"] = {
            "overall": scalar_recovery_metrics(
                sigma_truth, sigma_samples, prior_width=model.sigma_hi - model.sigma_lo,
            ),
            "by_length": scalar_recovery_by_length(sigma_truth, sigma_samples, lengths, bins),
        }
    if model.infer_phi and model.infer_sigma:
        metrics["phi_sigma_joint"] = joint_phi_sigma_metrics(
            np.asarray(eval_out["phi_truth"]),
            np.asarray(eval_out["sigma_truth"]),
            np.stack(eval_out["phi_samples"]),
            np.stack(eval_out["sigma_samples"]),
        )
    return metrics


def plot_examples(eval_out, out_path: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    examples = eval_out["examples"]
    if not examples:
        return
    fig, axes = plt.subplots(len(examples), 2, figsize=(12, 3.2 * len(examples)),
                             squeeze=False)
    for row, (item, L_s, I_s) in enumerate(examples):
        days = np.arange(item.L.numel())
        for col, (samples, truth, label) in enumerate(((L_s, item.L.numpy(), "L"),
                                                       (I_s, item.I.numpy(), "I"))):
            ax = axes[row, col]
            q05, q50, q95 = np.quantile(samples, [0.05, 0.5, 0.95], axis=0)
            ax.fill_between(days, q05, q95, alpha=0.3)
            ax.plot(days, q50, label="posterior median")
            ax.plot(days, truth, color="C1", linewidth=1.5, label=f"true {label}")
            ax.set_title(f"{label} recovery, T={item.D.numel()}")
            ax.set_xlabel("latent day")
            ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    print(f"figure saved to {out_path}")


def plot_parameter_recovery(eval_out, model: LIFlowMatchingPosterior,
                            plot_dir: Path) -> None:
    """Write diagnostics for every inferred AR(1) parameter."""
    if model.infer_phi:
        plot_scalar_recovery(
            np.asarray(eval_out["phi_truth"]), np.stack(eval_out["phi_samples"]),
            name="phi", prior_lo=model.phi_lo, prior_hi=model.phi_hi,
            out_path=plot_dir / "phi_recovery.png",
        )
    if model.infer_sigma:
        plot_scalar_recovery(
            np.asarray(eval_out["sigma_truth"]), np.stack(eval_out["sigma_samples"]),
            name="sigma", prior_lo=model.sigma_lo, prior_hi=model.sigma_hi,
            out_path=plot_dir / "sigma_recovery.png",
        )
    if model.infer_phi and model.infer_sigma:
        plot_joint_phi_sigma(
            np.asarray(eval_out["phi_truth"]), np.asarray(eval_out["sigma_truth"]),
            np.stack(eval_out["phi_samples"]), np.stack(eval_out["sigma_samples"]),
            plot_dir / "phi_sigma_joint_recovery.png",
        )


def _reference_fit(samples: np.ndarray, truth: np.ndarray) -> dict[str, float | int]:
    """Median RMSE and 90% reference coverage over non-NaN truth entries."""
    mask = ~np.isnan(truth)
    if not np.any(mask):
        return {"rmse": float("nan"), "refcov90": float("nan"), "n_ref": 0}
    q05, q50, q95 = np.percentile(samples[:, mask], [5, 50, 95], axis=0)
    truth_m = truth[mask]
    return {
        "rmse": float(np.sqrt(np.mean((q50 - truth_m) ** 2))),
        "refcov90": float(np.mean((truth_m >= q05) & (truth_m <= q95))),
        "n_ref": int(mask.sum()),
    }


def save_real_dataset_outputs(out_dir: Path, D_real: torch.Tensor, method_label: str,
                              L_real: np.ndarray, I_real: np.ndarray,
                              R_true: np.ndarray, log_R_true: np.ndarray,
                              I_true: np.ndarray, *,
                              phi_real: np.ndarray | None = None,
                              sigma_real: np.ndarray | None = None) -> dict:
    """Save real-CH posterior samples, reference-fit metrics, and overlay plot."""
    n_dyn = L_real.shape[1]
    day_cols = [f"day_{t}" for t in range(n_dyn)]
    pd.DataFrame(L_real, columns=day_cols).to_csv(
        out_dir / "posterior_samples_real_D_L.csv", index_label="sample_idx")
    pd.DataFrame(np.exp(L_real), columns=day_cols).to_csv(
        out_dir / "posterior_samples_real_D_R.csv", index_label="sample_idx")
    pd.DataFrame(I_real, columns=day_cols).to_csv(
        out_dir / "posterior_samples_real_D_I.csv", index_label="sample_idx")
    posterior_arrays = dict(
        samples_L=L_real,
        samples_R=np.exp(L_real),
        samples_I=I_real,
        D_real=D_real.cpu().numpy(),
        method_label=method_label,
    )
    if phi_real is not None:
        posterior_arrays["samples_phi"] = phi_real
        pd.DataFrame({"phi": phi_real}).to_csv(
            out_dir / "posterior_samples_real_D_phi.csv", index=False)
    if sigma_real is not None:
        posterior_arrays["samples_sigma"] = sigma_real
        pd.DataFrame({"sigma": sigma_real}).to_csv(
            out_dir / "posterior_samples_real_D_sigma.csv", index=False)
    np.savez_compressed(out_dir / "posterior_real_D.npz", **posterior_arrays)

    real_metrics = {
        "method_label": method_label,
        "L_vs_log_R_true": _reference_fit(L_real, log_R_true[:n_dyn]),
        "R_vs_R_true": _reference_fit(np.exp(L_real), R_true[:n_dyn]),
        "I_vs_I_true": _reference_fit(I_real, I_true[:n_dyn]),
    }
    if phi_real is not None:
        real_metrics["phi_posterior"] = _sample_summary(phi_real)
    if sigma_real is not None:
        real_metrics["sigma_posterior"] = _sample_summary(sigma_real)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n_ref = max(
        int(np.sum(~np.isnan(log_R_true[:n_dyn]))),
        int(np.sum(~np.isnan(I_true[:n_dyn]))),
        1,
    )
    n_plot = min(n_dyn, n_ref)
    days = np.arange(n_plot)
    fig, axes = plt.subplots(3, 1, figsize=(12, 10), sharex=True)

    for ax, samples, truth, ylabel, title in (
        (axes[0], L_real, log_R_true, "log R", "Posterior L at real CH detections"),
        (axes[1], np.exp(L_real), R_true, "R", "Posterior R at real CH detections"),
        (axes[2], I_real, I_true, "I", "Posterior infections at real CH detections"),
    ):
        q05, q50, q95 = np.percentile(samples[:, :n_plot], [5, 50, 95], axis=0)
        ax.fill_between(days, q05, q95, alpha=0.3, label="post 5-95%")
        ax.plot(days, q50, label="post median")
        ax.plot(days, truth[:n_plot], color="C1", linewidth=1.8, label="reference")
        ax.set_ylabel(ylabel)
        ax.set_title(f"{title} ({method_label})")
        ax.legend(fontsize=8)
    axes[-1].set_xlabel("latent day")
    fig.tight_layout()
    out_path = out_dir / "plots" / "flow_matching_real_dataset.png"
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    print(f"figure saved to {out_path}")
    return real_metrics


def _sample_summary(samples: np.ndarray) -> dict[str, float]:
    return {
        "mean": float(np.mean(samples)),
        "median": float(np.median(samples)),
        "q05": float(np.quantile(samples, 0.05)),
        "q95": float(np.quantile(samples, 0.95)),
    }


def _simulation_kwargs(args, *, min_T: int | None = None,
                       max_T: int | None = None, seed: int | None = None) -> dict:
    return {
        "min_T": args.min_T if min_T is None else min_T,
        "max_T": args.max_T if max_T is None else max_T,
        "lam0": args.lam0,
        "phi": args.phi,
        "sigma": args.sigma,
        "mean_kind": args.mean_kind,
        "observation": args.observation,
        "gamma": args.gamma,
        "seed": args.seed if seed is None else seed,
        "infer_phi": args.infer_phi,
        "infer_sigma": args.infer_sigma,
        "phi_lo": args.phi_lo,
        "phi_hi": args.phi_hi,
        "sigma_lo": args.sigma_lo,
        "sigma_hi": args.sigma_hi,
        "max_resample": args.max_resample,
    }


def _model_ctor(args) -> dict:
    return {
        "d_model": args.d_model,
        "n_heads": args.n_heads,
        "n_encoder_layers": args.n_encoder_layers,
        "n_vector_layers": args.n_vector_layers,
        "dim_feedforward": args.dim_feedforward,
        "dropout": args.dropout,
        "infer_phi": args.infer_phi,
        "infer_sigma": args.infer_sigma,
        "phi_lo": args.phi_lo,
        "phi_hi": args.phi_hi,
        "sigma_lo": args.sigma_lo,
        "sigma_hi": args.sigma_hi,
        "global_loss_weight": args.global_loss_weight,
    }


def _evaluate_dataset(model, data, args, device, out_dir: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    plot_dir = out_dir / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)
    eval_out = evaluate(
        model, data, n_post=args.n_post_samples, n_steps=args.n_ode_steps,
        device=device, sample_batch=args.sample_batch,
    )
    metrics = summarize_metrics(eval_out, args.n_post_samples, model)
    plot_examples(eval_out, plot_dir / "flow_matching_recovery_examples.png")
    plot_parameter_recovery(eval_out, model, plot_dir)
    return metrics


def run(args):
    device = resolve_device(args.device)
    seed_all(args.seed)
    tag = f"-{args.tag}" if args.tag else ""
    out_dir = make_results_dir(suffix=f"flow-matching-ou-li{tag}")
    print(f"results dir: {out_dir}\ndevice: {device}")
    quality = {}

    if args.from_checkpoint:
        # Eval-only: load a previously trained model and skip simulate+train. The
        # checkpoint carries its own ctor kwargs and persistent standardizer buffers,
        # so the loaded architecture matches the saved weights regardless of --d-model &c.
        ckpt = Path(args.from_checkpoint)
        print(f"eval-only: loading trained checkpoint <- {ckpt}")
        blob = torch.load(ckpt, map_location=device)
        model = LIFlowMatchingPosterior(**blob.get("ctor", {})).to(device)
        model.load_state_dict(blob["state_dict"])
        model.eval()
        # Pull the training data-generation params from the run's config.json (sibling of
        # checkpoints/) so the held-out test set matches the checkpoint's distribution.
        cfg_path = ckpt.parent.parent / "config.json"
        if cfg_path.exists():
            saved = json.loads(cfg_path.read_text())
            for k in ("phi", "sigma", "mean_kind", "lam0", "min_T", "max_T",
                      "observation", "gamma", "seed", "infer_phi", "infer_sigma",
                      "phi_lo", "phi_hi", "sigma_lo", "sigma_hi", "max_resample"):
                if k in saved:
                    setattr(args, k, saved[k])
            print(f"loaded data-gen config from {cfg_path} "
                  f"(phi/sigma/mean_kind/lam0/min_T/max_T/observation/gamma/seed)")
        else:
            print(f"warning: no config.json at {cfg_path}; using CLI data-gen args")
        args.infer_phi = model.infer_phi
        args.infer_sigma = model.infer_sigma
        args.phi_lo, args.phi_hi = model.phi_lo, model.phi_hi
        args.sigma_lo, args.sigma_hi = model.sigma_lo, model.sigma_hi
    else:
        print(f"simulating {args.n_sims} variable-length train trajectories "
              f"(T in [{args.min_T}, {args.max_T}]) ...")
        train_data = simulate_variable_li_set(args.n_sims, **_simulation_kwargs(args))
        quality["training"] = simulation_quality(train_data)
        print(f"training simulation quality: {quality['training']}")

        ctor = _model_ctor(args)
        model = LIFlowMatchingPosterior(**ctor).to(device)
        model = train_model(
            model, train_data, n_epochs=args.n_epochs, lr=args.lr,
            batch_size=args.batch_size, device=device,
        )

        ckpt = out_dir / "checkpoints" / "flow_matching_li.pt"
        torch.save({
            "state_dict": model.state_dict(),
            "method": "li_flow_matching_joint_ar1",
            "ctor": ctor,
        }, ckpt)
        print(f"saved checkpoint -> {ckpt}")

    print(f"simulating {args.n_test} variable-length held-out trajectories ...")
    test_data = simulate_variable_li_set(
        args.n_test, **_simulation_kwargs(args, seed=args.seed + 1),
    )
    quality["held_out_variable_length"] = simulation_quality(test_data)
    print("sampling held-out posteriors ...")
    metrics = _evaluate_dataset(model, test_data, args, device, out_dir)

    if args.n_paired_test:
        paired_dir = out_dir / f"paired_t{args.paired_T}"
        print(f"simulating {args.n_paired_test} paired T={args.paired_T} trajectories ...")
        paired_data = simulate_variable_li_set(
            args.n_paired_test,
            **_simulation_kwargs(
                args, min_T=args.paired_T, max_T=args.paired_T, seed=args.seed + 2,
            ),
        )
        quality[f"paired_t{args.paired_T}"] = simulation_quality(paired_data)
        print(f"sampling paired T={args.paired_T} posteriors ...")
        paired_metrics = _evaluate_dataset(model, paired_data, args, device, paired_dir)
        with (paired_dir / "flow_matching_metrics.json").open("w") as f:
            json.dump(paired_metrics, f, indent=2)
        metrics[f"paired_t{args.paired_T}"] = paired_metrics

    real_metrics = None
    if args.real_data:
        print("sampling posterior at real CH detections ...")
        holder = {}
        D_real, method_label = real_ch_observation(holder)
        real_samples = model.sample_joint(
            D_real.to(device), args.n_post_samples,
            n_steps=args.n_ode_steps, max_batch=args.sample_batch,
        )
        R_true, log_R_true = load_R_true_reference()
        I_true = load_I_true_reference()
        real_metrics = save_real_dataset_outputs(
            out_dir,
            D_real,
            method_label,
            real_samples.L.cpu().numpy(),
            real_samples.I.cpu().numpy(),
            R_true,
            log_R_true,
            I_true,
            phi_real=(real_samples.phi.cpu().numpy() if model.infer_phi else None),
            sigma_real=(real_samples.sigma.cpu().numpy() if model.infer_sigma else None),
        )
        real_metrics["real_lam0"] = holder.get("real_lam0")

    metrics.update({
        "n_sims": args.n_sims,
        "n_test": args.n_test,
        "n_post_samples": args.n_post_samples,
        "min_T": args.min_T,
        "max_T": args.max_T,
        "phi": args.phi,
        "sigma": args.sigma,
        "infer_phi": model.infer_phi,
        "infer_sigma": model.infer_sigma,
        "phi_prior": ({"family": "uniform", "lo": model.phi_lo, "hi": model.phi_hi}
                      if model.infer_phi else None),
        "sigma_prior": ({"family": "log_uniform", "lo": model.sigma_lo,
                          "hi": model.sigma_hi} if model.infer_sigma else None),
        "training_length_distribution": {
            "family": "discrete_uniform", "min_T": args.min_T, "max_T": args.max_T,
        },
        "degenerate_path_selection": {
            "enabled": bool(model.n_global), "max_resample": args.max_resample,
        },
        "simulation_quality": quality,
        "mean_kind": args.mean_kind,
        "n_ode_steps": args.n_ode_steps,
    })
    if real_metrics is not None:
        metrics["posterior_at_real_D"] = real_metrics
    with (out_dir / "flow_matching_metrics.json").open("w") as f:
        json.dump(metrics, f, indent=2)
    dump_config(out_dir, vars(args), extras={"checkpoint": str(ckpt)})

    print(f"\nDone. Artifacts in {out_dir}")
    return out_dir


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--n-sims", type=int, default=20000)
    p.add_argument("--n-test", type=int, default=200)
    p.add_argument("--min-T", type=int, default=60)
    p.add_argument("--max-T", type=int, default=180)
    p.add_argument("--phi", type=float, default=0.95)
    p.add_argument("--sigma", type=float, default=0.08)
    p.add_argument("--infer-phi", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--infer-sigma", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--phi-lo", type=float, default=PHI_PRIOR_LO)
    p.add_argument("--phi-hi", type=float, default=PHI_PRIOR_HI)
    p.add_argument("--sigma-lo", type=float, default=SIGMA_PRIOR_LO)
    p.add_argument("--sigma-hi", type=float, default=SIGMA_PRIOR_HI)
    p.add_argument("--max-resample", type=int, default=20,
                   help="maximum redraws at the same inferred AR(1) parameters when an "
                        "epidemic is extinct or numerically capped")
    p.add_argument("--global-loss-weight", type=float, default=1.0,
                   help="weight on the block-normalized global-token flow loss")
    p.add_argument("--mean-kind", choices=["flat", "smooth"], default="smooth")
    p.add_argument("--lam0", type=float, default=LAM0_SEED_DEFAULT)
    p.add_argument("--observation", choices=["poisson", "negbin"], default="poisson")
    p.add_argument("--gamma", type=float, default=None)
    p.add_argument("--d-model", type=int, default=128)
    p.add_argument("--n-heads", type=int, default=4)
    p.add_argument("--n-encoder-layers", type=int, default=2)
    p.add_argument("--n-vector-layers", type=int, default=3)
    p.add_argument("--dim-feedforward", type=int, default=256)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--n-epochs", type=int, default=50)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--n-post-samples", type=int, default=1000)
    p.add_argument("--sample-batch", type=int, default=128,
                   help="posterior draws integrated per forward pass at eval time; "
                        "caps GPU memory (draws are i.i.d. given D). <=0 = all at once")
    p.add_argument("--n-ode-steps", type=int, default=50)
    p.add_argument("--paired-T", type=int, default=100,
                   help="fixed length used for the optional paired comparison evaluation")
    p.add_argument("--n-paired-test", type=int, default=0,
                   help="number of additional fixed-length test cases; 0 disables it")
    p.add_argument("--device", default="auto")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--tag", default="")
    p.add_argument("--from-checkpoint", default=None,
                   help="path to a trained flow_matching_li.pt; skip training and run only "
                        "the held-out + real-data evaluation. Data-gen params (phi, sigma, "
                        "mean_kind, lam0, min_T, max_T, observation, gamma, seed) are "
                        "auto-loaded from the run's config.json; eval knobs (--n-test, "
                        "--n-post-samples, --n-ode-steps, --sample-batch, --device, "
                        "--real-data) stay CLI-controlled")
    p.add_argument("--real-data", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    if args.observation == "negbin" and args.gamma is None:
        p.error("--gamma is required when --observation negbin")
    if args.min_T < 1 or args.max_T < args.min_T:
        p.error("require 1 <= --min-T <= --max-T")
    if args.paired_T < 1 or args.n_paired_test < 0:
        p.error("require --paired-T >= 1 and --n-paired-test >= 0")
    if not -1.0 < args.phi_lo < args.phi_hi < 1.0:
        p.error("require -1 < --phi-lo < --phi-hi < 1")
    if not 0.0 < args.sigma_lo < args.sigma_hi:
        p.error("require 0 < --sigma-lo < --sigma-hi")
    if args.max_resample < 0:
        p.error("--max-resample must be non-negative")
    if args.global_loss_weight <= 0:
        p.error("--global-loss-weight must be positive")
    if args.d_model % args.n_heads != 0:
        p.error("--d-model must be divisible by --n-heads")
    if args.n_ode_steps < 1:
        p.error("--n-ode-steps must be >= 1")
    if args.sample_batch <= 0:
        args.sample_batch = None  # integrate all posterior draws in one batch
    if args.smoke:
        args.n_sims = min(args.n_sims, 20)
        args.n_test = min(args.n_test, 2)
        args.n_paired_test = min(args.n_paired_test, 2)
        args.n_post_samples = min(args.n_post_samples, 5)
        args.n_epochs = min(args.n_epochs, 1)
        args.n_ode_steps = min(args.n_ode_steps, 5)
        args.batch_size = min(args.batch_size, 8)
    run(args)


if __name__ == "__main__":
    main()
