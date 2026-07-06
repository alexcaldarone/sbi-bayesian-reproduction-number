"""Train a variable-length flow-matching posterior for joint (L, I) smoothing.

The target is ``q(L_0:N, log1p(I_0:N) | D_0:T)`` with ``N = T + K_m - 1``.
Unlike the fixed-length SNPE scripts, this estimator is sequence-native: each
training trajectory can use a different observation length ``T``.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from scipy.stats import kstest
from torch.utils.data import DataLoader, Dataset

from scripts._common import dump_config, make_results_dir, resolve_device, seed_all
from scripts.train_sbi_ou import LAM0_SEED_DEFAULT, real_ch_observation
from sbi_bayesianreproductionnumber.models.sbi import LIFlowMatchingPosterior
from sbi_bayesianreproductionnumber.simulator.constants import K_m, K_w
from sbi_bayesianreproductionnumber.simulator.epidemic import simulate_epidemic
from sbi_bayesianreproductionnumber.simulator.latent_process import prior_mean_curve

LEVELS = (0.5, 0.8, 0.9, 0.95)


@dataclass
class Trajectory:
    L: torch.Tensor
    I: torch.Tensor
    D: torch.Tensor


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
                             seed: int) -> list[Trajectory]:
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        T_i = int(rng.integers(min_T, max_T + 1))
        n_dyn = T_i + K_m - 1
        mu = prior_mean_curve(mean_kind, n_dyn)
        R_e, I_full, D = simulate_epidemic(
            torch.zeros(2),
            lam0,
            T=T_i,
            observation=observation,
            gamma=gamma,
            rng=rng,
            latent="ou",
            latent_params={"phi": phi, "sigma": sigma, "mu": mu},
        )
        L = torch.log(R_e.clamp(min=1e-30)).float()
        I = I_full[K_w:].float()
        out.append(Trajectory(L=L, I=I, D=D.float()))
    return out


def collate_trajectories(batch: list[Trajectory]):
    b = len(batch)
    t_max = max(x.D.numel() for x in batch)
    n_max = max(x.L.numel() for x in batch)
    D = torch.zeros(b, t_max)
    L = torch.zeros(b, n_max)
    I = torch.zeros(b, n_max)
    d_mask = torch.zeros(b, t_max, dtype=torch.bool)
    theta_mask = torch.zeros(b, n_max, dtype=torch.bool)
    for i, item in enumerate(batch):
        t = item.D.numel()
        n = item.L.numel()
        D[i, :t] = item.D
        L[i, :n] = item.L
        I[i, :n] = item.I
        d_mask[i, :t] = True
        theta_mask[i, :n] = True
    return L, I, D, theta_mask, d_mask


def train_model(model, train_data, *, n_epochs, lr, batch_size, device):
    all_L, all_I, _, all_theta_mask, _ = collate_trajectories(train_data)
    model.fit_standardizer(all_L.to(device), all_I.to(device), all_theta_mask.to(device))

    loader = DataLoader(
        TrajectoryDataset(train_data),
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate_trajectories,
    )
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    for ep in range(n_epochs):
        model.train()
        total, seen = 0.0, 0
        for L, I, D, theta_mask, d_mask in loader:
            L = L.to(device)
            I = I.to(device)
            D = D.to(device)
            theta_mask = theta_mask.to(device)
            d_mask = d_mask.to(device)
            loss = model.loss(L, I, D, theta_mask, d_mask)
            opt.zero_grad()
            loss.backward()
            opt.step()
            bs = L.shape[0]
            total += loss.item() * bs
            seen += bs
        print(f"  epoch {ep + 1}/{n_epochs}  train FM loss={total / max(seen, 1):.4f}")
    return model


@torch.no_grad()
def evaluate(model, test_data, *, n_post, n_steps, device):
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
        "examples": [],
    }
    model.eval()
    for idx, item in enumerate(test_data):
        D = item.D.to(device)
        L_s, I_s = model.sample(D, n_post, n_steps=n_steps)
        L_s_np = L_s.cpu().numpy()
        I_s_np = I_s.cpu().numpy()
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


def summarize_metrics(eval_out, n_post: int):
    L_truth = _concat(eval_out["L_truth"])
    I_truth = _concat(eval_out["I_truth"])
    L_median = _concat(eval_out["L_median"])
    I_median = _concat(eval_out["I_median"])
    L_ranks = _concat(eval_out["L_ranks"])
    I_ranks = _concat(eval_out["I_ranks"])
    L_ks_stat, L_ks_p = kstest(L_ranks / n_post, "uniform")
    I_ks_stat, I_ks_p = kstest(I_ranks / n_post, "uniform")
    return {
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


def run(args):
    device = resolve_device(args.device)
    seed_all(args.seed)
    tag = f"-{args.tag}" if args.tag else ""
    out_dir = make_results_dir(suffix=f"flow-matching-ou-li{tag}")
    print(f"results dir: {out_dir}\ndevice: {device}")

    print(f"simulating {args.n_sims} variable-length train trajectories "
          f"(T in [{args.min_T}, {args.max_T}]) ...")
    train_data = simulate_variable_li_set(
        args.n_sims, min_T=args.min_T, max_T=args.max_T, lam0=args.lam0,
        phi=args.phi, sigma=args.sigma, mean_kind=args.mean_kind,
        observation=args.observation, gamma=args.gamma, seed=args.seed,
    )

    model = LIFlowMatchingPosterior(
        d_model=args.d_model,
        n_heads=args.n_heads,
        n_encoder_layers=args.n_encoder_layers,
        n_vector_layers=args.n_vector_layers,
        dim_feedforward=args.dim_feedforward,
        dropout=args.dropout,
    ).to(device)
    model = train_model(
        model, train_data, n_epochs=args.n_epochs, lr=args.lr,
        batch_size=args.batch_size, device=device,
    )

    ckpt = out_dir / "checkpoints" / "flow_matching_li.pt"
    torch.save({
        "state_dict": model.state_dict(),
        "method": "li_flow_matching",
        "ctor": {
            "d_model": args.d_model,
            "n_heads": args.n_heads,
            "n_encoder_layers": args.n_encoder_layers,
            "n_vector_layers": args.n_vector_layers,
            "dim_feedforward": args.dim_feedforward,
            "dropout": args.dropout,
        },
    }, ckpt)
    print(f"saved checkpoint -> {ckpt}")

    print(f"simulating {args.n_test} variable-length held-out trajectories ...")
    test_data = simulate_variable_li_set(
        args.n_test, min_T=args.min_T, max_T=args.max_T, lam0=args.lam0,
        phi=args.phi, sigma=args.sigma, mean_kind=args.mean_kind,
        observation=args.observation, gamma=args.gamma, seed=args.seed + 1,
    )
    print("sampling held-out posteriors ...")
    eval_out = evaluate(
        model, test_data, n_post=args.n_post_samples,
        n_steps=args.n_ode_steps, device=device,
    )
    metrics = summarize_metrics(eval_out, args.n_post_samples)
    metrics.update({
        "n_sims": args.n_sims,
        "n_test": args.n_test,
        "n_post_samples": args.n_post_samples,
        "min_T": args.min_T,
        "max_T": args.max_T,
        "phi": args.phi,
        "sigma": args.sigma,
        "mean_kind": args.mean_kind,
        "n_ode_steps": args.n_ode_steps,
    })
    with (out_dir / "flow_matching_metrics.json").open("w") as f:
        json.dump(metrics, f, indent=2)
    dump_config(out_dir, vars(args), extras={"checkpoint": str(ckpt)})
    plot_examples(eval_out, out_dir / "plots" / "flow_matching_recovery_examples.png")

    if args.real_data:
        holder = {}
        D_real, method_label = real_ch_observation(holder)
        L_real, I_real = model.sample(D_real.to(device), args.n_post_samples,
                                      n_steps=args.n_ode_steps)
        np.savez_compressed(
            out_dir / "posterior_real_D.npz",
            samples_L=L_real.cpu().numpy(),
            samples_I=I_real.cpu().numpy(),
            D_real=D_real.cpu().numpy(),
            method_label=method_label,
        )
        print(f"real-data posterior saved to {out_dir / 'posterior_real_D.npz'}")

    print(f"\nDone. Artifacts in {out_dir}")
    return out_dir


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--n-sims", type=int, default=20000)
    p.add_argument("--n-test", type=int, default=200)
    p.add_argument("--min-T", type=int, default=60)
    p.add_argument("--max-T", type=int, default=140)
    p.add_argument("--phi", type=float, default=0.95)
    p.add_argument("--sigma", type=float, default=0.08)
    p.add_argument("--mean-kind", choices=["flat", "smooth"], default="flat")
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
    p.add_argument("--n-ode-steps", type=int, default=50)
    p.add_argument("--device", default="auto")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--tag", default="")
    p.add_argument("--real-data", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    if args.observation == "negbin" and args.gamma is None:
        p.error("--gamma is required when --observation negbin")
    if args.min_T < 1 or args.max_T < args.min_T:
        p.error("require 1 <= --min-T <= --max-T")
    if args.d_model % args.n_heads != 0:
        p.error("--d-model must be divisible by --n-heads")
    if args.n_ode_steps < 1:
        p.error("--n-ode-steps must be >= 1")
    if args.smoke:
        args.n_sims = min(args.n_sims, 20)
        args.n_test = min(args.n_test, 2)
        args.n_post_samples = min(args.n_post_samples, 5)
        args.n_epochs = min(args.n_epochs, 1)
        args.n_ode_steps = min(args.n_ode_steps, 5)
        args.batch_size = min(args.batch_size, 8)
    run(args)


if __name__ == "__main__":
    main()
