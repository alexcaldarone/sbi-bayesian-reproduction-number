"""End-to-end amortized smoothing over the joint (L, I) trajectory.

This mirrors ``scripts.train_sbi_ou_li`` but replaces the flat sbi SNPE posterior
with a structured neural posterior estimator:

    q_phi(L_0:N, log1p(I_0:N) | D_0:T)

The model is trained by simulation-based maximum likelihood on OU-prior
``(L, I, D)`` triples, using a full-window transformer detection encoder and
autoregressive mixture-density trajectory heads.
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
import torch
from scipy.stats import kstest
from tqdm import tqdm

from scripts._common import dump_config, make_results_dir, resolve_device, seed_all
from scripts.train_sbi_ou import (
    LAM0_SEED_DEFAULT,
    load_R_true_reference,
    per_time_coverage,
    plot_extra,
    plot_main,
    plot_test_grid,
    real_ch_observation,
    save_csvs,
)
from scripts.train_sbi_ou_li import (
    load_I_true_reference,
    plot_i_block,
    simulate_li_training_set,
)
from sbi_bayesianreproductionnumber.models.sbi import TransformerLISmootherFlow
from sbi_bayesianreproductionnumber.simulator.constants import N_DYN, T
from sbi_bayesianreproductionnumber.simulator.latent_process import prior_mean_curve
from sbi_bayesianreproductionnumber.training.custom_loops import train_flow


def sample_blocks(model, D_test, L_test, I_test, n_post, device):
    """Sample per-test posteriors and compute SBC ranks for L and I."""
    n_test = D_test.shape[0]
    L_s = np.empty((n_test, n_post, N_DYN), dtype=np.float32)
    I_s = np.empty((n_test, n_post, N_DYN), dtype=np.float32)
    L_ranks = np.empty((n_test, N_DYN), dtype=np.int64)
    I_ranks = np.empty((n_test, N_DYN), dtype=np.int64)
    model.eval()
    with torch.no_grad():
        for i in tqdm(range(n_test), desc="SBC"):
            x_obs = D_test[i].to(device)
            ls_t, is_t = model.sample(n_post, x_obs)
            ls = ls_t.cpu().numpy()
            is_ = is_t.cpu().numpy()
            L_s[i], I_s[i] = ls, is_
            L_ranks[i] = (ls < L_test[i][None, :]).sum(axis=0)
            I_ranks[i] = (is_ < I_test[i][None, :]).sum(axis=0)
    return L_s, I_s, L_ranks, I_ranks


def build_model(args):
    ctor = {
        "d_model": args.d_model,
        "n_heads": args.n_heads,
        "n_encoder_layers": args.n_encoder_layers,
        "n_cross_layers": args.n_cross_layers,
        "dim_feedforward": args.dim_feedforward,
        "dropout": args.dropout,
        "use_delay_bias": args.use_delay_bias,
        "gru_hidden": args.gru_hidden,
        "use_latent_self_attention": args.use_latent_self_attention,
        "num_mixture_components": args.num_mixture_components,
        "decoder_layers": args.decoder_layers,
    }
    return TransformerLISmootherFlow(**ctor), ctor


def run(args):
    device = resolve_device(args.device)
    seed_all(args.seed)
    tag = f"-{args.tag}" if args.tag else ""
    out_dir = make_results_dir(suffix=f"amortized-smoother-ou-li-{args.mean_kind}{tag}")
    print(f"results dir: {out_dir}\ndevice: {device}")

    mu = prior_mean_curve(args.mean_kind, N_DYN)
    print(f"simulating {args.n_sims} (L, I, D) triples from OU prior "
          f"(phi={args.phi}, sigma={args.sigma}, mean={args.mean_kind}) ...")
    L, I, D = simulate_li_training_set(
        args.n_sims, args.lam0, args.phi, args.sigma, mu,
        args.observation, args.gamma, args.seed,
    )

    model, ctor = build_model(args)
    model = model.to(device)
    print("training amortized LI smoother "
          f"(d_model={args.d_model}, mixtures={args.num_mixture_components}) ...")
    model = train_flow(
        model,
        (L, I),
        D,
        n_epochs=args.n_epochs,
        lr=args.lr,
        batch=args.batch_size,
        device=device,
    )

    ckpt = out_dir / "checkpoints" / "amortized_li_smoother.pt"
    torch.save({"state_dict": model.state_dict(),
                "method": "li_transformer_smoother",
                "ctor": ctor}, ckpt)
    print(f"saved checkpoint -> {ckpt}")

    n_post = args.n_post_samples
    print(f"simulating {args.n_test} held-out (L, I, D) test triples ...")
    L_test_t, I_test_t, D_test = simulate_li_training_set(
        args.n_test, args.lam0, args.phi, args.sigma, mu,
        args.observation, args.gamma, args.seed + 1,
    )
    L_test, I_test = L_test_t.numpy(), I_test_t.numpy()

    print("sampling per-test posteriors and computing SBC ranks (L and I) ...")
    L_s, I_s, L_ranks, I_ranks = sample_blocks(
        model, D_test, L_test, I_test, n_post, device)

    L_cov = per_time_coverage(L_test, L_s)
    I_cov = per_time_coverage(I_test, I_s)
    L_ks_stat, L_ks_p = kstest(L_ranks.reshape(-1) / n_post, "uniform")
    I_ks_stat, I_ks_p = kstest(I_ranks.reshape(-1) / n_post, "uniform")
    print(f"KS(L ranks vs uniform): stat={L_ks_stat:.4f}  p={L_ks_p:.3g}")
    print(f"KS(I ranks vs uniform): stat={I_ks_stat:.4f}  p={I_ks_p:.3g}")

    R_true_full, log_R_true_full = load_R_true_reference()
    I_true_full = load_I_true_reference()
    n_ref = int(np.sum(~np.isnan(log_R_true_full))) or None

    real_L = real_I = real_q = None
    method_label = "n/a"
    extras = {}
    if args.real_data:
        print("sampling posterior at real CH detections ...")
        holder = {}
        D_real, method_label = real_ch_observation(holder)
        extras["real_lam0"] = holder.get("real_lam0")
        extras["real_smoothing"] = method_label
        x_real = D_real.to(device)
        real_L_t, real_I_t = model.sample(n_post, x_real)
        real_L = real_L_t.cpu().numpy()
        real_I = real_I_t.cpu().numpy()
        real_q = np.percentile(real_L, [10, 50, 90], axis=0)

    def _cov_summary(cov):
        return {f"{lvl:.2f}": float(cov[lvl].mean()) for lvl in (0.5, 0.8, 0.9, 0.95)}

    metrics = {
        "n_sims": args.n_sims,
        "n_test": args.n_test,
        "n_post_samples": n_post,
        "phi": args.phi,
        "sigma": args.sigma,
        "mean_kind": args.mean_kind,
        "n_dyn": N_DYN,
        "T": T,
        "target": "[L, log1p(I)]",
        "target_dim": 2 * N_DYN,
        "method": "li_transformer_smoother",
        "architecture": ctor,
        "training": {
            "n_epochs": args.n_epochs,
            "lr": args.lr,
            "batch_size": args.batch_size,
        },
        "L": {
            "ks_statistic_ranks_vs_uniform": float(L_ks_stat),
            "ks_pvalue_ranks_vs_uniform": float(L_ks_p),
            "mean_coverage_per_level": _cov_summary(L_cov),
            "per_time_coverage": {f"{lvl:.2f}": L_cov[lvl].tolist()
                                  for lvl in (0.5, 0.8, 0.9, 0.95)},
        },
        "I": {
            "ks_statistic_ranks_vs_uniform": float(I_ks_stat),
            "ks_pvalue_ranks_vs_uniform": float(I_ks_p),
            "mean_coverage_per_level": _cov_summary(I_cov),
            "per_time_coverage": {f"{lvl:.2f}": I_cov[lvl].tolist()
                                  for lvl in (0.5, 0.8, 0.9, 0.95)},
        },
    }
    metrics_path = out_dir / "sbc_ou_li_metrics.json"
    with metrics_path.open("w") as f:
        json.dump(metrics, f, indent=2)
    print(f"metrics saved to {metrics_path}")

    save_meta = {
        "n_sims": args.n_sims,
        "n_test": args.n_test,
        "n_post_samples": n_post,
        "phi": args.phi,
        "sigma": args.sigma,
        "mean_kind": args.mean_kind,
        "n_dyn": N_DYN,
        "method": "li_transformer_smoother",
    }
    save_csvs(out_dir, real_L, L_s, L_test, L_ranks, L_cov, N_DYN,
              L_ks_stat, L_ks_p, save_meta)
    pd.DataFrame({
        "day": np.arange(N_DYN),
        "cov_50": I_cov[0.5],
        "cov_80": I_cov[0.8],
        "cov_90": I_cov[0.9],
        "cov_95": I_cov[0.95],
    }).to_csv(out_dir / "coverage_per_time_I.csv", index=False)
    np.savez_compressed(
        out_dir / "posterior_test_raw_I.npz",
        samples_I=I_s,
        I_test=I_test,
    )

    extras.update({"L_ks_pvalue": float(L_ks_p), "I_ks_pvalue": float(I_ks_p)})
    dump_config(out_dir, vars(args), extras=extras)

    try:
        plot_main(L_ranks, L_cov, L_s, L_test, N_DYN, n_post, L_ks_p,
                  real_q, log_R_true_full, method_label,
                  out_dir / "plots" / "sbc_ou_L.png",
                  crop_real_to=n_ref)
        plot_extra(real_L, L_s, log_R_true_full, R_true_full, L_test,
                   L_cov, N_DYN, method_label,
                   out_dir / "plots" / "sbc_ou_L_extra.png")
        plot_test_grid(L_test, L_s, N_DYN, args.n_test_shown,
                       out_dir / "plots" / "sbc_ou_L_test_grid.png")
        plot_i_block(I_ranks, I_cov, I_s, I_test, real_I, N_DYN, n_post, I_ks_p,
                     out_dir / "plots" / "sbc_ou_I.png",
                     i_true_full=I_true_full, crop_real_to=n_ref)
    except Exception as exc:  # noqa: BLE001 - keep expensive run artifacts.
        import traceback
        print(f"WARNING: plotting failed ({exc!r}); posterior and metrics were saved.")
        traceback.print_exc()

    print(f"\nDone. Artifacts in {out_dir}")
    return out_dir


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--n-sims", type=int, default=20000)
    p.add_argument("--phi", type=float, default=0.95)
    p.add_argument("--sigma", type=float, default=0.08)
    p.add_argument("--mean-kind", choices=["flat", "smooth"], default="flat")
    p.add_argument("--observation", choices=["poisson", "negbin"], default="poisson")
    p.add_argument("--gamma", type=float, default=None)
    p.add_argument("--lam0", type=float, default=LAM0_SEED_DEFAULT)
    p.add_argument("--d-model", type=int, default=128)
    p.add_argument("--n-heads", type=int, default=4)
    p.add_argument("--n-encoder-layers", type=int, default=1)
    p.add_argument("--n-cross-layers", type=int, default=1)
    p.add_argument("--dim-feedforward", type=int, default=256)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--use-delay-bias", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--gru-hidden", type=int, default=128)
    p.add_argument("--decoder-layers", type=int, default=1)
    p.add_argument("--use-latent-self-attention", action=argparse.BooleanOptionalAction,
                   default=False)
    p.add_argument("--num-mixture-components", type=int, default=5)
    p.add_argument("--n-epochs", type=int, default=30)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--n-test", type=int, default=200)
    p.add_argument("--n-test-shown", type=int, default=9)
    p.add_argument("--n-post-samples", type=int, default=1000)
    p.add_argument("--device", default="auto")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--tag", default="")
    p.add_argument("--real-data", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    if args.observation == "negbin" and args.gamma is None:
        p.error("--gamma is required when --observation negbin")
    if args.num_mixture_components < 1:
        p.error("--num-mixture-components must be >= 1")
    if args.decoder_layers < 1:
        p.error("--decoder-layers must be >= 1")
    if args.smoke:
        args.n_sims = min(args.n_sims, 400)
        args.batch_size = min(args.batch_size, 50)
        args.n_post_samples = min(args.n_post_samples, 200)
        args.n_test = min(args.n_test, 16)
        args.n_test_shown = min(args.n_test_shown, 4)
    run(args)


if __name__ == "__main__":
    main()
