"""Simulation study for the joint (L, I) flow — SBC + coverage for R AND infections.

Mirrors scripts/sbc_real_r_L_embedded.py, but targets the W1 implementation that jointly
recovers the latent log-R path L and the latent infection trajectory I
(`LIFlow`). Ground-truth (L, I, D) triples are simulated with the stationary
AR(1)/OU latent (non-degenerate infections), the flow is trained, then we run SBC ranks +
per-time coverage for both L and I on held-out simulations.

Headline output: `sbc_LI_I_posterior_over_seeds.png` — the I posterior (median + credible
band vs the true I) for several independent ground-truth epidemics (one panel per seed).

Run as a module (so `from scripts._common ...` resolves):
    .venv/bin/python -m scripts.sbc_LI_embedded [--n-train ... --device cuda ...]
"""

import argparse
import datetime
import json

import numpy as np
import pandas as pd
import torch
from scipy.stats import kstest

from scripts._common import REPO_ROOT, make_results_dir, resolve_device, seed_all

from sbi_bayesianreproductionnumber.evaluation.metrics import (
    per_time_coverage,
    trajectory_summary,
)
from sbi_bayesianreproductionnumber.models.sbi import LIFlow
from sbi_bayesianreproductionnumber.simulator.constants import K_m, K_w, N_DYN, T
from sbi_bayesianreproductionnumber.simulator.latent_process import prior_mean_curve
from sbi_bayesianreproductionnumber.training.custom_loops import train_flow
from sbi_bayesianreproductionnumber.training.simulate_dataset import simulate_L_I_D_batch

# Defaults (all overridable on the CLI).
N_TRAIN = 10_000
N_TEST = 200
N_POST_SAMPLES = 1000
N_TEST_SHOWN = 9            # grid in the I-recovery test plot
SEED = 17
PHI = 0.9                  # OU persistence
SIGMA = 0.01               # OU innovation sd
MEAN_KIND = "smooth"       # OU prior-mean curve: "flat" | "smooth"
LAM0 = 150.0               # seeding mean (keep >~50 to avoid stochastic extinction)
LSTM_HIDDEN = 128
GRU_HIDDEN = 128
N_EPOCHS = 20
LR = 1e-3
BATCH = 12
DEVICE = "cpu"
SEED_GRID = "0,1,2,3,4,5,6,7,8"
LEVELS = (0.5, 0.8, 0.9, 0.95)


def parse_args():
    p = argparse.ArgumentParser(description="SBC for joint (L, I) recovery (OU simulator).")
    p.add_argument("--n-train", type=int, default=N_TRAIN)
    p.add_argument("--n-test", type=int, default=N_TEST)
    p.add_argument("--n-post-samples", type=int, default=N_POST_SAMPLES)
    p.add_argument("--n-test-shown", type=int, default=N_TEST_SHOWN)
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--phi", type=float, default=PHI)
    p.add_argument("--sigma", type=float, default=SIGMA)
    p.add_argument("--mean-kind", default=MEAN_KIND, choices=["flat", "smooth"])
    p.add_argument("--lam0", type=float, default=LAM0)
    p.add_argument("--lstm-hidden", type=int, default=LSTM_HIDDEN)
    p.add_argument("--gru-hidden", type=int, default=GRU_HIDDEN)
    p.add_argument("--model", default="li_flow",
                   choices=["li_flow", "li_transformer_flow"],
                   help="(L,I) flow architecture")
    p.add_argument("--d-model", type=int, default=128)
    p.add_argument("--n-heads", type=int, default=4)
    p.add_argument("--n-encoder-layers", type=int, default=3)
    p.add_argument("--n-cross-layers", type=int, default=2)
    p.add_argument("--dim-feedforward", type=int, default=256)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--no-delay-bias", action="store_true",
                   help="disable detection-delay bias in transformer cross-attention")
    p.add_argument("--n-epochs", type=int, default=N_EPOCHS)
    p.add_argument("--lr", type=float, default=LR)
    p.add_argument("--batch", type=int, default=BATCH)
    p.add_argument("--device", default=DEVICE)
    p.add_argument("--seed-grid", default=SEED_GRID,
                   help="comma-separated seeds for the I-posterior-over-seeds plot")
    p.add_argument("--no-real-data", action="store_true",
                   help="skip the posterior-at-real-CH-D panel")
    p.add_argument("--tag", default="")
    return p.parse_args()


def build_model(args, device):
    if args.model == "li_flow":
        ctor = {"lstm_hidden": args.lstm_hidden, "gru_hidden": args.gru_hidden}
    elif args.model == "li_transformer_flow":
        ctor = {
            "d_model": args.d_model,
            "n_heads": args.n_heads,
            "n_encoder_layers": args.n_encoder_layers,
            "n_cross_layers": args.n_cross_layers,
            "dim_feedforward": args.dim_feedforward,
            "dropout": args.dropout,
            "use_delay_bias": not args.no_delay_bias,
            "gru_hidden": args.gru_hidden,
<<<<<<< HEAD
            "use_latent_self_attention": args.use_latent_self_attention,
=======
>>>>>>> d4047ac9933fe5c287df3e8dd9117b6b757146d9
        }
    else:
        raise ValueError(args.model)
    return build_li_flow(args.model, ctor).to(device), ctor


def sample_LID_batch(n, seed, *, lam0, phi, sigma, mean_kind):
    """Draw n (L, I, D) triples from the OU latent simulator. Returns numpy float32."""
    mu = prior_mean_curve(mean_kind, N_DYN)
    theta = torch.zeros(n, 2)  # unused under the OU latent
    L, I, D = simulate_L_I_D_batch(
        theta, lam0, seed=seed, log_every=0,
        latent="ou", latent_params={"phi": phi, "sigma": sigma, "mu": mu},
    )
    return (L.numpy().astype(np.float32),
            I.numpy().astype(np.float32),
            D.numpy().astype(np.float32))


@torch.no_grad()
def sample_posteriors(model, D_test, n_post, device):
    """Per-test joint posteriors. Returns (sL, sI) each (N_TEST, n_post, N_DYN)."""
    n_test = D_test.shape[0]
    sL = np.empty((n_test, n_post, N_DYN), dtype=np.float32)
    sI = np.empty((n_test, n_post, N_DYN), dtype=np.float32)
    model.eval()
    for i in range(n_test):
        x = torch.from_numpy(D_test[i]).to(device)
        L_s, I_s = model.sample(n_post, x)
        sL[i] = L_s.cpu().numpy()
        sI[i] = I_s.cpu().numpy()
    return sL, sI


def sbc_ranks(samples_3d, truth):
    """Rank of each true value among posterior samples. (N, S, n_t), (N, n_t) -> (N, n_t)."""
    ranks = np.empty(truth.shape, dtype=np.int64)
    for i in range(truth.shape[0]):
        ranks[i] = (samples_3d[i] < truth[i][None, :]).sum(axis=0)
    return ranks


# --------------------------------------------------------------------------- plots


def _rank_hist(ax, ranks, n_post, label):
    agg = ranks.reshape(-1)
    n_bins = 40
    ax.hist(agg, bins=n_bins, color="C0", alpha=0.8, edgecolor="white")
    expected = len(agg) / n_bins
    ax.axhline(expected, color="C1", linestyle="--", label=f"uniform = {expected:.0f}")
    ks_stat, ks_p = kstest(agg / n_post, "uniform")
    ax.set_xlabel(f"rank of true {label}[t] among {n_post} samples (aggregated)")
    ax.set_ylabel("count")
    ax.set_title(f"SBC rank histogram — {label}\nKS p vs uniform = {ks_p:.3g}")
    ax.legend(fontsize=8)
    return float(ks_stat), float(ks_p)


def _coverage_panel(ax, cov, label):
    days = np.arange(N_DYN)
    for lev, c in zip(LEVELS, ("C0", "C2", "C1", "C3")):
        ax.plot(days, cov[lev], color=c, label=f"nominal {lev:.2f}")
        ax.axhline(lev, color=c, linestyle=":", linewidth=0.7)
    ax.set_ylim(0, 1)
    ax.set_xlabel("day")
    ax.set_ylabel("empirical coverage")
    ax.set_title(f"Per-time coverage — {label}")
    ax.legend(fontsize=8, loc="lower right")


def _recovery_panel(ax, samples, truth, label, ylabel):
    days = np.arange(N_DYN)
    q10, q50, q90 = np.percentile(samples, [10, 50, 90], axis=0)
    ax.fill_between(days, q10, q90, color="C0", alpha=0.3, label="post 10-90%")
    ax.plot(days, q50, color="C0", label="post median")
    ax.plot(days, truth, color="C1", linewidth=2, label=f"true {label}")
    ax.set_xlabel("day")
    ax.set_ylabel(ylabel)
    ax.set_title(f"Held-out {label} recovery")
    ax.legend(fontsize=8)


def plot_main(results_dir, ranks_L, ranks_I, cov_L, cov_I, sL, sI, L_test, I_test, n_post):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(3, 2, figsize=(14, 14))
    ks = {}
    ks["L"] = _rank_hist(axes[0, 0], ranks_L, n_post, "L")
    ks["I"] = _rank_hist(axes[0, 1], ranks_I, n_post, "I")
    _coverage_panel(axes[1, 0], cov_L, "L = log R")
    _coverage_panel(axes[1, 1], cov_I, "I")
    idx = sL.shape[0] // 2
    _recovery_panel(axes[2, 0], sL[idx], L_test[idx], "L", "L = log R")
    _recovery_panel(axes[2, 1], sI[idx], I_test[idx], "I", "infections I")
    fig.tight_layout()
    path = results_dir / "sbc_LI_embedded.png"
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print(f"figure saved to {path}")
    return ks


def plot_I_posterior_over_seeds(model, seeds, n_post, device, results_dir, *,
                                lam0, phi, sigma, mean_kind):
    """The headline plot: I posterior vs true I for several independent epidemics."""
    import matplotlib.pyplot as plt
    n = len(seeds)
    side = int(np.ceil(np.sqrt(n)))
    fig, axes = plt.subplots(side, side, figsize=(4.5 * side, 3.2 * side), squeeze=False)
    days = np.arange(N_DYN)
    for k, sd in enumerate(seeds):
        _, I1, D1 = sample_LID_batch(1, sd, lam0=lam0, phi=phi, sigma=sigma,
                                     mean_kind=mean_kind)
        _, sI = sample_posteriors(model, D1, n_post, device)   # (1, S, N_DYN)
        i10, i50, i90 = np.percentile(sI[0], [10, 50, 90], axis=0)
        q05 = np.quantile(sI[0], 0.05, axis=0)
        q95 = np.quantile(sI[0], 0.95, axis=0)
        cov90 = float(((q05 <= I1[0]) & (I1[0] <= q95)).mean())
        ax = axes[k // side, k % side]
        ax.fill_between(days, i10, i90, color="C0", alpha=0.3, label="post 10-90%")
        ax.plot(days, i50, color="C0", label="post median")
        ax.plot(days, I1[0], color="C1", linewidth=1.8, label="true I")
        ax.set_title(f"seed={sd}  cov@90%={cov90:.2f}", fontsize=10)
        ax.set_xlabel("day")
        ax.set_ylabel("infections I")
        if k == 0:
            ax.legend(fontsize=8)
    for k in range(n, side * side):
        axes[k // side, k % side].axis("off")
    fig.tight_layout()
    path = results_dir / "sbc_LI_I_posterior_over_seeds.png"
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print(f"figure saved to {path}")


def plot_test_grid(results_dir, sI, I_test, n_show):
    """I recovery over several held-out test cases (mirror of the existing L grid)."""
    import matplotlib.pyplot as plt
    n_show = min(n_show, sI.shape[0])
    side = int(np.ceil(np.sqrt(n_show)))
    indices = np.linspace(0, sI.shape[0] - 1, n_show, dtype=int)
    days = np.arange(N_DYN)
    q05 = np.quantile(sI, 0.05, axis=1)
    q95 = np.quantile(sI, 0.95, axis=1)
    per_cov_90 = ((q05 <= I_test) & (I_test <= q95)).mean(axis=1)
    fig, axes = plt.subplots(side, side, figsize=(4.5 * side, 3.2 * side), squeeze=False)
    for k, idx in enumerate(indices):
        ax = axes[k // side, k % side]
        i10, i50, i90 = np.percentile(sI[idx], [10, 50, 90], axis=0)
        ax.fill_between(days, i10, i90, color="C0", alpha=0.3, label="post 10-90%")
        ax.plot(days, i50, color="C0", label="post median")
        ax.plot(days, I_test[idx], color="C1", linewidth=1.8, label="true I")
        ax.set_xlabel("day")
        ax.set_ylabel("infections I")
        ax.set_title(f"test_idx={int(idx)}  cov@90%={per_cov_90[idx]:.2f}", fontsize=10)
        if k == 0:
            ax.legend(fontsize=8)
    for k in range(n_show, side * side):
        axes[k // side, k % side].axis("off")
    fig.tight_layout()
    path = results_dir / "sbc_LI_test_grid.png"
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print(f"figure saved to {path}")


def load_ch_truth(r_true_path=None, i_true_path=None, *, k_w=K_w):
    """Load CH true R and dynamic I, aligned to the model's I_dyn target."""
    r_true_path = r_true_path or REPO_ROOT / "data" / "raw" / "R_true_cache.json"
    i_true_path = i_true_path or REPO_ROOT / "data" / "raw" / "I_true_poisson.csv"

    with open(r_true_path) as f:
        r_cache = json.load(f)
    R_true = np.asarray(r_cache["R.true"], dtype=np.float32)

    i_df = pd.read_csv(i_true_path)
    if "I" not in i_df:
        raise ValueError(f"{i_true_path} must contain an 'I' column")
    I_full = i_df["I"].to_numpy(dtype=np.float32)
    I_true = I_full[k_w:]

    if len(I_true) != len(R_true):
        raise ValueError(
            "CH truth length mismatch after dropping seed infections: "
            f"len(R.true)={len(R_true)} but len(I_true)-K_w={len(I_true)} "
            f"(raw I length={len(I_full)}, K_w={k_w})"
        )
    return R_true, I_true


def real_ch_summary_frame(R_samples, I_samples, R_true, I_true):
    """Posterior summary cropped to the CH truth window."""
    n_ref = len(R_true)
    if len(I_true) != n_ref:
        raise ValueError(f"R_true and I_true lengths differ: {n_ref} vs {len(I_true)}")
    if R_samples.shape[1] < n_ref or I_samples.shape[1] < n_ref:
        raise ValueError(
            "posterior samples are shorter than CH truth: "
            f"R_samples={R_samples.shape}, I_samples={I_samples.shape}, n_ref={n_ref}"
        )

    R_ref = R_samples[:, :n_ref]
    I_ref = I_samples[:, :n_ref]
    r10, r50, r90 = np.percentile(R_ref, [10, 50, 90], axis=0)
    i10, i50, i90 = np.percentile(I_ref, [10, 50, 90], axis=0)
    return pd.DataFrame({
        "day": np.arange(n_ref),
        "R_q10": r10,
        "R_q50": r50,
        "R_q90": r90,
        "R_true": R_true,
        "I_q10": i10,
        "I_q50": i50,
        "I_q90": i90,
        "I_true": I_true,
    })


def plot_real_data(model, n_post, device, results_dir):
    """Posterior over R and I at the smoothed real CH-window D, cropped to CH truth."""
    import matplotlib.pyplot as plt
    from sbi_bayesianreproductionnumber.simulator.data import load_ch_window, stl_smooth

    ch_raw = load_ch_window(
        REPO_ROOT / "data" / "raw" / "COVID19Cases_geoRegion_July14.csv",
        window_start=datetime.date(2020, 8, 31), T=T,
    )
    real_D_t, method_label = stl_smooth(ch_raw)
    real_D = real_D_t.numpy().astype(np.float32)[None, :]   # (1, T)
    sL, sI = sample_posteriors(model, real_D, n_post, device)
    with open(REPO_ROOT / "data" / "raw" / "R_true_cache.json") as f:
        R_true = np.asarray(json.load(f)["R.true"], dtype=float)
    R_post = np.exp(sL[0])
    R_q05, R_q50, R_q95 = np.quantile(R_post, [0.05, 0.5, 0.95], axis=0)
    n_ref = min(len(R_true), R_q50.shape[0])
    R_err = R_q50[:n_ref] - R_true[:n_ref]
    compare = {
        "n_ref": int(n_ref),
        "rmse_R_vs_R_true": float(np.sqrt(np.mean(R_err ** 2))),
        "bias_R_vs_R_true": float(np.mean(R_err)),
        "coverage90_R_true": float(np.mean(
            (R_q05[:n_ref] <= R_true[:n_ref]) & (R_true[:n_ref] <= R_q95[:n_ref])
        )),
    }
    pd.DataFrame({
        "day": np.arange(n_ref),
        "R_true": R_true[:n_ref],
        "R_q05": R_q05[:n_ref],
        "R_q50": R_q50[:n_ref],
        "R_q95": R_q95[:n_ref],
    }).to_csv(results_dir / "real_CH_R_vs_R_true.csv", index=False)
    days = np.arange(N_DYN)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].fill_between(days, R_q05, R_q95, color="C0", alpha=0.3,
                         label="post 5-95%")
    axes[0].plot(days, R_q50, color="C0", label="post median")
    axes[0].plot(np.arange(n_ref), R_true[:n_ref], color="C1", linewidth=2,
                 label="R_true reference")
    axes[0].axhline(1.0, color="black", lw=0.8, ls="--")
    axes[0].set_xlabel("day")
    axes[0].set_ylabel("R")
    axes[0].set_title(f"Posterior over R at real D (CH {method_label})")
    axes[0].legend(fontsize=8)

    i_q10, i_q50, i_q90 = np.percentile(sI[0], [10, 50, 90], axis=0)
    axes[1].fill_between(days, i_q10, i_q90, color="C0", alpha=0.3,
                         label="post 10-90%")
    axes[1].plot(days, i_q50, color="C0", label="post median")
    R_true, I_true = load_ch_truth()
    summary = real_ch_summary_frame(np.exp(sL[0]), sI[0], R_true, I_true)
    summary_path = results_dir / "real_ch_posterior_summary.csv"
    summary.to_csv(summary_path, index=False)
    print(f"real-CH posterior summary saved to {summary_path}")

    days = summary["day"].to_numpy()
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].fill_between(days, summary["R_q10"], summary["R_q90"],
                         color="C0", alpha=0.3, label="post 10-90%")
    axes[0].plot(days, summary["R_q50"], color="C0", label="post median")
    axes[0].plot(days, summary["R_true"], color="C1", linewidth=2, label="true R")
    axes[0].axhline(1.0, color="black", lw=0.8, ls="--")
    axes[0].set_xlabel("day")
    axes[0].set_ylabel(r"$R_e(t)$")
    axes[0].set_title(f"Posterior over R at real D (CH {method_label})")
    axes[0].legend(fontsize=8)

    axes[1].fill_between(days, summary["I_q10"], summary["I_q90"],
                         color="C0", alpha=0.3, label="post 10-90%")
    axes[1].plot(days, summary["I_q50"], color="C0", label="post median")
    axes[1].plot(days, summary["I_true"], color="C1", linewidth=2, label="true I")
    axes[1].set_xlabel("day")
    axes[1].set_ylabel("infections I")
    axes[1].set_title(f"Posterior over I at real D (CH {method_label})")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    path = results_dir / "sbc_LI_real_d.png"
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print(f"figure saved to {path}")
    with (results_dir / "real_CH_R_true_metrics.json").open("w") as f:
        json.dump(compare, f, indent=2)
    print(f"R_true comparison: {compare}")
    return compare


def save_outputs(results_dir, ks, cov_L, cov_I, sL, sI, L_test, I_test, args, device):
    days = np.arange(N_DYN)

    def _per_time_df(cov):
        return pd.DataFrame({"day": days, **{f"cov_{int(l * 100)}": cov[l] for l in LEVELS}})

    _per_time_df(cov_L).to_csv(results_dir / "coverage_per_time_L.csv", index=False)
    _per_time_df(cov_I).to_csv(results_dir / "coverage_per_time_I.csv", index=False)

    def _summary_df(samples, truth):
        n_test = truth.shape[0]
        q10 = np.quantile(samples, 0.05, axis=1)
        q50 = np.quantile(samples, 0.50, axis=1)
        q90 = np.quantile(samples, 0.95, axis=1)
        return pd.DataFrame({
            "test_idx": np.repeat(np.arange(n_test), N_DYN),
            "day": np.tile(days, n_test),
            "true": truth.reshape(-1),
            "q05": q10.reshape(-1),
            "q50": q50.reshape(-1),
            "q95": q90.reshape(-1),
        })

    _summary_df(sL, L_test).to_csv(results_dir / "posterior_test_summary_L.csv", index=False)
    _summary_df(sI, I_test).to_csv(results_dir / "posterior_test_summary_I.csv", index=False)
    np.savez_compressed(results_dir / "posterior_test_raw.npz",
                        samples_L=sL, samples_I=sI, L_test=L_test, I_test=I_test)

    metrics = {
        "config": {
            "n_train": args.n_train, "n_test": args.n_test,
            "n_post_samples": args.n_post_samples, "seed": args.seed,
            "latent": "ou", "phi": args.phi, "sigma": args.sigma,
            "mean_kind": args.mean_kind, "lam0": args.lam0, "model": args.model,
            "lstm_hidden": args.lstm_hidden, "gru_hidden": args.gru_hidden,
            "d_model": getattr(args, "d_model", None),
            "n_heads": getattr(args, "n_heads", None),
            "n_encoder_layers": getattr(args, "n_encoder_layers", None),
            "n_cross_layers": getattr(args, "n_cross_layers", None),
            "dim_feedforward": getattr(args, "dim_feedforward", None),
            "dropout": getattr(args, "dropout", None),
            "use_delay_bias": not getattr(args, "no_delay_bias", False),
<<<<<<< HEAD
            "use_latent_self_attention": getattr(args, "use_latent_self_attention", False),
=======
>>>>>>> d4047ac9933fe5c287df3e8dd9117b6b757146d9
            "n_epochs": args.n_epochs, "lr": args.lr, "batch": args.batch,
            "device": device, "n_dyn": N_DYN, "T": T,
        },
        "ks": {"L": {"stat": ks["L"][0], "pvalue": ks["L"][1]},
               "I": {"stat": ks["I"][0], "pvalue": ks["I"][1]}},
        "mean_coverage_L": {f"{l:.2f}": float(cov_L[l].mean()) for l in LEVELS},
        "mean_coverage_I": {f"{l:.2f}": float(cov_I[l].mean()) for l in LEVELS},
        "L": trajectory_summary(L_test, sL),
        "I": trajectory_summary(I_test, sI),
        "L_nowcast_window_last_K_m": trajectory_summary(L_test[:, -K_m:], sL[:, :, -K_m:]),
        "I_nowcast_window_last_K_m": trajectory_summary(I_test[:, -K_m:], sI[:, :, -K_m:]),
        "per_time_coverage_L": {f"{l:.2f}": cov_L[l].tolist() for l in LEVELS},
        "per_time_coverage_I": {f"{l:.2f}": cov_I[l].tolist() for l in LEVELS},
    }
    with (results_dir / "metrics.json").open("w") as f:
        json.dump(metrics, f, indent=2)
    pd.DataFrame([{
        "ks_p_L": ks["L"][1], "ks_p_I": ks["I"][1],
        "mean_cov95_L": float(cov_L[0.95].mean()),
        "mean_cov95_I": float(cov_I[0.95].mean()),
        "rmse_L": metrics["L"]["rmse"], "rmse_I": metrics["I"]["rmse"],
        "n_train": args.n_train, "n_test": args.n_test,
    }]).to_csv(results_dir / "metrics.csv", index=False)
    print(f"metrics + CSVs saved to {results_dir}")
    return metrics


def main():
    args = parse_args()
    device = resolve_device(args.device)
    seed_all(args.seed)
    results_dir = make_results_dir(suffix=args.tag or "sbc_LI")
    seeds = [int(s) for s in str(args.seed_grid).split(",") if s.strip() != ""]
    common = dict(lam0=args.lam0, phi=args.phi, sigma=args.sigma, mean_kind=args.mean_kind)

    print(f"Simulating {args.n_train} train + {args.n_test} test (L, I, D) triples "
          f"(OU phi={args.phi} sigma={args.sigma} mean={args.mean_kind}) ...")
    L_tr, I_tr, D_tr = sample_LID_batch(args.n_train, args.seed, **common)
    L_te, I_te, D_te = sample_LID_batch(args.n_test, args.seed + 1, **common)

    print(f"Training {args.model} on {device} ...")
    model, ctor = build_model(args, device)
    model = train_flow(
        model,
        (torch.from_numpy(L_tr).to(device),
         torch.from_numpy(I_tr).to(device)),
        torch.from_numpy(D_tr).to(device),
        n_epochs=args.n_epochs, lr=args.lr, batch=args.batch, device=device,
    )

    print("Sampling held-out posteriors + computing SBC ...")
    sL, sI = sample_posteriors(model, D_te, args.n_post_samples, device)
    ranks_L = sbc_ranks(sL, L_te)
    ranks_I = sbc_ranks(sI, I_te)
    cov_L = per_time_coverage(L_te, sL, LEVELS)
    cov_I = per_time_coverage(I_te, sI, LEVELS)

    ks = plot_main(results_dir, ranks_L, ranks_I, cov_L, cov_I, sL, sI, L_te, I_te,
                   args.n_post_samples)
    plot_I_posterior_over_seeds(model, seeds, args.n_post_samples, device, results_dir,
                                **common)
    plot_test_grid(results_dir, sI, I_te, args.n_test_shown)
    if not args.no_real_data:
        try:
            plot_real_data(model, args.n_post_samples, device, results_dir)
        except Exception as exc:  # noqa: BLE001 - real-data panel is optional
            print(f"warning: skipping real-data panel ({exc})")

    metrics = save_outputs(results_dir, ks, cov_L, cov_I, sL, sI, L_te, I_te, args, device)

    ckpt = results_dir / "checkpoints" / "li_flow.pt"
    torch.save({"state_dict": model.state_dict(), "method": args.model, "ctor": ctor},
               ckpt)
    print(f"checkpoint saved to {ckpt}")

    print("\n=== summary ===")
    print(f"KS p vs uniform:  L={ks['L'][1]:.3g}  I={ks['I'][1]:.3g}")
    for name, cov in (("L", cov_L), ("I", cov_I)):
        line = "  ".join(f"{l:.2f}:{cov[l].mean():.2f}" for l in LEVELS)
        print(f"mean coverage {name}: {line}")
    print(f"Run dir: {results_dir}")


if __name__ == "__main__":
    main()
