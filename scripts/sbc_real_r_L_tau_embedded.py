"""SBC for Phase-3-style joint (L, tau) recovery on the real-R simulator.

Trains NPE (with CNN+BiLSTM embedding) to recover BOTH the full latent log-R path L
and the random-walk step size tau from D. theta = [L (n_dyn), tau]; the simulator uses
R_e = exp(L) with L = log(R_true) + cumsum(N(0, tau^2)), so D depends on (L, tau).

This is the Phase-3 sibling of `sbc_real_r_L_embedded.py` (which fixes tau): here tau is a
free parameter, so we obtain a posterior over tau (and tau^2).

Output: timestamped results dir with `sbc_real_r_L.png` (L diagnostics, 4-panel),
`sbc_real_r_L_tau_tau.png` (tau / tau^2 diagnostics, 4-panel), and `sbc_metrics.json`.
"""

import argparse
import datetime
import json
import numpy as np
import pandas as pd
import torch
from torch.distributions import Independent, Normal
from sbi.utils import BoxUniform, MultipleIndependent
from scipy.stats import kstest
from sbi.inference import SNPE
from sbi.neural_nets import posterior_nn
from tqdm import tqdm

from scripts._common import REPO_ROOT, make_results_dir, seed_all
from scripts.real_data_based_epidemic import simulate_epidemic_real_data_batch
from sbi_bayesianreproductionnumber.models.sbi.epidemic_embedding import (
    EpidemicEmbedding,
)
from sbi_bayesianreproductionnumber.simulator.data import (
    load_ch_window,
    stl_smooth,
)


N_TRAIN = 10_000
N_TEST = 200
N_POST_SAMPLES = 1000
N_TEST_SHOWN = 9          # 3x3 grid in test-trajectory plot
SEED = 17
TAU_LOW, TAU_HIGH = 0.003, 0.1   # tau prior support (was fixed in the Phase-2 script)
K_M = 28
L_PRIOR_SD = 1.5
# Embedding (npe_embedded.yaml defaults)
SUMMARY_DIM = 64
CNN_BRANCH_CHANNELS = 32
LSTM_HIDDEN = 128
LSTM_LAYERS = 2
BIDIRECTIONAL = True
# Density estimator
HIDDEN_FEATURES = 64
NUM_TRANSFORMS = 5
DEVICE = "cpu"


def parse_args():
    """CLI overrides for the module-level hyperparameters (defaults = constants above)."""
    p = argparse.ArgumentParser(description="SBC for joint (L, tau) recovery (real-R sim).")
    p.add_argument("--n-train", type=int, default=N_TRAIN)
    p.add_argument("--n-test", type=int, default=N_TEST)
    p.add_argument("--n-post-samples", type=int, default=N_POST_SAMPLES)
    p.add_argument("--n-test-shown", type=int, default=N_TEST_SHOWN)
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--tau-low", type=float, default=TAU_LOW)
    p.add_argument("--tau-high", type=float, default=TAU_HIGH)
    p.add_argument("--k-m", type=int, default=K_M)
    p.add_argument("--l-prior-sd", type=float, default=L_PRIOR_SD)
    p.add_argument("--summary-dim", type=int, default=SUMMARY_DIM)
    p.add_argument("--cnn-branch-channels", type=int, default=CNN_BRANCH_CHANNELS)
    p.add_argument("--lstm-hidden", type=int, default=LSTM_HIDDEN)
    p.add_argument("--lstm-layers", type=int, default=LSTM_LAYERS)
    p.add_argument("--bidirectional", action=argparse.BooleanOptionalAction,
                   default=BIDIRECTIONAL)   # --bidirectional / --no-bidirectional
    p.add_argument("--hidden-features", type=int, default=HIDDEN_FEATURES)
    p.add_argument("--num-transforms", type=int, default=NUM_TRANSFORMS)
    p.add_argument("--device", default=DEVICE)
    p.add_argument("--tag", default="")      # appended to results dir to avoid collisions
    return p.parse_args()


def sample_LtauD_batch(N, rng):
    """Draw N (L, tau, D) triples; tau ~ U(TAU_LOW, TAU_HIGH) per trajectory."""
    taus = rng.uniform(TAU_LOW, TAU_HIGH, size=N)
    R_e, _, D = simulate_epidemic_real_data_batch(
        taus, rng=rng, r_e_mode="exp_L",
    )
    L = np.log(R_e)
    return L.astype(np.float32), taus.astype(np.float32), D.astype(np.float32)


def per_time_coverage(L_true, samples_3d, levels=(0.5, 0.8, 0.9, 0.95)):
    """Per-(level, t) empirical coverage.

    L_true:     (N_TEST, n_dyn)
    samples_3d: (N_TEST, N_POST_SAMPLES, n_dyn)
    Returns dict {level: (n_dyn,) array of empirical coverage}.
    """
    cov = {}
    for level in levels:
        lo_q, hi_q = (1 - level) / 2, 1 - (1 - level) / 2
        lo = np.quantile(samples_3d, lo_q, axis=1)  # (N_TEST, n_dyn)
        hi = np.quantile(samples_3d, hi_q, axis=1)
        inside = (lo <= L_true) & (L_true <= hi)    # (N_TEST, n_dyn)
        cov[level] = inside.mean(axis=0)            # (n_dyn,)
    return cov


def tau_coverage_at_levels(tau_true, tau_samples_2d, levels=(0.5, 0.8, 0.9, 0.95)):
    """Scalar tau coverage. tau_true: (N_TEST,); tau_samples_2d: (N_TEST, N_POST)."""
    cov = {}
    for level in levels:
        lo_q, hi_q = (1 - level) / 2, 1 - (1 - level) / 2
        lo = np.quantile(tau_samples_2d, lo_q, axis=1)
        hi = np.quantile(tau_samples_2d, hi_q, axis=1)
        cov[level] = float(((lo <= tau_true) & (tau_true <= hi)).mean())
    return cov


def per_test_cov_at_90(L_true, samples_3d):
    """Return (N_TEST,) of per-test fraction of days inside the 10-90% interval."""
    q10 = np.quantile(samples_3d, 0.05, axis=1)
    q90 = np.quantile(samples_3d, 0.95, axis=1)
    inside = (q10 <= L_true) & (L_true <= q90)
    return inside.mean(axis=1)


def plot_extra(real_samples, samples_3d, log_R_true, R_true, L_test,
               cov, n_dyn, method_label, results_dir):
    import matplotlib.pyplot as plt
    days = np.arange(n_dyn)
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # Panel 1 — posterior over R at real D.
    R_samples_real = np.exp(real_samples)
    r10, r50, r90 = np.percentile(R_samples_real, [10, 50, 90], axis=0)
    ax = axes[0, 0]
    ax.fill_between(days, r10, r90, color="C0", alpha=0.3, label="post 10-90%")
    ax.plot(days, r50, color="C0", label="post median")
    ax.plot(days, R_true, color="C1", linewidth=2, label="R_true reference")
    ax.set_xlabel("day")
    ax.set_ylabel("R")
    ax.set_title(f"Posterior over R at real D (CH {method_label})")
    ax.legend()

    # Panel 2 — population posterior medians on the test set.
    medians = np.median(samples_3d, axis=1)              # (N_TEST, n_dyn)
    ax = axes[0, 1]
    for i in range(medians.shape[0]):
        ax.plot(days, medians[i], color="C0", alpha=0.06)
    ax.plot(days, medians.mean(axis=0), color="C0", linewidth=2,
            label="mean of per-test medians")
    ax.plot(days, log_R_true, color="C1", linewidth=2, label="log(R_true)")
    ax.set_xlabel("day")
    ax.set_ylabel("L = log R")
    ax.set_title("Per-test posterior medians (population view)")
    ax.legend()

    # Panel 3 — posterior width over time.
    widths = (np.quantile(samples_3d, 0.95, axis=1)
              - np.quantile(samples_3d, 0.05, axis=1))   # (N_TEST, n_dyn)
    w_mean = widths.mean(axis=0)
    w_q10 = np.quantile(widths, 0.10, axis=0)
    w_q90 = np.quantile(widths, 0.90, axis=0)
    ax = axes[1, 0]
    ax.fill_between(days, w_q10, w_q90, color="C0", alpha=0.3,
                    label="10-90% across tests")
    ax.plot(days, w_mean, color="C0", label="mean width")
    ax.set_xlabel("day")
    ax.set_ylabel("posterior 10-90% width (in L)")
    ax.set_title("Posterior width over time")
    ax.legend()

    # Panel 4 — calibration error over time.
    ax = axes[1, 1]
    for level, color in zip((0.5, 0.8, 0.9, 0.95), ("C0", "C2", "C1", "C3")):
        err = np.abs(cov[level] - level)
        ax.plot(days, err, color=color, label=f"|emp − {level:.2f}|")
    ax.axhline(0.0, color="k", linewidth=0.5)
    ax.set_xlabel("day")
    ax.set_ylabel("|empirical − nominal|")
    ax.set_title("Calibration error over time")
    ax.legend(loc="upper right", fontsize=8)

    fig.tight_layout()
    path = results_dir / "sbc_real_r_L_extra.png"
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print(f"figure saved to {path}")


def plot_tau(real_tau_samples, tau_ranks, taus_test, tau_post_means,
             ks_p, results_dir):
    """tau / tau^2 diagnostics (4-panel), parallel to plot_extra / plot_test_grid."""
    import matplotlib.pyplot as plt
    tau2 = real_tau_samples ** 2
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # Panel 1 — tau^2 posterior at real D (the requested plot).
    ax = axes[0, 0]
    ax.hist(tau2, bins=40, color="C0", alpha=0.8, edgecolor="white")
    ax.set_xlabel(r"$\tau^2$")
    ax.set_ylabel("count")
    ax.set_title(
        f"Posterior over $\\tau^2$ at real D\n"
        f"mean = {tau2.mean():.2e},  sd = {tau2.std():.2e},  "
        f"median = {np.median(tau2):.2e}"
    )

    # Panel 2 — tau posterior at real D.
    ax = axes[0, 1]
    ax.hist(real_tau_samples, bins=40, color="C0", alpha=0.8, edgecolor="white")
    ax.axvline(TAU_LOW, color="gray", linestyle="--", linewidth=1)
    ax.axvline(TAU_HIGH, color="gray", linestyle="--", linewidth=1,
               label=f"prior support [{TAU_LOW}, {TAU_HIGH}]")
    ax.set_xlabel(r"$\tau$")
    ax.set_ylabel("count")
    ax.set_title(
        f"Posterior over $\\tau$ at real D\n"
        f"mean = {real_tau_samples.mean():.4f},  sd = {real_tau_samples.std():.4f}"
    )
    ax.legend()

    # Panel 3 — tau SBC rank histogram.
    ax = axes[1, 0]
    n_bins = 30
    ax.hist(tau_ranks, bins=n_bins, color="C0", alpha=0.8, edgecolor="white")
    expected = len(tau_ranks) / n_bins
    ax.axhline(expected, color="C1", linestyle="--",
               label=f"uniform expected = {expected:.1f}")
    ax.set_xlabel(f"rank of true τ among {N_POST_SAMPLES} posterior samples")
    ax.set_ylabel("count")
    ax.set_title(f"τ SBC rank histogram\nKS p-value vs uniform = {ks_p:.3g}")
    ax.legend()

    # Panel 4 — tau recovery scatter.
    ax = axes[1, 1]
    tau_corr = float(np.corrcoef(taus_test, tau_post_means)[0, 1])
    ax.scatter(taus_test, tau_post_means, color="C0", alpha=0.5, s=18)
    ax.plot([TAU_LOW, TAU_HIGH], [TAU_LOW, TAU_HIGH],
            color="gray", linestyle=":",
            label=f"ideal recovery (Pearson r = {tau_corr:.2f})")
    ax.set_xlabel("true τ")
    ax.set_ylabel("posterior mean τ")
    ax.set_xlim(TAU_LOW, TAU_HIGH)
    ax.set_title(f"τ recovery scatter (n={len(taus_test)})")
    ax.legend()

    fig.tight_layout()
    path = results_dir / "sbc_real_r_L_tau_tau.png"
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print(f"figure saved to {path}")


def plot_test_grid(L_test, samples_3d, n_dyn, results_dir):
    import matplotlib.pyplot as plt
    n_show = min(N_TEST_SHOWN, samples_3d.shape[0])
    side = int(np.ceil(np.sqrt(n_show)))
    indices = np.linspace(0, samples_3d.shape[0] - 1, n_show, dtype=int)
    per_cov_90 = per_test_cov_at_90(L_test, samples_3d)

    fig, axes = plt.subplots(side, side, figsize=(4.5 * side, 3.2 * side),
                             squeeze=False)
    days = np.arange(n_dyn)
    for k, idx in enumerate(indices):
        ax = axes[k // side, k % side]
        R_samples = np.exp(samples_3d[idx])             # (N_POST_SAMPLES, n_dyn)
        r10, r50, r90 = np.percentile(R_samples, [10, 50, 90], axis=0)
        R_true_i = np.exp(L_test[idx])
        ax.fill_between(days, r10, r90, color="C0", alpha=0.3, label="post 10-90%")
        ax.plot(days, r50, color="C0", label="post median")
        ax.plot(days, R_true_i, color="C1", linewidth=1.8, label="true R")
        ax.set_xlabel("day")
        ax.set_ylabel("R")
        ax.set_title(
            f"test_idx={int(idx)}  cov@90%={per_cov_90[idx]:.2f}",
            fontsize=10,
        )
        if k == 0:
            ax.legend(fontsize=8)
    # Hide unused axes.
    for k in range(n_show, side * side):
        axes[k // side, k % side].axis("off")
    fig.tight_layout()
    path = results_dir / "sbc_real_r_L_test_grid.png"
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print(f"figure saved to {path}")


def save_csvs(results_dir, real_samples, samples_3d, L_test, ranks, cov,
              n_dyn, ks_stat, ks_p, real_tau_samples, taus_test, tau_ranks,
              tau_post_means, tau_ks_stat, tau_ks_p):
    """Write all metric + posterior CSVs to results_dir."""
    days = np.arange(n_dyn)

    # 1. Single-row summary metrics.
    pd.DataFrame([{
        "ks_statistic": float(ks_stat),
        "ks_pvalue": float(ks_p),
        "tau_ks_statistic": float(tau_ks_stat),
        "tau_ks_pvalue": float(tau_ks_p),
        "mean_cov_50": float(cov[0.5].mean()),
        "mean_cov_80": float(cov[0.8].mean()),
        "mean_cov_90": float(cov[0.9].mean()),
        "mean_cov_95": float(cov[0.95].mean()),
        "n_train": N_TRAIN,
        "n_test": N_TEST,
        "n_post_samples": N_POST_SAMPLES,
        "tau_low": TAU_LOW,
        "tau_high": TAU_HIGH,
        "n_dyn": n_dyn,
    }]).to_csv(results_dir / "metrics.csv", index=False)

    # 2. Per-time coverage (wide).
    pd.DataFrame({
        "day": days,
        "cov_50": cov[0.5],
        "cov_80": cov[0.8],
        "cov_90": cov[0.9],
        "cov_95": cov[0.95],
    }).to_csv(results_dir / "coverage_per_time.csv", index=False)

    # 3. Per-test, per-time ranks (long).
    n_test, n_d = ranks.shape
    pd.DataFrame({
        "test_idx": np.repeat(np.arange(n_test), n_d),
        "day": np.tile(np.arange(n_d), n_test),
        "rank": ranks.reshape(-1),
    }).to_csv(results_dir / "ranks_per_time.csv", index=False)

    # 4. Posterior samples at real D — L and R space, wide.
    day_cols = [f"day_{t}" for t in range(n_dyn)]
    pd.DataFrame(real_samples, columns=day_cols).to_csv(
        results_dir / "posterior_samples_real_D_L.csv", index_label="sample_idx",
    )
    pd.DataFrame(np.exp(real_samples), columns=day_cols).to_csv(
        results_dir / "posterior_samples_real_D_R.csv", index_label="sample_idx",
    )

    # 4b. Posterior samples at real D — tau and tau^2.
    pd.DataFrame({
        "tau": real_tau_samples,
        "tau2": real_tau_samples ** 2,
    }).to_csv(results_dir / "posterior_samples_real_D_tau.csv", index_label="sample_idx")

    # 4c. Per-test tau truth / rank / posterior mean.
    pd.DataFrame({
        "test_idx": np.arange(len(taus_test)),
        "tau_true": taus_test,
        "tau_rank": tau_ranks,
        "tau_post_mean": tau_post_means,
    }).to_csv(results_dir / "tau_per_test.csv", index=False)

    # 5. Per-test posterior summary (long; one row per (test, day)).
    L_q10 = np.quantile(samples_3d, 0.05, axis=1)        # (N_TEST, n_dyn)
    L_q50 = np.quantile(samples_3d, 0.50, axis=1)
    L_q90 = np.quantile(samples_3d, 0.95, axis=1)
    R_q10 = np.quantile(np.exp(samples_3d), 0.05, axis=1)
    R_q50 = np.quantile(np.exp(samples_3d), 0.50, axis=1)
    R_q90 = np.quantile(np.exp(samples_3d), 0.95, axis=1)
    pd.DataFrame({
        "test_idx": np.repeat(np.arange(n_test), n_dyn),
        "day": np.tile(np.arange(n_dyn), n_test),
        "L_true": L_test.reshape(-1),
        "L_q10": L_q10.reshape(-1),
        "L_q50": L_q50.reshape(-1),
        "L_q90": L_q90.reshape(-1),
        "R_q10": R_q10.reshape(-1),
        "R_q50": R_q50.reshape(-1),
        "R_q90": R_q90.reshape(-1),
    }).to_csv(results_dir / "posterior_test_summary.csv", index=False)

    # 6. Raw (N_TEST, N_POST_SAMPLES, n_dyn) tensor — .npz (CSV is impractical at this size).
    np.savez_compressed(
        results_dir / "posterior_test_raw.npz",
        samples_L=samples_3d,
        samples_R=np.exp(samples_3d),
        L_test=L_test,
        taus_test=taus_test,
        tau_ranks=tau_ranks,
    )
    print(f"CSVs + npz saved to {results_dir}")


def main():
    args = parse_args()
    global N_TRAIN, N_TEST, N_POST_SAMPLES, N_TEST_SHOWN, SEED, TAU_LOW, TAU_HIGH, K_M, \
        L_PRIOR_SD, SUMMARY_DIM, CNN_BRANCH_CHANNELS, LSTM_HIDDEN, LSTM_LAYERS, \
        BIDIRECTIONAL, HIDDEN_FEATURES, NUM_TRANSFORMS, DEVICE
    N_TRAIN = args.n_train
    N_TEST = args.n_test
    N_POST_SAMPLES = args.n_post_samples
    N_TEST_SHOWN = args.n_test_shown
    SEED = args.seed
    TAU_LOW = args.tau_low
    TAU_HIGH = args.tau_high
    K_M = args.k_m
    L_PRIOR_SD = args.l_prior_sd
    SUMMARY_DIM = args.summary_dim
    CNN_BRANCH_CHANNELS = args.cnn_branch_channels
    LSTM_HIDDEN = args.lstm_hidden
    LSTM_LAYERS = args.lstm_layers
    BIDIRECTIONAL = args.bidirectional
    HIDDEN_FEATURES = args.hidden_features
    NUM_TRANSFORMS = args.num_transforms
    DEVICE = args.device

    seed_all(SEED)
    rng = np.random.default_rng(SEED)
    results_dir = make_results_dir(suffix=args.tag)

    # Load R_true to know n_dyn and to overlay in the real-D panel.
    with open(REPO_ROOT / "data" / "raw" / "R_true_cache.json") as f:
        r_cache = json.load(f)
    R_true = np.asarray(r_cache["R.true"], dtype=float)
    n_dyn = len(R_true)
    T_D = n_dyn - K_M + 1
    log_R_true = np.log(R_true)

    # Joint (L, tau) prior: per-coord Normal over L, BoxUniform over tau.
    prior_L = Independent(
        Normal(
            torch.zeros(n_dyn, device=DEVICE),
            L_PRIOR_SD * torch.ones(n_dyn, device=DEVICE),
        ),
        reinterpreted_batch_ndims=1,
    )
    prior_tau = BoxUniform(
        low=torch.tensor([TAU_LOW], dtype=torch.float32, device=DEVICE),
        high=torch.tensor([TAU_HIGH], dtype=torch.float32, device=DEVICE),
    )
    # device=DEVICE is required: MultipleIndependent defaults to "cpu" and moves all
    # sub-distributions there, overriding the device of prior_L / prior_tau (sbi
    # user_input_checks_utils.py). Without it, GPU training fails the prior-device check.
    prior = MultipleIndependent([prior_L, prior_tau], device=DEVICE)

    print(f"Generating {N_TRAIN} training (L, tau, D) triples "
          f"(tau ~ U[{TAU_LOW}, {TAU_HIGH}]) ...")
    L_train, tau_train, D_train = sample_LtauD_batch(N_TRAIN, rng)
    theta_train_np = np.concatenate([L_train, tau_train[:, None]], axis=1)  # (N, n_dyn+1)
    theta_train = torch.from_numpy(theta_train_np).to(DEVICE)
    x_train = torch.from_numpy(D_train).to(DEVICE)

    print(f"Generating {N_TEST} held-out test triples ...")
    L_test, tau_test, D_test = sample_LtauD_batch(N_TEST, rng)

    print("Building embedding + NPE ...")
    embedding = EpidemicEmbedding(
        summary_dim=SUMMARY_DIM,
        cnn_branch_channels=CNN_BRANCH_CHANNELS,
        lstm_hidden=LSTM_HIDDEN,
        lstm_layers=LSTM_LAYERS,
        bidirectional=BIDIRECTIONAL,
    ).to(DEVICE)
    de = posterior_nn(
        model="maf",
        embedding_net=embedding,
        hidden_features=HIDDEN_FEATURES,
        num_transforms=NUM_TRANSFORMS,
        z_score_theta="independent",
        z_score_x="none",  # embedding does log1p; raw x has outlier D up to LAM_CAP
    )
    inference = SNPE(prior=prior, density_estimator=de, device=DEVICE)
    inference.append_simulations(theta_train, x_train)

    print("Training NPE ...")
    estimator = inference.train(show_train_summary=True)
    posterior = inference.build_posterior(estimator)

    print("Sampling per-test posteriors and computing SBC ranks ...")
    samples_3d = np.empty((N_TEST, N_POST_SAMPLES, n_dyn), dtype=np.float32)  # L only
    tau_samples_2d = np.empty((N_TEST, N_POST_SAMPLES), dtype=np.float32)
    ranks = np.empty((N_TEST, n_dyn), dtype=np.int64)
    tau_ranks = np.empty(N_TEST, dtype=np.int64)
    for i in tqdm(range(N_TEST), desc="SBC"):
        x_obs = torch.from_numpy(D_test[i]).unsqueeze(0).to(DEVICE)
        s = posterior.sample(
            (N_POST_SAMPLES,), x=x_obs, show_progress_bars=False,
        ).cpu().numpy()                            # (N_POST_SAMPLES, n_dyn+1)
        L_s = s[:, :n_dyn]
        tau_s = s[:, n_dyn]
        samples_3d[i] = L_s
        tau_samples_2d[i] = tau_s
        ranks[i] = (L_s < L_test[i][None, :]).sum(axis=0)
        tau_ranks[i] = int((tau_s < tau_test[i]).sum())

    cov = per_time_coverage(L_test, samples_3d)
    aggregated_ranks = ranks.reshape(-1)
    ks_stat, ks_p = kstest(aggregated_ranks / N_POST_SAMPLES, "uniform")

    tau_cov = tau_coverage_at_levels(tau_test, tau_samples_2d)
    tau_post_means = tau_samples_2d.mean(axis=1)
    tau_ks_stat, tau_ks_p = kstest(tau_ranks / N_POST_SAMPLES, "uniform")

    # Posterior at real D.
    print("Sampling posterior at real D ...")
    ch_raw = load_ch_window(
        REPO_ROOT / "data" / "raw" / "COVID19Cases_geoRegion_July14.csv",
        window_start=datetime.date(2020, 8, 31),
        T=T_D,
    )
    real_D_t, method_label = stl_smooth(ch_raw)
    real_D = real_D_t.numpy().astype(np.float32)
    x_real = torch.from_numpy(real_D).unsqueeze(0).to(DEVICE)
    real_full = posterior.sample(
        (N_POST_SAMPLES,), x=x_real, show_progress_bars=False,
    ).cpu().numpy()                                # (N_POST_SAMPLES, n_dyn+1)
    real_samples = real_full[:, :n_dyn]            # L
    real_tau_samples = real_full[:, n_dyn]         # tau
    real_q10, real_q50, real_q90 = np.percentile(
        real_samples, [10, 50, 90], axis=0,
    )

    # Figure (L diagnostics — unchanged from the Phase-2 script).
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    ax = axes[0, 0]
    n_bins = 40
    ax.hist(aggregated_ranks, bins=n_bins, color="C0", alpha=0.8,
            edgecolor="white")
    expected = len(aggregated_ranks) / n_bins
    ax.axhline(expected, color="C1", linestyle="--",
               label=f"uniform expected = {expected:.0f}")
    ax.set_xlabel(f"rank of true L[t] among {N_POST_SAMPLES} samples (aggregated over t)")
    ax.set_ylabel("count")
    ax.set_title(
        f"Aggregated SBC rank histogram (N_TEST × n_dyn = {len(aggregated_ranks)})\n"
        f"KS p-value vs uniform = {ks_p:.3g}"
    )
    ax.legend()

    ax = axes[0, 1]
    days = np.arange(n_dyn)
    for level, color in zip((0.5, 0.8, 0.9, 0.95), ("C0", "C2", "C1", "C3")):
        ax.plot(days, cov[level], color=color, label=f"nominal {level:.2f}")
        ax.axhline(level, color=color, linestyle=":", linewidth=0.7)
    ax.set_xlabel("day (t in dynamic phase, 0..n_dyn-1)")
    ax.set_ylabel("empirical coverage")
    ax.set_ylim(0, 1)
    ax.set_title("Per-time coverage at nominal levels")
    ax.legend(loc="lower right", fontsize=8)

    ax = axes[1, 0]
    # One held-out test case.
    idx = N_TEST // 2
    s = samples_3d[idx]                            # (N_POST_SAMPLES, n_dyn)
    q10, q50, q90 = np.percentile(s, [10, 50, 90], axis=0)
    ax.fill_between(days, q10, q90, color="C0", alpha=0.3, label="post 10-90%")
    ax.plot(days, q50, color="C0", label="post median")
    ax.plot(days, L_test[idx], color="C1", linewidth=2, label="true L")
    ax.set_xlabel("day")
    ax.set_ylabel("L = log R")
    ax.set_title(f"Held-out L recovery (test idx={idx}, true τ={tau_test[idx]:.4f})")
    ax.legend()

    ax = axes[1, 1]
    ax.fill_between(days, real_q10, real_q90, color="C0", alpha=0.3,
                    label="post 10–90%")
    ax.plot(days, real_q50, color="C0", label="post median")
    ax.plot(days, log_R_true, color="C1", linewidth=2, label="log(R_true) reference")
    ax.set_xlabel("day")
    ax.set_ylabel("L = log R")
    ax.set_title(f"Posterior over L at real D (CH {method_label})")
    ax.legend()

    fig.tight_layout()
    fig_path = results_dir / "sbc_real_r_L.png"
    fig.savefig(fig_path, dpi=120)
    plt.close(fig)
    print(f"figure saved to {fig_path}")

    metrics = {
        "n_train": N_TRAIN,
        "n_test": N_TEST,
        "n_post_samples": N_POST_SAMPLES,
        "tau_prior": [TAU_LOW, TAU_HIGH],
        "n_dyn": n_dyn,
        "T_D": T_D,
        "L_prior_sd": L_PRIOR_SD,
        "embedding": {
            "summary_dim": SUMMARY_DIM,
            "cnn_branch_channels": CNN_BRANCH_CHANNELS,
            "lstm_hidden": LSTM_HIDDEN,
            "lstm_layers": LSTM_LAYERS,
            "bidirectional": BIDIRECTIONAL,
        },
        "density_estimator": {
            "model": "maf",
            "hidden_features": HIDDEN_FEATURES,
            "num_transforms": NUM_TRANSFORMS,
        },
        "ks_statistic_ranks_vs_uniform": float(ks_stat),
        "ks_pvalue_ranks_vs_uniform": float(ks_p),
        "mean_coverage_per_level": {
            f"{lvl:.2f}": float(np.mean(cov[lvl])) for lvl in (0.5, 0.8, 0.9, 0.95)
        },
        "per_time_coverage": {
            f"{lvl:.2f}": cov[lvl].tolist() for lvl in (0.5, 0.8, 0.9, 0.95)
        },
        "tau_sbc": {
            "ks_statistic_vs_uniform": float(tau_ks_stat),
            "ks_pvalue_vs_uniform": float(tau_ks_p),
            "coverage": {f"{lvl:.2f}": tau_cov[lvl] for lvl in (0.5, 0.8, 0.9, 0.95)},
        },
        "tau_posterior_at_real_D": {
            "mean": float(real_tau_samples.mean()),
            "sd": float(real_tau_samples.std()),
            "q05": float(np.quantile(real_tau_samples, 0.05)),
            "q50": float(np.quantile(real_tau_samples, 0.50)),
            "q95": float(np.quantile(real_tau_samples, 0.95)),
        },
        "tau2_posterior_at_real_D": {
            "mean": float((real_tau_samples ** 2).mean()),
            "sd": float((real_tau_samples ** 2).std()),
            "q05": float(np.quantile(real_tau_samples ** 2, 0.05)),
            "q50": float(np.quantile(real_tau_samples ** 2, 0.50)),
            "q95": float(np.quantile(real_tau_samples ** 2, 0.95)),
        },
        "posterior_at_real_D": {
            "q10": real_q10.tolist(),
            "q50": real_q50.tolist(),
            "q90": real_q90.tolist(),
            "log_R_true": log_R_true.tolist(),
        },
    }
    metrics_path = results_dir / "sbc_metrics.json"
    with metrics_path.open("w") as f:
        json.dump(metrics, f, indent=2)
    print(f"metrics saved to {metrics_path}")

    # Checkpoint.
    ckpt_path = results_dir / "checkpoints" / "posterior.pt"
    torch.save(posterior, ckpt_path)
    print(f"posterior checkpoint saved to {ckpt_path}")

    # Extra plots.
    plot_extra(real_samples, samples_3d, log_R_true, R_true, L_test,
               cov, n_dyn, method_label, results_dir)
    plot_test_grid(L_test, samples_3d, n_dyn, results_dir)
    plot_tau(real_tau_samples, tau_ranks, tau_test, tau_post_means,
             tau_ks_p, results_dir)

    # CSVs + raw .npz.
    save_csvs(results_dir, real_samples, samples_3d, L_test, ranks, cov,
              n_dyn, ks_stat, ks_p, real_tau_samples, tau_test, tau_ranks,
              tau_post_means, tau_ks_stat, tau_ks_p)

    print("\n=== summary ===")
    print(f"aggregated SBC KS p-value vs uniform (L): {ks_p:.3g}")
    print(f"τ SBC KS p-value vs uniform: {tau_ks_p:.3g}")
    for lvl, c in cov.items():
        print(f"  L mean coverage @ {lvl:.2f} nominal: {c.mean():.2f}")
    for lvl, c in tau_cov.items():
        print(f"  τ coverage @ {lvl:.2f} nominal: {c:.2f}")
    print(f"τ posterior at real D: mean={real_tau_samples.mean():.4f}, "
          f"sd={real_tau_samples.std():.4f}")
    print(f"τ² posterior at real D: mean={(real_tau_samples**2).mean():.3e}, "
          f"median={np.median(real_tau_samples**2):.3e}")


if __name__ == "__main__":
    main()
