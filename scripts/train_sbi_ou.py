"""End-to-end amortized SBI over the log-R trajectory with the stationary OU prior.

Pipeline:
  1. Build the stationary AR(1)/OU prior over the 127-dim L = log R path
     (build_L_prior_ou) — anchored to a prior mean (mu=0 "flat" or a gentle "smooth"
     hump), NOT to real data.
  2. Simulate (L, D) training pairs from the SAME OU process (latent="ou").
  3. Train SNPE with an NSF density estimator + CNN/BiLSTM embedding on D.
  4. Run the full SBC diagnostic suite on a held-out test set drawn from the OU prior
     (aggregated rank histogram + KS, per-time coverage, N x N test grid) and — by
     default — posterior inference on the real Swiss CH detections.
  5. Save the posterior, figures, a metrics JSON, and CSVs.

This replaces the random-walk prior whose prior-predictive degenerates (see
scripts/prior_predictive_check.py and .claude/notes/degeneration-proof.md).

The SBC diagnostics mirror scripts/sbc_real_r_L_embedded.py (adapted to the OU prior,
the N_DYN=127 grid, and the real R_true reference which spans only the EARLIEST
len(R.true)=90 days of the grid — the trailing days are future and have no MCMC reference).

Examples:
  python -m scripts.train_sbi_ou --smoke                  # tiny, fast wiring check
  python -m scripts.train_sbi_ou --n-sims 30000 --device cuda
  python -m scripts.train_sbi_ou --mean-kind smooth --no-real-data
"""

from __future__ import annotations

import argparse
import datetime
import json
import pickle

import numpy as np
import pandas as pd
import torch
from scipy.stats import kstest
from tqdm import tqdm

from scripts._common import (  # noqa: F401 — import adds src/ to sys.path
    REPO_ROOT, dump_config, make_results_dir, resolve_device, seed_all,
)
from sbi_bayesianreproductionnumber.simulator.constants import N_DYN, T
from sbi_bayesianreproductionnumber.simulator.latent_process import prior_mean_curve
from sbi_bayesianreproductionnumber.training.priors import build_L_prior_ou
from sbi_bayesianreproductionnumber.training.simulate_dataset import simulate_L_D_batch
from sbi_bayesianreproductionnumber.models.sbi.epidemic_embedding import EpidemicEmbedding
from sbi_bayesianreproductionnumber.training.sbi_runner import train_snpe

LAM0_SEED_DEFAULT = 300.0  # generic seed incidence level; not data-derived


def simulate_training_set(n_sims, lam0_seed, phi, sigma, mu, observation, gamma, seed):
    """Draw (L, D) pairs from the OU prior. theta rows are dummy (OU is param-free)."""
    dummy_theta = torch.zeros(n_sims, 2)
    latent_params = {"phi": phi, "sigma": sigma, "mu": mu}
    L, D = simulate_L_D_batch(
        dummy_theta, lam0_seed, observation=observation, gamma=gamma, seed=seed,
        latent="ou", latent_params=latent_params,
    )
    return L, D  # (n_sims, N_DYN), (n_sims, T)


def real_ch_observation(lam0_seed_holder):
    """Load + STL-smooth the real Swiss CH detections as a D observation (T,)."""
    from sbi_bayesianreproductionnumber.simulator.data import (
        compute_lam0_seed, load_ch_window, stl_smooth,
    )
    csv = REPO_ROOT / "data" / "raw" / "COVID19Cases_geoRegion_July14.csv"
    window_start = datetime.date(2020, 8, 31)
    raw = load_ch_window(csv, window_start=window_start, T=T)
    smooth, label = stl_smooth(raw)
    lam0_seed_holder["real_lam0"] = compute_lam0_seed(csv, window_start)
    return smooth, label


def load_R_true_reference():
    """Cached MCMC R.true aligned to the HEAD of the N_DYN grid; NaN over the tail.

    Returns (R_true_full, log_R_true_full), each shape (N_DYN,). Both the cached MCMC
    window and the OU real-D window start on the same date (2020-08-31), and the L grid
    begins K_m-1 days earlier in both cases (identical L->D scatter, see epidemic.py).
    The OU grid is simply longer at the FUTURE end (T=100 vs the cache's T_D=63), so the
    length-len(R.true) reference covers the EARLIEST days [0, len(R.true)); the trailing
    N_DYN - len(R.true) entries have no MCMC reference and are left NaN (rendered as gaps).
    """
    R_true_full = np.full(N_DYN, np.nan)
    cache = REPO_ROOT / "data" / "raw" / "R_true_cache.json"
    if cache.exists():
        with open(cache) as f:
            R_true_ref = np.asarray(json.load(f)["R.true"], dtype=float)
        # R.true is the earliest len(R.true) days of the grid; align to the head.
        R_true_full[:len(R_true_ref)] = R_true_ref
    log_R_true_full = np.full(N_DYN, np.nan)
    mask = ~np.isnan(R_true_full)
    log_R_true_full[mask] = np.log(R_true_full[mask])
    return R_true_full, log_R_true_full


# --------------------------------------------------------------------------- #
# SBC diagnostics — adapted from scripts/sbc_real_r_L_embedded.py.
# --------------------------------------------------------------------------- #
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
        inside = (lo <= L_true) & (L_true <= hi)     # (N_TEST, n_dyn)
        cov[level] = inside.mean(axis=0)             # (n_dyn,)
    return cov


def per_test_cov_at_90(L_true, samples_3d):
    """Return (N_TEST,) of per-test fraction of days inside the 5-95% interval."""
    q10 = np.quantile(samples_3d, 0.05, axis=1)
    q90 = np.quantile(samples_3d, 0.95, axis=1)
    inside = (q10 <= L_true) & (L_true <= q90)
    return inside.mean(axis=1)


def plot_main(ranks, cov, samples_3d, L_test, n_dyn, n_post_samples, ks_p,
              real_q, log_R_true_full, method_label, out_path, crop_real_to=None):
    """4-panel diagnostic: SBC rank hist, per-time coverage, one recovery, real-D posterior.

    crop_real_to: if set, the real-D panel is cropped to this many leading days so the model
    posterior and the truth reference share one equal-length time axis (default None keeps the
    full n_dyn window). Only the real-D panel is affected; the SBC panels stay at n_dyn.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    days = np.arange(n_dyn)

    # Panel 1 — aggregated SBC rank histogram.
    aggregated_ranks = ranks.reshape(-1)
    ax = axes[0, 0]
    n_bins = 40
    ax.hist(aggregated_ranks, bins=n_bins, color="C0", alpha=0.8, edgecolor="white")
    expected = len(aggregated_ranks) / n_bins
    ax.axhline(expected, color="C1", linestyle="--",
               label=f"uniform expected = {expected:.0f}")
    ax.set_xlabel(f"rank of true L[t] among {n_post_samples} samples (aggregated over t)")
    ax.set_ylabel("count")
    ax.set_title(
        f"Aggregated SBC rank histogram (N_TEST x n_dyn = {len(aggregated_ranks)})\n"
        f"KS p-value vs uniform = {ks_p:.3g}"
    )
    ax.legend()

    # Panel 2 — per-time coverage at nominal levels.
    ax = axes[0, 1]
    for level, color in zip((0.5, 0.8, 0.9, 0.95), ("C0", "C2", "C1", "C3")):
        ax.plot(days, cov[level], color=color, label=f"nominal {level:.2f}")
        ax.axhline(level, color=color, linestyle=":", linewidth=0.7)
    ax.set_xlabel("day (t in dynamic phase, 0..n_dyn-1)")
    ax.set_ylabel("empirical coverage")
    ax.set_ylim(0, 1)
    ax.set_title("Per-time coverage at nominal levels")
    ax.legend(loc="lower right", fontsize=8)

    # Panel 3 — one held-out L recovery.
    ax = axes[1, 0]
    idx = samples_3d.shape[0] // 2
    s = samples_3d[idx]                              # (N_POST_SAMPLES, n_dyn)
    q10, q50, q90 = np.percentile(s, [10, 50, 90], axis=0)
    ax.fill_between(days, q10, q90, color="C0", alpha=0.3, label="post 10-90%")
    ax.plot(days, q50, color="C0", label="post median")
    ax.plot(days, L_test[idx], color="C1", linewidth=2, label="true L")
    ax.set_xlabel("day")
    ax.set_ylabel("L = log R")
    ax.set_title(f"Held-out L recovery (test idx={idx})")
    ax.legend()

    # Panel 4 — posterior over L at real D.
    ax = axes[1, 1]
    if real_q is not None:
        real_q10, real_q50, real_q90 = real_q
        # crop model posterior + truth to a common window so both share one time axis
        n_real = int(crop_real_to) if crop_real_to else n_dyn
        days_real = np.arange(n_real)
        ax.fill_between(days_real, real_q10[:n_real], real_q90[:n_real], color="C0",
                        alpha=0.3, label="post 10-90%")
        ax.plot(days_real, real_q50[:n_real], color="C0", label="post median")
        ax.plot(days_real, log_R_true_full[:n_real], color="C1", linewidth=2,
                label="log(R_true) reference")
        if crop_real_to is None:
            ref_end = int(np.sum(~np.isnan(log_R_true_full)))
            if 0 < ref_end < n_dyn:
                ax.axvline(ref_end - 0.5, color="gray", linestyle="--", linewidth=1,
                           label="R_true reference ends")
        ax.set_title(f"Posterior over L at real D (CH {method_label})")
        ax.legend()
    else:
        ax.set_title("Posterior over L at real D (disabled: --no-real-data)")
    ax.set_xlabel("day")
    ax.set_ylabel("L = log R")

    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    print(f"figure saved to {out_path}")


def plot_extra(real_samples, samples_3d, log_R_true_full, R_true_full, L_test,
               cov, n_dyn, method_label, out_path):
    """4-panel extra: real-D R posterior, per-test medians, posterior width, calibration."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    days = np.arange(n_dyn)
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # Panel 1 — posterior over R at real D.
    ax = axes[0, 0]
    if real_samples is not None:
        R_samples_real = np.exp(real_samples)
        r10, r50, r90 = np.percentile(R_samples_real, [10, 50, 90], axis=0)
        ax.fill_between(days, r10, r90, color="C0", alpha=0.3, label="post 10-90%")
        ax.plot(days, r50, color="C0", label="post median")
        ax.plot(days, R_true_full, color="C1", linewidth=2, label="R_true reference")
        ax.set_title(f"Posterior over R at real D (CH {method_label})")
        ax.legend()
    else:
        ax.set_title("Posterior over R at real D (disabled: --no-real-data)")
    ax.set_xlabel("day")
    ax.set_ylabel("R")

    # Panel 2 — population posterior medians on the test set.
    medians = np.median(samples_3d, axis=1)              # (N_TEST, n_dyn)
    ax = axes[0, 1]
    for i in range(medians.shape[0]):
        ax.plot(days, medians[i], color="C0", alpha=0.06)
    ax.plot(days, medians.mean(axis=0), color="C0", linewidth=2,
            label="mean of per-test medians")
    ax.plot(days, log_R_true_full, color="C1", linewidth=2, label="log(R_true)")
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
        ax.plot(days, err, color=color, label=f"|emp - {level:.2f}|")
    ax.axhline(0.0, color="k", linewidth=0.5)
    ax.set_xlabel("day")
    ax.set_ylabel("|empirical - nominal|")
    ax.set_title("Calibration error over time")
    ax.legend(loc="upper right", fontsize=8)

    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    print(f"figure saved to {out_path}")


def plot_test_grid(L_test, samples_3d, n_dyn, n_show, out_path):
    """N x N grid of held-out posteriors (R space), titled with per-test 90% coverage."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    n_show = min(n_show, samples_3d.shape[0])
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
        ax.set_title(f"test_idx={int(idx)}  cov@90%={per_cov_90[idx]:.2f}", fontsize=10)
        if k == 0:
            ax.legend(fontsize=8)
    for k in range(n_show, side * side):
        axes[k // side, k % side].axis("off")
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    print(f"figure saved to {out_path}")


def save_csvs(results_dir, real_samples, samples_3d, L_test, ranks, cov, n_dyn,
              ks_stat, ks_p, meta):
    """Write metric + posterior CSVs (+ raw .npz) to results_dir."""
    days = np.arange(n_dyn)

    # 1. Single-row summary metrics.
    pd.DataFrame([{
        "ks_statistic": float(ks_stat),
        "ks_pvalue": float(ks_p),
        "mean_cov_50": float(cov[0.5].mean()),
        "mean_cov_80": float(cov[0.8].mean()),
        "mean_cov_90": float(cov[0.9].mean()),
        "mean_cov_95": float(cov[0.95].mean()),
        **meta,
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

    # 4. Posterior samples at real D — L and R space, wide (only when available).
    day_cols = [f"day_{t}" for t in range(n_dyn)]
    if real_samples is not None:
        pd.DataFrame(real_samples, columns=day_cols).to_csv(
            results_dir / "posterior_samples_real_D_L.csv", index_label="sample_idx",
        )
        pd.DataFrame(np.exp(real_samples), columns=day_cols).to_csv(
            results_dir / "posterior_samples_real_D_R.csv", index_label="sample_idx",
        )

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

    # 6. Raw (N_TEST, N_POST_SAMPLES, n_dyn) tensor — .npz (CSV impractical at this size).
    np.savez_compressed(
        results_dir / "posterior_test_raw.npz",
        samples_L=samples_3d,
        samples_R=np.exp(samples_3d),
        L_test=L_test,
    )
    print(f"CSVs + npz saved to {results_dir}")


def run(args):
    device = resolve_device(args.device)
    seed_all(args.seed)
    tag = f"-{args.tag}" if args.tag else ""
    out_dir = make_results_dir(suffix=f"sbi-ou-{args.mean_kind}{tag}")
    print(f"results dir: {out_dir}\ndevice: {device}")

    mu = prior_mean_curve(args.mean_kind, N_DYN)
    prior = build_L_prior_ou(phi=args.phi, sigma=args.sigma, mu=mu, device=device)

    # 1) training data from the OU prior
    print(f"simulating {args.n_sims} (L, D) pairs from OU prior "
          f"(phi={args.phi}, sigma={args.sigma}, mean={args.mean_kind}) ...")
    L, D = simulate_training_set(args.n_sims, args.lam0, args.phi, args.sigma, mu,
                                 args.observation, args.gamma, args.seed)

    # 2) embedding + SNPE/NSF training
    embed = EpidemicEmbedding(
        summary_dim=args.summary_dim,
        cnn_branch_channels=args.cnn_branch_channels,
        lstm_hidden=args.lstm_hidden,
        lstm_layers=args.lstm_layers,
        bidirectional=args.bidirectional,
    )
    print("training SNPE (NSF + CNN/BiLSTM embedding) ...")
    posterior = train_snpe(
        prior, theta=L, x=D, density_estimator="nsf", embedding_net=embed,
        hidden_features=args.hidden_features, num_transforms=args.num_transforms,
        training_batch_size=args.batch_size, device=device,
        z_score_x="none",  # embedding already applies log1p(D); raw-count z-scoring is harmful
    )

    # 3) save posterior
    post_path = out_dir / "checkpoints" / "posterior.pkl"
    try:
        with open(post_path, "wb") as f:
            pickle.dump(posterior, f)
        print(f"saved posterior -> {post_path}")
    except Exception as e:  # pragma: no cover - pickling sbi objects can be finicky
        print(f"warning: could not pickle posterior ({e}); saving embedding weights only")
        torch.save(embed.state_dict(), out_dir / "checkpoints" / "embedding.pt")

    # 4) SBC on a held-out test set drawn from the SAME OU prior
    n_post = args.n_post_samples
    print(f"simulating {args.n_test} held-out (L, D) test pairs ...")
    L_test_t, D_test = simulate_training_set(
        args.n_test, args.lam0, args.phi, args.sigma, mu,
        args.observation, args.gamma, args.seed + 1,
    )
    L_test = L_test_t.numpy()                            # (N_TEST, N_DYN)

    print("sampling per-test posteriors and computing SBC ranks ...")
    samples_3d = np.empty((args.n_test, n_post, N_DYN), dtype=np.float32)
    ranks = np.empty((args.n_test, N_DYN), dtype=np.int64)
    for i in tqdm(range(args.n_test), desc="SBC"):
        x_obs = D_test[i].unsqueeze(0).to(device)
        s = posterior.sample(
            (n_post,), x=x_obs, show_progress_bars=False,
        ).cpu().numpy()                                  # (n_post, N_DYN)
        samples_3d[i] = s
        ranks[i] = (s < L_test[i][None, :]).sum(axis=0)

    cov = per_time_coverage(L_test, samples_3d)
    ks_stat, ks_p = kstest(ranks.reshape(-1) / n_post, "uniform")
    print(f"KS(ranks vs uniform): stat={ks_stat:.4f}  p={ks_p:.3g}")

    extras = {
        "ks_statistic": float(ks_stat),
        "ks_pvalue": float(ks_p),
        "mean_coverage_per_level": {
            f"{lvl:.2f}": float(cov[lvl].mean()) for lvl in (0.5, 0.8, 0.9, 0.95)
        },
    }

    # 5) reference R_true (length T) aligned to the tail of the N_DYN grid
    R_true_full, log_R_true_full = load_R_true_reference()

    # 6) posterior at real D (on by default; --no-real-data disables)
    real_samples = None
    real_q = None
    method_label = "n/a"
    if args.real_data:
        print("sampling posterior at real CH detections ...")
        holder = {}
        D_real, method_label = real_ch_observation(holder)
        extras["real_lam0"] = holder.get("real_lam0")
        extras["real_smoothing"] = method_label
        x_real = D_real.to(device)
        if x_real.dim() == 1:
            x_real = x_real.unsqueeze(0)
        real_samples = posterior.sample(
            (n_post,), x=x_real, show_progress_bars=False,
        ).cpu().numpy()                                  # (n_post, N_DYN)
        real_q = np.percentile(real_samples, [10, 50, 90], axis=0)

    # 7) figures
    plot_main(ranks, cov, samples_3d, L_test, N_DYN, n_post, ks_p,
              real_q, log_R_true_full, method_label,
              out_dir / "plots" / "sbc_ou_L.png")
    plot_extra(real_samples, samples_3d, log_R_true_full, R_true_full, L_test,
               cov, N_DYN, method_label, out_dir / "plots" / "sbc_ou_L_extra.png")
    plot_test_grid(L_test, samples_3d, N_DYN, args.n_test_shown,
                   out_dir / "plots" / "sbc_ou_L_test_grid.png")

    # 8) metrics JSON
    metrics = {
        "n_sims": args.n_sims,
        "n_test": args.n_test,
        "n_post_samples": n_post,
        "phi": args.phi,
        "sigma": args.sigma,
        "mean_kind": args.mean_kind,
        "n_dyn": N_DYN,
        "T": T,
        "embedding": {
            "summary_dim": args.summary_dim,
            "cnn_branch_channels": args.cnn_branch_channels,
            "lstm_hidden": args.lstm_hidden,
            "lstm_layers": args.lstm_layers,
            "bidirectional": args.bidirectional,
        },
        "density_estimator": {
            "model": "nsf",
            "hidden_features": args.hidden_features,
            "num_transforms": args.num_transforms,
        },
        "ks_statistic_ranks_vs_uniform": float(ks_stat),
        "ks_pvalue_ranks_vs_uniform": float(ks_p),
        "mean_coverage_per_level": {
            f"{lvl:.2f}": float(cov[lvl].mean()) for lvl in (0.5, 0.8, 0.9, 0.95)
        },
        "per_time_coverage": {
            f"{lvl:.2f}": cov[lvl].tolist() for lvl in (0.5, 0.8, 0.9, 0.95)
        },
    }
    if real_q is not None:
        metrics["posterior_at_real_D"] = {
            "q10": real_q[0].tolist(),
            "q50": real_q[1].tolist(),
            "q90": real_q[2].tolist(),
            "log_R_true": [None if np.isnan(v) else float(v) for v in log_R_true_full],
        }
    metrics_path = out_dir / "sbc_ou_metrics.json"
    with metrics_path.open("w") as f:
        json.dump(metrics, f, indent=2)
    print(f"metrics saved to {metrics_path}")

    # 9) CSVs + raw .npz
    save_meta = {
        "n_sims": args.n_sims,
        "n_test": args.n_test,
        "n_post_samples": n_post,
        "phi": args.phi,
        "sigma": args.sigma,
        "mean_kind": args.mean_kind,
        "n_dyn": N_DYN,
    }
    save_csvs(out_dir, real_samples, samples_3d, L_test, ranks, cov, N_DYN,
              ks_stat, ks_p, save_meta)

    dump_config(out_dir, vars(args), extras=extras)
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
    p.add_argument("--gamma", type=float, default=None, help="overdispersion for negbin")
    p.add_argument("--lam0", type=float, default=LAM0_SEED_DEFAULT)
    p.add_argument("--summary-dim", type=int, default=128)
    p.add_argument("--cnn-branch-channels", type=int, default=32)
    p.add_argument("--lstm-hidden", type=int, default=128)
    p.add_argument("--lstm-layers", type=int, default=2)
    p.add_argument("--bidirectional", action=argparse.BooleanOptionalAction,
                   default=True)  # --bidirectional / --no-bidirectional
    p.add_argument("--hidden-features", type=int, default=128)
    p.add_argument("--num-transforms", type=int, default=8)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--n-test", type=int, default=200,
                   help="held-out SBC test cases drawn from the OU prior")
    p.add_argument("--n-test-shown", type=int, default=9,
                   help="number of test cases shown in the test-grid figure")
    p.add_argument("--n-post-samples", type=int, default=2000)
    p.add_argument("--device", default="auto")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--tag", default="")  # results-dir suffix (e.g. SLURM job id)
    p.add_argument("--real-data", action=argparse.BooleanOptionalAction, default=True,
                   help="posterior inference + panels on the real Swiss CH detections "
                        "(--no-real-data to skip)")
    p.add_argument("--smoke", action="store_true",
                   help="tiny run to check wiring (overrides n-sims/n-test/batch/post-samples)")
    args = p.parse_args()
    if args.observation == "negbin" and args.gamma is None:
        p.error("--gamma is required when --observation negbin")
    if args.smoke:
        args.n_sims = min(args.n_sims, 400)
        args.batch_size = 50
        args.n_post_samples = 200
        args.n_test = min(args.n_test, 16)
        args.n_test_shown = min(args.n_test_shown, 4)
    run(args)


if __name__ == "__main__":
    main()
