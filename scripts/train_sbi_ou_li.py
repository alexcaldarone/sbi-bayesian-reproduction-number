"""End-to-end amortized SBI over the JOINT (log-R path L, infections I) with the OU prior.

Normalizing-flow counterpart to scripts/train_li.py's autoregressive-Gaussian
``TransformerLIFlow`` / ``LIFlow``: instead of factorising p(L, I | D) into per-step diagonal
Gaussians, this trains a single sbi NSF/MAF flow over the flat target [L, log1p(I)] (2*N_DYN dims),
conditioned on a CNN/BiLSTM embedding of D, with training pairs drawn from the stationary OU process.

Pipeline mirrors scripts/train_sbi_ou.py (which targets L only):
  1. Stationary OU prior over L (+ a full-support placeholder over y=log1p(I); see
     training.priors.build_L_y_prior_ou for why I cannot have an independent marginal prior).
  2. Simulate (L, I, D) triples from the SAME OU process (latent="ou").
  3. Train SNPE with an NSF (default) or MAF density estimator + CNN/BiLSTM embedding.
  4. SBC + per-time coverage on BOTH the L block (R = exp L) and the I block, on a held-out OU
     test set, and — by default — posterior inference on the real Swiss CH detections.
  5. Save the posterior, figures, a metrics JSON, and CSVs.

The L-block diagnostics reuse the helper suite from scripts/train_sbi_ou.py verbatim; the I-block
gets its own (linear-space) figure + coverage/KS.

Examples:
  python -m scripts.train_sbi_ou_li --smoke                       # tiny, fast wiring check
  python -m scripts.train_sbi_ou_li --n-sims 30000 --device cuda
  python -m scripts.train_sbi_ou_li --density-estimator maf --mean-kind smooth
"""

from __future__ import annotations

import argparse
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
from scripts.train_sbi_ou import (
    LAM0_SEED_DEFAULT, load_R_true_reference, per_time_coverage, plot_extra,
    plot_main, plot_test_grid, real_ch_observation, save_csvs,
)
from sbi_bayesianreproductionnumber.evaluation.sigma_recovery import (
    plot_sigma_posterior,
    plot_sigma_posterior_examples,
    sigma_recovery_metrics,
)
from sbi_bayesianreproductionnumber.models.estimators import JointLISequenceEstimator
from sbi_bayesianreproductionnumber.models.sbi import TransformerEpidemicEmbedding
from sbi_bayesianreproductionnumber.simulator.constants import K_w, N_DYN, T
from sbi_bayesianreproductionnumber.simulator.latent_process import prior_mean_curve
from sbi_bayesianreproductionnumber.training.priors import (
    SIGMA_PRIOR_HI,
    SIGMA_PRIOR_LO,
    draw_sigma,
)
from sbi_bayesianreproductionnumber.training.simulate_dataset import simulate_L_I_D_batch


def simulate_li_training_set(n_sims, lam0_seed, phi, sigma, mu, observation, gamma, seed,
                             infer_sigma=False, sigma_lo=SIGMA_PRIOR_LO, sigma_hi=SIGMA_PRIOR_HI):
    """Draw (L, I, D) triples from the OU prior. theta rows are dummy (OU is param-free).

    With ``infer_sigma=False`` returns (L, I, D) at the fixed ``sigma`` (unchanged behaviour).
    With ``infer_sigma=True`` draws a fresh ``sigma`` per row from log-Uniform(``sigma_lo``,
    ``sigma_hi``), reject-resamples explosive/extinct paths, and returns a 4th element
    ``sigma_stack (n_sims,)``.
    """
    dummy_theta = torch.zeros(n_sims, 2)
    latent_params = {"phi": phi, "sigma": sigma, "mu": mu}
    if infer_sigma:
        rng = np.random.default_rng(seed)
        sigmas = draw_sigma(n_sims, rng, lo=sigma_lo, hi=sigma_hi)
        return simulate_L_I_D_batch(  # (L, I, D, sigma_stack)
            dummy_theta, lam0_seed, observation=observation, gamma=gamma, seed=seed,
            latent="ou", latent_params=latent_params, sigmas=sigmas,
        )
    L, I, D = simulate_L_I_D_batch(
        dummy_theta, lam0_seed, observation=observation, gamma=gamma, seed=seed,
        latent="ou", latent_params=latent_params,
    )
    return L, I, D  # (n_sims, N_DYN), (n_sims, N_DYN), (n_sims, T)


def sbc_sample_blocks(posterior, D_test, L_test, I_test, n_post, device,
                      return_sigma=False):
    """Sample [L, log1p(I)[, log sigma]] posteriors per test obs; split into blocks.

    Returns (L_samples, I_samples, L_ranks, I_ranks) where the *_samples are
    (N_TEST, n_post, N_DYN) and *_ranks are (N_TEST, N_DYN). I is mapped back from y=log1p(I).
    With ``return_sigma`` (target includes the trailing log-sigma coord) also returns
    ``sigma_s`` (N_TEST, n_post) with sigma = exp(last coord).
    """
    n_test = D_test.shape[0]
    L_s = np.empty((n_test, n_post, N_DYN), dtype=np.float32)
    I_s = np.empty((n_test, n_post, N_DYN), dtype=np.float32)
    L_ranks = np.empty((n_test, N_DYN), dtype=np.int64)
    I_ranks = np.empty((n_test, N_DYN), dtype=np.int64)
    sigma_s = np.empty((n_test, n_post), dtype=np.float32) if return_sigma else None
    for i in tqdm(range(n_test), desc="SBC"):
        x_obs = D_test[i].unsqueeze(0).to(device)
        s = posterior.sample((n_post,), x=x_obs, show_progress_bars=False).cpu().numpy()
        ls = s[:, :N_DYN]
        is_ = np.expm1(s[:, N_DYN:2 * N_DYN]).clip(min=0.0)
        L_s[i], I_s[i] = ls, is_
        L_ranks[i] = (ls < L_test[i][None, :]).sum(axis=0)
        I_ranks[i] = (is_ < I_test[i][None, :]).sum(axis=0)
        if return_sigma:
            sigma_s[i] = np.exp(s[:, -1])
    if return_sigma:
        return L_s, I_s, L_ranks, I_ranks, sigma_s
    return L_s, I_s, L_ranks, I_ranks


def load_I_true_reference():
    """Cached MCMC 'true' Poisson infections, head-aligned to the N_DYN grid; NaN over the tail.

    Mirrors `train_sbi_ou.load_R_true_reference`: read `data/raw/I_true_poisson.csv`, drop the
    first K_w seed infections (so day j lines up with the dynamic grid), and write the resulting
    ~90 values into the head of a length-N_DYN array (trailing days stay NaN).
    """
    I_true_full = np.full(N_DYN, np.nan)
    csv = REPO_ROOT / "data" / "raw" / "I_true_poisson.csv"
    if csv.exists():
        I_dyn = pd.read_csv(csv)["I"].to_numpy(dtype=float)[K_w:]
        I_true_full[:len(I_dyn)] = I_dyn
    return I_true_full


def plot_i_block(ranks, cov, samples_3d, I_test, real_I, n_dyn, n_post, ks_p, out_path,
                 i_true_full=None, crop_real_to=None):
    """4-panel I-block diagnostic (linear infections space): rank hist, coverage, recovery, real D.

    i_true_full / crop_real_to: if given, the real-D panel overlays the true infections and crops
    both the posterior and the truth to `crop_real_to` leading days so they share one time axis.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    days = np.arange(n_dyn)

    # Panel 1 — aggregated SBC rank histogram (I).
    ax = axes[0, 0]
    agg = ranks.reshape(-1)
    n_bins = 40
    ax.hist(agg, bins=n_bins, color="C4", alpha=0.8, edgecolor="white")
    expected = len(agg) / n_bins
    ax.axhline(expected, color="C1", linestyle="--", label=f"uniform expected = {expected:.0f}")
    ax.set_xlabel(f"rank of true I[t] among {n_post} samples (aggregated over t)")
    ax.set_ylabel("count")
    ax.set_title(f"Aggregated SBC rank histogram — I  (KS p vs uniform = {ks_p:.3g})")
    ax.legend()

    # Panel 2 — per-time coverage (I).
    ax = axes[0, 1]
    for level, color in zip((0.5, 0.8, 0.9, 0.95), ("C0", "C2", "C1", "C3")):
        ax.plot(days, cov[level], color=color, label=f"nominal {level:.2f}")
        ax.axhline(level, color=color, linestyle=":", linewidth=0.7)
    ax.set_xlabel("day (t in dynamic phase, 0..n_dyn-1)")
    ax.set_ylabel("empirical coverage")
    ax.set_ylim(0, 1)
    ax.set_title("Per-time coverage at nominal levels — I")
    ax.legend(loc="lower right", fontsize=8)

    # Panel 3 — one held-out I recovery.
    ax = axes[1, 0]
    idx = samples_3d.shape[0] // 2
    q10, q50, q90 = np.percentile(samples_3d[idx], [10, 50, 90], axis=0)
    ax.fill_between(days, q10, q90, color="C4", alpha=0.3, label="post 10-90%")
    ax.plot(days, q50, color="C4", label="post median")
    ax.plot(days, I_test[idx], color="C1", linewidth=2, label="true I")
    ax.set_xlabel("day")
    ax.set_ylabel("infections I")
    ax.set_title(f"Held-out I recovery (test idx={idx})")
    ax.legend()

    # Panel 4 — posterior over I at real D (cropped to the truth window so lengths match).
    ax = axes[1, 1]
    if real_I is not None:
        n_real = int(crop_real_to) if crop_real_to else n_dyn
        days_real = np.arange(n_real)
        r10, r50, r90 = np.percentile(real_I, [10, 50, 90], axis=0)
        ax.fill_between(days_real, r10[:n_real], r90[:n_real], color="C4", alpha=0.3,
                        label="post 10-90%")
        ax.plot(days_real, r50[:n_real], color="C4", label="post median")
        if i_true_full is not None:
            ax.plot(days_real, np.asarray(i_true_full)[:n_real], color="C1", linewidth=2,
                    label="true Poisson I")
        ax.set_title("Posterior over I at real CH D")
        ax.legend()
    else:
        ax.set_title("Posterior over I at real D (disabled: --no-real-data)")
    ax.set_xlabel("day")
    ax.set_ylabel("infections I")

    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    print(f"figure saved to {out_path}")


def run(args):
    device = resolve_device(args.device)
    seed_all(args.seed)
    tag = f"-{args.tag}" if args.tag else ""
    out_dir = make_results_dir(suffix=f"sbi-ou-li-{args.mean_kind}{tag}")
    print(f"results dir: {out_dir}\ndevice: {device}")

    mu = prior_mean_curve(args.mean_kind, N_DYN)

    # 1) training data (L, I, D) from the OU prior
    print(f"simulating {args.n_sims} (L, I, D) triples from OU prior "
          f"(phi={args.phi}, sigma={args.sigma}, mean={args.mean_kind}) ...")
    if args.infer_sigma:
        L, I, D, sigma_train = simulate_li_training_set(
            args.n_sims, args.lam0, args.phi, args.sigma, mu,
            args.observation, args.gamma, args.seed,
            infer_sigma=True, sigma_lo=args.sigma_lo, sigma_hi=args.sigma_hi)
    else:
        L, I, D = simulate_li_training_set(args.n_sims, args.lam0, args.phi, args.sigma, mu,
                                           args.observation, args.gamma, args.seed)
        sigma_train = None

    # 2) estimator: NSF/MAF flow over [L, log1p(I)] + summary embedding (CNN/BiLSTM or transformer)
    embedding = None
    if args.embedding == "transformer":
        embedding = TransformerEpidemicEmbedding(
            summary_dim=args.summary_dim, d_model=args.d_model, n_heads=args.n_heads,
            n_encoder_layers=args.n_encoder_layers, n_cross_layers=args.n_cross_layers,
            dim_feedforward=args.dim_feedforward, dropout=args.dropout,
            use_delay_bias=args.use_delay_bias, num_summary_tokens=args.num_summary_tokens,
            use_latent_self_attention=args.use_latent_self_attention,
        )
    est = JointLISequenceEstimator(
        phi=args.phi, sigma=args.sigma, mean_kind=args.mean_kind, mu=mu,
        density_estimator=args.density_estimator,
        summary_dim=args.summary_dim, cnn_branch_channels=args.cnn_branch_channels,
        lstm_hidden=args.lstm_hidden, lstm_layers=args.lstm_layers,
        bidirectional=args.bidirectional, hidden_features=args.hidden_features,
        num_transforms=args.num_transforms, embedding=embedding, device=device,
        infer_sigma=args.infer_sigma, sigma_lo=args.sigma_lo, sigma_hi=args.sigma_hi,
    )
    emb_label = "transformer" if args.embedding == "transformer" else "CNN/BiLSTM"
    tgt_label = "[L, log1p(I), log sigma]" if args.infer_sigma else "[L, log1p(I)]"
    print(f"training SNPE ({args.density_estimator.upper()} + {emb_label} embedding) "
          f"over {tgt_label} ({est.target_dim} dims) ...")
    est.fit(L, I, D, sigma=sigma_train, training_batch_size=args.batch_size,
            learning_rate=args.learning_rate, stop_after_epochs=args.stop_after_epochs,
            clip_max_norm=args.clip_max_norm, max_num_epochs=args.max_num_epochs)
    posterior = est.posterior

    # 3) save posterior
    post_path = out_dir / "checkpoints" / "posterior.pkl"
    try:
        with open(post_path, "wb") as f:
            pickle.dump(posterior, f)
        print(f"saved posterior -> {post_path}")
    except Exception as e:  # pragma: no cover - pickling sbi objects can be finicky
        print(f"warning: could not pickle posterior ({e}); saving embedding weights only")
        torch.save(est.embedding.state_dict(), out_dir / "checkpoints" / "embedding.pt")

    # 4) SBC on a held-out test set drawn from the SAME OU prior
    n_post = args.n_post_samples
    print(f"simulating {args.n_test} held-out (L, I, D) test triples ...")
    sigma_test = None
    if args.infer_sigma:
        L_test_t, I_test_t, D_test, sigma_test_t = simulate_li_training_set(
            args.n_test, args.lam0, args.phi, args.sigma, mu,
            args.observation, args.gamma, args.seed + 1,
            infer_sigma=True, sigma_lo=args.sigma_lo, sigma_hi=args.sigma_hi)
        sigma_test = sigma_test_t.numpy()
    else:
        L_test_t, I_test_t, D_test = simulate_li_training_set(
            args.n_test, args.lam0, args.phi, args.sigma, mu,
            args.observation, args.gamma, args.seed + 1,
        )
    L_test, I_test = L_test_t.numpy(), I_test_t.numpy()

    print("sampling per-test posteriors and computing SBC ranks (L and I) ...")
    sigma_metrics = None
    if args.infer_sigma:
        L_s, I_s, L_ranks, I_ranks, sigma_s = sbc_sample_blocks(
            posterior, D_test, L_test, I_test, n_post, device, return_sigma=True)
        sigma_metrics = sigma_recovery_metrics(sigma_test, sigma_s)
        print(f"sigma recovery: KS p={sigma_metrics['ks_pvalue_ranks_vs_uniform']:.3g}  "
              f"rmse={sigma_metrics['rmse']:.4f}  cov95={sigma_metrics['cov95']:.3f}  "
              f"post_sd={sigma_metrics['post_sd_mean']:.4f}")
    else:
        L_s, I_s, L_ranks, I_ranks = sbc_sample_blocks(
            posterior, D_test, L_test, I_test, n_post, device)

    L_cov = per_time_coverage(L_test, L_s)
    I_cov = per_time_coverage(I_test, I_s)
    L_ks_stat, L_ks_p = kstest(L_ranks.reshape(-1) / n_post, "uniform")
    I_ks_stat, I_ks_p = kstest(I_ranks.reshape(-1) / n_post, "uniform")
    print(f"KS(L ranks vs uniform): stat={L_ks_stat:.4f}  p={L_ks_p:.3g}")
    print(f"KS(I ranks vs uniform): stat={I_ks_stat:.4f}  p={I_ks_p:.3g}")

    # 5) reference R_true (L/R panels) + true I (I panel); crop real-D panels to the truth window
    R_true_full, log_R_true_full = load_R_true_reference()
    I_true_full = load_I_true_reference()
    n_ref = int(np.sum(~np.isnan(log_R_true_full))) or None  # common real-D plot length (~90)

    # 6) posterior at real D (on by default; --no-real-data disables)
    real_L = real_I = real_q = sig_real = None
    method_label = "n/a"
    extras = {}
    if args.real_data:
        print("sampling posterior at real CH detections ...")
        holder = {}
        D_real, method_label = real_ch_observation(holder)
        extras["real_lam0"] = holder.get("real_lam0")
        extras["real_smoothing"] = method_label
        x_real = D_real.to(device)
        if x_real.dim() == 1:
            x_real = x_real.unsqueeze(0)
        s_real = posterior.sample((n_post,), x=x_real, show_progress_bars=False).cpu().numpy()
        real_L = s_real[:, :N_DYN]
        real_I = np.expm1(s_real[:, N_DYN:2 * N_DYN]).clip(min=0.0)
        real_q = np.percentile(real_L, [10, 50, 90], axis=0)
        if args.infer_sigma:
            sig_real = np.exp(s_real[:, -1])
            extras["real_sigma_median"] = float(np.median(sig_real))
            extras["real_sigma_q05"] = float(np.percentile(sig_real, 5))
            extras["real_sigma_q95"] = float(np.percentile(sig_real, 95))
            print(f"real-D sigma posterior: median={np.median(sig_real):.4f} "
                  f"[{np.percentile(sig_real, 5):.4f}, {np.percentile(sig_real, 95):.4f}]")

    # 7) metrics JSON (both blocks) — written BEFORE figures so a plotting error can never
    #    discard a completed (expensive) training + SBC run.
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
        "target": "[L, log1p(I), log sigma]" if args.infer_sigma else "[L, log1p(I)]",
        "target_dim": est.target_dim,
        "infer_sigma": args.infer_sigma,
        "embedding": {
            "kind": args.embedding,
            "summary_dim": args.summary_dim,
            "cnn_branch_channels": args.cnn_branch_channels,
            "lstm_hidden": args.lstm_hidden,
            "lstm_layers": args.lstm_layers,
            "bidirectional": args.bidirectional,
            "transformer": {
                "d_model": args.d_model,
                "n_heads": args.n_heads,
                "n_encoder_layers": args.n_encoder_layers,
                "n_cross_layers": args.n_cross_layers,
                "dim_feedforward": args.dim_feedforward,
                "dropout": args.dropout,
                "use_delay_bias": args.use_delay_bias,
                "num_summary_tokens": args.num_summary_tokens,
                "use_latent_self_attention": args.use_latent_self_attention,
            },
        },
        "density_estimator": {
            "model": args.density_estimator,
            "hidden_features": args.hidden_features,
            "num_transforms": args.num_transforms,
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
    if sigma_metrics is not None:
        metrics["sigma"] = sigma_metrics
    metrics_path = out_dir / "sbc_ou_li_metrics.json"
    with metrics_path.open("w") as f:
        json.dump(metrics, f, indent=2)
    print(f"metrics saved to {metrics_path}")

    # 9) CSVs — L block reuses save_csvs; I block gets a coverage CSV
    save_meta = {
        "n_sims": args.n_sims, "n_test": args.n_test, "n_post_samples": n_post,
        "phi": args.phi, "sigma": args.sigma, "mean_kind": args.mean_kind, "n_dyn": N_DYN,
    }
    save_csvs(out_dir, real_L, L_s, L_test, L_ranks, L_cov, N_DYN,
              L_ks_stat, L_ks_p, save_meta)
    pd.DataFrame({
        "day": np.arange(N_DYN),
        "cov_50": I_cov[0.5], "cov_80": I_cov[0.8],
        "cov_90": I_cov[0.9], "cov_95": I_cov[0.95],
    }).to_csv(out_dir / "coverage_per_time_I.csv", index=False)

    extras.update({"L_ks_pvalue": float(L_ks_p), "I_ks_pvalue": float(I_ks_p)})
    dump_config(out_dir, vars(args), extras=extras)

    # 10) figures LAST and non-fatal — the posterior, metrics JSON and CSVs are already on disk,
    #     so a plotting bug warns but never throws away a completed run.
    try:
        plot_main(L_ranks, L_cov, L_s, L_test, N_DYN, n_post, L_ks_p,
                  real_q, log_R_true_full, method_label, out_dir / "plots" / "sbc_ou_L.png",
                  crop_real_to=n_ref)
        plot_extra(real_L, L_s, log_R_true_full, R_true_full, L_test,
                   L_cov, N_DYN, method_label, out_dir / "plots" / "sbc_ou_L_extra.png")
        plot_test_grid(L_test, L_s, N_DYN, args.n_test_shown,
                       out_dir / "plots" / "sbc_ou_L_test_grid.png")
        plot_i_block(I_ranks, I_cov, I_s, I_test, real_I, N_DYN, n_post, I_ks_p,
                     out_dir / "plots" / "sbc_ou_I.png",
                     i_true_full=I_true_full, crop_real_to=n_ref)
        if args.infer_sigma:
            plot_sigma_posterior_examples(
                sigma_test, sigma_s,
                out_dir / "plots" / "sbc_ou_sigma_posterior_examples.png",
                prior_lo=args.sigma_lo, prior_hi=args.sigma_hi)
            if sig_real is not None:
                plot_sigma_posterior(
                    sig_real, out_dir / "plots" / "sbc_ou_sigma_posterior_real.png",
                    prior_lo=args.sigma_lo, prior_hi=args.sigma_hi,
                    title="Posterior over sigma at real CH detections")
    except Exception as e:
        import traceback
        print(f"WARNING: plotting failed ({e!r}); posterior, metrics JSON and CSVs were "
              f"already saved to {out_dir}.")
        traceback.print_exc()

    print(f"\nDone. Artifacts in {out_dir}")
    return out_dir


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--n-sims", type=int, default=20000)
    p.add_argument("--phi", type=float, default=0.95)
    p.add_argument("--sigma", type=float, default=0.08)
    p.add_argument("--infer-sigma", action=argparse.BooleanOptionalAction, default=False,
                   help="infer the AR(1) innovation SD sigma: draw it per-sim from "
                        "log-Uniform(--sigma-lo, --sigma-hi) with reject-resample and append "
                        "log sigma as the last target coordinate (target dim 2*N_DYN+1). "
                        "With --no-infer-sigma (default) sigma is the fixed --sigma.")
    p.add_argument("--sigma-lo", type=float, default=SIGMA_PRIOR_LO)
    p.add_argument("--sigma-hi", type=float, default=SIGMA_PRIOR_HI)
    p.add_argument("--mean-kind", choices=["flat", "smooth"], default="flat")
    p.add_argument("--observation", choices=["poisson", "negbin"], default="poisson")
    p.add_argument("--gamma", type=float, default=None, help="overdispersion for negbin")
    p.add_argument("--lam0", type=float, default=LAM0_SEED_DEFAULT)
    p.add_argument("--density-estimator", choices=["nsf", "maf"], default="nsf",
                   help="sbi normalizing-flow family for the [L, log1p(I)] target")
    p.add_argument("--embedding", choices=["cnn_lstm", "transformer"], default="cnn_lstm",
                   help="summary network conditioning the flow on D")
    p.add_argument("--summary-dim", type=int, default=128)
    # CNN/BiLSTM embedding (--embedding cnn_lstm)
    p.add_argument("--cnn-branch-channels", type=int, default=32)
    p.add_argument("--lstm-hidden", type=int, default=128)
    p.add_argument("--lstm-layers", type=int, default=2)
    p.add_argument("--bidirectional", action=argparse.BooleanOptionalAction,
                   default=True)  # --bidirectional / --no-bidirectional
    # transformer embedding (--embedding transformer)
    p.add_argument("--d-model", type=int, default=128)
    p.add_argument("--n-heads", type=int, default=4)
    p.add_argument("--n-encoder-layers", type=int, default=1,
                   help="shallow by default: deeper stacks collapsed to a constant embedding")
    p.add_argument("--n-cross-layers", type=int, default=1)
    p.add_argument("--dim-feedforward", type=int, default=256)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--use-delay-bias", action=argparse.BooleanOptionalAction,
                   default=True)  # --use-delay-bias / --no-use-delay-bias
    p.add_argument("--num-summary-tokens", type=int, default=1,
                   help="number of learned transformer pooling queries before projection")
    p.add_argument("--use-latent-self-attention", action=argparse.BooleanOptionalAction,
                   default=False,
                   help="add latent-day self-attention after each cross-attention layer")
    p.add_argument("--hidden-features", type=int, default=128)
    p.add_argument("--num-transforms", type=int, default=8)
    p.add_argument("--batch-size", type=int, default=256)
    # SNPE training controls (forwarded to sbi's train). Lower LR + more patience help the
    # transformer embedding actually learn instead of collapsing while the flow fits the prior.
    p.add_argument("--learning-rate", type=float, default=1e-4,
                   help="Adam LR (sbi default 5e-4; lowered to 1e-4 to avoid embedding collapse)")
    p.add_argument("--stop-after-epochs", type=int, default=30,
                   help="early-stopping patience on validation log-prob (sbi default 20)")
    p.add_argument("--clip-max-norm", type=float, default=5.0,
                   help="gradient-norm clip (sbi default 5.0)")
    p.add_argument("--max-num-epochs", type=int, default=2147483647,
                   help="hard cap on training epochs (sbi default: no cap)")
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
    if args.num_summary_tokens < 1:
        p.error("--num-summary-tokens must be >= 1")
    if args.smoke:
        args.n_sims = min(args.n_sims, 400)
        args.batch_size = 50
        args.n_post_samples = 200
        args.n_test = min(args.n_test, 16)
        args.n_test_shown = min(args.n_test_shown, 4)
    run(args)


if __name__ == "__main__":
    main()
