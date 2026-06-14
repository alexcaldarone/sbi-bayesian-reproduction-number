"""End-to-end amortized SBI over the log-R trajectory with the stationary OU prior.

Pipeline:
  1. Build the stationary AR(1)/OU prior over the 127-dim L = log R path
     (build_L_prior_ou) — anchored to a prior mean (mu=0 "flat" or a gentle "smooth"
     hump), NOT to real data.
  2. Simulate (L, D) training pairs from the SAME OU process (latent="ou").
  3. Train SNPE with an NSF density estimator + CNN/BiLSTM embedding on D.
  4. Save the posterior + config.
  5. Demo inference: recover the posterior over R for a held-out simulated epidemic
     (default) and, optionally, for the real Swiss CH detections (--real-data).

This replaces the random-walk prior whose prior-predictive degenerates (see
scripts/prior_predictive_check.py and .claude/notes/degeneration-proof.md).

Examples:
  python -m scripts.train_sbi_ou --smoke                  # tiny, fast wiring check
  python -m scripts.train_sbi_ou --n-sims 30000 --device cuda
  python -m scripts.train_sbi_ou --mean-kind smooth --real-data
"""

from __future__ import annotations

import argparse
import datetime
import pickle

import numpy as np
import torch

from scripts._common import (  # noqa: F401 — import adds src/ to sys.path
    REPO_ROOT, dump_config, make_results_dir, resolve_device, seed_all,
)
from sbi_bayesianreproductionnumber.simulator.constants import K_m, K_w, N_DYN, T
from sbi_bayesianreproductionnumber.simulator.epidemic import simulate_epidemic_np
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


def held_out_observation(lam0_seed, phi, sigma, mu, observation, gamma, rng):
    """One simulated epidemic from the OU prior: returns (L_true (N_DYN,), D_obs (T,))."""
    R_e, _, D = simulate_epidemic_np(
        theta=(0.0, 0.0), lam0_seed=lam0_seed, T=T, K_w=K_w, K_m=K_m,
        observation=observation, gamma=gamma, rng=rng,
        latent="ou", latent_params={"phi": phi, "sigma": sigma, "mu": mu},
    )
    L_true = np.log(np.maximum(R_e, 1e-30))
    return L_true, torch.tensor(D, dtype=torch.float32)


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


def sample_R_posterior(posterior, D_obs, n_samples, device):
    """Sample L | D_obs and return R = exp(L) as (n_samples, N_DYN) numpy."""
    s = posterior.sample((n_samples,), x=D_obs.to(device))
    s = s.cpu().numpy()
    return np.exp(s)


def plot_recovery(R_samples, R_true, title, out_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    q05, q50, q95 = np.percentile(R_samples, [5, 50, 95], axis=0)
    days = np.arange(R_samples.shape[1])
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.fill_between(days, q05, q95, color="C0", alpha=0.3, label="posterior 5-95%")
    ax.plot(days, q50, color="C0", label="posterior median")
    if R_true is not None:
        ax.plot(days, R_true, color="C1", lw=2, label="true R")
    ax.axhline(1.0, color="k", ls=":", lw=1)
    ax.set_xlabel("time index (L grid, 1-K_m .. T-1)")
    ax.set_ylabel("R")
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


def coverage(R_samples, R_true, levels=(0.5, 0.9, 0.95)):
    L_samples = np.log(np.maximum(R_samples, 1e-30))
    L_true = np.log(np.maximum(R_true, 1e-30))
    out = {}
    for lev in levels:
        lo, hi = (1 - lev) / 2, 1 - (1 - lev) / 2
        q_lo = np.quantile(L_samples, lo, axis=0)
        q_hi = np.quantile(L_samples, hi, axis=0)
        out[lev] = float(((L_true >= q_lo) & (L_true <= q_hi)).mean())
    return out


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

    # 3) save posterior + config
    post_path = out_dir / "checkpoints" / "posterior.pkl"
    try:
        with open(post_path, "wb") as f:
            pickle.dump(posterior, f)
        print(f"saved posterior -> {post_path}")
    except Exception as e:  # pragma: no cover - pickling sbi objects can be finicky
        print(f"warning: could not pickle posterior ({e}); saving embedding weights only")
        torch.save(embed.state_dict(), out_dir / "checkpoints" / "embedding.pt")

    extras = {}

    # 4) demo: recover R for a held-out simulated epidemic
    rng = np.random.default_rng(args.seed + 1)
    L_true, D_obs = held_out_observation(args.lam0, args.phi, args.sigma, mu,
                                         args.observation, args.gamma, rng)
    R_samp = sample_R_posterior(posterior, D_obs, args.n_post_samples, device)
    cov = coverage(R_samp, np.exp(L_true))
    extras["sim_coverage"] = cov
    print(f"held-out simulated coverage (target=level): {cov}")
    plot_recovery(R_samp, np.exp(L_true),
                  f"OU-SBI recovery on held-out simulation (mean={args.mean_kind})",
                  out_dir / "plots" / "recovery_simulated.png")

    # 5) optional: real Swiss CH detections
    if args.real_data:
        holder = {}
        D_real, label = real_ch_observation(holder)
        extras["real_lam0"] = holder.get("real_lam0")
        extras["real_smoothing"] = label
        R_real = sample_R_posterior(posterior, D_real, args.n_post_samples, device)
        cache = REPO_ROOT / "data" / "raw" / "R_true_cache.json"
        R_ref = None
        if cache.exists():
            import json
            with open(cache) as f:
                R_ref_T = np.asarray(json.load(f)["R.true"], dtype=float)  # length T
            R_ref = np.full(N_DYN, np.nan)
            R_ref[N_DYN - T:] = R_ref_T  # align to tail of the L grid
        plot_recovery(R_real, R_ref,
                      f"OU-SBI posterior on real CH detections (mean={args.mean_kind})",
                      out_dir / "plots" / "recovery_real_ch.png")
        print("saved real-CH recovery plot (MCMC R_true overlaid for reference if cached)")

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
    p.add_argument("--n-post-samples", type=int, default=2000)
    p.add_argument("--device", default="auto")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--tag", default="")  # results-dir suffix (e.g. SLURM job id)
    p.add_argument("--real-data", action="store_true",
                   help="also run posterior inference on the real Swiss CH detections")
    p.add_argument("--smoke", action="store_true",
                   help="tiny run to check wiring (overrides n-sims/batch/post-samples)")
    args = p.parse_args()
    if args.observation == "negbin" and args.gamma is None:
        p.error("--gamma is required when --observation negbin")
    if args.smoke:
        args.n_sims = min(args.n_sims, 400)
        args.batch_size = 50
        args.n_post_samples = 200
    run(args)


if __name__ == "__main__":
    main()
