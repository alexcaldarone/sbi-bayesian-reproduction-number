"""SBC validation for NPE trained on the real-R simulator.

Quick PoC: train NPE on (tau, D) pairs from the prototype simulator
(`scripts.real_data_based_epidemic.simulate_epidemic_real_data`), then run
Simulation-Based Calibration on a held-out test set to check whether the
trained posterior is calibrated. Single-file PoC, no library integration.

Output: timestamped results dir with `sbc_real_r.png` (4-panel diagnostic)
and `sbc_metrics.json`.
"""

import datetime
import json
import numpy as np
import torch
from scipy.stats import kstest
from sbi.inference import SNPE
from sbi.utils import BoxUniform
from tqdm import tqdm

from scripts._common import REPO_ROOT, make_results_dir, seed_all
from scripts.real_data_based_epidemic import simulate_epidemic_real_data_batch
from sbi_bayesianreproductionnumber.simulator.data import (
    load_ch_window,
    stl_smooth,
)


N_TRAIN = 100_000
N_TEST = 200
N_POST_SAMPLES = 1000
TAU_LOW, TAU_HIGH = 0.003, 0.1
SEED = 17
K_M = 28


def simulate_batch(taus, rng, desc=""):
    _, _, D = simulate_epidemic_real_data_batch(
        np.asarray(taus, dtype=float), rng=rng,
    )
    return D.astype(np.float32)


def coverage_at_levels(tau_true_arr, post_samples_list,
                       levels=(0.5, 0.8, 0.9, 0.95)):
    cov = {}
    for level in levels:
        lo_q, hi_q = (1 - level) / 2, 1 - (1 - level) / 2
        inside = []
        for tau_true, samples in zip(tau_true_arr, post_samples_list):
            lo, hi = np.quantile(samples, [lo_q, hi_q])
            inside.append(float(lo <= tau_true <= hi))
        cov[level] = float(np.mean(inside))
    return cov


def main():
    seed_all(SEED)
    rng = np.random.default_rng(SEED)
    results_dir = make_results_dir()

    prior = BoxUniform(
        low=torch.tensor([TAU_LOW], dtype=torch.float32),
        high=torch.tensor([TAU_HIGH], dtype=torch.float32),
    )

    print(f"Generating {N_TRAIN} training pairs...")
    taus_train = prior.sample((N_TRAIN,)).numpy().flatten()
    D_train = simulate_batch(taus_train, rng, desc="train sims")
    theta_train = torch.from_numpy(taus_train.astype(np.float32)).unsqueeze(1)
    x_train = torch.from_numpy(D_train)

    print(f"Generating {N_TEST} held-out test pairs...")
    taus_test = prior.sample((N_TEST,)).numpy().flatten()
    D_test = simulate_batch(taus_test, rng, desc="test sims")

    print("Training NPE...")
    inference = SNPE(prior=prior, density_estimator="maf")
    inference.append_simulations(theta_train, x_train)
    estimator = inference.train(show_train_summary=True)
    posterior = inference.build_posterior(estimator)

    print("Computing SBC ranks and posteriors on test set...")
    ranks = []
    post_samples_list = []
    for i in tqdm(range(N_TEST), desc="SBC"):
        x_obs = torch.from_numpy(D_test[i]).unsqueeze(0)
        samples = posterior.sample(
            (N_POST_SAMPLES,), x=x_obs, show_progress_bars=False,
        ).numpy().flatten()
        rank = int((samples < taus_test[i]).sum())
        ranks.append(rank)
        post_samples_list.append(samples)
    ranks = np.asarray(ranks)
    post_means = np.array([s.mean() for s in post_samples_list])

    cov = coverage_at_levels(taus_test, post_samples_list)
    ks_stat, ks_p = kstest(ranks / N_POST_SAMPLES, "uniform")

    # Posterior at the real CH window. T_D matches the simulator's internal length.
    print("Sampling posterior at real D...")
    with open(REPO_ROOT / "data" / "raw" / "R_true_cache.json") as f:
        r_cache = json.load(f)
    T_D = len(r_cache["R.true"]) - K_M + 1

    ch_raw = load_ch_window(
        REPO_ROOT / "data" / "raw" / "COVID19Cases_geoRegion_July14.csv",
        window_start=datetime.date(2020, 8, 31),
        T=T_D,
    )
    real_D_t, method_label = stl_smooth(ch_raw)
    real_D = real_D_t.numpy().astype(np.float32)
    x_real = torch.from_numpy(real_D).unsqueeze(0)
    samples_real = posterior.sample(
        (N_POST_SAMPLES,), x=x_real, show_progress_bars=False,
    ).numpy().flatten()

    # Diagnostic figure.
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    ax = axes[0, 0]
    n_bins = 30
    ax.hist(ranks, bins=n_bins, color="C0", alpha=0.8, edgecolor="white")
    expected = N_TEST / n_bins
    ax.axhline(expected, color="C1", linestyle="--",
               label=f"uniform expected = {expected:.1f}")
    ax.set_xlabel(f"rank of true τ among {N_POST_SAMPLES} posterior samples")
    ax.set_ylabel("count")
    ax.set_title(f"SBC rank histogram\nKS p-value vs uniform = {ks_p:.3f}")
    ax.legend()

    ax = axes[0, 1]
    nominal = sorted(cov.keys())
    empirical = [cov[k] for k in nominal]
    ax.plot([0, 1], [0, 1], color="gray", linestyle=":", label="ideal")
    ax.scatter(nominal, empirical, color="C0", s=100, zorder=3)
    for n_lvl, e_lvl in zip(nominal, empirical):
        ax.annotate(
            f"{e_lvl:.2f}", xy=(n_lvl, e_lvl), xytext=(7, 5),
            textcoords="offset points", fontsize=9,
        )
    ax.set_xlabel("nominal coverage")
    ax.set_ylabel("empirical coverage")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_title("Coverage diagnostic")
    ax.legend()

    ax = axes[1, 0]
    ax.scatter(taus_test, post_means, color="C0", alpha=0.5, s=18)
    ax.plot([TAU_LOW, TAU_HIGH], [TAU_LOW, TAU_HIGH],
            color="gray", linestyle=":", label="ideal recovery")
    ax.set_xlabel("true τ")
    ax.set_ylabel("posterior mean τ")
    ax.set_xlim(TAU_LOW, TAU_HIGH)
    ax.set_title(f"Recovery scatter (n={N_TEST})")
    ax.legend()

    ax = axes[1, 1]
    ax.hist(samples_real, bins=40, color="C0", alpha=0.8, edgecolor="white")
    ax.axvline(TAU_LOW, color="gray", linestyle="--", linewidth=1)
    ax.axvline(TAU_HIGH, color="gray", linestyle="--", linewidth=1,
               label=f"prior support [{TAU_LOW}, {TAU_HIGH}]")
    ax.set_xlabel("τ")
    ax.set_ylabel("count")
    ax.set_title(
        f"Posterior at real D (CH {method_label})\n"
        f"mean = {samples_real.mean():.4f},  sd = {samples_real.std():.4f}"
    )
    ax.legend()

    fig.tight_layout()
    fig_path = results_dir / "sbc_real_r.png"
    fig.savefig(fig_path, dpi=120)
    plt.close(fig)
    print(f"figure saved to {fig_path}")

    metrics = {
        "n_train": N_TRAIN,
        "n_test": N_TEST,
        "n_post_samples": N_POST_SAMPLES,
        "tau_prior": [TAU_LOW, TAU_HIGH],
        "T_D": T_D,
        "ks_statistic_ranks_vs_uniform": float(ks_stat),
        "ks_pvalue_ranks_vs_uniform": float(ks_p),
        "coverage": cov,
        "posterior_at_real_D": {
            "mean": float(samples_real.mean()),
            "sd": float(samples_real.std()),
            "q05": float(np.quantile(samples_real, 0.05)),
            "q50": float(np.quantile(samples_real, 0.50)),
            "q95": float(np.quantile(samples_real, 0.95)),
        },
    }
    metrics_path = results_dir / "sbc_metrics.json"
    with metrics_path.open("w") as f:
        json.dump(metrics, f, indent=2)
    print(f"metrics saved to {metrics_path}")

    print("\n=== summary ===")
    print(f"SBC KS p-value vs uniform: {ks_p:.3f}  "
          f"(>0.05 ≈ ranks plausibly uniform)")
    for lvl, c in cov.items():
        print(f"  coverage @ {lvl:.2f} nominal: {c:.2f}")
    print(f"posterior at real D: mean={samples_real.mean():.4f}, "
          f"sd={samples_real.std():.4f}")


if __name__ == "__main__":
    main()
