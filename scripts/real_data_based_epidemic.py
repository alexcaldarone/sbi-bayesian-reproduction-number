"""
Implements an epidemic simulator based on the CH smoothed real data.
"""

import datetime
import json
import numpy as np

from scripts._common import REPO_ROOT, SRC_PATH  # noqa: F401 — SRC_PATH side-effect adds src/ to sys.path
from sbi_bayesianreproductionnumber.simulator.data import stl_smooth, load_ch_window
from sbi_bayesianreproductionnumber.simulator.kernels import (
    get_delay_distribution,
    get_infectivity_profile,
)


_R_TRUE_CACHE = None


def _load_r_true_cache():
    global _R_TRUE_CACHE
    if _R_TRUE_CACHE is None:
        with open(REPO_ROOT / "data" / "raw" / "R_true_cache.json") as f:
            r = json.load(f)
        _R_TRUE_CACHE = (
            np.asarray(r["R.true"], dtype=float),
            np.asarray(r["mu.0_vec"], dtype=float),
        )
    return _R_TRUE_CACHE


_LAM_CAP = 1e6


def simulate_epidemic_real_data_batch(taus, K_w=12, K_m=28,
                                      observation="poisson", gamma=None,
                                      rng=None, r_e_mode="real_r"):
    """Batched real-R-anchored simulator.

    taus: array-like of shape (N,) — one tau per trajectory.
    r_e_mode:
        "real_r" — R_e = R_true broadcast over batch (D depends only on R_true).
                   L is still computed (for diagnostic plots) but unused.
        "exp_L"  — R_e = exp(L) where L = log(R_true) + cumsum(N(0, tau²)).
                   D depends on the noisy L path. Required for L-recovery SBI.

    Returns (R_e, I, D) with shapes (N, n_dyn), (N, K_w + n_dyn), (N, T_D)
    where n_dyn = len(R_true) and T_D = n_dyn - K_m + 1.
    """
    if rng is None:
        rng = np.random.default_rng()

    taus = np.asarray(taus, dtype=float)
    N = taus.shape[0]

    R_true, mu_0_vec = _load_r_true_cache()
    n_dyn = len(R_true)
    T = n_dyn - K_m + 1
    if T < 1:
        raise ValueError(f"len(R_true)={n_dyn} too short for K_m={K_m}")
    if len(mu_0_vec) != K_w:
        raise ValueError(f"mu_0_vec has length {len(mu_0_vec)} but K_w={K_w}")

    _w_np = get_infectivity_profile(K_w).numpy()
    _delay_probs_np = get_delay_distribution(K_m).numpy()
    w_rev = _w_np[::-1]

    # L random walk — fully vectorized over batch.
    L_true = np.log(R_true)
    noise = np.zeros((N, n_dyn))
    noise[:, 1:] = rng.standard_normal((N, n_dyn - 1)) * taus[:, None]
    L = L_true[None, :] + np.cumsum(noise, axis=1)  # (N, n_dyn)

    if r_e_mode == "real_r":
        R_e = np.broadcast_to(R_true[None, :], (N, n_dyn)).copy()
    elif r_e_mode == "exp_L":
        R_e = np.exp(L)
    else:
        raise ValueError(f"r_e_mode must be 'real_r' or 'exp_L', got {r_e_mode!r}")

    # Seed I[:, :K_w]: batched Poisson(mu_0_vec) broadcast over N.
    I = np.zeros((N, K_w + n_dyn))
    I[:, :K_w] = rng.poisson(np.broadcast_to(mu_0_vec, (N, K_w)))

    # Dynamics: sequential over i, vectorized over N.
    for i in range(n_dyn):
        conv = (I[:, i:i + K_w] * w_rev[None, :]).sum(axis=1)  # (N,)
        lam = np.clip(R_e[:, i] * conv, 0.0, _LAM_CAP)
        if observation == "poisson":
            I[:, K_w + i] = rng.poisson(lam)
        elif observation == "negbin":
            if gamma is None:
                raise ValueError("gamma required for observation='negbin'")
            safe_lam = np.maximum(lam, 1e-30)
            mu = np.where(lam > 0, rng.gamma(gamma, safe_lam / gamma), 0.0)
            mu = np.clip(mu, 0.0, _LAM_CAP)
            I[:, K_w + i] = rng.poisson(mu)
        else:
            raise ValueError(observation)

    # Delay distribution — batched multinomial via binomial chain.
    cum_p = np.cumsum(_delay_probs_np)
    cond_p = np.empty(K_m)
    cond_p[0] = _delay_probs_np[0]
    for k in range(1, K_m - 1):
        denom = 1.0 - cum_p[k - 1]
        cond_p[k] = _delay_probs_np[k] / denom if denom > 1e-30 else 0.0
    cond_p[K_m - 1] = 1.0  # absorbs the rest

    n_inf_all = I[:, K_w:].astype(np.int64)  # (N, n_dyn)
    flat = n_inf_all.reshape(-1)             # (N * n_dyn,)
    counts_flat = np.empty((N * n_dyn, K_m), dtype=np.int64)
    remaining = flat.copy()
    for k in range(K_m - 1):
        c = rng.binomial(remaining, cond_p[k])
        counts_flat[:, k] = c
        remaining -= c
    counts_flat[:, K_m - 1] = remaining
    counts = counts_flat.reshape(N, n_dyn, K_m)

    # Scatter counts → D. Only the per-i k-slice that lands in [0, T) contributes.
    D = np.zeros((N, T))
    for i in range(n_dyn):
        k_start = max(0, K_m - 1 - i)
        k_end = min(K_m, T + K_m - 1 - i)
        if k_start < k_end:
            ks = np.arange(k_start, k_end)
            D[:, i + 1 - K_m + ks] += counts[:, i, ks]

    return R_e, I, D


def simulate_epidemic_real_data(theta, lam0_seed, K_w=12, K_m=28,
                                observation="poisson", gamma=None, rng=None):
    """Single-sample wrapper around `simulate_epidemic_real_data_batch`.

    theta:        [tau, log_R0] — only tau is used; log_R0 is ignored.
    lam0_seed:    unused in real-R mode (seed comes from Poisson(mu_0_vec)).
    """
    R_e, I, D = simulate_epidemic_real_data_batch(
        np.asarray([float(theta[0])], dtype=float),
        K_w=K_w, K_m=K_m,
        observation=observation, gamma=gamma, rng=rng,
    )
    return R_e[0], I[0], D[0]


def plot_R_true_vs_simulated(R_true, simulated_R_list):
    import matplotlib.pyplot as plt
    plt.figure(figsize=(10, 6))
    for i, R_sim in enumerate(simulated_R_list):
        plt.plot(R_sim, color="C0", alpha=0.5,
                 label="Simulated R" if i == 0 else None)
    plt.plot(R_true, color="C1", linewidth=2, label="True R")
    plt.title("True R vs simulated R trajectories")
    plt.xlabel("Day")
    plt.ylabel("R")
    plt.legend()
    plt.show()


def plot_D_real_vs_simulated(real_D, simulated_D_list, method_label):
    import matplotlib.pyplot as plt
    plt.figure(figsize=(10, 6))
    for i, D_sim in enumerate(simulated_D_list):
        plt.plot(D_sim, color="C0", alpha=0.4,
                 label="Simulated D" if i == 0 else None)
    plt.plot(real_D, color="C1", linewidth=2, label=f"Real D ({method_label})")
    plt.title("Real vs simulated detections")
    plt.xlabel("Day")
    plt.ylabel("D")
    plt.legend()
    plt.show()


def plot_explosion_diagnostics(real_D, simulated_D_list, simulated_R_list,
                               R_true, tau):
    import matplotlib.pyplot as plt

    sim_D = np.stack(simulated_D_list)
    sim_R = np.stack(simulated_R_list)
    peak_D = sim_D.max(axis=1)
    peak_R = sim_R.max(axis=1)
    real_peak = float(np.max(real_D))
    R_true_peak = float(np.max(R_true))

    fracs = {k: float(np.mean(peak_D > k * real_peak)) for k in (2, 5, 10)}

    L_true = np.log(R_true)
    L_dev_sum = (np.log(sim_R) - L_true).sum(axis=1)
    T = sim_D.shape[1]
    n_dyn = sim_R.shape[1]
    theoretical_sd = tau * np.sqrt(n_dyn * (n_dyn + 1) * (2 * n_dyn + 1) / 6.0)
    empirical_sd = float(np.std(L_dev_sum))

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    ax = axes[0, 0]
    # Histogram on log scale needs log bins to render usefully.
    log_bins = np.logspace(np.log10(max(peak_D.min(), 1.0)),
                           np.log10(peak_D.max()), 50)
    ax.hist(peak_D, bins=log_bins, color="C0", alpha=0.8)
    ax.axvline(real_peak, color="C1", linestyle="--",
               label=f"real peak = {real_peak:.0f}")
    ax.set_xscale("log")
    ax.set_xlabel("peak D (log scale)")
    ax.set_ylabel("count")
    ax.set_title(
        "Peak D distribution\n"
        f"frac(peak > 2x) = {fracs[2]:.2f}   "
        f"frac(>5x) = {fracs[5]:.2f}   "
        f"frac(>10x) = {fracs[10]:.2f}"
    )
    ax.legend()

    ax = axes[0, 1]
    ax.hist(peak_R, bins=50, color="C0", alpha=0.8)
    ax.axvline(R_true_peak, color="C1", linestyle="--",
               label=f"R_true peak = {R_true_peak:.2f}")
    ax.set_xlabel("peak R")
    ax.set_ylabel("count")
    ax.set_title("Peak R distribution")
    ax.legend()

    ax = axes[1, 0]
    q10, q50, q90 = np.percentile(sim_D, [10, 50, 90], axis=0)
    days = np.arange(T)
    ax.fill_between(days, np.maximum(q10, 1e-1), q90,
                    color="C0", alpha=0.3, label="sim D 10-90%")
    ax.plot(days, np.maximum(q50, 1e-1), color="C0", label="sim D median")
    ax.plot(days, real_D, color="C1", linewidth=2, label="real D")
    ax.set_yscale("log")
    ax.set_xlabel("day")
    ax.set_ylabel("D (log scale)")
    ax.set_title("Per-day quantile band of simulated D vs real D")
    ax.legend()

    ax = axes[1, 1]
    ax.hist(L_dev_sum, bins=50, color="C0", alpha=0.8)
    ax.axvline(0.0, color="k", linestyle=":", linewidth=1)
    ax.set_xlabel(r"$\sum_t (L_t - L_{true,t})$")
    ax.set_ylabel("count")
    ax.set_title(
        "Integrated L deviation\n"
        f"empirical SD = {empirical_sd:.2f}   "
        rf"theoretical $\tau\sqrt{{T(T+1)(2T+1)/6}}$ = {theoretical_sd:.2f}"
    )

    fig.tight_layout()
    plt.show()


def generate_and_plot(n, theta, lam0_seed, K_w=12, K_m=28,
                      observation="poisson", gamma=None, rng=None):
    with open(REPO_ROOT / "data" / "raw" / "R_true_cache.json") as f:
        r = json.load(f)
    R_true = np.asarray(r["R.true"], dtype=float)
    # R_true is L over the full dynamic phase: n_dyn = T + K_m - 1.
    T = len(R_true) - K_m + 1

    # window_start aligns with cache t.1 = 2020-08-31 (CH row index 190).
    ch_raw = load_ch_window(
        REPO_ROOT / "data" / "raw" / "COVID19Cases_geoRegion_July14.csv",
        window_start=datetime.date(2020, 8, 31),
        T=T,
    )
    ch_smoothed, method_label = stl_smooth(ch_raw)
    real_D = ch_smoothed.numpy()

    taus = np.full(n, float(theta[0]))
    R_e_batch, _, D_batch = simulate_epidemic_real_data_batch(
        taus, K_w=K_w, K_m=K_m,
        observation=observation, gamma=gamma, rng=rng,
    )
    simulated_R_list = list(R_e_batch)
    simulated_D_list = list(D_batch)

    plot_R_true_vs_simulated(R_true, simulated_R_list)
    plot_D_real_vs_simulated(real_D, simulated_D_list, method_label)
    plot_explosion_diagnostics(real_D, simulated_D_list, simulated_R_list,
                               R_true, tau=float(theta[0]))


if __name__ == "__main__":
    theta = np.array([0.01, np.log(1)])
    lam0_seed = 300
    generate_and_plot(n=500, theta=theta, lam0_seed=lam0_seed)
