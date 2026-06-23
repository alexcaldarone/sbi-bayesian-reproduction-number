"""Prior-predictive check: stationary OU prior vs. the naive random walk.

Demonstrates, *without grounding in real data*, that:
  - the random-walk (RW) prior on L = log R produces degenerate prior-predictive
    epidemics (explosion to the numerical cap or extinction to 0), while
  - the stationary AR(1)/OU prior keeps trajectories in a realistic band.

The key quantitative signature is the standard deviation of the integrated log-R path
sum_t L_t: O(T^{3/2}) for the RW (super-diffusive) vs O(sqrt(T)) for the OU (diffusive).
See .claude/notes/degeneration-proof.md.

Run:
    python scripts/prior_predictive_check.py            # default N, both mu variants
    python scripts/prior_predictive_check.py --n 5000 --no-show
"""

from __future__ import annotations

import argparse

import numpy as np

from scripts._common import REPO_ROOT, seed_all  # noqa: F401 — adds src/ to sys.path
from sbi_bayesianreproductionnumber.simulator.constants import (
    K_m, K_w, LAM_NUMERIC_CAP, N_DYN, T,
)
from sbi_bayesianreproductionnumber.simulator.epidemic import simulate_epidemic_np
from sbi_bayesianreproductionnumber.simulator.latent_process import (
    integrated_sd, ou_stationary_cov, prior_mean_curve,
)

# Generic plausible seed level (number of initial infections). NOT data-derived; only
# needs to be large enough that stochastic extinction is negligible under mu=0.
LAM0_SEED = 300.0


def _draw(n, *, latent, latent_params, lam0_seed, rng):
    """Return arrays: peak_R (n,), peak_I (n,), peak_D (n,), sumL (n,), D_paths (n, T)."""
    peak_R = np.empty(n)
    peak_I = np.empty(n)
    peak_D = np.empty(n)
    sum_L = np.empty(n)
    D_paths = np.empty((n, T))
    for i in range(n):
        R_e, I, D = simulate_epidemic_np(
            theta=(0.0, 0.0), lam0_seed=lam0_seed, T=T, K_w=K_w, K_m=K_m,
            latent=latent, latent_params=latent_params, rng=rng,
        )
        peak_R[i] = R_e.max()
        peak_I[i] = I.max()
        peak_D[i] = D.max()
        sum_L[i] = np.log(np.maximum(R_e, 1e-30)).sum()
        D_paths[i] = D
    return peak_R, peak_I, peak_D, sum_L, D_paths


def _report(label, peak_R, peak_I, peak_D, sum_L, theo_sd):
    cap_hit = float(np.mean(peak_I >= 0.99 * LAM_NUMERIC_CAP))
    extinct = float(np.mean(peak_D == 0))
    realistic = float(np.mean((peak_D > 0) & (peak_I < 0.99 * LAM_NUMERIC_CAP)))
    emp_sd = float(np.std(sum_L))
    print(f"\n[{label}]")
    print(f"  frac exploded (I hits {LAM_NUMERIC_CAP:.0e} cap) : {cap_hit:.3f}")
    print(f"  frac extinct  (peak D == 0)                 : {extinct:.3f}")
    print(f"  frac realistic (0 < peak D, no cap)         : {realistic:.3f}")
    print(f"  sd(sum_t L_t)  empirical / theoretical      : {emp_sd:.2f} / {theo_sd:.2f}")
    print(f"  median peak R / peak D                      : "
          f"{np.median(peak_R):.2f} / {np.median(peak_D):.1f}")
    return dict(cap_hit=cap_hit, extinct=extinct, realistic=realistic,
               emp_sd=emp_sd, theo_sd=theo_sd)


def run(n=2000, phi=0.95, sigma=0.08, tau_rw=0.1, lam0_seed=LAM0_SEED,
        seed=0, show=True, save=True):
    seed_all(seed)
    rng = np.random.default_rng(seed)

    n_steps = N_DYN  # length of the L path

    # --- random walk (naive), driven by theta=(tau, log_R0) ---
    pr_rw = _draw_rw(n, tau=tau_rw, lam0_seed=lam0_seed, rng=rng)
    # RW theoretical sd of sum_t L_t (L_0 fixed): tau * sqrt((n-1) n (2n-1) / 6)
    nn = n_steps
    rw_theo = tau_rw * np.sqrt((nn - 1) * nn * (2 * nn - 1) / 6.0)

    # --- stationary OU, both prior means ---
    cov = ou_stationary_cov(n_steps, phi, sigma)
    ou_theo = integrated_sd(cov)
    variants = {}
    for kind in ("flat", "smooth"):
        mu = prior_mean_curve(kind, n_steps)
        params = {"phi": phi, "sigma": sigma, "mu": mu}
        variants[kind] = _draw(n, latent="ou", latent_params=params,
                               lam0_seed=lam0_seed, rng=rng)

    print("=" * 68)
    print(f"Prior-predictive check  (n={n}, T={T}, N_DYN={N_DYN})")
    print(f"OU: phi={phi}, sigma={sigma} (stationary sd of L = "
          f"{sigma / np.sqrt(1 - phi**2):.3f});  RW: tau={tau_rw}")
    print("=" * 68)
    stats = {}
    stats["rw"] = _report("RW (naive)", *pr_rw[:4], theo_sd=rw_theo)
    for kind in ("flat", "smooth"):
        stats[f"ou_{kind}"] = _report(f"OU mu={kind}", *variants[kind][:4],
                                     theo_sd=ou_theo)

    # Sanity assertions: RW degenerates, OU does not.
    assert stats["rw"]["theo_sd"] > 3 * ou_theo, "expected RW integrated-sd >> OU"
    assert stats["rw"]["cap_hit"] + stats["rw"]["extinct"] > 0.25, \
        "expected a large fraction of RW draws to degenerate"
    for kind in ("flat", "smooth"):
        s = stats[f"ou_{kind}"]
        assert s["cap_hit"] < 0.05, f"OU {kind}: too many explosions ({s['cap_hit']})"
        assert s["realistic"] > 0.85, f"OU {kind}: too few realistic ({s['realistic']})"
        assert abs(s["emp_sd"] - s["theo_sd"]) < 0.25 * s["theo_sd"] + 0.5, \
            f"OU {kind}: integrated sd off theory"
    print("\nAll sanity checks passed: RW degenerates, OU stays in a realistic band.")

    if save or show:
        _plot(pr_rw, variants, rw_theo, ou_theo, phi, sigma, tau_rw, show=show, save=save)
    return stats


def _draw_rw(n, *, tau, lam0_seed, rng):
    """RW is driven by theta=(tau, log_R0); log_R0=0."""
    peak_R = np.empty(n); peak_I = np.empty(n); peak_D = np.empty(n)
    sum_L = np.empty(n); D_paths = np.empty((n, T))
    for i in range(n):
        R_e, I, D = simulate_epidemic_np(
            theta=(tau, 0.0), lam0_seed=lam0_seed, T=T, K_w=K_w, K_m=K_m,
            latent="rw", rng=rng,
        )
        peak_R[i] = R_e.max(); peak_I[i] = I.max(); peak_D[i] = D.max()
        sum_L[i] = np.log(np.maximum(R_e, 1e-30)).sum(); D_paths[i] = D
    return peak_R, peak_I, peak_D, sum_L, D_paths


def _plot(pr_rw, variants, rw_theo, ou_theo, phi, sigma, tau_rw, show, save):
    import matplotlib
    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    series = [("RW (naive)", pr_rw, rw_theo, "C3"),
              ("OU mu=flat", variants["flat"], ou_theo, "C0"),
              ("OU mu=smooth", variants["smooth"], ou_theo, "C2")]

    # Top row: peak-D distribution (log scale).
    for ax, (label, pr, _theo, color) in zip(axes[0], series):
        peak_D = pr[2]
        pos = peak_D[peak_D > 0]
        if pos.size:
            bins = np.logspace(0, np.log10(max(pos.max(), 10)), 50)
            ax.hist(pos, bins=bins, color=color, alpha=0.8)
            ax.set_xscale("log")
        ax.set_title(f"{label}\npeak D  (extinct frac={np.mean(peak_D == 0):.2f})")
        ax.set_xlabel("peak D (log)")
        ax.set_ylabel("count")

    # Bottom row: integrated-L deviation distribution + theoretical sd.
    for ax, (label, pr, theo, color) in zip(axes[1], series):
        sum_L = pr[3]
        ax.hist(sum_L - sum_L.mean(), bins=50, color=color, alpha=0.8)
        ax.set_title(f"{label}\nsum_t L_t: emp sd={np.std(sum_L):.1f}, "
                     f"theory={theo:.1f}")
        ax.set_xlabel(r"$\sum_t L_t$ (centered)")
        ax.set_ylabel("count")

    fig.suptitle("Prior-predictive: stationary OU stays bounded; RW explodes/extinguishes "
                 f"(OU phi={phi}, sigma={sigma}; RW tau={tau_rw})", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.96))

    if save:
        out = REPO_ROOT / "results"
        out.mkdir(exist_ok=True)
        path = out / "prior_predictive_check.png"
        fig.savefig(path, dpi=130)
        print(f"\nsaved figure -> {path}")
    if show:
        plt.show()
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=2000)
    p.add_argument("--phi", type=float, default=0.95)
    p.add_argument("--sigma", type=float, default=0.08)
    p.add_argument("--tau-rw", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no-show", action="store_true")
    args = p.parse_args()
    run(n=args.n, phi=args.phi, sigma=args.sigma, tau_rw=args.tau_rw,
        seed=args.seed, show=not args.no_show)


if __name__ == "__main__":
    main()
