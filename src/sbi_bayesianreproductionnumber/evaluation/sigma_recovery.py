"""Recovery / calibration diagnostics for the inferred AR(1) innovation SD ``sigma``.

``sigma`` is a single global scalar per detection sequence (not a per-day trajectory), so it
reuses the scalar-target metric helpers built for tau^2: :func:`evaluation.metrics.summary`
(bias/rmse/cov95/width95) and :func:`evaluation.metrics.evaluate_multi_coverage` (coverage at
several nominal levels). On top of those this module adds the sigma-SBC rank test and — for the
variable-length flow-matching model — the length-stratified curves that show whether sigma
becomes more identifiable as the observed window ``T`` grows (posterior sigma-SD shrinking with T
is the expected signature; posterior ~ prior at very short T is the identifiability floor, not a
failure).
"""

from __future__ import annotations

import numpy as np
from scipy.stats import kstest

from .metrics import evaluate_multi_coverage, summary


def sigma_bundles(true_sigma: np.ndarray, sigma_samples: np.ndarray) -> tuple[dict, dict]:
    """Build the ``metrics.summary`` and ``metrics.evaluate_multi_coverage`` input dicts.

    ``true_sigma`` (N,) — the sigma each test case was simulated with.
    ``sigma_samples`` (N, S) — S posterior sigma draws per case.
    """
    true = np.asarray(true_sigma, dtype=float)
    s = np.asarray(sigma_samples, dtype=float)
    q025 = np.quantile(s, 0.025, axis=1)
    q975 = np.quantile(s, 0.975, axis=1)
    ranks = (s < true[:, None]).sum(axis=1)  # SBC rank: #draws below the truth
    summary_out = {"mean": s.mean(axis=1), "true": true, "q025": q025, "q975": q975}
    coverage_out = {"true": true, "q025": q025, "q975": q975,
                    "ranks": ranks, "n_samples": s.shape[1]}
    return summary_out, coverage_out


def sigma_recovery_metrics(true_sigma: np.ndarray, sigma_samples: np.ndarray) -> dict:
    """Scalar recovery + calibration summary for sigma (bias/rmse/coverage/KS)."""
    summary_out, coverage_out = sigma_bundles(true_sigma, sigma_samples)
    n = coverage_out["n_samples"]
    ks_stat, ks_p = kstest(coverage_out["ranks"] / n, "uniform")
    return {
        **summary(summary_out),  # bias, rmse, cov95, width95 on sigma
        "ks_statistic_ranks_vs_uniform": float(ks_stat),
        "ks_pvalue_ranks_vs_uniform": float(ks_p),
        "coverage_multi": {f"{lvl:.2f}": v
                           for lvl, v in evaluate_multi_coverage(coverage_out).items()},
        "post_sd_mean": float(sigma_samples.std(axis=1).mean()),
        "n_cases": int(len(true_sigma)),
        "n_post": int(n),
    }


def sigma_recovery_by_length(true_sigma: np.ndarray, sigma_samples: np.ndarray,
                             lengths: np.ndarray, n_bins: int = 4) -> list[dict]:
    """Per-T-bin recovery + the identifiability curve (mean posterior sigma-SD vs T).

    Bins the test cases by observed length ``T`` into ``n_bins`` quantile bins and, per bin,
    reports the recovery/calibration metrics plus the mean posterior sigma-SD (the value that
    should fall as T grows). Returns one dict per non-empty bin, ordered by increasing T.
    """
    lengths = np.asarray(lengths)
    true_sigma = np.asarray(true_sigma, dtype=float)
    sigma_samples = np.asarray(sigma_samples, dtype=float)
    edges = np.unique(np.quantile(lengths, np.linspace(0.0, 1.0, n_bins + 1)))
    out = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        # last bin closed on the right so the longest cases are included
        sel = (lengths >= lo) & (lengths <= hi) if hi == edges[-1] else \
              (lengths >= lo) & (lengths < hi)
        if sel.sum() == 0:
            continue
        m = sigma_recovery_metrics(true_sigma[sel], sigma_samples[sel])
        m.update({
            "T_lo": float(lo), "T_hi": float(hi),
            "T_mean": float(lengths[sel].mean()),
            "n_in_bin": int(sel.sum()),
        })
        out.append(m)
    return out


def plot_sigma_recovery(true_sigma: np.ndarray, sigma_samples: np.ndarray,
                        lengths: np.ndarray, out_path, n_bins: int = 4) -> None:
    """4-panel sigma diagnostic: SBC ranks, recovery scatter, sigma-SD vs T, reliability."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    true = np.asarray(true_sigma, dtype=float)
    s = np.asarray(sigma_samples, dtype=float)
    lengths = np.asarray(lengths)
    n_post = s.shape[1]
    ranks = (s < true[:, None]).sum(axis=1)
    med = np.median(s, axis=1)

    bins = sigma_recovery_by_length(true, s, lengths, n_bins=n_bins)
    edges = np.unique(np.quantile(lengths, np.linspace(0.0, 1.0, n_bins + 1)))

    fig, axes = plt.subplots(2, 2, figsize=(13, 9))

    # 1) aggregated SBC rank histogram for sigma
    ax = axes[0, 0]
    nb = 20
    ax.hist(ranks / n_post, bins=nb, color="C0", alpha=0.8, edgecolor="white")
    ax.axhline(len(ranks) / nb, color="C1", ls="--", label="uniform expected")
    _, ks_p = kstest(ranks / n_post, "uniform")
    ax.set_title(f"sigma SBC ranks (KS p vs uniform = {ks_p:.3g})")
    ax.set_xlabel("normalized rank of true sigma"); ax.set_ylabel("count"); ax.legend()

    # 2) recovery scatter: posterior median vs true, colored by T
    ax = axes[0, 1]
    sc = ax.scatter(true, med, c=lengths, cmap="viridis", s=14, alpha=0.8)
    lim = [min(true.min(), med.min()), max(true.max(), med.max())]
    ax.plot(lim, lim, "k--", lw=1, label="identity")
    ax.set_title("sigma recovery (median vs true)")
    ax.set_xlabel("true sigma"); ax.set_ylabel("posterior median sigma")
    fig.colorbar(sc, ax=ax, label="T"); ax.legend()

    # 3) identifiability curve: mean posterior sigma-SD vs T bin
    ax = axes[1, 0]
    if bins:
        tmid = [b["T_mean"] for b in bins]
        psd = [b["post_sd_mean"] for b in bins]
        ax.plot(tmid, psd, "o-", color="C3")
    ax.set_title("identifiability: mean posterior sigma-SD vs T\n(down = sigma better identified)")
    ax.set_xlabel("observed length T (bin mean)"); ax.set_ylabel("mean posterior SD(sigma)")

    # 4) reliability by T bin: empirical vs nominal coverage
    ax = axes[1, 1]
    levels = [0.5, 0.8, 0.9, 0.95]
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="perfect")
    for b in bins:
        cov = b["coverage_multi"]
        ax.plot(levels, [cov[f"{lv:.2f}"] for lv in levels], "o-",
                label=f"T~{b['T_mean']:.0f}")
    ax.set_xlim(0.4, 1); ax.set_ylim(0, 1)
    ax.set_title("sigma reliability by T (below diagonal = overconfident)")
    ax.set_xlabel("nominal coverage"); ax.set_ylabel("empirical coverage"); ax.legend(fontsize=8)

    fig.suptitle(f"sigma recovery / calibration  (n={len(true)}, T edges={edges.round(0).tolist()})")
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    print(f"figure saved to {out_path}")


def _prior_overlay(ax, prior_lo, prior_hi):
    """Shade the log-Uniform prior support and overlay its density (p(s)=1/(s·ln(hi/lo)))."""
    if prior_lo is None or prior_hi is None:
        return
    ax.axvspan(prior_lo, prior_hi, color="gray", alpha=0.12, label="prior support")
    xs = np.linspace(prior_lo, prior_hi, 200)
    ax.plot(xs, 1.0 / (xs * np.log(prior_hi / prior_lo)), color="gray", ls=":", lw=1.2,
            label="log-Uniform prior")


def plot_sigma_posterior(sigma_samples: np.ndarray, out_path, *,
                         true_sigma: float | None = None,
                         prior_lo: float | None = None, prior_hi: float | None = None,
                         title: str = "sigma posterior", color: str = "C0") -> None:
    """Histogram of a single sigma posterior with median + 90% CI.

    Shades the log-Uniform prior support (and overlays its density) so the reader can see how
    much the data sharpened sigma relative to the prior; draws an optional true-sigma line.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    s = np.asarray(sigma_samples, dtype=float).reshape(-1)
    med = float(np.median(s))
    q05, q95 = np.percentile(s, [5, 95])
    fig, ax = plt.subplots(figsize=(7, 4.5))
    _prior_overlay(ax, prior_lo, prior_hi)
    ax.hist(s, bins=40, density=True, color=color, alpha=0.75, edgecolor="white",
            label="posterior")
    ax.axvline(med, color="C3", lw=1.6, label=f"median = {med:.3f}")
    ax.axvline(q05, color="C3", ls="--", lw=1.0)
    ax.axvline(q95, color="C3", ls="--", lw=1.0, label=f"90% CI = [{q05:.3f}, {q95:.3f}]")
    if true_sigma is not None:
        ax.axvline(float(true_sigma), color="C1", lw=2.0, label=f"true = {float(true_sigma):.3f}")
    ax.set_xlabel("sigma (AR(1) innovation SD)")
    ax.set_ylabel("density")
    ax.set_title(title)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    print(f"figure saved to {out_path}")


def plot_sigma_posterior_examples(true_sigma: np.ndarray, sigma_samples: np.ndarray,
                                  out_path, *, n_show: int = 6,
                                  prior_lo: float | None = None, prior_hi: float | None = None,
                                  lengths: np.ndarray | None = None) -> None:
    """Small-multiples of held-out sigma posteriors, each with its true sigma marked.

    Cases are chosen to span ``T`` (if ``lengths`` given) else true sigma, so the grid shows how
    the posterior concentrates across the range (orange = true, red = median / dashed 90% CI).
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    true = np.asarray(true_sigma, dtype=float)
    s = np.asarray(sigma_samples, dtype=float)
    n = len(true)
    if n == 0:
        return
    n_show = int(min(n_show, n))
    key = np.asarray(lengths) if lengths is not None else true
    order = np.argsort(key)
    pick = order[np.linspace(0, n - 1, n_show).round().astype(int)]

    ncols = min(3, n_show)
    nrows = int(np.ceil(n_show / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.2 * ncols, 3.2 * nrows), squeeze=False)
    for k, idx in enumerate(pick):
        ax = axes[k // ncols][k % ncols]
        si = s[idx]
        med = float(np.median(si))
        q05, q95 = np.percentile(si, [5, 95])
        _prior_overlay(ax, prior_lo, prior_hi)
        ax.hist(si, bins=30, density=True, color="C0", alpha=0.75, edgecolor="white")
        ax.axvline(med, color="C3", lw=1.4)
        ax.axvline(q05, color="C3", ls="--", lw=0.8)
        ax.axvline(q95, color="C3", ls="--", lw=0.8)
        ax.axvline(true[idx], color="C1", lw=1.8)
        tlabel = f"T={int(lengths[idx])}  " if lengths is not None else ""
        ax.set_title(f"{tlabel}true={true[idx]:.3f}, med={med:.3f}", fontsize=9)
        ax.set_xlabel("sigma")
        ax.set_yticks([])
    for k in range(n_show, nrows * ncols):
        axes[k // ncols][k % ncols].axis("off")
    fig.suptitle("Held-out sigma posteriors (orange = true, red = median / 90% CI)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    print(f"figure saved to {out_path}")
