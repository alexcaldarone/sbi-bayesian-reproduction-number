"""Recovery and calibration diagnostics for inferred AR(1) parameters."""

from __future__ import annotations

import numpy as np
from scipy.stats import kstest, pearsonr, spearmanr


LEVELS = (0.5, 0.8, 0.9, 0.95)


def _correlation(fn, truth: np.ndarray, estimate: np.ndarray) -> float:
    if len(truth) < 2 or np.all(truth == truth[0]) or np.all(estimate == estimate[0]):
        return float("nan")
    return float(fn(truth, estimate).statistic)


def scalar_recovery_metrics(truth: np.ndarray, samples: np.ndarray, *,
                            prior_width: float | None = None) -> dict:
    """Return point accuracy, sharpness, coverage, and rank calibration."""
    truth = np.asarray(truth, dtype=float)
    samples = np.asarray(samples, dtype=float)
    if samples.ndim != 2 or samples.shape[0] != truth.shape[0]:
        raise ValueError("samples must have shape (n_cases, n_posterior)")
    if not len(truth) or not samples.shape[1]:
        raise ValueError("truth and samples must be non-empty")

    median = np.median(samples, axis=1)
    error = median - truth
    ranks = (samples < truth[:, None]).sum(axis=1) / samples.shape[1]
    ks_stat, ks_p = kstest(ranks, "uniform")
    out = {
        "bias_median": float(error.mean()),
        "mae_median": float(np.abs(error).mean()),
        "rmse_median": float(np.sqrt(np.mean(error ** 2))),
        "pearson_true_vs_median": _correlation(pearsonr, truth, median),
        "spearman_true_vs_median": _correlation(spearmanr, truth, median),
        "ks_statistic_ranks_vs_uniform": float(ks_stat),
        "ks_pvalue_ranks_vs_uniform": float(ks_p),
        "posterior_sd_mean": float(samples.std(axis=1).mean()),
        "n_cases": int(len(truth)),
        "n_post": int(samples.shape[1]),
    }
    if prior_width is not None:
        out["normalized_rmse"] = out["rmse_median"] / float(prior_width)
    for level in LEVELS:
        tail = (1.0 - level) / 2.0
        lo, hi = np.quantile(samples, [tail, 1.0 - tail], axis=1)
        suffix = int(round(100 * level))
        out[f"coverage_{suffix}"] = float(np.mean((lo <= truth) & (truth <= hi)))
        out[f"mean_width_{suffix}"] = float(np.mean(hi - lo))
    return out


def scalar_recovery_by_length(truth: np.ndarray, samples: np.ndarray,
                              lengths: np.ndarray,
                              bins: tuple[tuple[int, int], ...]
                              ) -> dict[str, dict]:
    """Stratify scalar recovery by inclusive observation-length bins."""
    truth = np.asarray(truth)
    samples = np.asarray(samples)
    lengths = np.asarray(lengths)
    result = {}
    for lo, hi in bins:
        keep = (lengths >= lo) & (lengths <= hi)
        if np.any(keep):
            result[f"{lo}-{hi}"] = scalar_recovery_metrics(truth[keep], samples[keep])
    return result


def joint_phi_sigma_metrics(phi_truth: np.ndarray, sigma_truth: np.ndarray,
                            phi_samples: np.ndarray,
                            sigma_samples: np.ndarray) -> dict:
    """Diagnose the phi/sigma ridge and stationary-SD recovery."""
    phi_truth = np.asarray(phi_truth, dtype=float)
    sigma_truth = np.asarray(sigma_truth, dtype=float)
    phi_samples = np.asarray(phi_samples, dtype=float)
    sigma_samples = np.asarray(sigma_samples, dtype=float)
    stationary_truth = sigma_truth / np.sqrt(1.0 - phi_truth ** 2)
    stationary_samples = sigma_samples / np.sqrt(
        np.maximum(1.0 - phi_samples ** 2, 1e-12)
    )
    correlations = [np.corrcoef(p, s)[0, 1] for p, s in zip(phi_samples, sigma_samples)]
    return {
        "stationary_sd": scalar_recovery_metrics(stationary_truth, stationary_samples),
        "mean_posterior_phi_sigma_correlation": float(np.nanmean(correlations)),
    }


def plot_scalar_recovery(truth: np.ndarray, samples: np.ndarray, *, name: str,
                         prior_lo: float, prior_hi: float, out_path) -> None:
    """Write a four-panel scalar recovery diagnostic."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    truth = np.asarray(truth, dtype=float)
    samples = np.asarray(samples, dtype=float)
    median = np.median(samples, axis=1)
    ranks = (samples < truth[:, None]).sum(axis=1) / samples.shape[1]
    q05, q95 = np.quantile(samples, [0.05, 0.95], axis=1)
    order = np.argsort(truth)

    fig, axes = plt.subplots(2, 2, figsize=(10, 9))
    axes[0, 0].hist(ranks, bins=20, color="C0", alpha=0.8, edgecolor="white")
    axes[0, 0].set(title=f"{name} SBC ranks", xlabel="normalized rank", ylabel="count")
    axes[0, 1].scatter(truth, median, s=18, alpha=0.75)
    axes[0, 1].plot([prior_lo, prior_hi], [prior_lo, prior_hi], "k--", lw=1)
    axes[0, 1].set(title="posterior median recovery", xlabel=f"true {name}",
                   ylabel=f"posterior median {name}")

    x = np.arange(len(truth))
    axes[1, 0].fill_between(x, q05[order], q95[order], color="C0", alpha=0.25,
                            label="90% posterior interval")
    axes[1, 0].plot(x, median[order], color="C0", label="posterior median")
    axes[1, 0].plot(x, truth[order], color="black", lw=1.2, label="truth")
    axes[1, 0].set(title=f"{name} recovery ordered by truth", xlabel="test case",
                   ylabel=name)
    axes[1, 0].legend(fontsize=8)

    empirical = []
    for level in LEVELS:
        tail = (1.0 - level) / 2.0
        lo, hi = np.quantile(samples, [tail, 1.0 - tail], axis=1)
        empirical.append(np.mean((lo <= truth) & (truth <= hi)))
    axes[1, 1].plot([0, 1], [0, 1], "k--", lw=1)
    axes[1, 1].plot(LEVELS, empirical, "o-", color="C2")
    axes[1, 1].set(xlim=(0.45, 1), ylim=(0.45, 1), title="coverage reliability",
                   xlabel="nominal coverage", ylabel="empirical coverage")
    fig.suptitle(f"AR(1) parameter recovery: {name}")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_joint_phi_sigma(phi_truth: np.ndarray, sigma_truth: np.ndarray,
                         phi_samples: np.ndarray, sigma_samples: np.ndarray,
                         out_path) -> None:
    """Write marginal recovery and one representative joint posterior."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    p_med = np.median(phi_samples, axis=1)
    s_med = np.median(sigma_samples, axis=1)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    axes[0].scatter(phi_truth, p_med, s=16, alpha=0.75)
    axes[0].plot([phi_truth.min(), phi_truth.max()],
                 [phi_truth.min(), phi_truth.max()], "k--", lw=1)
    axes[0].set(xlabel="true phi", ylabel="posterior median phi", title="phi")
    axes[1].scatter(sigma_truth, s_med, s=16, alpha=0.75)
    axes[1].plot([sigma_truth.min(), sigma_truth.max()],
                 [sigma_truth.min(), sigma_truth.max()], "k--", lw=1)
    axes[1].set(xlabel="true sigma", ylabel="posterior median sigma", title="sigma")
    idx = len(phi_truth) // 2
    axes[2].scatter(phi_samples[idx], sigma_samples[idx], s=8, alpha=0.25)
    axes[2].scatter([phi_truth[idx]], [sigma_truth[idx]], marker="x", s=70,
                    color="black", label="truth")
    axes[2].set(xlabel="phi", ylabel="sigma", title=f"joint posterior, case {idx}")
    axes[2].legend()
    fig.suptitle("Joint AR(1) hyperparameter recovery")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
