"""Utilities shared by the R MCMC reference experiments.

The sampler itself remains in the vendored R implementation.  This module defines the
matching AR(1) prior algebra, the interchange format, and lightweight loading helpers used
by Python evaluation scripts.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import gammaln


def ar1_precision(n: int, phi: float, innovation_sigma: float) -> np.ndarray:
    """Precision of a stationary zero-mean AR(1) path of length ``n``.

    ``x[0] ~ N(0, sigma^2 / (1 - phi^2))`` and
    ``x[t] | x[t-1] ~ N(phi*x[t-1], sigma^2)``.
    """
    if n < 1:
        raise ValueError("n must be positive")
    if not np.isfinite(phi) or abs(phi) >= 1:
        raise ValueError("phi must satisfy abs(phi) < 1")
    if not np.isfinite(innovation_sigma) or innovation_sigma <= 0:
        raise ValueError("innovation_sigma must be finite and positive")
    variance = innovation_sigma**2
    if n == 1:
        return np.array([[(1 - phi**2) / variance]], dtype=float)
    diagonal = np.r_[1.0, np.repeat(1 + phi**2, n - 2), 1.0] / variance
    precision = np.diag(diagonal)
    off_diagonal = np.repeat(-phi / variance, n - 1)
    precision[np.arange(n - 1), np.arange(1, n)] = off_diagonal
    precision[np.arange(1, n), np.arange(n - 1)] = off_diagonal
    return precision


def ar1_log_density(
    path: np.ndarray,
    *,
    phi: float,
    innovation_sigma: float,
    mean: np.ndarray | float = 0.0,
    normalized: bool = True,
) -> float:
    """Log density of a stationary AR(1), including normalization by default."""
    path = np.asarray(path, dtype=float)
    if path.ndim != 1 or path.size == 0:
        raise ValueError("path must be a non-empty one-dimensional array")
    if not np.all(np.isfinite(path)):
        raise ValueError("path must contain only finite values")
    if not np.isfinite(phi) or abs(phi) >= 1:
        raise ValueError("phi must satisfy abs(phi) < 1")
    if not np.isfinite(innovation_sigma) or innovation_sigma <= 0:
        raise ValueError("innovation_sigma must be finite and positive")
    mean_array = np.broadcast_to(np.asarray(mean, dtype=float), path.shape)
    if not np.all(np.isfinite(mean_array)):
        raise ValueError("mean must contain only finite values")
    centered = path - mean_array
    sigma2 = innovation_sigma**2
    logp = -0.5 * (1 - phi**2) * centered[0] ** 2 / sigma2
    if len(path) > 1:
        innovations = centered[1:] - phi * centered[:-1]
        logp -= 0.5 * np.dot(innovations, innovations) / sigma2
    if normalized:
        stationary_variance = sigma2 / (1 - phi**2)
        logp -= 0.5 * np.log(2 * np.pi * stationary_variance)
        logp -= 0.5 * (len(path) - 1) * np.log(2 * np.pi * sigma2)
    return float(logp)


def negative_binomial_logpmf(
    count: np.ndarray | float,
    mean: np.ndarray | float,
    gamma: float,
) -> np.ndarray:
    """Log PMF for the simulator's Gamma--Poisson negative binomial.

    The simulator parameterizes the observation model by its conditional mean
    ``lambda`` and the shape/overdispersion parameter ``gamma``:

    ``Var(Y | lambda) = lambda + lambda**2 / gamma``.

    R's ``dnbinom(..., size=gamma, prob=gamma/(lambda+gamma))`` uses exactly
    this parameterization.  Passing ``gamma=np.inf`` returns the Poisson log PMF,
    which makes the Poisson baseline explicit and avoids an ``inf / inf``
    calculation.
    """
    counts, means = np.broadcast_arrays(
        np.asarray(count, dtype=float), np.asarray(mean, dtype=float)
    )
    if np.any(~np.isfinite(counts)) or np.any(counts < 0) or np.any(counts != np.floor(counts)):
        raise ValueError("count must contain non-negative integer values")
    if np.any(~np.isfinite(means)) or np.any(means < 0):
        raise ValueError("mean must contain finite non-negative values")
    if not np.isfinite(gamma):
        if gamma != np.inf:
            raise ValueError("gamma must be positive and finite, or +inf")
        # This is also the exact gamma -> infinity limit.
        out = counts * np.log(means, where=means > 0, out=np.zeros_like(means)) - means - gammaln(counts + 1)
        out[(counts > 0) & (means == 0)] = -np.inf
        return out
    if gamma <= 0:
        raise ValueError("gamma must be positive and finite, or +inf")

    out = np.full(counts.shape, -np.inf, dtype=float)
    positive_count = counts > 0
    positive_mean = means > 0
    regular = positive_count & positive_mean
    # At mean=0, only a zero count has non-zero probability.
    out[(~positive_count) & (~positive_mean)] = 0.0
    if np.any(~positive_count & positive_mean):
        out[~positive_count & positive_mean] = gamma * (
            np.log(gamma) - np.log(means[~positive_count & positive_mean] + gamma)
        )
    if np.any(regular):
        k = counts[regular]
        lam = means[regular]
        out[regular] = (
            gammaln(k + gamma)
            - gammaln(gamma)
            - gammaln(k + 1)
            + gamma * (np.log(gamma) - np.log(lam + gamma))
            + k * (np.log(lam) - np.log(lam + gamma))
        )
    return out


def matched_random_walk_scales(phi: float = 0.95, sigma: float = 0.08) -> tuple[float, float]:
    """Return initial and increment SDs moment-matched to a stationary AR(1)."""
    initial_sd = sigma / np.sqrt(1 - phi**2)
    increment_sd = sigma * np.sqrt(2 / (1 + phi))
    return float(initial_sd), float(increment_sd)


def write_mcmc_series(path: str | Path, values: np.ndarray, column: str) -> Path:
    """Write a one-column CSV understood by ``run_mcmc_reference.R``."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({column: np.asarray(values)}).to_csv(path, index=False)
    return path


@dataclass(frozen=True)
class MCMCPosterior:
    """Pooled MCMC draws and sampler metadata for one fitted dataset."""

    L: np.ndarray
    I: np.ndarray
    metadata: dict
    diagnostics: pd.DataFrame

    @property
    def converged(self) -> bool:
        return bool(self.metadata.get("converged", False))

    def quantiles(self, levels: tuple[float, ...] = (0.05, 0.5, 0.95)) -> dict[str, np.ndarray]:
        """Return common posterior quantiles for ``L``, ``R`` and ``I``.

        Keeping this operation next to the interchange loader prevents the
        evaluation scripts from accidentally using different bands for neural
        and MCMC methods.
        """
        levels_array = np.asarray(levels, dtype=float)
        if levels_array.ndim != 1 or np.any((levels_array < 0) | (levels_array > 1)):
            raise ValueError("levels must be one-dimensional probabilities in [0, 1]")
        return {
            "L": np.quantile(self.L, levels_array, axis=0),
            "R": np.quantile(np.exp(self.L), levels_array, axis=0),
            "I": np.quantile(self.I, levels_array, axis=0),
        }


def load_mcmc_posterior(output_dir: str | Path) -> MCMCPosterior:
    """Load the stable output bundle written by the R reference runner."""
    output_dir = Path(output_dir)
    with (output_dir / "metadata.json").open() as handle:
        metadata = json.load(handle)
    L = pd.read_csv(output_dir / "posterior_L.csv.gz").to_numpy(dtype=float)
    I = pd.read_csv(output_dir / "posterior_I.csv.gz").to_numpy(dtype=float)
    diagnostics = pd.read_csv(output_dir / "chain_diagnostics.csv")
    return MCMCPosterior(L=L, I=I, metadata=metadata, diagnostics=diagnostics)


__all__ = [
    "MCMCPosterior",
    "ar1_log_density",
    "ar1_precision",
    "load_mcmc_posterior",
    "matched_random_walk_scales",
    "negative_binomial_logpmf",
    "write_mcmc_series",
]
