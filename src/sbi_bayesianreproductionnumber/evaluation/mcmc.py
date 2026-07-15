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
    mean_array = np.broadcast_to(np.asarray(mean, dtype=float), path.shape)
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
    "write_mcmc_series",
]
