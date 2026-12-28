"""Stable data contracts used by the public research API."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np


@dataclass(frozen=True)
class EpidemicConfig:
    """Scientific settings for the epidemic simulator.

    ``observation_length`` is the number of observed detection days.  The latent
    trajectories have length ``observation_length + k_m - 1``.
    """

    observation_length: int = 100
    k_m: int = 28
    k_w: int = 12
    lam0: float = 100.0
    latent: str = "ou"
    phi: float = 0.95
    sigma: float = 0.08
    mean_kind: str = "smooth"
    observation: str = "poisson"
    gamma: float | None = None
    infer_phi: bool = False
    phi_range: tuple[float, float] = (0.80, 0.99)
    infer_sigma: bool = False
    sigma_range: tuple[float, float] = (0.03, 0.25)

    @property
    def n_dyn(self) -> int:
        return self.observation_length + self.k_m - 1

    def __post_init__(self) -> None:
        if self.observation_length < 1 or self.k_m < 1 or self.k_w < 1:
            raise ValueError("observation_length, k_m and k_w must be positive")
        if self.lam0 <= 0 or self.sigma <= 0:
            raise ValueError("lam0 and sigma must be positive")
        if not 0 < self.phi < 1:
            raise ValueError("phi must lie in (0, 1)")
        if self.observation not in {"poisson", "negbin"}:
            raise ValueError("observation must be 'poisson' or 'negbin'")
        if self.observation == "negbin" and (self.gamma is None or self.gamma <= 0):
            raise ValueError("a positive gamma is required for negative-binomial observations")
        for enabled, bounds, name in (
            (self.infer_phi, self.phi_range, "phi_range"),
            (self.infer_sigma, self.sigma_range, "sigma_range"),
        ):
            if enabled and not 0 < bounds[0] < bounds[1]:
                raise ValueError(f"{name} must contain increasing positive bounds")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class EpidemicBatch:
    """A batch of aligned latent paths, infections and detections."""

    L: np.ndarray
    I: np.ndarray
    D: np.ndarray
    config: EpidemicConfig
    seed: int
    phi: np.ndarray | None = None
    sigma: np.ndarray | None = None

    def __post_init__(self) -> None:
        self.L = np.asarray(self.L, dtype=np.float32)
        self.I = np.asarray(self.I, dtype=np.float32)
        self.D = np.asarray(self.D, dtype=np.float32)
        if self.L.ndim != 2 or self.I.shape != self.L.shape:
            raise ValueError("L and I must have matching (case, latent_day) shapes")
        if self.D.shape != (self.L.shape[0], self.config.observation_length):
            raise ValueError("D does not match the batch size and configured observation length")
        if self.L.shape[1] != self.config.n_dyn:
            raise ValueError("latent trajectories do not match the configured geometry")
        for name in ("phi", "sigma"):
            values = getattr(self, name)
            if values is not None:
                values = np.asarray(values, dtype=np.float32)
                if values.shape != (self.L.shape[0],):
                    raise ValueError(f"{name} must contain one value per epidemic")
                setattr(self, name, values)

    def __len__(self) -> int:
        return self.L.shape[0]


@dataclass
class EpidemicTrajectory:
    """One variable-length simulated epidemic used to train sequence-native CFM."""

    L: np.ndarray
    I: np.ndarray
    D: np.ndarray
    phi: float | None = None
    sigma: float | None = None
    resample_attempts: int = 0
    degenerate: bool = False

    def __post_init__(self) -> None:
        self.L = np.asarray(self.L, dtype=np.float32)
        self.I = np.asarray(self.I, dtype=np.float32)
        self.D = np.asarray(self.D, dtype=np.float32)
        if self.L.ndim != 1 or self.I.shape != self.L.shape or self.D.ndim != 1:
            raise ValueError("a trajectory must contain one-dimensional aligned L, I, and D")
        if self.L.size < self.D.size:
            raise ValueError("the latent trajectory cannot be shorter than the observations")
        if self.phi is not None:
            self.phi = float(self.phi)
        if self.sigma is not None:
            self.sigma = float(self.sigma)
        if self.resample_attempts < 0:
            raise ValueError("resample_attempts must be non-negative")
        self.resample_attempts = int(self.resample_attempts)
        self.degenerate = bool(self.degenerate)


@dataclass
class PosteriorSamples:
    """Posterior draws under one shape contract.

    ``L`` and ``I`` use ``(case, draw, latent_day)``.  A single-case input is
    promoted automatically.  Optional scalar targets use ``(case, draw)``.
    """

    L: np.ndarray
    I: np.ndarray
    phi: np.ndarray | None = None
    sigma: np.ndarray | None = None

    def __post_init__(self) -> None:
        self.L = np.asarray(self.L, dtype=np.float32)
        self.I = np.asarray(self.I, dtype=np.float32)
        if self.L.ndim == 2:
            self.L = self.L[None, ...]
        if self.I.ndim == 2:
            self.I = self.I[None, ...]
        if self.L.ndim != 3 or self.I.shape != self.L.shape:
            raise ValueError("L and I posterior draws must share (case, draw, latent_day)")
        for name in ("phi", "sigma"):
            values = getattr(self, name)
            if values is not None:
                values = np.asarray(values, dtype=np.float32)
                if values.ndim == 1:
                    values = values[None, ...]
                if values.shape != self.L.shape[:2]:
                    raise ValueError(f"{name} posterior draws must use (case, draw)")
                setattr(self, name, values)

    @property
    def n_cases(self) -> int:
        return self.L.shape[0]

    @property
    def n_draws(self) -> int:
        return self.L.shape[1]

    @property
    def n_dyn(self) -> int:
        return self.L.shape[2]


@dataclass(frozen=True)
class CheckpointMetadata:
    """Versioned provenance stored beside every new posterior checkpoint."""

    schema_version: str
    method: str
    architecture: str
    observation_length: int
    k_m: int
    n_dyn: int
    simulator: dict[str, Any]
    seed: int
    training: dict[str, Any]
    dependencies: dict[str, str]
    git_commit: str
    artifact_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class EvaluationResult:
    """Stable, serializable output of :func:`evaluate_posterior`."""

    metadata: dict[str, Any]
    summary_metrics: dict[str, dict[str, float]]
    per_case_metrics: list[dict[str, Any]]
    curves: dict[str, Any]
    posterior_samples: PosteriorSamples | None = field(default=None, repr=False)

    def to_dict(self, *, include_samples: bool = False) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "metadata": self.metadata,
            "summary_metrics": self.summary_metrics,
            "per_case_metrics": self.per_case_metrics,
            "curves": self.curves,
        }
        if include_samples and self.posterior_samples is not None:
            payload["posterior_samples"] = {
                key: value.tolist()
                for key, value in vars(self.posterior_samples).items()
                if value is not None
            }
        return payload
