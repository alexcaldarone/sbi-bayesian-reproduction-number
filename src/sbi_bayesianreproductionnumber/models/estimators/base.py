"""Common interface for the (L, τ²) sequence estimators.

Two specializations share this base:

- `JointSequenceEstimator` — estimates the whole sequence at once: a single sbi
  normalizing flow over the flat target [L_0..L_{N_DYN-1}, τ²].
- `FactorizedSequenceEstimator` — estimates the same target via the autoregressive
  factorization p(L, τ² | D) (a custom Gaussian flow).

Both recover the full log-R path L and the random-walk innovation variance τ², and expose
the same `fit` / `sample_posterior` / `log_prob` surface so the rest of the pipeline can
treat them interchangeably.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import torch

from ...simulator.constants import N_DYN


class BaseSequenceEstimator(ABC):
    def __init__(self, device: str = "cpu"):
        self.device = device

    @property
    def target_dim(self) -> int:
        """Width of the joint target [L_0..L_{N_DYN-1}, τ²]."""
        return N_DYN + 1

    @abstractmethod
    def fit(self, L: torch.Tensor, tau2: torch.Tensor, D: torch.Tensor,
            **kwargs) -> "BaseSequenceEstimator":
        """Train on simulated (L, τ², D); returns self."""

    @abstractmethod
    def sample_posterior(self, n: int, D: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Draw n posterior samples for observation D. Returns (L (n, N_DYN), τ² (n,))."""

    @abstractmethod
    def log_prob(self, L: torch.Tensor, tau2: torch.Tensor,
                 D: torch.Tensor) -> torch.Tensor:
        """Log density of (L, τ²) under the fitted model given D. Returns (batch,)."""
