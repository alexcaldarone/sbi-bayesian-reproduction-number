"""Base class for the autoregressive Gaussian flows.

All factorized models share the same front-end and per-step Gaussian machinery: a
per-timestep BiLSTM summary of D (`EpidemicEmbeddingPerStep`), a GRU that consumes the
previously-emitted target(s) together with the per-step features, and one or more linear
heads emitting (mu, log_sigma) for a diagonal-Gaussian factor at each step. Subclasses
differ only in *which* targets they emit (L, (L, τ²), (L, I)) and how the heads are wired;
they implement `log_prob`/`sample` on top of the shared helpers below.
"""

import math

import torch
import torch.nn as nn

from ...simulator.constants import N_DYN
from .epidemic_embedding_per_step import EpidemicEmbeddingPerStep

# Per-step log-σ is clamped to keep variances numerically sane during training.
LOG_SIGMA_MIN = -5.0
LOG_SIGMA_MAX = 2.0


class AutoRegressiveFlow(nn.Module):
    """Shared front-end + Gaussian helpers for the factorized flows.

    Subclasses build their own GRU/heads (input and output widths differ) and implement
    `log_prob` / `sample`, reusing `embedding`, `_gaussian_logprob`, `_clamp_log_sigma`
    and the `_n_dyn` / `feature_dim` attributes set here.
    """

    def __init__(self, lstm_hidden: int = 128, embedding_net: nn.Module | None = None,
                 n_dyn: int = N_DYN):
        super().__init__()
        if n_dyn < 1:
            raise ValueError("n_dyn must be positive")
        self._n_dyn = int(n_dyn)
        self.embedding = embedding_net or EpidemicEmbeddingPerStep(
            lstm_hidden=lstm_hidden, n_dyn=self._n_dyn
        )
        self._log2pi = math.log(2 * math.pi)

    @property
    def feature_dim(self) -> int:
        return self.embedding.feature_dim

    @staticmethod
    def _clamp_log_sigma(log_sigma: torch.Tensor) -> torch.Tensor:
        return log_sigma.clamp(min=LOG_SIGMA_MIN, max=LOG_SIGMA_MAX)

    def _gaussian_logprob(self, x: torch.Tensor, mu: torch.Tensor,
                          log_sigma: torch.Tensor) -> torch.Tensor:
        """Elementwise log N(x | mu, exp(log_sigma)^2)."""
        var = (2 * log_sigma).exp()
        return -0.5 * (((x - mu) ** 2) / var + 2 * log_sigma + self._log2pi)
