from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Dict, Mapping

import torch


TensorDict = Dict[str, torch.Tensor]


@dataclass
class SimBatch:
    theta: torch.Tensor
    obs: torch.Tensor
    latents: TensorDict
    metadata: Dict[str, Any]


@dataclass
class LogProbParts:
    total: torch.Tensor
    parts: TensorDict


class BaseModelSpec(ABC):
    """Interface consumed by all generic experiment scripts."""

    name: str
    theta_dim: int
    obs_dim: int

    @abstractmethod
    def sample_theta(self, n: int, device: torch.device | str = "cpu") -> torch.Tensor:
        pass

    @abstractmethod
    def simulate(self, theta: torch.Tensor, seed: int | None = None) -> SimBatch:
        pass

    @abstractmethod
    def build_variational_family(self, config: Mapping[str, Any]):
        pass

    @abstractmethod
    def log_prob_relaxed(
        self,
        latents: TensorDict,
        obs: torch.Tensor,
        theta: torch.Tensor,
    ) -> LogProbParts:
        pass
    
    @abstractmethod
    def posterior_predictive(
        self,
        latents: TensorDict,
        theta: torch.Tensor,
        n_samples: int = 1,
    ) -> torch.Tensor:
        pass

    def latent_truth(self, batch: SimBatch) -> TensorDict:
        return batch.latents

    def summarize_latents(self, latents: TensorDict) -> TensorDict:
        return latents

