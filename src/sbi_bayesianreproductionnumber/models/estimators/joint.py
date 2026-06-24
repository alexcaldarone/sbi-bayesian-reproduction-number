"""JointSequenceEstimator — estimate the whole (L, τ²) sequence at once.

A single sbi normalizing flow over the flat target [L_0..L_{N_DYN-1}, τ²], conditioned on
an `EpidemicEmbedding` summary of D. The InverseGamma prior on τ² is carried by
`build_L_tau2_prior`; the flow is trained directly in τ² space (matching the prior), and
sampled τ² is clamped strictly positive on the way out.
"""

from __future__ import annotations

import torch

from ...simulator.constants import N_DYN
from ...training.priors import build_L_tau2_prior
from ...training.sbi_runner import train_snpe
from ...training.simulate_dataset import stack_joint_L_tau2
from ..sbi.epidemic_embedding import EpidemicEmbedding
from .base import BaseSequenceEstimator


class JointSequenceEstimator(BaseSequenceEstimator):
    def __init__(self, *, L_sd: float = 1.5,
                 tau2_concentration: float = 3.0, tau2_rate: float = 3e-3,
                 density_estimator: str = "maf", summary_dim: int = 64,
                 cnn_branch_channels: int = 32, lstm_hidden: int = 128,
                 lstm_layers: int = 2, bidirectional: bool = True,
                 hidden_features: int = 50, num_transforms: int = 5,
                 device: str = "cpu", n_dyn: int = N_DYN):
        super().__init__(device)
        self.n_dyn = n_dyn
        self.prior = build_L_tau2_prior(
            L_sd=L_sd,
            concentration=tau2_concentration,
            rate=tau2_rate,
            device=device,
            n_dyn=n_dyn,
        )
        self.embedding = EpidemicEmbedding(
            summary_dim=summary_dim,
            cnn_branch_channels=cnn_branch_channels,
            lstm_hidden=lstm_hidden,
            lstm_layers=lstm_layers,
            bidirectional=bidirectional,
        )
        self.density_estimator = density_estimator
        self.hidden_features = hidden_features
        self.num_transforms = num_transforms
        self.posterior = None

    @property
    def target_dim(self) -> int:
        return self.n_dyn + 1

    def fit(self, L: torch.Tensor, tau2: torch.Tensor, D: torch.Tensor, *,
            training_batch_size: int = 50, show_train_summary: bool = True,
            **kwargs) -> "JointSequenceEstimator":
        theta = stack_joint_L_tau2(L, tau2, n_dyn=self.n_dyn)
        self.posterior = train_snpe(
            self.prior, theta, D,
            density_estimator=self.density_estimator,
            embedding_net=self.embedding,
            hidden_features=self.hidden_features,
            num_transforms=self.num_transforms,
            training_batch_size=training_batch_size,
            device=self.device,
            show_train_summary=show_train_summary,
            z_score_x="none",  # the embedding already applies log1p(D)
            **kwargs,
        )
        return self

    def _require_fitted(self):
        if self.posterior is None:
            raise RuntimeError("call fit() before sampling / log_prob")

    def sample_posterior(self, n: int, D: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        self._require_fitted()
        samples = self.posterior.sample((n,), x=D, show_progress_bars=False)
        L = samples[:, :self.n_dyn]
        tau2 = samples[:, self.n_dyn].clamp(min=1e-12)
        return L, tau2

    def log_prob(self, L: torch.Tensor, tau2: torch.Tensor,
                 D: torch.Tensor) -> torch.Tensor:
        self._require_fitted()
        theta = stack_joint_L_tau2(L, tau2)
        return self.posterior.log_prob(theta, x=D)
