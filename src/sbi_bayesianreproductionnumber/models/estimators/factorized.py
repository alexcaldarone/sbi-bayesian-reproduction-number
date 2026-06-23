"""FactorizedSequenceEstimator — estimate (L, τ²) via the autoregressive factorization.

Wraps `LTauFlow` (the joint (L, τ²) Gaussian flow) plus the generic NLL loop. τ² is
modelled in log space inside the flow, so sampled τ² is strictly positive by construction.
"""

from __future__ import annotations

import torch

from ...simulator.constants import N_DYN
from ...training.custom_loops import train_flow
from ...training.simulate_dataset import stack_joint_L_tau2
from ..sbi.autoregressive_l_tau_flow import LTauFlow
from .base import BaseSequenceEstimator


class FactorizedSequenceEstimator(BaseSequenceEstimator):
    def __init__(self, *, lstm_hidden: int = 128, gru_hidden: int = 128,
                 device: str = "cpu"):
        super().__init__(device)
        self.flow = LTauFlow(lstm_hidden=lstm_hidden, gru_hidden=gru_hidden).to(device)

    def fit(self, L: torch.Tensor, tau2: torch.Tensor, D: torch.Tensor, *,
            n_epochs: int = 30, lr: float = 1e-3, batch: int = 128,
            val_frac: float = 0.1, **kwargs) -> "FactorizedSequenceEstimator":
        joint = stack_joint_L_tau2(L, tau2)
        self.flow = train_flow(
            self.flow, (joint,), D,
            n_epochs=n_epochs, lr=lr, batch=batch, val_frac=val_frac,
            device=self.device, **kwargs)
        return self

    def sample_posterior(self, n: int, D: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        self.flow.eval()
        samples = self.flow.sample(n, D.to(self.device))
        return samples[:, :N_DYN], samples[:, N_DYN]

    def log_prob(self, L: torch.Tensor, tau2: torch.Tensor,
                 D: torch.Tensor) -> torch.Tensor:
        joint = stack_joint_L_tau2(L, tau2).to(self.device)
        return self.flow.log_prob(joint, D.to(self.device))
