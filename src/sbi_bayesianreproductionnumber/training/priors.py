"""Factory functions for SBI priors used in the K&S study.

Joint (tau, log_R0):
- tau    ~ U(sqrt(low_tau2), sqrt(high_tau2))
- log_R0 ~ U(-1, 1) — tighter than paper's N(0, 1.5^2). With log_R0 ~ U(-3, 3),
  ~75% of training trajectories are dead or cap-saturated and carry no
  tau-information; U(-1, 1) keeps SBI trained on the informative regime.
  Marginalising log_R0 out of the *posterior* gives a sharper tau-marginal
  than prior-time marginalisation.
"""

from __future__ import annotations

import math

import torch
from sbi.utils import BoxUniform

from ..simulator.constants import N_DYN


def build_joint_prior(low_tau2: float = 1e-5, high_tau2: float = 1e-2,
                      log_R0_low: float = -1.0, log_R0_high: float = 1.0,
                      device: str = "cpu") -> BoxUniform:
    """BoxUniform over (tau, log_R0)."""
    return BoxUniform(
        low=torch.tensor([math.sqrt(low_tau2), log_R0_low]),
        high=torch.tensor([math.sqrt(high_tau2), log_R0_high]),
        device=device,
    )


def build_logR0_prior(log_R0_low: float = -1.0, log_R0_high: float = 1.0,
                      device: str = "cpu") -> BoxUniform:
    """1-D prior used in Phase 2 (tau is fixed)."""
    return BoxUniform(
        low=torch.tensor([log_R0_low]),
        high=torch.tensor([log_R0_high]),
        device=device,
    )


def build_L_prior(low: float = -3.0, high: float = 3.0,
                  device: str = "cpu") -> BoxUniform:
    """Box prior over the N_DYN-dim L trajectory (Phase 2 Variant A)."""
    return BoxUniform(
        low=torch.full((N_DYN,), low),
        high=torch.full((N_DYN,), high),
        device=device,
    )


def build_L_tau_prior(low_L: float = -3.0, high_L: float = 3.0,
                      low_tau: float = 0.005, high_tau: float = 1.0,
                      device: str = "cpu") -> BoxUniform:
    """Box prior over (L_{1..N_DYN}, tau) — 128-dim (Phase 3)."""
    return BoxUniform(
        low=torch.cat([torch.full((N_DYN,), low_L), torch.tensor([low_tau])]),
        high=torch.cat([torch.full((N_DYN,), high_L), torch.tensor([high_tau])]),
        device=device,
    )
