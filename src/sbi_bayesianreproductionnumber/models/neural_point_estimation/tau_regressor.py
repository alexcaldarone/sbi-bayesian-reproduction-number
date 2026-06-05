"""Feed-forward regressor log1p(D) -> tau (neural point estimator)."""

import torch
import torch.nn as nn

from ...simulator.constants import T as _T_DEFAULT


class TauRegressor(nn.Module):
    def __init__(self, T: int = _T_DEFAULT, hidden: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(T, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden // 2), nn.ReLU(),
            nn.Linear(hidden // 2, 1),
        )

    def forward(self, D: torch.Tensor) -> torch.Tensor:
        return self.net(torch.log1p(D)).squeeze(-1)
