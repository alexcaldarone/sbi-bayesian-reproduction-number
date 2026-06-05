"""1D Inception block: parallel convs at multiple kernel sizes, concatenated channel-wise.

Inspired by OutbreakFlow (Radev et al. 2020) which adapts Inception (Szegedy et al. 2015)
to time series.
"""

import torch
import torch.nn as nn


class InceptionBlock1d(nn.Module):
    def __init__(self, in_channels: int, out_per_branch: int = 32,
                 kernel_sizes: tuple[int, ...] = (1, 3, 5, 7)):
        super().__init__()
        self.branches = nn.ModuleList([
            nn.Conv1d(in_channels, out_per_branch, k, padding=k // 2)
            for k in kernel_sizes
        ])
        self.act = nn.ReLU()
        self.out_channels = out_per_branch * len(kernel_sizes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, C_in, T)
        outs = [self.act(b(x)) for b in self.branches]
        return torch.cat(outs, dim=1)
