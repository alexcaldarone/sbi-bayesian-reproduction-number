"""CNN–BiLSTM summary network for explicitly masked detection prefixes."""

from __future__ import annotations

import torch
import torch.nn as nn

from ...training.prefix_conditioning import unpack_prefix_conditioning
from .inception_block import InceptionBlock1d


class PrefixEpidemicEmbedding(nn.Module):
    """Map the ``3*T+1`` prefix contract to one BayesFlow summary vector."""

    def __init__(self, summary_dim: int = 128, cnn_branch_channels: int = 32,
                 lstm_hidden: int = 128, lstm_layers: int = 2,
                 bidirectional: bool = True):
        super().__init__()
        self.block1 = InceptionBlock1d(in_channels=3, out_per_branch=cnn_branch_channels)
        self.block2 = InceptionBlock1d(
            in_channels=self.block1.out_channels, out_per_branch=cnn_branch_channels,
        )
        self.lstm = nn.LSTM(
            input_size=self.block2.out_channels, hidden_size=lstm_hidden,
            num_layers=lstm_layers, batch_first=True, bidirectional=bidirectional,
        )
        lstm_out = lstm_hidden * (2 if bidirectional else 1)
        self.projection = nn.Sequential(
            nn.Linear(lstm_out + 1, summary_dim), nn.ReLU(),
            nn.Linear(summary_dim, summary_dim),
        )
        self.summary_dim = summary_dim
        self.bidirectional = bidirectional

    def forward(self, conditioning: torch.Tensor) -> torch.Tensor:
        counts, mask, time, cutoff = unpack_prefix_conditioning(conditioning)
        # Apply the mask again inside the network. This is deliberately redundant
        # with the builder and makes padding-value invariance an architectural rule.
        features = torch.stack([torch.log1p(counts.clamp(min=0)) * mask, mask, time], dim=1)
        features = self.block2(self.block1(features)).permute(0, 2, 1)
        _, (hidden, _) = self.lstm(features)
        if self.bidirectional:
            summary = torch.cat([hidden[-2], hidden[-1]], dim=-1)
        else:
            summary = hidden[-1]
        return self.projection(torch.cat([summary, cutoff], dim=-1))


__all__ = ["PrefixEpidemicEmbedding"]
