"""log1p(D) -> 2 Inception blocks -> BiLSTM -> summary vector.

Phase 1 head: returns a single summary vector (final concatenated forward/backward
LSTM hidden states, projected to summary_dim).
"""

import torch
import torch.nn as nn

from .inception_block import InceptionBlock1d


class _EpidemicConvBiLSTM(nn.Module):
    """Shared log-count CNN+BiLSTM encoder for epidemic observations."""

    def __init__(self, *, cnn_branch_channels: int = 32,
                 lstm_hidden: int = 128, lstm_layers: int = 2,
                 bidirectional: bool = True):
        super().__init__()
        self.block1 = InceptionBlock1d(in_channels=1,
                                       out_per_branch=cnn_branch_channels)
        self.block2 = InceptionBlock1d(in_channels=self.block1.out_channels,
                                       out_per_branch=cnn_branch_channels)
        cnn_out_channels = self.block2.out_channels
        self.lstm = nn.LSTM(
            input_size=cnn_out_channels,
            hidden_size=lstm_hidden,
            num_layers=lstm_layers,
            batch_first=True,
            bidirectional=bidirectional,
        )
        num_directions = 2 if bidirectional else 1
        self.lstm_out_dim = lstm_hidden * num_directions
        self.bidirectional = bidirectional
        self.lstm_hidden = lstm_hidden
        self.lstm_layers = lstm_layers

    def forward(self, D: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if D.dim() == 1:
            D = D.unsqueeze(0)
        x = torch.log1p(D).unsqueeze(1)
        x = self.block1(x)
        x = self.block2(x)
        x = x.permute(0, 2, 1)
        seq_out, (h_n, _) = self.lstm(x)
        return seq_out, h_n


class EpidemicEmbedding(nn.Module):
    def __init__(self, summary_dim: int = 64, cnn_branch_channels: int = 32,
                 lstm_hidden: int = 128, lstm_layers: int = 2,
                 bidirectional: bool = True):
        super().__init__()
        self.encoder = _EpidemicConvBiLSTM(
            cnn_branch_channels=cnn_branch_channels,
            lstm_hidden=lstm_hidden,
            lstm_layers=lstm_layers,
            bidirectional=bidirectional,
        )
        self.lstm_out_dim = self.encoder.lstm_out_dim
        self.projection = nn.Sequential(
            nn.Linear(self.lstm_out_dim, summary_dim),
            nn.ReLU(),
            nn.Linear(summary_dim, summary_dim),
        )
        self.summary_dim = summary_dim
        self.bidirectional = bidirectional
        self.lstm_hidden = lstm_hidden
        self.lstm_layers = lstm_layers

    def forward(self, D: torch.Tensor) -> torch.Tensor:
        _, h_n = self.encoder(D)
        if self.bidirectional:
            fwd = h_n[-2]
            bwd = h_n[-1]
            h_last = torch.cat([fwd, bwd], dim=-1)
        else:
            h_last = h_n[-1]
        return self.projection(h_last)
