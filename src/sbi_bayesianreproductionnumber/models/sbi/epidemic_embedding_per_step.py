"""Per-timestep variant of the EpidemicEmbedding front-end.

Returns the full per-timestep BiLSTM output (batch, n_dyn, 2 * lstm_hidden). The
T=100-step LSTM output is right-padded by repeating the last step to reach the
n_dyn=127-step grid; this is approximate but D carries less info about L over
the pre-window buffer days anyway.
"""

import torch
import torch.nn as nn

from ...simulator.constants import N_DYN
from .epidemic_embedding import _EpidemicConvBiLSTM


class EpidemicEmbeddingPerStep(nn.Module):
    def __init__(self, lstm_hidden: int = 128, lstm_layers: int = 2,
                 n_dyn: int = N_DYN):
        super().__init__()
        if n_dyn < 1:
            raise ValueError("n_dyn must be positive")
        self.n_dyn = int(n_dyn)
        self.encoder = _EpidemicConvBiLSTM(
            cnn_branch_channels=32,
            lstm_hidden=lstm_hidden,
            lstm_layers=lstm_layers,
            bidirectional=True,
        )
        self.feature_dim = self.encoder.lstm_out_dim

    def forward(self, D: torch.Tensor) -> torch.Tensor:
        seq_out, _ = self.encoder(D)
        pad = self.n_dyn - seq_out.shape[1]
        if pad < 0:
            raise ValueError(
                f"observation length {seq_out.shape[1]} exceeds n_dyn={self.n_dyn}"
            )
        if pad > 0:
            last = seq_out[:, -1:, :].expand(-1, pad, -1)
            seq_out = torch.cat([seq_out, last], dim=1)
        return seq_out
