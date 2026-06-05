"""Per-timestep variant of the EpidemicEmbedding front-end.

Returns the full per-timestep BiLSTM output (batch, n_dyn, 2 * lstm_hidden). The
T=100-step LSTM output is right-padded by repeating the last step to reach the
n_dyn=127-step grid; this is approximate but D carries less info about L over
the pre-window buffer days anyway.
"""

import torch
import torch.nn as nn

from ...simulator.constants import N_DYN
from .inception_block import InceptionBlock1d


class EpidemicEmbeddingPerStep(nn.Module):
    def __init__(self, lstm_hidden: int = 128, lstm_layers: int = 2):
        super().__init__()
        self.block1 = InceptionBlock1d(1, 32)
        self.block2 = InceptionBlock1d(self.block1.out_channels, 32)
        self.lstm = nn.LSTM(
            input_size=self.block2.out_channels,
            hidden_size=lstm_hidden,
            num_layers=lstm_layers,
            batch_first=True,
            bidirectional=True,
        )
        self.feature_dim = 2 * lstm_hidden

    def forward(self, D: torch.Tensor) -> torch.Tensor:
        if D.dim() == 1:
            D = D.unsqueeze(0)
        x = torch.log1p(D).unsqueeze(1)
        x = self.block1(x)
        x = self.block2(x)
        seq_out, _ = self.lstm(x.permute(0, 2, 1))
        pad = N_DYN - seq_out.shape[1]
        if pad > 0:
            last = seq_out[:, -1:, :].expand(-1, pad, -1)
            seq_out = torch.cat([seq_out, last], dim=1)
        return seq_out
