"""Transformer-conditioned amortized smoother for ``(L, I) | D``.

The observation side is a bidirectional transformer over the whole detection window.
Those full-window contexts condition an autoregressive trajectory density over
``L`` and ``y = log1p(I)``. Compared with ``TransformerLIFlow`` this keeps the same
causal trajectory factorization but replaces single Gaussian heads by scalar Gaussian
mixtures, giving each per-time conditional a cheap multimodal posterior.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .autoregressive_flow import AutoRegressiveFlow
from .transformer_embedding_per_step import TransformerEpidemicEmbeddingPerStep


class GaussianMixtureScalarHead(nn.Module):
    """Scalar Gaussian mixture head for each item in a batch/sequence tensor."""

    def __init__(self, in_features: int, num_components: int = 5):
        super().__init__()
        if num_components < 1:
            raise ValueError("num_components must be >= 1")
        self.num_components = num_components
        self.log2pi = math.log(2.0 * math.pi)
        self.proj = nn.Linear(in_features, 3 * num_components)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        params = self.proj(x)
        logits, loc, log_scale = params.chunk(3, dim=-1)
        log_scale = AutoRegressiveFlow._clamp_log_sigma(log_scale)
        return logits, loc, log_scale

    def log_prob(self, value: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        logits, loc, log_scale = self(x)
        value = value.unsqueeze(-1)
        var = torch.exp(2.0 * log_scale)
        log_comp = -0.5 * (((value - loc) ** 2) / var + 2.0 * log_scale)
        log_comp = log_comp - 0.5 * self.log2pi
        return torch.logsumexp(F.log_softmax(logits, dim=-1) + log_comp, dim=-1)

    def sample(self, x: torch.Tensor) -> torch.Tensor:
        logits, loc, log_scale = self(x)
        idx = torch.distributions.Categorical(logits=logits).sample()
        gather_idx = idx.unsqueeze(-1)
        loc_i = loc.gather(-1, gather_idx).squeeze(-1)
        scale_i = log_scale.gather(-1, gather_idx).squeeze(-1).exp()
        return loc_i + scale_i * torch.randn_like(loc_i)


class TransformerLISmootherFlow(AutoRegressiveFlow):
    """Amortized smoother ``q(L, log1p(I) | D)`` with transformer contexts.

    The per-step contexts see the full detection sequence, so each latent day is
    conditioned on past and future observed detections. The trajectory density remains
    autoregressive so samples preserve temporal dependence.
    """

    def __init__(self, d_model: int = 128, n_heads: int = 4,
                 n_encoder_layers: int = 3, n_cross_layers: int = 2,
                 dim_feedforward: int = 256, dropout: float = 0.1,
                 use_delay_bias: bool = True, gru_hidden: int = 128,
                 use_latent_self_attention: bool = False,
                 num_mixture_components: int = 5, decoder_layers: int = 1):
        if decoder_layers < 1:
            raise ValueError("decoder_layers must be >= 1")
        embedding = TransformerEpidemicEmbeddingPerStep(
            d_model=d_model,
            n_heads=n_heads,
            n_encoder_layers=n_encoder_layers,
            n_cross_layers=n_cross_layers,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            use_delay_bias=use_delay_bias,
            use_latent_self_attention=use_latent_self_attention,
        )
        super().__init__(embedding_net=embedding)
        self.num_mixture_components = num_mixture_components
        self.decoder_layers = decoder_layers
        self.gru = nn.GRU(input_size=2 + self.feature_dim,
                          hidden_size=gru_hidden,
                          num_layers=decoder_layers,
                          dropout=dropout if decoder_layers > 1 else 0.0,
                          batch_first=True)
        self.l_head = GaussianMixtureScalarHead(gru_hidden, num_mixture_components)
        self.i_head = GaussianMixtureScalarHead(gru_hidden + 1, num_mixture_components)

    def log_prob(self, L: torch.Tensor, I: torch.Tensor, D: torch.Tensor) -> torch.Tensor:
        """Teacher-forced log density over ``(L, y=log1p(I))``. Returns ``(batch,)``."""
        h = self.embedding(D)
        batch = L.shape[0]
        y = torch.log1p(I.clamp(min=0.0))
        zeros = torch.zeros(batch, 1, device=L.device, dtype=L.dtype)
        L_prev = torch.cat([zeros, L[:, :-1]], dim=1)
        y_prev = torch.cat([zeros, y[:, :-1]], dim=1)

        gru_input = torch.cat([L_prev.unsqueeze(-1), y_prev.unsqueeze(-1), h], dim=-1)
        gru_out, _ = self.gru(gru_input)

        lp_L = self.l_head.log_prob(L, gru_out)
        i_in = torch.cat([gru_out, L.unsqueeze(-1)], dim=-1)
        lp_y = self.i_head.log_prob(y, i_in)
        return (lp_L + lp_y).sum(dim=-1)

    @torch.no_grad()
    def sample(self, n: int, D: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Draw posterior samples for one observation ``D``."""
        if D.dim() == 1:
            D = D.unsqueeze(0)
        h = self.embedding(D)
        if h.shape[0] != 1:
            raise ValueError("sample() expects a single observation D")
        h_exp = h.expand(n, -1, -1).contiguous()

        L = torch.zeros(n, self._n_dyn, device=D.device, dtype=h.dtype)
        y = torch.zeros(n, self._n_dyn, device=D.device, dtype=h.dtype)
        hidden = None
        L_prev = torch.zeros(n, 1, device=D.device, dtype=h.dtype)
        y_prev = torch.zeros(n, 1, device=D.device, dtype=h.dtype)

        for t in range(self._n_dyn):
            gru_in = torch.cat(
                [L_prev.unsqueeze(1), y_prev.unsqueeze(1), h_exp[:, t:t + 1, :]],
                dim=-1,
            )
            gru_out, hidden = self.gru(gru_in, hidden)
            gru_out = gru_out.squeeze(1)

            L_t = self.l_head.sample(gru_out)
            i_in = torch.cat([gru_out, L_t.unsqueeze(-1)], dim=-1)
            y_t = self.i_head.sample(i_in)

            L[:, t] = L_t
            y[:, t] = y_t
            L_prev = L_t.unsqueeze(-1)
            y_prev = y_t.unsqueeze(-1)

        I = torch.expm1(y).clamp(min=0.0)
        return L, I
