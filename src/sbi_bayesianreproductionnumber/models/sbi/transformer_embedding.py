"""Single-vector transformer embedding for the (L, I) | D normalizing flow.

The autoregressive flows consume the per-day transformer contexts directly; an sbi NSF/MAF
flow instead conditions on one fixed-size summary vector. This module reuses
``TransformerEpidemicEmbeddingPerStep`` to produce the per-day contexts h_t (B, N_DYN, d_model)
and pools them with a single **learned summary query** that cross-attends over the contexts
(reusing ``_CrossAttentionBlock``), then projects to ``summary_dim`` — mirroring how
``EpidemicEmbedding`` turns the CNN+BiLSTM features into a single vector.

Drop-in replacement for ``EpidemicEmbedding`` as an sbi ``embedding_net``: ``forward(D)`` takes a
length-T detection window (B, T) and returns (B, summary_dim). log1p(D) is applied internally
(inside the per-step module), so the estimator keeps ``z_score_x="none"``.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from .transformer_embedding_per_step import (
    TransformerEpidemicEmbeddingPerStep,
    _CrossAttentionBlock,
)


class TransformerEpidemicEmbedding(nn.Module):
    """D -> transformer per-day contexts -> learned-query attention pool -> (B, summary_dim)."""

    def __init__(self, summary_dim: int = 128, d_model: int = 128, n_heads: int = 4,
                 n_encoder_layers: int = 1, n_cross_layers: int = 1,
                 dim_feedforward: int = 256, dropout: float = 0.1,
                 use_delay_bias: bool = True):
        super().__init__()
        self.per_step = TransformerEpidemicEmbeddingPerStep(
            d_model=d_model,
            n_heads=n_heads,
            n_encoder_layers=n_encoder_layers,
            n_cross_layers=n_cross_layers,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            use_delay_bias=use_delay_bias,
        )
        self.summary_query = nn.Parameter(torch.empty(1, 1, d_model))
        nn.init.normal_(self.summary_query, std=0.02)
        self.pool = _CrossAttentionBlock(d_model, n_heads, dim_feedforward, dropout)
        # terminal norm: the pre-norm pooling block has no output norm, so without this the
        # residual stream magnitude runs away (a collapsed run hit ||out||~134 vs CNN+LSTM ~1).
        self.pool_norm = nn.LayerNorm(d_model)
        self.projection = nn.Sequential(
            nn.Linear(d_model, summary_dim),
            nn.ReLU(),
            nn.Linear(summary_dim, summary_dim),
        )
        self.summary_dim = summary_dim
        self.d_model = d_model

    def forward(self, D: torch.Tensor, observed_mask: torch.Tensor | None = None,
                completeness: torch.Tensor | None = None) -> torch.Tensor:
        h = self.per_step(D, observed_mask, completeness)        # (B, N_DYN, d_model)
        q = self.summary_query.expand(h.shape[0], -1, -1)        # (B, 1, d_model)
        pooled = self.pool(q, h).squeeze(1)                      # (B, d_model); full grid -> no mask
        return self.projection(self.pool_norm(pooled))           # (B, summary_dim)
