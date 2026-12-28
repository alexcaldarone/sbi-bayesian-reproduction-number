"""Transformer per-timestep embedding for epidemic detections.

The module maps a length-T observed detection window D to one context vector per latent
day on the N_DYN grid. Detection tokens first self-attend over observed reporting days;
fixed latent-day query tokens then cross-attend to the encoded detections, optionally with
a soft bias from the detection-delay kernel.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn

from ...simulator.constants import K_m, N_DYN, T
from ...simulator.kernels import get_delay_distribution


class _CrossAttentionBlock(nn.Module):
    """Pre-norm cross-attention block with optional additive attention bias."""

    def __init__(self, d_model: int, n_heads: int, dim_feedforward: int,
                 dropout: float):
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model={d_model} must be divisible by n_heads={n_heads}")
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.norm_q = nn.LayerNorm(d_model)
        self.norm_ff = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        self.ff = nn.Sequential(
            nn.Linear(d_model, dim_feedforward),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, d_model),
        )

    def _split_heads(self, x: torch.Tensor) -> torch.Tensor:
        b, n, _ = x.shape
        x = x.view(b, n, self.n_heads, self.head_dim)
        return x.transpose(1, 2)  # (B, H, N, Dh)

    def forward(self, query: torch.Tensor, memory: torch.Tensor, *,
                attn_bias: torch.Tensor | None = None,
                memory_padding_mask: torch.Tensor | None = None) -> torch.Tensor:
        residual = query
        q_in = self.norm_q(query)
        q = self._split_heads(self.q_proj(q_in))
        k = self._split_heads(self.k_proj(memory))
        v = self._split_heads(self.v_proj(memory))
        logits = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        if attn_bias is not None:
            logits = logits + attn_bias.to(device=logits.device, dtype=logits.dtype)
        if memory_padding_mask is not None:
            mask = memory_padding_mask[:, None, None, :].to(torch.bool)
            logits = logits.masked_fill(mask, torch.finfo(logits.dtype).min)
        attn = torch.softmax(logits, dim=-1)
        attn = self.dropout(attn)
        out = torch.matmul(attn, v)  # (B, H, Nq, Dh)
        out = out.transpose(1, 2).contiguous().view(query.shape[0], query.shape[1],
                                                    self.d_model)
        query = residual + self.dropout(self.out_proj(out))
        query = query + self.dropout(self.ff(self.norm_ff(query)))
        return query


class TransformerEpidemicEmbeddingPerStep(nn.Module):
    """D -> transformer contexts h_t on the latent N_DYN grid."""

    def __init__(self, d_model: int = 128, n_heads: int = 4,
                 n_encoder_layers: int = 3, n_cross_layers: int = 2,
                 dim_feedforward: int = 256, dropout: float = 0.1,
                 use_delay_bias: bool = True, delay_out_of_window_bias: float = -5.0,
                 use_latent_self_attention: bool = False,
                 observation_length: int = T, k_m: int = K_m,
                 n_dyn: int | None = None):
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model={d_model} must be divisible by n_heads={n_heads}")
        self.feature_dim = d_model
        self.d_model = d_model
        if observation_length < 1 or k_m < 1:
            raise ValueError("observation_length and k_m must be positive")
        expected_n_dyn = int(observation_length) + int(k_m) - 1
        if n_dyn is None:
            n_dyn = expected_n_dyn
        if int(n_dyn) != expected_n_dyn:
            raise ValueError(
                "n_dyn must equal observation_length + k_m - 1 "
                f"({expected_n_dyn}), got {n_dyn}"
            )
        self.observation_length = int(observation_length)
        self.k_m = int(k_m)
        self.n_dyn = int(n_dyn)
        self.use_delay_bias = use_delay_bias
        self.use_latent_self_attention = use_latent_self_attention

        self.d_value_proj = nn.Linear(4, d_model)
        self.query_value_proj = nn.Linear(2, d_model)
        self.type_embedding = nn.Embedding(2, d_model)
        self.d_pos_embedding = nn.Embedding(self.observation_length, d_model)
        self.latent_pos_embedding = nn.Embedding(self.n_dyn, d_model)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.d_encoder = nn.TransformerEncoder(enc_layer, num_layers=n_encoder_layers)
        self.cross_layers = nn.ModuleList([
            _CrossAttentionBlock(d_model, n_heads, dim_feedforward, dropout)
            for _ in range(n_cross_layers)
        ])
        self.latent_self_layers = nn.ModuleList([
            nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=n_heads,
                dim_feedforward=dim_feedforward,
                dropout=dropout,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            for _ in range(n_cross_layers)
        ]) if use_latent_self_attention else nn.ModuleList()
        self.out_norm = nn.LayerNorm(d_model)

        self.register_buffer(
            "_d_time", torch.arange(self.observation_length), persistent=False
        )
        self.register_buffer(
            "_latent_index", torch.arange(self.n_dyn), persistent=False
        )
        self.register_buffer(
            "_delay_bias",
            self._build_delay_bias(delay_out_of_window_bias),
            persistent=False,
        )

    def _build_delay_bias(self, out_of_window_bias: float) -> torch.Tensor:
        m = get_delay_distribution(self.k_m).float()
        latent_day = torch.arange(self.n_dyn) - (self.k_m - 1)
        observed_day = torch.arange(self.observation_length)
        lag = observed_day[None, :] - latent_day[:, None]
        bias = torch.full(
            (self.n_dyn, self.observation_length), float(out_of_window_bias)
        )
        valid = (lag >= 0) & (lag < self.k_m)
        bias[valid] = torch.log(m[lag[valid]].clamp_min(1e-8))
        return bias[None, None, :, :]  # broadcast over B and heads

    def _d_tokens(self, D: torch.Tensor, observed_mask: torch.Tensor,
                  completeness: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        b = D.shape[0]
        t = self._d_time.to(D.device)
        time = t.float().div(max(self.observation_length - 1, 1)).unsqueeze(0).expand(
            b, self.observation_length
        )
        features = torch.stack([
            torch.log1p(D.clamp(min=0.0)),
            time,
            observed_mask,
            completeness,
        ], dim=-1)
        tokens = self.d_value_proj(features)
        type_ids = torch.zeros(
            b, self.observation_length, dtype=torch.long, device=D.device
        )
        tokens = tokens + self.type_embedding(type_ids)
        tokens = tokens + self.d_pos_embedding(t).unsqueeze(0)
        padding_mask = observed_mask <= 0
        return tokens, padding_mask

    def _latent_queries(self, batch: int, device: torch.device) -> torch.Tensor:
        idx = self._latent_index.to(device)
        latent_day = idx - (self.k_m - 1)
        features = torch.stack([
            latent_day.float().div(max(self.observation_length - 1, 1)),
            (latent_day < 0).float(),
        ], dim=-1)
        queries = self.query_value_proj(features)
        type_ids = torch.ones(self.n_dyn, dtype=torch.long, device=device)
        queries = queries + self.type_embedding(type_ids)
        queries = queries + self.latent_pos_embedding(idx)
        return queries.unsqueeze(0).expand(batch, self.n_dyn, self.d_model)

    def forward(self, D: torch.Tensor, observed_mask: torch.Tensor | None = None,
                completeness: torch.Tensor | None = None) -> torch.Tensor:
        if D.dim() == 1:
            D = D.unsqueeze(0)
        if D.shape[1] != self.observation_length:
            raise ValueError(
                f"expected D with length T={self.observation_length}, "
                f"got shape {tuple(D.shape)}"
            )
        D = D.float()
        if observed_mask is None:
            observed_mask = torch.ones_like(D)
        if completeness is None:
            completeness = torch.ones_like(D)
        observed_mask = observed_mask.to(device=D.device, dtype=D.dtype)
        completeness = completeness.to(device=D.device, dtype=D.dtype)

        d_tokens, padding_mask = self._d_tokens(D, observed_mask, completeness)
        d_encoded = self.d_encoder(d_tokens, src_key_padding_mask=padding_mask)
        h = self._latent_queries(D.shape[0], D.device)
        attn_bias = self._delay_bias if self.use_delay_bias else None
        for i, layer in enumerate(self.cross_layers):
            h = layer(h, d_encoded, attn_bias=attn_bias,
                      memory_padding_mask=padding_mask)
            if self.use_latent_self_attention:
                h = self.latent_self_layers[i](h)
        return self.out_norm(h)
