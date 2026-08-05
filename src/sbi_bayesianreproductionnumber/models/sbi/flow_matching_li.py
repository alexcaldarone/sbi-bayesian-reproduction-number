"""Variable-length flow matching posterior for ``(L, I) | D``.

This module deliberately avoids the fixed ``T``/``N_DYN`` embeddings used by the
existing transformer encoders. It uses sinusoidal positions and masks so the same
vector field can process different observed-window lengths.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn

from ...simulator.constants import K_m


def sinusoidal_position_encoding(length: int, dim: int, *,
                                 device: torch.device,
                                 dtype: torch.dtype) -> torch.Tensor:
    """Return ``(length, dim)`` sinusoidal positional encodings."""
    pos = torch.arange(length, device=device, dtype=dtype).unsqueeze(1)
    half = (dim + 1) // 2
    freq = torch.exp(
        torch.arange(half, device=device, dtype=dtype)
        * (-math.log(10000.0) / max(half - 1, 1))
    )
    angles = pos * freq.unsqueeze(0)
    enc = torch.zeros(length, dim, device=device, dtype=dtype)
    enc[:, 0::2] = torch.sin(angles[:, :enc[:, 0::2].shape[1]])
    enc[:, 1::2] = torch.cos(angles[:, :enc[:, 1::2].shape[1]])
    return enc


class LIFlowMatchingPosterior(nn.Module):
    """Conditional flow-matching posterior for variable-length LI trajectories."""

    def __init__(self, d_model: int = 128, n_heads: int = 4,
                 n_encoder_layers: int = 2, n_vector_layers: int = 3,
                 dim_feedforward: int = 256, dropout: float = 0.1,
                 k_m: int = K_m):
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model={d_model} must be divisible by n_heads={n_heads}")
        self.d_model = d_model
        self.k_m = k_m
        self.constructor = {
            "d_model": d_model,
            "n_heads": n_heads,
            "n_encoder_layers": n_encoder_layers,
            "n_vector_layers": n_vector_layers,
            "dim_feedforward": dim_feedforward,
            "dropout": dropout,
            "k_m": k_m,
        }

        self.d_value_proj = nn.Linear(3, d_model)
        d_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.d_encoder = nn.TransformerEncoder(d_layer, num_layers=n_encoder_layers)

        self.latent_value_proj = nn.Linear(4, d_model)
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=n_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.cross_norm = nn.LayerNorm(d_model)
        self.cross_dropout = nn.Dropout(dropout)

        z_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.vector_encoder = nn.TransformerEncoder(z_layer, num_layers=n_vector_layers)
        self.out_norm = nn.LayerNorm(d_model)
        self.velocity_head = nn.Linear(d_model, 2)

        self.register_buffer("theta_mean", torch.zeros(2), persistent=True)
        self.register_buffer("theta_std", torch.ones(2), persistent=True)

    @staticmethod
    def _as_batch(x: torch.Tensor) -> torch.Tensor:
        return x.unsqueeze(0) if x.dim() == 1 else x

    def fit_standardizer(self, L: torch.Tensor, I: torch.Tensor,
                         theta_mask: torch.Tensor) -> None:
        """Estimate channel-wise standardization from valid ``(L, log1p(I))`` tokens."""
        theta = torch.stack([L, torch.log1p(I.clamp(min=0.0))], dim=-1)
        valid = theta_mask.to(device=theta.device, dtype=torch.bool)
        flat = theta[valid]
        if flat.numel() == 0:
            raise ValueError("cannot fit standardizer with no valid theta tokens")
        mean = flat.mean(dim=0)
        std = flat.std(dim=0, unbiased=False).clamp_min(1e-4)
        self.theta_mean.copy_(mean.detach().to(self.theta_mean.device))
        self.theta_std.copy_(std.detach().to(self.theta_std.device))

    def _standardize(self, theta: torch.Tensor) -> torch.Tensor:
        return (theta - self.theta_mean.to(theta.device, theta.dtype)) / self.theta_std.to(
            theta.device, theta.dtype)

    def _unstandardize(self, z: torch.Tensor) -> torch.Tensor:
        return z * self.theta_std.to(z.device, z.dtype) + self.theta_mean.to(z.device, z.dtype)

    def _lengths(self, mask: torch.Tensor) -> torch.Tensor:
        return mask.to(torch.long).sum(dim=1).clamp_min(1)

    def encode_d(self, D: torch.Tensor, d_mask: torch.Tensor) -> torch.Tensor:
        D = self._as_batch(D).float()
        d_mask = self._as_batch(d_mask).to(device=D.device, dtype=torch.bool)
        batch, t_max = D.shape
        lengths = self._lengths(d_mask).to(D.dtype)
        idx = torch.arange(t_max, device=D.device, dtype=D.dtype).unsqueeze(0).expand(batch, -1)
        time = idx / (lengths[:, None] - 1.0).clamp_min(1.0)
        features = torch.stack([
            torch.log1p(D.clamp(min=0.0)),
            time,
            d_mask.to(D.dtype),
        ], dim=-1)
        tokens = self.d_value_proj(features)
        tokens = tokens + sinusoidal_position_encoding(
            t_max, self.d_model, device=D.device, dtype=tokens.dtype).unsqueeze(0)
        return self.d_encoder(tokens, src_key_padding_mask=~d_mask)

    def vector_field(self, s: torch.Tensor, z: torch.Tensor, D: torch.Tensor,
                     theta_mask: torch.Tensor, d_mask: torch.Tensor) -> torch.Tensor:
        """Predict velocity for standardized latent trajectory ``z``."""
        D = self._as_batch(D).float()
        z = z.float()
        theta_mask = self._as_batch(theta_mask).to(device=z.device, dtype=torch.bool)
        d_mask = self._as_batch(d_mask).to(device=D.device, dtype=torch.bool)
        d_encoded = self.encode_d(D, d_mask)
        d_lengths = self._lengths(d_mask).to(z.dtype)
        return self._vector_field_from_encoded(
            s, z, d_encoded, theta_mask, d_mask, d_lengths
        )

    def _vector_field_from_encoded(
        self,
        s: torch.Tensor,
        z: torch.Tensor,
        d_encoded: torch.Tensor,
        theta_mask: torch.Tensor,
        d_mask: torch.Tensor,
        d_lengths: torch.Tensor,
    ) -> torch.Tensor:
        """Predict velocity using a precomputed detection representation."""
        z = z.float()
        theta_mask = self._as_batch(theta_mask).to(device=z.device, dtype=torch.bool)
        d_mask = self._as_batch(d_mask).to(device=z.device, dtype=torch.bool)
        d_encoded = self._as_batch(d_encoded).to(device=z.device, dtype=z.dtype)
        d_lengths = d_lengths.to(device=z.device, dtype=z.dtype).reshape(-1)
        batch, n_max, _ = z.shape

        if s.dim() == 0:
            s = s.expand(batch)
        s = s.to(device=z.device, dtype=z.dtype).view(batch)
        if d_encoded.shape[0] != batch or d_mask.shape[0] != batch:
            raise ValueError("encoded detections and masks must match the latent batch")
        if d_lengths.numel() != batch:
            raise ValueError("one detection length is required per latent batch element")
        latent_idx = torch.arange(n_max, device=z.device, dtype=z.dtype)
        latent_day = latent_idx.unsqueeze(0) - float(self.k_m - 1)
        latent_time = latent_day / (d_lengths[:, None] - 1.0).clamp_min(1.0)
        s_feat = s[:, None].expand(batch, n_max)

        features = torch.cat([
            z,
            latent_time.unsqueeze(-1),
            s_feat.unsqueeze(-1),
        ], dim=-1)
        h = self.latent_value_proj(features)
        h = h + sinusoidal_position_encoding(
            n_max, self.d_model, device=z.device, dtype=h.dtype).unsqueeze(0)

        cross, _ = self.cross_attn(h, d_encoded, d_encoded, key_padding_mask=~d_mask,
                                   need_weights=False)
        h = self.cross_norm(h + self.cross_dropout(cross))
        h = self.vector_encoder(h, src_key_padding_mask=~theta_mask)
        velocity = self.velocity_head(self.out_norm(h))
        return velocity.masked_fill(~theta_mask[..., None], 0.0)

    def loss(self, L: torch.Tensor, I: torch.Tensor, D: torch.Tensor,
             theta_mask: torch.Tensor, d_mask: torch.Tensor) -> torch.Tensor:
        theta = torch.stack([L, torch.log1p(I.clamp(min=0.0))], dim=-1)
        theta_std = self._standardize(theta)
        mask = theta_mask.to(device=theta.device, dtype=torch.bool)
        z0 = torch.randn_like(theta_std)
        s = torch.rand(theta.shape[0], device=theta.device, dtype=theta.dtype)
        s_view = s[:, None, None]
        z_s = (1.0 - s_view) * z0 + s_view * theta_std
        target = theta_std - z0
        pred = self.vector_field(s, z_s, D, mask, d_mask)
        sq = (pred - target).pow(2).sum(dim=-1)
        return sq[mask].mean()

    @torch.no_grad()
    def sample(self, D: torch.Tensor, n_samples: int, n_steps: int = 50,
               max_batch: int | None = 128) -> tuple[torch.Tensor, torch.Tensor]:
        """Sample ``(L, I)`` for one observed detection sequence.

        ``max_batch`` caps how many posterior draws are integrated in a single
        forward pass to bound peak GPU memory. The draws are i.i.d. given ``D``,
        so chunking is distributionally identical to sampling all at once (only
        the exact random draws differ). Pass ``None`` to integrate every draw in
        one batch (the old behaviour).
        """
        D = self._as_batch(D).float()
        if D.shape[0] != 1:
            raise ValueError("sample() expects a single observation D")
        d_mask = torch.ones_like(D, dtype=torch.bool)
        # D is fixed throughout the ODE and across posterior-draw chunks.  Cache
        # its Transformer representation once rather than recomputing it at
        # every Euler step.
        d_encoded = self.encode_d(D, d_mask)
        d_lengths = self._lengths(d_mask).to(D.dtype)
        if max_batch is None or max_batch >= n_samples:
            return self._sample_chunk(
                D, n_samples, n_steps, d_encoded, d_mask, d_lengths
            )
        L_parts, I_parts = [], []
        remaining = n_samples
        while remaining > 0:
            n = min(max_batch, remaining)
            L_c, I_c = self._sample_chunk(
                D, n, n_steps, d_encoded, d_mask, d_lengths
            )
            L_parts.append(L_c)
            I_parts.append(I_c)
            remaining -= n
        return torch.cat(L_parts, dim=0), torch.cat(I_parts, dim=0)

    @torch.no_grad()
    def _sample_chunk(
        self,
        D: torch.Tensor,
        n_samples: int,
        n_steps: int,
        d_encoded: torch.Tensor | None = None,
        d_mask_single: torch.Tensor | None = None,
        d_lengths_single: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Integrate ``n_samples`` draws for a single observation ``D`` (shape ``(1, T)``)."""
        valid_t = int(D.shape[1])
        n_dyn = valid_t + self.k_m - 1
        if d_mask_single is None:
            d_mask_single = torch.ones_like(D, dtype=torch.bool)
        if d_encoded is None:
            d_encoded = self.encode_d(D, d_mask_single)
        if d_lengths_single is None:
            d_lengths_single = self._lengths(d_mask_single).to(D.dtype)
        encoded_rep = d_encoded.expand(n_samples, -1, -1)
        d_mask = d_mask_single.expand(n_samples, -1)
        d_lengths = d_lengths_single.expand(n_samples)
        theta_mask = torch.ones(n_samples, n_dyn, dtype=torch.bool, device=D.device)
        z = torch.randn(n_samples, n_dyn, 2, device=D.device, dtype=D.dtype)
        dt = 1.0 / float(n_steps)
        for k in range(n_steps):
            s = torch.full((n_samples,), k * dt, device=D.device, dtype=D.dtype)
            z = z + dt * self._vector_field_from_encoded(
                s, z, encoded_rep, theta_mask, d_mask, d_lengths
            )
        theta = self._unstandardize(z)
        L = theta[..., 0]
        I = torch.expm1(theta[..., 1]).clamp(min=0.0)
        return L, I
