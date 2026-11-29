"""Variable-length conditional flow matching for epidemic trajectories.

The fixed-parameter model transports one token per latent time point, with two
channels ``(L_t, log1p(I_t))``.  When requested, the same flow also transports
one global token for ``phi`` and/or ``sigma``.  Joint self-attention between all
transported tokens preserves posterior dependence between trajectories and the
AR(1) hyperparameters.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn

from ...simulator.constants import K_m


@dataclass
class JointPosteriorSamples:
    """Aligned draws from ``q(L, I, phi?, sigma? | D)``."""

    L: torch.Tensor
    I: torch.Tensor
    phi: torch.Tensor | None = None
    sigma: torch.Tensor | None = None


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
    """Conditional flow-matching posterior for variable-length trajectories.

    ``infer_phi`` and ``infer_sigma`` are opt-in.  With both disabled, the
    module structure and state-dict keys remain compatible with the original
    fixed-parameter checkpoints.
    """

    def __init__(self, d_model: int = 128, n_heads: int = 4,
                 n_encoder_layers: int = 2, n_vector_layers: int = 3,
                 dim_feedforward: int = 256, dropout: float = 0.1,
                 k_m: int = K_m, *, infer_phi: bool = False,
                 infer_sigma: bool = False, phi_lo: float = 0.80,
                 phi_hi: float = 0.99, sigma_lo: float = 0.03,
                 sigma_hi: float = 0.25,
                 global_loss_weight: float = 1.0):
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model={d_model} must be divisible by n_heads={n_heads}")
        if not -1.0 < phi_lo < phi_hi < 1.0:
            raise ValueError("phi bounds must satisfy -1 < lo < hi < 1")
        if not 0.0 < sigma_lo < sigma_hi:
            raise ValueError("sigma bounds must satisfy 0 < lo < hi")
        if global_loss_weight <= 0.0:
            raise ValueError("global_loss_weight must be positive")

        self.d_model = d_model
        self.k_m = k_m
        self.infer_phi = infer_phi
        self.infer_sigma = infer_sigma
        self.phi_lo = phi_lo
        self.phi_hi = phi_hi
        self.sigma_lo = sigma_lo
        self.sigma_hi = sigma_hi
        self.global_loss_weight = global_loss_weight
        self.global_names = tuple(
            (["phi"] if infer_phi else []) + (["sigma"] if infer_sigma else [])
        )
        self.n_global = len(self.global_names)
        self.constructor = {
            "d_model": d_model,
            "n_heads": n_heads,
            "n_encoder_layers": n_encoder_layers,
            "n_vector_layers": n_vector_layers,
            "dim_feedforward": dim_feedforward,
            "dropout": dropout,
            "k_m": k_m,
            "infer_phi": infer_phi,
            "infer_sigma": infer_sigma,
            "phi_lo": phi_lo,
            "phi_hi": phi_hi,
            "sigma_lo": sigma_lo,
            "sigma_hi": sigma_hi,
            "global_loss_weight": global_loss_weight,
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

        if self.n_global:
            self.global_value_proj = nn.Linear(2, d_model)
            self.global_parameter_embedding = nn.Parameter(torch.empty(self.n_global, d_model))
            nn.init.normal_(self.global_parameter_embedding, std=0.02)
            self.global_velocity_head = nn.Linear(d_model, 1)
            self.register_buffer("global_mean", torch.zeros(self.n_global), persistent=True)
            self.register_buffer("global_std", torch.ones(self.n_global), persistent=True)

    @staticmethod
    def _as_batch(x: torch.Tensor) -> torch.Tensor:
        return x.unsqueeze(0) if x.dim() == 1 else x

    @staticmethod
    def _bounded_to_real(x: torch.Tensor, lo: float, hi: float, *,
                         log_scale: bool = False) -> torch.Tensor:
        if torch.any((x < lo) | (x > hi)):
            raise ValueError(f"target lies outside [{lo}, {hi}]")
        if log_scale:
            x = torch.log(x)
            lo, hi = math.log(lo), math.log(hi)
        unit = ((x - lo) / (hi - lo)).clamp(1e-6, 1.0 - 1e-6)
        return torch.logit(unit)

    @staticmethod
    def _real_to_bounded(x: torch.Tensor, lo: float, hi: float, *,
                         log_scale: bool = False) -> torch.Tensor:
        unit = torch.sigmoid(x)
        if log_scale:
            lo, hi = math.log(lo), math.log(hi)
            return torch.exp(lo + (hi - lo) * unit)
        return lo + (hi - lo) * unit

    def _pack_global_targets(self, *, phi: torch.Tensor | None,
                             sigma: torch.Tensor | None) -> torch.Tensor:
        values = []
        if self.infer_phi:
            if phi is None:
                raise ValueError("infer_phi=True requires phi targets")
            values.append(self._bounded_to_real(phi.reshape(-1), self.phi_lo, self.phi_hi))
        if self.infer_sigma:
            if sigma is None:
                raise ValueError("infer_sigma=True requires sigma targets")
            values.append(self._bounded_to_real(
                sigma.reshape(-1), self.sigma_lo, self.sigma_hi, log_scale=True,
            ))
        if not values:
            raise RuntimeError("model has no inferred global parameters")
        return torch.stack(values, dim=-1)

    def _decode_global(self, z: torch.Tensor) -> tuple[torch.Tensor | None,
                                                       torch.Tensor | None]:
        phi = sigma = None
        idx = 0
        if self.infer_phi:
            phi = self._real_to_bounded(z[:, idx], self.phi_lo, self.phi_hi)
            idx += 1
        if self.infer_sigma:
            sigma = self._real_to_bounded(
                z[:, idx], self.sigma_lo, self.sigma_hi, log_scale=True,
            )
        return phi, sigma

    def fit_standardizer(self, L: torch.Tensor, I: torch.Tensor,
                         theta_mask: torch.Tensor, *,
                         phi: torch.Tensor | None = None,
                         sigma: torch.Tensor | None = None) -> None:
        """Fit trajectory channels and optional transformed global channels."""
        theta = torch.stack([L, torch.log1p(I.clamp(min=0.0))], dim=-1)
        valid = theta_mask.to(device=theta.device, dtype=torch.bool)
        flat = theta[valid]
        if flat.numel() == 0:
            raise ValueError("cannot fit standardizer with no valid theta tokens")
        self.theta_mean.copy_(flat.mean(dim=0).detach().to(self.theta_mean.device))
        self.theta_std.copy_(
            flat.std(dim=0, unbiased=False).clamp_min(1e-4).detach().to(self.theta_std.device)
        )

        if self.n_global:
            global_values = self._pack_global_targets(phi=phi, sigma=sigma)
            self.global_mean.copy_(
                global_values.mean(dim=0).detach().to(self.global_mean.device)
            )
            self.global_std.copy_(
                global_values.std(dim=0, unbiased=False).clamp_min(1e-4)
                .detach().to(self.global_std.device)
            )

    def _standardize(self, theta: torch.Tensor) -> torch.Tensor:
        return (theta - self.theta_mean.to(theta.device, theta.dtype)) / self.theta_std.to(
            theta.device, theta.dtype)

    def _unstandardize(self, z: torch.Tensor) -> torch.Tensor:
        return z * self.theta_std.to(z.device, z.dtype) + self.theta_mean.to(z.device, z.dtype)

    def _standardize_global(self, values: torch.Tensor) -> torch.Tensor:
        return (values - self.global_mean.to(values.device, values.dtype)) / self.global_std.to(
            values.device, values.dtype)

    def _unstandardize_global(self, z: torch.Tensor) -> torch.Tensor:
        return z * self.global_std.to(z.device, z.dtype) + self.global_mean.to(z.device, z.dtype)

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
                     theta_mask: torch.Tensor, d_mask: torch.Tensor,
                     global_z: torch.Tensor | None = None
                     ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Predict the joint velocity of trajectory and optional global tokens."""
        D = self._as_batch(D).float()
        z = z.float()
        theta_mask = self._as_batch(theta_mask).to(device=z.device, dtype=torch.bool)
        d_mask = self._as_batch(d_mask).to(device=D.device, dtype=torch.bool)
        d_encoded = self.encode_d(D, d_mask)
        d_lengths = self._lengths(d_mask).to(z.dtype)
        return self._vector_field_from_encoded(
            s, z, d_encoded, theta_mask, d_mask, d_lengths, global_z
        )

    def _vector_field_from_encoded(
        self,
        s: torch.Tensor,
        z: torch.Tensor,
        d_encoded: torch.Tensor,
        theta_mask: torch.Tensor,
        d_mask: torch.Tensor,
        d_lengths: torch.Tensor,
        global_z: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Predict joint velocity using a precomputed detection representation."""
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

        features = torch.cat([z, latent_time.unsqueeze(-1), s_feat.unsqueeze(-1)], dim=-1)
        h = self.latent_value_proj(features)
        h = h + sinusoidal_position_encoding(
            n_max, self.d_model, device=z.device, dtype=h.dtype).unsqueeze(0)
        combined_mask = theta_mask

        if self.n_global:
            if global_z is None or global_z.shape != (batch, self.n_global):
                raise ValueError(f"global_z must have shape ({batch}, {self.n_global})")
            global_features = torch.stack([
                global_z.to(device=z.device, dtype=z.dtype),
                s[:, None].expand(batch, self.n_global),
            ], dim=-1)
            global_h = self.global_value_proj(global_features)
            global_h = global_h + self.global_parameter_embedding.to(global_h.dtype).unsqueeze(0)
            h = torch.cat([h, global_h], dim=1)
            global_mask = torch.ones(
                batch, self.n_global, device=z.device, dtype=torch.bool,
            )
            combined_mask = torch.cat([theta_mask, global_mask], dim=1)
        elif global_z is not None:
            raise ValueError("global_z was provided to a fixed-parameter model")

        cross, _ = self.cross_attn(
            h, d_encoded, d_encoded, key_padding_mask=~d_mask, need_weights=False,
        )
        h = self.cross_norm(h + self.cross_dropout(cross))
        h = self.vector_encoder(h, src_key_padding_mask=~combined_mask)
        h = self.out_norm(h)

        trajectory_velocity = self.velocity_head(h[:, :n_max])
        trajectory_velocity = trajectory_velocity.masked_fill(~theta_mask[..., None], 0.0)
        if not self.n_global:
            return trajectory_velocity
        global_velocity = self.global_velocity_head(h[:, n_max:]).squeeze(-1)
        return trajectory_velocity, global_velocity

    def loss(self, L: torch.Tensor, I: torch.Tensor, D: torch.Tensor,
             theta_mask: torch.Tensor, d_mask: torch.Tensor, *,
             phi: torch.Tensor | None = None,
             sigma: torch.Tensor | None = None,
             return_terms: bool = False) -> torch.Tensor | dict[str, torch.Tensor]:
        """Conditional flow-matching objective with block-normalized terms."""
        theta = torch.stack([L, torch.log1p(I.clamp(min=0.0))], dim=-1)
        theta_std = self._standardize(theta)
        mask = theta_mask.to(device=theta.device, dtype=torch.bool)
        z0 = torch.randn_like(theta_std)
        s = torch.rand(theta.shape[0], device=theta.device, dtype=theta.dtype)
        z_s = (1.0 - s[:, None, None]) * z0 + s[:, None, None] * theta_std
        target = theta_std - z0

        global_z_s = global_target = None
        if self.n_global:
            global_values = self._pack_global_targets(phi=phi, sigma=sigma).to(theta.device)
            global_std = self._standardize_global(global_values)
            global_z0 = torch.randn_like(global_std)
            global_z_s = (1.0 - s[:, None]) * global_z0 + s[:, None] * global_std
            global_target = global_std - global_z0

        prediction = self.vector_field(s, z_s, D, mask, d_mask, global_z_s)
        if self.n_global:
            trajectory_pred, global_pred = prediction
        else:
            trajectory_pred, global_pred = prediction, None

        sq = (trajectory_pred - target).pow(2).sum(dim=-1)
        trajectory_loss = sq[mask].mean()
        total = trajectory_loss
        terms = {"trajectory": trajectory_loss}
        if self.n_global:
            global_loss = (global_pred - global_target).pow(2).mean()
            total = total + self.global_loss_weight * global_loss
            terms["global"] = global_loss
        terms["total"] = total
        return terms if return_terms else total

    @torch.no_grad()
    def sample(self, D: torch.Tensor, n_samples: int, n_steps: int = 50,
               max_batch: int | None = 128) -> tuple[torch.Tensor, torch.Tensor]:
        """Sample ``(L, I)`` while marginalizing any jointly transported globals."""
        samples = self.sample_joint(D, n_samples, n_steps=n_steps, max_batch=max_batch)
        return samples.L, samples.I

    @torch.no_grad()
    def sample_joint(self, D: torch.Tensor, n_samples: int, n_steps: int = 50,
                     max_batch: int | None = 128) -> JointPosteriorSamples:
        """Draw aligned samples from ``q(L, I, phi?, sigma? | D)``."""
        if n_samples < 1 or n_steps < 1:
            raise ValueError("n_samples and n_steps must be positive")
        D = self._as_batch(D).float()
        if D.shape[0] != 1:
            raise ValueError("sample_joint() expects a single observation D")
        d_mask = torch.ones_like(D, dtype=torch.bool)
        d_encoded = self.encode_d(D, d_mask)
        d_lengths = self._lengths(d_mask).to(D.dtype)
        chunk_size = n_samples if max_batch is None else min(max_batch, n_samples)
        parts = []
        remaining = n_samples
        while remaining:
            n = min(chunk_size, remaining)
            parts.append(
                self._sample_joint_chunk(
                    D, n, n_steps, d_encoded, d_mask, d_lengths,
                )
            )
            remaining -= n
        return JointPosteriorSamples(
            L=torch.cat([part.L for part in parts], dim=0),
            I=torch.cat([part.I for part in parts], dim=0),
            phi=(torch.cat([part.phi for part in parts], dim=0)
                 if self.infer_phi else None),
            sigma=(torch.cat([part.sigma for part in parts], dim=0)
                   if self.infer_sigma else None),
        )

    @torch.no_grad()
    def _sample_joint_chunk(
        self,
        D: torch.Tensor,
        n_samples: int,
        n_steps: int,
        d_encoded: torch.Tensor,
        d_mask_single: torch.Tensor,
        d_lengths_single: torch.Tensor,
    ) -> JointPosteriorSamples:
        """Integrate one chunk while reusing the encoded observation."""
        valid_t = int(D.shape[1])
        n_dyn = valid_t + self.k_m - 1
        encoded_rep = d_encoded.expand(n_samples, -1, -1)
        d_mask = d_mask_single.expand(n_samples, -1)
        d_lengths = d_lengths_single.expand(n_samples)
        theta_mask = torch.ones(n_samples, n_dyn, dtype=torch.bool, device=D.device)
        z = torch.randn(n_samples, n_dyn, 2, device=D.device, dtype=D.dtype)
        global_z = (torch.randn(n_samples, self.n_global, device=D.device, dtype=D.dtype)
                    if self.n_global else None)
        dt = 1.0 / float(n_steps)
        for k in range(n_steps):
            s = torch.full((n_samples,), k * dt, device=D.device, dtype=D.dtype)
            velocity = self._vector_field_from_encoded(
                s, z, encoded_rep, theta_mask, d_mask, d_lengths, global_z,
            )
            if self.n_global:
                assert global_z is not None
                trajectory_velocity, global_velocity = velocity
                global_z = global_z + dt * global_velocity
            else:
                trajectory_velocity = velocity
            z = z + dt * trajectory_velocity
        theta = self._unstandardize(z)
        phi = sigma = None
        if self.n_global:
            phi, sigma = self._decode_global(self._unstandardize_global(global_z))
        return JointPosteriorSamples(
            L=theta[..., 0],
            I=torch.expm1(theta[..., 1]).clamp(min=0.0),
            phi=phi,
            sigma=sigma,
        )
