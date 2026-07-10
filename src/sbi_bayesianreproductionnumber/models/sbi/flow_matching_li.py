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
                 k_m: int = K_m, infer_sigma: bool = False,
                 sigma_lo: float = 0.03, sigma_hi: float = 0.25,
                 sigma_head_hidden: int | None = None,
                 sigma_loss_weight: float = 1.0):
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model={d_model} must be divisible by n_heads={n_heads}")
        self.d_model = d_model
        self.k_m = k_m
        # sigma inference is opt-in so old checkpoints (whose ctor dict omits these keys)
        # rebuild the exact fixed-sigma architecture and load_state_dict stays strict.
        self.infer_sigma = infer_sigma
        self.sigma_lo = sigma_lo
        self.sigma_hi = sigma_hi
        self.sigma_loss_weight = sigma_loss_weight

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

        if infer_sigma:
            # Global scalar head: a heteroscedastic Gaussian over standardized log-sigma,
            # conditioned on a masked mean-pool of encode_d(D) plus a log-length scalar
            # (sigma identifiability depends on the observed window length).
            hidden = sigma_head_hidden or d_model
            self.sigma_head = nn.Sequential(
                nn.Linear(d_model + 1, hidden),
                nn.GELU(),
                nn.Linear(hidden, 2),
            )
            self.register_buffer("logsig_mean", torch.zeros(1), persistent=True)
            self.register_buffer("logsig_std", torch.ones(1), persistent=True)

    @staticmethod
    def _as_batch(x: torch.Tensor) -> torch.Tensor:
        return x.unsqueeze(0) if x.dim() == 1 else x

    def fit_standardizer(self, L: torch.Tensor, I: torch.Tensor,
                         theta_mask: torch.Tensor,
                         sigma: torch.Tensor | None = None) -> None:
        """Estimate channel-wise standardization from valid ``(L, log1p(I))`` tokens.

        When ``infer_sigma`` is set, also fit the standardization of ``log sigma`` over the
        ``(B,)`` batch of per-trajectory sigmas (a per-sequence scalar, so it is standardized
        over trajectories, never over masked tokens).
        """
        theta = torch.stack([L, torch.log1p(I.clamp(min=0.0))], dim=-1)
        valid = theta_mask.to(device=theta.device, dtype=torch.bool)
        flat = theta[valid]
        if flat.numel() == 0:
            raise ValueError("cannot fit standardizer with no valid theta tokens")
        mean = flat.mean(dim=0)
        std = flat.std(dim=0, unbiased=False).clamp_min(1e-4)
        self.theta_mean.copy_(mean.detach().to(self.theta_mean.device))
        self.theta_std.copy_(std.detach().to(self.theta_std.device))
        if self.infer_sigma:
            if sigma is None:
                raise ValueError("infer_sigma=True requires `sigma` to fit its standardizer")
            log_sigma = torch.log(sigma.to(theta.device).clamp(min=1e-30)).reshape(-1)
            m = log_sigma.mean().reshape(1)
            sd = log_sigma.std(unbiased=False).clamp_min(1e-4).reshape(1)
            self.logsig_mean.copy_(m.detach().to(self.logsig_mean.device))
            self.logsig_std.copy_(sd.detach().to(self.logsig_std.device))

    def _pool_d(self, D: torch.Tensor, d_mask: torch.Tensor) -> torch.Tensor:
        """Masked mean-pool of ``encode_d(D)`` plus a ``log(length)`` scalar -> ``(B, d_model+1)``.

        The conditioning summary for the sigma head: it shares the detection encoder with the
        vector field, and appends the observed length because sigma identifiability grows with T.
        """
        d_enc = self.encode_d(D, d_mask)  # (B, t_max, d_model)
        d_mask_b = self._as_batch(d_mask).to(device=d_enc.device, dtype=torch.bool)
        lengths = self._lengths(d_mask_b).to(d_enc.dtype)  # (B,)
        pooled = (d_enc * d_mask_b[..., None]).sum(dim=1) / lengths[:, None]  # (B, d_model)
        return torch.cat([pooled, torch.log(lengths[:, None])], dim=-1)  # (B, d_model+1)

    def predict_sigma(self, D: torch.Tensor, d_mask: torch.Tensor
                      ) -> tuple[torch.Tensor, torch.Tensor]:
        """Params ``(m, sd)`` of ``q(standardized log-sigma | D)`` (each shape ``(B,)``)."""
        if not self.infer_sigma:
            raise RuntimeError("model was built with infer_sigma=False")
        out = self.sigma_head(self._pool_d(D, d_mask))  # (B, 2)
        m = out[:, 0]
        sd = torch.nn.functional.softplus(out[:, 1]) + 1e-3
        return m, sd

    @torch.no_grad()
    def sample_sigma(self, D: torch.Tensor, n_samples: int) -> torch.Tensor:
        """Draw ``n_samples`` posterior sigma values for one observation ``D`` -> ``(n,)``.

        Samples the Gaussian head in standardized log-sigma space, un-standardizes, and maps
        back with ``exp``. Not clamped to the prior box: honest samples let sigma-SBC reveal any
        boundary miscalibration (the plan's diagnostic), rather than hiding it behind a clamp.
        """
        if not self.infer_sigma:
            raise RuntimeError("model was built with infer_sigma=False")
        D = self._as_batch(D).float()
        if D.shape[0] != 1:
            raise ValueError("sample_sigma() expects a single observation D")
        d_mask = torch.ones(1, D.shape[1], dtype=torch.bool, device=D.device)
        m, sd = self.predict_sigma(D, d_mask)  # (1,), (1,)
        z = m + sd * torch.randn(n_samples, device=D.device, dtype=D.dtype)
        log_sigma = z * self.logsig_std.to(z.device, z.dtype) + self.logsig_mean.to(z.device, z.dtype)
        return torch.exp(log_sigma)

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
        batch, n_max, _ = z.shape

        if s.dim() == 0:
            s = s.expand(batch)
        s = s.to(device=z.device, dtype=z.dtype).view(batch)

        d_encoded = self.encode_d(D, d_mask)
        d_lengths = self._lengths(d_mask).to(z.dtype)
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
             theta_mask: torch.Tensor, d_mask: torch.Tensor,
             sigma: torch.Tensor | None = None, return_terms: bool = False):
        """Flow-matching loss (scalar by default).

        With ``infer_sigma`` the total is ``fm + sigma_loss_weight * sigma_nll`` where the
        sigma term is the Gaussian NLL of the true (standardized) log-sigma under the head.
        ``return_terms=True`` returns ``{"total", "fm"[, "sigma"]}`` for logging; the default
        scalar return keeps every existing caller (and the fixed-sigma path) unchanged.
        """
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
        fm = sq[mask].mean()
        total = fm
        sigma_nll = None
        if self.infer_sigma:
            if sigma is None:
                raise ValueError("infer_sigma=True requires the `sigma` tensor in loss()")
            m, sd = self.predict_sigma(D, d_mask)
            log_sigma = torch.log(sigma.to(device=fm.device, dtype=fm.dtype).clamp(min=1e-30))
            logsig_std = (log_sigma - self.logsig_mean) / self.logsig_std
            sigma_nll = (0.5 * ((logsig_std - m) / sd) ** 2 + torch.log(sd)).mean()
            total = fm + self.sigma_loss_weight * sigma_nll
        if return_terms:
            terms = {"total": total, "fm": fm}
            if sigma_nll is not None:
                terms["sigma"] = sigma_nll
            return terms
        return total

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
        if max_batch is None or max_batch >= n_samples:
            return self._sample_chunk(D, n_samples, n_steps)
        L_parts, I_parts = [], []
        remaining = n_samples
        while remaining > 0:
            n = min(max_batch, remaining)
            L_c, I_c = self._sample_chunk(D, n, n_steps)
            L_parts.append(L_c)
            I_parts.append(I_c)
            remaining -= n
        return torch.cat(L_parts, dim=0), torch.cat(I_parts, dim=0)

    @torch.no_grad()
    def _sample_chunk(self, D: torch.Tensor, n_samples: int, n_steps: int
                      ) -> tuple[torch.Tensor, torch.Tensor]:
        """Integrate ``n_samples`` draws for a single observation ``D`` (shape ``(1, T)``)."""
        valid_t = int(D.shape[1])
        n_dyn = valid_t + self.k_m - 1
        D_rep = D.expand(n_samples, -1).contiguous()
        d_mask = torch.ones(n_samples, valid_t, dtype=torch.bool, device=D.device)
        theta_mask = torch.ones(n_samples, n_dyn, dtype=torch.bool, device=D.device)
        z = torch.randn(n_samples, n_dyn, 2, device=D.device, dtype=D.dtype)
        dt = 1.0 / float(n_steps)
        for k in range(n_steps):
            s = torch.full((n_samples,), k * dt, device=D.device, dtype=D.dtype)
            z = z + dt * self.vector_field(s, z, D_rep, theta_mask, d_mask)
        theta = self._unstandardize(z)
        L = theta[..., 0]
        I = torch.expm1(theta[..., 1]).clamp(min=0.0)
        return L, I
