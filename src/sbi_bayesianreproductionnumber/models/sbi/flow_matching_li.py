"""Variable-length flow matching posteriors for epidemic trajectories.

The default ``split`` architecture estimates ``(L, I) | D`` with a detection
encoder and a latent vector field.  The optional ``simformer`` architecture uses
one token per day and trains a single vector field over the continuous joint
``(L, log1p(I), log1p(D))`` under changing condition masks.  Both architectures
use padding masks and sinusoidal positions so one checkpoint can process varying
observation lengths.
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
    """Flow-matching posterior for variable-length epidemic trajectories.

    ``architecture="split"`` preserves the original conditional posterior and
    its checkpoint layout.  ``architecture="simformer"`` replaces the split
    encoder/cross-attention path with an all-conditional daily-token model.
    """

    def __init__(self, d_model: int = 128, n_heads: int = 4,
                 n_encoder_layers: int = 2, n_vector_layers: int = 3,
                 dim_feedforward: int = 256, dropout: float = 0.1,
                 k_m: int = K_m, architecture: str = "split"):
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model={d_model} must be divisible by n_heads={n_heads}")
        if architecture not in {"split", "simformer"}:
            raise ValueError(
                f"architecture must be 'split' or 'simformer', got {architecture!r}"
            )
        if architecture == "simformer" and n_encoder_layers + n_vector_layers < 1:
            raise ValueError("the simformer architecture requires at least one layer")
        self.d_model = d_model
        self.k_m = k_m
        self.architecture = architecture

        if architecture == "simformer":
            # Each day is one compact token. The value, condition and availability
            # vectors each have one channel for L, log1p(I), and log1p(D).
            self.joint_value_proj = nn.Linear(9, d_model)
            self.flow_time_mlp = nn.Sequential(
                nn.Linear(1, d_model),
                nn.SiLU(),
                nn.Linear(d_model, d_model),
            )
            joint_layer = nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=n_heads,
                dim_feedforward=dim_feedforward,
                dropout=dropout,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            self.joint_encoder = nn.TransformerEncoder(
                joint_layer, num_layers=n_encoder_layers + n_vector_layers
            )
            self.joint_out_norm = nn.LayerNorm(d_model)
            self.joint_velocity_head = nn.Linear(d_model, 3)
            self.register_buffer("joint_mean", torch.zeros(3), persistent=True)
            self.register_buffer("joint_std", torch.ones(3), persistent=True)
            return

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
                         theta_mask: torch.Tensor, D: torch.Tensor | None = None,
                         d_mask: torch.Tensor | None = None) -> None:
        """Estimate channel-wise standardization from valid trajectory values.

        ``D`` and ``d_mask`` are optional for backward compatibility with the
        split model, and required by the all-conditional architecture.
        """
        theta = torch.stack([L, torch.log1p(I.clamp(min=0.0))], dim=-1)
        valid = theta_mask.to(device=theta.device, dtype=torch.bool)
        flat = theta[valid]
        if flat.numel() == 0:
            raise ValueError("cannot fit standardizer with no valid theta tokens")

        if self.architecture == "simformer":
            if D is None or d_mask is None:
                raise ValueError(
                    "the simformer standardizer requires D and d_mask"
                )
            D = self._as_batch(D).to(device=theta.device, dtype=theta.dtype)
            d_valid = self._as_batch(d_mask).to(device=theta.device, dtype=torch.bool)
            if D.shape != d_valid.shape:
                raise ValueError(
                    f"D and d_mask must have equal shapes, got {D.shape} and {d_valid.shape}"
                )
            log_D = torch.log1p(D.clamp(min=0.0))
            if not d_valid.any():
                raise ValueError("cannot fit standardizer with no valid D tokens")
            mean = torch.stack([
                flat[:, 0].mean(),
                flat[:, 1].mean(),
                log_D[d_valid].mean(),
            ])
            std = torch.stack([
                flat[:, 0].std(unbiased=False),
                flat[:, 1].std(unbiased=False),
                log_D[d_valid].std(unbiased=False),
            ]).clamp_min(1e-4)
            self.joint_mean.copy_(mean.detach().to(self.joint_mean.device))
            self.joint_std.copy_(std.detach().to(self.joint_std.device))
            return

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

    def _validate_joint_shapes(self, L: torch.Tensor, I: torch.Tensor,
                               D: torch.Tensor, theta_mask: torch.Tensor,
                               d_mask: torch.Tensor) -> None:
        if L.shape != I.shape or L.shape != theta_mask.shape:
            raise ValueError(
                "L, I, and theta_mask must have equal (batch, latent_day) shapes"
            )
        if D.shape != d_mask.shape:
            raise ValueError("D and d_mask must have equal (batch, observed_day) shapes")
        if L.shape[0] != D.shape[0]:
            raise ValueError("latent and detection batches must have equal size")
        expected = d_mask.to(torch.long).sum(dim=1) + self.k_m - 1
        actual = theta_mask.to(torch.long).sum(dim=1)
        if not torch.equal(actual, expected):
            raise ValueError(
                "each latent length must equal its detection length + k_m - 1"
            )
        if L.shape[1] != D.shape[1] + self.k_m - 1:
            raise ValueError(
                "padded latent width must equal padded detection width + k_m - 1"
            )

    def _pack_joint(self, L: torch.Tensor, I: torch.Tensor, D: torch.Tensor,
                    theta_mask: torch.Tensor, d_mask: torch.Tensor
                    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Align raw joint values on the latent-day grid.

        Returns ``(values, availability, day_mask)`` with shapes ``(B, N, 3)``,
        ``(B, N, 3)``, and ``(B, N)``. Detection day zero is aligned with latent
        index ``k_m - 1``.
        """
        L = self._as_batch(L).float()
        I = self._as_batch(I).to(device=L.device, dtype=L.dtype)
        D = self._as_batch(D).to(device=L.device, dtype=L.dtype)
        theta_mask = self._as_batch(theta_mask).to(device=L.device, dtype=torch.bool)
        d_mask = self._as_batch(d_mask).to(device=L.device, dtype=torch.bool)
        self._validate_joint_shapes(L, I, D, theta_mask, d_mask)

        batch, n_max = L.shape
        offset = self.k_m - 1
        values = torch.zeros(batch, n_max, 3, device=L.device, dtype=L.dtype)
        values[..., 0] = L
        values[..., 1] = torch.log1p(I.clamp(min=0.0))
        values[:, offset:offset + D.shape[1], 2] = torch.log1p(D.clamp(min=0.0))

        availability = torch.zeros(
            batch, n_max, 3, device=L.device, dtype=torch.bool
        )
        availability[..., :2] = theta_mask[..., None]
        availability[:, offset:offset + D.shape[1], 2] = d_mask
        return values, availability, theta_mask

    def _standardize_joint(self, values: torch.Tensor,
                           availability: torch.Tensor) -> torch.Tensor:
        mean = self.joint_mean.to(values.device, values.dtype)
        std = self.joint_std.to(values.device, values.dtype)
        standardized = (values - mean) / std
        return standardized.masked_fill(~availability, 0.0)

    def _unstandardize_joint(self, values: torch.Tensor) -> torch.Tensor:
        mean = self.joint_mean.to(values.device, values.dtype)
        std = self.joint_std.to(values.device, values.dtype)
        return values * std + mean

    def _sample_condition_mask(self, availability: torch.Tensor,
                               modes: torch.Tensor | None = None) -> torch.Tensor:
        """Draw Simformer condition states for each trajectory.

        Mode ids are joint=0, posterior=1, likelihood=2, random-0.3=3,
        random-0.7=4. Passing ids is useful for deterministic tests.
        """
        batch = availability.shape[0]
        if modes is None:
            modes = torch.randint(5, (batch,), device=availability.device)
        else:
            modes = modes.to(device=availability.device, dtype=torch.long).view(-1)
            if modes.numel() != batch or ((modes < 0) | (modes > 4)).any():
                raise ValueError("modes must contain one integer in [0, 4] per batch row")

        condition = torch.zeros_like(availability)
        posterior_rows = modes == 1
        likelihood_rows = modes == 2
        if posterior_rows.any():
            condition[posterior_rows, :, 2] = availability[posterior_rows, :, 2]
        if likelihood_rows.any():
            condition[likelihood_rows, :, :2] = availability[likelihood_rows, :, :2]
        for mode, probability in ((3, 0.3), (4, 0.7)):
            rows = modes == mode
            if rows.any():
                draw = torch.rand_like(
                    availability[rows], dtype=torch.float32
                ) < probability
                condition[rows] = draw & availability[rows]

        # An all-conditioned row has no score/velocity target. Fall back to the
        # joint mask for that row, matching the paper's handling of this case.
        no_latent = ~(availability & ~condition).flatten(1).any(dim=1)
        condition[no_latent] = False
        return condition & availability

    def _joint_vector_field(self, s: torch.Tensor, z: torch.Tensor,
                            condition_mask: torch.Tensor,
                            availability: torch.Tensor,
                            day_mask: torch.Tensor) -> torch.Tensor:
        """Predict velocity for standardized joint daily tokens."""
        z = z.float()
        condition_mask = condition_mask.to(device=z.device, dtype=torch.bool)
        availability = availability.to(device=z.device, dtype=torch.bool)
        day_mask = day_mask.to(device=z.device, dtype=torch.bool)
        batch, n_max, _ = z.shape
        if s.dim() == 0:
            s = s.expand(batch)
        s = s.to(device=z.device, dtype=z.dtype).view(batch, 1)

        features = torch.cat([
            z,
            condition_mask.to(z.dtype),
            availability.to(z.dtype),
        ], dim=-1)
        h = self.joint_value_proj(features)
        h = h + sinusoidal_position_encoding(
            n_max, self.d_model, device=z.device, dtype=h.dtype
        ).unsqueeze(0)
        h = h + self.flow_time_mlp(s).unsqueeze(1)
        h = self.joint_encoder(h, src_key_padding_mask=~day_mask)
        velocity = self.joint_velocity_head(self.joint_out_norm(h))
        return velocity.masked_fill(~availability, 0.0)

    def encode_d(self, D: torch.Tensor, d_mask: torch.Tensor) -> torch.Tensor:
        if self.architecture != "split":
            raise RuntimeError("encode_d() is only available for architecture='split'")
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
        if self.architecture != "split":
            raise RuntimeError("vector_field() is only available for architecture='split'")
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
             theta_mask: torch.Tensor, d_mask: torch.Tensor) -> torch.Tensor:
        if self.architecture == "simformer":
            values, availability, day_mask = self._pack_joint(
                L, I, D, theta_mask, d_mask
            )
            target_values = self._standardize_joint(values, availability)
            condition_mask = self._sample_condition_mask(availability)
            latent_mask = availability & ~condition_mask

            z0 = torch.randn_like(target_values)
            s = torch.rand(
                target_values.shape[0],
                device=target_values.device,
                dtype=target_values.dtype,
            )
            s_view = s[:, None, None]
            z_s = (1.0 - s_view) * z0 + s_view * target_values
            z_s = torch.where(condition_mask, target_values, z_s)
            z_s = z_s.masked_fill(~availability, 0.0)
            target_velocity = target_values - z0
            predicted_velocity = self._joint_vector_field(
                s, z_s, condition_mask, availability, day_mask
            )
            squared_error = (predicted_velocity - target_velocity).pow(2)

            # Average each trajectory over only its latent scalar variables so
            # short sequences and sparse random condition masks receive equal weight.
            counts = latent_mask.flatten(1).sum(dim=1).clamp_min(1)
            per_trajectory = (
                squared_error.masked_fill(~latent_mask, 0.0).flatten(1).sum(dim=1)
                / counts
            )
            return per_trajectory.mean()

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
        if self.architecture == "simformer":
            L, I, _ = self.sample_conditional(
                n_samples,
                D=D[0],
                n_steps=n_steps,
                max_batch=max_batch,
            )
            return L, I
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
        if self.architecture != "split":
            raise RuntimeError("_sample_chunk() is only available for architecture='split'")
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

    @staticmethod
    def _flatten_single(name: str, value: torch.Tensor) -> torch.Tensor:
        if value.dim() == 2 and value.shape[0] == 1:
            value = value[0]
        if value.dim() != 1:
            raise ValueError(f"{name} must be one-dimensional (or shape (1, length))")
        return value

    def _conditional_input(self, name: str, value: torch.Tensor | None,
                           condition_mask: torch.Tensor | None, length: int,
                           *, nonnegative: bool,
                           device: torch.device,
                           dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        if value is None:
            if condition_mask is not None and torch.as_tensor(condition_mask).bool().any():
                raise ValueError(f"{name}_condition_mask cannot condition absent {name}")
            return (
                torch.zeros(length, device=device, dtype=dtype),
                torch.zeros(length, device=device, dtype=torch.bool),
            )

        value = self._flatten_single(
            name, torch.as_tensor(value, device=device, dtype=dtype)
        )
        if value.numel() != length:
            raise ValueError(f"{name} must have length {length}, got {value.numel()}")
        if not torch.isfinite(value).all():
            raise ValueError(f"{name} must contain only finite values")
        if nonnegative and (value < 0).any():
            raise ValueError(f"{name} must be nonnegative")

        if condition_mask is None:
            mask = torch.ones(length, device=device, dtype=torch.bool)
        else:
            mask = self._flatten_single(
                f"{name}_condition_mask",
                torch.as_tensor(condition_mask, device=device, dtype=torch.bool),
            )
            if mask.numel() != length:
                raise ValueError(
                    f"{name}_condition_mask must have length {length}, got {mask.numel()}"
                )
        return value, mask

    @torch.no_grad()
    def sample_conditional(
        self,
        n_samples: int,
        *,
        T: int | None = None,
        D: torch.Tensor | None = None,
        L: torch.Tensor | None = None,
        I: torch.Tensor | None = None,
        d_condition_mask: torch.Tensor | None = None,
        l_condition_mask: torch.Tensor | None = None,
        i_condition_mask: torch.Tensor | None = None,
        n_steps: int = 50,
        max_batch: int | None = 128,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Sample an arbitrary conditional of the relaxed joint trajectory.

        ``L`` and ``I`` live on ``T + k_m - 1`` latent days, while ``D`` lives
        on the final ``T`` observed days. A supplied value is fully conditioned
        by default; pass its boolean mask to condition only selected days.
        Unspecified channels are generated. Returns full ``(L, I, D)`` draws.
        """
        if self.architecture != "simformer":
            raise RuntimeError(
                "sample_conditional() requires architecture='simformer'"
            )
        if n_samples < 1 or n_steps < 1:
            raise ValueError("n_samples and n_steps must both be >= 1")
        if max_batch is not None and max_batch < 1:
            raise ValueError("max_batch must be >= 1 or None")

        inferred_lengths: list[int] = []
        if D is not None:
            D_flat = self._flatten_single("D", torch.as_tensor(D))
            inferred_lengths.append(int(D_flat.numel()))
        for name, value in (("L", L), ("I", I)):
            if value is not None:
                flat = self._flatten_single(name, torch.as_tensor(value))
                inferred_lengths.append(int(flat.numel()) - self.k_m + 1)
        if T is None:
            if not inferred_lengths:
                raise ValueError("provide T or at least one of D, L, or I")
            T = inferred_lengths[0]
        if not isinstance(T, int) or T < 1:
            raise ValueError(f"T must be a positive integer, got {T!r}")
        if any(length != T for length in inferred_lengths):
            raise ValueError("D, L, I, and T imply inconsistent trajectory lengths")

        n_dyn = T + self.k_m - 1
        offset = self.k_m - 1
        device = self.joint_mean.device
        dtype = self.joint_mean.dtype
        L_value, L_condition = self._conditional_input(
            "L", L, l_condition_mask, n_dyn,
            nonnegative=False, device=device, dtype=dtype,
        )
        I_value, I_condition = self._conditional_input(
            "I", I, i_condition_mask, n_dyn,
            nonnegative=True, device=device, dtype=dtype,
        )
        D_value, D_condition = self._conditional_input(
            "D", D, d_condition_mask, T,
            nonnegative=True, device=device, dtype=dtype,
        )

        raw_values = torch.zeros(1, n_dyn, 3, device=device, dtype=dtype)
        raw_values[0, :, 0] = L_value
        raw_values[0, :, 1] = torch.log1p(I_value)
        raw_values[0, offset:, 2] = torch.log1p(D_value)
        availability = torch.zeros(1, n_dyn, 3, device=device, dtype=torch.bool)
        availability[0, :, :2] = True
        availability[0, offset:, 2] = True
        condition = torch.zeros_like(availability)
        condition[0, :, 0] = L_condition
        condition[0, :, 1] = I_condition
        condition[0, offset:, 2] = D_condition
        known = self._standardize_joint(raw_values, availability)
        day_mask = torch.ones(1, n_dyn, device=device, dtype=torch.bool)

        if max_batch is None or max_batch >= n_samples:
            return self._sample_joint_chunk(
                known, condition, availability, day_mask,
                n_samples=n_samples, n_steps=n_steps,
            )
        L_parts, I_parts, D_parts = [], [], []
        remaining = n_samples
        while remaining > 0:
            chunk_size = min(max_batch, remaining)
            L_chunk, I_chunk, D_chunk = self._sample_joint_chunk(
                known, condition, availability, day_mask,
                n_samples=chunk_size, n_steps=n_steps,
            )
            L_parts.append(L_chunk)
            I_parts.append(I_chunk)
            D_parts.append(D_chunk)
            remaining -= chunk_size
        return (
            torch.cat(L_parts, dim=0),
            torch.cat(I_parts, dim=0),
            torch.cat(D_parts, dim=0),
        )

    @torch.no_grad()
    def _sample_joint_chunk(
        self,
        known: torch.Tensor,
        condition: torch.Tensor,
        availability: torch.Tensor,
        day_mask: torch.Tensor,
        *,
        n_samples: int,
        n_steps: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        known = known.expand(n_samples, -1, -1).contiguous()
        condition = condition.expand(n_samples, -1, -1)
        availability = availability.expand(n_samples, -1, -1)
        day_mask = day_mask.expand(n_samples, -1)
        latent = availability & ~condition
        z = torch.randn_like(known)
        z = torch.where(condition, known, z).masked_fill(~availability, 0.0)
        dt = 1.0 / float(n_steps)
        for step in range(n_steps):
            s = torch.full(
                (n_samples,), step * dt, device=z.device, dtype=z.dtype
            )
            velocity = self._joint_vector_field(
                s, z, condition, availability, day_mask
            )
            z = torch.where(latent, z + dt * velocity, z)
            z = torch.where(condition, known, z).masked_fill(~availability, 0.0)

        raw = self._unstandardize_joint(z)
        offset = self.k_m - 1
        L = raw[..., 0]
        I = torch.expm1(raw[..., 1]).clamp(min=0.0)
        D = torch.expm1(raw[:, offset:, 2]).clamp(min=0.0)
        return L, I, D
