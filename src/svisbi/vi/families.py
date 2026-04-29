from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Mapping

import torch
import torch.nn as nn
import torch.nn.functional as F

from svisbi.models.base import TensorDict


def gaussian_log_prob(x: torch.Tensor, mean: torch.Tensor, log_scale: torch.Tensor) -> torch.Tensor:
    return (
        -0.5 * ((x - mean) / log_scale.exp().clamp_min(1e-6)) ** 2
        - log_scale
        - 0.5 * math.log(2.0 * math.pi)
    )


class SequenceEncoder(nn.Module):
    def __init__(self, theta_dim: int, hidden_dim: int = 64):
        super().__init__()
        self.rnn = nn.GRU(1 + theta_dim, hidden_dim, batch_first=True, bidirectional=True)
        self.out_dim = 2 * hidden_dim

    def forward(self, obs: torch.Tensor, theta: torch.Tensor) -> torch.Tensor:
        obs_feat = torch.log1p(obs.clamp_min(0.0)).unsqueeze(-1)
        theta_feat = theta.unsqueeze(1).expand(-1, obs.shape[1], -1)
        h, _ = self.rnn(torch.cat([obs_feat, theta_feat], dim=-1))
        return h


class AutoregressiveGaussianVI(nn.Module):
    """Diagonal Gaussian AR variational family for continuous latent states."""

    def __init__(
        self,
        theta_dim: int,
        latent_dim: int,
        hidden_dim: int = 64,
        log_scale_min: float = -5.0,
        log_scale_max: float = 1.5,
    ):
        super().__init__()
        self.latent_dim = latent_dim
        self.encoder = SequenceEncoder(theta_dim, hidden_dim)
        enc_dim = self.encoder.out_dim
        self.init_head = nn.Sequential(
            nn.Linear(enc_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 2 * latent_dim),
        )
        self.step_head = nn.Sequential(
            nn.Linear(enc_dim + latent_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 2 * latent_dim),
        )
        self.log_scale_min = log_scale_min
        self.log_scale_max = log_scale_max

    def _split(self, out: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        mu, log_scale = out[..., : self.latent_dim], out[..., self.latent_dim :]
        log_scale = log_scale.clamp(self.log_scale_min, self.log_scale_max)
        return mu, log_scale

    def sample(self, obs: torch.Tensor, theta: torch.Tensor, n_samples: int = 1) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.encoder(obs, theta)
        batch, time, _ = h.shape
        z = torch.empty(n_samples, batch, time, self.latent_dim, device=obs.device)
        log_q = torch.empty_like(z)

        mu, log_scale = self._split(self.init_head(h[:, 0]))
        eps = torch.randn(n_samples, batch, self.latent_dim, device=obs.device)
        z[:, :, 0] = mu.unsqueeze(0) + log_scale.exp().unsqueeze(0) * eps
        log_q[:, :, 0] = gaussian_log_prob(z[:, :, 0], mu.unsqueeze(0), log_scale.unsqueeze(0))

        for t in range(1, time):
            h_t = h[:, t].unsqueeze(0).expand(n_samples, -1, -1)
            inp = torch.cat([h_t, z[:, :, t - 1]], dim=-1).reshape(n_samples * batch, -1)
            mu_t, ls_t = self._split(self.step_head(inp))
            mu_t = mu_t.view(n_samples, batch, self.latent_dim)
            ls_t = ls_t.view(n_samples, batch, self.latent_dim)
            eps = torch.randn_like(mu_t)
            z[:, :, t] = mu_t + ls_t.exp() * eps
            log_q[:, :, t] = gaussian_log_prob(z[:, :, t], mu_t, ls_t)
        return z, log_q.sum((-1, -2))

    def sample_latents(self, obs: torch.Tensor, theta: torch.Tensor, n_samples: int = 1) -> tuple[TensorDict, torch.Tensor]:
        z, log_q = self.sample(obs, theta, n_samples)
        return {"z": z}, log_q


class EpidemicRelaxedVI(nn.Module):
    """Relaxed augmented variational family for L, U, and delay allocation logits."""

    def __init__(
        self,
        theta_dim: int,
        time_steps: int,
        km: int,
        hidden_dim: int = 64,
        log_scale_min: float = -5.0,
        log_scale_max: float = 1.5,
    ):
        super().__init__()
        self.time_steps = time_steps
        self.km = km
        self.state_vi = AutoregressiveGaussianVI(
            theta_dim=theta_dim,
            latent_dim=2,
            hidden_dim=hidden_dim,
            log_scale_min=log_scale_min,
            log_scale_max=log_scale_max,
        )
        enc_dim = self.state_vi.encoder.out_dim
        self.alpha_head = nn.Sequential(
            nn.Linear(enc_dim + 2, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 2 * km),
        )
        self.log_scale_min = log_scale_min
        self.log_scale_max = log_scale_max

    def _allocation_mask(self, time: int, device: torch.device) -> torch.Tensor:
        mask = torch.zeros(time, self.km, dtype=torch.bool, device=device)
        for t in range(time):
            for k in range(self.km):
                s = t - k - 1
                if 0 <= s < time:
                    mask[t, k] = True
        return mask

    def sample_latents(self, obs: torch.Tensor, theta: torch.Tensor, n_samples: int = 1) -> tuple[TensorDict, torch.Tensor]:
        h = self.state_vi.encoder(obs, theta)
        state, log_q_state = self.state_vi.sample(obs, theta, n_samples)
        x = state
        log_l = x[..., 0]
        raw_u = x[..., 1]

        batch, time = obs.shape
        h_rep = h.unsqueeze(0).expand(n_samples, -1, -1, -1)
        alpha_in = torch.cat([h_rep, x], dim=-1)
        alpha_params = self.alpha_head(alpha_in)
        alpha_mu, alpha_ls = alpha_params[..., : self.km], alpha_params[..., self.km :]
        alpha_ls = alpha_ls.clamp(self.log_scale_min, self.log_scale_max)
        eps = torch.randn_like(alpha_mu)
        alpha = alpha_mu + alpha_ls.exp() * eps
        log_q_alpha = gaussian_log_prob(alpha, alpha_mu, alpha_ls).sum((-1, -2))

        mask = self._allocation_mask(time, obs.device)
        alpha_masked = alpha.masked_fill(~mask.view(1, 1, time, self.km), -1e9)
        pi = torch.softmax(alpha_masked, dim=-1)
        pi = pi * mask.view(1, 1, time, self.km)
        pi = pi / pi.sum(-1, keepdim=True).clamp_min(1e-8)
        a_by_detection = obs.view(1, batch, time, 1) * pi

        # Convert detection-day/delay representation to infection-day/delay rows.
        a_by_infection = torch.zeros_like(a_by_detection)
        for t in range(time):
            for k in range(self.km):
                s = t - k - 1
                if 0 <= s < time:
                    a_by_infection[:, :, s, k] = a_by_detection[:, :, t, k]

        b_detected = a_by_infection.sum(-1)
        u = F.softplus(raw_u)
        infections = b_detected + u
        latents = {
            "L": log_l,
            "R": log_l.exp(),
            "raw_U": raw_u,
            "U": u,
            "I": infections,
            "A_detection": a_by_detection,
            "A": a_by_infection,
            "Pi": pi,
        }
        return latents, log_q_state + log_q_alpha


def build_ar_vi(config: Mapping[str, object], theta_dim: int, latent_dim: int) -> AutoregressiveGaussianVI:
    return AutoregressiveGaussianVI(
        theta_dim=theta_dim,
        latent_dim=latent_dim,
        hidden_dim=int(config.get("hidden_dim", 64)),
    )

