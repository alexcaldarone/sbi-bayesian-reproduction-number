from __future__ import annotations

from typing import Any, Mapping

import torch

from svisbi.models.base import BaseModelSpec, LogProbParts, SimBatch, TensorDict
from svisbi.models.utils import normal_log_prob, poisson_log_prob_continuous, set_seed
from svisbi.vi.families import AutoregressiveGaussianVI


class PoissonARSSM(BaseModelSpec):
    name = "poisson_ar_ssm"

    def __init__(self, config: Mapping[str, Any]):
        self.t = int(config.get("time_steps", 80))
        self.rho_bounds = tuple(config.get("rho_bounds", [0.0, 0.95]))
        self.sigma_bounds = tuple(config.get("sigma_bounds", [0.05, 0.8]))
        self.z0_scale = float(config.get("z0_scale", 1.0))
        self.theta_dim = 2
        self.obs_dim = self.t

    def sample_theta(self, n: int, device: torch.device | str = "cpu") -> torch.Tensor:
        low = torch.tensor([self.rho_bounds[0], self.sigma_bounds[0]], device=device)
        high = torch.tensor([self.rho_bounds[1], self.sigma_bounds[1]], device=device)
        return low + (high - low) * torch.rand(n, 2, device=device)

    def simulate(self, theta: torch.Tensor, seed: int | None = None) -> SimBatch:
        set_seed(seed)
        n = theta.shape[0]
        z = torch.zeros(n, self.t, device=theta.device)
        z[:, 0] = self.z0_scale * torch.randn(n, device=theta.device)
        rho, sigma = theta[:, 0], theta[:, 1]
        for t in range(1, self.t):
            z[:, t] = rho * z[:, t - 1] + sigma * torch.randn(n, device=theta.device)
        rate = z.exp().clamp_max(1e6)
        obs = torch.poisson(rate)
        return SimBatch(theta=theta.detach().cpu(), obs=obs.detach().cpu(), latents={"z": z.detach().cpu()}, metadata={"model": self.name})

    def build_variational_family(self, config: Mapping[str, Any]):
        return AutoregressiveGaussianVI(self.theta_dim, latent_dim=1, hidden_dim=int(config.get("hidden_dim", 64)))

    def log_prob_relaxed(self, latents: TensorDict, obs: torch.Tensor, theta: torch.Tensor) -> LogProbParts:
        z = latents["z"].squeeze(-1)
        s = z.shape[0]
        theta_s = theta.unsqueeze(0).expand(s, -1, -1)
        rho, sigma = theta_s[..., 0], theta_s[..., 1].clamp_min(1e-4)
        lp0 = normal_log_prob(z[..., 0], torch.zeros_like(z[..., 0]), torch.full_like(z[..., 0], self.z0_scale))
        lp_steps = normal_log_prob(z[..., 1:], rho.unsqueeze(-1) * z[..., :-1], sigma.unsqueeze(-1)).sum(-1)
        lp_obs = poisson_log_prob_continuous(obs.unsqueeze(0), z.exp()).sum(-1)
        total = lp0 + lp_steps + lp_obs
        return LogProbParts(total=total, parts={"log_p_z": lp0 + lp_steps, "log_p_y": lp_obs})

    def posterior_predictive(self, latents: TensorDict, theta: torch.Tensor, n_samples: int = 1) -> torch.Tensor:
        return latents["z"].squeeze(-1).exp()

    def summarize_latents(self, latents: TensorDict) -> TensorDict:
        out = dict(latents)
        if "z" in out:
            out["z"] = out["z"].squeeze(-1)
        return out


class DelayedPoissonSSM(PoissonARSSM):
    name = "delayed_poisson_ssm"

    def __init__(self, config: Mapping[str, Any]):
        super().__init__(config)
        self.delay = torch.tensor(config.get("delay_weights", [0.2, 0.5, 0.3]), dtype=torch.float32)

    def simulate(self, theta: torch.Tensor, seed: int | None = None) -> SimBatch:
        base = super().simulate(theta, seed)
        z = base.latents["z"]
        infections = torch.poisson(z.exp().clamp_max(1e6))
        obs = torch.zeros_like(infections)
        for t in range(self.t):
            for k, p in enumerate(self.delay):
                s = t - k - 1
                if s >= 0:
                    obs[:, t] += torch.poisson((infections[:, s] * p).clamp_min(0.0))
        return SimBatch(theta=base.theta, obs=obs, latents={"z": z, "I": infections}, metadata={"model": self.name})

    def log_prob_relaxed(self, latents: TensorDict, obs: torch.Tensor, theta: torch.Tensor) -> LogProbParts:
        base = super().log_prob_relaxed(latents, torch.zeros_like(obs), theta)
        z = latents["z"].squeeze(-1)
        rate_i = z.exp()
        delay = self.delay.to(obs.device)
        lam_y = torch.zeros_like(z)
        for t in range(self.t):
            for k, p in enumerate(delay):
                s = t - k - 1
                if s >= 0:
                    lam_y[..., t] += rate_i[..., s] * p
        lp_y = poisson_log_prob_continuous(obs.unsqueeze(0), lam_y.clamp_min(1e-8)).sum(-1)
        total = base.parts["log_p_z"] + lp_y
        return LogProbParts(total=total, parts={"log_p_z": base.parts["log_p_z"], "log_p_y": lp_y})


class HawkesCountModel(BaseModelSpec):
    name = "hawkes_count"

    def __init__(self, config: Mapping[str, Any]):
        self.t = int(config.get("time_steps", 80))
        self.kernel = torch.tensor(config.get("kernel", [0.6, 0.3, 0.1]), dtype=torch.float32)
        self.mu_bounds = tuple(config.get("mu_bounds", [0.5, 8.0]))
        self.alpha_bounds = tuple(config.get("alpha_bounds", [0.0, 0.8]))
        self.theta_dim = 2
        self.obs_dim = self.t

    def sample_theta(self, n: int, device: torch.device | str = "cpu") -> torch.Tensor:
        low = torch.tensor([self.mu_bounds[0], self.alpha_bounds[0]], device=device)
        high = torch.tensor([self.mu_bounds[1], self.alpha_bounds[1]], device=device)
        return low + (high - low) * torch.rand(n, 2, device=device)

    def simulate(self, theta: torch.Tensor, seed: int | None = None) -> SimBatch:
        set_seed(seed)
        n = theta.shape[0]
        y = torch.zeros(n, self.t, device=theta.device)
        rates = torch.zeros_like(y)
        k = self.kernel.to(theta.device)
        for t in range(self.t):
            excitation = torch.zeros(n, device=theta.device)
            for j, weight in enumerate(k):
                s = t - j - 1
                if s >= 0:
                    excitation += weight * y[:, s]
            rate = (theta[:, 0] + theta[:, 1] * excitation).clamp_min(1e-6).clamp_max(1e6)
            rates[:, t] = rate
            y[:, t] = torch.poisson(rate)
        return SimBatch(theta=theta.detach().cpu(), obs=y.detach().cpu(), latents={"lambda": rates.detach().cpu()}, metadata={"model": self.name})

    def build_variational_family(self, config: Mapping[str, Any]):
        return AutoregressiveGaussianVI(self.theta_dim, latent_dim=1, hidden_dim=int(config.get("hidden_dim", 64)))

    def log_prob_relaxed(self, latents: TensorDict, obs: torch.Tensor, theta: torch.Tensor) -> LogProbParts:
        # Hawkes observations are fully observed; SVI latent is a harmless rate correction diagnostic.
        z = latents["z"].squeeze(-1)
        rate = z.exp()
        lp_y = poisson_log_prob_continuous(obs.unsqueeze(0), rate).sum(-1)
        lp_z = normal_log_prob(z, torch.log1p(obs).unsqueeze(0), torch.ones_like(z)).sum(-1)
        return LogProbParts(total=lp_y + lp_z, parts={"log_p_z": lp_z, "log_p_y": lp_y})

    def posterior_predictive(self, latents: TensorDict, theta: torch.Tensor, n_samples: int = 1) -> torch.Tensor:
        return latents["z"].squeeze(-1).exp()

    def summarize_latents(self, latents: TensorDict) -> TensorDict:
        out = dict(latents)
        if "z" in out:
            out["z"] = out["z"].squeeze(-1)
        return out
