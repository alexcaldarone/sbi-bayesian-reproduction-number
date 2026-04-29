from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np
import torch

from svisbi.models.base import BaseModelSpec, LogProbParts, SimBatch, TensorDict
from svisbi.models.utils import (
    gamma_delay_weights,
    gamma_infectivity_weights,
    lagged_sum,
    normal_log_prob,
    poisson_log_prob_continuous,
    set_seed,
)
from svisbi.vi.families import EpidemicRelaxedVI


class EpidemicRelaxedMultinomialModel(BaseModelSpec):
    name = "epidemic_relaxed_multinomial"

    def __init__(self, config: Mapping[str, Any]):
        self.t = int(config.get("time_steps", 60))
        self.kw = int(config.get("kw", 12))
        self.km = int(config.get("km", 28))
        self.p_detect = float(config.get("p_detect", 0.9))
        self.i_init_mean = float(config.get("i_init_mean", 30.0))
        self.r0_bounds = tuple(config.get("r0_bounds", [0.6, 1.6]))
        self.tau_bounds = tuple(config.get("tau_bounds", [0.005, 0.04]))
        self.r_bounds = tuple(config.get("r_bounds", [0.1, 4.0]))
        self.sigma0 = float(config.get("sigma0", 0.15))
        self.theta_dim = 2
        self.obs_dim = self.t
        self.w = gamma_infectivity_weights(self.kw)
        self.m = gamma_delay_weights(self.km) * self.p_detect
        self.never_prob = max(1e-6, 1.0 - float(self.m.sum()))

    def sample_theta(self, n: int, device: torch.device | str = "cpu") -> torch.Tensor:
        low = torch.tensor([self.r0_bounds[0], self.tau_bounds[0]], device=device)
        high = torch.tensor([self.r0_bounds[1], self.tau_bounds[1]], device=device)
        return low + (high - low) * torch.rand(n, 2, device=device)

    def simulate(self, theta: torch.Tensor, seed: int | None = None) -> SimBatch:
        set_seed(seed)
        theta_cpu = theta.detach().cpu()
        n = theta_cpu.shape[0]
        obs = torch.zeros(n, self.t)
        infections = torch.zeros(n, self.t)
        rates = torch.zeros(n, self.t)
        r_paths = torch.zeros(n, self.t)
        allocations = torch.zeros(n, self.t, self.km)
        w_np = self.w.numpy()
        m_probs = np.append(self.m.numpy(), self.never_prob)
        m_probs = m_probs / m_probs.sum()
        for i in range(n):
            r0, tau = theta_cpu[i].tolist()
            log_r = np.zeros(self.t)
            log_r[0] = math.log(r0)
            for tt in range(1, self.t):
                log_r[tt] = log_r[tt - 1] + np.random.normal(0.0, tau)
            r = np.clip(np.exp(log_r), self.r_bounds[0], self.r_bounds[1])
            hist = np.concatenate([np.random.poisson(self.i_init_mean, self.kw), np.zeros(self.t)])
            lam = np.zeros(self.t)
            for tt in range(self.t):
                past = hist[tt : tt + self.kw][::-1]
                lam[tt] = max(1e-8, min(float(r[tt] * np.dot(w_np, past)), 1e7))
                hist[self.kw + tt] = np.random.poisson(lam[tt])
            i_path = hist[self.kw :]
            d = np.zeros(self.t)
            a = np.zeros((self.t, self.km))
            for s in range(self.t):
                if i_path[s] <= 0:
                    continue
                draws = np.random.multinomial(int(i_path[s]), m_probs)
                for k in range(self.km):
                    tt = s + k + 1
                    a[s, k] = draws[k]
                    if tt < self.t:
                        d[tt] += draws[k]
            obs[i] = torch.tensor(d, dtype=torch.float32)
            infections[i] = torch.tensor(i_path, dtype=torch.float32)
            rates[i] = torch.tensor(lam, dtype=torch.float32)
            r_paths[i] = torch.tensor(r, dtype=torch.float32)
            allocations[i] = torch.tensor(a, dtype=torch.float32)
        return SimBatch(
            theta=theta_cpu.float(),
            obs=obs.float(),
            latents={"I": infections, "R": r_paths, "L": r_paths.clamp_min(1e-8).log(), "lambda": rates, "A": allocations},
            metadata={"model": self.name, "time_steps": self.t, "kw": self.kw, "km": self.km},
        )

    def build_variational_family(self, config: Mapping[str, Any]):
        return EpidemicRelaxedVI(
            theta_dim=self.theta_dim,
            time_steps=self.t,
            km=self.km,
            hidden_dim=int(config.get("hidden_dim", 64)),
        )

    def log_prob_relaxed(self, latents: TensorDict, obs: torch.Tensor, theta: torch.Tensor) -> LogProbParts:
        l_path = latents["L"]
        i_path = latents["I"]
        a_path = latents["A"]
        s, b, t = i_path.shape
        theta_s = theta.unsqueeze(0).expand(s, -1, -1)
        r0 = theta_s[..., 0]
        tau = theta_s[..., 1].clamp_min(1e-4)
        lp_l0 = normal_log_prob(l_path[..., 0], r0.log(), torch.full_like(r0, self.sigma0))
        lp_l_steps = normal_log_prob(l_path[..., 1:], l_path[..., :-1], tau.unsqueeze(-1)).sum(-1)
        lp_l = lp_l0 + lp_l_steps

        w = self.w.to(i_path.device)
        initial = torch.full((s * b, self.kw), self.i_init_mean, device=i_path.device)
        i_flat = i_path.reshape(s * b, t)
        hist = torch.cat([initial, i_flat], dim=-1)
        windows = hist.unfold(-1, self.kw, 1)[:, :t]
        infectious = (windows.flip(-1) * w.view(1, 1, self.kw)).sum(-1).reshape(s, b, t)
        lam = l_path.exp() * infectious.clamp_min(1e-6)
        lp_i = poisson_log_prob_continuous(i_path, lam).sum(-1)

        m = self.m.to(i_path.device).view(1, 1, 1, self.km).clamp_min(1e-12)
        b_detected = a_path.sum(-1)
        undetected = (i_path - b_detected).clamp_min(1e-6)
        row_prob = self.m.sum().to(i_path.device)
        never = torch.as_tensor(self.never_prob, dtype=i_path.dtype, device=i_path.device).clamp_min(1e-12)
        lp_a = (
            torch.lgamma(i_path + 1.0)
            - torch.lgamma(undetected + 1.0)
            + undetected * torch.log(never)
            + (a_path * torch.log(m)).sum(-1)
            - torch.lgamma(a_path + 1.0).sum(-1)
        ).sum(-1)
        total = lp_l + lp_i + lp_a
        return LogProbParts(total=total, parts={"log_p_L": lp_l, "log_p_I": lp_i, "log_p_A": lp_a})

    def posterior_predictive(self, latents: TensorDict, theta: torch.Tensor, n_samples: int = 1) -> torch.Tensor:
        a = latents["A"]
        s, b, t, km = a.shape
        pred = torch.zeros(s, b, t, device=a.device)
        for tt in range(t):
            for k in range(km):
                det_t = tt + k + 1
                if det_t < t:
                    pred[:, :, det_t] += a[:, :, tt, k]
        return pred


