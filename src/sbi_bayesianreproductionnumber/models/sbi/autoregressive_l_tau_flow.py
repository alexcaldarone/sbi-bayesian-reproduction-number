"""Phase 3 Variant B: joint (L, tau) autoregressive flow.

- tau head: small MLP on the time-mean of the BiLSTM features -> N(mu_tau, sigma_tau^2)
- L head:   autoregressive Gaussian (same as Phase-2 Variant B), additionally
            conditioned on the sampled tau via concatenation into the GRU input.
Sampling order: tau first, then L_t for t in 1..n_dyn.
"""

import math

import torch
import torch.nn as nn

from ...simulator.constants import N_DYN
from .epidemic_embedding_per_step import EpidemicEmbeddingPerStep


class AutoRegressiveLTauFlow(nn.Module):
    def __init__(self, lstm_hidden: int = 128, gru_hidden: int = 128):
        super().__init__()
        self.embedding = EpidemicEmbeddingPerStep(lstm_hidden=lstm_hidden)
        f = self.embedding.feature_dim
        self.global_proj = nn.Sequential(
            nn.Linear(f, 128), nn.ReLU(), nn.Linear(128, 64), nn.ReLU(),
        )
        self.tau_head = nn.Linear(64, 2)
        self.gru = nn.GRU(input_size=2 + f, hidden_size=gru_hidden, batch_first=True)
        self.L_head = nn.Linear(gru_hidden, 2)
        self._n_dyn = N_DYN
        self._log2pi = math.log(2 * math.pi)

    def _global_summary(self, h_seq: torch.Tensor) -> torch.Tensor:
        return self.global_proj(h_seq.mean(dim=1))

    def log_prob(self, joint_theta: torch.Tensor, D: torch.Tensor) -> torch.Tensor:
        L = joint_theta[:, :self._n_dyn]
        tau = joint_theta[:, self._n_dyn]
        h = self.embedding(D)
        g = self._global_summary(h)
        p_tau = self.tau_head(g)
        mu_tau = p_tau[:, 0]
        log_sigma_tau = p_tau[:, 1].clamp(min=-5.0, max=2.0)
        var_tau = (2 * log_sigma_tau).exp()
        lp_tau = -0.5 * (((tau - mu_tau) ** 2) / var_tau + 2 * log_sigma_tau + self._log2pi)

        batch = L.shape[0]
        L_prev = torch.cat([torch.zeros(batch, 1, device=L.device), L[:, :-1]], dim=1).unsqueeze(-1)
        tau_in = tau.unsqueeze(-1).expand(-1, self._n_dyn).unsqueeze(-1)
        gru_input = torch.cat([L_prev, tau_in, h], dim=-1)
        gru_out, _ = self.gru(gru_input)
        params = self.L_head(gru_out)
        mu_L = params[..., 0]
        log_sigma_L = params[..., 1].clamp(min=-5.0, max=2.0)
        var_L = (2 * log_sigma_L).exp()
        per_t = -0.5 * (((L - mu_L) ** 2) / var_L + 2 * log_sigma_L + self._log2pi)
        return per_t.sum(dim=-1) + lp_tau

    @torch.no_grad()
    def sample(self, n: int, D: torch.Tensor) -> torch.Tensor:
        if D.dim() == 1:
            D = D.unsqueeze(0)
        h = self.embedding(D)
        g = self._global_summary(h)
        p_tau = self.tau_head(g)
        mu_tau = p_tau[:, 0]
        log_sigma_tau = p_tau[:, 1].clamp(min=-5.0, max=2.0)
        sigma_tau = log_sigma_tau.exp()
        tau_samples = mu_tau + sigma_tau * torch.randn(1, device=D.device)
        h_exp = h.expand(n, -1, -1)
        tau_samples = tau_samples.expand(n).clone()
        L = torch.zeros(n, self._n_dyn, device=D.device)
        L_prev = torch.zeros(n, 1, device=D.device)
        hidden = None
        for t in range(self._n_dyn):
            gru_in = torch.cat([
                L_prev.unsqueeze(1),
                tau_samples.unsqueeze(-1).unsqueeze(-1).expand(-1, 1, 1),
                h_exp[:, t:t + 1, :],
            ], dim=-1)
            gru_out, hidden = self.gru(gru_in, hidden)
            params = self.L_head(gru_out.squeeze(1))
            mu = params[:, 0]
            log_sigma = params[:, 1].clamp(min=-5.0, max=2.0)
            L_t = mu + log_sigma.exp() * torch.randn(n, device=D.device)
            L[:, t] = L_t
            L_prev = L_t.unsqueeze(-1)
        return torch.cat([L, tau_samples.unsqueeze(-1)], dim=-1)
