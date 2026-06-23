"""Factorized joint (L, τ²) autoregressive flow.

Factorization ``p(L, τ² | D) = p(τ² | D) · prod_t N(L_t | mu_t(L_<t, s, h_t), sigma_t^2)``:

- τ² head: a small MLP on the time-mean of the BiLSTM features emits a Gaussian over
  ``s = log τ²`` (the unconstrained representation). Modelling log-variance guarantees
  τ² = exp(s) > 0; ``log_prob`` adds the change-of-variables term ``-log τ²``.
- L head: an autoregressive Gaussian, additionally conditioned on ``s`` via concatenation
  into the GRU input.

Sampling order: τ² first, then L_t for t in 1..n_dyn.
"""

import torch
import torch.nn as nn

from .autoregressive_flow import AutoRegressiveFlow


class LTauFlow(AutoRegressiveFlow):
    def __init__(self, lstm_hidden: int = 128, gru_hidden: int = 128):
        super().__init__(lstm_hidden=lstm_hidden)
        f = self.feature_dim
        self.global_proj = nn.Sequential(
            nn.Linear(f, 128), nn.ReLU(), nn.Linear(128, 64), nn.ReLU(),
        )
        self.tau_head = nn.Linear(64, 2)
        self.gru = nn.GRU(input_size=2 + f, hidden_size=gru_hidden, batch_first=True)
        self.L_head = nn.Linear(gru_hidden, 2)

    def _global_summary(self, h_seq: torch.Tensor) -> torch.Tensor:
        return self.global_proj(h_seq.mean(dim=1))

    def log_prob(self, joint_theta: torch.Tensor, D: torch.Tensor) -> torch.Tensor:
        """Teacher-forced joint NLL over (L, τ²). joint_theta: (B, N_DYN + 1), last col τ²."""
        L = joint_theta[:, :self._n_dyn]
        tau2 = joint_theta[:, self._n_dyn].clamp(min=1e-12)
        s = tau2.log()
        h = self.embedding(D)

        g = self._global_summary(h)
        p_tau = self.tau_head(g)
        mu_s = p_tau[:, 0]
        log_sigma_s = self._clamp_log_sigma(p_tau[:, 1])
        # log p(τ²) = log p(s) - log τ²  (change of variables for s = log τ²).
        lp_tau2 = self._gaussian_logprob(s, mu_s, log_sigma_s) - s

        batch = L.shape[0]
        L_prev = torch.cat([torch.zeros(batch, 1, device=L.device), L[:, :-1]], dim=1)
        s_in = s.unsqueeze(-1).expand(-1, self._n_dyn).unsqueeze(-1)
        gru_input = torch.cat([L_prev.unsqueeze(-1), s_in, h], dim=-1)
        gru_out, _ = self.gru(gru_input)
        params = self.L_head(gru_out)
        mu_L = params[..., 0]
        log_sigma_L = self._clamp_log_sigma(params[..., 1])
        per_t = self._gaussian_logprob(L, mu_L, log_sigma_L)
        return per_t.sum(dim=-1) + lp_tau2

    @torch.no_grad()
    def sample(self, n: int, D: torch.Tensor) -> torch.Tensor:
        """Autoregressive joint sampling. Returns (n, N_DYN + 1) with last col τ² > 0."""
        if D.dim() == 1:
            D = D.unsqueeze(0)
        h = self.embedding(D)
        g = self._global_summary(h)
        p_tau = self.tau_head(g)
        mu_s = p_tau[:, 0]
        sigma_s = self._clamp_log_sigma(p_tau[:, 1]).exp()
        s_samples = (mu_s + sigma_s * torch.randn(n, device=D.device)).reshape(n)
        tau2_samples = s_samples.exp()

        h_exp = h.expand(n, -1, -1)
        L = torch.zeros(n, self._n_dyn, device=D.device)
        L_prev = torch.zeros(n, 1, device=D.device)
        s_col = s_samples.unsqueeze(-1)
        hidden = None
        for t in range(self._n_dyn):
            gru_in = torch.cat([
                L_prev.unsqueeze(1),
                s_col.unsqueeze(1),
                h_exp[:, t:t + 1, :],
            ], dim=-1)
            gru_out, hidden = self.gru(gru_in, hidden)
            params = self.L_head(gru_out.squeeze(1))
            mu = params[:, 0]
            log_sigma = self._clamp_log_sigma(params[:, 1])
            L_t = mu + log_sigma.exp() * torch.randn(n, device=D.device)
            L[:, t] = L_t
            L_prev = L_t.unsqueeze(-1)
        return torch.cat([L, tau2_samples.unsqueeze(-1)], dim=-1)
