"""Joint autoregressive Gaussian flow on (L, log I) | D — W1 (infection-curve target).

Extends `AutoRegressiveLFlow` to jointly recover the latent log-R path L *and* the latent
infection trajectory I (modelled on y = log1p(I); counts are large/over-dispersed). The
per-step factorisation respects the generative causality I_t | R_t = exp(L_t):

    p(L_t, I_t | L_<t, I_<t, D)
        = N(L_t | mu^L_t, sigma^L_t) * N(y_t | mu^I_t(L_t), sigma^I_t),  y_t = log1p(I_t)

A GRU consumes (L_{t-1}, y_{t-1}, h_t); the L-head reads the GRU state, and the I-head
additionally conditions on the current L_t (within-step coupling — the hook for the
renewal-consistency extension, novelty N1). h_t are per-timestep BiLSTM features from
`EpidemicEmbeddingPerStep`.
"""

import math

import torch
import torch.nn as nn

from ...simulator.constants import N_DYN
from .epidemic_embedding_per_step import EpidemicEmbeddingPerStep


class AutoRegressiveLIFlow(nn.Module):
    def __init__(self, lstm_hidden: int = 128, gru_hidden: int = 128):
        super().__init__()
        self.embedding = EpidemicEmbeddingPerStep(lstm_hidden=lstm_hidden)
        f = self.embedding.feature_dim
        self.gru = nn.GRU(input_size=2 + f, hidden_size=gru_hidden, batch_first=True)
        self.l_head = nn.Linear(gru_hidden, 2)
        self.i_head = nn.Linear(gru_hidden + 1, 2)  # + current L_t
        self._n_dyn = N_DYN
        self._log2pi = math.log(2 * math.pi)

    def _gaussian_logprob(self, x: torch.Tensor, mu: torch.Tensor,
                          log_sigma: torch.Tensor) -> torch.Tensor:
        var = (2 * log_sigma).exp()
        return -0.5 * (((x - mu) ** 2) / var + 2 * log_sigma + self._log2pi)

    def log_prob(self, L: torch.Tensor, I: torch.Tensor, D: torch.Tensor) -> torch.Tensor:
        """Teacher-forced joint NLL over (L, y=log1p(I)). Returns (batch,)."""
        h = self.embedding(D)                                       # (B, N_DYN, f)
        batch = L.shape[0]
        y = torch.log1p(I.clamp(min=0.0))
        zeros = torch.zeros(batch, 1, device=L.device)
        L_prev = torch.cat([zeros, L[:, :-1]], dim=1)
        y_prev = torch.cat([zeros, y[:, :-1]], dim=1)
        gru_input = torch.cat([L_prev.unsqueeze(-1), y_prev.unsqueeze(-1), h], dim=-1)
        gru_out, _ = self.gru(gru_input)                            # (B, N_DYN, gru_hidden)

        l_params = self.l_head(gru_out)
        mu_L = l_params[..., 0]
        log_sigma_L = l_params[..., 1].clamp(min=-5.0, max=2.0)

        i_in = torch.cat([gru_out, L.unsqueeze(-1)], dim=-1)        # condition I_t on L_t
        i_params = self.i_head(i_in)
        mu_y = i_params[..., 0]
        log_sigma_y = i_params[..., 1].clamp(min=-5.0, max=2.0)

        lp_L = self._gaussian_logprob(L, mu_L, log_sigma_L)
        lp_y = self._gaussian_logprob(y, mu_y, log_sigma_y)
        return (lp_L + lp_y).sum(dim=-1)

    @torch.no_grad()
    def sample(self, n: int, D: torch.Tensor):
        """Autoregressive joint sampling. Returns (L (n, N_DYN), I (n, N_DYN))."""
        if D.dim() == 1:
            D = D.unsqueeze(0)
        h = self.embedding(D)
        h_exp = h.expand(n, -1, -1)
        L = torch.zeros(n, self._n_dyn, device=D.device)
        I = torch.zeros(n, self._n_dyn, device=D.device)
        hidden = None
        L_prev = torch.zeros(n, 1, device=D.device)
        y_prev = torch.zeros(n, 1, device=D.device)
        for t in range(self._n_dyn):
            gru_in = torch.cat(
                [L_prev.unsqueeze(1), y_prev.unsqueeze(1), h_exp[:, t:t + 1, :]], dim=-1)
            gru_out, hidden = self.gru(gru_in, hidden)
            gru_out = gru_out.squeeze(1)                            # (n, gru_hidden)

            l_params = self.l_head(gru_out)
            mu_L = l_params[:, 0]
            log_sigma_L = l_params[:, 1].clamp(min=-5.0, max=2.0)
            L_t = mu_L + log_sigma_L.exp() * torch.randn(n, device=D.device)

            i_in = torch.cat([gru_out, L_t.unsqueeze(-1)], dim=-1)
            i_params = self.i_head(i_in)
            mu_y = i_params[:, 0]
            log_sigma_y = i_params[:, 1].clamp(min=-5.0, max=2.0)
            y_t = mu_y + log_sigma_y.exp() * torch.randn(n, device=D.device)
            I_t = torch.expm1(y_t).clamp(min=0.0)

            L[:, t] = L_t
            I[:, t] = I_t
            L_prev = L_t.unsqueeze(-1)
            y_prev = y_t.unsqueeze(-1)
        return L, I
