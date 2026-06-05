"""Phase 2 Variant B: autoregressive recurrent Gaussian flow on L | D.

p(L | D) = prod_t N(L_t | mu_t(L_<t, h_t), sigma_t^2)
where (mu_t, log_sigma_t) come from a GRU consuming (L_{t-1}, h_t) and h_t are
per-timestep BiLSTM features. A learned Kalman-filter-like factorisation aligned
with the random-walk prior.
"""

import math

import torch
import torch.nn as nn

from ...simulator.constants import N_DYN
from .epidemic_embedding_per_step import EpidemicEmbeddingPerStep


class AutoRegressiveLFlow(nn.Module):
    def __init__(self, lstm_hidden: int = 128, gru_hidden: int = 128):
        super().__init__()
        self.embedding = EpidemicEmbeddingPerStep(lstm_hidden=lstm_hidden)
        f = self.embedding.feature_dim
        self.gru = nn.GRU(input_size=1 + f, hidden_size=gru_hidden, batch_first=True)
        self.head = nn.Linear(gru_hidden, 2)
        self._n_dyn = N_DYN
        self._log2pi = math.log(2 * math.pi)

    def _params_given_L(self, L: torch.Tensor, h: torch.Tensor):
        batch = L.shape[0]
        L_prev = torch.cat([torch.zeros(batch, 1, device=L.device), L[:, :-1]], dim=1)
        gru_input = torch.cat([L_prev.unsqueeze(-1), h], dim=-1)
        gru_out, _ = self.gru(gru_input)
        params = self.head(gru_out)
        mu = params[..., 0]
        log_sigma = params[..., 1].clamp(min=-5.0, max=2.0)
        return mu, log_sigma

    def log_prob(self, L: torch.Tensor, D: torch.Tensor) -> torch.Tensor:
        h = self.embedding(D)
        mu, log_sigma = self._params_given_L(L, h)
        var = (2 * log_sigma).exp()
        per_t = -0.5 * (((L - mu) ** 2) / var + 2 * log_sigma + self._log2pi)
        return per_t.sum(dim=-1)

    @torch.no_grad()
    def sample(self, n: int, D: torch.Tensor) -> torch.Tensor:
        if D.dim() == 1:
            D = D.unsqueeze(0)
        h = self.embedding(D)
        h_exp = h.expand(n, -1, -1)
        L = torch.zeros(n, self._n_dyn, device=D.device)
        hidden = None
        L_prev = torch.zeros(n, 1, device=D.device)
        for t in range(self._n_dyn):
            gru_in = torch.cat([L_prev.unsqueeze(1), h_exp[:, t:t + 1, :]], dim=-1)
            gru_out, hidden = self.gru(gru_in, hidden)
            params = self.head(gru_out.squeeze(1))
            mu = params[:, 0]
            log_sigma = params[:, 1].clamp(min=-5.0, max=2.0)
            sigma = log_sigma.exp()
            L_t = mu + sigma * torch.randn(n, device=D.device)
            L[:, t] = L_t
            L_prev = L_t.unsqueeze(-1)
        return L
