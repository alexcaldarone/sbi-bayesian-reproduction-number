from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable

import torch


@dataclass
class SVITrainResult:
    history: list[Dict[str, float]]


def train_svi_model(
    model,
    vi,
    theta: torch.Tensor,
    obs: torch.Tensor,
    epochs: int,
    batch_size: int,
    lr: float,
    n_particles: int = 1,
    grad_clip: float = 5.0,
) -> SVITrainResult:
    opt = torch.optim.Adam(vi.parameters(), lr=lr)
    n = theta.shape[0]
    history: list[Dict[str, float]] = []
    for _ in range(epochs):
        perm = torch.randperm(n, device=theta.device)
        sums: Dict[str, float] = {}
        count = 0
        for start in range(0, n, batch_size):
            idx = perm[start : start + batch_size]
            latents, log_q = vi.sample_latents(obs[idx], theta[idx], n_particles)
            parts = model.log_prob_relaxed(latents, obs[idx], theta[idx])
            elbo = (parts.total - log_q).mean()
            loss = -elbo
            loss.backward()
            torch.nn.utils.clip_grad_norm_(vi.parameters(), grad_clip)
            opt.step()
            opt.zero_grad(set_to_none=True)
            bsz = idx.numel()
            count += bsz
            sums["elbo"] = sums.get("elbo", 0.0) + float(elbo.detach().cpu()) * bsz
            sums["log_q"] = sums.get("log_q", 0.0) + float(log_q.mean().detach().cpu()) * bsz
            for name, value in parts.parts.items():
                sums[name] = sums.get(name, 0.0) + float(value.mean().detach().cpu()) * bsz
        history.append({k: v / max(count, 1) for k, v in sums.items()})
    return SVITrainResult(history=history)

