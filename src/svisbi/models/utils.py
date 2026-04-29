from __future__ import annotations

import math
from typing import Tuple

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import gamma as scipy_gamma


def poisson_log_prob_continuous(x: torch.Tensor, rate: torch.Tensor) -> torch.Tensor:
    rate = rate.clamp_min(1e-8)
    x = x.clamp_min(0.0)
    return x * torch.log(rate) - rate - torch.lgamma(x + 1.0)


def normal_log_prob(x: torch.Tensor, mean: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    scale = scale.clamp_min(1e-6)
    return -0.5 * (((x - mean) / scale) ** 2) - torch.log(scale) - 0.5 * math.log(2.0 * math.pi)


def gamma_infectivity_weights(kw: int, mu: float = 4.8, sd: float = 2.3) -> torch.Tensor:
    rate = mu / sd**2
    shape = mu * rate
    edges = np.arange(2, kw + 2) - 0.5
    cdf = scipy_gamma.cdf(edges, a=shape, scale=1 / rate)
    cdf = np.concatenate([[0.0], cdf])
    weights = np.diff(cdf) / cdf[-1]
    return torch.tensor(weights, dtype=torch.float32)


def gamma_delay_weights(
    km: int,
    p1: Tuple[float, float] = (5.3, 3.2),
    p2: Tuple[float, float] = (5.5, 3.8),
) -> torch.Tensor:
    def params(mean: float, sd: float) -> Tuple[float, float]:
        return (mean / sd) ** 2, mean / sd**2

    sh1, r1 = params(*p1)
    sh2, r2 = params(*p2)
    vals = np.zeros(km)
    for i, k in enumerate(range(1, km + 1)):
        xs = np.linspace(max(0.01, k - 0.5), k + 0.5, 20)
        integrand = np.zeros_like(xs)
        for j, x in enumerate(xs):
            ys = np.linspace(0.01, x - 0.01, 50)
            integrand[j] = np.trapezoid(
                scipy_gamma.pdf(ys, a=sh1, scale=1 / r1)
                * scipy_gamma.pdf(x - ys, a=sh2, scale=1 / r2),
                ys,
            )
        vals[i] = np.trapezoid(integrand, xs)
    vals = vals / vals.sum()
    return torch.tensor(vals, dtype=torch.float32)


def lagged_sum(x: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    """Compute sum_k weights[k] * x[t-k-1] with zero padding on the left."""
    if x.ndim == 1:
        x = x.unsqueeze(0)
        squeeze = True
    else:
        squeeze = False
    b, t = x.shape
    k = weights.numel()
    padded = F.pad(x, (k, 0))
    windows = padded.unfold(-1, k, 1)[:, :t]
    out = (windows.flip(-1) * weights.view(1, 1, k).to(x.device)).sum(-1)
    return out.squeeze(0) if squeeze else out


def set_seed(seed: int | None) -> None:
    if seed is None:
        return
    torch.manual_seed(seed)
    np.random.seed(seed)

