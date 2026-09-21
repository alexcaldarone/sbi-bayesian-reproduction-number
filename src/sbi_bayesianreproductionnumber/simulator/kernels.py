"""Infectivity profile w and detection delay m (paper main.tex 658-662)."""

import numpy as np
import torch
from scipy.integrate import quad
from scipy.stats import gamma as gamma_dist

from .constants import K_m as _K_m_DEFAULT
from .constants import K_w as _K_w_DEFAULT


def get_infectivity_profile(K_w: int = _K_w_DEFAULT) -> torch.Tensor:
    """Discretized Gamma(mean=4.8, sd=2.3), truncated to 1..K_w, renormalized."""
    shape = (4.8 / 2.3) ** 2
    scale = (2.3 ** 2) / 4.8
    F = gamma_dist(a=shape, scale=scale)
    w_arr = np.zeros(K_w)
    for k in range(K_w):
        if k == 0:
            w_arr[k] = F.cdf(1.5)
        else:
            w_arr[k] = F.cdf(k + 1.5) - F.cdf(k + 0.5)
    w_arr = w_arr / w_arr.sum()
    return torch.tensor(w_arr, dtype=torch.float32)


def get_delay_distribution(K_m: int = _K_m_DEFAULT) -> torch.Tensor:
    """Convolution of Gammas (5.3, 3.2) and (5.5, 3.8), discretized k=1..K_m, renormalized.

    Paper sets m_+ = 0 (Swiss application convention) → renormalize so sum = 1.
    """
    shape1 = (5.3 / 3.2) ** 2
    scale1 = (3.2 ** 2) / 5.3
    shape2 = (5.5 / 3.8) ** 2
    scale2 = (3.8 ** 2) / 5.5
    f1 = gamma_dist(a=shape1, scale=scale1)
    f2 = gamma_dist(a=shape2, scale=scale2)

    def conv_cdf(x):
        if x <= 0:
            return 0.0
        result, _ = quad(lambda y: f2.cdf(x - y) * f1.pdf(y), 0, x)
        return result

    m_arr = np.zeros(K_m)
    G_prev = conv_cdf(0.5)
    for k in range(K_m):
        G_curr = conv_cdf(k + 1.5)
        m_arr[k] = max(G_curr - G_prev, 0.0)
        G_prev = G_curr
    m_arr = m_arr / m_arr.sum()
    return torch.tensor(m_arr, dtype=torch.float32)


def get_delay_probabilities(K_m: int = _K_m_DEFAULT) -> np.ndarray:
    """Return float64 multinomial probabilities with an exact final remainder."""

    probabilities = np.asarray(get_delay_distribution(K_m), dtype=np.float64)
    probabilities /= probabilities.sum(dtype=np.float64)
    probabilities[-1] = 1.0 - probabilities[:-1].sum(dtype=np.float64)
    return probabilities
