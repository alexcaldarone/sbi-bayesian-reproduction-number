"""Renewal epidemic simulator with a choice of latent process.

Implements (model-I), (model-A), (p-D-A), (prior-I); NegBin extension per (model-I-ext).
Timeline matches paper: I over [1-K_m-K_w .. T-1], L over [1-K_m .. T-1], D over [1 .. T].

NumPy backend: `numpy.random.multinomial` is ~20,000x faster than
`torch.distributions.Multinomial` at the I_t magnitudes our prior produces.
"""

import numpy as np
import torch

from .constants import K_m as _K_m_DEFAULT
from .constants import K_w as _K_w_DEFAULT
from .constants import LAM_NUMERIC_CAP, T as _T_DEFAULT
from .kernels import get_delay_distribution, get_delay_probabilities, get_infectivity_profile
from .latent_process import sample_log_R_path

# Compute kernels once at import time at the paper's defaults.
w = get_infectivity_profile(_K_w_DEFAULT)
m = get_delay_distribution(_K_m_DEFAULT)

# Cached NumPy versions for the hot loop.
_w_np = w.numpy()


_delay_probs_np = get_delay_probabilities(_K_m_DEFAULT)


def simulate_epidemic_np(theta, lam0_seed, T=_T_DEFAULT, K_w=_K_w_DEFAULT, K_m=_K_m_DEFAULT,
                         observation="poisson", gamma=None, rng=None,
                         latent="rw", latent_params=None, archive_draw_order=False):
    """Simulate the reproduction number, infections and detections as NumPy arrays.

    theta:        array-like of shape (2,) - [tau, log_R0]
                  log_R0 = L_{1-K_m} — initial log reproduction number.
                  Only used when latent == "rw".
    lam0_seed:    Initial infection intensity. Low values increase extinction risk.
    observation:  "poisson" | "negbin"
    gamma:        required if observation == "negbin"
    rng:          optional np.random.Generator (default: global np.random)
    latent:       "rw" (function default, random walk) | "ou" (paper baseline, AR(1)).
    latent_params: dict of params for the latent process when latent != "rw"
                  (e.g. {"phi":..., "sigma":..., "mu":...}); see simulator/latent_process.py.
    """
    if rng is None:
        rng = np.random
    n_dyn = T + K_m - 1
    w_np = _w_np if K_w == _K_w_DEFAULT else get_infectivity_profile(K_w).numpy()
    if K_m == _K_m_DEFAULT:
        delay_probs = _delay_probs_np
    else:
        delay_probs = get_delay_probabilities(K_m)

    if archive_draw_order:
        # The original held-out sets included a zero-probability final bin.
        # Removing it changes NumPy's RNG stream even with identical probabilities.
        if K_m != _K_m_DEFAULT:
            raise ValueError("the archived draw order is defined for K_m=28")
        delay_probs = np.r_[m.numpy().astype(np.float64), 0.0]
        delay_probs /= delay_probs.sum()

    I = np.zeros(K_w + n_dyn)
    D = np.zeros(T)

    # Seed: I_{1-K_m-K_w..-K_m} ~ Poisson(lam0_seed)
    I[:K_w] = rng.poisson(lam0_seed, K_w)

    # Latent log-R path. "rw" (theta=[tau, log_R0]) reproduces the original random walk
    # bit-for-bit; stationary priors ("ou", ...) are driven by latent_params.
    if latent == "rw":
        L = sample_log_R_path(n_dyn, process="rw", rng=rng,
                              tau=float(theta[0]), log_R0=float(theta[1]))
    else:
        L = sample_log_R_path(n_dyn, process=latent, rng=rng, **(latent_params or {}))
    R_e = np.exp(L)

    for i in range(n_dyn):
        lam = R_e[i] * float(np.dot(w_np, I[i:i + K_w][::-1]))
        lam = min(max(lam, 0.0), LAM_NUMERIC_CAP)
        if observation == "poisson":
            I[K_w + i] = rng.poisson(lam)
        elif observation == "negbin":
            if gamma is None:
                raise ValueError("gamma required for observation='negbin'")
            if lam > 0:
                mu = rng.gamma(gamma, lam / gamma)
            else:
                mu = 0.0
            I[K_w + i] = rng.poisson(min(mu, LAM_NUMERIC_CAP))
        else:
            raise ValueError(observation)

    for i in range(n_dyn):
        n_inf = int(I[K_w + i])
        if n_inf == 0:
            continue
        counts = rng.multinomial(n_inf, delay_probs)
        for k in range(K_m):
            t_zero = i + 1 - K_m + k
            if 0 <= t_zero < T:
                D[t_zero] += counts[k]

    return R_e, I, D


def simulate_epidemic_given_L_np(
    L, lam0_seed, *, T=_T_DEFAULT, K_w=_K_w_DEFAULT, K_m=_K_m_DEFAULT,
    observation="poisson", gamma=None, rng=None,
):
    """Simulate infections and detections conditional on a supplied log-R path."""
    if rng is None:
        rng = np.random
    L = np.asarray(L, dtype=float)
    n_dyn = T + K_m - 1
    if L.shape != (n_dyn,):
        raise ValueError(f"L must have shape ({n_dyn},), got {L.shape}")
    if observation == "negbin" and (gamma is None or gamma <= 0):
        raise ValueError("positive gamma required for observation='negbin'")
    w_np = get_infectivity_profile(K_w).numpy()
    delay_probs = get_delay_probabilities(K_m)
    I = np.zeros(K_w + n_dyn)
    D = np.zeros(T)
    I[:K_w] = rng.poisson(lam0_seed, K_w)
    R_e = np.exp(L)
    for i in range(n_dyn):
        lam = min(max(R_e[i] * float(np.dot(w_np, I[i:i + K_w][::-1])), 0.0),
                  LAM_NUMERIC_CAP)
        if observation == "poisson":
            I[K_w + i] = rng.poisson(lam)
        elif observation == "negbin":
            mixed_mean = rng.gamma(gamma, lam / gamma) if lam > 0 else 0.0
            I[K_w + i] = rng.poisson(min(mixed_mean, LAM_NUMERIC_CAP))
        else:
            raise ValueError(observation)
    for i in range(n_dyn):
        if I[K_w + i] == 0:
            continue
        allocation = rng.multinomial(int(I[K_w + i]), delay_probs)
        for k in range(K_m):
            observed_index = i + 1 - K_m + k
            if 0 <= observed_index < T:
                D[observed_index] += allocation[k]
    return I[K_w:], D


def simulate_epidemic(theta, lam0_seed, T=_T_DEFAULT, K_w=_K_w_DEFAULT, K_m=_K_m_DEFAULT,
                      observation="poisson", gamma=None, rng=None,
                      latent="rw", latent_params=None):
    """Torch-compatible wrapper. theta shape (2,): [tau, log_R0]."""
    if hasattr(theta, "detach"):
        theta = theta.detach().cpu().numpy()
    R_e_np, I_np, D_np = simulate_epidemic_np(
        theta, lam0_seed, T=T, K_w=K_w, K_m=K_m,
        observation=observation, gamma=gamma, rng=rng,
        latent=latent, latent_params=latent_params,
    )
    return (torch.tensor(R_e_np, dtype=torch.float32),
            torch.tensor(I_np, dtype=torch.float32),
            torch.tensor(D_np, dtype=torch.float32))


def simulate_D(theta, lam0_seed, **kw):
    """Convenience: return D only."""
    _, _, D = simulate_epidemic(theta, lam0_seed, **kw)
    return D


def simulate_L_D(theta, lam0_seed, observation="poisson", gamma=None, rng=None,
                 latent="rw", latent_params=None):
    """Return (L, D). Used by Phase 2 / 3 (trajectory-level inference)."""
    R_e, _, D = simulate_epidemic(theta, lam0_seed,
                                  observation=observation, gamma=gamma, rng=rng,
                                  latent=latent, latent_params=latent_params)
    L = torch.log(R_e.clamp(min=1e-30))
    return L, D


def simulate_L_I_D(theta, lam0_seed, observation="poisson", gamma=None, rng=None,
                   latent="rw", latent_params=None):
    """Return (L, I_dyn, D) — W1 (infection-curve target).

    Like `simulate_L_D` but additionally exposes the latent infection trajectory
    `I_dyn = I[K_w:]` (the dynamic infections, length N_DYN), which is index-aligned
    with L: I_dyn[t] is the infection count generated under R_e[t] = exp(L[t]).
    """
    R_e, I, D = simulate_epidemic(theta, lam0_seed,
                                  observation=observation, gamma=gamma, rng=rng,
                                  latent=latent, latent_params=latent_params)
    L = torch.log(R_e.clamp(min=1e-30))
    I_dyn = I[_K_w_DEFAULT:]
    return L, I_dyn, D
