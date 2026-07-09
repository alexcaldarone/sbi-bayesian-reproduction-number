"""Scripted reproduction-number experiments.

This module is intentionally small: the experiment scripts keep their knobs as
top-level globals, while these helpers provide deterministic R curves, simple
right-edge reporting corruptions, and a simulator path with scripted L = log R.
"""

from __future__ import annotations

import numpy as np
import torch

from .constants import K_m as _K_m_DEFAULT
from .constants import K_w as _K_w_DEFAULT
from .constants import LAM_NUMERIC_CAP, N_DYN as _N_DYN_DEFAULT, T as _T_DEFAULT
from .kernels import get_delay_distribution, get_infectivity_profile


def make_observed_R_curve(kind: str, T: int = _T_DEFAULT, **params) -> np.ndarray:
    """Return a positive R curve on observed days 0..T-1."""
    t = np.arange(T, dtype=float)

    if kind == "piecewise":
        segments = params.get(
            "segments",
            [
                {"start": 0, "value": 2.0},
                {"start": 30, "value": 0.8},
                {"start": 65, "value": 1.15},
            ],
        )
        if not segments:
            raise ValueError("piecewise requires at least one segment")
        segments = sorted(segments, key=lambda item: int(item["start"]))
        R = np.full(T, float(segments[0]["value"]))
        for segment in segments:
            start = int(segment["start"])
            if not 0 <= start < T:
                raise ValueError(f"segment start must be in [0, {T - 1}], got {start}")
            R[start:] = float(segment["value"])

    elif kind == "dieout":
        pre_value = float(params.get("pre_value", 1.5))
        post_value = float(params.get("post_value", 0.6))
        change_day = int(params.get("change_day", 26))
        R = np.full(T, pre_value)
        R[change_day:] = post_value

    elif kind == "logistic_up":
        low = float(params.get("low", 0.75))
        high = float(params.get("high", 1.75))
        mid_day = float(params.get("mid_day", 45))
        steepness = float(params.get("steepness", 0.15))
        R = low + (high - low) / (1.0 + np.exp(-steepness * (t - mid_day)))

    elif kind == "logistic_down":
        low = float(params.get("low", 0.75))
        high = float(params.get("high", 1.75))
        mid_day = float(params.get("mid_day", 45))
        steepness = float(params.get("steepness", 0.15))
        R = low + (high - low) / (1.0 + np.exp(steepness * (t - mid_day)))

    elif kind == "logistic_up_down":
        baseline = float(params.get("baseline", 0.75))
        peak = float(params.get("peak", 1.75))
        rise_mid = float(params.get("rise_mid", 28))
        fall_mid = float(params.get("fall_mid", 68))
        rise_steepness = float(params.get("rise_steepness", 0.18))
        fall_steepness = float(params.get("fall_steepness", 0.18))
        amplitude = peak - baseline
        rise = 1.0 / (1.0 + np.exp(-rise_steepness * (t - rise_mid)))
        fall = 1.0 / (1.0 + np.exp(-fall_steepness * (t - fall_mid)))
        R = baseline + amplitude * (rise - fall)

    elif kind == "pulse":
        # Sharp transient spike-then-return (superspreading event). Unlike
        # ``logistic_up_down`` (a wide smooth bump) this is a narrow pulse.
        base = float(params.get("base", 1.0))
        spike = float(params.get("spike", 2.5))
        start_day = int(params.get("start_day", 45))
        width = int(params.get("width", 10))
        shape = str(params.get("shape", "rect"))
        if width < 1:
            raise ValueError(f"pulse width must be >= 1, got {width}")
        if not 0 <= start_day < T:
            raise ValueError(f"pulse start_day must be in [0, {T - 1}], got {start_day}")
        R = np.full(T, base)
        end = min(start_day + width, T)
        if shape == "rect":
            R[start_day:end] = spike
        elif shape == "tri":
            span = end - start_day
            centre = (span - 1) / 2.0
            local = np.arange(span, dtype=float)
            frac = 1.0 - np.abs(local - centre) / max(centre, 1.0)
            R[start_day:end] = base + (spike - base) * frac
        else:
            raise ValueError(f"unknown pulse shape: {shape!r}")

    else:
        raise ValueError(f"unknown scripted R kind: {kind!r}")

    if np.any(R <= 0):
        raise ValueError("scripted R curve must stay positive")
    return R.astype(np.float64)


def make_intervention_mean_curve(n_dyn: int, change_idx: int, *, mu_pre: float,
                                 delta: float, ramp: int = 1, mode: str = "sustained",
                                 hold: int = 14, decay: int = 14) -> np.ndarray:
    """Per-day OU **mean** vector (log-R space) for an intervention on natural dynamics.

    The OU sampler uses the deviation form, so an OU path around this mean equals the
    usual OU-around-zero noise *plus* this curve. Feeding it as ``mu`` to
    ``simulate_L_I_D_batch(latent="ou", ...)`` therefore yields "continue as normal ->
    drop -> continue as normal", with real stochastic fluctuations on both sides.

    change_idx : first latent-grid index affected by the drop (observed day + K_m - 1).
                 For ``ramp=1`` R is already at the post level here — matching ``dieout``'s
                 change-day convention; for ``ramp>1`` the drop completes at
                 ``change_idx + ramp - 1``.
    mu_pre     : pre-intervention mean level, log R.
    delta      : drop size in log-R (>= 0); post level = ``mu_pre - delta``.
    ramp       : days over which R eases down (>= 1; 1 = instantaneous one-day step).
    mode       : "sustained" (stays at ``mu_pre - delta``) or "transient" (holds ``hold``
                 days at the low level, then ramps back up to ``mu_pre`` over ``decay`` days).
    """
    if ramp < 1:
        raise ValueError(f"ramp must be >= 1, got {ramp}")
    if delta < 0:
        raise ValueError(f"delta (drop size) must be >= 0, got {delta}")
    t = np.arange(n_dyn, dtype=float)
    down = np.clip((t - change_idx + 1) / ramp, 0.0, 1.0)  # first affected day = change_idx
    if mode == "sustained":
        eff = down
    elif mode == "transient":
        if hold < 0 or decay < 1:
            raise ValueError("transient requires hold >= 0 and decay >= 1")
        recover_start = change_idx + ramp + hold
        up = np.clip((t - recover_start) / decay, 0.0, 1.0)
        eff = down * (1.0 - up)  # drop, hold at 1, then recover to 0
    else:
        raise ValueError(f"mode must be 'sustained' or 'transient', got {mode!r}")
    return float(mu_pre) - float(delta) * eff


def extend_R_to_latent_grid(R_obs: np.ndarray, K_m: int = _K_m_DEFAULT) -> np.ndarray:
    """Extend observed-day R_0..R_{T-1} to the L grid 1-K_m..T-1."""
    R_obs = np.asarray(R_obs, dtype=float)
    if R_obs.ndim != 1:
        raise ValueError(f"R_obs must be one-dimensional, got shape {R_obs.shape}")
    if np.any(R_obs <= 0):
        raise ValueError("R_obs must be positive")
    pre = np.full(K_m - 1, R_obs[0], dtype=float)
    return np.concatenate([pre, R_obs])


def apply_right_truncation(D: torch.Tensor, cutoff_from_end: int) -> torch.Tensor:
    """Set the final cutoff_from_end observed days to zero."""
    out = D.clone()
    if cutoff_from_end <= 0:
        return out
    out[..., -cutoff_from_end:] = 0.0
    return out


def apply_partial_reporting(D: torch.Tensor) -> torch.Tensor:
    """Apply a simple nowcasting completeness profile to the final 14 days."""
    out = D.clone()
    completeness = torch.ones(out.shape[-1], dtype=out.dtype, device=out.device)
    completeness[-14:] = 0.7
    completeness[-7:] = 0.7
    completeness[-3:] = 0.4
    completeness[-1:] = 0.2
    return out * completeness


def apply_reporting_scenario(D: torch.Tensor, scenario: str) -> torch.Tensor:
    """Corrupt observed detections for nowcasting stress tests."""
    if scenario == "complete":
        return D.clone()
    if scenario == "right_truncated_7":
        return apply_right_truncation(D, 7)
    if scenario == "right_truncated_14":
        return apply_right_truncation(D, 14)
    if scenario == "right_truncated_21":
        return apply_right_truncation(D, 21)
    if scenario == "partial_final_14":
        return apply_partial_reporting(D)
    raise ValueError(f"unknown reporting scenario: {scenario!r}")


def simulate_scripted_L_I_D_batch(
    R_obs: np.ndarray,
    n: int,
    lam0_seed: float,
    *,
    observation: str = "poisson",
    gamma: float | None = None,
    seed: int = 0,
    T: int = _T_DEFAULT,
    K_w: int = _K_w_DEFAULT,
    K_m: int = _K_m_DEFAULT,
    log_every: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Simulate n trajectories with deterministic scripted R and stochastic I, D."""
    R_latent = extend_R_to_latent_grid(R_obs, K_m=K_m)
    expected_n_dyn = T + K_m - 1
    if R_latent.shape != (expected_n_dyn,):
        raise ValueError(f"expected latent R length {expected_n_dyn}, got {R_latent.shape}")

    rng = np.random.default_rng(seed)
    w_np = get_infectivity_profile(K_w).numpy()
    m = get_delay_distribution(K_m).numpy()
    delay_probs = np.concatenate([m, [max(1.0 - float(m.sum()), 0.0)]])
    delay_probs = delay_probs / delay_probs.sum()

    L = np.log(R_latent).astype(np.float32)
    L_list, I_list, D_list = [], [], []

    for i in range(n):
        I_all = np.zeros(K_w + expected_n_dyn, dtype=np.float64)
        D = np.zeros(T, dtype=np.float64)
        I_all[:K_w] = rng.poisson(lam0_seed, K_w)

        for j in range(expected_n_dyn):
            lam = R_latent[j] * float(np.dot(w_np, I_all[j:j + K_w][::-1]))
            lam = min(max(lam, 0.0), LAM_NUMERIC_CAP)
            if observation == "poisson":
                I_all[K_w + j] = rng.poisson(lam)
            elif observation == "negbin":
                if gamma is None:
                    raise ValueError("gamma required for observation='negbin'")
                mu = rng.gamma(gamma, lam / gamma) if lam > 0 else 0.0
                I_all[K_w + j] = rng.poisson(min(mu, LAM_NUMERIC_CAP))
            else:
                raise ValueError(f"unknown observation model: {observation!r}")

        for j in range(expected_n_dyn):
            n_inf = int(I_all[K_w + j])
            if n_inf == 0:
                continue
            counts = rng.multinomial(n_inf, delay_probs)
            for k in range(K_m):
                t_zero = j + 1 - K_m + k
                if 0 <= t_zero < T:
                    D[t_zero] += counts[k]

        L_list.append(L)
        I_list.append(I_all[K_w:].astype(np.float32))
        D_list.append(D.astype(np.float32))
        if log_every and (i + 1) % log_every == 0:
            print(f"  {i + 1}/{n}")

    return (
        torch.tensor(np.stack(L_list), dtype=torch.float32),
        torch.tensor(np.stack(I_list), dtype=torch.float32),
        torch.tensor(np.stack(D_list), dtype=torch.float32),
    )


__all__ = [
    "apply_partial_reporting",
    "apply_reporting_scenario",
    "apply_right_truncation",
    "extend_R_to_latent_grid",
    "make_intervention_mean_curve",
    "make_observed_R_curve",
    "simulate_scripted_L_I_D_batch",
]
