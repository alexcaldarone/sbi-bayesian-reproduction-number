"""Kunsch--Sigrist-style rolling posterior marginals for neural estimators."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import torch

from ..simulator.constants import K_m

WindowSampler = Callable[
    [torch.Tensor, int], tuple[torch.Tensor, torch.Tensor]
]
WindowTransform = Callable[[torch.Tensor], torch.Tensor]
WindowObserver = Callable[[int, torch.Tensor, torch.Tensor], None]


@dataclass(frozen=True)
class RollingWindowConfig:
    """Geometry and update rule for paper-style sequential windows."""

    window_size: int = 42
    stable_days: int = 21
    stride: int = 1
    k_m: int = K_m

    def __post_init__(self) -> None:
        if self.window_size < 1 or self.k_m < 1:
            raise ValueError("window_size and k_m must be positive")
        if not 1 <= self.stable_days <= self.window_size:
            raise ValueError("stable_days must lie in [1, window_size]")
        if not 1 <= self.stride <= self.stable_days:
            raise ValueError("stride must lie in [1, stable_days]")

    @property
    def local_latent_size(self) -> int:
        return self.window_size + self.k_m - 1

    @property
    def update_local_start(self) -> int:
        return self.local_latent_size - self.stable_days


@dataclass(frozen=True)
class RollingMarginalPosterior:
    """Per-day posterior samples assembled from rolling local posteriors.

    The first axis indexes calendar-aligned latent days. Samples in different
    rows are marginal samples from potentially different windows and MUST NOT be
    paired by column or interpreted as full posterior trajectories.
    """

    L_samples_by_day: torch.Tensor
    I_samples_by_day: torch.Tensor
    source_window_start: torch.Tensor
    source_window_end: torch.Tensor
    source_local_latent_index: torch.Tensor
    update_count: torch.Tensor
    config: RollingWindowConfig
    observation_length: int

    @property
    def R_samples_by_day(self) -> torch.Tensor:
        return torch.exp(self.L_samples_by_day)

    @property
    def n_dyn(self) -> int:
        return int(self.L_samples_by_day.shape[0])

    @property
    def n_samples(self) -> int:
        return int(self.L_samples_by_day.shape[1])

    @property
    def warm_start_mask(self) -> torch.Tensor:
        return (
            (self.source_window_start == 0)
            & (self.source_local_latent_index < self.config.update_local_start)
        )

    @property
    def nowcast_mask(self) -> torch.Tensor:
        mask = torch.zeros(self.n_dyn, dtype=torch.bool)
        mask[max(0, self.n_dyn - self.config.stable_days):] = True
        return mask

    @property
    def settled_mask(self) -> torch.Tensor:
        return ~(self.warm_start_mask | self.nowcast_mask)

    def quantiles(self, levels=(0.05, 0.5, 0.95)) -> dict[str, torch.Tensor]:
        q = torch.as_tensor(levels, dtype=self.L_samples_by_day.dtype)
        return {
            "levels": q,
            "L": torch.quantile(self.L_samples_by_day, q, dim=1),
            "R": torch.quantile(self.R_samples_by_day, q, dim=1),
            "I": torch.quantile(self.I_samples_by_day, q, dim=1),
        }


def _window_starts(T: int, config: RollingWindowConfig) -> list[int]:
    final_start = T - config.window_size
    starts = list(range(0, final_start + 1, config.stride))
    if starts[-1] != final_start:
        starts.append(final_start)
    return starts


def _validate_samples(
    L: torch.Tensor,
    I: torch.Tensor,
    *,
    n_samples: int,
    n_dyn: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    L = torch.as_tensor(L).detach().cpu().float()
    I = torch.as_tensor(I).detach().cpu().float()
    expected = (n_samples, n_dyn)
    if tuple(L.shape) != expected or tuple(I.shape) != expected:
        raise ValueError(
            f"window sampler must return L and I with shape {expected}, "
            f"got {tuple(L.shape)} and {tuple(I.shape)}"
        )
    if not torch.isfinite(L).all() or not torch.isfinite(I).all():
        raise ValueError("window samples must be finite")
    if (I < 0).any():
        raise ValueError("infection samples must be nonnegative")
    return L, I


@torch.no_grad()
def rolling_marginal_posterior(
    D: torch.Tensor,
    sample_window: WindowSampler,
    *,
    n_samples: int,
    config: RollingWindowConfig | None = None,
    window_transform: WindowTransform | None = None,
    window_observer: WindowObserver | None = None,
) -> RollingMarginalPosterior:
    """Apply a fixed-window neural posterior and retain only its later half."""
    config = config or RollingWindowConfig()
    D = torch.as_tensor(D).detach().cpu().float()
    if D.dim() != 1 or D.numel() < config.window_size:
        raise ValueError(
            f"D must be one-dimensional with at least {config.window_size} observations"
        )
    if n_samples < 1:
        raise ValueError("n_samples must be positive")
    if not torch.isfinite(D).all() or (D < 0).any():
        raise ValueError("D must contain finite nonnegative values")

    T = int(D.numel())
    n_global = T + config.k_m - 1
    L_out = torch.empty(n_global, n_samples)
    I_out = torch.empty_like(L_out)
    source_start = torch.full((n_global,), -1, dtype=torch.long)
    source_end = torch.full((n_global,), -1, dtype=torch.long)
    source_local = torch.full((n_global,), -1, dtype=torch.long)
    update_count = torch.zeros(n_global, dtype=torch.long)

    for window_number, start in enumerate(_window_starts(T, config)):
        D_window = D[start:start + config.window_size].clone()
        if window_transform is not None:
            D_window = torch.as_tensor(window_transform(D_window)).float()
            if tuple(D_window.shape) != (config.window_size,):
                raise ValueError("window_transform must preserve the window shape")
            if not torch.isfinite(D_window).all() or (D_window < 0).any():
                raise ValueError(
                    "window_transform must return finite nonnegative observations"
                )
        L_local, I_local = _validate_samples(
            *sample_window(D_window, n_samples),
            n_samples=n_samples,
            n_dyn=config.local_latent_size,
        )
        if window_observer is not None:
            window_observer(start, L_local, I_local)
        local_start = 0 if window_number == 0 else config.update_local_start
        local_slice = slice(local_start, config.local_latent_size)
        global_start = start + local_start
        global_end = start + config.local_latent_size
        global_slice = slice(global_start, global_end)
        L_out[global_slice] = L_local[:, local_slice].T
        I_out[global_slice] = I_local[:, local_slice].T
        source_start[global_slice] = start
        source_end[global_slice] = start + config.window_size - 1
        source_local[global_slice] = torch.arange(
            local_start, config.local_latent_size, dtype=torch.long
        )
        update_count[global_slice] += 1

    if (source_start < 0).any():
        missing = torch.nonzero(source_start < 0, as_tuple=False).flatten().tolist()
        raise RuntimeError(f"rolling update left global latent positions uncovered: {missing}")
    return RollingMarginalPosterior(
        L_samples_by_day=L_out,
        I_samples_by_day=I_out,
        source_window_start=source_start,
        source_window_end=source_end,
        source_local_latent_index=source_local,
        update_count=update_count,
        config=config,
        observation_length=T,
    )


def marginal_crps(
    truth: np.ndarray | torch.Tensor,
    samples_by_day: np.ndarray | torch.Tensor,
) -> np.ndarray:
    """Sample CRPS for day-major marginal samples ``(day, sample)``."""
    truth = np.asarray(truth, dtype=float)
    samples = np.asarray(samples_by_day, dtype=float)
    if samples.shape[0] != truth.size:
        raise ValueError("truth and samples_by_day must have equal day counts")
    n = samples.shape[1]
    term1 = np.abs(samples - truth[:, None]).mean(axis=1)
    ordered = np.sort(samples, axis=1)
    weights = 2 * np.arange(1, n + 1) - n - 1
    pair = (2.0 / (n * n)) * (ordered * weights[None, :]).sum(axis=1)
    return term1 - 0.5 * pair


__all__ = [
    "RollingMarginalPosterior",
    "RollingWindowConfig",
    "marginal_crps",
    "rolling_marginal_posterior",
]
