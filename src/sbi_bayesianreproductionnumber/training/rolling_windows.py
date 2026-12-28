"""Fixed-width training crops for neural rolling-window epidemic inference."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import torch

from ..simulator.constants import K_m


@dataclass(frozen=True)
class RollingTrainingTrajectory:
    """One aligned ``(L, I, D)`` crop and its parent provenance."""

    L: torch.Tensor
    I: torch.Tensor
    D: torch.Tensor
    parent_index: int
    observed_start: int


def _stratified_kinds(total: int, boundary_fraction: float, rng) -> np.ndarray:
    if not 0.0 <= boundary_fraction <= 0.5:
        raise ValueError("boundary_fraction must lie in [0, 0.5]")
    n_first = int(round(total * boundary_fraction))
    n_tail = int(round(total * boundary_fraction))
    kinds = np.array(
        ["first"] * n_first
        + ["tail"] * n_tail
        + ["random"] * (total - n_first - n_tail),
        dtype=object,
    )
    rng.shuffle(kinds)
    return kinds


def crop_rolling_windows(
    parents: Iterable,
    *,
    window_size: int = 42,
    windows_per_parent: int = 2,
    boundary_fraction: float = 0.10,
    k_m: int = K_m,
    seed: int = 0,
) -> list[RollingTrainingTrajectory]:
    """Crop simulator-aligned windows without restarting latent dynamics.

    For ``D[s:s+W]`` the corresponding latent crop is
    ``L/I[s:s+W+k_m-1]``. Across all crop slots, ``boundary_fraction`` are
    forced to the first window, the same fraction to the final window, and
    all remaining starts are uniform over the parent's valid start positions.
    """
    if window_size < 1 or windows_per_parent < 1 or k_m < 1:
        raise ValueError("window_size, windows_per_parent, and k_m must be positive")
    parent_list = list(parents)
    if not parent_list:
        raise ValueError("parents must not be empty")
    rng = np.random.default_rng(seed)
    total = len(parent_list) * windows_per_parent
    kinds = _stratified_kinds(total, boundary_fraction, rng)
    offset = k_m - 1
    out: list[RollingTrainingTrajectory] = []
    slot = 0
    for parent_index, parent in enumerate(parent_list):
        D = torch.as_tensor(parent.D).float()
        L = torch.as_tensor(parent.L).float()
        I = torch.as_tensor(parent.I).float()
        if D.dim() != 1 or L.dim() != 1 or I.dim() != 1:
            raise ValueError("parent L, I, and D must be one-dimensional")
        if L.shape != I.shape or L.numel() != D.numel() + offset:
            raise ValueError("parent latent length must equal detection length + k_m - 1")
        if D.numel() < window_size:
            raise ValueError(
                f"parent {parent_index} has T={D.numel()} shorter than window_size={window_size}"
            )
        max_start = int(D.numel()) - window_size
        for _ in range(windows_per_parent):
            kind = kinds[slot]
            slot += 1
            if kind == "first" or max_start == 0:
                start = 0
            elif kind == "tail":
                start = max_start
            else:
                start = int(rng.integers(0, max_start + 1))
            stop = start + window_size
            out.append(RollingTrainingTrajectory(
                L=L[start:stop + offset].clone(),
                I=I[start:stop + offset].clone(),
                D=D[start:stop].clone(),
                parent_index=parent_index,
                observed_start=start,
            ))
    return out


def stack_rolling_windows(
    windows: Iterable[RollingTrainingTrajectory],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Stack equal-width rolling crops as ``(L, I, D)`` tensors."""
    items = list(windows)
    if not items:
        raise ValueError("windows must not be empty")
    return (
        torch.stack([item.L for item in items]),
        torch.stack([item.I for item in items]),
        torch.stack([item.D for item in items]),
    )


__all__ = [
    "RollingTrainingTrajectory",
    "crop_rolling_windows",
    "stack_rolling_windows",
]
