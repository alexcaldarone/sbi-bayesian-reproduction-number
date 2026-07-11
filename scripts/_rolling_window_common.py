"""Shared simulation and dataset helpers for neural rolling-window scripts."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from sbi_bayesianreproductionnumber.simulator.constants import (
    K_m,
    K_w,
    LAM_NUMERIC_CAP,
)
from sbi_bayesianreproductionnumber.simulator.epidemic import simulate_epidemic
from sbi_bayesianreproductionnumber.simulator.latent_process import prior_mean_curve


@dataclass(frozen=True)
class ParentTrajectory:
    L: torch.Tensor
    I: torch.Tensor
    D: torch.Tensor


def parse_length_grid(text: str) -> list[int]:
    values = sorted(set(int(x) for x in text.split(",") if x.strip()))
    if not values or values[0] < 1:
        raise ValueError("length grid must contain positive integers")
    return values


def simulate_parents(
    n: int,
    T: int,
    *,
    lam0: float,
    phi: float,
    sigma: float,
    observation: str,
    gamma: float | None,
    seed: int,
) -> list[ParentTrajectory]:
    rng = np.random.default_rng(seed)
    mu = prior_mean_curve("flat", T + K_m - 1)
    out = []
    for _ in range(n):
        R, I_full, D = simulate_epidemic(
            torch.zeros(2),
            lam0,
            T=T,
            observation=observation,
            gamma=gamma,
            rng=rng,
            latent="ou",
            latent_params={"phi": phi, "sigma": sigma, "mu": mu},
        )
        out.append(ParentTrajectory(
            L=torch.log(R.clamp(min=1e-30)).float(),
            I=I_full[K_w:].float(),
            D=D.float(),
        ))
    return out


def screen_lengths(lengths: list[int], args) -> tuple[dict[str, dict], int]:
    results: dict[str, dict] = {}
    accepted = []
    for T in lengths:
        parents = simulate_parents(
            args.n_screen,
            T,
            lam0=args.lam0,
            phi=args.phi,
            sigma=args.sigma,
            observation=args.observation,
            gamma=args.gamma,
            seed=args.seed + T,
        )
        extinction = float(np.mean([
            bool(torch.all(item.I[-K_w:] == 0)) for item in parents
        ]))
        cap = float(np.mean([
            bool(torch.any(item.I >= 0.95 * LAM_NUMERIC_CAP)) for item in parents
        ]))
        ok = extinction <= args.max_extinction_rate and cap <= args.max_cap_rate
        results[str(T)] = {
            "terminal_extinction_rate": extinction,
            "numerical_cap_rate": cap,
            "n": args.n_screen,
            "accepted": bool(ok),
        }
        if ok:
            accepted.append(T)
        print(f"[screen T={T}] extinction={extinction:.3f} cap={cap:.3f} accepted={ok}")
    if not accepted:
        raise RuntimeError("no candidate parent length passed the simulator stability screen")
    return results, max(accepted)


def save_crop_split(path: Path, crops) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "L": torch.stack([x.L for x in crops]),
        "I": torch.stack([x.I for x in crops]),
        "D": torch.stack([x.D for x in crops]),
        "parent_index": torch.tensor([x.parent_index for x in crops]),
        "observed_start": torch.tensor([x.observed_start for x in crops]),
    }, path)


def load_crop_split(dataset_dir: str | Path, split: str) -> dict[str, torch.Tensor]:
    path = Path(dataset_dir) / f"{split}.pt"
    if not path.exists():
        raise FileNotFoundError(path)
    blob = torch.load(path, map_location="cpu")
    required = {"L", "I", "D", "parent_index", "observed_start"}
    if not required.issubset(blob):
        raise ValueError(f"{path} is missing keys {sorted(required - set(blob))}")
    return blob


def load_dataset_metadata(dataset_dir: str | Path) -> dict:
    path = Path(dataset_dir) / "metadata.json"
    with path.open() as f:
        return json.load(f)


__all__ = [
    "ParentTrajectory",
    "load_crop_split",
    "load_dataset_metadata",
    "parse_length_grid",
    "save_crop_split",
    "screen_lengths",
    "simulate_parents",
]
