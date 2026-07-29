"""Shared data and metadata helpers for the fixed-horizon scaling study."""

from __future__ import annotations

import json
import os
import platform
import time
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


DEFAULT_HORIZONS = (100, 200, 308, 400, 500)
DATASET_SCHEMA_VERSION = 1


@dataclass(frozen=True)
class HorizonGeometry:
    observation_length: int
    k_m: int = K_m

    @property
    def n_dyn(self) -> int:
        return self.observation_length + self.k_m - 1


def hardware_metadata(device: str | None = None) -> dict:
    """Return portable runtime metadata for training and evaluation artifacts."""
    payload = {
        "hostname": platform.node(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "device": device,
        "cuda_available": torch.cuda.is_available(),
        "cuda_version": torch.version.cuda,
        "gpu_name": None,
        "gpu_memory_gib": None,
    }
    if device and device.startswith("cuda") and torch.cuda.is_available():
        props = torch.cuda.get_device_properties(torch.cuda.current_device())
        payload["gpu_name"] = props.name
        payload["gpu_memory_gib"] = props.total_memory / (1024**3)
    return payload


def trajectory_status(I: torch.Tensor, D: torch.Tensor) -> dict[str, torch.Tensor]:
    """Classify each trajectory without removing it from the prior predictive."""
    if I.ndim != 2 or D.ndim != 2 or I.shape[0] != D.shape[0]:
        raise ValueError("I and D must be rank-two tensors with matching rows")
    extinct = torch.all(I[:, -K_w:] == 0, dim=1)
    capped = torch.any(I >= 0.95 * LAM_NUMERIC_CAP, dim=1)
    finite = torch.isfinite(I).all(dim=1) & torch.isfinite(D).all(dim=1)
    return {
        "extinct": extinct,
        "capped": capped,
        "nonfinite": ~finite,
        "regular": finite & ~extinct & ~capped,
    }


def simulate_fixed_horizon_split(
    n: int,
    T: int,
    *,
    lam0: float,
    phi: float,
    sigma: float,
    mean_kind: str,
    observation: str,
    gamma: float | None,
    seed: int,
    log_every: int = 5000,
) -> tuple[dict[str, torch.Tensor], float]:
    """Simulate one independent fixed-horizon split and return elapsed seconds."""
    if n < 1 or T < 1:
        raise ValueError("n and T must be positive")
    if observation == "negbin" and gamma is None:
        raise ValueError("gamma is required for negative-binomial observations")

    geometry = HorizonGeometry(T)
    rng = np.random.default_rng(seed)
    mu = prior_mean_curve(mean_kind, geometry.n_dyn)
    L = torch.empty((n, geometry.n_dyn), dtype=torch.float32)
    I = torch.empty((n, geometry.n_dyn), dtype=torch.float32)
    D = torch.empty((n, T), dtype=torch.float32)

    started = time.perf_counter()
    for index in range(n):
        R_e, I_full, detections = simulate_epidemic(
            torch.zeros(2),
            lam0,
            T=T,
            observation=observation,
            gamma=gamma,
            rng=rng,
            latent="ou",
            latent_params={"phi": phi, "sigma": sigma, "mu": mu},
        )
        L[index] = torch.log(R_e.clamp(min=1e-30)).float()
        I[index] = I_full[K_w:].float()
        D[index] = detections.float()
        if log_every and (index + 1) % log_every == 0:
            print(f"  simulated {index + 1}/{n} at T={T}")
    elapsed = time.perf_counter() - started
    result = {
        "L": L,
        "I": I,
        "D": D,
        "trajectory_id": torch.arange(n, dtype=torch.int64),
        **trajectory_status(I, D),
    }
    return result, elapsed


def save_split(path: Path, split: dict[str, torch.Tensor]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(split, path)


def load_split(dataset_dir: str | Path, split: str) -> dict[str, torch.Tensor]:
    path = Path(dataset_dir) / f"{split}.pt"
    if not path.exists():
        raise FileNotFoundError(path)
    blob = torch.load(path, map_location="cpu")
    required = {
        "L", "I", "D", "trajectory_id", "extinct", "capped", "nonfinite", "regular"
    }
    missing = required.difference(blob)
    if missing:
        raise ValueError(f"{path} is missing keys {sorted(missing)}")
    return blob


def load_metadata(dataset_dir: str | Path) -> dict:
    path = Path(dataset_dir) / "metadata.json"
    if not path.exists():
        raise FileNotFoundError(path)
    metadata = json.loads(path.read_text())
    if metadata.get("schema_version") != DATASET_SCHEMA_VERSION:
        raise ValueError(
            f"unsupported horizon dataset schema {metadata.get('schema_version')!r}"
        )
    return metadata


def validate_split_geometry(split: dict[str, torch.Tensor], metadata: dict) -> None:
    T = int(metadata["T"])
    n_dyn = int(metadata["n_dyn"])
    if split["D"].ndim != 2 or split["D"].shape[1] != T:
        raise ValueError(f"D does not have the recorded observation length T={T}")
    if split["L"].shape != split["I"].shape or split["L"].shape[1] != n_dyn:
        raise ValueError(f"L/I do not have the recorded latent length n_dyn={n_dyn}")
    if split["L"].shape[0] != split["D"].shape[0]:
        raise ValueError("L/I/D row counts do not match")


def status_summary(split: dict[str, torch.Tensor]) -> dict[str, float | int]:
    n = int(split["D"].shape[0])
    out: dict[str, float | int] = {"n": n}
    for name in ("extinct", "capped", "nonfinite", "regular"):
        count = int(split[name].sum().item())
        rate = count / n
        out[f"{name}_count"] = count
        out[f"{name}_rate"] = rate
        out[f"{name}_se"] = float(np.sqrt(rate * (1.0 - rate) / n))
    return out


__all__ = [
    "DATASET_SCHEMA_VERSION",
    "DEFAULT_HORIZONS",
    "HorizonGeometry",
    "hardware_metadata",
    "load_metadata",
    "load_split",
    "save_split",
    "simulate_fixed_horizon_split",
    "status_summary",
    "trajectory_status",
    "validate_split_geometry",
]
