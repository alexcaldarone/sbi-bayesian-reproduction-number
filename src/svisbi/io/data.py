from __future__ import annotations

from pathlib import Path
from typing import Dict

import torch

from svisbi.models.base import SimBatch


def save_batch(path: str | Path, batch: SimBatch) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "theta": batch.theta.cpu(),
            "obs": batch.obs.cpu(),
            "latents": {k: v.cpu() for k, v in batch.latents.items()},
            "metadata": batch.metadata,
        },
        path,
    )


def load_batch(path: str | Path) -> SimBatch:
    obj = torch.load(path, map_location="cpu", weights_only=False)
    return SimBatch(theta=obj["theta"], obs=obj["obs"], latents=obj["latents"], metadata=obj.get("metadata", {}))


def save_tensor_dict(path: str | Path, data: Dict[str, torch.Tensor | dict | list | float | int | str]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(data, path)


def load_tensor_dict(path: str | Path) -> dict:
    return torch.load(path, map_location="cpu", weights_only=False)

