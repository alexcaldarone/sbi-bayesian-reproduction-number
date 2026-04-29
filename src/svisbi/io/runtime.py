from __future__ import annotations

from typing import Any, Mapping

import torch


def resolve_device(config: Mapping[str, Any]) -> torch.device:
    requested = str(config.get("runtime", {}).get("device", "auto")).lower()
    if requested == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    if requested == "cuda":
        if not torch.cuda.is_available():
            print("Requested CUDA but it is not available; falling back to CPU.")
            return torch.device("cpu")
        return torch.device("cuda")
    if requested == "mps":
        if getattr(torch.backends, "mps", None) is None or not torch.backends.mps.is_available():
            print("Requested MPS but it is not available; falling back to CPU.")
            return torch.device("cpu")
        return torch.device("mps")
    if requested == "cpu":
        return torch.device("cpu")
    raise ValueError("runtime.device must be one of: auto, cuda, mps, cpu")


def move_tensor_tree(obj, device: torch.device):
    if torch.is_tensor(obj):
        return obj.to(device)
    if isinstance(obj, dict):
        return {k: move_tensor_tree(v, device) for k, v in obj.items()}
    if isinstance(obj, list):
        return [move_tensor_tree(v, device) for v in obj]
    if isinstance(obj, tuple):
        return tuple(move_tensor_tree(v, device) for v in obj)
    return obj


def cpu_tensor_tree(obj):
    if torch.is_tensor(obj):
        return obj.detach().cpu()
    if isinstance(obj, dict):
        return {k: cpu_tensor_tree(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [cpu_tensor_tree(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(cpu_tensor_tree(v) for v in obj)
    return obj

