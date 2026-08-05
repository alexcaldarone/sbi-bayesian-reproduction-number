"""Portable serialization for simulated evaluation and training batches."""

from __future__ import annotations

import json
from dataclasses import fields
from pathlib import Path
from typing import Any

import numpy as np

from .types import EpidemicBatch, EpidemicConfig


def epidemic_config_from_mapping(mapping: dict[str, Any]) -> EpidemicConfig:
    """Build a validated config while ignoring non-simulator YAML keys."""
    names = {item.name for item in fields(EpidemicConfig)}
    values = {key: value for key, value in mapping.items() if key in names}
    for key in ("phi_range", "sigma_range"):
        if key in values:
            values[key] = tuple(values[key])
    return EpidemicConfig(**values)


def save_epidemic_batch(batch: EpidemicBatch, path: str | Path) -> Path:
    """Store arrays in compressed NPZ and scientific provenance in adjacent JSON."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {"L": batch.L, "I": batch.I, "D": batch.D}
    if batch.phi is not None:
        arrays["phi"] = batch.phi
    if batch.sigma is not None:
        arrays["sigma"] = batch.sigma
    np.savez_compressed(path, **arrays)
    path.with_suffix(path.suffix + ".json").write_text(json.dumps({
        "schema_version": "1.0",
        "seed": batch.seed,
        "simulator": batch.config.to_dict(),
        "n": len(batch),
    }, indent=2, sort_keys=True) + "\n")
    return path


def load_epidemic_batch(path: str | Path) -> EpidemicBatch:
    """Load a batch and require its metadata sidecar."""
    path = Path(path)
    metadata_path = path.with_suffix(path.suffix + ".json")
    if not metadata_path.exists():
        raise FileNotFoundError(f"dataset metadata is missing: {metadata_path}")
    metadata = json.loads(metadata_path.read_text())
    config = epidemic_config_from_mapping(metadata["simulator"])
    with np.load(path) as arrays:
        return EpidemicBatch(
            L=arrays["L"], I=arrays["I"], D=arrays["D"],
            phi=arrays["phi"] if "phi" in arrays else None,
            sigma=arrays["sigma"] if "sigma" in arrays else None,
            config=config, seed=int(metadata["seed"]),
        )
