"""Frozen inputs for the global Poisson/AR(1) reference and neural inference."""

from __future__ import annotations

import hashlib
import io
import json
from datetime import date, timedelta
from pathlib import Path

import numpy as np

from ..simulator.constants import LAM_NUMERIC_CAP
from ..simulator.kernels import get_delay_probabilities, get_infectivity_profile
from ..simulator.latent_process import prior_mean_curve

SUBSET_SEED = 20261129
BASELINE_IDS = (
    7,
    16,
    28,
    39,
    41,
    46,
    49,
    65,
    73,
    86,
    99,
    103,
    107,
    114,
    129,
    142,
    143,
    144,
    147,
    154,
    155,
    169,
    170,
    182,
    197,
)


def file_hashes(path: Path) -> dict[str, str]:
    data = path.read_bytes()
    return {"sha256": hashlib.sha256(data).hexdigest(), "md5": hashlib.md5(data).hexdigest()}


def write_contract(
    output: Path,
    detections: np.ndarray,
    *,
    dataset_id: str,
    observed_start: date | None = None,
    provenance: dict | None = None,
    checkpoints: dict | None = None,
) -> dict:
    d = np.asarray(detections, dtype=np.float64)
    if d.ndim != 1 or not np.isfinite(d).all() or (d < 0).any() or (d != np.floor(d)).any():
        raise ValueError("canonical detections must be a finite nonnegative integer vector")
    output.mkdir(parents=True, exist_ok=True)
    t, km, kw = len(d), 28, 12
    n = t + km - 1
    arrays = {
        "detections": d,
        "mean": prior_mean_curve("smooth", n),
        "infectivity": get_infectivity_profile(kw).numpy().astype(np.float64),
        "delay": get_delay_probabilities(km),
    }
    files = {}
    payloads = {}
    for name, values in arrays.items():
        path = output / f"{name}.csv"
        buffer = io.StringIO()
        np.savetxt(buffer, values[:, None], delimiter=",", header=name, comments="", fmt="%.17g")
        payload = buffer.getvalue().encode()
        payloads[path] = payload
        files[name] = {
            "path": path.name,
            "sha256": hashlib.sha256(payload).hexdigest(),
            "md5": hashlib.md5(payload).hexdigest(),
        }
    manifest = {
        "schema_version": 1,
        "target": "poisson_ar1_capped_v1",
        "dataset_id": dataset_id,
        "T": t,
        "n_latent": n,
        "k_m": km,
        "k_w": kw,
        "latent_indices": list(range(1 - km, t)),
        "phi": 0.95,
        "innovation_sigma": 0.08,
        "lam0": 300.0,
        "lambda_cap": float(LAM_NUMERIC_CAP),
        "mean_kind": "smooth",
        "files": files,
        "source": provenance or {},
        "checkpoints": checkpoints or {},
    }
    if observed_start is not None:
        manifest["observation_dates"] = [str(observed_start + timedelta(days=i)) for i in range(t)]
        manifest["latent_dates"] = [str(observed_start + timedelta(days=i - km)) for i in range(n)]
    path = output / "manifest.json"
    serialized = json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    if path.exists() and path.read_text() != serialized:
        raise ValueError(f"refusing to replace a different frozen manifest: {path}")
    for data_path, payload in payloads.items():
        if data_path.exists() and data_path.read_bytes() != payload:
            raise ValueError(f"refusing to replace different frozen input: {data_path}")
    for data_path, payload in payloads.items():
        data_path.write_bytes(payload)
    path.write_text(serialized)
    return manifest
