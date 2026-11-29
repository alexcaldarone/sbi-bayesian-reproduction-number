"""Frozen inputs for the global Poisson/AR(1) reference and neural inference."""
from __future__ import annotations

import hashlib
import json
import io
from datetime import date, timedelta
from pathlib import Path

import numpy as np

from ..simulator.constants import LAM_NUMERIC_CAP
from ..simulator.data import load_ch_window, stl_smooth
from ..simulator.kernels import get_delay_probabilities, get_infectivity_profile
from ..simulator.latent_process import prior_mean_curve

SUBSET_SEED = 20261129
BASELINE_IDS = (7, 16, 28, 39, 41, 46, 49, 65, 73, 86, 99, 103, 107,
                114, 129, 142, 143, 144, 147, 154, 155, 169, 170, 182, 197)
CHECKPOINTS = {
    "bayesflow": "results/2026-06-28-0945-sbi-ou-li-smooth-cnn_maf/checkpoints/posterior.pkl",
    "transformer": "results/2026-07-13-0223-sbi-ou-li-smooth-6909948/checkpoints/posterior.pkl",
    "cfm": "results/2026-07-12-1745-flow-matching-ou-li-6837651/checkpoints/flow_matching_li.pt",
}


def file_hashes(path: Path) -> dict[str, str]:
    data = path.read_bytes()
    return {"sha256": hashlib.sha256(data).hexdigest(), "md5": hashlib.md5(data).hexdigest()}


def write_contract(output: Path, detections: np.ndarray, *, dataset_id: str,
                   observed_start: date | None = None, provenance: dict | None = None,
                   checkpoints: dict | None = None) -> dict:
    d = np.asarray(detections, dtype=np.float64)
    if d.ndim != 1 or not np.isfinite(d).all() or (d < 0).any() or (d != np.floor(d)).any():
        raise ValueError("canonical detections must be a finite nonnegative integer vector")
    output.mkdir(parents=True, exist_ok=True)
    t = len(d); km = 28; kw = 12; n = t + km - 1
    arrays = {"detections": d, "mean": prior_mean_curve("smooth", n),
              "infectivity": get_infectivity_profile(kw).numpy().astype(np.float64),
              "delay": get_delay_probabilities(km)}
    files = {}
    payloads = {}
    for name, values in arrays.items():
        path = output / f"{name}.csv"
        buffer = io.StringIO()
        np.savetxt(buffer, values[:, None], delimiter=",", header=name, comments="", fmt="%.17g")
        payload = buffer.getvalue().encode()
        payloads[path] = payload
        files[name] = {"path": path.name, "sha256": hashlib.sha256(payload).hexdigest(),
                       "md5": hashlib.md5(payload).hexdigest()}
    manifest = {"schema_version": 1, "target": "poisson_ar1_capped_v1",
                "dataset_id": dataset_id, "T": t, "n_latent": n, "k_m": km, "k_w": kw,
                "latent_indices": list(range(1-km, t)), "phi": .95, "innovation_sigma": .08,
                "lam0": 300.0, "lambda_cap": float(LAM_NUMERIC_CAP),
                "mean_kind": "smooth", "files": files, "source": provenance or {},
                "checkpoints": checkpoints or {}}
    if observed_start is not None:
        manifest["observation_dates"] = [str(observed_start + timedelta(days=i)) for i in range(t)]
        manifest["latent_dates"] = [str(observed_start + timedelta(days=i-km)) for i in range(n)]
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


def prepare_campaign(source_root: Path, output: Path) -> dict:
    selected = tuple(sorted(np.random.default_rng(SUBSET_SEED).choice(200, 25, replace=False).tolist()))
    if selected != BASELINE_IDS:
        raise RuntimeError("subset generator differs from the frozen selection")
    checkpoints = {key: {"path": path, **file_hashes(source_root / path)}
                   for key, path in CHECKPOINTS.items()}
    shared = source_root / "results/paired_t100/paired_t100_shared_test_set.npz"
    manifests = []
    with np.load(shared) as data:
        if data["D"].shape != (200, 100):
            raise ValueError("unexpected archived baseline geometry")
        for case in selected:
            key = f"baseline_{case:03d}"
            manifests.append(write_contract(output / key, data["D"][case], dataset_id=key,
                provenance={"path": str(shared.relative_to(source_root)), "case_id": case,
                            **file_hashes(shared)}, checkpoints=checkpoints))
    cases = source_root / "data/raw/COVID19Cases_geoRegion_July14.csv"
    raw = load_ch_window(cases, date(2020,8,31), 100)
    smoothed, method = stl_smooth(raw)
    if method != "STL":
        raise RuntimeError("canonical Swiss input requires statsmodels STL; no fallback")
    swiss = np.rint(np.maximum(smoothed.numpy().astype(np.float64), 0))
    manifests.append(write_contract(output / "swiss", swiss, dataset_id="swiss",
        observed_start=date(2020,8,31), checkpoints=checkpoints,
        provenance={"path": str(cases.relative_to(source_root)), **file_hashes(cases),
                    "preprocessing": "Python STL(log1p), period=7, robust; retain remainder; rescale total; nonnegative rint"}))
    summary = {"subset_seed": SUBSET_SEED, "baseline_ids": list(selected),
               "datasets": [{"id": m["dataset_id"], "manifest": f"{m['dataset_id']}/manifest.json",
                             **file_hashes(output / m["dataset_id"] / "manifest.json")}
                            for m in manifests]}
    (output / "campaign.json").write_text(json.dumps(summary,indent=2)+"\n")
    return summary
