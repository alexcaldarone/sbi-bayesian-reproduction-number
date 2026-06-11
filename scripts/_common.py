"""Shared helpers for scripts/: config loading, results directory layout, seeding."""

from __future__ import annotations

import json
import sys
from datetime import date, datetime
from pathlib import Path

import numpy as np
import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_PATH = REPO_ROOT / "src"
if str(SRC_PATH) not in sys.path:
    sys.path.insert(0, str(SRC_PATH))


def load_yaml(path: str | Path) -> dict:
    with Path(path).open() as f:
        return yaml.safe_load(f)


def make_timestamped_dir(root: str | Path, suffix: str = "") -> Path:
    """Create REPO_ROOT/<root>/YYYY-MM-DD-HHMM[-suffix]/ and return its absolute path."""
    ts = datetime.now().strftime("%Y-%m-%d-%H%M")
    name = f"{ts}-{suffix}" if suffix else ts
    out = REPO_ROOT / root / name
    out.mkdir(parents=True, exist_ok=True)
    return out


def make_results_dir(root: str | Path = "results", suffix: str = "") -> Path:
    """Timestamped results dir with plots/ and checkpoints/ subdirs ready."""
    out = make_timestamped_dir(root, suffix=suffix)
    (out / "plots").mkdir(exist_ok=True)
    (out / "checkpoints").mkdir(exist_ok=True)
    return out


def make_dataset_dir(root: str | Path = "data/simulated") -> Path:
    """Timestamped data-simulation output dir (flat — no subdirs)."""
    return make_timestamped_dir(root)


def dump_config(results_dir: Path, config: dict, extras: dict | None = None) -> None:
    payload = dict(config)
    if extras:
        payload["_extras"] = extras
    payload["_written_at"] = datetime.now().isoformat()
    with (results_dir / "config.json").open("w") as f:
        json.dump(payload, f, indent=2, default=str)


def seed_all(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def resolve_lam0(lam0_cfg: dict) -> float:
    """Either a literal float, or compute from a CH window."""
    if isinstance(lam0_cfg, (int, float)):
        return float(lam0_cfg)
    if lam0_cfg.get("source") == "ch_window":
        from sbi_bayesianreproductionnumber.simulator.data import compute_lam0_seed
        return compute_lam0_seed(
            REPO_ROOT / lam0_cfg["csv_path"],
            date.fromisoformat(str(lam0_cfg["window_start"])),
        )
    raise ValueError(f"unsupported lam0 source: {lam0_cfg}")


def resolve_device(device_cfg: str | None) -> str:
    if device_cfg in (None, "auto"):
        return "cuda" if torch.cuda.is_available() else "cpu"
    if device_cfg == "cuda" and not torch.cuda.is_available():
        print("warning: cuda requested but unavailable; falling back to cpu")
        return "cpu"
    return device_cfg
