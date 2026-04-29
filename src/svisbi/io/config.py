from __future__ import annotations

import json
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping

import yaml


def load_config(path: str | Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError(f"Config {path} did not contain a mapping")
    return data


def make_run_dir(config: Mapping[str, Any], config_path: str | Path | None = None) -> Path:
    root = Path(config.get("experiment", {}).get("results_root", "results"))
    model_name = str(config.get("model", {}).get("name", "model"))
    default_run_id = f"{datetime.now().strftime('%Y-%m-%d-%H%M')}-{model_name}"
    run_id = str(config.get("experiment", {}).get("run_id", default_run_id))
    out = root / run_id
    if out.exists() and "run_id" not in config.get("experiment", {}):
        suffix = 1
        while (root / f"{run_id}-{suffix:02d}").exists():
            suffix += 1
        out = root / f"{run_id}-{suffix:02d}"
    out.mkdir(parents=True, exist_ok=True)
    if config_path is not None:
        shutil.copy2(config_path, out / "config.yaml")
    with open(out / "config_resolved.json", "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)
    return out


def write_json(path: str | Path, data: Mapping[str, Any]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def read_json(path: str | Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)
