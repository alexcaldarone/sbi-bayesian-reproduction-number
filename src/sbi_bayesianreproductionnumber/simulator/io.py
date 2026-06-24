"""Load a simulated-epidemic dataset directory written by scripts/simulate_dataset.py.

Layout:
    <dir>/
        epidemics.csv     # one row per simulated epidemic
        metadata.json     # hyperparameters + lam0_seed

CSV columns:
    base:           tau2, log_R0, L_0..L_{N_DYN-1}, D_0..D_{T-1}
    + I (store_I):  tau2, log_R0, L_0..L_{N_DYN-1}, I_0..I_{N_DYN-1}, D_0..D_{T-1}

`tau2` is the random-walk innovation variance τ² (the simulator consumes τ = sqrt(τ²)).
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import torch


def load_simulated_dataset(dir_path: str | Path) -> dict:
    """Read a timestamped simulated-dataset dir; return tensors + metadata.

    Returns a dict with keys:
        theta:      Tensor (N, 2)        — columns [tau2, log_R0]
        L:          Tensor (N, N_DYN) | None  — present iff CSV has L_* columns
        I:          Tensor (N, N_DYN) | None  — present iff CSV has I_* columns
        D:          Tensor (N, T)
        lam0_seed:  float
        metadata:   dict (the parsed metadata.json)
    """
    dir_path = Path(dir_path)
    csv_path = dir_path / "epidemics.csv"
    meta_path = dir_path / "metadata.json"
    if not csv_path.exists():
        raise FileNotFoundError(f"{csv_path} not found")
    if not meta_path.exists():
        raise FileNotFoundError(f"{meta_path} not found")

    df = pd.read_csv(csv_path)
    with meta_path.open() as f:
        metadata = json.load(f)

    cols = list(df.columns)
    theta_cols = ["tau2", "log_R0"]
    L_cols = [c for c in cols if c.startswith("L_")]
    I_cols = [c for c in cols if c.startswith("I_")]
    D_cols = [c for c in cols if c.startswith("D_")]
    missing = [c for c in theta_cols if c not in cols]
    if missing or not D_cols:
        raise ValueError(f"unexpected schema in {csv_path}: cols={cols}")

    theta = torch.tensor(df[theta_cols].to_numpy(), dtype=torch.float32)
    D = torch.tensor(df[D_cols].to_numpy(), dtype=torch.float32)
    L = (torch.tensor(df[L_cols].to_numpy(), dtype=torch.float32)
         if L_cols else None)
    I = (torch.tensor(df[I_cols].to_numpy(), dtype=torch.float32)
         if I_cols else None)

    lam0_seed = float(metadata["lam0_seed"])
    return {"theta": theta, "L": L, "I": I, "D": D,
            "lam0_seed": lam0_seed, "metadata": metadata}
