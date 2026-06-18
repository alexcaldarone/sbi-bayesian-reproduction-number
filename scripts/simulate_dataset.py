"""Generate a simulated-epidemic dataset and persist it to
data/simulated/YYYY-MM-DD-HHMM/{epidemics.csv, metadata.json}.

Driven by a YAML config with a top-level `phase: phase1 | phase2 | phase3` field
that controls which columns are written:

  phase1: tau, log_R0, D_0..D_{T-1}
  phase2: tau, log_R0, L_0..L_{N_DYN-1}, D_0..D_{T-1}    (tau fixed)
  phase3: tau, log_R0, L_0..L_{N_DYN-1}, D_0..D_{T-1}    (tau varies)
"""

from __future__ import annotations

import argparse
import json
import math
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from _common import (
    REPO_ROOT,
    load_yaml,
    make_dataset_dir,
    resolve_lam0,
    seed_all,
)


def _sample_theta(prior_cfg: dict, n: int, phase: str) -> torch.Tensor:
    """Return (N, 2) theta = [tau, log_R0]. tau is fixed (broadcast) if tau_fixed set."""
    log_R0_mean = float(prior_cfg.get("log_R0_mean", 0.0))
    log_R0_sd = float(prior_cfg.get("log_R0_sd", 1.5))
    log_R0 = torch.randn(n) * log_R0_sd + log_R0_mean
    if "tau_fixed" in prior_cfg and prior_cfg["tau_fixed"] is not None:
        tau = torch.full((n,), float(prior_cfg["tau_fixed"]))
    else:
        lo = math.sqrt(prior_cfg["low_tau2"])
        hi = math.sqrt(prior_cfg["high_tau2"])
        tau = torch.rand(n) * (hi - lo) + lo
    return torch.stack([tau, log_R0], dim=1)


def _simulate_rows(theta: torch.Tensor, lam0: float,
                   observation: str, gamma: float | None,
                   keep_L: bool, keep_I: bool, seed: int, log_every: int = 5_000,
                   latent: str = "rw", latent_params: dict | None = None):
    """Loop over theta rows; return (L_stack | None, I_stack | None, D_stack).

    I_stack holds the latent infection trajectory aligned with L (I[K_w:], length
    N_DYN); see W1 (infection-curve target). With latent="ou" the L path is drawn from
    the stationary AR(1) process (driven by latent_params, not by theta).
    """
    from sbi_bayesianreproductionnumber.simulator.constants import K_w
    from sbi_bayesianreproductionnumber.simulator.epidemic import simulate_epidemic

    np.random.seed(seed)
    torch.manual_seed(seed)
    L_list = [] if keep_L else None
    I_list = [] if keep_I else None
    D_list = []
    n = theta.shape[0]
    for i, th in enumerate(theta):
        R_e, I, D = simulate_epidemic(th, lam0,
                                      observation=observation, gamma=gamma,
                                      latent=latent, latent_params=latent_params)
        D_list.append(D)
        if keep_L:
            L_list.append(torch.log(R_e.clamp(min=1e-30)))
        if keep_I:
            I_list.append(I[K_w:])
        if log_every and (i + 1) % log_every == 0:
            print(f"  {i + 1}/{n}")
    D_t = torch.stack(D_list).float()
    L_t = torch.stack(L_list).float() if keep_L else None
    I_t = torch.stack(I_list).float() if keep_I else None
    return L_t, I_t, D_t


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--num-sims", type=int, default=None,
                   help="override config num_sims (for smoke runs)")
    p.add_argument("--out-root", default=None,
                   help="override output root (default: data/simulated/); "
                        "a timestamp subdir is appended")
    p.add_argument("--out-dir", default=None,
                   help="override the full output directory (no timestamp appended)")
    args = p.parse_args()

    cfg = load_yaml(args.config)
    if args.num_sims is not None:
        cfg["num_sims"] = args.num_sims
    seed = int(cfg.get("seed", 0))
    seed_all(seed)

    phase = cfg.get("phase", "phase1")
    if phase not in ("phase1", "phase2", "phase3"):
        raise ValueError(f"unknown phase: {phase}")
    keep_L = phase in ("phase2", "phase3")
    keep_I = bool(cfg.get("store_I", False))  # W1: also record the infection trajectory

    theta = _sample_theta(cfg["prior"], cfg["num_sims"], phase)
    lam0 = resolve_lam0(cfg["lam0"])
    observation = cfg["observation"]
    gamma = cfg.get("gamma")

    # Latent log-R process: "rw" (default, driven by theta) or "ou" (stationary AR(1),
    # driven by latent_params). A string mu ("flat"/"smooth") is resolved to a curve.
    latent = cfg.get("latent", "rw")
    latent_params = cfg.get("latent_params")
    if latent != "rw" and latent_params and isinstance(latent_params.get("mu"), str):
        from sbi_bayesianreproductionnumber.simulator.constants import N_DYN as _N_DYN
        from sbi_bayesianreproductionnumber.simulator.latent_process import prior_mean_curve
        latent_params = dict(latent_params)
        latent_params["mu"] = prior_mean_curve(latent_params["mu"], _N_DYN).tolist()

    print(f"[{phase}] simulating {cfg['num_sims']} {observation} trajectories  "
          f"lam0={lam0:.2f}  latent={latent}  keep_L={keep_L}  keep_I={keep_I}")
    L, I, D = _simulate_rows(theta, lam0, observation, gamma, keep_L, keep_I, seed=seed,
                             latent=latent, latent_params=latent_params)

    # Build DataFrame: tau, log_R0, [L_0..L_{N_DYN-1}], [I_0..I_{N_DYN-1}], D_0..D_{T-1}
    from sbi_bayesianreproductionnumber.simulator.constants import K_m, K_w, N_DYN, T
    columns = ["tau", "log_R0"]
    arrays = [theta[:, 0:1].numpy(), theta[:, 1:2].numpy()]
    if keep_L:
        columns += [f"L_{i}" for i in range(N_DYN)]
        arrays.append(L.numpy())
    if keep_I:
        columns += [f"I_{i}" for i in range(N_DYN)]
        arrays.append(I.numpy())
    columns += [f"D_{i}" for i in range(T)]
    arrays.append(D.numpy())
    data = np.concatenate(arrays, axis=1)
    df = pd.DataFrame(data, columns=columns)

    if args.out_dir:
        out_dir = Path(args.out_dir)
        if not out_dir.is_absolute():
            out_dir = REPO_ROOT / out_dir
        out_dir.mkdir(parents=True, exist_ok=True)
    else:
        out_root = args.out_root or "data/simulated"
        out_dir = make_dataset_dir(out_root)
    csv_path = out_dir / "epidemics.csv"
    df.to_csv(csv_path, index=False)

    metadata = {
        "name": cfg.get("name", phase),
        "phase": phase,
        "schema_version": 2,
        "store_I": keep_I,
        "latent": latent,
        "latent_params": latent_params,
        "observation": observation,
        "gamma": gamma,
        "num_sims": int(cfg["num_sims"]),
        "seed": seed,
        "prior": cfg["prior"],
        "lam0_seed": lam0,
        "lam0_source": cfg["lam0"],
        "T": T,
        "K_w": K_w,
        "K_m": K_m,
        "N_DYN": N_DYN,
        "created_at": datetime.now().isoformat(),
    }
    with (out_dir / "metadata.json").open("w") as f:
        json.dump(metadata, f, indent=2, default=str)

    print(f"\nWrote {csv_path}  ({df.shape[0]} rows × {df.shape[1]} cols)")
    print(f"Wrote {out_dir / 'metadata.json'}")
    print(f"\nDataset directory:\n  {out_dir}")
    print(f"\nTo use this dataset for training, set `dataset.path` in your "
          f"training config to:\n  {out_dir.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
