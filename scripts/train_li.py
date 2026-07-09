"""Joint amortised inference of the latent log-R path L AND the latent infection
trajectory I, using LIFlow.

Loads a dataset directory produced by scripts/simulate_dataset.py with `store_I: true`
(so the CSV carries I_* columns) and trains the (L, I) flow.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from _common import (
    REPO_ROOT,
    dump_config,
    load_yaml,
    make_results_dir,
    resolve_device,
)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--results-dir", default=None)
    p.add_argument("--dataset-path", default=None)
    p.add_argument("--num-sims", type=int, default=None,
                   help="truncate the loaded dataset (for smoke runs)")
    p.add_argument("--name", default=None)
    args = p.parse_args()

    cfg = load_yaml(args.config)
    device = resolve_device(cfg.get("device"))
    results_dir = Path(args.results_dir) if args.results_dir else make_results_dir()

    from sbi_bayesianreproductionnumber.simulator.io import load_simulated_dataset

    ds_path = Path(args.dataset_path or cfg["dataset"]["path"])
    if not ds_path.is_absolute():
        ds_path = REPO_ROOT / ds_path
    ds = load_simulated_dataset(ds_path)
    assert ds["L"] is not None, "dataset missing L columns"
    assert ds["I"] is not None, "dataset missing I columns (regenerate with store_I: true)"

    L, I, D = ds["L"], ds["I"], ds["D"]
    if args.num_sims is not None:
        L, I, D = L[: args.num_sims], I[: args.num_sims], D[: args.num_sims]
    L, I, D = L.to(device), I.to(device), D.to(device)
    lam0 = ds["lam0_seed"]

    print(f"Loaded {len(L)} (L, I, D) trajectories from {ds_path}  lam0={lam0:.2f}")

    name = args.name or cfg["name"]

    from sbi_bayesianreproductionnumber.models.sbi.li_factory import (
        build_li_flow,
        li_ctor_from_config,
    )
    from sbi_bayesianreproductionnumber.training.custom_loops import train_flow

    method, ctor = li_ctor_from_config(cfg)
    model = build_li_flow(method, ctor).to(device)
    model = train_flow(
        model, (L, I), D,
        n_epochs=cfg.get("n_epochs", 20),
        lr=cfg.get("lr", 1e-3),
        batch=cfg.get("batch", 12),
        device=device,
    )
    ckpt = results_dir / "checkpoints" / f"{name}.pt"
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "method": method, "ctor": ctor}, ckpt)

    dump_config(results_dir, cfg, extras={"script": "train_li.py",
                                          "method": method,
                                          "checkpoint": str(ckpt),
                                          "dataset_path": str(ds_path),
                                          "lam0_seed": lam0,
                                          "num_sims_used": int(L.shape[0])})
    print(f"Saved -> {ckpt}")
    print(f"Run dir: {results_dir}")


if __name__ == "__main__":
    main()
