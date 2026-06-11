"""Train the MLP point estimator for tau on a cached simulation set."""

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
    p.add_argument("--num-sims", type=int, default=None)
    p.add_argument("--name", default=None)
    args = p.parse_args()

    cfg = load_yaml(args.config)
    device = resolve_device(cfg.get("device"))
    results_dir = Path(args.results_dir) if args.results_dir else make_results_dir()

    from sbi_bayesianreproductionnumber.simulator.io import load_simulated_dataset
    from sbi_bayesianreproductionnumber.training.custom_loops import train_point_estimator

    ds_path = Path(args.dataset_path or cfg["dataset"]["path"])
    if not ds_path.is_absolute():
        ds_path = REPO_ROOT / ds_path
    ds = load_simulated_dataset(ds_path)
    theta, D = ds["theta"], ds["D"]
    if args.num_sims is not None:
        theta = theta[: args.num_sims]
        D = D[: args.num_sims]

    print(f"Training point estimator on {len(theta)} sims  device={device}")
    model = train_point_estimator(
        D, theta[:, 0:1],
        n_epochs=cfg.get("n_epochs", 30),
        lr=cfg.get("lr", 1e-3),
        batch=cfg.get("batch", 256),
        val_frac=cfg.get("val_frac", 0.1),
        device=device,
    )

    name = args.name or cfg["name"]
    ckpt = results_dir / "checkpoints" / f"{name}.pt"
    torch.save({"state_dict": model.state_dict(), "T": D.shape[1],
                "hidden": cfg.get("hidden", 128)}, ckpt)
    dump_config(results_dir, cfg, extras={"script": "train_point_estimator.py",
                                          "checkpoint": str(ckpt),
                                          "dataset_path": str(ds_path),
                                          "num_sims_used": len(theta)})
    print(f"Saved -> {ckpt}")
    print(f"Run dir: {results_dir}")


if __name__ == "__main__":
    main()
