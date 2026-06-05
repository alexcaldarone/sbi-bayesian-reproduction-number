"""Train a flat-MAF SNLE on (tau, log_R0) from a cached simulation set."""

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
    from sbi_bayesianreproductionnumber.training.priors import build_joint_prior
    from sbi_bayesianreproductionnumber.training.sbi_runner import train_snle

    ds_path = Path(args.dataset_path or cfg["dataset"]["path"])
    if not ds_path.is_absolute():
        ds_path = REPO_ROOT / ds_path
    ds = load_simulated_dataset(ds_path)
    theta, D = ds["theta"], ds["D"]
    if args.num_sims is not None:
        theta = theta[: args.num_sims]
        D = D[: args.num_sims]

    pr = cfg["prior"]
    prior = build_joint_prior(
        low_tau2=pr["low_tau2"], high_tau2=pr["high_tau2"],
        log_R0_mean=pr.get("log_R0_mean", 0.0),
        log_R0_sd=pr.get("log_R0_sd", 1.5),
        device=device,
    )

    print(f"Training NLE on {len(theta)} sims  device={device}")
    posterior = train_snle(
        prior, theta, D,
        density_estimator=cfg.get("density_estimator", "maf"),
        training_batch_size=cfg.get("training_batch_size", 50),
        device=device,
    )

    name = args.name or cfg["name"]
    ckpt = results_dir / "checkpoints" / f"{name}.pt"
    torch.save(posterior, ckpt)
    dump_config(results_dir, cfg, extras={"script": "train_nle.py",
                                          "checkpoint": str(ckpt),
                                          "dataset_path": str(ds_path),
                                          "num_sims_used": len(theta)})
    print(f"Saved posterior -> {ckpt}")
    print(f"Run dir: {results_dir}")


if __name__ == "__main__":
    main()
