"""Train the FactorizedSequenceEstimator on a (L, τ²) dataset.

The autoregressive factorization p(L, τ² | D) via LTauFlow. The flow state_dict + ctor are
saved to <results>/checkpoints/<name>.pt.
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
    p.add_argument("--num-sims", type=int, default=None)
    p.add_argument("--name", default=None)
    args = p.parse_args()

    cfg = load_yaml(args.config)
    device = resolve_device(cfg.get("device"))
    results_dir = Path(args.results_dir) if args.results_dir else make_results_dir()

    from sbi_bayesianreproductionnumber.models.estimators import FactorizedSequenceEstimator
    from sbi_bayesianreproductionnumber.simulator.io import load_simulated_dataset

    ds_path = Path(args.dataset_path or cfg["dataset"]["path"])
    if not ds_path.is_absolute():
        ds_path = REPO_ROOT / ds_path
    ds = load_simulated_dataset(ds_path)
    assert ds["L"] is not None, "dataset missing L columns"

    L, tau2, D = ds["L"], ds["theta"][:, 0], ds["D"]
    if args.num_sims is not None:
        L, tau2, D = L[: args.num_sims], tau2[: args.num_sims], D[: args.num_sims]
    print(f"Loaded {len(L)} (L, τ², D) trajectories from {ds_path}")

    ctor = {"lstm_hidden": cfg.get("lstm_hidden", 128),
            "gru_hidden": cfg.get("gru_hidden", 128)}
    est = FactorizedSequenceEstimator(device=device, **ctor)
    est.fit(L, tau2, D,
            n_epochs=cfg.get("n_epochs", 20),
            lr=cfg.get("lr", 1e-3),
            batch=cfg.get("batch", 128))

    name = args.name or cfg["name"]
    ckpt = results_dir / "checkpoints" / f"{name}.pt"
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": est.flow.state_dict(), "ctor": ctor}, ckpt)

    dump_config(results_dir, cfg, extras={"script": "train_factorized.py",
                                          "checkpoint": str(ckpt),
                                          "dataset_path": str(ds_path),
                                          "num_sims_used": int(L.shape[0])})
    print(f"Saved -> {ckpt}")
    print(f"Run dir: {results_dir}")


if __name__ == "__main__":
    main()
