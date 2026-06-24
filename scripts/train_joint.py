"""Train the JointSequenceEstimator (whole sequence at once) on a (L, τ²) dataset.

A single sbi normalizing flow over the flat [L, τ²] target. The trained sbi posterior is
pickled to <results>/checkpoints/<name>.pkl.
"""

from __future__ import annotations

import argparse
import pickle
from pathlib import Path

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

    from sbi_bayesianreproductionnumber.models.estimators import JointSequenceEstimator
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

    emb = cfg.get("embedding", {})
    prior_cfg = cfg.get("L_tau2_prior", {})
    est = JointSequenceEstimator(
        L_sd=prior_cfg.get("L_sd", 1.5),
        tau2_concentration=prior_cfg.get("tau2_concentration", 3.0),
        tau2_rate=prior_cfg.get("tau2_rate", 3e-3),
        density_estimator=cfg.get("density_estimator", "nsf"),
        summary_dim=emb.get("summary_dim", 64),
        lstm_hidden=emb.get("lstm_hidden", 128),
        hidden_features=cfg.get("hidden_features", 50),
        num_transforms=cfg.get("num_transforms", 5),
        device=device,
    )
    est.fit(L, tau2, D, training_batch_size=cfg.get("training_batch_size", 50))

    name = args.name or cfg["name"]
    ckpt = results_dir / "checkpoints" / f"{name}.pkl"
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    with ckpt.open("wb") as f:
        pickle.dump(est.posterior, f)

    dump_config(results_dir, cfg, extras={"script": "train_joint.py",
                                          "checkpoint": str(ckpt),
                                          "dataset_path": str(ds_path),
                                          "num_sims_used": int(L.shape[0])})
    print(f"Saved -> {ckpt}")
    print(f"Run dir: {results_dir}")


if __name__ == "__main__":
    main()
