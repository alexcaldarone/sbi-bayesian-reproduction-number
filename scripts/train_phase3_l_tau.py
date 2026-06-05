"""Phase 3: amortised joint (L, tau) inference.

Loads a Phase 3 dataset directory (produced by scripts/simulate_dataset.py with
`phase: phase3`), then trains either Variant A (SNPE on flat 128-dim joint) or
Variant B (custom joint AR flow), depending on `method:` in the training config.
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
    from sbi_bayesianreproductionnumber.training.priors import build_L_tau_prior
    from sbi_bayesianreproductionnumber.training.simulate_dataset import stack_joint_L_tau

    ds_path = Path(args.dataset_path or cfg["dataset"]["path"])
    if not ds_path.is_absolute():
        ds_path = REPO_ROOT / ds_path
    ds = load_simulated_dataset(ds_path)
    assert ds["metadata"]["phase"] == "phase3", \
        f"expected phase3 dataset, got {ds['metadata']['phase']}"
    assert ds["L"] is not None, "phase3 dataset missing L columns"

    theta = ds["theta"]
    L = ds["L"]
    D = ds["D"]
    if args.num_sims is not None:
        theta = theta[: args.num_sims]
        L = L[: args.num_sims]
        D = D[: args.num_sims]

    tau = theta[:, 0]
    joint = stack_joint_L_tau(L, tau).to(device)
    D = D.to(device)
    lam0 = ds["lam0_seed"]

    print(f"Loaded {len(L)} phase3 trajectories from {ds_path}  lam0={lam0:.2f}")

    lt_pr = cfg["L_tau_prior"]
    prior_full = build_L_tau_prior(
        L_sd=lt_pr.get("L_sd", 1.5),
        low_tau=lt_pr["low_tau"], high_tau=lt_pr["high_tau"],
        device=device,
    )

    method = cfg["method"]
    name = args.name or cfg["name"]

    if method == "npe":
        from sbi_bayesianreproductionnumber.models.sbi import EpidemicEmbedding
        from sbi_bayesianreproductionnumber.training.sbi_runner import train_snpe

        emb_cfg = cfg["embedding"]
        embedding = EpidemicEmbedding(
            summary_dim=emb_cfg["summary_dim"],
            cnn_branch_channels=emb_cfg.get("cnn_branch_channels", 32),
            lstm_hidden=emb_cfg.get("lstm_hidden", 128),
            lstm_layers=emb_cfg.get("lstm_layers", 2),
            bidirectional=emb_cfg.get("bidirectional", True),
        ).to(device)
        posterior = train_snpe(
            prior_full, joint, D,
            density_estimator=cfg["density_estimator"],
            embedding_net=embedding,
            hidden_features=cfg["hidden_features"],
            num_transforms=cfg["num_transforms"],
            training_batch_size=cfg["training_batch_size"],
            device=device,
        )
        ckpt = results_dir / "checkpoints" / f"{name}.pt"
        torch.save(posterior, ckpt)

    elif method == "ar_l_tau_flow":
        from sbi_bayesianreproductionnumber.models.sbi import AutoRegressiveLTauFlow
        from sbi_bayesianreproductionnumber.training.custom_loops import train_artau_flow

        model = AutoRegressiveLTauFlow(
            lstm_hidden=cfg.get("lstm_hidden", 128),
            gru_hidden=cfg.get("gru_hidden", 128),
        ).to(device)
        model = train_artau_flow(
            model, joint, D,
            n_epochs=cfg.get("n_epochs", 20),
            lr=cfg.get("lr", 1e-3),
            batch=cfg.get("batch", 128),
            device=device,
        )
        ckpt = results_dir / "checkpoints" / f"{name}.pt"
        torch.save({"state_dict": model.state_dict(),
                    "ctor": {"lstm_hidden": cfg.get("lstm_hidden", 128),
                             "gru_hidden": cfg.get("gru_hidden", 128)}}, ckpt)
    else:
        raise ValueError(f"unknown phase3 method: {method}")

    dump_config(results_dir, cfg, extras={"script": "train_phase3_l_tau.py",
                                          "checkpoint": str(ckpt),
                                          "dataset_path": str(ds_path),
                                          "lam0_seed": lam0,
                                          "num_sims_used": int(L.shape[0])})
    print(f"Saved -> {ckpt}")
    print(f"Run dir: {results_dir}")


if __name__ == "__main__":
    main()
