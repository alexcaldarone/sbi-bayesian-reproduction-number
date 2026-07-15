"""Train one LI neural posterior on a fixed-width rolling crop dataset.

The dataset metadata defines the window width and retained stable-day region;
the same entry point is used for the W=42, 70, and 100 ablation.
"""

from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path
import time

import torch
from torch.utils.data import DataLoader, TensorDataset

from scripts._common import dump_config, make_results_dir, resolve_device, seed_all
from scripts._rolling_window_common import load_crop_split, load_dataset_metadata
from sbi_bayesianreproductionnumber.models.estimators import JointLISequenceEstimator
from sbi_bayesianreproductionnumber.models.sbi import LIFlowMatchingPosterior
from sbi_bayesianreproductionnumber.models.sbi.li_factory import build_li_flow
from sbi_bayesianreproductionnumber.simulator.latent_process import prior_mean_curve
from sbi_bayesianreproductionnumber.training.custom_loops import train_flow

MODEL_KINDS = ("flow_matching", "discrete_nf", "ar_li", "transformer_ar_li")


def _train_flow_matching(model, train, validation, args, device):
    L, I, D = train["L"], train["I"], train["D"]
    mask = torch.ones_like(L, dtype=torch.bool)
    model.fit_standardizer(L.to(device), I.to(device), mask.to(device))
    loader = DataLoader(
        TensorDataset(L, I, D), batch_size=args.batch_size, shuffle=True
    )
    val_L, val_I, val_D = validation["L"], validation["I"], validation["D"]
    val_mask = torch.ones_like(val_L, dtype=torch.bool, device=device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    for epoch in range(args.n_epochs):
        model.train()
        total = 0.0
        seen = 0
        for batch_L, batch_I, batch_D in loader:
            batch_L = batch_L.to(device)
            batch_I = batch_I.to(device)
            batch_D = batch_D.to(device)
            theta_mask = torch.ones_like(batch_L, dtype=torch.bool)
            d_mask = torch.ones_like(batch_D, dtype=torch.bool)
            loss = model.loss(batch_L, batch_I, batch_D, theta_mask, d_mask)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += float(loss.detach()) * batch_L.shape[0]
            seen += batch_L.shape[0]
        model.eval()
        with torch.no_grad():
            val_loss = model.loss(
                val_L.to(device),
                val_I.to(device),
                val_D.to(device),
                val_mask,
                torch.ones_like(val_D, dtype=torch.bool, device=device),
            )
        print(
            f"epoch {epoch + 1}/{args.n_epochs} "
            f"train_FM={total / max(seen, 1):.4f} val_FM={float(val_loss):.4f}"
        )
    return model.eval()


def run(args) -> Path:
    run_started = time.perf_counter()
    seed_all(args.seed)
    device = resolve_device(args.device)
    dataset_started = time.perf_counter()
    metadata = load_dataset_metadata(args.dataset)
    train = load_crop_split(args.dataset, "train")
    validation = load_crop_split(args.dataset, "validation")
    dataset_loading_seconds = time.perf_counter() - dataset_started
    W = int(metadata["window_size"])
    k_m = int(metadata["k_m"])
    n_dyn = int(metadata["n_dyn"])
    if train["D"].shape[1] != W or train["L"].shape[1] != n_dyn:
        raise ValueError("dataset tensor geometry disagrees with metadata")
    out_dir = make_results_dir(
        root="results/rolling_window_training",
        suffix=f"{args.model}{('-' + args.tag) if args.tag else ''}",
    )

    ckpt_path: Path
    training_started = time.perf_counter()
    if args.model == "flow_matching":
        ctor = {
            "d_model": args.d_model,
            "n_heads": args.n_heads,
            "n_encoder_layers": args.n_encoder_layers,
            "n_vector_layers": args.n_vector_layers,
            "dim_feedforward": args.dim_feedforward,
            "dropout": args.dropout,
            "k_m": k_m,
        }
        model = LIFlowMatchingPosterior(**ctor).to(device)
        model = _train_flow_matching(model, train, validation, args, device)
        ckpt_path = out_dir / "checkpoints" / "flow_matching.pt"
        torch.save({
            "state_dict": model.state_dict(),
            "method": "li_flow_matching",
            "ctor": ctor,
            "observation_length": W,
            "n_dyn": n_dyn,
            "dataset": str(Path(args.dataset).resolve()),
        }, ckpt_path)
    elif args.model in {"ar_li", "transformer_ar_li"}:
        if args.model == "ar_li":
            method = "li_flow"
            ctor = {
                "lstm_hidden": args.lstm_hidden,
                "gru_hidden": args.gru_hidden,
                "n_dyn": n_dyn,
            }
        else:
            method = "li_transformer_flow"
            ctor = {
                "d_model": args.d_model,
                "n_heads": args.n_heads,
                "n_encoder_layers": args.n_encoder_layers,
                "n_cross_layers": args.n_cross_layers,
                "dim_feedforward": args.dim_feedforward,
                "dropout": args.dropout,
                "use_delay_bias": True,
                "gru_hidden": args.gru_hidden,
                "use_latent_self_attention": False,
                "observation_length": W,
                "k_m": k_m,
                "n_dyn": n_dyn,
            }
        model = build_li_flow(method, ctor).to(device)
        model = train_flow(
            model,
            (train["L"], train["I"]),
            train["D"],
            n_epochs=args.n_epochs,
            lr=args.lr_ar,
            batch=args.batch_size,
            device=device,
            validation_data=(
                (validation["L"], validation["I"]), validation["D"]
            ),
        ).eval()
        ckpt_path = out_dir / "checkpoints" / f"{args.model}.pt"
        torch.save({
            "state_dict": model.state_dict(),
            "method": method,
            "ctor": ctor,
            "observation_length": W,
            "n_dyn": n_dyn,
            "dataset": str(Path(args.dataset).resolve()),
        }, ckpt_path)
    else:
        sim = metadata["simulator"]
        mu = prior_mean_curve("flat", n_dyn)
        estimator = JointLISequenceEstimator(
            phi=float(sim["phi"]),
            sigma=float(sim["sigma"]),
            mean_kind="flat",
            mu=mu,
            density_estimator=args.density_estimator,
            summary_dim=args.summary_dim,
            cnn_branch_channels=args.cnn_branch_channels,
            lstm_hidden=args.lstm_hidden,
            lstm_layers=args.lstm_layers,
            hidden_features=args.hidden_features,
            num_transforms=args.num_transforms,
            device=device,
            n_dyn=n_dyn,
        )
        estimator.fit(
            train["L"],
            train["I"],
            train["D"],
            training_batch_size=args.batch_size,
            learning_rate=args.lr,
            stop_after_epochs=args.stop_after_epochs,
            max_num_epochs=args.max_num_epochs,
            show_train_summary=True,
        )
        ckpt_path = out_dir / "checkpoints" / "discrete_nf.pkl"
        with ckpt_path.open("wb") as f:
            pickle.dump(estimator.posterior, f)
        sidecar = {
            "method": "discrete_nf",
            "observation_length": W,
            "k_m": k_m,
            "n_dyn": n_dyn,
            "dataset": str(Path(args.dataset).resolve()),
        }
        ckpt_path.with_suffix(".json").write_text(json.dumps(sidecar, indent=2))

    training_seconds = time.perf_counter() - training_started
    dump_config(out_dir, vars(args), extras={
        "checkpoint": str(ckpt_path),
        "geometry": {"observation_length": W, "k_m": k_m, "n_dyn": n_dyn},
        "dataset_metadata": metadata,
        "dataset_loading_seconds": float(dataset_loading_seconds),
        "training_seconds": float(training_seconds),
        "total_seconds": float(time.perf_counter() - run_started),
    })
    print(f"saved {args.model} checkpoint -> {ckpt_path}")
    return ckpt_path


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", required=True)
    p.add_argument("--model", choices=MODEL_KINDS, required=True)
    p.add_argument("--device", default="auto")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--tag", default="")
    p.add_argument("--n-epochs", type=int, default=50)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--lr-ar", type=float, default=1e-3)
    p.add_argument("--d-model", type=int, default=128)
    p.add_argument("--n-heads", type=int, default=4)
    p.add_argument("--n-encoder-layers", type=int, default=2)
    p.add_argument("--n-vector-layers", type=int, default=3)
    p.add_argument("--n-cross-layers", type=int, default=2)
    p.add_argument("--dim-feedforward", type=int, default=256)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--lstm-hidden", type=int, default=128)
    p.add_argument("--lstm-layers", type=int, default=2)
    p.add_argument("--gru-hidden", type=int, default=128)
    p.add_argument("--density-estimator", choices=("nsf", "maf"), default="nsf")
    p.add_argument("--summary-dim", type=int, default=128)
    p.add_argument("--cnn-branch-channels", type=int, default=32)
    p.add_argument("--hidden-features", type=int, default=128)
    p.add_argument("--num-transforms", type=int, default=8)
    p.add_argument("--stop-after-epochs", type=int, default=30)
    p.add_argument("--max-num-epochs", type=int, default=2147483647)
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    if args.smoke:
        args.n_epochs = 1
        args.batch_size = min(args.batch_size, 4)
        args.d_model = 8
        args.n_heads = 2
        args.n_encoder_layers = 1
        args.n_vector_layers = 1
        args.n_cross_layers = 1
        args.dim_feedforward = 16
        args.dropout = 0.0
        args.lstm_hidden = 4
        args.gru_hidden = 4
        args.summary_dim = 8
        args.cnn_branch_channels = 2
        args.hidden_features = 8
        args.num_transforms = 2
        args.stop_after_epochs = 1
        args.max_num_epochs = 1
    run(args)


if __name__ == "__main__":
    main()
