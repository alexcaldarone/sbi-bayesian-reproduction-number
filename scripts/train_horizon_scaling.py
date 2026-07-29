#!/usr/bin/env python3
"""Train one fixed-horizon BayesFlow or CFM posterior from a frozen dataset."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
import pickle
from pathlib import Path
import time

import torch
from torch.utils.data import DataLoader, TensorDataset

from scripts._common import REPO_ROOT, resolve_device, seed_all
from scripts._horizon_scaling_common import (
    hardware_metadata,
    load_metadata,
    load_split,
    validate_split_geometry,
)
from sbi_bayesianreproductionnumber.models.estimators import JointLISequenceEstimator
from sbi_bayesianreproductionnumber.models.sbi import LIFlowMatchingPosterior
from sbi_bayesianreproductionnumber.simulator.latent_process import prior_mean_curve


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--method", choices=("bayesflow", "cfm"), required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)

    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--effective-batch-size", type=int, default=128)

    parser.add_argument("--summary-dim", type=int, default=128)
    parser.add_argument("--cnn-branch-channels", type=int, default=32)
    parser.add_argument("--lstm-hidden", type=int, default=128)
    parser.add_argument("--lstm-layers", type=int, default=2)
    parser.add_argument("--hidden-features", type=int, default=128)
    parser.add_argument("--num-transforms", type=int, default=8)
    parser.add_argument("--stop-after-epochs", type=int, default=30)
    parser.add_argument("--max-num-epochs", type=int, default=100)

    parser.add_argument("--d-model", type=int, default=128)
    parser.add_argument("--n-heads", type=int, default=4)
    parser.add_argument("--n-encoder-layers", type=int, default=2)
    parser.add_argument("--n-vector-layers", type=int, default=3)
    parser.add_argument("--dim-feedforward", type=int, default=256)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--n-epochs", type=int, default=100)
    parser.add_argument(
        "--physical-batch-size",
        type=int,
        default=0,
        help="CFM microbatch; zero selects a horizon-dependent memory-safe value",
    )
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.effective_batch_size < 1:
        parser.error("--effective-batch-size must be positive")
    if args.d_model % args.n_heads:
        parser.error("--d-model must be divisible by --n-heads")
    if args.smoke:
        args.max_num_epochs = 1
        args.stop_after_epochs = 1
        args.n_epochs = 1
        args.summary_dim = 8
        args.cnn_branch_channels = 2
        args.lstm_hidden = 4
        args.lstm_layers = 1
        args.hidden_features = 8
        args.num_transforms = 2
        args.d_model = 8
        args.n_heads = 2
        args.n_encoder_layers = 1
        args.n_vector_layers = 1
        args.dim_feedforward = 16
        args.dropout = 0.0
        args.effective_batch_size = min(args.effective_batch_size, 4)
        args.physical_batch_size = min(
            args.physical_batch_size or args.effective_batch_size,
            args.effective_batch_size,
        )
    return args


def synchronize(device: str) -> None:
    if device.startswith("cuda"):
        torch.cuda.synchronize()


def reset_peak_memory(device: str) -> None:
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def peak_memory_bytes(device: str) -> int | None:
    if device.startswith("cuda"):
        synchronize(device)
        return int(torch.cuda.max_memory_allocated())
    return None


def parameter_count(module: object) -> int:
    """Count trainable parameters on a module or an sbi posterior."""
    candidates = [
        module,
        getattr(module, "posterior_estimator", None),
        getattr(module, "_neural_net", None),
    ]
    for candidate in candidates:
        if isinstance(candidate, torch.nn.Module):
            return int(sum(p.numel() for p in candidate.parameters() if p.requires_grad))
    raise TypeError(f"could not locate a torch module inside {type(module)!r}")


def automatic_cfm_batch(T: int) -> int:
    if T <= 100:
        return 128
    if T <= 200:
        return 64
    if T <= 308:
        return 32
    if T <= 400:
        return 16
    if T <= 500:
        return 8
    if T <= 750:
        return 4
    return 2


def validation_loss(
    model: LIFlowMatchingPosterior,
    split: dict[str, torch.Tensor],
    *,
    batch_size: int,
    device: str,
) -> float:
    loader = DataLoader(
        TensorDataset(split["L"], split["I"], split["D"]),
        batch_size=batch_size,
        shuffle=False,
    )
    model.eval()
    total = 0.0
    seen = 0
    with torch.no_grad():
        for L, I, D in loader:
            L, I, D = L.to(device), I.to(device), D.to(device)
            theta_mask = torch.ones_like(L, dtype=torch.bool)
            d_mask = torch.ones_like(D, dtype=torch.bool)
            loss = model.loss(L, I, D, theta_mask, d_mask)
            total += float(loss) * L.shape[0]
            seen += L.shape[0]
    return total / max(seen, 1)


def train_cfm(
    model: LIFlowMatchingPosterior,
    train: dict[str, torch.Tensor],
    validation: dict[str, torch.Tensor],
    *,
    physical_batch: int,
    effective_batch: int,
    n_epochs: int,
    learning_rate: float,
    device: str,
) -> list[dict[str, float | int]]:
    if effective_batch % physical_batch:
        raise ValueError("effective CFM batch size must be divisible by physical batch size")
    accumulation = effective_batch // physical_batch
    standardizer_mask = torch.ones_like(train["L"], dtype=torch.bool)
    model.fit_standardizer(train["L"], train["I"], standardizer_mask)

    loader = DataLoader(
        TensorDataset(train["L"], train["I"], train["D"]),
        batch_size=physical_batch,
        shuffle=True,
        pin_memory=device.startswith("cuda"),
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    history: list[dict[str, float | int]] = []
    for epoch in range(n_epochs):
        epoch_started = time.perf_counter()
        model.train()
        optimizer.zero_grad(set_to_none=True)
        total = 0.0
        seen = 0
        pending = 0
        for batch_index, (L, I, D) in enumerate(loader):
            L = L.to(device, non_blocking=True)
            I = I.to(device, non_blocking=True)
            D = D.to(device, non_blocking=True)
            theta_mask = torch.ones_like(L, dtype=torch.bool)
            d_mask = torch.ones_like(D, dtype=torch.bool)
            loss = model.loss(L, I, D, theta_mask, d_mask)
            (loss / accumulation).backward()
            pending += 1
            if pending == accumulation:
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                pending = 0
            total += float(loss.detach()) * L.shape[0]
            seen += L.shape[0]
        if pending:
            # The last accumulation group was divided by the full target group.
            # Correct its gradients before the final optimizer step.
            correction = accumulation / pending
            for parameter in model.parameters():
                if parameter.grad is not None:
                    parameter.grad.mul_(correction)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
        synchronize(device)
        val = validation_loss(
            model, validation, batch_size=physical_batch, device=device
        )
        record = {
            "epoch": epoch + 1,
            "train_loss": total / max(seen, 1),
            "validation_loss": val,
            "seconds": time.perf_counter() - epoch_started,
        }
        history.append(record)
        print(
            f"epoch {epoch + 1}/{n_epochs}: train={record['train_loss']:.5f} "
            f"validation={val:.5f} seconds={record['seconds']:.1f}"
        )
    return history


def run(args: argparse.Namespace) -> Path:
    seed_all(args.seed)
    device = resolve_device(args.device)
    out_dir = args.output_dir.resolve()
    complete = out_dir / "completed.flag"
    if args.resume and complete.exists():
        print(f"training run already complete: {out_dir}")
        return out_dir
    (out_dir / "checkpoints").mkdir(parents=True, exist_ok=True)

    load_started = time.perf_counter()
    metadata = load_metadata(args.dataset)
    train = load_split(args.dataset, "train")
    validation = load_split(args.dataset, "validation")
    validate_split_geometry(train, metadata)
    validate_split_geometry(validation, metadata)
    data_loading_seconds = time.perf_counter() - load_started
    T = int(metadata["T"])
    n_dyn = int(metadata["n_dyn"])
    sim = metadata["simulator"]
    mu = prior_mean_curve(sim["mean_kind"], n_dyn)

    reset_peak_memory(device)
    construction_started = time.perf_counter()
    history: list[dict[str, float | int]] = []
    if args.method == "bayesflow":
        estimator = JointLISequenceEstimator(
            phi=float(sim["phi"]),
            sigma=float(sim["sigma"]),
            mean_kind=sim["mean_kind"],
            mu=mu,
            density_estimator="maf",
            summary_dim=args.summary_dim,
            cnn_branch_channels=args.cnn_branch_channels,
            lstm_hidden=args.lstm_hidden,
            lstm_layers=args.lstm_layers,
            bidirectional=True,
            hidden_features=args.hidden_features,
            num_transforms=args.num_transforms,
            device=device,
            n_dyn=n_dyn,
        )
        model_construction_seconds = time.perf_counter() - construction_started
        synchronize(device)
        training_started = time.perf_counter()
        all_L = torch.cat((train["L"], validation["L"]), dim=0)
        all_I = torch.cat((train["I"], validation["I"]), dim=0)
        all_D = torch.cat((train["D"], validation["D"]), dim=0)
        validation_fraction = validation["D"].shape[0] / all_D.shape[0]
        estimator.fit(
            all_L,
            all_I,
            all_D,
            training_batch_size=args.effective_batch_size,
            learning_rate=args.learning_rate,
            validation_fraction=validation_fraction,
            stop_after_epochs=args.stop_after_epochs,
            max_num_epochs=args.max_num_epochs,
            clip_max_norm=5.0,
            show_train_summary=not args.smoke,
        )
        synchronize(device)
        training_seconds = time.perf_counter() - training_started
        posterior = estimator.posterior
        n_parameters = parameter_count(posterior)
        checkpoint = out_dir / "checkpoints" / "posterior.pkl"
        with checkpoint.open("wb") as handle:
            pickle.dump(posterior, handle)
        sidecar = {
            "method": "discrete_nf",
            "architecture": "bayesflow_cnn_lstm_maf",
            "observation_length": T,
            "n_dyn": n_dyn,
            "k_m": int(metadata["k_m"]),
            "dataset": str(args.dataset.resolve()),
        }
        checkpoint.with_suffix(".json").write_text(json.dumps(sidecar, indent=2))
        physical_batch = args.effective_batch_size
        accumulation_steps = 1
    else:
        ctor = {
            "d_model": args.d_model,
            "n_heads": args.n_heads,
            "n_encoder_layers": args.n_encoder_layers,
            "n_vector_layers": args.n_vector_layers,
            "dim_feedforward": args.dim_feedforward,
            "dropout": args.dropout,
            "k_m": int(metadata["k_m"]),
        }
        model = LIFlowMatchingPosterior(**ctor).to(device)
        model_construction_seconds = time.perf_counter() - construction_started
        physical_batch = args.physical_batch_size or automatic_cfm_batch(T)
        physical_batch = min(physical_batch, args.effective_batch_size)
        accumulation_steps = math.ceil(args.effective_batch_size / physical_batch)
        if args.effective_batch_size % physical_batch:
            raise ValueError(
                "automatic/explicit physical batch must divide effective batch exactly"
            )
        synchronize(device)
        training_started = time.perf_counter()
        history = train_cfm(
            model,
            train,
            validation,
            physical_batch=physical_batch,
            effective_batch=args.effective_batch_size,
            n_epochs=args.n_epochs,
            learning_rate=args.learning_rate,
            device=device,
        )
        synchronize(device)
        training_seconds = time.perf_counter() - training_started
        n_parameters = parameter_count(model)
        checkpoint = out_dir / "checkpoints" / "flow_matching_li.pt"
        torch.save(
            {
                "state_dict": model.state_dict(),
                "method": "li_flow_matching",
                "architecture": "fixed_horizon_cfm",
                "ctor": ctor,
                "observation_length": T,
                "n_dyn": n_dyn,
                "dataset": str(args.dataset.resolve()),
            },
            checkpoint,
        )

    peak_bytes = peak_memory_bytes(device)
    payload = {
        "experiment": "fixed_horizon_scaling",
        "method": args.method,
        "seed": args.seed,
        "T": T,
        "n_dyn": n_dyn,
        "target_dim": 2 * n_dyn,
        "dataset": str(args.dataset.resolve()),
        "checkpoint": str(checkpoint.resolve()),
        "simulator": sim,
        "training": {
            "n_train": int(train["D"].shape[0]),
            "n_validation": int(validation["D"].shape[0]),
            "learning_rate": args.learning_rate,
            "physical_batch_size": physical_batch,
            "effective_batch_size": args.effective_batch_size,
            "gradient_accumulation_steps": accumulation_steps,
            "validation_scheme": (
                "sbi_random_split_of_frozen_pool"
                if args.method == "bayesflow"
                else "explicit_frozen_validation_split"
            ),
            "max_num_epochs": args.max_num_epochs if args.method == "bayesflow" else args.n_epochs,
            "stop_after_epochs": args.stop_after_epochs if args.method == "bayesflow" else None,
        },
        "timing": {
            "data_loading_seconds": data_loading_seconds,
            "model_construction_seconds": model_construction_seconds,
            "training_seconds": training_seconds,
        },
        "trainable_parameters": n_parameters,
        "peak_gpu_memory_bytes": peak_bytes,
        "history": history,
        "hardware": hardware_metadata(device),
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    (out_dir / "training_metrics.json").write_text(json.dumps(payload, indent=2))
    (out_dir / "config.json").write_text(json.dumps({**vars(args), **sim}, indent=2, default=str))
    complete.write_text("complete\n")
    print(f"saved {args.method} fixed-horizon run -> {out_dir}")
    return out_dir


def main() -> None:
    run(parse_args())


if __name__ == "__main__":
    main()
