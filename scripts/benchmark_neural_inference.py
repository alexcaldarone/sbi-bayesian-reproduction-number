#!/usr/bin/env python3
"""Time posterior sampling for the three neural models used in the paper.

The benchmark uses the same fixed-length detection series for every model.  Model
loading, warm-up, plotting, and file I/O are excluded from the reported times.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import platform
import sys
import time

import numpy as np
import pandas as pd
import torch


REPO_ROOT = Path(__file__).resolve().parents[1]
SRC = REPO_ROOT / "src"
for path in (SRC, REPO_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from scripts._posterior_models import LoadedModel, load_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True,
                        help="directory containing one <dataset>/D.csv per series")
    parser.add_argument("--cnn-checkpoint", type=Path, required=True)
    parser.add_argument("--transformer-checkpoint", type=Path, required=True)
    parser.add_argument("--cfm-checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--n-datasets", type=int, default=30)
    parser.add_argument("--n-post", type=int, default=1000)
    parser.add_argument("--repetitions", type=int, default=10)
    parser.add_argument("--n-ode-steps", type=int, default=100)
    parser.add_argument("--sample-batch", type=int, default=128)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=20260721)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.smoke:
        args.n_datasets = min(args.n_datasets, 1)
        args.n_post = min(args.n_post, 2)
        args.repetitions = 1
        args.n_ode_steps = min(args.n_ode_steps, 2)
    return args


def load_detections(input_dir: Path, n_datasets: int) -> tuple[torch.Tensor, list[str]]:
    paths = sorted(input_dir.glob("*/D.csv"))
    if len(paths) < n_datasets:
        raise ValueError(f"requested {n_datasets} datasets, found {len(paths)} in {input_dir}")

    arrays: list[np.ndarray] = []
    labels: list[str] = []
    for path in paths[:n_datasets]:
        frame = pd.read_csv(path)
        if frame.shape[1] != 1:
            raise ValueError(f"expected one detection column in {path}, got {frame.shape[1]}")
        arrays.append(frame.iloc[:, 0].to_numpy(dtype=np.float32))
        labels.append(path.parent.name)

    lengths = {array.size for array in arrays}
    if len(lengths) != 1:
        raise ValueError(f"all benchmark inputs must have the same length, got {sorted(lengths)}")
    return torch.from_numpy(np.stack(arrays)), labels


def synchronize(device: str) -> None:
    if device.startswith("cuda"):
        torch.cuda.synchronize()


@torch.inference_mode()
def sample(model: LoadedModel, detection: torch.Tensor, n_post: int,
           n_ode_steps: int, sample_batch: int) -> None:
    detection = detection.to(model.device)
    if model.kind == "flow_matching":
        model.obj.sample(
            detection, n_post, n_steps=n_ode_steps, max_batch=sample_batch,
        )
    else:
        model.obj.sample((n_post,), x=detection, show_progress_bars=False)


def benchmark(model: LoadedModel, detections: torch.Tensor, args: argparse.Namespace) -> list[float]:
    sample(model, detections[0], min(2, args.n_post), args.n_ode_steps, args.sample_batch)
    synchronize(model.device)

    elapsed: list[float] = []
    for repetition in range(args.repetitions):
        synchronize(model.device)
        started = time.perf_counter()
        for detection in detections:
            sample(model, detection, args.n_post, args.n_ode_steps, args.sample_batch)
        synchronize(model.device)
        seconds = time.perf_counter() - started
        elapsed.append(seconds)
        print(f"  repetition {repetition + 1}/{args.repetitions}: {seconds:.3f} s")
    return elapsed


def hardware(device: str) -> dict:
    result = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "hostname": platform.node(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda_version": torch.version.cuda,
        "device": device,
        "gpu_name": None,
        "gpu_memory_gib": None,
    }
    if device.startswith("cuda"):
        properties = torch.cuda.get_device_properties(torch.cuda.current_device())
        result["gpu_name"] = properties.name
        result["gpu_memory_gib"] = properties.total_memory / (1024 ** 3)
    return result


def main() -> None:
    args = parse_args()
    device = "cuda" if args.device == "auto" and torch.cuda.is_available() else args.device
    if device == "auto":
        device = "cpu"
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    detections, labels = load_detections(args.input_dir, args.n_datasets)
    specs = (
        ("bayesflow_cnn_lstm", "discrete_nf", args.cnn_checkpoint),
        ("bayesflow_transformer", "discrete_nf", args.transformer_checkpoint),
        ("cfm", "flow_matching", args.cfm_checkpoint),
    )

    raw_rows: list[dict] = []
    summary_rows: list[dict] = []
    for method, kind, checkpoint in specs:
        if not checkpoint.exists():
            raise FileNotFoundError(checkpoint)
        print(f"\n{method}: loading {checkpoint}")
        model = load_model(kind, str(checkpoint), device, n_steps=args.n_ode_steps)
        times = benchmark(model, detections, args)
        for repetition, seconds in enumerate(times, start=1):
            raw_rows.append({
                "method": method,
                "repetition": repetition,
                "total_seconds": seconds,
                "seconds_per_dataset": seconds / len(detections),
            })
        q25, q75 = np.quantile(times, [0.25, 0.75])
        summary_rows.append({
            "method": method,
            "n_datasets": len(detections),
            "n_posterior_draws": args.n_post,
            "n_ode_steps": args.n_ode_steps if kind == "flow_matching" else None,
            "median_total_seconds": float(np.median(times)),
            "iqr_total_seconds": float(q75 - q25),
            "median_seconds_per_dataset": float(np.median(times) / len(detections)),
        })
        del model
        if device.startswith("cuda"):
            torch.cuda.empty_cache()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(raw_rows).to_csv(args.output_dir / "inference_timings.csv", index=False)
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(args.output_dir / "inference_summary.csv", index=False)
    payload = {
        "config": {key: str(value) if isinstance(value, Path) else value
                   for key, value in vars(args).items()},
        "hardware": hardware(device),
        "datasets": labels,
        "summary": summary_rows,
    }
    (args.output_dir / "inference_benchmark.json").write_text(json.dumps(payload, indent=2))
    print(f"\n{summary.to_string(index=False)}")
    print(f"\nArtifacts: {args.output_dir}")


if __name__ == "__main__":
    main()
