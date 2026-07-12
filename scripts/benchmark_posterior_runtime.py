"""Benchmark frozen neural posterior sampling on the Swiss observation window.

The benchmark excludes checkpoint loading and model training. It measures the
wall-clock time required to produce posterior draws for one preprocessed
detection sequence, including transfer of the resulting draws to CPU. CUDA is
synchronized immediately before and after every timed call.

Examples
--------
python -m scripts.benchmark_posterior_runtime \
  --bayesflow-run "CNN-LSTM + MAF=results/..." \
  --flow-matching-run "Direct flow matching=results/..." \
  --sample-counts 100,1000 --repeats 5
"""

from __future__ import annotations

import argparse
import io
import json
import os
import pickle
import platform
import time
from datetime import datetime
from pathlib import Path
from typing import Callable

import pandas as pd
import torch

from scripts._common import REPO_ROOT, resolve_device, seed_all
from scripts.train_sbi_ou import real_ch_observation
from sbi_bayesianreproductionnumber.models.sbi import LIFlowMatchingPosterior


class CPUUnpickler(pickle.Unpickler):
    """Load a posterior pickled from CUDA onto a CPU-only machine."""

    def find_class(self, module: str, name: str):
        if module == "torch.storage" and name == "_load_from_bytes":
            return lambda b: torch.load(
                io.BytesIO(b), map_location="cpu", weights_only=False
            )
        return super().find_class(module, name)


def _repair_legacy_embedding(posterior: object) -> None:
    """Supply attributes introduced after older posteriors were pickled."""
    estimator = getattr(posterior, "posterior_estimator", None)
    if estimator is None:
        return
    for module in estimator.modules():
        name = module.__class__.__name__
        if name == "TransformerEpidemicEmbeddingPerStep" and not hasattr(
            module, "use_latent_self_attention"
        ):
            module.use_latent_self_attention = False
        if name == "TransformerEpidemicEmbedding":
            if not hasattr(module, "num_summary_tokens"):
                module.num_summary_tokens = 1
            if not hasattr(module, "use_latent_self_attention"):
                module.use_latent_self_attention = False


def _parse_labeled_path(spec: str) -> tuple[str, Path]:
    if "=" in spec:
        label, raw_path = spec.split("=", 1)
    else:
        raw_path = spec
        label = Path(raw_path).name
    path = Path(raw_path)
    if not path.is_absolute():
        path = REPO_ROOT / path
    return label.strip(), path


def _sample_counts(text: str) -> list[int]:
    values = sorted(set(int(value) for value in text.split(",") if value.strip()))
    if not values or values[0] < 1:
        raise ValueError("--sample-counts must contain positive integers")
    return values


def _sync(device: str) -> None:
    if device == "cuda":
        torch.cuda.synchronize()


def _load_bayesflow(
    run_or_checkpoint: Path,
    device: str,
    *,
    reject_outside_prior: bool,
) -> tuple[Callable[[torch.Tensor, int], None], Path, float]:
    checkpoint = (
        run_or_checkpoint / "checkpoints" / "posterior.pkl"
        if run_or_checkpoint.is_dir()
        else run_or_checkpoint
    )
    if not checkpoint.exists():
        raise FileNotFoundError(checkpoint)
    start = time.perf_counter()
    with checkpoint.open("rb") as handle:
        posterior = (
            CPUUnpickler(handle).load()
            if device == "cpu"
            else pickle.load(handle)
        )
    _repair_legacy_embedding(posterior)
    posterior.posterior_estimator.to(device).eval()
    posterior._device = torch.device(device)
    _sync(device)
    load_seconds = time.perf_counter() - start

    @torch.inference_mode()
    def sample(D: torch.Tensor, n_samples: int) -> None:
        draws = posterior.sample(
            (n_samples,),
            x=D.to(device),
            show_progress_bars=False,
            reject_outside_prior=reject_outside_prior,
        )
        _ = draws.detach().cpu()

    return sample, checkpoint, load_seconds


def _load_flow_matching(
    run_or_checkpoint: Path,
    device: str,
    *,
    n_steps: int,
    sample_batch: int,
) -> tuple[Callable[[torch.Tensor, int], None], Path, float]:
    checkpoint = (
        run_or_checkpoint / "checkpoints" / "flow_matching_li.pt"
        if run_or_checkpoint.is_dir()
        else run_or_checkpoint
    )
    if not checkpoint.exists():
        raise FileNotFoundError(checkpoint)
    start = time.perf_counter()
    blob = torch.load(checkpoint, map_location=device, weights_only=False)
    model = LIFlowMatchingPosterior(**blob.get("ctor", {})).to(device)
    model.load_state_dict(blob["state_dict"])
    model.eval()
    _sync(device)
    load_seconds = time.perf_counter() - start

    @torch.inference_mode()
    def sample(D: torch.Tensor, n_samples: int) -> None:
        L, I = model.sample(
            D.to(device),
            n_samples,
            n_steps=n_steps,
            max_batch=sample_batch,
        )
        _ = L.detach().cpu(), I.detach().cpu()

    return sample, checkpoint, load_seconds


def _benchmark_model(
    *,
    label: str,
    kind: str,
    checkpoint: Path,
    load_seconds: float,
    sample: Callable[[torch.Tensor, int], None],
    D: torch.Tensor,
    sample_counts: list[int],
    warmup_samples: int,
    repeats: int,
    device: str,
    seed: int,
) -> list[dict[str, object]]:
    if warmup_samples:
        sample(D, warmup_samples)
        _sync(device)
    rows: list[dict[str, object]] = []
    for n_samples in sample_counts:
        for repeat in range(repeats):
            seed_all(seed + repeat)
            _sync(device)
            start = time.perf_counter()
            sample(D, n_samples)
            _sync(device)
            elapsed = time.perf_counter() - start
            rows.append({
                "model": label,
                "kind": kind,
                "checkpoint": str(checkpoint),
                "device": device,
                "observation_length": int(D.numel()),
                "n_samples": n_samples,
                "repeat": repeat,
                "sampling_seconds": elapsed,
                "samples_per_second": n_samples / elapsed,
                "checkpoint_load_seconds": load_seconds,
            })
            print(
                f"[{label}] n={n_samples} repeat={repeat + 1}/{repeats}: "
                f"{elapsed:.4f} s ({n_samples / elapsed:.1f} samples/s)"
            )
    return rows


def run(args: argparse.Namespace) -> Path:
    seed_all(args.seed)
    device = resolve_device(args.device)
    counts = _sample_counts(args.sample_counts)
    holder: dict[str, float] = {}
    D, preprocessing = real_ch_observation(holder)

    timestamp = datetime.now().strftime("%Y-%m-%d-%H%M%S")
    suffix = f"-{args.tag}" if args.tag else ""
    out_dir = (
        Path(args.output_dir)
        if args.output_dir
        else REPO_ROOT / "results" / "runtime_benchmarks" / f"{timestamp}{suffix}"
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, object]] = []
    for spec in args.bayesflow_run:
        label, path = _parse_labeled_path(spec)
        sample, checkpoint, load_seconds = _load_bayesflow(
            path,
            device,
            reject_outside_prior=args.bayesflow_reject_outside_prior,
        )
        rows.extend(_benchmark_model(
            label=label,
            kind="bayesflow",
            checkpoint=checkpoint,
            load_seconds=load_seconds,
            sample=sample,
            D=D,
            sample_counts=counts,
            warmup_samples=args.warmup_samples,
            repeats=args.repeats,
            device=device,
            seed=args.seed,
        ))
    for spec in args.flow_matching_run:
        label, path = _parse_labeled_path(spec)
        sample, checkpoint, load_seconds = _load_flow_matching(
            path,
            device,
            n_steps=args.n_ode_steps,
            sample_batch=args.sample_batch,
        )
        rows.extend(_benchmark_model(
            label=label,
            kind="flow_matching",
            checkpoint=checkpoint,
            load_seconds=load_seconds,
            sample=sample,
            D=D,
            sample_counts=counts,
            warmup_samples=args.warmup_samples,
            repeats=args.repeats,
            device=device,
            seed=args.seed,
        ))
    if not rows:
        raise ValueError("provide at least one --bayesflow-run or --flow-matching-run")

    raw = pd.DataFrame(rows)
    raw.to_csv(out_dir / "runtime_repeats.csv", index=False)
    summary = (
        raw.groupby(["model", "kind", "device", "observation_length", "n_samples"])
        .agg(
            median_seconds=("sampling_seconds", "median"),
            mean_seconds=("sampling_seconds", "mean"),
            sd_seconds=("sampling_seconds", "std"),
            median_samples_per_second=("samples_per_second", "median"),
            repeats=("repeat", "count"),
        )
        .reset_index()
    )
    summary.to_csv(out_dir / "runtime_summary.csv", index=False)
    metadata = {
        "device": device,
        "cuda_device": torch.cuda.get_device_name(0) if device == "cuda" else None,
        "torch_version": torch.__version__,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "observation": "Swiss detections",
        "preprocessing": preprocessing,
        "real_lam0": holder.get("real_lam0"),
        "sample_counts": counts,
        "warmup_samples": args.warmup_samples,
        "repeats": args.repeats,
        "n_ode_steps": args.n_ode_steps,
        "sample_batch": args.sample_batch,
        "bayesflow_reject_outside_prior": args.bayesflow_reject_outside_prior,
        "timed_scope": (
            "posterior sampling for one preprocessed observation, including transfer "
            "of draws to CPU; excludes checkpoint loading, preprocessing, and training"
        ),
    }
    (out_dir / "runtime_metadata.json").write_text(json.dumps(metadata, indent=2))
    print(f"runtime artifacts -> {out_dir}")
    return out_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--bayesflow-run", action="append", default=[],
        help="LABEL=RUN_DIR or LABEL=posterior.pkl; repeat for multiple models",
    )
    parser.add_argument(
        "--flow-matching-run", action="append", default=[],
        help="LABEL=RUN_DIR or LABEL=flow_matching_li.pt; repeat for multiple models",
    )
    parser.add_argument("--sample-counts", default="100,1000,2000")
    parser.add_argument("--warmup-samples", type=int, default=16)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--n-ode-steps", type=int, default=100)
    parser.add_argument("--sample-batch", type=int, default=128)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--tag", default="")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument(
        "--bayesflow-reject-outside-prior",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="retain the ordinary sbi posterior support check during sampling",
    )
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.warmup_samples < 0 or args.repeats < 1:
        parser.error("require --warmup-samples >= 0 and --repeats >= 1")
    if args.n_ode_steps < 1 or args.sample_batch < 1:
        parser.error("require --n-ode-steps >= 1 and --sample-batch >= 1")
    if args.smoke:
        args.sample_counts = "2"
        args.warmup_samples = 1
        args.repeats = 1
        args.n_ode_steps = 1
        args.sample_batch = 2
    run(args)


if __name__ == "__main__":
    main()
