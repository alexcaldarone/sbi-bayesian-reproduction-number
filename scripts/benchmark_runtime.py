#!/usr/bin/env python3
"""Benchmark simulation, amortized inference, and completed MCMC fits.

The benchmark deliberately separates *one-off* costs (simulation and neural training)
from per-dataset posterior sampling.  Neural inference is measured after a warm-up and
over repeated batches of the same 25 datasets; plotting and serialization are excluded.
MCMC timings are read from the metadata emitted by ``run_mcmc_reference.R``.  Thus the
script can be run after an array job without rerunning expensive chains.

Examples
--------
    PYTHONPATH=src:. python scripts/benchmark_runtime.py \
      --bayesflow-checkpoint results/<sbi-run>/checkpoints/posterior.pkl \
      --flow-matching-checkpoint results/<fm-run>/checkpoints/flow_matching_li.pt \
      --mcmc-root results/final_intervention/mcmc \
      --output-dir results/runtime_benchmark

For training times, point ``--training-metadata`` at the corresponding metrics JSON
files (the training scripts now record ``timing.training_seconds``), or pass an explicit
``--training-seconds`` value.  The output includes the amortization break-even number
when both a neural training time and an MCMC per-dataset time are available.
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
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts._posterior_models import LoadedModel, load_model, validate_training_config
from sbi_bayesianreproductionnumber.simulator.constants import K_m, T
from sbi_bayesianreproductionnumber.simulator.latent_process import prior_mean_curve
from sbi_bayesianreproductionnumber.training.simulate_dataset import simulate_L_I_D_batch


METHOD_LABELS = {
    "bayesflow": "BayesFlow CNN-LSTM + MAF",
    "flow_matching": "direct flow matching",
}


def _sync(device: str) -> None:
    if str(device).startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()


def _summary(values: list[float] | np.ndarray) -> dict[str, float]:
    values = np.asarray(values, dtype=float)
    return {
        "median_seconds": float(np.median(values)),
        "iqr_seconds": float(np.quantile(values, 0.75) - np.quantile(values, 0.25)),
        "min_seconds": float(np.min(values)),
        "max_seconds": float(np.max(values)),
        "n_repetitions": int(values.size),
    }


def simulate_inputs(args: argparse.Namespace) -> tuple[torch.Tensor, dict]:
    """Generate paired D inputs and report generation timing."""
    timings = []
    D = None
    mu = prior_mean_curve(args.mean_kind, T + K_m - 1)
    for repetition in range(args.simulation_repetitions):
        started = time.perf_counter()
        _, _, candidate = simulate_L_I_D_batch(
            torch.zeros(args.n_datasets, 2), args.lam0,
            observation=args.observation, gamma=args.gamma,
            seed=args.seed + repetition, latent="ou",
            latent_params={"phi": args.phi, "sigma": args.sigma, "mu": mu},
            log_every=0,
        )
        elapsed = time.perf_counter() - started
        timings.append(elapsed)
        if D is None:
            D = candidate
    assert D is not None
    summary = _summary(timings)
    summary.update({
        "n_datasets": args.n_datasets,
        "datasets_per_second": float(args.n_datasets / summary["median_seconds"]),
        "T": int(D.shape[-1]),
        "mean_kind": args.mean_kind,
    })
    return D.float(), summary


@torch.no_grad()
def benchmark_neural(model: LoadedModel, D: torch.Tensor, args: argparse.Namespace) -> dict:
    """Measure repeated posterior sampling for one frozen model."""
    D = D.to(model.device)
    # Warm up kernels, lazy modules, and CUDA allocators.  The warm-up is excluded.
    _ = model.obj
    if model.kind == "flow_matching":
        model.obj.sample(D[0], min(2, args.n_post), n_steps=args.n_ode_steps,
                         max_batch=min(2, args.n_post))
    elif model.kind in {"ar_li", "transformer_ar_li"}:
        model.obj.sample(min(2, args.n_post), D[0])
    else:
        model.obj.sample((min(2, args.n_post),), x=D[0], show_progress_bars=False)
    _sync(model.device)

    elapsed = []
    for _ in range(args.repetitions):
        _sync(model.device)
        started = time.perf_counter()
        for dataset_index in range(args.n_datasets):
            if model.kind == "flow_matching":
                model.obj.sample(D[dataset_index], args.n_post,
                                 n_steps=args.n_ode_steps, max_batch=args.sample_batch)
            elif model.kind in {"ar_li", "transformer_ar_li"}:
                model.obj.sample(args.n_post, D[dataset_index])
            else:
                model.obj.sample((args.n_post,), x=D[dataset_index],
                                 show_progress_bars=False)
        _sync(model.device)
        elapsed.append(time.perf_counter() - started)
    summary = _summary(elapsed)
    summary.update({
        "n_datasets": args.n_datasets,
        "n_posterior_draws": args.n_post,
        "seconds_per_dataset": summary["median_seconds"] / args.n_datasets,
        "datasets_per_second": args.n_datasets / summary["median_seconds"],
        "draws_per_second": args.n_datasets * args.n_post / summary["median_seconds"],
        "n_ode_steps": args.n_ode_steps if model.kind == "flow_matching" else None,
    })
    return summary


def _read_training_time(path: Path) -> float | None:
    try:
        payload = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return None
    timing = payload.get("timing", {})
    value = timing.get("training_seconds")
    if value is None:
        value = payload.get("training_seconds")
    if value is None:
        value = payload.get("_extras", {}).get("training_seconds")
    try:
        return float(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def collect_mcmc(root: Path | None) -> tuple[dict, list[dict]]:
    """Summarize completed R fits, retaining prior/likelihood labels."""
    if root is None or not root.exists():
        return {}, []
    records = []
    for path in sorted(root.rglob("metadata.json")):
        try:
            item = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        item["metadata_path"] = str(path)
        item["method"] = (
            f"mcmc_{item.get('latent_prior', 'unknown')}_"
            f"{item.get('obs_model', 'unknown')}"
        )
        records.append(item)
    if not records:
        return {}, []
    frame = pd.DataFrame(records)
    out = {
        "n_completed": int(len(frame)),
        "n_converged": int(frame.get("converged", pd.Series(dtype=bool)).fillna(False).sum()),
        "convergence_failure_rate": float(
            1.0 - frame.get("converged", pd.Series(dtype=bool)).fillna(False).mean()
        ),
    }
    for field in ("wall_seconds", "cpu_seconds", "initialization_seconds",
                  "warmup_seconds", "retained_sampling_seconds", "total_seconds"):
        if field in frame:
            values = pd.to_numeric(frame[field], errors="coerce").dropna().to_numpy()
            if values.size:
                out[field] = _summary(values)
                if field == "cpu_seconds":
                    out["cpu_hours"] = _summary(values / 3600.0)
    return out, records


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bayesflow-checkpoint", type=Path)
    parser.add_argument("--flow-matching-checkpoint", type=Path)
    parser.add_argument("--mcmc-root", type=Path)
    parser.add_argument("--training-metadata", type=Path, action="append", default=[])
    parser.add_argument("--training-seconds", type=float, action="append", default=[])
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "results/runtime_benchmark")
    parser.add_argument("--n-datasets", type=int, default=25)
    parser.add_argument("--n-post", type=int, default=1000)
    parser.add_argument("--repetitions", type=int, default=20)
    parser.add_argument("--simulation-repetitions", type=int, default=5)
    parser.add_argument("--sample-batch", type=int, default=128)
    parser.add_argument("--n-ode-steps", type=int, default=100)
    parser.add_argument("--T", type=int, default=T)
    parser.add_argument("--phi", type=float, default=0.95)
    parser.add_argument("--sigma", type=float, default=0.08)
    parser.add_argument("--mean-kind", choices=("flat", "smooth"), default="smooth",
                        help="OU mean used for timing inputs; match the checkpoint provenance")
    parser.add_argument("--lam0", type=float, default=300.0)
    parser.add_argument("--observation", choices=("poisson", "negbin"), default="poisson")
    parser.add_argument("--gamma", type=float)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=20260715)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.observation == "negbin" and args.gamma is None:
        parser.error("--gamma is required with --observation negbin")
    if args.smoke:
        args.n_datasets = min(args.n_datasets, 2)
        args.n_post = min(args.n_post, 4)
        args.repetitions = min(args.repetitions, 2)
        args.simulation_repetitions = min(args.simulation_repetitions, 1)
        args.n_ode_steps = min(args.n_ode_steps, 2)
    return args


def main() -> None:
    args = parse_args()
    if args.T != T:
        raise ValueError(f"current fixed BayesFlow simulator geometry requires T={T}; got {args.T}")
    if not (args.bayesflow_checkpoint or args.flow_matching_checkpoint or args.mcmc_root):
        raise ValueError("provide at least one checkpoint or --mcmc-root")
    device = (
        "cuda" if args.device == "auto" and torch.cuda.is_available()
        else "cpu" if args.device == "auto" else args.device
    )
    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    D, simulation = simulate_inputs(args)
    results: dict[str, dict] = {"simulation": simulation}
    models: dict[str, LoadedModel] = {}
    checkpoint_specs = (
        ("bayesflow", args.bayesflow_checkpoint, "discrete_nf"),
        ("flow_matching", args.flow_matching_checkpoint, "flow_matching"),
    )
    for name, checkpoint, kind in checkpoint_specs:
        if checkpoint is None:
            continue
        if not checkpoint.exists():
            raise FileNotFoundError(checkpoint)
        try:
            validate_training_config(checkpoint, phi=args.phi, sigma=args.sigma,
                                    mean_kind="smooth", lam0=args.lam0,
                                    observation=args.observation)
        except FileNotFoundError:
            # Flow checkpoints from older runs may not have a sidecar config.  Loading
            # remains useful, but the missing provenance is recorded explicitly.
            print(f"warning: no training config found for {checkpoint}")
        loading_started = time.perf_counter()
        models[name] = load_model(kind, str(checkpoint), device, n_steps=args.n_ode_steps)
        _sync(device)
        loading_seconds = time.perf_counter() - loading_started
        results[name] = benchmark_neural(models[name], D, args)
        results[name]["checkpoint_loading_seconds"] = float(loading_seconds)

    mcmc_summary, mcmc_records = collect_mcmc(args.mcmc_root)
    if mcmc_summary:
        results["mcmc"] = mcmc_summary

    training_times = {}
    # Metadata is accepted in method order (BayesFlow, then flow matching),
    # which keeps the command line concise even when filenames use timestamped
    # run names rather than method names.
    method_order = [name for name, checkpoint, _ in checkpoint_specs if checkpoint is not None]
    for index, path in enumerate(args.training_metadata):
        value = _read_training_time(path)
        if value is not None:
            key = method_order[index] if index < len(method_order) else path.stem
            training_times[key] = value
    for index, value in enumerate(args.training_seconds):
        key = method_order[index] if index < len(method_order) else f"explicit_{index}"
        training_times[key] = float(value)

    # Match each supplied training time to a method by filename where possible.
    for method in ("bayesflow", "flow_matching"):
        matches = [v for k, v in training_times.items() if method in k.lower()]
        if matches:
            results.setdefault(method, {})["training_seconds"] = float(matches[-1])
    results["training_times"] = training_times

    mcmc_per_dataset = None
    if mcmc_summary:
        wall = mcmc_summary.get("wall_seconds", {}).get("median_seconds")
        if wall is not None and mcmc_summary.get("n_completed", 0):
            mcmc_per_dataset = float(wall)
    break_even = {}
    if mcmc_per_dataset is not None:
        for method in ("bayesflow", "flow_matching"):
            block = results.get(method, {})
            train = block.get("training_seconds")
            neural = block.get("seconds_per_dataset")
            if train is not None and neural is not None and mcmc_per_dataset > neural:
                break_even[method] = float(train / (mcmc_per_dataset - neural))
    results["break_even_datasets"] = break_even

    hardware = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "hostname": platform.node(), "platform": platform.platform(),
        "python": platform.python_version(), "torch": torch.__version__,
        "numpy": np.__version__, "device": device,
        "cuda_available": bool(torch.cuda.is_available()),
        "cuda_version": torch.version.cuda,
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    payload = {"config": vars(args), "hardware": hardware, "results": results,
               "mcmc_records": mcmc_records}
    (args.output_dir / "runtime_benchmark.json").write_text(
        json.dumps(payload, indent=2, default=str)
    )
    rows = []
    for method, block in results.items():
        if not isinstance(block, dict):
            continue
        row = {"method": method}
        for key in ("median_seconds", "iqr_seconds", "seconds_per_dataset",
                    "datasets_per_second", "draws_per_second", "training_seconds",
                    "checkpoint_loading_seconds", "n_completed", "n_converged",
                    "convergence_failure_rate"):
            if key in block:
                row[key] = block[key]
        for key in ("wall_seconds", "cpu_seconds", "initialization_seconds",
                    "warmup_seconds", "retained_sampling_seconds", "total_seconds",
                    "cpu_hours"):
            if isinstance(block.get(key), dict):
                row[f"{key}_median"] = block[key].get("median_seconds")
                row[f"{key}_iqr"] = block[key].get("iqr_seconds")
        rows.append(row)
    pd.DataFrame(rows).to_csv(args.output_dir / "runtime_benchmark.csv", index=False)
    print(f"Artifacts: {args.output_dir}")


if __name__ == "__main__":
    main()
