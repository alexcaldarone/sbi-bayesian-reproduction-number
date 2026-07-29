#!/usr/bin/env python3
"""Generate one frozen fixed-horizon dataset for the scaling experiment."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import time

from scripts._common import REPO_ROOT, seed_all
from scripts._horizon_scaling_common import (
    DATASET_SCHEMA_VERSION,
    HorizonGeometry,
    hardware_metadata,
    save_split,
    simulate_fixed_horizon_split,
    status_summary,
)
from sbi_bayesianreproductionnumber.simulator.constants import K_m, K_w


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--T", type=int, required=True, dest="T")
    parser.add_argument("--n-train", type=int, default=100_000)
    parser.add_argument("--n-validation", type=int, default=2_000)
    parser.add_argument("--n-test", type=int, default=200)
    parser.add_argument("--phi", type=float, default=0.95)
    parser.add_argument("--sigma", type=float, default=0.08)
    parser.add_argument("--mean-kind", choices=("flat", "smooth"), default="flat")
    parser.add_argument("--lam0", type=float, default=300.0)
    parser.add_argument("--observation", choices=("poisson", "negbin"), default="poisson")
    parser.add_argument("--gamma", type=float, default=None)
    parser.add_argument("--seed", type=int, default=20260729)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.T < 1:
        parser.error("--T must be positive")
    if min(args.n_train, args.n_validation, args.n_test) < 1:
        parser.error("all split sizes must be positive")
    if args.observation == "negbin" and args.gamma is None:
        parser.error("--gamma is required for negative-binomial observations")
    if args.smoke:
        args.n_train = min(args.n_train, 12)
        args.n_validation = min(args.n_validation, 4)
        args.n_test = min(args.n_test, 4)
    return args


def run(args: argparse.Namespace) -> Path:
    seed_all(args.seed)
    geometry = HorizonGeometry(args.T)
    out_dir = args.output_dir or (
        REPO_ROOT / "data" / "simulated" / "horizon_scaling" / f"T{args.T:04d}"
    )
    out_dir = out_dir.resolve()
    complete = out_dir / "completed.flag"
    if args.resume and complete.exists():
        print(f"dataset already complete: {out_dir}")
        return out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    sizes = {
        "train": args.n_train,
        "validation": args.n_validation,
        "test": args.n_test,
    }
    offsets = {"train": 10_000, "validation": 20_000, "test": 30_000}
    timings = {}
    statuses = {}
    total_started = time.perf_counter()
    for name, n in sizes.items():
        print(f"simulating {name}: n={n}, T={args.T}, n_dyn={geometry.n_dyn}")
        split, seconds = simulate_fixed_horizon_split(
            n,
            args.T,
            lam0=args.lam0,
            phi=args.phi,
            sigma=args.sigma,
            mean_kind=args.mean_kind,
            observation=args.observation,
            gamma=args.gamma,
            seed=args.seed + offsets[name],
            log_every=0 if args.smoke else 5000,
        )
        save_split(out_dir / f"{name}.pt", split)
        timings[name] = seconds
        statuses[name] = status_summary(split)
        print(f"  {name} status: {statuses[name]}")

    metadata = {
        "schema_version": DATASET_SCHEMA_VERSION,
        "experiment": "fixed_horizon_scaling",
        "T": args.T,
        "n_dyn": geometry.n_dyn,
        "target_dim": 2 * geometry.n_dyn,
        "k_w": K_w,
        "k_m": K_m,
        "split_sizes": sizes,
        "simulator": {
            "latent": "ou",
            "phi": args.phi,
            "sigma": args.sigma,
            "mean_kind": args.mean_kind,
            "lam0": args.lam0,
            "observation": args.observation,
            "gamma": args.gamma,
        },
        "seed": args.seed,
        "split_seed_offsets": offsets,
        "simulation_seconds": timings,
        "total_seconds": time.perf_counter() - total_started,
        "status": statuses,
        "hardware": hardware_metadata(),
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    (out_dir / "metadata.json").write_text(json.dumps(metadata, indent=2))
    complete.write_text("complete\n")
    print(f"saved fixed-horizon dataset -> {out_dir}")
    return out_dir


def main() -> None:
    run(parse_args())


if __name__ == "__main__":
    main()
