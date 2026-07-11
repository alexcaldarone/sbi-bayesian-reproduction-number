"""Generate aligned 42-day neural rolling-window training crops."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from scripts._common import make_dataset_dir, seed_all
from scripts._rolling_window_common import (
    parse_length_grid,
    save_crop_split,
    screen_lengths,
    simulate_parents,
)
from sbi_bayesianreproductionnumber.simulator.constants import K_m
from sbi_bayesianreproductionnumber.training import crop_rolling_windows


def run(args) -> Path:
    seed_all(args.seed)
    lengths = parse_length_grid(args.length_grid)
    screen, parent_T = screen_lengths(lengths, args)
    if parent_T < args.window_size:
        raise RuntimeError("selected parent length is shorter than the rolling window")
    out_dir = Path(args.out_dir) if args.out_dir else make_dataset_dir(
        "data/simulated/rolling_windows"
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    train_parents = simulate_parents(
        args.n_train_parents,
        parent_T,
        lam0=args.lam0,
        phi=args.phi,
        sigma=args.sigma,
        observation=args.observation,
        gamma=args.gamma,
        seed=args.seed + 10_000,
    )
    validation_parents = simulate_parents(
        args.n_validation_parents,
        parent_T,
        lam0=args.lam0,
        phi=args.phi,
        sigma=args.sigma,
        observation=args.observation,
        gamma=args.gamma,
        seed=args.seed + 20_000,
    )
    common = dict(
        window_size=args.window_size,
        windows_per_parent=args.windows_per_parent,
        boundary_fraction=args.boundary_fraction,
        k_m=K_m,
    )
    train = crop_rolling_windows(train_parents, seed=args.seed + 30_000, **common)
    validation = crop_rolling_windows(
        validation_parents, seed=args.seed + 40_000, **common
    )
    save_crop_split(out_dir / "train.pt", train)
    save_crop_split(out_dir / "validation.pt", validation)
    metadata = {
        "schema_version": 1,
        "method": "kunsch_sigrist_neural_rolling_windows",
        "window_size": args.window_size,
        "stable_days": args.window_size // 2,
        "k_m": K_m,
        "n_dyn": args.window_size + K_m - 1,
        "parent_T": parent_T,
        "n_train_parents": args.n_train_parents,
        "n_validation_parents": args.n_validation_parents,
        "windows_per_parent": args.windows_per_parent,
        "boundary_fraction": args.boundary_fraction,
        "n_train_windows": len(train),
        "n_validation_windows": len(validation),
        "simulator": {
            "latent": "ou",
            "mean_kind": "flat",
            "phi": args.phi,
            "sigma": args.sigma,
            "lam0": args.lam0,
            "observation": args.observation,
            "gamma": args.gamma,
        },
        "screen": screen,
        "seed": args.seed,
    }
    (out_dir / "metadata.json").write_text(json.dumps(metadata, indent=2))
    print(f"saved rolling dataset -> {out_dir}")
    return out_dir


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--length-grid", default="42,84,140,240,365")
    p.add_argument("--n-screen", type=int, default=1000)
    p.add_argument("--max-extinction-rate", type=float, default=0.20)
    p.add_argument("--max-cap-rate", type=float, default=0.02)
    p.add_argument("--n-train-parents", type=int, default=10000)
    p.add_argument("--n-validation-parents", type=int, default=1000)
    p.add_argument("--windows-per-parent", type=int, default=2)
    p.add_argument("--boundary-fraction", type=float, default=0.10)
    p.add_argument("--window-size", type=int, default=42)
    p.add_argument("--phi", type=float, default=0.95)
    p.add_argument("--sigma", type=float, default=0.08)
    p.add_argument("--lam0", type=float, default=300.0)
    p.add_argument("--observation", choices=("poisson", "negbin"), default="poisson")
    p.add_argument("--gamma", type=float, default=None)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out-dir", default=None)
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    if args.observation == "negbin" and args.gamma is None:
        p.error("--gamma is required for negative-binomial observations")
    if args.smoke:
        args.length_grid = "42,48"
        args.n_screen = min(args.n_screen, 3)
        args.n_train_parents = min(args.n_train_parents, 8)
        args.n_validation_parents = min(args.n_validation_parents, 4)
    run(args)


if __name__ == "__main__":
    main()
