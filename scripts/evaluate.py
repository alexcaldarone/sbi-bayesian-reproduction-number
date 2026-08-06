#!/usr/bin/env python3
"""Evaluate a supported posterior checkpoint on a metadata-backed dataset."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from sbi_bayesianreproductionnumber.datasets import load_epidemic_batch
from sbi_bayesianreproductionnumber.posterior import evaluate_posterior, load_posterior


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--n-samples", type=int, default=1000)
    parser.add_argument("--n-steps", type=int, default=100)
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--compatibility",
        choices=("strict", "geometry", "ood"),
        default="strict",
        help="use 'ood' only for an intentional simulator misspecification experiment",
    )
    parser.add_argument("--include-samples", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    batch = load_epidemic_batch(args.dataset)
    posterior = load_posterior(
        args.checkpoint,
        expected_config=batch.config,
        device=args.device,
        compatibility=args.compatibility,
    )
    result = evaluate_posterior(
        posterior, batch,
        n_samples=min(args.n_samples, 8) if args.smoke else args.n_samples,
        n_steps=min(args.n_steps, 2) if args.smoke else args.n_steps,
        include_samples=args.include_samples,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result.to_dict(include_samples=args.include_samples), indent=2) + "\n")
    print(args.output)


if __name__ == "__main__":
    main()
