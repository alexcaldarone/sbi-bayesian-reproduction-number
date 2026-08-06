#!/usr/bin/env python3
"""Simulate one metadata-backed epidemic dataset from a resolved YAML config."""

from __future__ import annotations

import argparse
from pathlib import Path

import yaml

from sbi_bayesianreproductionnumber.datasets import epidemic_config_from_mapping, save_epidemic_batch
from sbi_bayesianreproductionnumber.simulation import simulate_epidemics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--n", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    resolved = yaml.safe_load(args.config.read_text()) or {}
    simulator = epidemic_config_from_mapping(resolved.get("simulator", resolved))
    training = resolved.get("training", {})
    seeds = resolved.get("seeds", {})
    n = int(args.n if args.n is not None else training.get("n_simulations", 10_000))
    seed = int(args.seed if args.seed is not None else seeds.get("simulation", 0))
    if args.smoke:
        n = min(n, 8)
    batch = simulate_epidemics(simulator, n=n, seed=seed)
    save_epidemic_batch(batch, args.output)
    print(args.output)


if __name__ == "__main__":
    main()
