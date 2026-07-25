#!/usr/bin/env python3
"""Prepare AR(1)-MCMC fits for the exact paired T=100 evaluation set.

The paired neural-method evaluation stores the 200 shared simulated epidemics
in ``paired_t100_shared_test_set.npz``.  This script writes those detections and
the matching AR(1) mean path to the CSV interchange format used by
``run_mcmc_reference.R`` and creates one Slurm-manifest row per epidemic.

It does not run MCMC.  Submit the generated manifest with
``scripts/run_paired_t100_mcmc.sh``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC = REPO_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from sbi_bayesianreproductionnumber.evaluation.mcmc import write_mcmc_series
from sbi_bayesianreproductionnumber.simulator.constants import K_m
from sbi_bayesianreproductionnumber.simulator.latent_process import prior_mean_curve


DEFAULT_PAIRED_DIR = REPO_ROOT / "results" / "paired_t100"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "results" / "paired_t100_mcmc"


def _resolve(path: str | Path) -> Path:
    path = Path(path).expanduser()
    return path if path.is_absolute() else REPO_ROOT / path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paired-dir", type=_resolve, default=DEFAULT_PAIRED_DIR)
    parser.add_argument("--output-dir", type=_resolve, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--n-datasets", type=int, default=None,
        help="prepare the first N datasets; default: every dataset in the paired set",
    )
    parser.add_argument("--seed", type=int, default=20260725)
    parser.add_argument("--n-chains", type=int, default=4)
    parser.add_argument("--cores", type=int, default=4)
    parser.add_argument("--burn-in", type=int, default=2500)
    parser.add_argument("--n-samples", type=int, default=2000)
    parser.add_argument("--extension", type=int, default=2000)
    parser.add_argument("--max-retained", type=int, default=17500)
    parser.add_argument(
        "--n-pooled", type=int, default=2000,
        help="pooled posterior draws saved per dataset; 2000 matches the neural table",
    )
    parser.add_argument("--rhat-threshold", type=float, default=1.05)
    parser.add_argument("--ess-threshold", type=float, default=400.0)
    parser.add_argument(
        "--smoke", action="store_true",
        help="prepare one dataset with tiny chains for an end-to-end test",
    )
    args = parser.parse_args()
    if args.n_datasets is not None and args.n_datasets <= 0:
        parser.error("--n-datasets must be positive")
    for name in ("n_chains", "cores", "burn_in", "n_samples", "extension",
                 "max_retained", "n_pooled"):
        if getattr(args, name) <= 0:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    if args.smoke:
        args.n_datasets = 1
        args.n_chains = 2
        args.cores = 2
        args.burn_in = 5
        args.n_samples = 10
        args.extension = 5
        args.max_retained = 10
        args.n_pooled = 10
        args.ess_threshold = 1.0
    return args


def _load_paired_set(paired_dir: Path) -> tuple[dict, np.ndarray, np.ndarray, np.ndarray]:
    config_path = paired_dir / "config.json"
    data_path = paired_dir / "paired_t100_shared_test_set.npz"
    if not config_path.exists():
        raise FileNotFoundError(config_path)
    if not data_path.exists():
        raise FileNotFoundError(data_path)

    config = json.loads(config_path.read_text())
    with np.load(data_path) as data:
        missing = {"L_true", "I_true", "D"}.difference(data.files)
        if missing:
            raise ValueError(f"{data_path} is missing arrays {sorted(missing)}")
        L = np.asarray(data["L_true"], dtype=float)
        I = np.asarray(data["I_true"], dtype=float)
        D = np.asarray(data["D"], dtype=float)

    required = {
        "T", "n_test", "n_post", "phi", "sigma", "mean_kind", "lam0",
        "observation", "simulation_seed",
    }
    missing = required.difference(config)
    if missing:
        raise ValueError(f"{config_path} is missing settings {sorted(missing)}")

    n_test = int(config["n_test"])
    T = int(config["T"])
    n_dyn = T + K_m - 1
    expected = ((n_test, n_dyn), (n_test, n_dyn), (n_test, T))
    actual = (L.shape, I.shape, D.shape)
    if actual != expected:
        raise ValueError(f"paired array shapes are {actual}, expected {expected}")
    if int(config["n_post"]) != 2000:
        raise ValueError("the paired neural evaluation did not use 2,000 posterior draws")
    if str(config["observation"]).lower() != "poisson":
        raise ValueError("the paired table currently requires Poisson observations")
    if config.get("gamma") not in (None, "", "null"):
        raise ValueError("gamma must be null for the Poisson paired evaluation")
    if not np.isfinite(L).all() or not np.isfinite(I).all() or not np.isfinite(D).all():
        raise ValueError("paired test arrays contain non-finite values")
    if (I < 0).any() or (D < 0).any():
        raise ValueError("infection and detection counts must be non-negative")
    if not np.allclose(D, np.rint(D)):
        raise ValueError("MCMC requires integer-valued detections")
    return config, L, I, D


def main() -> None:
    args = parse_args()
    config, L, I, D = _load_paired_set(args.paired_dir)
    n_available = D.shape[0]
    n_datasets = n_available if args.n_datasets is None else args.n_datasets
    if n_datasets > n_available:
        raise ValueError(
            f"requested {n_datasets} datasets but the paired set contains {n_available}"
        )

    T = int(config["T"])
    n_dyn = T + K_m - 1
    mu = prior_mean_curve(str(config["mean_kind"]), n_dyn)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    mean_path = write_mcmc_series(args.output_dir / "mcmc_inputs" / "mu.csv", mu, "mu")

    rows: list[dict] = []
    for index in range(n_datasets):
        dataset_id = f"index_{index:03d}"
        exchange = args.output_dir / "mcmc_inputs" / dataset_id
        detections_path = write_mcmc_series(exchange / "D.csv", D[index], "D")
        rows.append({
            "dataset_id": dataset_id,
            "paired_index": index,
            "detections_path": str(detections_path.resolve()),
            "mean_path": str(mean_path.resolve()),
            "output_dir": str((args.output_dir / "mcmc" / dataset_id).resolve()),
            "latent_prior": "ar1",
            "phi": float(config["phi"]),
            "innovation_sigma": float(config["sigma"]),
            "lam0": float(config["lam0"]),
            "obs_model": "poisson",
            "gamma": "Inf",
            "seed": args.seed + index,
            "n_chains": args.n_chains,
            "cores": args.cores,
            "burn_in": args.burn_in,
            "n_samples": args.n_samples,
            "extension": args.extension,
            "max_retained": args.max_retained,
            "n_pooled": args.n_pooled,
            "rhat_threshold": args.rhat_threshold,
            "ess_threshold": args.ess_threshold,
            "resume": "true",
        })

    manifest_path = args.output_dir / "mcmc_manifest.csv"
    pd.DataFrame(rows).to_csv(manifest_path, index=False)
    run_config = {
        "source_paired_dir": str(args.paired_dir.resolve()),
        "source_config": config,
        "source_arrays": str(
            (args.paired_dir / "paired_t100_shared_test_set.npz").resolve()
        ),
        "n_datasets": n_datasets,
        "n_dyn": n_dyn,
        "mcmc": {
            "latent_prior": "ar1",
            "phi": float(config["phi"]),
            "innovation_sigma": float(config["sigma"]),
            "mean_kind": str(config["mean_kind"]),
            "lam0": float(config["lam0"]),
            "observation": "poisson",
            "n_chains": args.n_chains,
            "cores": args.cores,
            "burn_in": args.burn_in,
            "n_samples": args.n_samples,
            "extension": args.extension,
            "max_retained": args.max_retained,
            "n_pooled": args.n_pooled,
            "rhat_threshold": args.rhat_threshold,
            "ess_threshold": args.ess_threshold,
            "base_seed": args.seed,
        },
    }
    (args.output_dir / "config.json").write_text(json.dumps(run_config, indent=2))

    print(f"Validated paired set: {n_available} epidemics, T={T}, N_dyn={n_dyn}")
    print(
        "Matched simulator: "
        f"phi={config['phi']}, sigma={config['sigma']}, "
        f"mean={config['mean_kind']}, lam0={config['lam0']}, Poisson observations"
    )
    print(f"Wrote {len(rows)} manifest rows to {manifest_path}")
    print(
        "Submit with:\n"
        f"  sbatch --array=0-{len(rows) - 1}%50 --time=48:00:00 "
        f"scripts/run_paired_t100_mcmc.sh {manifest_path}"
    )


if __name__ == "__main__":
    main()
