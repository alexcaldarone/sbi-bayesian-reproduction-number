#!/usr/bin/env python3
"""Run every MCMC fit in one experiment manifest on the local machine."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
import shutil
import subprocess


ROOT = Path(__file__).resolve().parents[1]
R_RUNNER = ROOT / "scripts/run_mcmc_reference.R"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path, help="mcmc_manifest.csv from an experiment")
    args = parser.parse_args()

    manifest = args.manifest.resolve()
    with manifest.open() as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"MCMC manifest is empty: {manifest}")

    rscript = shutil.which("Rscript")
    if rscript is None:
        raise RuntimeError("Rscript is not installed or is not on PATH")

    for task_id, row in enumerate(rows):
        dataset = row.get("dataset_id", str(task_id))
        print(f"[{task_id + 1}/{len(rows)}] {dataset}", flush=True)
        subprocess.run(
            [
                rscript,
                "--vanilla",
                str(R_RUNNER),
                "--repo-root",
                str(ROOT),
                "--manifest",
                str(manifest),
                "--task-id",
                str(task_id),
            ],
            check=True,
            cwd=ROOT,
        )


if __name__ == "__main__":
    main()
