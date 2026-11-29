#!/usr/bin/env python3
"""Freeze the 25 archived baseline datasets and matched Swiss observations."""
import argparse
from pathlib import Path
from sbi_bayesianreproductionnumber.evaluation.reference_contract import prepare_campaign

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source-root", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    result = prepare_campaign(a.source_root.resolve(), a.output.resolve())
    print(f"Frozen {len(result['datasets'])} datasets in {a.output}")
