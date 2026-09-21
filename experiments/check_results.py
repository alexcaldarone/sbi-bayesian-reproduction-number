#!/usr/bin/env python3
"""Validate the final files produced by all nine neural paper experiments."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import yaml


HERE = Path(__file__).resolve().parent


def reject_nonfinite_json(value: str) -> None:
    raise ValueError(f"non-finite JSON value: {value}")


def validate_json(path: Path) -> list[str]:
    try:
        json.loads(path.read_text(), parse_constant=reject_nonfinite_json)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, ValueError) as error:
        return [f"{path}: {error}"]
    return []


def validate_csv(path: Path) -> list[str]:
    issues: list[str] = []
    try:
        with path.open(newline="") as handle:
            for line_number, row in enumerate(csv.reader(handle), start=1):
                for column_number, cell in enumerate(row, start=1):
                    try:
                        value = float(cell)
                    except ValueError:
                        continue
                    if not math.isfinite(value):
                        issues.append(
                            f"{path}:{line_number}:{column_number}: non-finite value {cell}"
                        )
    except (OSError, UnicodeDecodeError, csv.Error) as error:
        issues.append(f"{path}: {error}")
    return issues


def validate_experiment(directory: Path, *, smoke: bool) -> list[str]:
    config = yaml.safe_load((directory / "config.yaml").read_text())
    output = directory / (".smoke" if smoke else "outputs")
    issues: list[str] = []

    for filename in config["outputs"]:
        path = output / filename
        if not path.is_file():
            issues.append(f"missing final output: {path}")
        elif path.stat().st_size == 0:
            issues.append(f"empty final output: {path}")

    if output.exists():
        for path in sorted(output.rglob("*.json")):
            issues.extend(validate_json(path))
        for path in sorted(output.rglob("*.csv")):
            if path.stat().st_size == 0:
                issues.append(f"empty CSV: {path}")
            else:
                issues.extend(validate_csv(path))
    return issues


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    experiments = sorted(HERE.glob("[0-9][0-9]_*/config.yaml"))
    all_issues: list[str] = []
    for config_path in experiments:
        directory = config_path.parent
        issues = validate_experiment(directory, smoke=args.smoke)
        state = "PASS" if not issues else "FAIL"
        print(f"{state} {directory.name}")
        all_issues.extend(issues)

    if all_issues:
        print("\nReproducibility validation failed:")
        for issue in all_issues:
            print(f"- {issue}")
        raise SystemExit(1)

    mode = "smoke" if args.smoke else "full"
    print(f"\nPASS: all {len(experiments)} {mode} neural experiment outputs are complete and finite")


if __name__ == "__main__":
    main()
