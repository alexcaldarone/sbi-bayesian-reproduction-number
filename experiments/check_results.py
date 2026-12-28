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
            reader = csv.reader(handle)
            header = next(reader, [])
            if not header:
                return [f"{path}: missing CSV header"]
            for line_number, row in enumerate(reader, start=2):
                for column_number, cell in enumerate(row, start=1):
                    try:
                        value = float(cell)
                    except ValueError:
                        continue
                    if not math.isfinite(value):
                        # A stuck chain can have infinite R-hat. Keep it visible as a
                        # failed diagnostic, never as a valid score or interval.
                        if (
                            path.name in {"chain_diagnostics.csv", "diagnostics.csv"}
                            and column_number <= len(header)
                            and header[column_number - 1].lower() == "rhat"
                            and value == math.inf
                        ):
                            continue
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


def check_references(directory: Path, smoke: bool) -> list[str]:
    """Require the named fits and report their diagnostics separately."""
    from sbi_bayesianreproductionnumber.evaluation.paper_mcmc import fits, settings

    cfg = yaml.safe_load((directory / "config.yaml").read_text())
    output = directory / (".smoke" if smoke else "outputs")
    number = int(directory.name[:2])
    expected = []
    files = []
    if number in (1, 2, 3, 4):
        expected = [
            output / "mcmc" / fit.name for name in settings(cfg) for fit in fits(cfg, name, smoke)
        ]
        files.append(output / "diagnostics.csv")
    if number == 1 and not smoke:
        expected.extend(output / f"examples/mcmc/index_{i:03d}" for i in cfg["examples"]["indices"])
    if number == 9:
        expected.extend(output / "mcmc" / job.name for job in fits(cfg, "europe", smoke))
    if number == 5:
        files.append(output / "mcmc_tau_quantiles.csv")
    if number == 7 and not smoke:
        files.extend([output / "swiss_long_agreement.csv", output / "swiss_direct_vs_rolling.pdf"])
    issues = [
        f"Missing reference output: {f}" for f in files if not f.exists() or not f.stat().st_size
    ]
    failed = 0
    for folder in expected:
        required = [
            "completed.flag",
            "metadata.json",
            "chain_diagnostics.csv",
            "quantiles_all_retained.csv",
            "quantiles_pooled.csv",
        ]
        if not all((folder / f).is_file() for f in required):
            issues.append(f"Incomplete fit: {folder}")
            continue
        metadata = json.loads((folder / "metadata.json").read_text())
        if metadata.get("diagnostics_passed") is not True:
            failed += 1
    if failed:
        print(f"  {directory.name} has {failed} fits with failed convergence diagnostics")
    return issues


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument(
        "--with-reference", action="store_true", help="also require all R fits and combined outputs"
    )
    args = parser.parse_args()

    experiments = sorted(HERE.glob("[0-9][0-9]_*/config.yaml"))
    all_issues: list[str] = []
    for config_path in experiments:
        directory = config_path.parent
        issues = validate_experiment(directory, smoke=args.smoke)
        if args.with_reference:
            issues.extend(check_references(directory, args.smoke))
        state = "PASS" if not issues else "FAIL"
        print(f"{state} {directory.name}")
        all_issues.extend(issues)

    if all_issues:
        print("\nReproducibility validation failed:")
        for issue in all_issues:
            print(f"- {issue}")
        raise SystemExit(1)

    mode = "smoke" if args.smoke else "full"
    print(
        f"\nChecked {len(experiments)} {mode} experiment output sets. File checks do not imply convergence."
    )


if __name__ == "__main__":
    main()
