# /// script
# requires-python = ">=3.12,<3.14"
# dependencies = ["numpy==2.4.3", "scipy==1.17.1", "matplotlib==3.10.8", "pandas==3.0.1", "PyYAML==6.0.3"]
# ///
"""Regenerate the paper from distributed scores and posterior summaries."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

HERE = Path(__file__).resolve().parent
# Share the paper metrics and renderers without importing the training stack.
sys.path.insert(0, str(HERE.parent / "src"))
import paper_tables as tables

from paper_figures import horizon, joint, publication, simulations, swiss
from paper_metrics import swiss as swiss_data


def verify_files(inputs):
    manifest = json.loads((inputs / "sha256.json").read_text())
    if not manifest or set(manifest) != {
        p.name
        for p in inputs.iterdir()
        if p.is_file() and not p.name.startswith(".") and p.name not in {"sha256.json", "README.md"}
    }:
        raise ValueError("Missing or unexpected reproduction inputs. See inputs/sha256.json")
    for name, expected in manifest.items():
        path = inputs / name
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Missing or modified reproduction input: {name}")


def check_printed(results):
    """The regression fixture is read after calculation, solely for comparison."""
    printed = json.loads((HERE / "printed.json").read_text())
    count = 0
    for n, rows in printed.items():
        table = results[int(n)]
        skip = {"2": 2, "3": 2, "4": 2, "5": 2, "6": 1, "7": 1, "8": 2, "9": 3}[n]
        for i, (row, expected) in enumerate(zip(table.to_numpy(), rows, strict=True)):
            values = [x for x in row[skip:] if pd.notna(x)]
            for value, reference in zip(values, expected, strict=True):
                precision = len(reference.partition(".")[2])
                if format(value, f".{precision}f") != reference:
                    raise ValueError(f"Table {n}, row {i + 1}: {value} differs from {reference}")
                count += 1
    if count != 498:
        raise ValueError(f"Expected 498 printed estimates, found {count}")
    print(f"Verified all {count} printed values in Tables 2–9.")


def compute(inputs, out, fixed, long):
    t = {1: tables.settings(), 2: tables.recovery(inputs, out, joint=False)}
    t[3], t[4] = tables.shifts(inputs, out)
    t[5], t[9] = tables.horizons(inputs, out)
    t[6], t[7] = tables.switzerland(inputs, out, fixed, long)
    t[8] = tables.recovery(inputs, out, joint=True)
    check_printed(t)
    diagnostics = pd.read_csv(inputs / "figure_diagnostics.csv")
    diagnostics.to_csv(out / "figure_diagnostics.csv", index=False)
    print(f"Figures 3 and 10–12: {diagnostics.diagnostics_passed.sum()} of "
          f"{len(diagnostics)} MCMC fits passed diagnostics. All fits are shown.")
    for n, frame in t.items():
        frame.to_csv(out / f"table{n}.csv", index=False)
    return t


def draw(inputs, out, accuracy, fixed, long):
    for function, args in [
        (simulations.render, (inputs, out)),
        (horizon.render, (accuracy, out / "horizon_accuracy_revised.pdf")),
        (swiss.matched, (fixed, out / "swiss_fixed_matched.pdf")),
        (joint.render, (inputs / "swiss_joint.npz", out)),
        (
            swiss.long_period,
            (long, out / "swiss_T0308_direct_vs_rolling_by_method_with_mcmc_202611.pdf"),
        ),
    ]:
        with plt.rc_context():
            function(*args)
    publication.european_panels(inputs / "europe.npz", out, swiss_data.SHORT_DATES[0])
    print("Rendered Figures 3–12, including both parts of Figure 8 and all three European pages.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE.parent / "outputs/paper")
    parser.add_argument("--tables-only", action="store_true")
    args = parser.parse_args()
    inputs = HERE / "inputs"
    verify_files(inputs)
    args.out.mkdir(exist_ok=True, parents=True)
    fixed = swiss_data.saved_fixed(inputs)
    long = swiss_data.long_series(inputs, inputs / "sequential.csv")
    results = compute(inputs, args.out, fixed, long)
    if not args.tables_only:
        draw(inputs, args.out, results[9], fixed, long)
    print("Output directory", args.out.resolve())


if __name__ == "__main__":
    main()
