from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True)
    args = parser.parse_args()
    run_dir = Path(args.run_dir)
    rows = []
    for path in sorted(run_dir.glob("coverage_*.json")):
        with open(path, "r", encoding="utf-8") as f:
            rows.append({"file": path.name, "metrics": json.load(f)})
    with open(run_dir / "comparison_summary.json", "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2)
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()

