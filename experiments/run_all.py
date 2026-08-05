#!/usr/bin/env python3
"""Run all numbered paper recipes or their end-to-end smoke workflows."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--stage", default="all", choices=("prepare", "train", "evaluate", "summarize", "render", "all"))
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    recipes = sorted(path for path in root.glob("[0-9][0-9]_*/run.py"))
    for recipe in recipes:
        command = [sys.executable, str(recipe), args.stage]
        if args.smoke:
            command.append("--smoke")
        print(f"==> {recipe.parent.name}", flush=True)
        subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
