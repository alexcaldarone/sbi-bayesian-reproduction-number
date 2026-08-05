#!/usr/bin/env python3
"""Fetch optional external artifacts declared in experiments/manifest.yaml."""

from __future__ import annotations

import argparse
import hashlib
import urllib.request
from pathlib import Path

import yaml


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("experiments/manifest.yaml"))
    parser.add_argument("--artifact-id", action="append")
    parser.add_argument("--destination", type=Path, default=Path("artifacts"))
    args = parser.parse_args()
    manifest = yaml.safe_load(args.manifest.read_text())
    selected = set(args.artifact_id or [])
    args.destination.mkdir(parents=True, exist_ok=True)
    for artifact_id, item in manifest.get("artifacts", {}).items():
        if selected and artifact_id not in selected:
            continue
        url = item.get("url")
        if not url:
            print(f"skip {artifact_id}: no external URL published")
            continue
        output = args.destination / item["filename"]
        urllib.request.urlretrieve(url, output)
        digest = hashlib.sha256(output.read_bytes()).hexdigest()
        if digest != item["sha256"]:
            output.unlink(missing_ok=True)
            raise ValueError(f"checksum mismatch for {artifact_id}")
        print(output)


if __name__ == "__main__":
    main()
