from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def test_neural_message_passing_script_smoke(tmp_path):
    cmd = [
        sys.executable,
        str(ROOT / "scripts" / "test_neural_message_passing.py"),
        "--results-root",
        str(tmp_path),
        "--device",
        "cpu",
        "--seed",
        "7",
        "--time-steps",
        "8",
        "--kw",
        "3",
        "--km",
        "4",
        "--n-train",
        "8",
        "--n-test",
        "4",
        "--epochs",
        "1",
        "--batch-size",
        "4",
        "--hidden-dim",
        "8",
        "--time-embedding-dim",
        "4",
        "--n-message-rounds",
        "1",
        "--n-eval-samples",
        "4",
        "--no-progress",
    ]
    result = subprocess.run(cmd, cwd=ROOT, check=False, capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
    reports = list(tmp_path.glob("*/report.json"))
    assert len(reports) == 1
    with open(reports[0], "r", encoding="utf-8") as f:
        report = json.load(f)
    assert report["verdict"] in {"improved", "neutral", "regressed"}
    assert report["baseline"]["family"] == "relaxed_ar"
    assert report["candidate"]["family"] == "neural_message_passing"
    assert all(report["baseline"]["checks"].values())
    assert all(report["candidate"]["checks"].values())
    assert reports[0].with_name("metrics_table.csv").exists()
