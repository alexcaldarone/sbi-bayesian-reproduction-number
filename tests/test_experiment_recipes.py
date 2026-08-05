from __future__ import annotations

import subprocess
import sys
import hashlib
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]


def test_manifest_covers_nine_numbered_recipes_and_outputs():
    manifest = yaml.safe_load((ROOT / "experiments/manifest.yaml").read_text())
    assert set(manifest["experiments"]) == {f"{index:02d}" for index in range(1, 10)}
    for item in manifest["experiments"].values():
        directory = ROOT / item["directory"]
        for filename in ("README.md", "config.yaml", "run.py", "run_slurm.sh"):
            assert (directory / filename).is_file()
        assert item["results"]
        config = yaml.safe_load((directory / "config.yaml").read_text())
        assert set(item["results"].values()) <= set(config["outputs"])
        assert set(item["results"]) <= set(config["paper_results"])


def test_each_experiment_has_an_explicit_self_contained_entry_point():
    assert not (ROOT / "experiments/_runner.py").exists()
    assert not (ROOT / "experiments/_renderers.py").exists()
    for path in sorted((ROOT / "experiments").glob("[0-9][0-9]_*/run.py")):
        source = path.read_text()
        for function in ("prepare", "train", "evaluate", "summarize", "render", "main"):
            assert f"def {function}(" in source, f"{path} hides its {function} stage"
        assert "run_experiment" not in source
        assert "sys.path" not in source
        assert "from experiments" not in source


def test_compact_cache_checksums_and_slurm_contracts():
    checksum_file = ROOT / "experiments/cache_checksums.sha256"
    for line in checksum_file.read_text().splitlines():
        digest, relative = line.split(maxsplit=1)
        path = ROOT / "experiments" / relative
        assert path.stat().st_size > 0
        assert hashlib.sha256(path.read_bytes()).hexdigest() == digest
    shell_scripts = [*ROOT.glob("scripts/*.sh"), *ROOT.glob("experiments/*/run_slurm.sh")]
    assert shell_scripts
    for path in shell_scripts:
        text = path.read_text()
        assert "--mem-per-gpu" not in text
        subprocess.run(["bash", "-n", str(path)], check=True)
    for stem in ("simulate", "train_bayesflow", "train_cfm"):
        assert (ROOT / f"scripts/{stem}.sh").is_file()


def test_active_tree_has_no_removed_method_or_timestamped_recipe():
    forbidden = (
        "AutoRegressiveFlow", "LTauFlow", "TransformerLIFlow",
        "FactorizedSequenceEstimator", "results/2026-",
    )
    for root in (ROOT / "src", ROOT / "scripts", ROOT / "experiments"):
        for path in root.rglob("*"):
            if path.suffix not in {".py", ".md", ".yaml", ".R"} or not path.is_file():
                continue
            text = path.read_text(errors="ignore")
            assert not any(token in text for token in forbidden), path


def test_one_recipe_smoke_is_end_to_end():
    subprocess.run(
        [sys.executable, "experiments/01_paired_recovery/run.py", "all", "--smoke"],
        cwd=ROOT,
        check=True,
    )
    output = ROOT / "experiments/01_paired_recovery/.smoke"
    assert (output / "evaluation.json").is_file()
    assert (output / "summary.csv").is_file()
    assert (output / "smoke_preview.pdf").stat().st_size > 0
