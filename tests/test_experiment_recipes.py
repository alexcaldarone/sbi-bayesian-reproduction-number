from __future__ import annotations

import subprocess
import sys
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
        if directory.name != "06_runtime":
            assert (directory / "plot.py").is_file()
        assert item["results"]
        config = yaml.safe_load((directory / "config.yaml").read_text())
        assert set(item["results"].values()) <= set(config["outputs"])
        assert set(item["results"]) <= set(config["paper_results"])


def test_each_experiment_has_an_explicit_readable_entry_point():
    assert not (ROOT / "experiments/_runner.py").exists()
    assert not (ROOT / "experiments/_renderers.py").exists()
    training_experiments = {
        "01_paired_recovery",
        "05_long_period_rolling",
        "07_horizon_scaling",
        "08_ar1_parameter_sensitivity",
    }
    for path in sorted((ROOT / "experiments").glob("[0-9][0-9]_*/run.py")):
        source = path.read_text()
        for function in ("prepare", "evaluate", "summarize", "main"):
            assert f"def {function}(" in source, f"{path} hides its {function} stage"
        if path.parent.name != "06_runtime":
            assert "def render(" in source
            assert "from plot import" in source
            plot_source = (path.parent / "plot.py").read_text()
            assert "apply_publication_style" in plot_source
        if path.parent.name in training_experiments:
            assert "def train(" in source
            assert "train_bayesflow(" in source
        else:
            assert "def train(" not in source, f"{path} contains placeholder training"
            assert "01_paired_recovery" in source
        assert "cache/" not in source
        assert "CACHE" not in source
        assert "training_recipe" not in source
        assert "run_experiment" not in source
        assert "sys.path" not in source
        assert "from experiments" not in source


def test_slurm_contracts():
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
    assert (output / "checkpoints/bayesflow_cnn_lstm.pkl").is_file()
    assert (output / "checkpoints/bayesflow_transformer.pkl").is_file()
    assert (output / "checkpoints/cfm.pt").is_file()
    assert (output / "evaluations/bayesflow_cnn_lstm.json").is_file()
    assert (output / "evaluations/bayesflow_transformer.json").is_file()
    assert (output / "evaluations/cfm.json").is_file()
    assert (output / "summary.csv").is_file()
    assert (output / "smoke_preview.pdf").stat().st_size > 0
