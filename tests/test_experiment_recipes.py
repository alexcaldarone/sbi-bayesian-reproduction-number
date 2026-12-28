from __future__ import annotations

import re
import runpy
import shutil
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def _pdf_page_size(path: Path) -> tuple[float, float]:
    """Read the first PDF MediaBox without adding a PDF test dependency."""

    match = re.search(
        rb"/MediaBox\s*\[\s*0\s+0\s+([0-9.]+)\s+([0-9.]+)\s*\]",
        path.read_bytes(),
    )
    assert match is not None, f"No MediaBox found in {path}"
    return float(match.group(1)), float(match.group(2))


def test_nine_numbered_recipes_are_complete():
    directories = sorted((ROOT / "experiments").glob("[0-9][0-9]_*"))
    assert [path.name[:2] for path in directories] == [f"{index:02d}" for index in range(1, 10)]
    for directory in directories:
        for filename in ("README.md", "config.yaml", "run.py", "run_slurm.sh"):
            assert (directory / filename).is_file()
        if directory.name not in {"05_long_period_rolling", "06_runtime"}:
            assert (directory / "plot.py").is_file()
        config = yaml.safe_load((directory / "config.yaml").read_text())
        assert config["experiment"] == directory.name
        assert config["paper_results"]
        assert config["outputs"]
        if directory.name[:2] in {"01", "02", "03", "04", "09"}:
            assert (directory / "run_mcmc.py").is_file()
        if directory.name[:2] == "05":
            assert (directory / "run_mcmc.R").is_file()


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
        if path.parent.name not in {"05_long_period_rolling", "06_runtime"}:
            assert "def render(" in source
            assert "from plot import" in source
            plot_source = (path.parent / "plot.py").read_text()
            assert "paper_figures" in plot_source
        if path.parent.name in training_experiments:
            assert "def train(" in source
            assert "train_bayesflow(" in source
        else:
            assert "def train(" not in source, f"{path} contains placeholder training"
            dependency = (
                "07_horizon_scaling" if path.parent.name == "06_runtime" else "01_paired_recovery"
            )
            assert dependency in source or "paper_recovery.baseline_checkpoints" in source
        assert "training_recipe" not in source
        assert "run_experiment" not in source
        assert "sys.path" not in source
        assert "from experiments" not in source


def test_slurm_contracts():
    shell_scripts = [
        *ROOT.glob("experiments/*.sh"),
        *ROOT.glob("experiments/*/run_slurm.sh"),
    ]
    assert shell_scripts
    for path in shell_scripts:
        text = path.read_text()
        assert "--mem-per-gpu" not in text
        subprocess.run(["/bin/bash", "-n", str(path)], check=True)
    neural_submitter = (ROOT / "experiments/submit_all_slurm.sh").read_text()
    assert "Rscript" not in neural_submitter
    assert "uv sync --frozen" in neural_submitter
    assert "UV_PROJECT_ENVIRONMENT" in neural_submitter
    assert "uv sync --frozen --no-config" in neural_submitter
    assert "export PAPER_VENV" in neural_submitter
    assert "export PAPER_REPO_ROOT" in neural_submitter
    assert "setup_output_root.sh" in neural_submitter
    assert "check_results_slurm.sh" in neural_submitter
    check = next(s for s in neural_submitter.splitlines() if s.startswith("JOB_CHECK="))
    for job in ("02", "03", "04", "06", "07", "08", "09"):
        assert "${JOB_" + job + "}" in check
    for path in (ROOT / "experiments").glob("*/run_slurm.sh"):
        source = path.read_text()
        assert "PAPER_REPO_ROOT" in source
        assert "SLURM_SUBMIT_DIR" in source
        assert "PAPER_VENV" in source
        assert 'PYTHON="$PAPER_VENV/bin/python"' in source
        assert "uv run" not in source


def test_output_root_setup_moves_existing_results_and_is_idempotent(tmp_path: Path):
    repository = tmp_path / "repository"
    experiments = repository / "experiments"
    experiments.mkdir(parents=True)
    script = experiments / "setup_output_root.sh"
    shutil.copy2(ROOT / "experiments/setup_output_root.sh", script)
    for name in ("01_first", "02_second"):
        output = experiments / name / "outputs"
        output.mkdir(parents=True)
        (output / "result.txt").write_text(name)

    external = tmp_path / "external"
    subprocess.run(["/bin/bash", str(script), str(external)], check=True)
    subprocess.run(["/bin/bash", str(script), str(external)], check=True)

    for name in ("01_first", "02_second"):
        output = experiments / name / "outputs"
        assert output.is_symlink()
        assert output.resolve() == external / name
        assert (output / "result.txt").read_text() == name


def test_result_validator_rejects_nonfinite_json_and_csv(tmp_path: Path):
    namespace = runpy.run_path(str(ROOT / "experiments/check_results.py"))
    validate_json = namespace["validate_json"]
    validate_csv = namespace["validate_csv"]

    good_json = tmp_path / "good.json"
    good_json.write_text('{"value": 1.5}')
    bad_json = tmp_path / "bad.json"
    bad_json.write_text('{"value": NaN}')
    good_csv = tmp_path / "good.csv"
    good_csv.write_text("name,value\na,1.5\n")
    bad_csv = tmp_path / "bad.csv"
    bad_csv.write_text("name,value\na,Infinity\n")

    assert validate_json(good_json) == []
    assert validate_json(bad_json)
    assert validate_csv(good_csv) == []
    assert validate_csv(bad_csv)


def test_mcmc_is_separate_and_experiment_local():
    for experiment in (
        "01_paired_recovery",
        "02_interventions",
        "03_count_misspecification",
        "04_swiss_application",
        "09_eu_application",
    ):
        neural_source = (ROOT / f"experiments/{experiment}/run.py").read_text()
        mcmc_source = (ROOT / f"experiments/{experiment}/run_mcmc.py").read_text()
        assert "mcmc_manifest" not in neural_source
        assert "mcmc_inputs" not in neural_source
        assert "sbi_bayesianreproductionnumber.evaluation.paper_mcmc" in mcmc_source
    runner = ROOT / "src/sbi_bayesianreproductionnumber/evaluation/paper_mcmc.py"
    assert "src/R/run_ar1.R" in runner.read_text()


def test_active_tree_has_no_removed_method_or_timestamped_recipe():
    forbidden = (
        "AutoRegressiveFlow",
        "LTauFlow",
        "TransformerLIFlow",
        "FactorizedSequenceEstimator",
        "results/2026-",
        "mcmc_manifest",
    )
    for root in (ROOT / "src", ROOT / "experiments"):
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
    preview = output / "simulated_recovery_all_methods.pdf"
    assert preview.stat().st_size > 0
    width, height = _pdf_page_size(preview)
    assert abs(width - 7.4 * 72) < 0.02
    assert abs(height - 4.35 * 72) < 0.02
