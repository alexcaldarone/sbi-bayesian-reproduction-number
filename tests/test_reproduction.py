"""Reviewers should be able to regenerate the paper with no fitted models."""

import hashlib
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "experiments/reproduce.py"


def test_rebuild_published_outputs(tmp_path):
    result = subprocess.run(
        [sys.executable, str(SCRIPT), "--out", str(tmp_path)],
        cwd=tmp_path,
        check=True,
        text=True,
        capture_output=True,
    )
    assert "498 printed values" in result.stdout
    diag = pd.read_csv(tmp_path / "figure_diagnostics.csv")
    assert len(diag) == diag.dataset.nunique() == 34
    assert (diag.pooled_draws == 1000).all()
    assert not diag.diagnostics_passed.any()
    fixed = set(diag.loc[diag.chains_no_L_change == 4, "dataset"])
    assert fixed == {"Cyprus", "Iceland", "Ireland", "Latvia", "Liechtenstein", "Luxembourg"}

    def read(n):
        return pd.read_csv(tmp_path / f"table{n}.csv")

    assert [len(read(n)) for n in range(2, 10)] == [8, 24, 18, 10, 4, 4, 8, 20]
    design = read(1).set_index("component").setting.to_dict()
    assert design["Shared baseline epidemics"] == "25"
    assert design["Neural draws"] == "2000"
    assert design["CFM training days"] == "60 to 180"
    assert design["Tables 2 to 4, Figures 4 and 5"] == "4 / 2000 / 18000"
    assert design["Figure 3"] == "4 / 2500 / 17500"
    assert design["Figure 7"] == "4 / 2000 / 100000"
    assert design["Figure 9 per rolling window"] == "1 / 1000 / 20000"
    assert design["Figures 10 to 12"] == "4 / 1000 / 20000"

    sequential = pd.read_csv(ROOT / "experiments/inputs/sequential.csv")
    assert set(sequential.tau) == {"tau=0.025"}
    assert sequential.quantity.value_counts().to_dict() == {"I": 335, "R": 307}
    assert read(6).query("estimator=='mcmc'").R_rmse.isna().all()
    baseline = pd.read_csv(tmp_path / "baseline_boundary.csv")
    assert (
        len(
            baseline.query(
                "period=='final14' and method!='mcmc' and coverage90>=0.9 and coverage95>=0.95"
            )
        )
        == 6
    )
    swiss = pd.read_csv(tmp_path / "swiss_diagnostics.csv")
    assert (
        len(swiss) == 254
        and swiss.flagged.sum() == 45
        and (swiss.flagged & swiss.final14).sum() == 16
    )
    joint = pd.read_csv(tmp_path / "joint_prior_rmse.csv").iloc[0]
    assert (joint.retries, joint.cases_retried) == (12, 11)
    assert (round(joint.phi, 4), round(joint.sigma, 4)) == (0.0499, 0.0634)
    pdfs = list(tmp_path.glob("*.pdf"))
    assert len(pdfs) == 9
    for pdf in pdfs:
        pages = len(re.findall(rb"/Type\s*/Page\b", pdf.read_bytes()))
        assert pages == (3 if pdf.name.startswith("europe") else 1)


@pytest.mark.parametrize("missing", [False, True])
def test_bad_archive_fails_before_output(tmp_path, missing):
    copy = tmp_path / "experiments"
    shutil.copytree(SCRIPT.parent / "inputs", copy / "inputs")
    for filename in (SCRIPT.name, "paper_tables.py"):
        shutil.copy2(SCRIPT.parent / filename, copy / filename)
    for package in ("paper_figures", "paper_metrics"):
        shutil.copytree(ROOT / "src" / package, tmp_path / "src" / package)
    file = copy / "inputs/swiss_neural.csv"
    if missing:
        file.unlink()
    else:
        file.write_text("invalid")
    result = subprocess.run(
        [sys.executable, str(copy / SCRIPT.name)], text=True, capture_output=True
    )
    assert result.returncode and "reproduction input" in result.stderr
    assert not (tmp_path / "outputs").exists()


def test_eu_mcmc_arguments_and_detect_partial_results(tmp_path, monkeypatch):
    from sbi_bayesianreproductionnumber.evaluation.paper_mcmc import run

    directory = ROOT / "experiments/09_eu_application"
    output = tmp_path / "outputs"
    output.mkdir()
    cfg = yaml.safe_load((directory / "config.yaml").read_text())
    countries = cfg["evaluation"]["countries"]
    d = np.ones((30, 100), dtype="<i8")
    np.savez(output / "eu_observations.npz", D=d, countries=countries)
    cfg["input_sha256"] = hashlib.sha256(d.tobytes()).hexdigest()
    (tmp_path / "config.yaml").write_text(yaml.safe_dump(cfg))
    monkeypatch.setattr(sys, "argv", ["run_mcmc.py"])
    jobs = []
    monkeypatch.setattr(subprocess, "run", lambda cmd, **kw: jobs.append(cmd))
    run(tmp_path)
    assert len(jobs) == 30
    for i, job in enumerate(jobs):
        options = dict(zip(job[3::2], job[4::2], strict=True))
        assert options["--seed"] == str(20260719 + i)
        assert options["--boost-i"] == "10"
        assert job[2] == "src/R/run_ar1.R"
        assert options["--pooled-draws"] == "1000"
        assert options["--fixed-total"] == "21000"
        assert options["--warmup"] == "1000"
        manifest = Path(options["--manifest"])
        info = json.loads(manifest.read_text())
        assert info["dataset_id"] == countries[i]
        assert info["observation_dates"][0] == "2020-08-31"
        assert info["latent_dates"][-1] == "2020-12-07"
        mu = np.loadtxt(manifest.parent / "mean.csv", skiprows=1)
        assert len(mu) == 127 and np.isclose(mu[63], 0.15)
    from paper_metrics.scores import country_reference as reader

    assert reader(tmp_path / "missing", "Austria") is None
    with pytest.raises(ValueError, match="Incomplete European"):
        reader(output / "mcmc", "Austria")


def test_horizon_profiles_and_hardware():
    cfg = yaml.safe_load((ROOT / "experiments/07_horizon_scaling/config.yaml").read_text())
    assert cfg["simulator"]["mean_kind"] == "flat"
    assert cfg["training"]["seeds"] == [0, 1, 2]
    models = json.loads((ROOT / "experiments/inputs/checkpoints.json").read_text())
    rows = [row for row in models if row["study"] == "horizon"]
    from sbi_bayesianreproductionnumber.evaluation.horizons import sample_batch

    assert len(rows) == 30 and all(row["sample_batch"] == sample_batch(row["T"]) for row in rows)
    assert [
        (row["T"], row["method"], row["training_seed"])
        for row in rows
        if row["evaluation_gpu"] != "NVIDIA GeForce RTX 2080 Ti"
    ] == [(500, "cfm", 1)]
