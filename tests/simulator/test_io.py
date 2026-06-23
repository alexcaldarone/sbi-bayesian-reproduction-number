"""Tests for loading simulated-dataset directories."""

import json

import pytest
import torch

from sbi_bayesianreproductionnumber.simulator.io import load_simulated_dataset


def test_load_simulated_dataset_parses_tensors_and_metadata(tmp_dataset_dir):
    dir_path, info = tmp_dataset_dir
    ds = load_simulated_dataset(dir_path)

    assert ds["theta"].shape == (info["n"], 2)
    assert ds["D"].shape == (info["n"], info["T"])
    assert ds["L"] is not None
    assert ds["L"].shape == (info["n"], info["n_dyn"])
    assert ds["theta"].dtype == torch.float32
    assert ds["lam0_seed"] == pytest.approx(info["lam0_seed"])
    assert ds["metadata"]["note"] == "tiny test dataset"


def test_load_simulated_dataset_without_L_columns(tmp_path):
    d = tmp_path / "noL"
    d.mkdir()
    (d / "epidemics.csv").write_text("tau2,log_R0,D_0,D_1\n0.05,0.1,3,4\n0.06,0.2,5,6\n")
    (d / "metadata.json").write_text(json.dumps({"lam0_seed": 10.0}))
    ds = load_simulated_dataset(d)
    assert ds["L"] is None
    assert ds["theta"].shape == (2, 2)
    assert ds["D"].shape == (2, 2)


def test_load_simulated_dataset_with_I_columns(tmp_path):
    d = tmp_path / "withI"
    d.mkdir()
    (d / "epidemics.csv").write_text(
        "tau2,log_R0,L_0,L_1,I_0,I_1,D_0,D_1\n"
        "0.05,0.1,0.0,0.1,10,12,3,4\n"
        "0.06,0.2,0.2,0.3,20,22,5,6\n"
    )
    (d / "metadata.json").write_text(json.dumps({"lam0_seed": 10.0}))
    ds = load_simulated_dataset(d)
    assert ds["I"] is not None
    assert ds["I"].shape == (2, 2)
    assert ds["L"].shape == (2, 2)
    assert ds["D"].shape == (2, 2)
    assert ds["I"].dtype == torch.float32


def test_load_simulated_dataset_without_I_columns_returns_none(tmp_path):
    d = tmp_path / "noI"
    d.mkdir()
    (d / "epidemics.csv").write_text("tau2,log_R0,D_0,D_1\n0.05,0.1,3,4\n")
    (d / "metadata.json").write_text(json.dumps({"lam0_seed": 10.0}))
    ds = load_simulated_dataset(d)
    assert ds["I"] is None


def test_missing_csv_or_metadata_raises(tmp_path):
    d = tmp_path / "empty"
    d.mkdir()
    with pytest.raises(FileNotFoundError):
        load_simulated_dataset(d)

    (d / "epidemics.csv").write_text("tau2,log_R0,D_0\n0.05,0.1,3\n")
    with pytest.raises(FileNotFoundError):  # metadata.json still missing
        load_simulated_dataset(d)


def test_bad_schema_raises(tmp_path):
    d = tmp_path / "bad"
    d.mkdir()
    # missing log_R0 and no D_* columns
    (d / "epidemics.csv").write_text("tau,foo\n0.05,1\n")
    (d / "metadata.json").write_text(json.dumps({"lam0_seed": 10.0}))
    with pytest.raises(ValueError):
        load_simulated_dataset(d)
