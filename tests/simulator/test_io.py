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
    (d / "epidemics.csv").write_text("tau,log_R0,D_0,D_1\n0.05,0.1,3,4\n0.06,0.2,5,6\n")
    (d / "metadata.json").write_text(json.dumps({"lam0_seed": 10.0}))
    ds = load_simulated_dataset(d)
    assert ds["L"] is None
    assert ds["theta"].shape == (2, 2)
    assert ds["D"].shape == (2, 2)


def test_missing_csv_or_metadata_raises(tmp_path):
    d = tmp_path / "empty"
    d.mkdir()
    with pytest.raises(FileNotFoundError):
        load_simulated_dataset(d)

    (d / "epidemics.csv").write_text("tau,log_R0,D_0\n0.05,0.1,3\n")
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
