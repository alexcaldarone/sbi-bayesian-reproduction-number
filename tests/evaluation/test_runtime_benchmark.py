from __future__ import annotations

import json

from scripts.benchmark_runtime import _read_training_time, collect_mcmc


def test_training_time_supports_nested_timing(tmp_path):
    path = tmp_path / "metrics.json"
    path.write_text(json.dumps({"timing": {"training_seconds": 12.5}}))
    assert _read_training_time(path) == 12.5


def test_collect_mcmc_summarizes_completed_metadata(tmp_path):
    fit = tmp_path / "mcmc_ar1" / "dataset_000"
    fit.mkdir(parents=True)
    (fit / "metadata.json").write_text(json.dumps({
        "converged": True,
        "latent_prior": "ar1",
        "obs_model": "poisson",
        "wall_seconds": 8.0,
        "cpu_seconds": 12.0,
    }))
    summary, records = collect_mcmc(tmp_path)
    assert summary["n_completed"] == 1
    assert summary["n_converged"] == 1
    assert summary["wall_seconds"]["median_seconds"] == 8.0
    assert summary["cpu_hours"]["median_seconds"] == 12.0 / 3600.0
    assert records[0]["method"] == "mcmc_ar1_poisson"
