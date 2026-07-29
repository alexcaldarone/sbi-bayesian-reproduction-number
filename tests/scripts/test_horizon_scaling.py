from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from scripts._horizon_scaling_common import (
    simulate_fixed_horizon_split,
    status_summary,
    trajectory_status,
)
from scripts.evaluate_horizon_scaling import aggregate_run
from scripts.summarize_horizon_scaling import (
    aggregate_accuracy,
    aggregate_inference_timings,
    hierarchical_metric,
)
from sbi_bayesianreproductionnumber.simulator.constants import K_m, K_w, LAM_NUMERIC_CAP


def test_fixed_horizon_simulation_is_deterministic_and_aligned():
    kwargs = dict(
        n=3,
        T=16,
        lam0=30.0,
        phi=0.95,
        sigma=0.08,
        mean_kind="flat",
        observation="poisson",
        gamma=None,
        seed=91,
        log_every=0,
    )
    first, _ = simulate_fixed_horizon_split(**kwargs)
    second, _ = simulate_fixed_horizon_split(**kwargs)

    assert first["D"].shape == (3, 16)
    assert first["L"].shape == first["I"].shape == (3, 16 + K_m - 1)
    assert torch.equal(first["trajectory_id"], torch.arange(3))
    for key in ("L", "I", "D", "extinct", "capped", "nonfinite", "regular"):
        assert torch.equal(first[key], second[key])


def test_trajectory_status_definitions_and_binomial_se():
    I = torch.ones(4, K_w + 2)
    D = torch.ones(4, 5)
    I[0, -K_w:] = 0
    I[1, 2] = LAM_NUMERIC_CAP
    I[2, 1] = float("nan")
    status = trajectory_status(I, D)

    assert status["extinct"].tolist() == [True, False, False, False]
    assert status["capped"].tolist() == [False, True, False, False]
    assert status["nonfinite"].tolist() == [False, False, True, False]
    assert status["regular"].tolist() == [False, False, False, True]
    summary = status_summary({**status, "D": D})
    assert summary["n"] == 4
    assert summary["regular_rate"] == 0.25
    assert np.isclose(summary["regular_se"], np.sqrt(0.25 * 0.75 / 4))


def test_hierarchical_metric_reports_rmse_and_finite_standard_error():
    frame = pd.DataFrame({
        "epidemic_id": [0, 1, 0, 1],
        "training_seed": [0, 0, 1, 1],
        "mse": [1.0, 4.0, 1.0, 4.0],
    })
    estimate, standard_error = hierarchical_metric(
        frame,
        "mse",
        "rmse",
        repetitions=100,
        rng=np.random.default_rng(7),
    )
    assert np.isclose(estimate, np.sqrt(2.5))
    assert np.isfinite(standard_error)
    assert standard_error > 0


def test_overlapping_extinct_and_capped_case_enters_both_diagnostic_strata():
    rows = pd.DataFrame({
        "method": ["cfm", "cfm"],
        "T": [20, 20],
        "training_seed": [0, 0],
        "epidemic_id": [0, 1],
        "target": ["L", "L"],
        "region": ["whole", "whole"],
        "status": ["capped", "regular"],
        "extinct": [True, False],
        "capped": [True, False],
        "mse": [1.0, 4.0],
        "crps": [0.5, 1.0],
        "coverage90": [0.8, 0.9],
        "width90": [1.0, 2.0],
        "nonfinite_rate": [0.0, 0.0],
    })
    run = aggregate_run(rows, {"L_whole": np.array([[1], [2]])}, n_post=4)
    assert run.loc[run["stratum"] == "extinct", "n_epidemics"].item() == 1
    assert run.loc[run["stratum"] == "capped", "n_epidemics"].item() == 1

    aggregate = aggregate_accuracy(rows, repetitions=10, seed=3)
    strata = set(aggregate["stratum"])
    assert {"all", "regular", "extinct", "capped"}.issubset(strata)


def test_inference_timing_summary_uses_raw_repetitions_for_standard_error():
    timings = pd.DataFrame({
        "method": ["cfm", "cfm"],
        "T": [100, 100],
        "training_seed": [0, 0],
        "seconds_per_dataset": [2.0, 4.0],
        "n_datasets": [25, 25],
        "n_post": [1000, 1000],
        "n_ode_steps": [100, 100],
    })
    summary = aggregate_inference_timings(timings).iloc[0]
    assert summary["mean_seconds_per_dataset"] == 3.0
    assert summary["standard_error_seconds_per_dataset"] == 1.0
    assert summary["median_seconds_per_dataset"] == 3.0
    assert summary["iqr_seconds_per_dataset"] == 1.0
