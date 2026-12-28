"""Archived scores and fresh estimates must keep the same statistical conventions."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.stats import kstest

from paper_metrics import swiss
from paper_metrics.scaling import horizon_case
from paper_metrics.scores import (
    SCORE_FIELDS,
    WINDOWS,
    interval_scores,
    interval_summary,
    pool_scores,
    rank_ks,
    saved_cases,
    score_days,
)

INPUTS = Path(__file__).resolve().parents[2] / "experiments/inputs"


def test_recovery_reuses_full_draw_intervals_and_strict_ranks():
    # A two-draw CRPS subset disagrees with the pooled median on purpose.
    q = np.tile([[0, 0, 1, 2, 2]], (17, 1)).T
    truth = np.arange(17) % 3
    draws = np.stack([np.zeros(17), truth])
    row = score_days(truth, draws, np.log1p(q), discrete=True)
    np.testing.assert_array_equal(row["rank"], truth > 0)
    np.testing.assert_allclose(row["crps"], np.log1p(truth) / 4)
    np.testing.assert_allclose(row["squared_error"], (np.log1p(truth) - np.log(2)) ** 2)
    archive = {"mcmc__log1p_I__" + k: row[k][None, :] for k in SCORE_FIELDS}
    restored = saved_cases(archive, "mcmc", "log1p_I", 1, 17)
    for window in WINDOWS.values():
        assert pool_scores(restored, 2, window=window) == pool_scores([row], 2, window=window)


def test_horizon_ties_are_measured_after_the_original_log_transform():
    truth = np.array([1000], dtype=np.float32)
    samples = np.stack([np.nextafter(truth, np.float32(0)), truth])
    assert samples[0, 0] < truth[0]
    assert horizon_case("log1p_I", truth, samples)["rank"][0] == 0
    assert score_days(truth, samples, discrete=True)["rank"][0] == 1


@pytest.mark.parametrize("midpoint", [False, True])
def test_histogram_ks_matches_individual_ranks_with_ties(midpoint):
    ranks = np.array([0, 0, 1, 3, 5, 5])
    grid = (ranks + 0.5) / 6 if midpoint else ranks / 5
    assert rank_ks(np.bincount(ranks), midpoint=midpoint) == pytest.approx(
        kstest(grid, "uniform").statistic
    )


def test_invalid_interval_is_a_miss_in_both_formats():
    y = np.array([1.0, 2.0, 3.0])
    q = np.array([[0, 1, 2], [1, 3, 5], [2, np.nan, 6]])
    live = interval_scores(y, q)
    assert live == {**interval_summary(5.0, 2, 3), "invalid_intervals": 1}


def test_long_swiss_dates_are_corrected_only_for_historical_exports(tmp_path):
    ref = INPUTS / "sequential.csv"
    saved = swiss.long_series(INPUTS, ref)
    for method in ("bayesflow", "cfm"):
        for approach in ("direct", "rolling"):
            old = pd.read_csv(INPUTS / f"{approach}_{method}.csv")
            bands = {
                k: old[[k + "_" + q for q in swiss.QUANTILES]].to_numpy().T for k in ("R", "I")
            }
            name = f"swiss_direct_{method}" if approach == "direct" else f"rolling_{method}"
            np.savez(
                tmp_path / f"{name}.npz",
                dates=swiss.LONG_DATES.strftime("%Y-%m-%d").to_numpy(dtype=str),
                **bands,
            )
    fresh = swiss.long_series(tmp_path, ref, tmp_path)
    for key in saved:
        for target in ("R", "I"):
            np.testing.assert_array_equal(saved[key][target], fresh[key][target])
    pd.testing.assert_frame_equal(
        swiss.summarize(saved, long=True), swiss.summarize(fresh, long=True), check_exact=True
    )


def test_fixed_swiss_smoke_uses_the_short_calendar_and_no_self_comparison():
    frame = pd.read_csv(INPUTS / "swiss_neural.csv", parse_dates=["date"])
    short = frame.loc[frame.date.isin(swiss.SHORT_DATES[:39])]
    config = {"simulator": {"observation_length": 12, "k_m": 28}}
    summary = swiss.summarize(swiss.fresh_fixed(config, short))
    assert "rmse" not in summary
    assert set(summary.loc[summary.target == "R", "days"]) == {11}
    assert set(summary.loc[summary.target == "I", "days"]) == {39, 25, 14}
    with pytest.raises(ValueError, match="Expected 127"):
        swiss.fixed_series(short, require_reference=False)
    fixed = swiss.comparison_table(swiss.summarize(swiss.saved_fixed(INPUTS))).set_index(
        "estimator"
    )
    assert np.isnan(fixed.at["mcmc", "R_rmse"])
    assert fixed.at["mcmc", "I_width90"] > 0
