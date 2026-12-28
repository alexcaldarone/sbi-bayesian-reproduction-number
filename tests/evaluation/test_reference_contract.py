import json
import shutil
import subprocess
from datetime import date
from pathlib import Path

import numpy as np
import pytest
import yaml
from scipy.stats import multivariate_normal, poisson

from paper_metrics.scores import (
    interval_scores,
    pool_scores,
    score_days,
)
from sbi_bayesianreproductionnumber.evaluation.mcmc import ar1_precision
from sbi_bayesianreproductionnumber.evaluation.paper_mcmc import (
    figure_detections,
    fits,
    quantiles,
    settings,
    verify_figure_fits,
)
from sbi_bayesianreproductionnumber.evaluation.reference_contract import (
    BASELINE_IDS,
    SUBSET_SEED,
    write_contract,
)

ROOT = Path(__file__).resolve().parents[2]
SAMPLER = ROOT / "src/R/kunsch_sigrist/common.R"


@pytest.fixture(scope="module")
def r_reference():
    if shutil.which("Rscript") is None:
        pytest.skip("Rscript is unavailable")
    result = subprocess.run(
        [
            "Rscript",
            "--vanilla",
            "-e",
            'stopifnot(requireNamespace("jsonlite", quietly=TRUE),requireNamespace("posterior", quietly=TRUE))',
        ],
        capture_output=True,
    )
    if result.returncode:
        pytest.skip("install the reference dependencies with src/R/install_packages.R")


def test_frozen_subset_and_swiss_geometry(tmp_path):
    assert (
        tuple(sorted(np.random.default_rng(SUBSET_SEED).choice(200, 25, replace=False)))
        == BASELINE_IDS
    )
    m = write_contract(
        tmp_path, np.arange(100), dataset_id="swiss", observed_start=date(2020, 8, 31)
    )
    assert (m["observation_dates"][0], m["observation_dates"][-1]) == ("2020-08-31", "2020-12-08")
    assert (m["latent_dates"][0], m["latent_dates"][-1]) == ("2020-08-03", "2020-12-07")
    assert m["latent_dates"][-14] == "2020-11-24"
    assert len(m["latent_dates"]) == 127
    assert m["latent_indices"] == list(range(-27, 100))


@pytest.mark.parametrize("d", [[1.5, 2], [-1, 0], [np.nan, 1]])
def test_contract_rejects_noncanonical_counts(tmp_path, d):
    with pytest.raises(ValueError):
        write_contract(tmp_path, np.array(d), dataset_id="bad")


def test_capped_L_acceptance_against_scipy(r_reference):
    code = f'''source("{SAMPLER}");source("{SAMPLER.with_name("ar1.R")}");set.seed(7)
    I<-c(0,2,0,4,1,0); L<-c(-.3,.2,1,-.7); w<-c(.7,.3); mu<-c(.1,.2,.1,0)
    prior<-build.L.prior(length(L),"ar1",phi=.9,innovation_sigma=.2,mu=mu)
    fit<-update_ar1_L(L,I,w,prior,lambda_cap=.8)
    cat(jsonlite::toJSON(list(M=fit$M,acc=fit$acc),digits=17))'''
    r = json.loads(subprocess.check_output(["Rscript", "--vanilla", "-e", code], text=True))
    current = np.array([-0.3, 0.2, 1, -0.7])
    proposed = np.array(r["M"])
    counts = np.array([0, 2, 0, 4, 1, 0])
    mu = np.array([0.1, 0.2, 0.1, 0])
    kappa = np.array([0.7 * counts[s + 1] + 0.3 * counts[s] for s in range(4)])
    Q0 = ar1_precision(4, 0.9, 0.2)

    def target(x):
        return (
            -0.5 * (x - mu) @ Q0 @ (x - mu)
            + poisson.logpmf(counts[2:], np.minimum(kappa * np.exp(x), 0.8)).sum()
        )

    def proposal(to, fr):
        lam = np.minimum(kappa * np.exp(fr), 0.8)
        Q = Q0 + np.diag(lam)
        b = Q0 @ mu + counts[2:] - (1 - fr) * lam
        return multivariate_normal.logpdf(to, mean=np.linalg.solve(Q, b), cov=np.linalg.inv(Q))

    expected = (
        target(proposed)
        - target(current)
        + proposal(current, proposed)
        - proposal(proposed, current)
    )
    np.testing.assert_allclose(r["acc"][-1], expected, atol=1e-10)


def test_frozen_runner_rejects_modified_input(tmp_path, r_reference):
    write_contract(tmp_path, np.ones(30), dataset_id="test")
    (tmp_path / "detections.csv").write_text("detections\n" + "2\n" * 30)
    result = subprocess.run(
        [
            "Rscript",
            "--vanilla",
            str(ROOT / "src/R/run_ar1.R"),
            "--manifest",
            str(tmp_path / "manifest.json"),
            "--output-dir",
            str(tmp_path / "out"),
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode != 0
    assert "hash mismatch" in result.stderr


def config_for(number):
    path = next((ROOT / "experiments").glob(f"{number:02d}_*/config.yaml"))
    return yaml.safe_load(path.read_text())


@pytest.mark.parametrize(
    ("number", "n", "draws"), [(1, 25, 2000), (2, 200, 1000), (3, 150, 1000), (4, 1, 2000)]
)
def test_submission_protocol(number, n, draws):
    config = config_for(number)
    jobs = [job for name in settings(config) for job in fits(config, name, False)]
    assert len({j.name for j in jobs}) == n == len(jobs)
    assert config["evaluation"]["posterior_draws"] == draws
    assert all(j.chains == 4 and j.warmup == 2000 for j in jobs)
    assert all(j.retained == (100000 if number == 4 else 18000) for j in jobs)
    assert all(j.boost == (5 if number == 4 else 1) for j in jobs)
    if number == 1:
        assert [j.case for j in jobs if j.seed == SUBSET_SEED] == [86, 99, 143]
    if number == 2:
        assert next(j.seed for j in jobs if j.name == "O3_006") == 20280721
    if number == 3:
        assert all(j.seed == 1207 + j.case for j in jobs)


def test_tiny_fixed_protocol_reports_nonconvergence_and_checks_inputs(tmp_path, r_reference):
    job = fits(config_for(1), "baseline", True)[0]
    d = np.full(12, 3.0)
    job.run(ROOT, tmp_path, d)
    meta = job.verify(tmp_path, d)
    assert meta["completed"] and not meta["diagnostics_passed"]
    assert meta["diagnostic_policy"] == "report_only"
    folder = tmp_path / "mcmc" / job.name
    assert quantiles(folder, 39)["R"].shape == (5, 39)
    job.run(ROOT, tmp_path, d)
    assert job.verify(tmp_path, d) == meta
    with pytest.raises(ValueError, match="different frozen"):
        job.run(ROOT, tmp_path, d + 1)
    with pytest.raises(ValueError, match="detections differ"):
        job.verify(tmp_path, d + 1)


def test_pooled_rank_midpoints_and_discrete_ties():
    x = np.array([[0, 3], [0, 4], [1, 6]])
    row = score_days([0, 4], x, discrete=True)
    np.testing.assert_array_equal(row["rank"], [0, 1])
    np.testing.assert_array_equal(row["ties"], [2, 1])
    assert pool_scores([row], 3)["ks_distance"] == pytest.approx(1 - 1.5 / 4)
    assert pool_scores([row], 3)["rmse"] == 0


def test_invalid_bounds_remain_in_coverage_denominator():
    result = interval_scores(np.ones(2), np.array([[0, 0], [1, 1], [np.nan, 2]]))
    assert result == {"rmse": 0.0, "coverage90": 0.5, "invalid_intervals": 1}


def test_illustrations_and_country_fits_match_saved_protocols():
    import pandas as pd

    experiments = ROOT / "experiments"
    archive = pd.read_csv(experiments / "inputs/figure_diagnostics.csv").set_index("dataset")
    for number, setting in [(1, "examples"), (9, "europe")]:
        cfg = config_for(number)
        jobs = fits(cfg, setting, False)
        assert len(jobs) == (4 if number == 1 else 30)
        for job in jobs:
            row = archive.loc[job.name]
            assert (job.seed, job.boost, job.warmup, job.retained) == (
                row.seed, row.boost_I, row.warmup, row.max_retained
            )
            assert job.chains == row.chains == 4
            assert job.pooled_draws == row.pooled_draws == 1000
    directory = experiments / "01_paired_recovery"
    data = figure_detections(directory, config_for(1), directory, "examples", False)
    assert data.shape == (4, 100)


def test_pooled_quantiles_use_the_exported_draws(tmp_path, r_reference):
    import pandas as pd

    from paper_metrics.scores import country_reference

    config = config_for(9)
    config["evaluation"]["posterior_draws"] = 7
    output = tmp_path / ".smoke"
    output.mkdir()
    job = fits(config, "europe", True)[0]
    np.savez(output / "eu_observations.npz", countries=[job.name], D=np.full((1, 12), 4))
    data = figure_detections(tmp_path, config, output, "europe", True)
    job.run(ROOT, output, data[0])
    verify_figure_fits(tmp_path, config, output, "europe")
    directory = output / "mcmc" / job.name
    draws = pd.read_csv(directory / "posterior_L.csv.gz").to_numpy()
    assert draws.shape == (7, 39)
    q = country_reference(output / "mcmc", job.name, 39)["R"]
    np.testing.assert_allclose(q, np.quantile(np.exp(draws), [.05, .5, .95], axis=0))
