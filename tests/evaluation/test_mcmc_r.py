from __future__ import annotations

import csv
from pathlib import Path
import shutil
import subprocess

import numpy as np
import pytest
from scipy.stats import nbinom, poisson


REPO_ROOT = Path(__file__).resolve().parents[2]
R_SCRIPT = REPO_ROOT / "third_party" / "BayesianReproductionNumber-negativebinomial" / "functions_MCMC_R.R"


pytestmark = pytest.mark.skipif(shutil.which("Rscript") is None, reason="Rscript is unavailable")


def _r_values(expression: str) -> np.ndarray:
    command = f'source("{R_SCRIPT}"); cat(paste({expression}, collapse=","))'
    output = subprocess.check_output(["Rscript", "-e", command], text=True)
    return np.fromstring(output, sep=",")


def test_r_ar1_precision_matches_python_formula():
    from sbi_bayesianreproductionnumber.evaluation.mcmc import ar1_precision

    values = _r_values('as.vector(build.L.prior(6, "ar1", phi=.91, innovation_sigma=.08)$Q)')
    # R serializes matrices column-major.
    actual = values.reshape((6, 6), order="F")
    np.testing.assert_allclose(actual, ar1_precision(6, 0.91, 0.08), rtol=1e-12)


def test_r_negative_binomial_parameterization_and_poisson_limit():
    count, mean, gamma = 12, 17.3, 100.0
    probability = gamma / (mean + gamma)
    r_logpmf = _r_values(
        f"dnbinom({count}, size={gamma}, prob={probability}, log=TRUE)"
    )[0]
    np.testing.assert_allclose(r_logpmf, nbinom.logpmf(count, gamma, probability), rtol=1e-12)

    large_gamma = 1e8
    large_probability = large_gamma / (mean + large_gamma)
    r_nb, r_poisson = _r_values(
        f"c(dnbinom({count}, size={large_gamma}, prob={large_probability}, log=TRUE), "
        f"dpois({count}, lambda={mean}, log=TRUE))"
    )
    np.testing.assert_allclose(r_nb, r_poisson, atol=2e-6)
    np.testing.assert_allclose(r_poisson, poisson.logpmf(count, mean), rtol=1e-12)


def test_r_em_handles_zero_detection_series():
    expression = (
        'local({ T <- 60; K.w <- 12; K.m <- 28; '
        'M <- f.detect.const(f.delay.const(K.m=K.m)$m.0, T, K.w); '
        'psi <- c(rep(0, K.m-10), rep(0, T), rep(0, 9)); '
        'fit <- f.EM(rep(0, T), M, em.iter=3, psi.0=psi); '
        'as.numeric(all(is.finite(fit$psi))) })'
    )
    assert _r_values(expression)[0] == 1.0


def test_r_runner_completes_a_tiny_fit(tmp_path: Path):
    rscript = shutil.which("Rscript")
    assert rscript is not None
    detections = tmp_path / "detections.csv"
    with detections.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["D"])
        writer.writerows([[3]] * 30)

    output = tmp_path / "mcmc"
    subprocess.run(
        [
            rscript,
            "--vanilla",
            "scripts/run_mcmc_reference.R",
            "--repo-root",
            str(REPO_ROOT),
            "--dataset-id",
            "tiny",
            "--detections-path",
            str(detections),
            "--output-dir",
            str(output),
            "--latent-prior",
            "ar1",
            "--obs-model",
            "poisson",
            "--phi",
            "0.95",
            "--innovation-sigma",
            "0.08",
            "--lam0",
            "300",
            "--seed",
            "1",
            "--n-chains",
            "2",
            "--cores",
            "1",
            "--burn-in",
            "1",
            "--n-samples",
            "2",
            "--max-retained",
            "2",
            "--n-pooled",
            "2",
        ],
        check=True,
        cwd=REPO_ROOT,
    )
    assert (output / "completed.flag").is_file()
    assert (output / "quantiles.csv").is_file()
