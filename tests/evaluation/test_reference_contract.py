from datetime import date
from pathlib import Path
import json
import subprocess
import shutil

import numpy as np
import pytest
from scipy.stats import multivariate_normal, poisson

from sbi_bayesianreproductionnumber.evaluation.reference_contract import (
    BASELINE_IDS, SUBSET_SEED, write_contract,
)
from sbi_bayesianreproductionnumber.evaluation.mcmc import ar1_precision

ROOT = Path(__file__).resolve().parents[2]
SAMPLER = ROOT / "third_party/BayesianReproductionNumber-negativebinomial/functions_MCMC_R.R"


def test_frozen_subset_and_swiss_geometry(tmp_path):
    assert tuple(sorted(np.random.default_rng(SUBSET_SEED).choice(200,25,replace=False))) == BASELINE_IDS
    m = write_contract(tmp_path,np.arange(100),dataset_id="swiss",observed_start=date(2020,8,31))
    assert (m["observation_dates"][0],m["observation_dates"][-1]) == ("2020-08-31","2020-12-08")
    assert (m["latent_dates"][0],m["latent_dates"][-1]) == ("2020-08-03","2020-12-07")
    assert m["latent_dates"][-14] == "2020-11-24"
    assert len(m["latent_dates"]) == 127
    assert m["latent_indices"] == list(range(-27,100))


@pytest.mark.parametrize("d", [[1.5,2],[-1,0],[np.nan,1]])
def test_contract_rejects_noncanonical_counts(tmp_path,d):
    with pytest.raises(ValueError): write_contract(tmp_path,np.array(d),dataset_id="bad")


@pytest.mark.skipif(shutil.which("Rscript") is None, reason="Rscript is unavailable")
def test_capped_L_acceptance_against_scipy():
    code = f'''source("{SAMPLER}");set.seed(7)
    I<-c(0,2,0,4,1,0); L<-c(-.3,.2,1,-.7); w<-c(.7,.3); mu<-c(.1,.2,.1,0)
    fit<-update.L(L,I,w,1.5,.025,latent_prior="ar1",phi=.9,innovation_sigma=.2,mu=mu,lambda_cap=.8)
    cat(jsonlite::toJSON(list(M=fit$M,acc=fit$acc),digits=17))'''
    r = json.loads(subprocess.check_output(["Rscript","--vanilla","-e",code],text=True))
    current = np.array([-.3,.2,1,-.7]); proposed = np.array(r["M"])
    counts = np.array([0,2,0,4,1,0]); mu = np.array([.1,.2,.1,0])
    kappa = np.array([.7*counts[s+1]+.3*counts[s] for s in range(4)])
    Q0 = ar1_precision(4,.9,.2)
    def target(x):
        return -.5*(x-mu)@Q0@(x-mu)+poisson.logpmf(counts[2:],np.minimum(kappa*np.exp(x),.8)).sum()
    def proposal(to,fr):
        lam=np.minimum(kappa*np.exp(fr),.8);Q=Q0+np.diag(lam)
        b=Q0@mu+counts[2:]-(1-fr)*lam
        return multivariate_normal.logpdf(to,mean=np.linalg.solve(Q,b),cov=np.linalg.inv(Q))
    expected=target(proposed)-target(current)+proposal(current,proposed)-proposal(proposed,current)
    np.testing.assert_allclose(r["acc"][-1],expected,atol=1e-10)


@pytest.mark.skipif(shutil.which("Rscript") is None, reason="Rscript is unavailable")
def test_frozen_runner_rejects_modified_input(tmp_path):
    write_contract(tmp_path,np.ones(30),dataset_id="test")
    (tmp_path/"detections.csv").write_text("detections\n"+"2\n"*30)
    result=subprocess.run(["Rscript","--vanilla",str(ROOT/"scripts/run_mcmc_reference.R"),
        "--manifest",str(tmp_path/"manifest.json"),"--output-dir",str(tmp_path/"out")],capture_output=True,text=True)
    assert result.returncode != 0
    assert "hash mismatch" in result.stderr
