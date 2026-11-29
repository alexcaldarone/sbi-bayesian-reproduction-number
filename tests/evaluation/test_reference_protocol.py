"""Scientific runner checks: restart identity and diagnostics cannot bless a stuck chain."""
import json
import os
from pathlib import Path
import subprocess
import shutil
import pytest

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
pytestmark = pytest.mark.skipif(shutil.which("Rscript") is None, reason="Rscript is unavailable")


def run(out, maximum):
    subprocess.run(['Rscript','--vanilla','scripts/run_validated_reference.R',
        '--manifest','review_results/inputs/baseline_099/manifest.json',
        '--output-dir',str(out),'--warmup','2','--block','4','--max-retained',str(maximum),
        '--chains','2','--cores','1'],cwd=ROOT,check=True,capture_output=True)


def test_resume_matches_uninterrupted_rng_stream(tmp_path):
    resumed=tmp_path/'resumed';whole=tmp_path/'whole'
    run(resumed,4);run(resumed,8);run(whole,8)
    code=f'''a<-readRDS("{resumed}/chain_1.rds");b<-readRDS("{whole}/chain_1.rds")
    stopifnot(identical(a$draws_L,b$draws_L),identical(a$draws_I,b$draws_I),identical(a$rng,b$rng))'''
    subprocess.run(['Rscript','--vanilla','-e',code],check=True)
    metadata=json.loads((resumed/'metadata.json').read_text())
    assert metadata['completed'] and not metadata['passed']
    assert not (resumed/'diagnostics_passed.flag').exists()


def test_constant_trace_is_not_a_determinism_proof():
    code='''source("scripts/reference_protocol.R");set.seed(1)
    c<-list(mu=c(0,0),M=diag(2),D=c(0,1),config=list(rhat_threshold=1.01,ess_threshold=400))
    states<-lapply(1:4,function(i)list(draws_L=matrix(rnorm(8000),2),draws_I=rbind(rep(0,4000),rpois(4000,3))))
    d<-reference_diagnostics(states,c);stopifnot(d$passed,sum(d$frame$deterministic)==1)
    states<-lapply(states,function(s){s$draws_I[2,]<-1;s})
    d<-reference_diagnostics(states,c);stopifnot(!d$passed,!d$frame$deterministic[4])'''
    subprocess.run(['Rscript','--vanilla','-e',code],cwd=ROOT,check=True)


def test_export_quantiles_pool_draws_instead_of_averaging_chains(tmp_path):
    code=f'''source("scripts/reference_protocol.R")
    states<-list(list(draws_L=matrix(0,2,3000),draws_I=matrix(0,2,3000)),
                 list(draws_L=matrix(log(100),2,3000),draws_I=matrix(100,2,3000)))
    c<-list(out="{tmp_path}",config=list(seed=1));export_reference_draws(states,c)
    q<-read.csv(file.path(c$out,"quantiles_all_retained.csv"))
    stopifnot(all(q$q05[q$target=="I"]==0),all(q$q95[q$target=="I"]==100),all(q$q50[q$target=="I"]==50))
    stopifnot(nrow(read.csv(gzfile(file.path(c$out,"posterior_I.csv.gz"))))==2000)'''
    subprocess.run(['Rscript','--vanilla','-e',code],cwd=ROOT,check=True)
