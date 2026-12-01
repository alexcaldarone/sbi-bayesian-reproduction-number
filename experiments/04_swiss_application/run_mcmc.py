#!/usr/bin/env python3
"""Run the fresh-training Swiss recipe through the validated global sampler."""
from __future__ import annotations
from datetime import date
from pathlib import Path
import shutil
import subprocess
import numpy as np
import yaml
from sbi_bayesianreproductionnumber.evaluation.reference_contract import write_contract

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUTPUT = HERE / "outputs"
R_RUNNER = ROOT / "scripts/run_validated_reference.R"

def main() -> None:
    config = yaml.safe_load((HERE / "config.yaml").read_text())
    observations_path = OUTPUT / "swiss_observations.npz"
    if not observations_path.exists():
        raise FileNotFoundError("first run: uv run python experiments/04_swiss_application/run.py prepare")
    rscript = shutil.which("Rscript")
    if rscript is None:
        raise RuntimeError("Rscript is not installed or is not on PATH")
    with np.load(observations_path) as data:
        detections = data["D"]
    # Canonical rounding is performed once in prepare, never only for R.
    if not np.isfinite(detections).all() or np.any(detections < 0) or np.any(detections != np.rint(detections)):
        raise ValueError("rerun prepare to supply canonical integer detections to all methods")
    expected = {"observation_length":100,"latent":"ou","k_m":28,"k_w":12,"lam0":300.0,"phi":.95,"sigma":.08,"mean_kind":"smooth","observation":"poisson"}
    if any(config["simulator"].get(k) != v for k,v in expected.items()):
        raise ValueError("this recipe must match the frozen baseline simulator profile")
    directory = OUTPUT / "reference_contract"
    write_contract(directory, detections, dataset_id="swiss_t100",
                   observed_start=date.fromisoformat(str(config["evaluation"]["start_date"])),
                   provenance={"recipe":"04_swiss_application","profile":"fresh Experiment01 checkpoints; separate from archived-checkpoint campaign"})
    settings = config["mcmc"]
    command = [rscript,"--vanilla",str(R_RUNNER),"--repo-root",str(ROOT),
               "--manifest",str(directory/"manifest.json"),"--output-dir",str(OUTPUT/"mcmc"),
               "--seed",str(config["seeds"]["mcmc"])]
    for argument,key in [("chains","chains"),("cores","cores"),("warmup","warmup"),
                         ("block","block"),("max-retained","max_retained"),
                         ("max-seconds","max_seconds"),("boost-i","boost_I")]:
        command += ["--"+argument,str(settings[key])]
    subprocess.run(command,check=True,cwd=ROOT)

if __name__ == "__main__":
    main()
