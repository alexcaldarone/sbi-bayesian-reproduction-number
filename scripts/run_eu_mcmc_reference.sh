#!/bin/bash
#SBATCH --job-name=eu-mcmc
#SBATCH --output=logs/eu_mcmc_%A_%a.out
#SBATCH --error=logs/eu_mcmc_%A_%a.err
#SBATCH --time=24:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=6G

set -euo pipefail
mkdir -p logs

# Euler batch jobs do not expose R unless its module is loaded. Respect an
# explicit executable when provided, otherwise load the same R module as the
# general MCMC array runners.
if [[ -n "${RSCRIPT_BIN:-}" ]]; then
  if [[ ! -x "$RSCRIPT_BIN" ]]; then
    echo "RSCRIPT_BIN is not executable: $RSCRIPT_BIN" >&2
    exit 127
  fi
elif ! command -v Rscript >/dev/null 2>&1; then
  module load stack/2024-06 r/4.4.0
  RSCRIPT_BIN="$(command -v Rscript)"
else
  RSCRIPT_BIN="$(command -v Rscript)"
fi

if ! "$RSCRIPT_BIN" --vanilla -e \
  'quit(status=if (all(vapply(c("coda", "jsonlite"), requireNamespace, logical(1), quietly=TRUE))) 0 else 1)'; then
  echo "The R packages 'coda' and 'jsonlite' are required in the active R library." >&2
  exit 1
fi

MANIFEST="${1:-results/eu_mcmc_bayesflow/mcmc_manifest.csv}"
if [[ $# -gt 0 ]]; then
  shift
fi

if [[ -x .venv/bin/python ]]; then
  PY=(.venv/bin/python)
else
  PY=(uv run python)
fi

# Match main:simulation_study.R exactly at the sampler level:
# 1,000 burn-in iterations, 20,000 retained draws, save.every=1,
# boost.I=10, and em.iter=1. Four independent chains are retained here
# as an additional convergence diagnostic for the paper comparison.
"${PY[@]}" scripts/run_mcmc_reference.py \
  --manifest "$MANIFEST" \
  --rscript "$RSCRIPT_BIN" \
  --n-chains 4 \
  --cores "${SLURM_CPUS_PER_TASK:-4}" \
  --burn-in 1000 \
  --n-samples 20000 \
  --max-retained 20000 \
  --n-pooled 1000 \
  --boost-i 10 \
  --em-iter 1 \
  --update-i-method global \
  --rhat-threshold 1.05 \
  --ess-threshold 400 \
  --resume false \
  "$@"
