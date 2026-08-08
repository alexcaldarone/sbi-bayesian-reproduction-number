#!/usr/bin/env bash
#SBATCH --job-name=mcmc-reference
#SBATCH --output=logs/mcmc_reference_%A_%a.out
#SBATCH --error=logs/mcmc_reference_%A_%a.err
#SBATCH --time=24:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=6G

# Run one row of an experiment-generated MCMC manifest. Submit this script as
# a Slurm array whose zero-based task IDs cover every data row in the manifest.

set -euo pipefail

REPO_ROOT="${SLURM_SUBMIT_DIR:-$(pwd)}"
cd "$REPO_ROOT"
mkdir -p logs

MANIFEST=${1:?usage: sbatch --array=0-N scripts/run_mcmc_reference.sh MANIFEST.csv}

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

exec "$RSCRIPT_BIN" --vanilla scripts/run_mcmc_reference.R \
  --repo-root "$REPO_ROOT" \
  --manifest "$MANIFEST"
