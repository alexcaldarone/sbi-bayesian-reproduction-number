#!/bin/bash
#SBATCH --job-name=negbin-mcmc
#SBATCH --output=logs/negbin_mcmc_%A_%a.out
#SBATCH --error=logs/negbin_mcmc_%A_%a.err
#SBATCH --time=24:00:00
#SBATCH --cpus-per-task=4
# 24G total with four CPUs; this cluster requires per-CPU memory requests.
#SBATCH --mem-per-cpu=6G

# Run the MCMC rows written by experiment_poisson_negbin_misspec.py.  The
# manifest uses zero-based row indexing, so submit with --array=0-(nrow-1).
# Example:
#   sbatch --array=0-399 scripts/run_poisson_negbin_mcmc.sh \
#       results/final_negbin/mcmc_manifest.csv
set -euo pipefail
mkdir -p logs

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

manifest=${1:?usage: $0 MANIFEST.csv [additional MCMC options]}
shift
task_args=(--manifest "$manifest")
if [[ -n "${SLURM_ARRAY_TASK_ID:-}" ]]; then
  task_args+=(--task-id "$SLURM_ARRAY_TASK_ID")
fi
task_args+=(--rscript "$RSCRIPT_BIN")

uv run python scripts/run_mcmc_reference.py "${task_args[@]}" "$@"
