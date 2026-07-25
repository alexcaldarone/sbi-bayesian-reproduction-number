#!/usr/bin/env bash
#SBATCH --job-name=paired-t100-mcmc
#SBATCH --output=logs/paired_t100_mcmc_%A_%a.out
#SBATCH --error=logs/paired_t100_mcmc_%A_%a.err
#SBATCH --time=48:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=6G

# One array task fits one of the exact T=100 simulated epidemics used in the
# paired BayesFlow/Transformer/CFM table.  The manifest holds all sampler and
# simulator settings; this wrapper only configures the cluster environment.

set -euo pipefail

REPO_ROOT="${SLURM_SUBMIT_DIR:-$(pwd)}"
cd "$REPO_ROOT"
mkdir -p logs

manifest=${1:?usage: $0 MANIFEST.csv [additional MCMC options]}
shift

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

PY="${PYTHON_BIN:-$REPO_ROOT/.venv/bin/python}"
export PYTHONPATH="$REPO_ROOT:$REPO_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"

task_args=(--manifest "$manifest" --rscript "$RSCRIPT_BIN")
if [[ -n "${SLURM_ARRAY_TASK_ID:-}" ]]; then
  task_args+=(--task-id "$SLURM_ARRAY_TASK_ID")
fi

exec "$PY" scripts/run_mcmc_reference.py "${task_args[@]}" "$@"
