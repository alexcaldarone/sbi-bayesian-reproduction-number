#!/usr/bin/env bash
#SBATCH --job-name=sweep_sbi_ou_prior
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=16G
#SBATCH --output=logs/sweep_sbi_ou_prior_%A_%a.out
#SBATCH --error=logs/sweep_sbi_ou_prior_%A_%a.err
#SBATCH --time=24:00:00
#SBATCH --gpus=1
#SBATCH --array=0-14   # MUST equal (#PHIS * #SIGMAS) - 1; keep in sync with grid below

# Sweep the AR(1)/OU prior hyperparameters (phi, sigma) to study how they
# influence the trained posterior. Each array task runs one (phi, sigma) combo
# via scripts.train_sbi_ou, writing to its own tagged results/ dir.
#
#   sbatch scripts/sweep_sbi_ou_prior.sh
#   sbatch scripts/sweep_sbi_ou_prior.sh --n-sims 50000 --mean-kind smooth
#   sbatch --array=0-2 scripts/sweep_sbi_ou_prior.sh    # run a subset of tasks
#
# Extra args after the script are forwarded to EVERY run. Do NOT pass
# --phi/--sigma there (the sweep sets those). See
# `python -m scripts.train_sbi_ou --help` for all options.

set -euo pipefail

REPO_ROOT="$SLURM_SUBMIT_DIR"
cd "$REPO_ROOT"

# --- parameter grid -------------------------------------------------------
# If you edit these, update `#SBATCH --array` above to (n_phi*n_sigma - 1).
PHIS=(0.80 0.90 0.95 0.98 0.99)
SIGMAS=(0.04 0.08 0.15)
MEAN_KIND=smooth
# -------------------------------------------------------------------------

n_phi=${#PHIS[@]}
idx=${SLURM_ARRAY_TASK_ID:-0}
phi=${PHIS[$(( idx % n_phi ))]}
sigma=${SIGMAS[$(( idx / n_phi ))]}

echo "Running from: $(pwd)"
echo "Array job: ${SLURM_ARRAY_JOB_ID:-NA}  task: ${idx}"
echo "Sweep combo: phi=${phi} sigma=${sigma} mean-kind=${MEAN_KIND}"

PY="${PYTHON_BIN:-$REPO_ROOT/.venv/bin/python}"
echo "Using Python: $PY"
"$PY" --version

TAG="phi${phi}-sigma${sigma}-${SLURM_ARRAY_JOB_ID:-0}_${idx}"

exec "$PY" -m scripts.train_sbi_ou \
    --phi "$phi" --sigma "$sigma" --mean-kind "$MEAN_KIND" \
    --tag "$TAG" "$@"
