#!/usr/bin/env bash
#SBATCH --job-name=pois_nb_misspec
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=16G
#SBATCH --output=logs/pois_nb_misspec_%j.out
#SBATCH --error=logs/pois_nb_misspec_%j.err
#SBATCH --time=12:00:00
#SBATCH --gpus=1

# Evaluate one frozen Poisson-trained BayesFlow posterior on a paired grid of
# Poisson and negative-binomial renewal simulations. Example:
#   sbatch scripts/experiment_poisson_negbin_misspec.sh \
#     --checkpoint results/<poisson-run>/checkpoints/posterior.pkl \
#     --gammas 1000,300,100,30,10 --n-test 200 --n-post 1000

set -euo pipefail

REPO_ROOT="$SLURM_SUBMIT_DIR"
cd "$REPO_ROOT"
mkdir -p logs

PY="${PYTHON_BIN:-$REPO_ROOT/.venv/bin/python}"
echo "Running from: $(pwd)"
echo "Job ID: $SLURM_JOB_ID"
echo "Using Python: $PY"
"$PY" --version

exec "$PY" -m scripts.experiment_poisson_negbin_misspec \
  --tag "$SLURM_JOB_ID" \
  "$@"
