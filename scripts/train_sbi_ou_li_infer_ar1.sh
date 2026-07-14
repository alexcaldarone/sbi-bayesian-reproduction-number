#!/usr/bin/env bash
#SBATCH --job-name=infer_ar1_li
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=16G
#SBATCH --output=logs/infer_ar1_li_%j.out
#SBATCH --error=logs/infer_ar1_li_%j.err
#SBATCH --time=24:00:00
#SBATCH --gpus=1

# Joint BayesFlow posterior over [L, log1p(I), phi, log(sigma)].
# Example:
#   sbatch scripts/train_sbi_ou_li_infer_ar1.sh --n-sims 100000 --mean-kind smooth \
#     --density-estimator maf --n-test 200 --n-post-samples 2000

set -euo pipefail

REPO_ROOT="$SLURM_SUBMIT_DIR"
cd "$REPO_ROOT"
mkdir -p logs

PY="${PYTHON_BIN:-$REPO_ROOT/.venv/bin/python}"
echo "Running from: $(pwd)"
echo "Job ID: $SLURM_JOB_ID"
echo "Using Python: $PY"
"$PY" --version

exec "$PY" -m scripts.train_sbi_ou_li \
  --infer-phi \
  --infer-sigma \
  --tag "$SLURM_JOB_ID" \
  "$@"
