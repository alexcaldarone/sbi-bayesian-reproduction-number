#!/usr/bin/env bash
#SBATCH --job-name=benchmark_posterior_runtime
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=8G
#SBATCH --output=logs/benchmark_posterior_runtime_%j.out
#SBATCH --error=logs/benchmark_posterior_runtime_%j.err
#SBATCH --time=02:00:00
#SBATCH --gpus=1

# Benchmark frozen posterior sampling; all arguments pass through to the Python CLI.
# Example:
#   sbatch scripts/benchmark_posterior_runtime.sh \
#     --bayesflow-run "CNN-LSTM + MAF=results/<run>" \
#     --flow-matching-run "Direct flow matching=results/<run>"

set -euo pipefail

REPO_ROOT="$SLURM_SUBMIT_DIR"
cd "$REPO_ROOT"
mkdir -p logs

PY="${PYTHON_BIN:-$REPO_ROOT/.venv/bin/python}"
echo "Running from: $(pwd)"
echo "Job ID: $SLURM_JOB_ID"
echo "Using Python: $PY"
"$PY" --version

exec "$PY" -m scripts.benchmark_posterior_runtime --tag "$SLURM_JOB_ID" "$@"
