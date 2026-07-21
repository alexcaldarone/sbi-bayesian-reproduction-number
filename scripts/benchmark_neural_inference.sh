#!/usr/bin/env bash
#SBATCH --job-name=neural-inference-time
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=8G
#SBATCH --gpus=1
#SBATCH --time=12:00:00
#SBATCH --output=logs/neural_inference_%j.out
#SBATCH --error=logs/neural_inference_%j.err

set -euo pipefail

REPO_ROOT="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")/.." && pwd)}"
cd "$REPO_ROOT"
mkdir -p logs

PY="${PYTHON_BIN:-$REPO_ROOT/.venv/bin/python}"
export PYTHONPATH="$REPO_ROOT/src:$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"

echo "job_id=${SLURM_JOB_ID:-local} node=$(hostname)"
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,uuid,driver_version,memory.total --format=csv,noheader
fi

if [[ "$#" -eq 0 ]]; then
  set -- \
    --input-dir results/eu_mcmc_bayesflow/inputs \
    --cnn-checkpoint results/2026-06-28-0945-sbi-ou-li-smooth-cnn_maf/checkpoints/posterior.pkl \
    --transformer-checkpoint results/2026-07-13-0223-sbi-ou-li-smooth-6909948/checkpoints/posterior.pkl \
    --cfm-checkpoint results/2026-07-12-1745-flow-matching-ou-li-6837651/checkpoints/flow_matching_li.pt \
    --output-dir "results/runtime_benchmark/neural-${SLURM_JOB_ID:-local}" \
    --n-datasets 30 --n-post 1000 --repetitions 10 \
    --n-ode-steps 100 --sample-batch 128 --device cuda
fi

exec "$PY" scripts/benchmark_neural_inference.py "$@"
