#!/usr/bin/env bash
#SBATCH --job-name=runtime-benchmark
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=16G
#SBATCH --output=logs/runtime_benchmark_%j.out
#SBATCH --error=logs/runtime_benchmark_%j.err
#SBATCH --time=12:00:00
#SBATCH --gpus=1

set -euo pipefail

REPO_ROOT="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")/.." && pwd)}"
cd "$REPO_ROOT"
mkdir -p logs
PY="${PYTHON_BIN:-$REPO_ROOT/.venv/bin/python}"
export PYTHONPATH="$REPO_ROOT/src:$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"

exec "$PY" scripts/benchmark_runtime.py "$@"
