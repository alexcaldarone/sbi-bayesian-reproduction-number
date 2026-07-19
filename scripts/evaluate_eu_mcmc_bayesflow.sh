#!/bin/bash
#SBATCH --job-name=eu-bf-mcmc
#SBATCH --output=logs/eu_bf_mcmc_%j.out
#SBATCH --error=logs/eu_bf_mcmc_%j.err
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=6G

set -euo pipefail
mkdir -p logs

if [[ -x .venv/bin/python ]]; then
  PY=(.venv/bin/python)
else
  PY=(uv run python)
fi

"${PY[@]}" scripts/evaluate_eu_mcmc_bayesflow.py "$@"
