#!/usr/bin/env bash
#SBATCH --job-name=eu-bf-cfm-mcmc
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=8G
#SBATCH --gpus=1
#SBATCH --time=00:30:00
#SBATCH --output=logs/eu_bf_cfm_mcmc_%j.out
#SBATCH --error=logs/eu_bf_cfm_mcmc_%j.err

set -euo pipefail

REPO_ROOT="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")/.." && pwd)}"
cd "$REPO_ROOT"
mkdir -p logs

if [[ -n "${PYTHON_BIN:-}" ]]; then
  PY=("$PYTHON_BIN")
elif [[ -x "$REPO_ROOT/.venv/bin/python" ]]; then
  PY=("$REPO_ROOT/.venv/bin/python")
elif command -v uv >/dev/null 2>&1; then
  PY=(uv run python)
else
  PY=(python3)
fi
export PYTHONPATH="$REPO_ROOT/src:$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"

exec "${PY[@]}" scripts/evaluate_eu_mcmc_bayesflow.py \
  --stage three \
  --source-dir results/eu_mcmc_bayesflow \
  --three-method-output-dir results/eu_mcmc_bayesflow_cfm_mcmc \
  --mcmc-dir-name mcmc_main_settings \
  --flow-matching-checkpoint \
    results/2026-07-12-1745-flow-matching-ou-li-6837651/checkpoints/flow_matching_li.pt \
  --n-post 1000 \
  --n-ode-steps 100 \
  --sample-batch 128 \
  --device cuda \
  --include-nonconverged-mcmc \
  "$@"
