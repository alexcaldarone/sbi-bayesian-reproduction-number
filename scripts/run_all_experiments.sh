#!/usr/bin/env bash
set -euo pipefail

PY="${PY:-./.venv/bin/python}"

CONFIGS=(
"configs/ssm_poisson.yaml"
"configs/delayed_poisson_ssm.yaml"
"configs/hawkes_count.yaml"
"configs/epidemic_relaxed_multinomial.yaml"
)

mkdir -p results

for cfg in "${CONFIGS[@]}"; do
echo
echo "============================================================"
echo "Running experiment: ${cfg}"
echo "============================================================"

"$PY" scripts/run_experiment.py --config "$cfg"
done

echo
echo "All experiments completed. Results are under:"
echo "  results/YYYY-MM-DD-HHMM-{model}/"