#!/usr/bin/env bash
# End-to-end Phase 1: simulate (tau, log_R0) -> D data, train NPE/NLE/NRE,
# run cross-method comparison. Outputs land in data/simulated/$TS and results/$TS.
#
# Env-var overrides (all optional):
#   SIM_CONFIG   path to simulation YAML
#   NPE_CFG      training YAML for NPE
#   NLE_CFG      training YAML for NLE
#   NRE_CFG      training YAML for NRE
#   CMP_CFG      evaluation YAML
#   TS           timestamp suffix (default: now)
#   PY           python interpreter (default: .venv/bin/python if present, else python)

set -euo pipefail
cd "$(dirname "$0")/.."

if [[ -z "${PY:-}" ]]; then
  PY=".venv/bin/python"
  [[ -x "$PY" ]] || PY="python"
fi
export PYTHONPATH=src

SIM_CONFIG=${SIM_CONFIG:-configs/simulation/poisson_main.yaml}
NPE_CFG=${NPE_CFG:-configs/training/npe_flat.yaml}
NLE_CFG=${NLE_CFG:-configs/training/nle.yaml}
NRE_CFG=${NRE_CFG:-configs/training/nre.yaml}
CMP_CFG=${CMP_CFG:-configs/evaluation/compare_main.yaml}
TS=${TS:-$(date +%Y-%m-%d-%H%M)}
DATASET_DIR=data/simulated/$TS
RESULTS_DIR=results/$TS

echo "=== Simulating ($SIM_CONFIG) -> $DATASET_DIR ==="
"$PY" scripts/simulate_dataset.py --config "$SIM_CONFIG" --out-dir "$DATASET_DIR"

mkdir -p "$RESULTS_DIR/checkpoints" "$RESULTS_DIR/plots"

echo "=== Training NPE ==="
"$PY" scripts/train_npe.py --config "$NPE_CFG" --dataset-path "$DATASET_DIR" --results-dir "$RESULTS_DIR" --name npe

echo "=== Training NLE ==="
"$PY" scripts/train_nle.py --config "$NLE_CFG" --dataset-path "$DATASET_DIR" --results-dir "$RESULTS_DIR" --name nle

echo "=== Training NRE ==="
"$PY" scripts/train_nre.py --config "$NRE_CFG" --dataset-path "$DATASET_DIR" --results-dir "$RESULTS_DIR" --name nre

echo "=== Comparing methods ==="
"$PY" scripts/compare_methods.py --config "$CMP_CFG" --results-dir "$RESULTS_DIR"

echo
echo "Done."
echo "  Dataset: $DATASET_DIR"
echo "  Results: $RESULTS_DIR"
