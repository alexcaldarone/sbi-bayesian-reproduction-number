#!/usr/bin/env bash
# End-to-end Phase 2: simulate (L, D) at fixed tau, train Variant A (sbi NSF)
# and Variant B (custom AR flow), run Phase 2 evaluation.
#
# Env-var overrides:
#   SIM_CONFIG   simulation YAML
#   PHASE2_A     training YAML for Variant A
#   PHASE2_B     training YAML for Variant B
#   TS           timestamp suffix
#   PY           python interpreter

set -euo pipefail
cd "$(dirname "$0")/.."

if [[ -z "${PY:-}" ]]; then
  PY=".venv/bin/python"
  [[ -x "$PY" ]] || PY="python"
fi
export PYTHONPATH=src

SIM_CONFIG=${SIM_CONFIG:-configs/simulation/phase2_poisson.yaml}
PHASE2_A=${PHASE2_A:-configs/training/phase2_variant_a.yaml}
PHASE2_B=${PHASE2_B:-configs/training/phase2_variant_b.yaml}
TS=${TS:-$(date +%Y-%m-%d-%H%M)}
DATASET_DIR=data/simulated/$TS
RESULTS_DIR=results/$TS

echo "=== Simulating phase2 ($SIM_CONFIG) -> $DATASET_DIR ==="
"$PY" scripts/simulate_dataset.py --config "$SIM_CONFIG" --out-dir "$DATASET_DIR"

mkdir -p "$RESULTS_DIR/checkpoints" "$RESULTS_DIR/plots"

echo "=== Training Phase 2 Variant A (sbi NSF on flat L) ==="
"$PY" scripts/train_phase2_l.py --config "$PHASE2_A" --dataset-path "$DATASET_DIR" --results-dir "$RESULTS_DIR" --name phase2_variant_a

echo "=== Training Phase 2 Variant B (autoregressive L flow) ==="
"$PY" scripts/train_phase2_l.py --config "$PHASE2_B" --dataset-path "$DATASET_DIR" --results-dir "$RESULTS_DIR" --name phase2_variant_b

echo "=== Phase 2 evaluation ==="
"$PY" scripts/compare_phase2.py --dataset-path "$DATASET_DIR" --results-dir "$RESULTS_DIR"

echo
echo "Done."
echo "  Dataset: $DATASET_DIR"
echo "  Results: $RESULTS_DIR"
