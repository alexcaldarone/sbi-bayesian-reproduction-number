#!/usr/bin/env bash

# Shared runner used by the three Slurm launchers. Do not submit this helper
# directly; use train_flow_matching_infer_{sigma,phi,phi_sigma}.sh.

set -euo pipefail

if [[ $# -lt 1 ]]; then
  echo "Usage: $0 {sigma|phi|phi_sigma} [extra training arguments]" >&2
  exit 2
fi

MODE="$1"
shift

REPO_ROOT="${SLURM_SUBMIT_DIR:?submit the experiment with sbatch from the repository root}"
cd "$REPO_ROOT"
mkdir -p logs

PY="${PYTHON_BIN:-$REPO_ROOT/.venv/bin/python}"
JOB_ID="${SLURM_JOB_ID:-manual}"
RUN_TAG="${RUN_TAG:-infer-${MODE}-${JOB_ID}}"

COMMON_ARGS=(
  --n-sims 100000
  --n-test 200
  --min-T 60
  --max-T 180
  --n-paired-test 200
  --paired-T 100
  --phi 0.95
  --sigma 0.08
  --phi-lo 0.80
  --phi-hi 0.99
  --sigma-lo 0.03
  --sigma-hi 0.25
  --mean-kind smooth
  --lam0 300
  --observation poisson
  --d-model 128
  --n-heads 4
  --n-encoder-layers 2
  --n-vector-layers 3
  --dim-feedforward 256
  --dropout 0.1
  --n-epochs 100
  --lr 1e-4
  --batch-size 128
  --global-loss-weight 1.0
  --n-post-samples 1000
  --sample-batch 128
  --n-ode-steps 100
  --real-data
)

case "$MODE" in
  sigma)
    MODE_ARGS=(--no-infer-phi --infer-sigma)
    ;;
  phi)
    MODE_ARGS=(--infer-phi --no-infer-sigma)
    ;;
  phi_sigma)
    MODE_ARGS=(--infer-phi --infer-sigma)
    ;;
  *)
    echo "Unknown mode '$MODE'; expected sigma, phi, or phi_sigma" >&2
    exit 2
    ;;
esac

echo "Running CFM AR(1) mode=$MODE from $REPO_ROOT"
echo "Job ID: $JOB_ID"
echo "Python: $PY"
"$PY" --version

# Extra arguments are last so cluster-side overrides (for example --seed 12)
# take precedence over the paper defaults above.
exec "$PY" -m scripts.train_flow_matching_ou_li \
  "${COMMON_ARGS[@]}" "${MODE_ARGS[@]}" --tag "$RUN_TAG" "$@"
