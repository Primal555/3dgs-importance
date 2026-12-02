#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
run="${1:?Usage: train_private128_allocation.sh EXPERIMENT_ONE_DIR NEW_OUTPUT [options]}"
out="${2:?Set a separate allocation output directory}"
shift 2
resume_args=()
if [[ "${RESUME:-0}" == 1 ]]; then resume_args=(--resume); fi
exec "${PYTHON_BIN:-python}" -u -m gaussian_jscc.progressive_allocation \
  --run "$run" --scene truck --out "$out" --beta 0.5 --allocation-steps 2000 \
  "${resume_args[@]}" "$@"
