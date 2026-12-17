#!/usr/bin/env bash
# 在与共享分配器相同的收发权重上标定属性修正，随后复核三场景。
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
root="${1:?需要数据根目录}"
out="${2:?需要独立输出目录}"
store="$root/output"
mkdir -p "$out"
exec 8>"$out/wire.lock"
flock -n 8 || exit 1
echo "$$" > "$out/main.pid"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1}"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
exec "${PYTHON:-python}" -u -m gaussian_jscc.context_wire_experiment \
  --root "$root" --out "$out/run" --resume \
  --initial "$store/online_geometry_start_20261213/online_initial.pt" \
  --source "$store/online_geometry_gpu0_20261213_123329/render.pt" \
  --snapshot "$store/vector_displacement_gpu0_20261214_143946/run/step_008000.pt" \
  --attribute "$store/attribute_context_alternating_gpu0_20261211_131712/checkpoints/q3_pass_2_end.pt" \
  --gain-checkpoint "$store/context_gain_gpu2_20261215_Efvsmd/fit/selected.pt" \
  --center-run "$store/context_center_tail_gpu2_20261216_Yhyseu/run" \
  --reference "$store/context_threshold_gpu2_20261215_VY0Aof" \
  --archive "$store/context_center_transfer_gpu2_20261217_Ugkeov/run" \
  --train-trials 2 --batch 192 --candidates 16 --memory-fraction .82
