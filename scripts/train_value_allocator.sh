#!/usr/bin/env bash
# 在独立输出目录训练共享分配器，同一套权重评估已见场景和整场留出。
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
root="${1:?需要传入数据根目录}"
out="${2:?需要传入独立的实验目录}"
store="$root/output"
py="${PYTHON:-python}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-2}"
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
args=(
  --root "$root"
  --initial "$store/online_geometry_start_20261213/online_initial.pt"
  --source "$store/online_geometry_gpu0_20261213_123329/render.pt"
  --snapshot "$store/vector_displacement_gpu0_20261214_143946/run/step_008000.pt"
  --attribute "$store/attribute_context_alternating_gpu0_20261211_131712/checkpoints/q3_pass_2_end.pt"
  --gain-checkpoint "$store/context_gain_gpu2_20261215_Efvsmd/fit/selected.pt"
  --center-run "$store/context_center_tail_gpu2_20261216_Yhyseu/run"
  --seed 17291 --lr 0.00015 --views 32 --probe-views 8 --batch 20
  --decode-batch "${VALUE_DECODE_BATCH:-192}"
  --memory-fraction "${MEMORY_FRACTION:-.55}" --resume
)
mkdir -p "$out"
# 可选并行。主卡设置 VALUE_ASSIST=1 后启动，辅助卡使用同一个输出目录和第三个参数 assist。
if [[ "${3:-}" == assist ]]; then
  exec 9>"$out/assist.lock"
  flock -n 9 || exit 1
  exec "$py" -u -m gaussian_jscc.value_experiment "${args[@]}" --out "$out/fit" assist
fi
if [[ "${VALUE_ASSIST:-0}" == 1 ]]; then
  args+=(--assist)
fi
exec 8>"$out/allocator.lock"
flock -n 8 || exit 1
echo "$$" > "$out/main.pid"
printf '启动共享分配器 GPU %s %s\n' "$CUDA_VISIBLE_DEVICES" "$(date -Is)"
if [[ ! -s "$out/fit/complete.json" ]]; then
  "$py" -u -m gaussian_jscc.value_experiment "${args[@]}" --out "$out/fit" fit
fi
for phase in test transfer; do
  if [[ ! -s "$out/$phase/complete.json" ]]; then
    "$py" -u -m gaussian_jscc.value_experiment "${args[@]}" --out "$out/$phase" \
      --policy "$out/fit/selected.pt" --reference "$store/context_threshold_gpu2_20261215_VY0Aof" "$phase"
  fi
done
printf '分配器训练与评估完成 %s\n' "$(date -Is)"
