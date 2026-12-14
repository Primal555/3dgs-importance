#!/usr/bin/env bash
# 复用已保存的坐标训练权重，按顺序进行完整场景验证。可从中断点重启。
set -euo pipefail
if (( $# != 4 )); then
  echo '用法：bash scripts/evaluate_displacement_stages.sh 数据根目录 位移实验目录 新属性检查点 GPU编号' >&2
  exit 2
fi
root=$1
run=$2
context=$3
gpu=$4
out="$run/render"
mkdir -p "$out"
exec 9>"$out/queue.lock"
flock -n 9 || exit 1
export CUDA_VISIBLE_DEVICES="$gpu"
initial="$root/output/online_geometry_start_20261213/online_initial.pt"
source_ck="$root/output/online_geometry_gpu0_20261213_123329/render.pt"
for file in "$source_ck" "$initial" "$context" "$run/run/plan.json"; do
  test -s "$file"
done
read -r steps interval < <(python -c 'import json,sys
p=json.load(open(sys.argv[1]))
print(p["steps"],p["render_every"])' "$run/run/plan.json")
evaluate_snapshot() {
  local name=$1
  shift
  if [[ -s "$out/$name/complete.json" ]]; then
    return
  fi
  while (( $(nvidia-smi -i "$gpu" --query-gpu=memory.free --format=csv,noheader,nounits) < 6144 )); do
    sleep 30
  done
  echo "$(date -Is) 开始 $name"
  python -u -m gaussian_jscc.displacement_evaluation \
    --initial "$initial" --source "$source_ck" --root "$root" --out "$out/$name" "$@"
  echo "$(date -Is) 完成 $name"
}
# 起点本身已固定。训练进行时可以预先建立两套属性模型各自的参照。
evaluate_snapshot context_base --context "$context" --diagnostics --trials 3
evaluate_snapshot original_base --diagnostics --trials 3
for (( step=interval; ; step+=interval )); do
  if (( step >= steps )); then step=$steps; fi
  tag=$(printf '%06d' "$step")
  checkpoint="$run/run/step_$tag.pt"
  while [[ ! -s "$checkpoint" ]]; do
    if ! kill -0 "$(cat "$run/train.pid")" 2>/dev/null; then
      echo "训练停止，第 $step 步的权重尚未写入" >&2
      exit 1
    fi
    sleep 30
  done
  if (( step == steps )); then
    evaluate_snapshot "original_$tag" --snapshot "$checkpoint" --diagnostics --trials 3
    evaluate_snapshot "context_$tag" --snapshot "$checkpoint" --context "$context" --diagnostics --trials 3
    break
  fi
  evaluate_snapshot "original_$tag" --snapshot "$checkpoint"
done
echo "$(date -Is) 逐阶段验证完成"
