#!/usr/bin/env bash
# 两个评估可分别排在各自训练所在的卡上。仅在输入齐全时启动，占用显存前重新检查。
set -euo pipefail
case "${1:-}:$#" in
    pairs:6|link:8) ;;
    *) printf '%s\n' '用法' \
        'bash scripts/evaluate_cooperative_iteration.sh pairs GPU 实验目录 数据根目录 属性底座 历史协同目录' \
        'bash scripts/evaluate_cooperative_iteration.sh link GPU 实验目录 数据根目录 属性底座 初始坐标存档 整场景坐标存档 位移存档' >&2
       exit 2 ;;
esac
task=$1
gpu=$2
dir=$3
root=$4
base=$5
out="$dir/$task"
exec 9>"$dir/$task.lock"
flock -n 9 || { echo "重复的 $task 评估" >&2; exit 1; }
if [[ -s "$out/complete.json" ]]; then exit 0; fi
export CUDA_VISIBLE_DEVICES="$gpu"
wait_for_training() {
    local name=$1 pid
    if [[ -s "$dir/$name/complete.json" ]]; then return; fi
    pid=$(cat "$dir/$name.pid")
    [[ "$pid" =~ ^[1-9][0-9]*$ ]]
    echo "$(date -Is) 等待 $name，PID $pid"
    while [[ ! -s "$dir/$name/complete.json" ]]; do
        if ! kill -0 "$pid" 2>/dev/null || ! grep -Fxzq -- "$dir/$name" "/proc/$pid/cmdline"; then
            if [[ -s "$dir/$name/complete.json" ]]; then return; fi
            echo "$(date -Is) $name 训练已中断，停止等待" >&2
            return 1
        fi
        sleep 60
    done
}
test -s "$base/checkpoints/layer_02.pt"
if [[ "$task" == pairs ]]; then
    test -s "$6/complete.json"
    min_free=10240
    launch=(python -u -m gaussian_jscc.cooperative_pair_evaluation --previous "$6")
else
    for file in "$6" "$7" "$8"; do test -s "$file"; done
    min_free=7168
fi
wait_for_training q2
test -s "$dir/q2/checkpoints/layer_02.pt"
if [[ "$task" == link ]]; then
    wait_for_training vector_render
    tuned="$dir/vector_render/latest.pt"
    test -s "$tuned"
    launch=(python -u -m gaussian_jscc.cooperative_link_evaluation --root "$root"
            --initial "$6" --source "$7" --snapshot "$8" --tuned "$tuned" --trials 3)
fi
echo "$(date -Is) 检查 GPU $gpu 可用显存"
while true; do
    free=$(nvidia-smi -i "$gpu" --query-gpu=memory.free --format=csv,noheader,nounits)
    if [[ "$free" =~ ^[0-9]+$ ]] && (( free >= min_free )); then break; fi
    sleep 60
done
echo "$(date -Is) 开始 $task"
"${launch[@]}" --run "$dir/q2" --base "$base" --out "$out"
test -s "$out/complete.json"
echo "$(date -Is) 完成 $task"
