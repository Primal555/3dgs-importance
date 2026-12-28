#!/usr/bin/env bash
# 在独立实验目录下复用现有 G2 数据和权重。每张卡一个工作进程，用文件锁领取尚未完成的任务。
# bash scripts/run_power_cross.sh "$exp" "$prior" probe 0
set -euo pipefail
code=$(realpath "$(dirname "$0")/..")
root=$(realpath "${1:?需要结果目录}")
prior=$(realpath "${2:?需要 G2 半归一化组}")
phase=${3:?需要检查阶段}
gpu=${4:?需要可用卡号}
[[ ! "$root" -ef "$prior" && "$gpu" =~ ^[0-9]+$ && "$phase" == probe ]] || exit 2
source "$root/env.sh"
[[ "$root" -ef "$exp" ]] || exit 2
cd "$code"
export CUDA_VISIBLE_DEVICES="$gpu" PYTHONPATH="$code:$PYTHONPATH"
mkdir -p "$exp/logs"
exec 9>"$exp/gpu$gpu.lock"
flock -n 9 || exit 3
echo "$(date -Is) $phase gpu=$gpu"
nvidia-smi --id="$gpu" --query-gpu=index,name,memory.free,utilization.gpu --format=csv
free -h
run_one() (
    local scene=$1 level=$2 layout=$3 endpoint="q$2" tag marker log attempt chunk
    if [[ $layout != uniform ]]; then endpoint=$layout; fi
    tag="${phase}_${scene}_${endpoint}"
    marker="$exp/probe/$scene/$endpoint/probe.pt"
    exec 8>"$exp/logs/$tag.lock"
    flock -n 8 || exit 0
    [[ ! -s "$marker" ]] || exit 0
    chunk=$((192/level))
    for attempt in 1 2 3 4; do
        log="$exp/logs/${tag}_gpu${gpu}_$(date +%Y%m%d_%H%M%S).log"
        echo "$(date -Is) $tag $log"
        if "$PYTHON_BIN" -u -m "gaussian_jscc.power_cross_$phase" \
           --scene "$scene" --stage "$level" --layout "$layout" --chunk "$chunk" \
           --root "$proj" --manifest "$exp/scenes.json" --results "$exp" --out "$prior" --base "$prior/base" \
           --initial "$top/online_geometry_start_20261213/online_initial.pt" \
           --source "$top/online_geometry_gpu0_20261213_123329/render.pt" \
           --snapshot "$top/vector_displacement_gpu0_20261214_143946/run/step_008000.pt" \
           --attribute "$top/attribute_context_alternating_gpu0_20261211_131712/checkpoints/q3_pass_2_end.pt" \
           --gain-checkpoint "$top/context_gain_gpu2_20261215_Efvsmd/fit/selected.pt" \
           --center-run "$top/context_center_tail_gpu2_20261216_Yhyseu/run" \
           --reference "$top/context_threshold_gpu2_20261215_VY0Aof" >"$log" 2>&1; then
            test -s "$marker"
            exit 0
        fi
        tail -n 12 "$log"
        grep -Eqi 'CUDA out of memory|torch.cuda.OutOfMemoryError' "$log" || exit 1
        chunk=$((chunk/2))
        echo "显存不足。用 $chunk 块重试同一收包"
    done
    exit 1
)
for level in 1 2 3 mixed; do
    for scene in truck playroom bonsai; do
        if [[ $level == mixed ]]; then
            run_one "$scene" 3 mixed
        else
            run_one "$scene" "$level" uniform
        fi
    done
done
echo "$(date -Is) $phase gpu=$gpu finished"
