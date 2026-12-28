#!/usr/bin/env bash
# 在独立实验目录下复用现有 G2 数据和权重。每张卡一个工作进程，用文件锁领取尚未完成的任务。
# bash scripts/run_power_cross.sh "$exp" "$prior" probe 0
# bash scripts/run_power_cross.sh "$exp" "$prior" eval 0
set -euo pipefail
code=$(realpath "$(dirname "$0")/..")
root=$(realpath "${1:?需要结果目录}")
prior=$(realpath "${2:?需要 G2 半归一化组}")
phase=${3:?需要检查阶段}
gpu=${4:?需要可用卡号}
[[ ! "$root" -ef "$prior" && "$gpu" =~ ^[0-9]+$ && "$phase" =~ ^(probe|eval)$ ]] || exit 2
source "$root/env.sh"
[[ "$root" -ef "$exp" ]] || exit 2
cd "$code"
export CUDA_VISIBLE_DEVICES="$gpu" PYTHONPATH="$code:$PYTHONPATH"
mkdir -p "$exp/logs"
if [[ $phase == eval ]]; then
    echo "$(date -Is) waiting for 12 probes gpu=$gpu"
    while [[ $(find "$exp/probe" -name probe.pt -type f | wc -l) -lt 12 ]]; do
        if [[ -d "$exp/probe" ]] && ! (
            for f in "$exp"/gpu*.lock; do
                if ! flock -n "$f" true; then exit 0; fi
            done
            exit 1
        ); then
            [[ $(find "$exp/probe" -name probe.pt -type f | wc -l) -eq 12 ]] || {
                echo "采样进程已退出，缺少校准数据。请检查日志。" >&2
                exit 1
            }
        fi
        sleep 15
    done
    (
        flock 7
        if [[ ! -s "$exp/fit/complete.json" ]]; then
            "$PYTHON_BIN" -u -m gaussian_jscc.power_cross_fit "$exp" >"$exp/logs/fit.log" 2>&1
        fi
    ) 7>"$exp/fit.lock"
    test -s "$exp/fit/complete.json"
fi
exec 9>"$exp/gpu$gpu.lock"
if [[ $phase == eval ]]; then
    flock 9
else
    flock -n 9 || exit 3
fi
echo "$(date -Is) $phase gpu=$gpu"
nvidia-smi --id="$gpu" --query-gpu=index,name,memory.free,utilization.gpu --format=csv
free -h
run_one() (
    local scene=$1 level=$2 layout=$3 endpoint="q$2" tag marker log attempt chunk
    if [[ $layout != uniform ]]; then endpoint=$layout; fi
    tag="${phase}_${scene}_${endpoint}"
    marker="$exp/probe/$scene/$endpoint/probe.pt"
    if [[ $phase == eval ]]; then marker="$exp/eval/$scene/$endpoint/complete.json"; fi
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
            test -s "$marker" || exit 1
            exit 0
        fi
        tail -n 12 "$log"
        grep -Eqi 'CUDA out of memory|torch.cuda.OutOfMemoryError' "$log" || exit 1
        chunk=$((chunk/2))
        echo "显存不足。用 $chunk 块重试同一收包"
    done
    exit 1
)
if [[ $phase == probe ]]; then
    for level in 1 2 3; do
        for scene in truck playroom bonsai; do run_one "$scene" "$level" uniform; done
    done
    for scene in truck playroom bonsai; do run_one "$scene" 3 mixed; done
else
    # 先看增强层和留出场景。尽早分配最大场景，减少末尾两卡等待。
    for level in 3 2 1; do
        for scene in truck drjohnson playroom bonsai; do run_one "$scene" "$level" uniform; done
        if [[ $level == 3 ]]; then
            for scene in truck playroom drjohnson; do run_one "$scene" 3 b80; done
        fi
    done
fi
echo "$(date -Is) $phase gpu=$gpu finished"
