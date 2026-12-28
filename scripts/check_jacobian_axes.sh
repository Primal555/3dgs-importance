#!/usr/bin/env bash
# 在结果目录配备 env.sh、scenes.json 和 partial/{base,q1,q2,q3}。
# bash scripts/check_jacobian_axes.sh "$exp" 0 probe truck
set -euo pipefail
code=$(realpath "$(dirname "$0")/..")
dir=$(realpath "${1:?结果目录}")
gpu=${2:?显卡号}
mode=${3:?检查阶段}
scene=${4:?场景}
[[ "$gpu" =~ ^[0-9]+$ && "$scene" =~ ^(truck|playroom|bonsai)$ && "$mode" =~ ^(probe|fit|eval|capacity)$ ]] || exit 2
source "$dir/env.sh"
cd "$code"
export PYTHONPATH="$code:${PYTHONPATH:-}" CUDA_VISIBLE_DEVICES="$gpu"
export MKL_NUM_THREADS=2 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
mkdir -p "$dir/logs"
exec 9>"$dir/logs/$mode-$scene.lock"
flock -n 9 || exit 3
if [[ $mode == fit ]]; then
    exec "$PYTHON_BIN" -u -m gaussian_jscc.jacobian_axis_fit "$dir" "$scene"
fi
flags=()
stages=(3 2 1)
if [[ $mode == capacity ]]; then
    [[ -s "$dir/source/eval/$scene/q3/complete.json" && -s "$dir/fit/$scene/complete.json" ]] || exit 2
    flags=(--capacity)
    stages=(3 2)
    mode=eval
fi
nvidia-smi --id="$gpu" --query-gpu=index,name,memory.free,utilization.gpu --format=csv
free -h
for stage in "${stages[@]}"; do
    marker=$dir/$mode/$scene/q$stage/complete.json
    if [[ -s "$marker" ]]; then
        if [[ "$mode" != probe ]] || grep -q '"packet_file"' "$marker"; then
            continue
        fi
    fi
    size=$((192/stage))
    for attempt in 1 2 3 4; do
        log=$dir/logs/${mode}_${scene}_q${stage}_$(date +%Y%m%d_%H%M%S).log
        echo "$(date -Is) $mode $scene q$stage $log"
        if "$PYTHON_BIN" -u -m "gaussian_jscc.jacobian_axis_$mode" \
           --scene "$scene" --stage "$stage" --layout uniform --chunk "$size" "${flags[@]}" \
           --root "$proj" --manifest "$dir/scenes.json" --results "$dir" \
           --out "$dir/partial" --base "$dir/partial/base" \
           --initial "$top/online_geometry_start_20261213/online_initial.pt" \
           --source "$top/online_geometry_gpu0_20261213_123329/render.pt" \
           --snapshot "$top/vector_displacement_gpu0_20261214_143946/run/step_008000.pt" \
           --attribute "$top/attribute_context_alternating_gpu0_20261211_131712/checkpoints/q3_pass_2_end.pt" \
           --gain-checkpoint "$top/context_gain_gpu2_20261215_Efvsmd/fit/selected.pt" \
           --center-run "$top/context_center_tail_gpu2_20261216_Yhyseu/run" \
           --reference "$top/context_threshold_gpu2_20261215_VY0Aof" >"$log" 2>&1; then
            test -s "$marker" || exit 1
            break
        fi
        tail -n 14 "$log"
        grep -Eqi 'CUDA out of memory|torch.cuda.OutOfMemoryError' "$log" || exit 1
        size=$((size/2))
        echo "显存不足。将起始分片改为 $size 块，使用同一份收包。"
    done
    test -s "$marker" || exit 1
done
echo "$(date -Is) $mode $scene done"
