#!/usr/bin/env bash
# source 指向已完成 check_jacobian_axes.sh 的归档，原归档只读。
# bash scripts/check_low_energy_axes.sh <新检查目录> 0 replay
set -euo pipefail
code=$(realpath "$(dirname "$0")/..")
job=$(realpath "${1:?新检查目录}")
gpu=${2:?显卡号}
phase=${3:?检查阶段}
[[ "$gpu" =~ ^[0-9]+$ && "$phase" =~ ^(split|replay|calibrate|receive)$ ]] || exit 2
src=$(realpath "$job/source")
test "$src" != "$job"
test -s "$src/all.done"
check_dir=$job
source "$src/env.sh"
job=$check_dir
cd "$code"
export PYTHONPATH="$code:$PYTHONPATH" CUDA_VISIBLE_DEVICES="$gpu"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p "$job/logs"
exec 9>"$job/check.lock"
flock -n 9 || exit 3
free -h
if [[ "$phase" == split ]]; then
    CUDA_VISIBLE_DEVICES="" exec "$PYTHON_BIN" -u -m gaussian_jscc.low_energy_axes "$job"
fi
nvidia-smi --id="$gpu" --query-gpu=index,name,memory.free,utilization.gpu --format=csv
nvidia-smi --query-compute-apps=gpu_bus_id,pid,used_memory --format=csv
if [[ "$phase" == calibrate ]]; then
    exec "$PYTHON_BIN" -u -m gaussian_jscc.low_energy_receiver "$job"
fi
for scene in truck playroom bonsai; do
    for stage in 3 2 1; do
        marker=$job/$phase/$scene/q$stage/complete.json
        if [[ -s "$marker" ]]; then continue; fi
        log=$job/logs/${phase}_${scene}_q${stage}_$(date +%Y%m%d_%H%M%S).log
        echo "$(date -Is) $phase $scene q$stage $log"
        "$PYTHON_BIN" -u -m gaussian_jscc.low_energy_replay "$phase" \
            --scene "$scene" --stage "$stage" --layout uniform --chunk "$((192/stage))" \
            --root "$proj" --manifest "$src/scenes.json" --results "$job" \
            --out "$src/partial" --base "$src/partial/base" \
            --initial "$top/online_geometry_start_20261213/online_initial.pt" \
            --source "$top/online_geometry_gpu0_20261213_123329/render.pt" \
            --snapshot "$top/vector_displacement_gpu0_20261214_143946/run/step_008000.pt" \
            --attribute "$top/attribute_context_alternating_gpu0_20261211_131712/checkpoints/q3_pass_2_end.pt" \
            --gain-checkpoint "$top/context_gain_gpu2_20261215_Efvsmd/fit/selected.pt" \
            --center-run "$top/context_center_tail_gpu2_20261216_Yhyseu/run" \
            --reference "$top/context_threshold_gpu2_20261215_VY0Aof" >"$log" 2>&1 || { tail -n 18 "$log"; exit 1; }
        test -s "$marker"
    done
done
date -Is > "$job/$phase.done"
