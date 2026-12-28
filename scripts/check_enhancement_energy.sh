#!/usr/bin/env bash
# 在 G2 训练环境中运行。参数依次为输出目录、固定倍率组目录、卡号、项目数据根目录和场景清单。
set -euo pipefail
dest=$(realpath -m "${1:?需要独立的输出目录}")
prior=$(realpath "${2:?需要方向协调组存档}")
gpu=${3:?需要卡号}
proj=$(realpath "${4:?需要项目数据根目录}")
manifest=$(realpath "${5:?需要场景清单}")
[[ "$prior" != "$dest" ]] || exit 1
top="$proj/output"
mkdir -p "$dest/logs"
exec 9>"$dest/device.lock"
flock 9
export CUDA_VISIBLE_DEVICES="$gpu" OMP_NUM_THREADS=5 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
python_bin=${PYTHON_BIN:-python}
flags=(--coordinated --out "$prior" --root "$proj" --manifest "$manifest" --base "$prior/base"
    --initial "$top/online_geometry_start_20261213/online_initial.pt"
    --source "$top/online_geometry_gpu0_20261213_123329/render.pt"
    --snapshot "$top/vector_displacement_gpu0_20261214_143946/run/step_008000.pt"
    --attribute "$top/attribute_context_alternating_gpu0_20261211_131712/checkpoints/q3_pass_2_end.pt"
    --gain-checkpoint "$top/context_gain_gpu2_20261215_Efvsmd/fit/selected.pt"
    --center-run "$top/context_center_tail_gpu2_20261216_Yhyseu/run"
    --reference "$top/context_threshold_gpu2_20261215_VY0Aof")
tasks=(3_playroom_uniform 3_bonsai_uniform 3_truck_uniform 2_playroom_uniform 2_truck_uniform
       2_bonsai_uniform 3_truck_b80 3_playroom_b80 2_drjohnson_uniform 3_drjohnson_b80 3_drjohnson_uniform)

run_gpu() {
    local kind=$1 chunk=$2 limit=$3 log
    local -a options
    while true; do
        log="$dest/logs/${kind}_${task}_${chunk}.log"
        if [[ $kind == probe ]]; then
            options=(-m gaussian_jscc.enhancement_probe --blocks 2048 --audit "$dest/probes")
        else
            options=(-m gaussian_jscc.enhancement_energy_eval --results "$dest/render" --decode-limit "$limit")
        fi
        echo "$(date -Is) $kind $task chunk=$chunk"
        if "$python_bin" -u "${options[@]}" "${flags[@]}" --chunk "$chunk" --stage "$stage" \
                --scene "$scene" --layout "$layout" >"$log" 2>&1; then
            tail -1 "$log"
            break
        fi
        if ((chunk > 48)) && grep -qi 'out of memory' "$log"; then
            chunk=$((chunk/2))
            limit=$((limit/2))
            continue
        fi
        tail -20 "$log" >&2
        return 1
    done
}

for task in "${tasks[@]}"; do
    IFS=_ read -r stage scene layout <<< "$task"
    key="q$stage/eval/$scene/$layout"
    folder="$dest/probes/$key"
    if [[ ! -s "$folder/complete.json" ]]; then
        size=256
        if [[ $stage == 2 ]]; then size=384; fi
        if [[ $scene == drjohnson ]]; then size=136; fi
        run_gpu probe "$size" 0
    fi
    if [[ ! -s "$folder/energy.json" ]]; then
        "$python_bin" -u -m gaussian_jscc.enhancement_energy_audit --prior "$prior" --folder "$folder"
    fi
    if [[ ! -s "$dest/render/$key/complete.json" ]]; then
        run_gpu render 1024 2048
    fi
done
date -Is > "$dest/complete"
