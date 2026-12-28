#!/usr/bin/env bash
# 在实验目录提供 env.sh（exp、proj、top、PYTHON_BIN）、scenes.json 和 base 下的 G2 权重与校验值。
# bash scripts/run_progressive_power.sh "$exp" 0 1
# bash scripts/run_progressive_power.sh "$exp" --efficiency 0
# bash scripts/run_progressive_power.sh "$exp" --coordinated "$previous" 0 1
# bash scripts/run_progressive_power.sh "$exp" --coordinated "$previous" --partial-normalization 0 1
# bash scripts/run_progressive_power.sh "$exp" --coordinated "$previous" --partial-normalization --anchored 0 1
set -euo pipefail
root=$(realpath "${1:?需要实验目录}")
shift
stages=(1 2 3)
opts=()
efficiency=0
if [[ ${1:-} == --efficiency ]]; then
    efficiency=1
    shift
elif [[ ${1:-} == --coordinated ]]; then
    previous=$(realpath "${2:?需要原 G2 保护组目录}")
    shift 2
    [[ ! "$root" -ef "$previous" ]] || { echo '需要独立的实验目录' >&2; exit 1; }
    stages=(2 3)
    opts=(--coordinated)
    if [[ ${1:-} == --partial-normalization ]]; then
        opts+=(--partial-normalization)
        shift
        if [[ ${1:-} == --anchored ]]; then
            opts+=(--anchored)
            shift
        fi
    fi
fi
(( $# > 0 )) || { echo '需要指定可用卡号' >&2; exit 1; }
gpus=("$@")
source "$root/env.sh"
[[ "$root" -ef "$exp" ]] || exit 1
mkdir -p "$exp/logs"
exec 9>"$exp/queue.lock"
flock -n 9 || { echo '本次实验已经启动' >&2; exit 1; }
if (( ${#opts[@]} )); then
    mkdir -p "$exp/q1/train"
    first="$previous/q1/train/final.pt"
    if [[ ! -e "$exp/q1/train/final.pt" ]]; then
        cp "$first" "$exp/q1/train/final.pt"
    fi
    cmp "$first" "$exp/q1/train/final.pt"
    echo "$previous" > "$exp/source_dir.txt"
fi
echo "$$" > "$exp/queue.pid"
trap 'rc=$?; if (( rc )); then echo "$(date -Is) $rc" > "$exp/queue.failed"; fi' EXIT
rm -f -- "$exp/queue.failed"
export OMP_NUM_THREADS=5 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
stamp() { printf '%s %s\n' "$(date +%F_%T)" "$*"; }

task() {
    local gpu=$1 kind=$2 stage=$3 scene=$4 layout=$5 chunk=$6
    local -a flags=("${opts[@]}")
    if (( efficiency )); then
        if (( stage > 1 )); then flags+=(--coordinated --partial-normalization); fi
        if [[ $kind == train ]]; then flags+=(--efficiency); fi
    fi
    if [[ $stage == 2 && $kind == cache && ${#opts[@]} -eq 1 ]]; then
        flags+=(--reuse-q2 "$previous")
    fi
    # 只有首次执行时探测更大分片。显存不足后按缩小的分片重试，保持本轮的收包和视角。
    if [[ $kind == cache && $chunk == "$((128/stage))" ]] ||
       [[ $kind == eval && $chunk == "$((192/stage))" ]]; then
        flags+=(--profile-chunks)
    fi
    export CUDA_VISIBLE_DEVICES="$gpu"
    if [[ $kind == train ]]; then
        "$PYTHON_BIN" -u -m gaussian_jscc.progressive_power_training \
            --stage "$stage" --out "$exp" --base "$exp/base" --batch "$chunk" --steps 45000 \
            --root "$proj" --manifest "$exp/scenes.json" "${flags[@]}"
    else
        "$PYTHON_BIN" -u -m "gaussian_jscc.progressive_power_$kind" \
         --stage "$stage" --scene "$scene" --layout "$layout" --chunk "$chunk" \
         --out "$exp" --root "$proj" --manifest "$exp/scenes.json" --base "$exp/base" \
         --initial "$top/online_geometry_start_20261213/online_initial.pt" \
         --source "$top/online_geometry_gpu0_20261213_123329/render.pt" \
         --snapshot "$top/vector_displacement_gpu0_20261214_143946/run/step_008000.pt" \
         --attribute "$top/attribute_context_alternating_gpu0_20261211_131712/checkpoints/q3_pass_2_end.pt" \
         --gain-checkpoint "$top/context_gain_gpu2_20261215_Efvsmd/fit/selected.pt" \
         --center-run "$top/context_center_tail_gpu2_20261216_Yhyseu/run" \
         --reference "$top/context_threshold_gpu2_20261215_VY0Aof" "${flags[@]}"
    fi
}

# 每次只占用一张空闲卡。完成标志在数据、权重或渲染指标全部写完后才生效。
run_one() (
    local tag=$1 kind=$2 stage=$3 scene=$4 layout=$5 chunk=$6 marker=$7
    local gpu used log
    exec 7>"$exp/logs/$tag.lock"
    flock -n 7 || exit 0
    [[ ! -s $marker ]] || exit 0
    for gpu in "${gpus[@]}"; do
        exec 8>"$exp/gpu$gpu.lock"
        flock -n 8 || continue
        used=$(nvidia-smi -i "$gpu" --query-gpu=memory.used --format=csv,noheader,nounits)
        [[ $used =~ ^[0-9]+$ && $used -lt 600 ]] || continue
        while true; do
            log="$exp/logs/$tag.log"
            if [[ -s $log ]]; then
                mv "$log" "$exp/logs/$tag.$(date +%s%N).log"
            fi
            if [[ $kind == train ]]; then
                stamp "GPU $gpu start $tag batch=$chunk"
            else
                stamp "GPU $gpu start $tag initial_chunk=$chunk"
            fi
            if task "$gpu" "$kind" "$stage" "$scene" "$layout" "$chunk" > "$log" 2>&1 && [[ -s $marker ]]; then
                stamp "GPU $gpu complete $tag"
                exit 0
            fi
            if [[ $kind != train && $chunk -gt 8 ]] && grep -qiE 'CUDA out of memory|CUDA error: out of memory' "$log"; then
                chunk=$((chunk/2))
                continue
            fi
            stamp "GPU $gpu failed $tag"
            tail -12 "$log"
            echo "$log" > "$exp/logs/$tag.failed"
            exit 1
        done
    done
)

# 同一队列的工作进程通过文件锁动态领取不同场景，其他用户持有的卡不参与调度。
worker() {
    local kind=$1 stage=$2 chunk=$3 scene layout marker tag pending
    shift 3
    while true; do
        pending=0
        for item in "$@"; do
            scene=${item%_*}
            layout=${item##*_}
            tag="${kind}_${stage}_$item"
            case $kind in
                train) marker="$exp/q$stage/train/final.pt"; tag="train_$stage" ;;
                cache) marker="$exp/q$stage/cache/$scene/$layout/ready.json" ;;
                eval) marker="$exp/q$stage/eval/$scene/$layout/complete.json" ;;
            esac
            [[ ! -s $marker && ! -s $exp/logs/$tag.failed ]] || continue
            pending=1
            run_one "$tag" "$kind" "$stage" "$scene" "$layout" "$chunk" "$marker" || true
        done
        if (( pending == 0 )); then break; fi
        sleep 8
    done
}

batch() {
    local kind=$1 stage=$2 chunk=$3 num=$4 pid tag item
    local -a pids=()
    shift 4
    for item in "$@"; do
        tag="${kind}_${stage}_$item"
        if [[ $kind == train ]]; then tag="train_$stage"; fi
        rm -f -- "$exp/logs/$tag.failed"
    done
    for ((i=0;i<num;i++)); do
        worker "$kind" "$stage" "$chunk" "$@" &
        pids+=("$!")
    done
    for pid in "${pids[@]}"; do wait "$pid"; done
    if compgen -G "$exp/logs/${kind}_${stage}*.failed" >/dev/null; then
        stamp "q$stage $kind has unfinished tasks"
        [[ $kind == eval ]] || return 1
    fi
}

stamp "queue GPUs ${gpus[*]}"
for stage in "${stages[@]}"; do
    base="$exp/base/layer_0$stage"
    if ! [[ -s "$base.pt" && -s "$base.sha256" ]]; then
        stamp "waiting q$stage G2"
        until [[ -s "$base.pt" && -s "$base.sha256" ]]; do
            if [[ -s "$exp/base/transfer.pid" ]] && ! kill -0 "$(cat "$exp/base/transfer.pid")" 2>/dev/null; then
                [[ -s "$base.sha256" ]] || { stamp "transfer stopped, check base/transfer.log"; exit 1; }
            fi
            sleep 60
        done
    fi
    echo "$(cat "$base.sha256")  $base.pt" | sha256sum --status -c -
    stamp "q$stage G2 verified"
    batch cache "$stage" "$((128/stage))" "${#gpus[@]}" \
        truck_uniform playroom_uniform bonsai_uniform truck_mixed playroom_mixed bonsai_mixed
    stamp "q$stage responses ready"
    batch train "$stage" 384 1 all_all
    stamp "q$stage trained"
    layouts=(truck_uniform playroom_uniform bonsai_uniform drjohnson_uniform)
    if (( stage == 3 )); then layouts+=(truck_b80 playroom_b80 drjohnson_b80); fi
    batch eval "$stage" "$((192/stage))" "${#gpus[@]}" "${layouts[@]}"
done
if compgen -G "$exp/logs/*.failed" >/dev/null; then
    stamp 'incomplete evaluations'
    exit 1
fi
stamp 'complete' | tee "$exp/complete"
