#!/usr/bin/env bash
# 三档方向保护与双分支 G2 共同训练。每档封存后用同一套坐标 JSCC 做四次属性噪声回放。
set -euo pipefail
umask 077
root=$(realpath "${1:?需要项目数据根目录}")
out=$(realpath -m "${2:?需要独立输出目录}")
cd "$(dirname "$0")/.."
py=${PYTHON_BIN:-python}
store="$root/output"
manifest="${MANIFEST:-$root/configs/attribute_context_three_scenes.json}"
sem="$store/semantic_private128_8train4heldout_gpu0_20261204_112030/split_g40_dc16_sh72_128/checkpoints/final.pt"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export GS_CHANNEL_HOST_DIR="${GS_CHANNEL_HOST_DIR:-$HOME/.cache/3dgs-importance/channel-host-$(hostname)/gpu${CUDA_VISIBLE_DEVICES:-0}}"
mkdir -p "$out/logs" "$GS_CHANNEL_HOST_DIR"
exec 8>"$out/run.lock"
flock -n 8 || exit 1
channel=(
    --semantic-checkpoint "$sem" --manifest "$manifest" --train-scenes truck playroom bonsai
    --three-tier-scratch --attribute-context --stable-context-render --wire-repair
    --spatial-content --spatial-variant split --surface-consistency --joint-direction --xyz-compression delta_zlib
    --bootstrap-steps 12000 --bootstrap-finite-steps 2400 --render-steps 750 --render-finite-steps 150
    --neighbor-steps 0 --latent-weight 1 --attribute-weight 0.02 --local-response-weight 0.1
    --views-per-step 32 --validate-every 250 --save-every 250 --snr 10 --seed 42 --trials 4
    --record-symbol-diagnostics --cpu-threads 4
    --digital-python "${DIGITAL_PYTHON:?需要独立验收解释器}" --digital-device cpu
)
train=("$py" -u -m gaussian_jscc.progressive_attribute_experiment "${channel[@]}")
if [[ ${3:-} == dry ]]; then
    exec "${train[@]}" --out "$out/channel" --dry-run
fi
profile="$out/profile"
if [[ ! -s "$out/execution.json" ]]; then
    if [[ -d "$profile" ]]; then
        profile=$(mktemp -d "$out/profile_retry_XXXXXX")/profile
    fi
    "${train[@]}" --profile-joint --out "$profile" >> "$out/profile.log" 2>&1
    test -s "$profile/profile.json"
    cp "$profile/profile.json" "$out/execution.tmp"
    mv "$out/execution.tmp" "$out/execution.json"
fi
if [[ ${3:-} == profile ]]; then exit 0; fi
echo "$$" > "$out/main.pid"
for stage in 1 2 3; do
    flags=()
    if (( stage < 3 )); then flags+=(--stop-after-tier "$stage"); fi
    if [[ -s "$out/channel/checkpoints/latest.pt" ]]; then flags+=(--resume); fi
    file="$out/channel/checkpoints/layer_0$stage"
    if [[ ! -f "$out/channel/tier_0$stage.done" ]]; then
        echo "$(date -Is) q$stage 训练"
        "${train[@]}" --out "$out/channel" --joint-profile "$out/execution.json" "${flags[@]}" >> "$out/channel.log" 2>&1
        test -s "$file.pt"
        sha256sum "$file.pt" | cut -d' ' -f1 > "$file.sha256"
        date -Is > "$out/channel/tier_0$stage.done"
    fi
    for scene in truck playroom bonsai drjohnson; do
        layouts=(uniform)
        if (( stage == 3 )) && [[ "$scene" != bonsai ]]; then layouts+=(b80); fi
        for layout in "${layouts[@]}"; do
            if [[ -s "$out/q$stage/eval/$scene/$layout/complete.json" ]]; then continue; fi
            echo "$(date -Is) q$stage $scene $layout 坐标与属性联合验证"
            "$py" -u -m gaussian_jscc.joint_direction_eval \
                --stage "$stage" --scene "$scene" --layout "$layout" --chunk "$((192/stage))" --profile-chunks \
                --out "$out" --root "$root" --manifest "$manifest" --base "$out/channel/checkpoints" \
                --archive "$store/g2_protection_efficiency_gpu0_20261228_230507_DdcYL5" \
                --initial "$store/online_geometry_start_20261213/online_initial.pt" \
                --source "$store/online_geometry_gpu0_20261213_123329/render.pt" \
                --snapshot "$store/vector_displacement_gpu0_20261214_143946/run/step_008000.pt" \
                --attribute "$store/attribute_context_alternating_gpu0_20261211_131712/checkpoints/q3_pass_2_end.pt" \
                --gain-checkpoint "$store/context_gain_gpu2_20261215_Efvsmd/fit/selected.pt" \
                --center-run "$store/context_center_tail_gpu2_20261216_Yhyseu/run" \
                --reference "$store/context_threshold_gpu2_20261215_VY0Aof" >> "$out/logs/q${stage}_${scene}_${layout}.log" 2>&1
        done
    done
done
date -Is > "$out/complete"
