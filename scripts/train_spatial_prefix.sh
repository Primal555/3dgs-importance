#!/usr/bin/env bash
# 使用三场景基线的第一档末步。联合链路只比较同阶段的信道模型。
set -euo pipefail
umask 077
root=$(realpath "${1:?需要项目数据根目录}")
out=$(realpath -m "${2:?需要独立输出目录}")
cd "$(dirname "$0")/.."
store="$root/output"
py=${PYTHON_BIN:-python}
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-1}
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
base="$store/attribute_context_stable_gpu2_20261210_015850/checkpoints"
sem="$store/semantic_private128_8train4heldout_gpu0_20261204_112030/split_g40_dc16_sh72_128/checkpoints/final.pt"
manifest="${MANIFEST:-$root/configs/attribute_context_three_scenes.json}"
channel=(
    --semantic-checkpoint "$sem" --out "$out/channel" --manifest "$manifest"
    --train-scenes truck playroom bonsai --three-tier-scratch
    --attribute-context --stable-context-render --wire-repair --spatial-prefix-from "$base/layer_01.pt"
    --bootstrap-steps 12000 --bootstrap-finite-steps 2400 --render-steps 750 --render-finite-steps 150
    --neighbor-steps 0 --latent-weight 1 --attribute-weight 0.02 --local-response-weight 0.1
    --views-per-step 32 --validate-every 250 --save-every 250 --snr 10 --seed 42 --trials 4
    --record-symbol-diagnostics --cpu-threads 4
    --digital-python "${DIGITAL_PYTHON:?需要独立验收解释器}" --digital-device cpu
)
paired=(
    --root "$root" --manifest "$manifest" --out "$out/paired" --resume
    --initial "$store/online_geometry_start_20261213/online_initial.pt"
    --source "$store/online_geometry_gpu0_20261213_123329/render.pt"
    --snapshot "$store/vector_displacement_gpu0_20261214_143946/run/step_008000.pt"
    --attribute "$store/attribute_context_alternating_gpu0_20261211_131712/checkpoints/q3_pass_2_end.pt"
    --gain-checkpoint "$store/context_gain_gpu2_20261215_Efvsmd/fit/selected.pt"
    --center-run "$store/context_center_tail_gpu2_20261216_Yhyseu/run"
    --reference "$store/context_threshold_gpu2_20261215_VY0Aof"
    --baseline "$base/final.pt" --trial "$out/channel/checkpoints/final.pt"
)
if [[ ${DRY_RUN:-0} == 1 ]]; then
    exec "$py" -m gaussian_jscc.progressive_attribute_experiment "${channel[@]}" --dry-run
fi
mkdir -p "$out"
exec 8>"$out/run.lock"
flock -n 8 || exit 1
echo "$$" >"$out/main.pid"
if [[ ! -f "$out/channel/complete.json" ]]; then
    if [[ -f "$out/channel/checkpoints/latest.pt" ]]; then channel+=(--resume); fi
    echo "$(date -Is) 从 q1 末步重训 q2、q3"
    "$py" -u -m gaussian_jscc.progressive_attribute_experiment "${channel[@]}" >>"$out/channel.log" 2>&1
fi
test -s "$out/channel/complete.json"
echo "$(date -Is) 用相同的坐标 JSCC 和噪声配对验证"
exec "$py" -u -m gaussian_jscc.spatial_prefix_evaluation "${paired[@]}" >>"$out/paired.log" 2>&1
