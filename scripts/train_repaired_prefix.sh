#!/usr/bin/env bash
# 传入第四个参数可继承三场景基线的 q1，交替训练读取本次完成的 q3。
set -euo pipefail
if [[ $# != 3 && $# != 4 ]]; then
    echo "用法  bash $0 SEMANTIC_FINAL MANIFEST RUN_DIRECTORY [Q1_CHECKPOINT]" >&2
    exit 2
fi
sem=$(realpath "$1")
manifest=$(realpath "$2")
root=$(realpath -m "$3")
if [[ $# == 4 ]]; then q1=$(realpath "$4"); fi
py=${PYTHON_BIN:-python}
: "${DIGITAL_PYTHON:?请指定侧信息交付验证的解释器}"
cd "$(dirname "$0")/.."
channel=(
    -u -m gaussian_jscc.progressive_attribute_experiment
    --semantic-checkpoint "$sem" --out "$root/channel" --manifest "$manifest"
    --train-scenes truck playroom bonsai --three-tier-scratch --xyz-compression delta_zlib
    --wire-repair --repaired-prefix --attribute-context --stable-context-render
    --bootstrap-steps 12000 --bootstrap-finite-steps 2400
    --render-steps 750 --render-finite-steps 150 --views-per-step 32
    --latent-weight 1 --attribute-weight 0.02 --local-response-weight 0.1
    --record-symbol-diagnostics --validate-every 250 --save-every 250
    --snr 10 --seed 42 --trials 4 --cpu-threads 4 --digital-python "$DIGITAL_PYTHON"
)
if [[ $# == 4 ]]; then channel+=(--repaired-prefix-from "$q1"); fi
joint=(
    -u -m gaussian_jscc.progressive_attribute_joint
    --run "$root/channel" --out "$root/joint"
    --alternate-tiers --clean-photo-supervision
    --steps-per-scene 1000 --finite-noiseless-every 5
    --attribute-weight 0.02 --semantic-anchor-weight 0.02
    --lr 1e-5 --validate-every 250 --save-every 100 --digital-python "$DIGITAL_PYTHON"
)
if [[ ${DRY_RUN:-0} == 1 ]]; then
    exec "$py" "${channel[@]}" --dry-run
fi
test -x "$DIGITAL_PYTHON"
mkdir -p "$root"
if [[ ${RESUME:-0} == 1 ]]; then
    if [[ -f "$root/channel/plan.json" ]]; then channel+=(--resume); fi
    if [[ -f "$root/joint/plan.json" ]]; then joint+=(--resume); fi
fi
echo "$(date -Is) 开始信道训练，日志 $root/channel.log"
"$py" "${channel[@]}" >>"$root/channel.log" 2>&1
test -s "$root/channel/complete.json"
echo "$(date -Is) 开始两轮交替训练，日志 $root/joint.log"
"$py" "${joint[@]}" >>"$root/joint.log" 2>&1
test -s "$root/joint/complete.json"
echo "$(date -Is) 开始复核各段码字修复，日志 $root/new_audit.log"
"$py" -u -m gaussian_jscc.wire_prefix_audit --checkpoint "$root/joint/checkpoints/final.pt" \
    --out "$root/new_audit" >>"$root/new_audit.log" 2>&1
echo "$(date -Is) 训练与复核完成"
