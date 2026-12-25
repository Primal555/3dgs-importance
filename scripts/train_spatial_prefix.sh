#!/usr/bin/env bash
# 各组独立对照共用三场景轮换和联合链路验证。
set -euo pipefail
umask 077
root=$(realpath "${1:?需要项目数据根目录}")
out=$(realpath -m "${2:?需要独立输出目录}")
cd "$(dirname "$0")/.."
store="$root/output"
py=${PYTHON_BIN:-python}
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-1}
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export GS_CHANNEL_HOST_DIR="${GS_CHANNEL_HOST_DIR:-${XDG_CACHE_HOME:-$HOME/.cache}/3dgs-importance/channel-host-$(hostname)}"
mkdir -p "$GS_CHANNEL_HOST_DIR"
base="$store/attribute_context_stable_gpu2_20261210_015850/checkpoints"
reference="$store/semantic_private128_8train4heldout_gpu0_20261204_112030"
arm=split_g40_dc16_sh72_128
sem="$reference/$arm/checkpoints/final.pt"
manifest="${MANIFEST:-$root/configs/attribute_context_three_scenes.json}"
semantic=()
split=
reconstruction=0
pause_bootstrap=0
case "${3:-prefix}" in
    prefix) variant=(--spatial-prefix-from "$base/layer_01.pt")
            title='从 q1 末步重训 q2、q3' ;;
    content) variant=(--spatial-content --xyz-compression delta_zlib)
             title='从 q1 重训各档信道收发器内部空间交互' ;;
    contrast_tx|contrast_rx|contrast_tx_multi)
        content=$(realpath "${4:?需要内部空间交互对照的 channel 目录}")
        side=${3#contrast_}
        ref=$(realpath "${5:?需要独立保存的三档扰动参照权重}")
        test -s "$ref"
        variant=(--spatial-content --xyz-compression delta_zlib --render-contrast "$side" --contrast-reference "$ref")
        title="从 q1 重训三档，渲染对比监督 $side"
        ;;
    own_skip|low_modulation|surface|surface_loss)
        reconstruction=1
        content=$(realpath "${4:?请提供内部空间交互对照组的 channel 目录}")
        test -s "$content/checkpoints/layer_02.pt"
        variant=(--spatial-content --through-tier 2 --xyz-compression delta_zlib)
        if [[ $3 == surface ]]; then
            variant+=(--spatial-variant surface)
            title='G1 从 q1 重训至 q2，收发端内部交互加入局部切平面偏置'
        elif [[ $3 == surface_loss ]]; then
            variant+=(--surface-consistency)
            title='G2 从 q1 重训至 q2，按源点云监督切向覆盖和局部厚度'
        elif [[ $3 == own_skip ]]; then
            variant+=(--spatial-variant own_skip)
            title='重训 q1、q2，第一次内部交互保留本点直连'
        else
            test -s "$content/checkpoints/layer_01.pt"
            variant+=(--low-modulation-from "$content/checkpoints/layer_01.pt")
            title='继承原版内部交互 q1，q2 低档邻居调制本点增强量'
        fi
        ;;
    directional|directional_block|directional_dynamic|directional_subspace|directional_subspace_head)
        split=$(realpath "${4:?需要双分支组的 channel 目录}")
        test -s "$split/checkpoints/layer_01.pt"
        variant=(--spatial-content --spatial-variant split --xyz-compression delta_zlib
                 --directional-protection --through-tier 1 --q1-render-groups "${Q1_RENDER_GROUPS:-1}")
        title='双分支 q1 从头训练，逐点等能量保护与在线渲染方向监督'
        if [[ $3 == directional_subspace || $3 == directional_subspace_head ]]; then
            variant+=(--sensitive-subspace)
            title='双分支 q1 从头训练，逐高斯敏感方向和收发一致性，每次监督校准两个参数组'
            if [[ $3 == directional_subspace_head ]]; then
                variant+=(--direction-head-only)
                title='双分支 q1 从头训练，每次方向辅助监督只校准并更新方向头'
            fi
            if [[ ${PAUSE_AFTER_Q1_BOOTSTRAP:-0} == 1 ]]; then
                variant+=(--pause-after-q1-bootstrap)
                pause_bootstrap=1
            fi
        elif [[ $3 == directional_block ]]; then
            variant+=(--block-directional-power)
            title='双分支 q1 从头训练，块内跨高斯功率调配与在线渲染方向监督'
        elif [[ $3 == directional_dynamic ]]; then
            variant+=(--dynamic-direction-from "$(realpath "${5:?需要原逐点等能量组的 q1 预训练存档}")")
            title='双分支 q1 逐点等能量保护，每两次带噪渲染用四视角校准方向梯度至 100%'
        fi
        ;;
    split_g2)
        split_baseline=$(realpath "${4:?请提供同阶段双分支组的 final.pt}")
        test -s "$split_baseline"
        variant=(--spatial-content --spatial-variant split --surface-consistency --xyz-compression delta_zlib)
        title='双分支空间交互从 q1 重训三档，按源点云监督切向覆盖和局部厚度'
        ;;
    noise|split)
        variant=(--spatial-content --spatial-variant "$3" --xyz-compression delta_zlib)
        if [[ $3 == noise ]]; then
            title='接收端内部空间交互读取属性噪声估计，从 q1 重训三档'
        else
            title='收发端内部空间交互分开计算自身与邻域增量，从 q1 重训三档'
        fi
        ;;
    wire)
        content=$(realpath "${4:?请提供内部空间交互对照组的 channel 目录}")
        test -s "$content/checkpoints/layer_01.pt"
        variant=(--spatial-content --wire-recalibrate-from "$content/checkpoints/layer_01.pt")
        title='继承内部空间交互组 q1，预训练 600 步后重校准当前增强段的码字监督'
        ;;
    feedback) variant=(--spatial-content --noise-render-feedback --xyz-compression delta_zlib)
              title='内部空间交互组从 q1 训练，在带噪渲染阶段加入局部失真反馈' ;;
    wide) variant=(--message-mode scalar32 --xyz-compression delta_zlib)
          title='从 q1 重训各档 32 维邻域消息，保留组内共享的邻居权重' ;;
    vector) variant=(--message-mode vector12 --xyz-compression delta_zlib)
            title='从 q1 重训各档 12 维邻域消息，逐维学习邻居权重' ;;
    tier_heads)
        variant=(--spatial-content --message-mode tier_heads32 --xyz-compression delta_zlib)
        title='从 q1 重训内部空间交互与分段四头属性消息'
        ;;
    semantic)
        # Preserve the archived scene order when the dataset is installed outside the code tree.
        if [[ -z ${MANIFEST:-} ]]; then
            manifest="$out/semantic_scenes.json"
            "$py" - "$root" "$reference" "$manifest" <<'PY'
import json
import sys
from pathlib import Path
root, reference, path = map(Path, sys.argv[1:])
source = json.loads((reference/'plan.json').read_text())
specs = {}
for config in ('attribute_context_three_scenes', 'mipnerf360_pruned_codec'):
    for s in json.loads(Path(f'configs/{config}.json').read_text())['scenes']:
        if specs.setdefault(s['name'], s) != s:
            raise ValueError(s['name'])
scenes = [specs[s['name']] for s in source['selected_scenes'] + source['heldout_scenes']]
data = dict(root=str(root), scenes=scenes)
path.parent.mkdir(parents=True, exist_ok=True)
if path.exists():
    if json.loads(path.read_text()) != data:
        raise ValueError('已有场景清单与本次实验不匹配')
else:
    path.write_text(json.dumps(data, indent=2))
PY
        fi
        semantic=(
            --run "$store/successive_mip360_gpu1_20261023_142948/training"
            --attention-reference "$reference" --out "$out/semantic" --arms "$arm"
            --scene-manifests "$manifest" --bootstrap-steps 20000 --render-steps 4000
            --bootstrap-lr 1e-4 --render-lr 1e-5 --attribute-weight 0.01
            --views-per-step 32 --blocks-per-batch 16 --validation-views 32 --test-views 32
            --validate-every 1000 --save-every 100 --seed 42 --cpu-threads 4
        )
        sem="$out/semantic/$arm/checkpoints/final.pt"
        variant=(--xyz-compression delta_zlib)
        title='冻结新语义主干，从 q1 重训基线三档信道'
        ;;
    *) echo "实验选项应为 prefix、content、contrast_tx、contrast_rx、contrast_tx_multi、own_skip、low_modulation、surface、surface_loss、noise、split、split_g2、directional、directional_block、directional_dynamic、directional_subspace、directional_subspace_head、wire、feedback、wide、vector、tier_heads 或 semantic" >&2; exit 2 ;;
esac
baseline="$base/final.pt"
if [[ ${3:-} == split_g2 ]]; then
    baseline=$split_baseline
elif [[ -n ${split:-} ]]; then
    baseline="$split/checkpoints/layer_01.pt"
elif (( reconstruction )); then
    baseline="$content/checkpoints/layer_02.pt"
elif [[ ${3:-} == wire || ${3:-} == contrast_* ]]; then
    baseline="$content/checkpoints/final.pt"
elif [[ ( ${3:-} == tier_heads || ${3:-} == feedback || ${3:-} == noise || ${3:-} == split ) && -n ${CONTENT_BASELINE:-} ]]; then
    baseline=$CONTENT_BASELINE
fi
channel=(
    --semantic-checkpoint "$sem" --out "$out/channel" --manifest "$manifest"
    --train-scenes truck playroom bonsai --three-tier-scratch
    --attribute-context --stable-context-render --wire-repair "${variant[@]}"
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
    --baseline "$baseline" --trial "$out/channel/checkpoints/final.pt"
)
if [[ -n ${SPATIAL_RENDER_GROUPS:-} ]]; then
    channel+=(--spatial-render-groups "$SPATIAL_RENDER_GROUPS")
fi
if [[ -n ${SPATIAL_EVAL_GROUPS:-} ]]; then
    channel+=(--spatial-eval-groups "$SPATIAL_EVAL_GROUPS")
fi
evaluator=gaussian_jscc.spatial_prefix_evaluation
if (( reconstruction )); then
    evaluator=gaussian_jscc.spatial_reconstruction_evaluation
else
    paired+=(--reference "$store/context_threshold_gpu2_20261215_VY0Aof")
fi
if [[ -n ${SPATIAL_MEMORY_FRACTION:-} ]]; then
    if (( ${#semantic[@]} )); then semantic+=(--memory-fraction "$SPATIAL_MEMORY_FRACTION"); fi
    channel+=(--memory-fraction "$SPATIAL_MEMORY_FRACTION")
    paired+=(--memory-fraction "$SPATIAL_MEMORY_FRACTION")
fi
if [[ ${DRY_RUN:-0} == 1 ]]; then
    if (( ${#semantic[@]} )) && [[ ! -f "$sem" ]]; then
        exec "$py" -m gaussian_jscc.semantic_attribute_experiment "${semantic[@]}" --dry-run
    fi
    exec "$py" -m gaussian_jscc.progressive_attribute_experiment "${channel[@]}" --dry-run
fi
mkdir -p "$out"
exec 8>"$out/run.lock"
flock -n 8 || exit 1
echo "$$" >"$out/main.pid"
if (( ${#semantic[@]} )) && [[ ! -f "$out/semantic/complete.json" ]]; then
    if [[ -f "$out/semantic/plan.json" ]]; then semantic+=(--resume); fi
    echo "$(date -Is) 在八个场景上训练分层注意力语义编解码器"
    "$py" -u -m gaussian_jscc.semantic_attribute_experiment "${semantic[@]}" >>"$out/semantic.log" 2>&1
fi
test -s "$sem"
if [[ ! -f "$out/channel/complete.json" ]]; then
    if [[ -f "$out/channel/checkpoints/latest.pt" ]]; then channel+=(--resume); fi
    echo "$(date -Is) $title"
    "$py" -u -m gaussian_jscc.progressive_attribute_experiment "${channel[@]}" >>"$out/channel.log" 2>&1
fi
if (( pause_bootstrap )); then
    test -s "$out/channel/checkpoints/layer_01_bootstrap.pt"
    echo "$(date -Is) 已保留 q1 预训练验证结果和可续训存档"
    exit 0
fi
test -s "$out/channel/complete.json"
echo "$(date -Is) 等待整场验证时隙"
exec 9>"$GS_CHANNEL_HOST_DIR/validation.lock"
flock 9
echo "$(date -Is) 用相同的坐标 JSCC 和噪声配对验证"
exec "$py" -u -m "$evaluator" "${paired[@]}" >>"$out/paired.log" 2>&1
