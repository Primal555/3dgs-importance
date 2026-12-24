#!/usr/bin/env bash
set -euo pipefail
root=${1:?需要项目数据根目录}
job=${2:?需要包含 scenes.json 和 teacher 的实验目录}
shift 2
store="$root/output"
mkdir -p "$job/run"
exec 8>"$job/run.lock"
flock -n 8
echo "$$" >"$job/main.pid"
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
exec "${PYTHON_BIN:-python}" -u -m gaussian_jscc.direction_distill_experiment \
    --root "$root" --manifest "$job/scenes.json" --teacher "$job/teacher" --out "$job/run" \
    --initial "$store/online_geometry_start_20261213/online_initial.pt" \
    --source "$store/online_geometry_gpu0_20261213_123329/render.pt" \
    --snapshot "$store/vector_displacement_gpu0_20261214_143946/run/step_008000.pt" \
    --attribute "$store/attribute_context_alternating_gpu0_20261211_131712/checkpoints/q3_pass_2_end.pt" \
    --gain-checkpoint "$store/context_gain_gpu2_20261215_Efvsmd/fit/selected.pt" \
    --center-run "$store/context_center_tail_gpu2_20261216_Yhyseu/run" \
    --resume "$@"
