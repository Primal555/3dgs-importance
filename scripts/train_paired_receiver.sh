#!/usr/bin/env bash
# 第一个参数为数据库根目录，第二个为含 scenes.json、teacher 的独立输出目录。
set -euo pipefail
umask 077
root=$(realpath "${1:?需要项目数据根目录}")
job=$(realpath "${2:?需要本组实验目录}")
shift 2
cd "$(dirname "$0")/.."
store="$root/output"
mkdir -p "$job/run"
exec 8>"$job/run.lock"
flock -n 8
echo "$$" >"$job/main.pid"
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
exec "${PYTHON_BIN:-python}" -u -m gaussian_jscc.paired_receiver_experiment \
    --root "$root" --manifest "$job/scenes.json" --teacher "$job/teacher" --out "$job/run" \
    --initial "$store/online_geometry_start_20261213/online_initial.pt" \
    --source "$store/online_geometry_gpu0_20261213_123329/render.pt" \
    --snapshot "$store/vector_displacement_gpu0_20261214_143946/run/step_008000.pt" \
    --attribute "$store/attribute_context_alternating_gpu0_20261211_131712/checkpoints/q3_pass_2_end.pt" \
    --gain-checkpoint "$store/context_gain_gpu2_20261215_Efvsmd/fit/selected.pt" \
    --center-run "$store/context_center_tail_gpu2_20261216_Yhyseu/run" \
    --resume "$@"
