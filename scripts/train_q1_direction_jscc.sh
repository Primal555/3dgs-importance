#!/usr/bin/env bash
# sensitivity 使用同一权重做四种配对交付，只运行给定实验。
set -euo pipefail
umask 077
root=$(realpath "${1:?需要项目数据根目录}")
out=$(realpath -m "${2:?需要本轮配对实验根目录}")
arm=${3:?请选择 control、direction 或 sensitivity}
shift 3
case "$arm" in control|direction|sensitivity) ;; *) echo '请选择 control、direction 或 sensitivity' >&2; exit 2 ;; esac
cd "$(dirname "$0")/.."
store="$root/output"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export GS_CHANNEL_HOST_DIR="${GS_CHANNEL_HOST_DIR:-${XDG_CACHE_HOME:-$HOME/.cache}/3dgs-importance/channel-host-$(hostname)}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
if [[ " $* " != *" --dry-run "* ]]; then
    mkdir -p "$out/$arm"
    exec 8>"$out/$arm/run.lock"
    flock -n 8
    echo "$$" >"$out/$arm/main.pid"
fi
exec "${PYTHON_BIN:-python}" -u -m gaussian_jscc.q1_direction_experiment \
    --root "$root" --manifest "${MANIFEST:-$PWD/configs/attribute_context_three_scenes.json}" \
    --out "$out" --arm "$arm" --resume \
    --semantic-checkpoint "$store/semantic_private128_8train4heldout_gpu0_20261204_112030/split_g40_dc16_sh72_128/checkpoints/final.pt" \
    --initial "$store/online_geometry_start_20261213/online_initial.pt" \
    --source "$store/online_geometry_gpu0_20261213_123329/render.pt" \
    --snapshot "$store/vector_displacement_gpu0_20261214_143946/run/step_008000.pt" \
    --attribute "$store/attribute_context_alternating_gpu0_20261211_131712/checkpoints/q3_pass_2_end.pt" \
    --gain-checkpoint "$store/context_gain_gpu2_20261215_Efvsmd/fit/selected.pt" \
    --center-run "$store/context_center_tail_gpu2_20261216_Yhyseu/run" "$@"
