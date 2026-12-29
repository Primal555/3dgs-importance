#!/usr/bin/env bash
# 在配对目录分别运行 control 和 feedback，训练前两张卡共享分路径实测结果。
set -euo pipefail
umask 077
pair=$(realpath "${1:?需要配对实验根目录}")
role=${2:?需要 control 或 feedback}
phase=${3:-train}
case "$role" in control|feedback) ;; *) exit 2 ;; esac
cd "$(dirname "$0")/.."
py=${PYTHON_BIN:-python}
exec 8>"$pair/$role.lock"
flock -n 8 || exit 1
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export GS_CHANNEL_HOST_DIR="${GS_CHANNEL_HOST_DIR:-$pair/host}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
args=(--base "$pair/base" --manifest "$pair/scenes.json" --role "$role")
case "$phase" in
    profile)
        exec "$py" -u -m gaussian_jscc.prefix_feedback_runtime "${args[@]}" --out "$pair/profile_$role"
        ;;
    train)
        test -s "$pair/profile_control/profile.json" && test -s "$pair/profile_feedback/profile.json" || exit 2
        exec "$py" -u -m gaussian_jscc.prefix_feedback_experiment "${args[@]}" --out "$pair"
        ;;
    *) exit 2 ;;
esac
