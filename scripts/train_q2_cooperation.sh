#!/usr/bin/env bash
# 顺序训练各项改动。显存充足时，上一项的测试与下一项的训练共用同一张卡。
set -euo pipefail
source_run=${1:?需要 q2 残差协同组的 run 目录}
out=${2:?需要独立的结果目录}
mkdir -p "$out"
exec 9>"$out/series.lock"
flock -n 9 || { echo "该实验队列已在运行" >&2; exit 1; }
runner=(python -u -m gaussian_jscc.attribute_sharing_trials --source-run "$source_run" --out "$out")
test_pid=
wait_for_test() {
    if [[ -n "$test_pid" ]]; then
        wait "$test_pid"
        test_pid=
    fi
}
for stage in 01_increment 02_pair 03_agreement 04_route; do
    folder="$out/$stage"
    mkdir -p "$folder"
    if [[ ! -f "$folder/validation_summary.json" ]]; then
        if [[ -n "$test_pid" ]]; then
            free=$(nvidia-smi -i "${CUDA_VISIBLE_DEVICES:-0}" --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null || true)
            if [[ ! "$free" =~ ^[0-9]+$ ]] || ((free < 14336)); then
                wait_for_test
            fi
        fi
        echo "$(date -Is) 开始训练 $stage"
        "${runner[@]}" --stage "$stage" >> "$folder/train.log" 2>&1 &
        train_pid=$!
        echo "$train_pid" > "$folder/train.pid"
        wait "$train_pid"
        echo "$(date -Is) 完成验证 $stage"
    fi
    wait_for_test
    if [[ ! -f "$folder/complete.json" ]]; then
        echo "$(date -Is) 开始测试 $stage"
        "${runner[@]}" --stage "$stage" --test >> "$folder/test.log" 2>&1 &
        test_pid=$!
        echo "$test_pid" > "$folder/test.pid"
    fi
done
wait_for_test
echo "$(date -Is) 全部训练和测试完成"
