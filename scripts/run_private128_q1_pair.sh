#!/usr/bin/env bash
# Two matched q1 receivers share the GPU with the running q3 trial.
set -euo pipefail
source_run=${1:?completed alternating photo run}
suite=${2:?suite directory containing q3_photo}
cd "$(dirname "$0")/.."
python_bin=${PYTHON_BIN:-python}
q3="$suite/q3_photo"
test -r "$q3/plan.json"
exec 8>"$suite/q1_queue.lock"
flock -n 8 || { echo 'q1 pair already running' >&2; exit 1; }
arms=(q1_pointwise q1_spatial)

run_arm() {
    local arm=$1
    shift
    local args=(--run "$source_run" --out "$suite/$arm" --arm "$arm")
    if [[ -f "$suite/$arm/plan.json" ]]; then args+=(--resume); fi
    "$python_bin" -u -m gaussian_jscc.progressive_receiver_trials "${args[@]}" "$@" >>"$suite/$arm.log" 2>&1
}

# Bound the first slices so both receivers provide early training diagnostics.
for boundary in 25 75 150 250; do
    for arm in "${arms[@]}"; do
        if [[ -f "$q3/training_verified.json" ]]; then break 2; fi
        run_arm "$arm" --through-step "$boundary" --train-only --yield-on "$q3/training_verified.json"
    done
done

# Give the full-scene digital verification exclusive access, including its LDPC subprocess.
while [[ ! -f "$q3/complete.json" ]]; do
    if [[ -r "$suite/q3_photo.pid" ]] && ! kill -0 "$(cat "$suite/q3_photo.pid")" 2>/dev/null; then
        echo 'q3 exited before completing delivery; resume q3 and restart this queue' >&2
        exit 1
    fi
    sleep 15
done

pids=()
for arm in "${arms[@]}"; do
    if [[ ! -f "$suite/$arm/training_verified.json" ]]; then
        run_arm "$arm" --train-only &
        pids+=("$!")
    fi
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
if (( status )); then exit "$status"; fi
run_arm q1_pointwise
run_arm q1_spatial --pointwise-control "$suite/q1_pointwise"
