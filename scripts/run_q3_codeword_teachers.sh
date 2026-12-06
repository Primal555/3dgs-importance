#!/usr/bin/env bash
set -euo pipefail
run=${1:?completed alternating photo run}
historical=${2:?directory containing the two completed decoder-only controls}
out=${3:?output directory for the two strengths}
cd "$(dirname "$0")/.."
py=${PYTHON_BIN:-python}
control="$historical/q3_rx_control"
semantic="$historical/q3_rx_noisy_anchor"
test -r "$control/complete.json"
test -r "$semantic/complete.json"
mkdir -p "$out"
exec 8>"$out/schedule.lock"
flock -n 8 || { echo 'Codeword pair already scheduled'; exit 1; }

run_arm() {
    local arm=$1
    shift
    local args=(--run "$run" --out "$out/$arm" --arm "$arm")
    if [[ -f "$out/$arm/plan.json" ]]; then args+=(--resume); fi
    "$py" -u -m gaussian_jscc.progressive_receiver_trials "${args[@]}" "$@" >>"$out/$arm.log" 2>&1
}

low=q3_rx_codeword25
high=q3_rx_codeword50
if [[ ! -f "$out/$low/checkpoints/latest.pt" ]]; then
    run_arm "$low" --through-step 1 --train-only
    if "$py" -c 'import json,sys; sys.exit(0 if json.load(open(sys.argv[1]))["equivalent_teachers"] else 1)' "$out/$low/noisy_anchor_calibration.json"; then
        echo 'Both teachers gave equivalent gradients; no training scheduled.'
        exit 0
    fi
    test -f "$out/$low/checkpoints/latest.pt"
fi

run_arm "$low" --train-only &
low_pid=$!
run_arm "$high" --train-only --calibration-from "$out/$low" &
high_pid=$!
status=0
wait "$low_pid" || status=1
wait "$high_pid" || status=1
if (( status )); then exit "$status"; fi
for arm in "$low" "$high"; do
    test -r "$out/$arm/training_verified.json"
    controls=(--receiver-control "$control" --receiver-control "$semantic")
    if [[ "$arm" == "$high" ]]; then controls+=(--receiver-control "$out/$low"); fi
    run_arm "$arm" "${controls[@]}"
done
