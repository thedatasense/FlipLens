#!/usr/bin/env bash
set -euo pipefail
D="/home/bsada1/babymedgemma/results_strengthen_2026-11-27/drivers"
L="/home/bsada1/babymedgemma/results_strengthen_2026-11-27/logs"
PY="/home/bsada1/miniconda3/bin/python"
mkdir -p "$L"
export PYTHONPATH="$D"

CUDA_VISIBLE_DEVICES=5 "$PY" "$D/s9_medgemma4b_rope_check.py" --precompute-only > "$L/s9_precompute.log" 2>&1

CUDA_VISIBLE_DEVICES=5 "$PY" "$D/s9_medgemma4b_rope_check.py" --train-seed 42 > "$L/s9_g5.log" 2>&1 & p5=$!
CUDA_VISIBLE_DEVICES=6 "$PY" "$D/s9_medgemma4b_rope_check.py" --train-seed 123 > "$L/s9_g6.log" 2>&1 & p6=$!
CUDA_VISIBLE_DEVICES=7 "$PY" "$D/s9_medgemma4b_rope_check.py" --train-seed 456 > "$L/s9_g7.log" 2>&1 & p7=$!

wait "$p5"
wait "$p6"
wait "$p7"

CUDA_VISIBLE_DEVICES=5 "$PY" "$D/s9_medgemma4b_rope_check.py" --eval-all > "$L/s9_eval.log" 2>&1
cat "$L/s9_precompute.log" "$L/s9_g5.log" "$L/s9_g6.log" "$L/s9_g7.log" "$L/s9_eval.log"
