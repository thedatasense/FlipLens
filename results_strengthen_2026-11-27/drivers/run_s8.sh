#!/usr/bin/env bash
set -euo pipefail
D="/home/bsada1/babymedgemma/results_strengthen_2026-11-27/drivers"
L="/home/bsada1/babymedgemma/results_strengthen_2026-11-27/logs"
PY="/home/bsada1/miniconda3/bin/python"
mkdir -p "$L"
export PYTHONPATH="$D"

CUDA_VISIBLE_DEVICES=1 "$PY" "$D/s8_adversarial_heldout_clean.py" --seeds 0,1 > "$L/s8_g1.log" 2>&1 & p1=$!
CUDA_VISIBLE_DEVICES=2 "$PY" "$D/s8_adversarial_heldout_clean.py" --seeds 2,3 > "$L/s8_g2.log" 2>&1 & p2=$!
CUDA_VISIBLE_DEVICES=3 "$PY" "$D/s8_adversarial_heldout_clean.py" --seeds 4,5 > "$L/s8_g3.log" 2>&1 & p3=$!
CUDA_VISIBLE_DEVICES=4 "$PY" "$D/s8_adversarial_heldout_clean.py" --seeds 6,7 > "$L/s8_g4.log" 2>&1 & p4=$!

wait "$p1"
wait "$p2"
wait "$p3"
wait "$p4"

CUDA_VISIBLE_DEVICES=1 "$PY" "$D/s8_adversarial_heldout_clean.py" --aggregate-only > "$L/s8_agg.log" 2>&1
cat "$L/s8_g1.log" "$L/s8_g2.log" "$L/s8_g3.log" "$L/s8_g4.log"
tail -n 35 "$L/s8_agg.log"
