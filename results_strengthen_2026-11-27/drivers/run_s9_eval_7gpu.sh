#!/usr/bin/env bash
set -euo pipefail
D="/home/bsada1/babymedgemma/results_strengthen_2026-11-27/drivers"
L="/home/bsada1/babymedgemma/results_strengthen_2026-11-27/logs"
PY="/home/bsada1/miniconda3/bin/python"
export PYTHONPATH="$D"

# Distribute remaining 9 shards evenly across GPUs 1-7 (~1-2 per GPU = ~2 min!)
CUDA_VISIBLE_DEVICES=1 "$PY" "$D/s9_eval_shards.py" --ckpts "aug_targeted_s456,canon_full_s123" > "$L/s9_r1.log" 2>&1 & p1=$!
CUDA_VISIBLE_DEVICES=2 "$PY" "$D/s9_eval_shards.py" --ckpts "aug_targeted_s789,canon_full_s456" > "$L/s9_r2.log" 2>&1 & p2=$!
CUDA_VISIBLE_DEVICES=3 "$PY" "$D/s9_eval_shards.py" --ckpts "aug_targeted_s2024" > "$L/s9_r3.log" 2>&1 & p3=$!
CUDA_VISIBLE_DEVICES=4 "$PY" "$D/s9_eval_shards.py" --ckpts "aug_full_s42" > "$L/s9_r4.log" 2>&1 & p4=$!
CUDA_VISIBLE_DEVICES=5 "$PY" "$D/s9_eval_shards.py" --ckpts "canon_targeted_s42" > "$L/s9_r5.log" 2>&1 & p5=$!
CUDA_VISIBLE_DEVICES=6 "$PY" "$D/s9_eval_shards.py" --ckpts "canon_targeted_s123" > "$L/s9_r6.log" 2>&1 & p6=$!
CUDA_VISIBLE_DEVICES=7 "$PY" "$D/s9_eval_shards.py" --ckpts "canon_targeted_s456" > "$L/s9_r7.log" 2>&1 & p7=$!

wait "$p1" && wait "$p2" && wait "$p3" && wait "$p4" && wait "$p5" && wait "$p6" && wait "$p7"

CUDA_VISIBLE_DEVICES=1 "$PY" "$D/s9_eval_shards.py" --merge
