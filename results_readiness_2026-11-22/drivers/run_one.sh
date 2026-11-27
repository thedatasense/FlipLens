#!/bin/bash
# Readiness-audit run driver. Usage:
#   run_one.sh <gpu> <outdir> <extra env k=v,...> -- <train.py args...>
# Mirrors scripts/run/run_gridA.sh env; logs seed/config/commit into the outdir.
set -u
GPU="$1"; OUT="$2"; EXTRA_ENV="$3"; shift 3
if [ "$1" = "--" ]; then shift; fi
cd /home/bsada1/babymedgemma
export NANO_INDEX="$PWD/data/index_transfer.json"
export NANO_FEATS="$PWD/cache/transfer_feats.pt"
export NANO_POOLED="$PWD/cache/transfer_pooled.pt"
export NANO_GEMMA_TOK=1 NANO_MAXLEN=20
export NANO_EVAL_SPLIT=val NANO_EVAL_MAX=2000
export NANO_EVAL_EVERY=500 NANO_PATIENCE=12
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
if [ -n "$EXTRA_ENV" ]; then
  for kv in ${EXTRA_ENV//,/ }; do export "$kv"; done
fi
mkdir -p "$OUT"
{
  echo "commit: $(git rev-parse HEAD)"
  echo "git_status: $(git status --porcelain | tr '\n' ';')"
  echo "gpu: $GPU"
  echo "extra_env: $EXTRA_ENV"
  echo "args: $*"
  echo "start: $(date -Is)"
} > "$OUT/run_meta.txt"
CUDA_VISIBLE_DEVICES="$GPU" python scripts/train/train.py "$@" --out "$OUT" \
  > "$OUT/log.txt" 2>&1
rc=$?
echo "end: $(date -Is)" >> "$OUT/run_meta.txt"
echo "exit_code: $rc" >> "$OUT/run_meta.txt"
exit $rc
