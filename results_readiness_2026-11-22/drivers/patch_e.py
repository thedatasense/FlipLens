"""Run experiment E (rank-1 transplant) for the readiness audit.

The committed scripts/experiments/experiment_e.py passes arch= to train_model,
which the current training.py no longer accepts; this driver wraps train_model to
drop that keyword and otherwise runs experiment_e.run() unchanged, with the same
defaults the existing results_transfer_patch runs used (lr 3e-4 via train_model's
default, steps 12000, grounding token, 60 flip targets).

    python patch_e.py --regime augmented --seed 3 --out <dir>
"""
from __future__ import annotations

import argparse, os, sys

sys.path.insert(0, "/home/bsada1/babymedgemma/src")
sys.path.insert(0, "/home/bsada1/babymedgemma")
os.environ.setdefault("NANO_INDEX", "/home/bsada1/babymedgemma/data/index_transfer.json")
os.environ.setdefault("NANO_FEATS", "/home/bsada1/babymedgemma/cache/transfer_feats.pt")
os.environ.setdefault("NANO_POOLED", "/home/bsada1/babymedgemma/cache/transfer_pooled.pt")
os.environ.setdefault("NANO_GEMMA_TOK", "1")
os.environ.setdefault("NANO_MAXLEN", "20")
os.environ.setdefault("NANO_EVAL_SPLIT", "val")
os.environ.setdefault("NANO_EVAL_MAX", "2000")
os.environ.setdefault("NANO_EVAL_EVERY", "500")
os.environ.setdefault("NANO_PATIENCE", "12")

import importlib.util as _u
spec = _u.spec_from_file_location(
    "experiment_e", "/home/bsada1/babymedgemma/scripts/experiments/experiment_e.py")
ee = _u.module_from_spec(spec)
spec.loader.exec_module(ee)

_orig_train = ee.train_model
def _train_no_arch(*a, **kw):
    kw.pop("arch", None)
    return _orig_train(*a, **kw)
ee.train_model = _train_no_arch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--regime", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--steps", type=int, default=12000)
    ap.add_argument("--max-clusters", type=int, default=60)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    ee.run(a.steps, a.seed, a.regime, a.max_clusters, a.out,
           arch="gemma", use_ground=True)


if __name__ == "__main__":
    main()
