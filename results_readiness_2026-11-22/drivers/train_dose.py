"""Block C: coverage dose-response with a GLOBAL nested template subset.

The committed NANO_PARA_SAMPLE path samples k paraphrases independently per
question (dataset.py:109-110), so even k=1 exposes all 24 train-half templates
across the corpus; it measures per-question multiplicity, not template coverage.
This driver instead fixes ONE subset of k templates for the whole corpus:

  - universe: the 24 train-half templates (per-phenomenon indices 0-5, in
    templates.py order; index positions 12*p + i for phenomenon block p)
  - nesting: round-robin over the four phenomena
    (lex0, syn0, scope0, spec0, lex1, syn1, ...), so k=4 is one per phenomenon,
    k=8 two per phenomenon, k=16 four, k=24 all (= the existing held-out runs)
  - the subset is identical for every seed; the canonical question is always in
    training (augmented regime) and does not count toward k
  - applied to TRAIN rows only; evaluation sees all phrasings

    python train_dose.py --k 4 --seed 0 --out <dir>
"""
from __future__ import annotations

import argparse, json, os, sys

sys.path.insert(0, "/home/bsada1/babymedgemma/src")
os.environ.setdefault("NANO_INDEX", "/home/bsada1/babymedgemma/data/index_transfer.json")
os.environ.setdefault("NANO_FEATS", "/home/bsada1/babymedgemma/cache/transfer_feats.pt")
os.environ.setdefault("NANO_POOLED", "/home/bsada1/babymedgemma/cache/transfer_pooled.pt")
os.environ.setdefault("NANO_GEMMA_TOK", "1")
os.environ.setdefault("NANO_MAXLEN", "20")
os.environ.setdefault("NANO_EVAL_SPLIT", "val")
os.environ.setdefault("NANO_EVAL_MAX", "2000")
os.environ.setdefault("NANO_EVAL_EVERY", "500")
os.environ.setdefault("NANO_PATIENCE", "12")

import torch
import babygemma.training as T
from babygemma.data_index import build_index as _orig_build_index


def nested_positions(k: int) -> list[int]:
    order = [12 * p + i for i in range(6) for p in range(4)]   # round-robin
    return order[:k]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--steps", type=int, default=12000)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    keep = set(nested_positions(args.k))
    example_templates = []

    def build_index_subset():
        idx = _orig_build_index()
        rows = []
        for r in idx:
            if r["split"] == "train":
                paras = [p for j, p in enumerate(r["paraphrases"]) if j in keep]
                if not example_templates:
                    example_templates.extend(f"{p['phenomenon']}:{p['text']}" for p in paras)
                r = dict(r, paraphrases=paras)
            rows.append(r)
        return rows

    T.build_index = build_index_subset

    art = T.train_model(regime="augmented", seed=args.seed, steps=args.steps,
                        lr=args.lr, use_ground=True)
    result = dict(art["result"])
    result.update({"dose_k": args.k, "subset_positions": sorted(keep),
                   "subset_templates_example": example_templates,
                   "lr": args.lr})
    os.makedirs(args.out, exist_ok=True)
    torch.save(art["model"].state_dict(), os.path.join(args.out, "model.pt"))
    json.dump(result, open(os.path.join(args.out, "result.json"), "w"), indent=2)
    print("[dose] saved", args.out)


if __name__ == "__main__":
    main()
