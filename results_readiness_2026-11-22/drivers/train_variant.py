"""Train a probe variant for the readiness audit (blocks A, C, D).

Identical to scripts/train/train.py except:
  --nope        disables rotary position embeddings (cos=1, sin=0), the
                position-encoding control of block D
  --blind       zeroes patch tokens AND grounding token at train and eval time
                (block A's blind-by-construction variant), via a dataset wrapper
Everything else (index, caches, tokenizer, early stopping) is the committed
pipeline, untouched.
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
from babygemma.gemma_model import BabyGemmaVLM


class _IdRot(torch.nn.Module):
    """Identity rotary embedding: cos=1, sin=0 disables RoPE."""
    def __init__(self, base):
        super().__init__()
        self.base = base
    def forward(self, x, position_ids):
        cos, sin = self.base(x, position_ids)
        return torch.ones_like(cos), torch.zeros_like(sin)


class NoPEVLM(BabyGemmaVLM):
    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.gemma.rotary_emb = _IdRot(self.gemma.rotary_emb)
        if hasattr(self.gemma, "rotary_emb_local"):
            self.gemma.rotary_emb_local = _IdRot(self.gemma.rotary_emb_local)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--regime", default="augmented")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=12000)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--depth", type=int, default=6)
    ap.add_argument("--dim", type=int, default=384)
    ap.add_argument("--grounding-token", action="store_true")
    ap.add_argument("--nope", action="store_true")
    ap.add_argument("--blind", action="store_true")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    if args.nope:
        T.BabyGemmaVLM = NoPEVLM

    if args.blind:
        # zero all visual evidence at train and eval time: dataset-level, so both
        # the training loop and the final eval see a blind model by construction
        from babygemma.dataset import NanoDataset
        _orig_getitem = NanoDataset.__getitem__
        def _blind_getitem(self, i):
            item = _orig_getitem(self, i)
            item["vision"] = torch.zeros_like(item["vision"])
            item["ground"] = torch.zeros_like(item["ground"])
            return item
        NanoDataset.__getitem__ = _blind_getitem

    art = T.train_model(regime=args.regime, seed=args.seed, steps=args.steps,
                        lr=args.lr, depth=args.depth, dim=args.dim,
                        use_ground=args.grounding_token)
    result = dict(art["result"])
    result.update({"dim": args.dim, "nope": args.nope, "blind": args.blind,
                   "lr": args.lr})
    os.makedirs(args.out, exist_ok=True)
    torch.save(art["model"].state_dict(), os.path.join(args.out, "model.pt"))
    json.dump(result, open(os.path.join(args.out, "result.json"), "w"), indent=2)
    print("[variant] saved", args.out)


if __name__ == "__main__":
    main()
