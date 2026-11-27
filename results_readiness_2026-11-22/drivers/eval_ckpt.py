"""Readiness-audit evaluator. Never writes into existing result directories.

Loads a checkpoint (model.pt or model.safetensors) and scores it on the transfer
index with configurable image-evidence manipulations:

  --ground-mode real|shuffle|zero   grounding token: as-is, permuted across the
                                    eval set's images, or zeroed
  --vision-mode real|shuffle|zero   256 patch tokens: as-is, permuted with the
                                    SAME permutation as the ground token, or zeroed

Reports, per split: originals-only accuracy, pooled margin AUROC, per-finding-mean
AUROC, measured text-only accuracy (all evidence zeroed), cluster flip rate over
all phrasings, and flip rate over the held-out phrasing half only.

    python eval_ckpt.py --ckpt X --out Y.json [--splits val ood_mimic ood_vindr]
"""
from __future__ import annotations

import argparse, json, os, sys

sys.path.insert(0, "/home/bsada1/babymedgemma/src")
os.environ.setdefault("NANO_INDEX", "/home/bsada1/babymedgemma/data/index_transfer.json")
os.environ.setdefault("NANO_FEATS", "/home/bsada1/babymedgemma/cache/transfer_feats.pt")
os.environ.setdefault("NANO_POOLED", "/home/bsada1/babymedgemma/cache/transfer_pooled.pt")
os.environ.setdefault("NANO_GEMMA_TOK", "1")
os.environ.setdefault("NANO_MAXLEN", "20")

import numpy as np
import torch
from torch.utils.data import DataLoader

from babygemma.data_index import build_index
from babygemma.dataset import Ex, NanoDataset, build_tokenizer, collate, \
    load_feature_cache, load_pooled_cache
from babygemma.gemma_model import BabyGemmaVLM
from babygemma import metrics as Mx


def auc(s, y):
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y, s)) if len(set(np.asarray(y).tolist())) > 1 else float("nan")


def load_ckpt(path):
    if path.endswith(".safetensors"):
        from safetensors.torch import load_file
        return load_file(path)
    return torch.load(path, map_location="cpu")


@torch.no_grad()
def run_eval(model, ds, ground_mode="real", vision_mode="real", perm_seed=0):
    model.eval()
    n = len(ds)
    perm = torch.randperm(n, generator=torch.Generator().manual_seed(perm_seed))
    marg, pred, ans, clu = [], [], [], []
    bs = 512
    for lo in range(0, n, bs):
        idxs = list(range(lo, min(lo + bs, n)))
        b = collate([ds[i] for i in idxs])
        v, g = b["vision"].cuda(), b["ground"].cuda()
        if vision_mode == "zero":
            v = torch.zeros_like(v)
        elif vision_mode == "shuffle":
            src = collate([ds[int(perm[i])] for i in idxs])
            v = src["vision"].cuda()
        if ground_mode == "zero":
            g = torch.zeros_like(g)
        elif ground_mode == "shuffle":
            src = collate([ds[int(perm[i])] for i in idxs])
            g = src["ground"].cuda()
        lg, _ = model(v, b["tokens"].cuda(), b["ans_pos"].cuda(), ground=g)
        marg.append((lg[:, 1] - lg[:, 0]).float().cpu().numpy())
        pred += lg.argmax(-1).cpu().tolist()
        ans += b["answer"].tolist()
        clu += b["cluster_id"].tolist()
    return np.concatenate(marg), np.array(pred), np.array(ans), clu


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--splits", nargs="+", default=["val"])
    ap.add_argument("--ground-mode", default="real", choices=["real", "shuffle", "zero"])
    ap.add_argument("--vision-mode", default="real", choices=["real", "shuffle", "zero"])
    ap.add_argument("--use-ground", action="store_true", default=True)
    ap.add_argument("--no-ground", dest="use_ground", action="store_false",
                    help="checkpoint was trained without the grounding token")
    ap.add_argument("--dim", type=int, default=384)
    ap.add_argument("--depth", type=int, default=6)
    ap.add_argument("--originals-only", action="store_true",
                    help="score only original phrasings (Table-1 style; faster)")
    ap.add_argument("--max-clusters", type=int, default=0,
                    help="subsample clusters with random.Random(0), matching "
                         "make_eval_clusters (grid used 2000)")
    ap.add_argument("--skip-textonly", action="store_true")
    ap.add_argument("--perm-seed", type=int, default=0)
    args = ap.parse_args()

    tok = build_tokenizer()
    idx = build_index()
    feats, pc = load_feature_cache(), load_pooled_cache()
    m = BabyGemmaVLM(vocab_size=len(tok), dim=args.dim, depth=args.depth,
                     max_len=tok.max_len, yes_id=tok.stoi["yes"], no_id=tok.stoi["no"],
                     use_ground=args.use_ground, ground_dim=pc["pooled"].shape[1]).cuda()
    missing, unexpected = m.load_state_dict(load_ckpt(args.ckpt), strict=False)
    missing = [k for k in missing if "rotary" not in k]
    assert not missing and not unexpected, (missing[:3], unexpected[:3])

    res = {"ckpt": args.ckpt, "ground_mode": args.ground_mode,
           "vision_mode": args.vision_mode, "use_ground": args.use_ground,
           "perm_seed": args.perm_seed}
    for sp in args.splits:
        rows = [r for r in idx if r["split"] == sp]
        if args.max_clusters and len(rows) > args.max_clusters:
            import random as _rnd
            rows = _rnd.Random(0).sample(rows, args.max_clusters)
        ex, q, om, heldout_mask = [], [], [], []
        for c, r in enumerate(rows):
            ex.append(Ex(r["image_path"], r["question"], r["answer"], "original", c))
            q.append(r["question"]); om.append(True); heldout_mask.append(False)
            if not args.originals_only:
                for p in r["paraphrases"]:
                    ex.append(Ex(r["image_path"], p["text"], r["answer"], p.get("phenomenon"), c))
                    q.append(r["question"]); om.append(False)
                    heldout_mask.append(p.get("para_split") == "heldout")
        q = np.array(q); om = np.array(om); hm = np.array(heldout_mask)
        ds = NanoDataset(ex, tok, feats, pooled=pc)
        marg, pred, ans, clu = run_eval(m, ds, args.ground_mode, args.vision_mode, args.perm_seed)
        pz = None
        if not args.skip_textonly:
            _, pz, _, _ = run_eval(m, ds, "zero", "zero")
        clu = np.array(clu)
        per = {}
        for f in sorted(set(q[om].tolist())):
            mk = om & (q == f)
            if mk.sum() >= 20:
                per[f] = {"n": int(mk.sum()), "acc": float((pred[mk] == ans[mk]).mean()),
                          "auc": auc(marg[mk], ans[mk])}
        r = {"n_originals": int(om.sum()),
             "acc_originals": float((pred[om] == ans[om]).mean()),
             "auc_pooled_originals": auc(marg[om], ans[om]),
             "auc_per_finding_mean": float(np.nanmean([v["auc"] for v in per.values()])) if per else float("nan"),
             "text_only_acc_originals": float((pz[om] == ans[om]).mean()) if pz is not None else None,
             "per_finding": per}
        if not args.originals_only:
            r["flip_all_phrasings"] = Mx.flip_rate(pred.tolist(), clu.tolist())
            keep = om | hm           # original + the 24 held-out phrasings
            r["flip_heldout_phrasings"] = Mx.flip_rate(pred[keep].tolist(), clu[keep].tolist())
            r["acc_all_phrasings"] = float((pred == ans).mean())
        res[sp] = r
        print(sp, {k: v for k, v in r.items() if k != "per_finding"}, flush=True)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    json.dump(res, open(args.out, "w"), indent=2)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
