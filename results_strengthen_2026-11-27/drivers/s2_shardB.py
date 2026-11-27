"""Shard B of S2 on newly freed GPU 4: evaluates canonical_s4..s7 and adversarial_s0..s7
held-out checkpoints across val, ood_mimic, and ood_vindr."""
from __future__ import annotations

import os
import time

from common import BM_ROOT, OUT_ROOT, NanoDataset, build_model, build_split_examples, forward_dataset, load_caches, save_json
from s2_ood_transfer_heldout import ckpt_for, score_split


def main():
    t0 = time.time()
    idx, tok, feats, pc = load_caches()
    gdim = pc["pooled"].shape[1]
    splits = {}
    for sp, mc in [("val", 2000), ("ood_mimic", 0), ("ood_vindr", 2000)]:
        ex, q, o, ho, ph = build_split_examples(idx, sp, max_clusters=mc)
        splits[sp] = (NanoDataset(ex, tok, feats, pooled=pc), o, ho, ph)
    print(f"[S2-B] caches ready in {time.time()-t0:.1f}s", flush=True)

    jobs = [("canonical", s) for s in [4, 5, 6, 7]] + [("adversarial", s) for s in range(8)]
    per_run = {}
    for reg, s in jobs:
        tag = f"{reg}_s{s}"
        ts = time.time()
        m = build_model(tok, ckpt_for(reg, s), ground_dim=gdim)
        per_run[tag] = {}
        for sp, (ds, o, ho, ph) in splits.items():
            marg, pred, ans, clu = forward_dataset(m, ds)
            _, pz, _, _ = forward_dataset(m, ds, zero_vision=True)
            per_run[tag][sp] = score_split(marg, pred, ans, pz, clu, o, ho, ph)
        print(
            f"[S2-B] {tag:16s} ({time.time()-ts:.1f}s) "
            f"val_unseen={per_run[tag]['val']['cluster_flip_heldout25']*100:.1f}% "
            f"mimic_unseen={per_run[tag]['ood_mimic']['cluster_flip_heldout25']*100:.1f}% "
            f"vindr_unseen={per_run[tag]['ood_vindr']['cluster_flip_heldout25']*100:.1f}%",
            flush=True,
        )
    save_json({"per_run": per_run}, os.path.join(OUT_ROOT, "s2_shardB.json"))


if __name__ == "__main__":
    main()
