"""Shard B of S6 on GPU 7: evaluates augmented_s5..s7, canonical_s0..s3, adversarial_s0..s3
with identical PrepackedDetectSplit & eval_checkpoint_detect from s6_detection_8seed_and_gating.py,
saving to s6_shardB.json so S6 finishes twice as fast!"""
from __future__ import annotations

import os
import random
import time
from collections import defaultdict

from common import BM_ROOT, OUT_ROOT, build_model, load_caches, save_json
from s6_detection_8seed_and_gating import N_PER_SPLIT, SPLITS, PrepackedDetectSplit, eval_checkpoint_detect


def main():
    t0 = time.time()
    idx, tok, feats, pc = load_caches()
    gdim = pc["pooled"].shape[1]
    packs = {}
    for sp in SPLITS:
        rows = [
            r for r in idx
            if r["split"] == sp and r["image_path"] in feats["index"] and r["image_path"] in pc["index"]
        ]
        if len(rows) > N_PER_SPLIT[sp]:
            rows = random.Random(0).sample(rows, N_PER_SPLIT[sp])
        packs[sp] = PrepackedDetectSplit(rows, tok, feats, pc)
    print(f"[S6-B] prepacked in {time.time()-t0:.1f}s", flush=True)

    ckpts = []
    for s in [5, 6, 7]:
        ckpts.append((f"augmented_s{s}", os.path.join(BM_ROOT, f"results_transfer_grid/B/augmented_s{s}/model.pt")))
    for reg in ["canonical", "adversarial"]:
        for s in range(4):
            ckpts.append((f"{reg}_s{s}", os.path.join(BM_ROOT, f"results_transfer_grid/B/{reg}_s{s}/model.pt")))

    per_run = {}
    for tag, ck in ckpts:
        ts = time.time()
        m = build_model(tok, ck, ground_dim=gdim)
        per_run[tag] = {sp: eval_checkpoint_detect(m, packs[sp]) for sp in SPLITS}
        print(
            f"[S6-B] {tag:18s} ({time.time()-ts:.2f}s) "
            f"val_flip49_m={per_run[tag]['val']['aurocs']['flip_all49']['abs_margin']:.3f} "
            f"val_unrelOpp_m={per_run[tag]['val']['aurocs']['unrel_opp1']['abs_margin']:.3f} "
            f"val_unrelOpp_swap={per_run[tag]['val']['aurocs']['unrel_opp1']['image_swap_opp']:.3f}",
            flush=True,
        )
    save_json({"per_run": per_run}, os.path.join(OUT_ROOT, "s6_shardB.json"))


if __name__ == "__main__":
    main()
