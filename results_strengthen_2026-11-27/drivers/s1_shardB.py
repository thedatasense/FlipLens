"""Shard B of S1 on newly freed GPU 5: evaluates canonical_s5..s7 and adversarial_s0..s7
grid checkpoints across val_full_orig, val_2k, ood_mimic, ood_vindr_full_orig, ood_vindr_2k."""
from __future__ import annotations

import os
import time

from common import BM_ROOT, OUT_ROOT, NanoDataset, build_model, build_split_examples, forward_dataset, load_caches, save_json
from s1_ood_transfer_grid import score_clusters, score_originals


def main():
    t0 = time.time()
    idx, tok, feats, pc = load_caches()
    gdim = pc["pooled"].shape[1]

    ex_vf, q_vf, _, _, _ = build_split_examples(idx, "val", originals_only=True)
    ds_vf = NanoDataset(ex_vf, tok, feats, pooled=pc)
    ex_v2k, q_v2k, o_v2k, ho_v2k, ph_v2k = build_split_examples(idx, "val", max_clusters=2000)
    ds_v2k = NanoDataset(ex_v2k, tok, feats, pooled=pc)
    ex_m, q_m, o_m, ho_m, ph_m = build_split_examples(idx, "ood_mimic", max_clusters=0)
    ds_m = NanoDataset(ex_m, tok, feats, pooled=pc)
    ex_vdf, q_vdf, _, _, _ = build_split_examples(idx, "ood_vindr", originals_only=True)
    ds_vdf = NanoDataset(ex_vdf, tok, feats, pooled=pc)
    ex_vd2k, q_vd2k, o_vd2k, ho_vd2k, ph_vd2k = build_split_examples(idx, "ood_vindr", max_clusters=2000)
    ds_vd2k = NanoDataset(ex_vd2k, tok, feats, pooled=pc)
    print(f"[S1-B] caches ready in {time.time()-t0:.1f}s", flush=True)

    ckpts = [(f"canonical_s{s}", os.path.join(BM_ROOT, f"results_transfer_grid/B/canonical_s{s}/model.pt")) for s in [5, 6, 7]]
    ckpts += [(f"adversarial_s{s}", os.path.join(BM_ROOT, f"results_transfer_grid/B/adversarial_s{s}/model.pt")) for s in range(8)]

    per_run = {}
    for tag, ck in ckpts:
        ts = time.time()
        m = build_model(tok, ck, ground_dim=gdim)
        mvf, pvf, avf, _ = forward_dataset(m, ds_vf)
        _, pzvf, _, _ = forward_dataset(m, ds_vf, zero_vision=True)
        mv2k, pv2k, av2k, cv2k = forward_dataset(m, ds_v2k)
        _, pzv2k, _, _ = forward_dataset(m, ds_v2k, zero_vision=True)
        mm, pm, am, cm = forward_dataset(m, ds_m)
        _, pzm, _, _ = forward_dataset(m, ds_m, zero_vision=True)
        mvdf, pvdf, avdf, _ = forward_dataset(m, ds_vdf)
        _, pzvdf, _, _ = forward_dataset(m, ds_vdf, zero_vision=True)
        mvd2k, pvd2k, avd2k, cvd2k = forward_dataset(m, ds_vd2k)
        _, pzvd2k, _, _ = forward_dataset(m, ds_vd2k, zero_vision=True)

        per_run[tag] = {
            "val_full_orig": score_originals(mvf, pvf, avf, pzvf, q_vf),
            "val_2k": score_clusters(mv2k, pv2k, av2k, pzv2k, cv2k, q_v2k, o_v2k, ho_v2k, ph_v2k, do_sweep=True),
            "ood_mimic": score_clusters(mm, pm, am, pzm, cm, q_m, o_m, ho_m, ph_m),
            "ood_vindr_full_orig": score_originals(mvdf, pvdf, avdf, pzvdf, q_vdf),
            "ood_vindr_2k": score_clusters(mvd2k, pvd2k, avd2k, pzvd2k, cvd2k, q_vd2k, o_vd2k, ho_vd2k, ph_vd2k),
        }
        print(
            f"[S1-B] {tag:18s} ({time.time()-ts:.1f}s) "
            f"val_acc={per_run[tag]['val_full_orig']['acc']:.3f} "
            f"val_flip={per_run[tag]['val_2k']['cluster_flip_all49']*100:.1f}% "
            f"mimic_flip={per_run[tag]['ood_mimic']['cluster_flip_all49']*100:.1f}% "
            f"vindr_flip={per_run[tag]['ood_vindr_2k']['cluster_flip_all49']*100:.1f}%",
            flush=True,
        )
    save_json({"per_run": per_run}, os.path.join(OUT_ROOT, "s1_shardB.json"))


if __name__ == "__main__":
    main()
