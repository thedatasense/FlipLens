"""Parallel tail helper for GPUs 2, 4, 5, 7 to finish S6 and S3 Part B in ~15-18 min."""
from __future__ import annotations

import argparse
import os
import random
import time
import numpy as np

from common import (
    BM_ROOT,
    OUT_ROOT,
    PHENOMENA,
    NanoDataset,
    build_model,
    build_split_examples,
    cluster_and_pairwise_flip,
    forward_dataset,
    load_caches,
    safe_auc,
    save_json,
    summary_stats,
)
from s3_nope_position_and_dose import eval_pos_stratified
from s6_detection_8seed_and_gating import N_PER_SPLIT, SPLITS, PrepackedDetectSplit, eval_checkpoint_detect


def run_s6_subset(name, tags_ckpts):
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
    out = {}
    for tag, ck in tags_ckpts:
        ts = time.time()
        m = build_model(tok, ck, ground_dim=gdim)
        out[tag] = {sp: eval_checkpoint_detect(m, packs[sp]) for sp in SPLITS}
        print(f"[{name}] {tag} ({time.time()-ts:.1f}s) val_m={out[tag]['val']['aurocs']['flip_all49']['abs_margin']:.3f}", flush=True)
    save_json({"per_run": out}, os.path.join(OUT_ROOT, f"tail_{name}.json"))


def run_s3_arch():
    idx, tok, feats, pc = load_caches()
    gdim = pc["pooled"].shape[1]
    ex_v2k, _, o_v2k, ho_v2k, ph_v2k = build_split_examples(idx, "val", max_clusters=2000)
    ds_v2k = NanoDataset(ex_v2k, tok, feats, pooled=pc)
    ap_all = np.array([tok.encode(e.text)[1] for e in ex_v2k])
    orig_ap = {e.cluster_id: ap for e, ap, io in zip(ex_v2k, ap_all, o_v2k) if io}
    delta_ap = np.array([ap - orig_ap[e.cluster_id] for e, ap in zip(ex_v2k, ap_all)])

    ex_m, _, o_m, _, _ = build_split_examples(idx, "ood_mimic", max_clusters=0)
    ds_m = NanoDataset(ex_m, tok, feats, pooled=pc)
    ex_vd, _, o_vd, _, _ = build_split_examples(idx, "ood_vindr", max_clusters=600)
    ds_vd = NanoDataset(ex_vd, tok, feats, pooled=pc)

    arch_specs = [
        ("ref_d6w384", 6, 384, False, [os.path.join(BM_ROOT, f"results_transfer_grid/B/{{reg}}_s{s}/model.pt") for s in range(8)]),
        ("shallow_d3w544", 3, 544, False, [os.path.join(BM_ROOT, f"results_readiness_2026-11-22/D_arch/shallow_d3w544/{{reg}}_s{s}/model.pt") for s in range(4)]),
        ("deep_d12w272", 12, 272, False, [os.path.join(BM_ROOT, f"results_readiness_2026-11-22/D_arch/deep_d12w272/{{reg}}_s{s}/model.pt") for s in range(4)]),
        ("nope_d6w384", 6, 384, True, [os.path.join(BM_ROOT, f"results_readiness_2026-11-22/D_arch/nope_d6w384/{{reg}}_s{s}/model.pt") for s in range(4)]),
    ]
    arch_results = {}
    for aname, depth, dim, nope, pat_list in arch_specs:
        arch_results[aname] = {}
        for reg in ["augmented", "canonical", "adversarial"]:
            s_rows = []
            for pat in pat_list:
                ck = pat.format(reg=reg)
                m = build_model(tok, ck, dim=dim, depth=depth, nope=nope, ground_dim=gdim)
                mv, pv, av, cv = forward_dataset(m, ds_v2k)
                mm, pm, am, cm = forward_dataset(m, ds_m)
                md, pd, ad, cd = forward_dataset(m, ds_vd)
                s_rows.append({
                    "val_acc_orig": float((pv[o_v2k] == av[o_v2k]).mean()),
                    "val_auc_orig": safe_auc(mv[o_v2k], av[o_v2k]),
                    "val_flip_all49": cluster_and_pairwise_flip(pv, cv)[0],
                    "val_pw_flip_all49": cluster_and_pairwise_flip(pv, cv)[1],
                    "mimic_acc_orig": float((pm[o_m] == am[o_m]).mean()),
                    "mimic_flip_all49": cluster_and_pairwise_flip(pm, cm)[0],
                    "vindr_acc_orig": float((pd[o_vd] == ad[o_vd]).mean()),
                    "vindr_flip_all49": cluster_and_pairwise_flip(pd, cd)[0],
                    "pos_stratified": eval_pos_stratified(pv, cv, o_v2k, ho_v2k, ph_v2k, delta_ap),
                })
            arch_results[aname][reg] = {
                "summary": {
                    mk: summary_stats([r[mk] for r in s_rows])
                    for mk in ["val_acc_orig", "val_auc_orig", "val_flip_all49", "val_pw_flip_all49", "mimic_acc_orig", "mimic_flip_all49", "vindr_acc_orig", "vindr_flip_all49"]
                },
                "pos_disagree_summary": {
                    b: summary_stats([r["pos_stratified"]["by_abs_delta_ans_pos"][b]["disagree_all"] for r in s_rows])
                    for b in ["dp_0", "dp_1", "dp_2", "dp_3", "dp_4plus"]
                },
                "phen_disagree_summary": {
                    ph: summary_stats([r["pos_stratified"]["by_phenomenon"][ph]["disagree_all12"] for r in s_rows])
                    for ph in PHENOMENA
                },
            }
            print(f"[tail_s3_arch] {aname} {reg} val_flip={arch_results[aname][reg]['summary']['val_flip_all49']['mean']*100:.1f}% dp0={arch_results[aname][reg]['pos_disagree_summary']['dp_0']['mean']*100:.1f}% dp4+={arch_results[aname][reg]['pos_disagree_summary']['dp_4plus']['mean']*100:.1f}%", flush=True)
    save_json({"architecture_variants": arch_results}, os.path.join(OUT_ROOT, "tail_s3_arch.json"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True)
    a = ap.parse_args()
    if a.mode == "s6_aug57":
        run_s6_subset("s6_aug57", [(f"augmented_s{s}", os.path.join(BM_ROOT, f"results_transfer_grid/B/augmented_s{s}/model.pt")) for s in [5, 6, 7]])
    elif a.mode == "s6_can":
        run_s6_subset("s6_can", [(f"canonical_s{s}", os.path.join(BM_ROOT, f"results_transfer_grid/B/canonical_s{s}/model.pt")) for s in range(4)])
    elif a.mode == "s6_adv":
        run_s6_subset("s6_adv", [(f"adversarial_s{s}", os.path.join(BM_ROOT, f"results_transfer_grid/B/adversarial_s{s}/model.pt")) for s in range(4)])
    elif a.mode == "s3_arch":
        run_s3_arch()


if __name__ == "__main__":
    main()
