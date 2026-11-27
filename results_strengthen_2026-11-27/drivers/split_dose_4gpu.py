"""Split dose k groups across idle GPUs 1, 2, 6, 7 so S3 finishes in ~6 min."""
from __future__ import annotations

import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import argparse
import json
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
from s3_nope_position_and_dose import eval_pos_stratified, forward_with_pos_shift

DOSE_GROUPS = {
    "k0_canonical": [os.path.join(BM_ROOT, f"results_transfer_grid/B/canonical_s{s}/model.pt") for s in range(4)],
    "k1": [os.path.join(BM_ROOT, f"results_readiness_2026-11-22/C_dose/k1_s{s}/model.pt") for s in range(4)],
    "k2": [os.path.join(BM_ROOT, f"results_readiness_2026-11-22/C_dose/k2_s{s}/model.pt") for s in range(4)],
    "k4": [os.path.join(BM_ROOT, f"results_readiness_2026-11-22/C_dose/k4_s{s}/model.pt") for s in range(4)],
    "k8": [os.path.join(BM_ROOT, f"results_readiness_2026-11-22/C_dose/k8_s{s}/model.pt") for s in range(4)],
    "k16": [os.path.join(BM_ROOT, f"results_readiness_2026-11-22/C_dose/k16_s{s}/model.pt") for s in range(4)],
    "k24_heldout": [os.path.join(BM_ROOT, f"results_transfer_heldout/B/augmented_s{s}/model.pt") for s in range(4)],
    "k48_full": [os.path.join(BM_ROOT, f"results_transfer_grid/B/augmented_s{s}/model.pt") for s in range(4)],
}


def run_dose_keys(tag, keys, include_pos=False):
    idx, tok, feats, pc = load_caches()
    gdim = pc["pooled"].shape[1]
    ex_v2k, _, o_v2k, ho_v2k, ph_v2k = build_split_examples(idx, "val", max_clusters=2000)
    ds_v2k = NanoDataset(ex_v2k, tok, feats, pooled=pc)
    ap_all = np.array([tok.encode(e.text)[1] for e in ex_v2k])
    orig_ap = {e.cluster_id: ap for e, ap, io in zip(ex_v2k, ap_all, o_v2k) if io}
    delta_ap = np.array([ap - orig_ap[e.cluster_id] for e, ap in zip(ex_v2k, ap_all)])

    ex_m, _, o_m, ho_m, ph_m = build_split_examples(idx, "ood_mimic", max_clusters=0)
    ds_m = NanoDataset(ex_m, tok, feats, pooled=pc)
    ex_vd, _, o_vd, ho_vd, ph_vd = build_split_examples(idx, "ood_vindr", max_clusters=600)
    ds_vd = NanoDataset(ex_vd, tok, feats, pooled=pc)

    out = {"dose_response": {}}
    if include_pos:
        ex_orig2k = [e for e, io in zip(ex_v2k, o_v2k) if io]
        ds_orig2k = NanoDataset(ex_orig2k, tok, feats, pooled=pc)
        pos_shifts = [0, 1, 2, 3, 4, 6]
        pos_groups = [
            ("canonical_rope", 6, 384, False, [os.path.join(BM_ROOT, f"results_transfer_grid/B/canonical_s{s}/model.pt") for s in range(8)]),
            ("augmented_rope", 6, 384, False, [os.path.join(BM_ROOT, f"results_transfer_grid/B/augmented_s{s}/model.pt") for s in range(8)]),
            ("dose_k1_rope", 6, 384, False, [os.path.join(BM_ROOT, f"results_readiness_2026-11-22/C_dose/k1_s{s}/model.pt") for s in range(4)]),
            ("dose_k4_rope", 6, 384, False, [os.path.join(BM_ROOT, f"results_readiness_2026-11-22/C_dose/k4_s{s}/model.pt") for s in range(4)]),
            ("canonical_nope", 6, 384, True, [os.path.join(BM_ROOT, f"results_readiness_2026-11-22/D_arch/nope_d6w384/canonical_s{s}/model.pt") for s in range(4)]),
        ]
        cpos = {}
        for gname, depth, dim, nope, ckpts in pos_groups:
            per_seed = []
            for ck in ckpts:
                m = build_model(tok, ck, dim=dim, depth=depth, nope=nope, ground_dim=gdim)
                p0, a0 = forward_with_pos_shift(m, ds_orig2k, delta_pos=0)
                s_res = {}
                all_shift_preds = [p0]
                for dp in pos_shifts:
                    p_dp, _ = forward_with_pos_shift(m, ds_orig2k, delta_pos=dp)
                    if dp > 0:
                        all_shift_preds.append(p_dp)
                    s_res[f"dp_{dp}"] = {"flip_vs_dp0": float((p_dp != p0).mean()), "acc": float((p_dp == a0).mean())}
                mat = np.stack(all_shift_preds, axis=0)
                s_res["any_flip_across_shifts_0_to_6"] = float(((mat.max(0) - mat.min(0)) > 0).mean())
                per_seed.append(s_res)
            cpos[gname] = {
                "any_flip_across_shifts_0_to_6": summary_stats([r["any_flip_across_shifts_0_to_6"] for r in per_seed]),
                "by_shift": {
                    f"dp_{dp}": {
                        "flip_vs_dp0": summary_stats([r[f"dp_{dp}"]["flip_vs_dp0"] for r in per_seed]),
                        "acc": summary_stats([r[f"dp_{dp}"]["acc"] for r in per_seed]),
                    }
                    for dp in pos_shifts
                },
            }
        out["causal_position_shift"] = cpos
        out["template_delta_ans_pos_counts"] = {
            str(k): int((delta_ap[~o_v2k] == k).sum() // 2000)
            for k in sorted(set(delta_ap[~o_v2k].tolist()))
        }

    for kname in keys:
        seeds_out = []
        for ck in DOSE_GROUPS[kname]:
            m = build_model(tok, ck, ground_dim=gdim)
            row = {}
            for sp_name, ds, io, iho, iph in [
                ("val_2k", ds_v2k, o_v2k, ho_v2k, ph_v2k),
                ("ood_mimic", ds_m, o_m, ho_m, ph_m),
                ("ood_vindr_2k", ds_vd, o_vd, ho_vd, ph_vd),
            ]:
                marg, pred, ans, clu = forward_dataset(m, ds)
                c_all, pw_all = cluster_and_pairwise_flip(pred, clu)
                keep_ho = io | iho
                c_ho, pw_ho = cluster_and_pairwise_flip(pred[keep_ho], clu[keep_ho])
                phen_ho = {}
                for ph in PHENOMENA:
                    mk = io | ((iph == ph) & iho)
                    cf, _ = cluster_and_pairwise_flip(pred[mk], clu[mk])
                    phen_ho[ph] = cf
                row[sp_name] = {
                    "acc_orig": float((pred[io] == ans[io]).mean()),
                    "auc_orig": safe_auc(marg[io], ans[io]),
                    "cluster_flip_all49": c_all,
                    "pairwise_flip_all49": pw_all,
                    "cluster_flip_heldout25": c_ho,
                    "pairwise_flip_heldout25": pw_ho,
                    "per_phenomenon_heldout": phen_ho,
                }
                if sp_name == "val_2k":
                    row["val_pos_stratified"] = eval_pos_stratified(pred, clu, o_v2k, ho_v2k, ph_v2k, delta_ap)
            seeds_out.append(row)
        out["dose_response"][kname] = {
            "per_seed": seeds_out,
            "summary": {
                sp: {
                    mk: summary_stats([r[sp][mk] for r in seeds_out])
                    for mk in ["acc_orig", "auc_orig", "cluster_flip_all49", "cluster_flip_heldout25", "pairwise_flip_heldout25"]
                }
                | {
                    "per_phenomenon_heldout": {
                        ph: summary_stats([r[sp]["per_phenomenon_heldout"][ph] for r in seeds_out])
                        for ph in PHENOMENA
                    }
                }
                for sp in ["val_2k", "ood_mimic", "ood_vindr_2k"]
            },
        }
        print(f"[{tag}] {kname} done", flush=True)
    save_json(out, os.path.join(OUT_ROOT, f"dose_part_{tag}.json"))


def merge_all():
    dose = {}
    cpos = None
    counts = None
    for t in ["p1", "p2", "p3", "p4"]:
        d = json.load(open(os.path.join(OUT_ROOT, f"dose_part_{t}.json")))
        dose.update(d["dose_response"])
        if "causal_position_shift" in d:
            cpos = d["causal_position_shift"]
            counts = d["template_delta_ans_pos_counts"]
    arch = {}
    for fn in ["fast_s3_arch_ref.json", "fast_s3_arch_sd.json", "fast_s3_arch_nope.json"]:
        arch.update(json.load(open(os.path.join(OUT_ROOT, fn)))["architecture_variants"])
    save_json(
        {
            "dose_response": dose,
            "architecture_variants": arch,
            "causal_position_shift": cpos,
            "template_delta_ans_pos_counts": counts,
        },
        os.path.join(OUT_ROOT, "s3_nope_position_and_dose.json"),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", required=True)
    a = ap.parse_args()
    if a.part == "p1":
        run_dose_keys("p1", ["k0_canonical", "k1"], include_pos=True)
    elif a.part == "p2":
        run_dose_keys("p2", ["k2", "k4"])
    elif a.part == "p3":
        run_dose_keys("p3", ["k8", "k16"])
    elif a.part == "p4":
        run_dose_keys("p4", ["k24_heldout", "k48_full"])
    elif a.part == "merge":
        merge_all()


if __name__ == "__main__":
    main()
