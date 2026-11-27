"""Fast, zero-thread-contention completion + merger for S6 and S3.

Must be invoked with OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1.
"""
from __future__ import annotations

import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import argparse
import json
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
from s3_nope_position_and_dose import eval_pos_stratified, forward_with_pos_shift
from s6_detection_8seed_and_gating import N_PER_SPLIT, SPLITS, PrepackedDetectSplit, eval_checkpoint_detect


def run_s6_fast_shard(shard_name, ckpt_specs):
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
    for tag, ck in ckpt_specs:
        ts = time.time()
        m = build_model(tok, ck, ground_dim=gdim)
        out[tag] = {sp: eval_checkpoint_detect(m, packs[sp]) for sp in SPLITS}
        print(f"[{shard_name}] {tag:18s} ({time.time()-ts:.1f}s) val_m={out[tag]['val']['aurocs']['flip_all49']['abs_margin']:.3f}", flush=True)
    save_json({"per_run": out}, os.path.join(OUT_ROOT, f"fast_{shard_name}.json"))


def merge_s6():
    per_run = {}
    for fn in ["fast_s6_a.json", "tail_s6_aug57.json", "fast_s6_b.json"]:
        p = os.path.join(OUT_ROOT, fn)
        per_run.update(json.load(open(p))["per_run"])
    agg = {}
    for reg, n_s in [("augmented", 8), ("canonical", 4), ("adversarial", 4)]:
        tags = [f"{reg}_s{s}" for s in range(n_s)]
        agg[reg] = {}
        for sp in SPLITS:
            sample_aurocs = per_run[tags[0]][sp]["aurocs"]
            agg[reg][sp] = {
                "acc_orig": summary_stats([per_run[t][sp]["acc_orig"] for t in tags]),
                "base_rates": {
                    tk: summary_stats([per_run[t][sp]["base_rates"][tk] for t in tags])
                    for tk in per_run[tags[0]][sp]["base_rates"]
                },
                "aurocs": {
                    tk: {
                        sk: summary_stats([per_run[t][sp]["aurocs"][tk][sk] for t in tags])
                        for sk in sample_aurocs[tk]
                    }
                    for tk in sample_aurocs
                },
                "selective_prediction_by_abs_margin": {
                    cov: {
                        mk: summary_stats([per_run[t][sp]["selective_prediction_by_abs_margin"][cov][mk] for t in tags])
                        for mk in ["acc", "error_rate", "flip_all49", "flip_ho25", "unrel_opp1", "unrel_multi8"]
                    }
                    for cov in per_run[tags[0]][sp]["selective_prediction_by_abs_margin"]
                },
            }
    save_json({"aggregate": agg, "released_v2_aug_s0": per_run["released_v2_aug_s0"], "per_run": per_run}, os.path.join(OUT_ROOT, "s6_detection_8seed_and_gating.json"))


def run_s3_shard(mode):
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

    if mode == "s3_dose_pos":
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
        causal_pos_results = {}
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
            causal_pos_results[gname] = {
                "any_flip_across_shifts_0_to_6": summary_stats([r["any_flip_across_shifts_0_to_6"] for r in per_seed]),
                "by_shift": {
                    f"dp_{dp}": {
                        "flip_vs_dp0": summary_stats([r[f"dp_{dp}"]["flip_vs_dp0"] for r in per_seed]),
                        "acc": summary_stats([r[f"dp_{dp}"]["acc"] for r in per_seed]),
                    }
                    for dp in pos_shifts
                },
            }

        dose_groups = {
            "k0_canonical": [os.path.join(BM_ROOT, f"results_transfer_grid/B/canonical_s{s}/model.pt") for s in range(4)],
            "k1": [os.path.join(BM_ROOT, f"results_readiness_2026-11-22/C_dose/k1_s{s}/model.pt") for s in range(4)],
            "k2": [os.path.join(BM_ROOT, f"results_readiness_2026-11-22/C_dose/k2_s{s}/model.pt") for s in range(4)],
            "k4": [os.path.join(BM_ROOT, f"results_readiness_2026-11-22/C_dose/k4_s{s}/model.pt") for s in range(4)],
            "k8": [os.path.join(BM_ROOT, f"results_readiness_2026-11-22/C_dose/k8_s{s}/model.pt") for s in range(4)],
            "k16": [os.path.join(BM_ROOT, f"results_readiness_2026-11-22/C_dose/k16_s{s}/model.pt") for s in range(4)],
            "k24_heldout": [os.path.join(BM_ROOT, f"results_transfer_heldout/B/augmented_s{s}/model.pt") for s in range(4)],
            "k48_full": [os.path.join(BM_ROOT, f"results_transfer_grid/B/augmented_s{s}/model.pt") for s in range(4)],
        }
        dose_results = {}
        for kname, ckpts in dose_groups.items():
            seeds_out = []
            for ck in ckpts:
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
            dose_results[kname] = {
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
            print(f"[fast_s3_dose] {kname} done", flush=True)
        save_json(
            {
                "dose_response": dose_results,
                "causal_position_shift": causal_pos_results,
                "template_delta_ans_pos_counts": {
                    str(k): int((delta_ap[~o_v2k] == k).sum() // 2000)
                    for k in sorted(set(delta_ap[~o_v2k].tolist()))
                },
            },
            os.path.join(OUT_ROOT, "fast_s3_dose_pos.json"),
        )
        return

    spec_map = {
        "s3_arch_ref": [("ref_d6w384", 6, 384, False, [os.path.join(BM_ROOT, f"results_transfer_grid/B/{{reg}}_s{s}/model.pt") for s in range(8)])],
        "s3_arch_sd": [
            ("shallow_d3w544", 3, 544, False, [os.path.join(BM_ROOT, f"results_readiness_2026-11-22/D_arch/shallow_d3w544/{{reg}}_s{s}/model.pt") for s in range(4)]),
            ("deep_d12w272", 12, 272, False, [os.path.join(BM_ROOT, f"results_readiness_2026-11-22/D_arch/deep_d12w272/{{reg}}_s{s}/model.pt") for s in range(4)]),
        ],
        "s3_arch_nope": [
            ("nope_d6w384", 6, 384, True, [os.path.join(BM_ROOT, f"results_readiness_2026-11-22/D_arch/nope_d6w384/{{reg}}_s{s}/model.pt") for s in range(4)]),
        ],
    }
    arch_results = {}
    for aname, depth, dim, nope, pat_list in spec_map[mode]:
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
            print(f"[{mode}] {aname} {reg} val_flip={arch_results[aname][reg]['summary']['val_flip_all49']['mean']*100:.1f}% dp0={arch_results[aname][reg]['pos_disagree_summary']['dp_0']['mean']*100:.1f}% dp4+={arch_results[aname][reg]['pos_disagree_summary']['dp_4plus']['mean']*100:.1f}%", flush=True)
    save_json({"architecture_variants": arch_results}, os.path.join(OUT_ROOT, f"fast_{mode}.json"))


def merge_s3():
    dp = json.load(open(os.path.join(OUT_ROOT, "fast_s3_dose_pos.json")))
    arch = {}
    for fn in ["fast_s3_arch_ref.json", "fast_s3_arch_sd.json", "fast_s3_arch_nope.json"]:
        arch.update(json.load(open(os.path.join(OUT_ROOT, fn)))["architecture_variants"])
    save_json(
        {
            "dose_response": dp["dose_response"],
            "architecture_variants": arch,
            "causal_position_shift": dp["causal_position_shift"],
            "template_delta_ans_pos_counts": dp["template_delta_ans_pos_counts"],
        },
        os.path.join(OUT_ROOT, "s3_nope_position_and_dose.json"),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True)
    a = ap.parse_args()
    if a.mode == "s6_a":
        specs = [("released_v2_aug_s0", os.path.join(BM_ROOT, "results_transfer/v2_aug_s0/model.pt"))]
        specs += [(f"augmented_s{s}", os.path.join(BM_ROOT, f"results_transfer_grid/B/augmented_s{s}/model.pt")) for s in range(5)]
        run_s6_fast_shard("s6_a", specs)
    elif a.mode == "s6_b":
        specs = [(f"canonical_s{s}", os.path.join(BM_ROOT, f"results_transfer_grid/B/canonical_s{s}/model.pt")) for s in range(4)]
        specs += [(f"adversarial_s{s}", os.path.join(BM_ROOT, f"results_transfer_grid/B/adversarial_s{s}/model.pt")) for s in range(4)]
        run_s6_fast_shard("s6_b", specs)
    elif a.mode == "merge_s6":
        merge_s6()
    elif a.mode.startswith("s3_"):
        run_s3_shard(a.mode)
    elif a.mode == "merge_s3":
        merge_s3()


if __name__ == "__main__":
    main()
