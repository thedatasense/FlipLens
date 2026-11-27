"""S3: Mechanistic resolution of NoPE + Dose-response phenomenon transfer + Causal RoPE
position-shift intervention.

Answers:
  1. Why does disabling RoPE (NoPE) cut canonical flip rate from 67.1% to 37.2% (~30 pp)?
     -> Stratify paraphrase disagreement by |delta ans_pos| across canonical RoPE vs NoPE,
        AND run a direct causal intervention on the exact canonical question ("is there {f}?")
        shifting only text RoPE position_ids by delta_p in {0, 1, 2, 3, 4, 6} with ZERO
        wording change!
  2. In the dose-response sweep (k in {0, 1, 2, 4, 8, 16, 24, 48}), k=1 trains ONLY on one
     lexical_substitution template ("is there evidence of {f}?"). Does k=1 reduce flips on
     UNSEEN phenomena (syntactic, scope, specificity) as well as unseen lexical templates,
     and does it transfer to MIMIC-CXR and VinDr-CXR?
"""
from __future__ import annotations

import os
import time
from collections import defaultdict
import numpy as np
import torch

from common import (
    BM_ROOT,
    OUT_ROOT,
    PHENOMENA,
    NanoDataset,
    build_model,
    build_split_examples,
    cluster_and_pairwise_flip,
    collate,
    forward_dataset,
    load_caches,
    orig_vs_subset_flip,
    safe_auc,
    save_json,
    summary_stats,
)


@torch.no_grad()
def forward_with_pos_shift(model, ds, delta_pos=0, batch_size=2048, device="cuda"):
    """Run forward pass on exact same tokens, shifting ONLY text token RoPE position_ids
    by +delta_pos (image prefix positions stay 0..n_img-1)."""
    n = len(ds)
    pred = []
    n_img = model.n_img
    for lo in range(0, n, batch_size):
        hi = min(lo + batch_size, n)
        ui = ds.img_idx[lo:hi]
        v = ds.uniq_vis[ui].float()
        g = ds.uniq_gnd[ui]
        toks = ds.tokens[lo:hi]
        ap = ds.ans_pos[lo:hi]
        B = hi - lo

        img = model.vproj(v)
        txt = model.gemma.get_input_embeddings()(toks)
        parts = [model.gproj(g).unsqueeze(1), img, txt] if model.use_ground else [img, txt]
        inp = torch.cat(parts, dim=1)
        seq_len = inp.shape[1]

        pos = torch.arange(seq_len, device=device).unsqueeze(0).expand(B, -1).clone()
        pos[:, n_img:] = pos[:, n_img:] + int(delta_pos)
        out = model.gemma(inputs_embeds=inp, position_ids=pos)
        h = out.last_hidden_state
        ans_idx = ap + n_img
        pooled = h[torch.arange(B, device=device), ans_idx]
        W = model.gemma.get_input_embeddings().weight
        lg = pooled @ W[[model.no_id, model.yes_id]].T
        pred.append(lg.argmax(-1).cpu().numpy())
    return np.concatenate(pred), ds.answers_np.copy()


def eval_pos_stratified(pred, clu, is_orig, is_heldout, phens, delta_ap):
    """Disagreement rate vs original phrasing stratified by |delta ans_pos| and phenomenon."""
    by_abs_dp = {}
    for bucket, cond in [
        ("dp_0", np.abs(delta_ap) == 0),
        ("dp_1", np.abs(delta_ap) == 1),
        ("dp_2", np.abs(delta_ap) == 2),
        ("dp_3", np.abs(delta_ap) == 3),
        ("dp_4plus", np.abs(delta_ap) >= 4),
    ]:
        _, pw = orig_vs_subset_flip(pred, clu, is_orig, (~is_orig) & cond)
        _, pw_ho = orig_vs_subset_flip(pred, clu, is_orig, is_heldout & cond)
        by_abs_dp[bucket] = {
            "n_examples": int(((~is_orig) & cond).sum()),
            "disagree_all": pw,
            "disagree_heldout": pw_ho,
        }
    by_phen = {}
    for ph in PHENOMENA:
        mk_ho = is_orig | ((phens == ph) & is_heldout)
        cho, _ = cluster_and_pairwise_flip(pred[mk_ho], clu[mk_ho])
        _, d_ho = orig_vs_subset_flip(pred, clu, is_orig, (phens == ph) & is_heldout)
        _, d_all = orig_vs_subset_flip(pred, clu, is_orig, phens == ph)
        by_phen[ph] = {"cluster_flip_heldout6": cho, "disagree_heldout6": d_ho, "disagree_all12": d_all}
    return {"by_abs_delta_ans_pos": by_abs_dp, "by_phenomenon": by_phen}


def main():
    t0 = time.time()
    idx, tok, feats, pc = load_caches()
    gdim = pc["pooled"].shape[1]
    print(f"[S3] caches ready in {time.time() - t0:.1f}s", flush=True)

    ex_v2k, q_v2k, o_v2k, ho_v2k, ph_v2k = build_split_examples(idx, "val", max_clusters=2000)
    ds_v2k = NanoDataset(ex_v2k, tok, feats, pooled=pc)

    # Compute exact delta ans_pos for each example relative to its cluster's original question
    ap_all = np.array([tok.encode(e.text)[1] for e in ex_v2k])
    orig_ap_by_c = {}
    for e, ap, io in zip(ex_v2k, ap_all, o_v2k):
        if io:
            orig_ap_by_c[e.cluster_id] = ap
    delta_ap = np.array([ap - orig_ap_by_c[e.cluster_id] for e, ap in zip(ex_v2k, ap_all)])

    # Originals-only dataset on val_2k for pure causal RoPE position-shift experiment
    ex_orig2k = [e for e, io in zip(ex_v2k, o_v2k) if io]
    ds_orig2k = NanoDataset(ex_orig2k, tok, feats, pooled=pc)

    ex_m, _, o_m, ho_m, ph_m = build_split_examples(idx, "ood_mimic", max_clusters=0)
    ds_m = NanoDataset(ex_m, tok, feats, pooled=pc)
    ex_vd, _, o_vd, ho_vd, ph_vd = build_split_examples(idx, "ood_vindr", max_clusters=600)
    ds_vd = NanoDataset(ex_vd, tok, feats, pooled=pc)

    # --- Part C FIRST (fast, ~15s total!): Pure Causal RoPE Position-Shift Intervention ---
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
                s_res[f"dp_{dp}"] = {
                    "flip_vs_dp0": float((p_dp != p0).mean()),
                    "acc": float((p_dp == a0).mean()),
                }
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
        print(
            f"[S3 causal-pos] {gname:16s} any_flip_0..6={causal_pos_results[gname]['any_flip_across_shifts_0_to_6']['mean']*100:.1f}% "
            f"dp2_flip={causal_pos_results[gname]['by_shift']['dp_2']['flip_vs_dp0']['mean']*100:.1f}% "
            f"dp4_flip={causal_pos_results[gname]['by_shift']['dp_4']['flip_vs_dp0']['mean']*100:.1f}%",
            flush=True,
        )

    # --- Part A: Dose-response k in {0, 1, 2, 4, 8, 16, 24, 48} (4 seeds s0..s3) ---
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
        print(
            f"[S3 dose] {kname:14s} val_ho={dose_results[kname]['summary']['val_2k']['cluster_flip_heldout25']['mean']*100:.1f}% "
            f"mimic_ho={dose_results[kname]['summary']['ood_mimic']['cluster_flip_heldout25']['mean']*100:.1f}% "
            f"vindr_ho={dose_results[kname]['summary']['ood_vindr_2k']['cluster_flip_heldout25']['mean']*100:.1f}%",
            flush=True,
        )

    # --- Part B: Decoder architecture variants across val + OOD + position stratification ---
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
                    for mk in [
                        "val_acc_orig",
                        "val_auc_orig",
                        "val_flip_all49",
                        "val_pw_flip_all49",
                        "mimic_acc_orig",
                        "mimic_flip_all49",
                        "vindr_acc_orig",
                        "vindr_flip_all49",
                    ]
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
            print(
                f"[S3 arch] {aname:15s} {reg:11s} val_flip={arch_results[aname][reg]['summary']['val_flip_all49']['mean']*100:.1f}% "
                f"dp0={arch_results[aname][reg]['pos_disagree_summary']['dp_0']['mean']*100:.1f}% "
                f"dp4+={arch_results[aname][reg]['pos_disagree_summary']['dp_4plus']['mean']*100:.1f}%",
                flush=True,
            )

    save_json(
        {
            "dose_response": dose_results,
            "architecture_variants": arch_results,
            "causal_position_shift": causal_pos_results,
            "template_delta_ans_pos_counts": {
                str(k): int((delta_ap[~o_v2k] == k).sum() // 2000)
                for k in sorted(set(delta_ap[~o_v2k].tolist()))
            },
        },
        os.path.join(OUT_ROOT, "s3_nope_position_and_dose.json"),
    )


if __name__ == "__main__":
    main()
