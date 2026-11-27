"""S1: 8-seed cross-hospital transfer & regime matrix on full-bank grid checkpoints
(augmented, canonical, adversarial x seeds 0..7 + released v2_aug_s0).

Evaluates:
  - val_full_orig (n=15,112 originals): Table 1 8-seed parity (acc, pooled AUROC,
    per-finding mean AUROC, text-only floor)
  - val_2k (2,000 clusters x 49 phrasings): Table 2 ID parity + pairwise flip +
    per-phenomenon flip + dispersion ratio + 17-offset threshold sweep
  - ood_mimic (450 clusters x 49 phrasings): Table 1 OOD + cross-hospital regime transfer
  - ood_vindr (5,478 originals + 2,000 clusters x 49 phrasings): Table 1 OOD + VinDr
    ex-pleural-thickening sensitivity check + cross-hospital regime transfer
"""
from __future__ import annotations

import os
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
    dispersion_ratio,
    forward_dataset,
    load_caches,
    mwu_cliff,
    orig_vs_subset_flip,
    safe_auc,
    save_json,
    summary_stats,
)


def score_originals(marg, pred, ans, pz, questions):
    per = {}
    for f in sorted(set(questions.tolist())):
        mk = questions == f
        if mk.sum() >= 20:
            per[f] = {
                "n": int(mk.sum()),
                "acc": float((pred[mk] == ans[mk]).mean()),
                "auc": safe_auc(marg[mk], ans[mk]),
            }
    non_pt = [v["auc"] for k, v in per.items() if "pleural thickening" not in k]
    mk_non_pt = np.array(["pleural thickening" not in q for q in questions])
    return {
        "n_originals": int(len(ans)),
        "acc": float((pred == ans).mean()),
        "auc_pooled": safe_auc(marg, ans),
        "auc_per_finding_mean": float(np.nanmean([v["auc"] for v in per.values()])) if per else float("nan"),
        "auc_per_finding_ex_pt": float(np.nanmean(non_pt)) if non_pt else float("nan"),
        "acc_ex_pt": float((pred[mk_non_pt] == ans[mk_non_pt]).mean()) if mk_non_pt.any() else float("nan"),
        "auc_pooled_ex_pt": safe_auc(marg[mk_non_pt], ans[mk_non_pt]) if mk_non_pt.any() else float("nan"),
        "text_only_acc": float((pz == ans).mean()),
        "per_finding": per,
    }


def score_clusters(marg, pred, ans, pz, clu, questions, is_orig, is_heldout, phens, do_sweep=False):
    orig_stats = score_originals(marg[is_orig], pred[is_orig], ans[is_orig], pz[is_orig], questions[is_orig])
    c_all, pw_all = cluster_and_pairwise_flip(pred, clu)
    keep_ho = is_orig | is_heldout
    c_ho, pw_ho = cluster_and_pairwise_flip(pred[keep_ho], clu[keep_ho])
    keep_seen = is_orig | (~is_heldout)
    c_seen, pw_seen = cluster_and_pairwise_flip(pred[keep_seen], clu[keep_seen])
    per_phen = {}
    for ph in PHENOMENA:
        mk_all = is_orig | (phens == ph)
        ca, pwa = cluster_and_pairwise_flip(pred[mk_all], clu[mk_all])
        _, orig_pw = orig_vs_subset_flip(pred, clu, is_orig, phens == ph)
        mk_ho = is_orig | ((phens == ph) & is_heldout)
        cho, pwho = cluster_and_pairwise_flip(pred[mk_ho], clu[mk_ho])
        per_phen[ph] = {
            "cluster_flip_all12": ca,
            "pairwise_flip_all12": pwa,
            "orig_disagree_rate_all12": orig_pw,
            "cluster_flip_heldout6": cho,
            "pairwise_flip_heldout6": pwho,
        }
    out = {
        **orig_stats,
        "acc_all_phrasings": float((pred == ans).mean()),
        "text_only_acc_all_phrasings": float((pz == ans).mean()),
        "cluster_flip_all49": c_all,
        "pairwise_flip_all49": pw_all,
        "cluster_flip_heldout25": c_ho,
        "pairwise_flip_heldout25": pw_ho,
        "cluster_flip_seen25": c_seen,
        "pairwise_flip_seen25": pw_seen,
        "dispersion_ratio": dispersion_ratio(marg, clu),
        "per_phenomenon": per_phen,
    }
    if do_sweep:
        offsets = np.linspace(-2.0, 2.0, 17)
        sd = float(marg.std()) + 1e-8
        curve = []
        for o in offsets:
            p_off = ((marg + o * sd) > 0).astype(int)
            cf, _ = cluster_and_pairwise_flip(p_off, clu)
            curve.append(cf)
        out["threshold_sweep_offsets_sd"] = offsets.tolist()
        out["threshold_sweep_cluster_flip"] = curve
    return out


def main():
    t0 = time.time()
    idx, tok, feats, pc = load_caches()
    gdim = pc["pooled"].shape[1]
    print(f"[S1] caches ready in {time.time() - t0:.1f}s", flush=True)

    # Build datasets once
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

    regimes = ["augmented", "canonical", "adversarial"]
    per_run = {}

    # Also evaluate released v2_aug_s0
    ckpts = [("released_v2_aug_s0", os.path.join(BM_ROOT, "results_transfer/v2_aug_s0/model.pt"))]
    for reg in regimes:
        for s in range(8):
            ckpts.append((f"{reg}_s{s}", os.path.join(BM_ROOT, f"results_transfer_grid/B/{reg}_s{s}/model.pt")))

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
            f"[S1] {tag:18s} ({time.time()-ts:.1f}s) "
            f"val_acc={per_run[tag]['val_full_orig']['acc']:.3f} "
            f"val_flip={per_run[tag]['val_2k']['cluster_flip_all49']*100:.1f}% "
            f"mimic_flip={per_run[tag]['ood_mimic']['cluster_flip_all49']*100:.1f}% "
            f"vindr_flip={per_run[tag]['ood_vindr_2k']['cluster_flip_all49']*100:.1f}%",
            flush=True,
        )

    # Aggregate 8-seed summaries by regime
    agg = {}
    for reg in regimes:
        tags = [f"{reg}_s{s}" for s in range(8)]
        agg[reg] = {}
        for split_key in ["val_full_orig", "ood_vindr_full_orig"]:
            agg[reg][split_key] = {
                k: summary_stats([per_run[t][split_key][k] for t in tags])
                for k in ["acc", "auc_pooled", "auc_per_finding_mean", "auc_per_finding_ex_pt", "acc_ex_pt", "auc_pooled_ex_pt", "text_only_acc"]
            }
        for split_key in ["val_2k", "ood_mimic", "ood_vindr_2k"]:
            agg[reg][split_key] = {
                k: summary_stats([per_run[t][split_key][k] for t in tags])
                for k in [
                    "acc",
                    "auc_pooled",
                    "auc_per_finding_mean",
                    "text_only_acc",
                    "acc_all_phrasings",
                    "cluster_flip_all49",
                    "pairwise_flip_all49",
                    "cluster_flip_heldout25",
                    "pairwise_flip_heldout25",
                    "dispersion_ratio",
                ]
            }
            agg[reg][split_key]["per_phenomenon"] = {
                ph: {
                    mk: summary_stats([per_run[t][split_key]["per_phenomenon"][ph][mk] for t in tags])
                    for mk in ["cluster_flip_all12", "pairwise_flip_all12", "orig_disagree_rate_all12"]
                }
                for ph in PHENOMENA
            }

    # Pairwise regime MWU tests across hospitals
    tests = {}
    for split_key in ["val_2k", "ood_mimic", "ood_vindr_2k"]:
        tests[split_key] = {}
        for metric in ["cluster_flip_all49", "pairwise_flip_all49", "acc", "dispersion_ratio"]:
            va = [per_run[f"augmented_s{s}"][split_key][metric] for s in range(8)]
            vc = [per_run[f"canonical_s{s}"][split_key][metric] for s in range(8)]
            vd = [per_run[f"adversarial_s{s}"][split_key][metric] for s in range(8)]
            tests[split_key][metric] = {
                "aug_vs_can": mwu_cliff(va, vc),
                "aug_vs_adv": mwu_cliff(va, vd),
                "adv_vs_can": mwu_cliff(vd, vc),
            }

    save_json({"aggregate": agg, "mwu_tests": tests, "per_run": per_run}, os.path.join(OUT_ROOT, "s1_ood_transfer_grid.json"))


if __name__ == "__main__":
    main()
