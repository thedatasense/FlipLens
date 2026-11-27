"""S2: 8-seed unseen-phrasing x unseen-hospital transfer (double OOD generalization).

Evaluates all 24 held-out-phrasing checkpoints:
  - s0..s5 from results_transfer_heldout/B/{regime}_s{0..5}/model.pt
  - s6..s7 from results_readiness_2026-11-22/B_heldout/{regime}_s{6,7}/model.pt
across val_2k, ood_mimic (all 450), and ood_vindr_2k (2,000 clusters), scoring:
  - unseen phrasings (original + 24 held-out phrasings never seen in training)
  - seen phrasings (original + 24 train-half phrasings)
  - all 49 phrasings
  - per-phenomenon unseen flip rates
"""
from __future__ import annotations

import os
import time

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


def ckpt_for(reg, s):
    if s < 6:
        return os.path.join(BM_ROOT, f"results_transfer_heldout/B/{reg}_s{s}/model.pt")
    return os.path.join(BM_ROOT, f"results_readiness_2026-11-22/B_heldout/{reg}_s{s}/model.pt")


def score_split(marg, pred, ans, pz, clu, is_orig, is_heldout, phens):
    keep_ho = is_orig | is_heldout
    keep_seen = is_orig | (~is_heldout)
    c_ho, pw_ho = cluster_and_pairwise_flip(pred[keep_ho], clu[keep_ho])
    c_seen, pw_seen = cluster_and_pairwise_flip(pred[keep_seen], clu[keep_seen])
    c_all, pw_all = cluster_and_pairwise_flip(pred, clu)
    per_phen = {}
    for ph in PHENOMENA:
        mk_ho = is_orig | ((phens == ph) & is_heldout)
        cho, pwho = cluster_and_pairwise_flip(pred[mk_ho], clu[mk_ho])
        _, orig_pw_ho = orig_vs_subset_flip(pred, clu, is_orig, (phens == ph) & is_heldout)
        per_phen[ph] = {
            "cluster_flip_heldout6": cho,
            "pairwise_flip_heldout6": pwho,
            "orig_disagree_heldout6": orig_pw_ho,
        }
    return {
        "acc_originals": float((pred[is_orig] == ans[is_orig]).mean()),
        "auc_originals": safe_auc(marg[is_orig], ans[is_orig]),
        "acc_heldout25": float((pred[keep_ho] == ans[keep_ho]).mean()),
        "text_only_acc_heldout25": float((pz[keep_ho] == ans[keep_ho]).mean()),
        "cluster_flip_heldout25": c_ho,
        "pairwise_flip_heldout25": pw_ho,
        "cluster_flip_seen25": c_seen,
        "pairwise_flip_seen25": pw_seen,
        "cluster_flip_all49": c_all,
        "pairwise_flip_all49": pw_all,
        "dispersion_heldout25": dispersion_ratio(marg[keep_ho], clu[keep_ho]),
        "per_phenomenon_heldout": per_phen,
    }


def main():
    t0 = time.time()
    idx, tok, feats, pc = load_caches()
    gdim = pc["pooled"].shape[1]
    print(f"[S2] caches ready in {time.time() - t0:.1f}s", flush=True)

    splits = {}
    for sp, mc in [("val", 2000), ("ood_mimic", 0), ("ood_vindr", 2000)]:
        ex, q, o, ho, ph = build_split_examples(idx, sp, max_clusters=mc)
        splits[sp] = (NanoDataset(ex, tok, feats, pooled=pc), o, ho, ph)

    regimes = ["augmented", "canonical", "adversarial"]
    per_run = {}
    for reg in regimes:
        for s in range(8):
            tag = f"{reg}_s{s}"
            ts = time.time()
            m = build_model(tok, ckpt_for(reg, s), ground_dim=gdim)
            per_run[tag] = {}
            for sp, (ds, o, ho, ph) in splits.items():
                marg, pred, ans, clu = forward_dataset(m, ds)
                _, pz, _, _ = forward_dataset(m, ds, zero_vision=True)
                per_run[tag][sp] = score_split(marg, pred, ans, pz, clu, o, ho, ph)
            print(
                f"[S2] {tag:16s} ({time.time()-ts:.1f}s) "
                f"val_unseen={per_run[tag]['val']['cluster_flip_heldout25']*100:.1f}% "
                f"mimic_unseen={per_run[tag]['ood_mimic']['cluster_flip_heldout25']*100:.1f}% "
                f"vindr_unseen={per_run[tag]['ood_vindr']['cluster_flip_heldout25']*100:.1f}%",
                flush=True,
            )

    agg = {}
    for reg in regimes:
        agg[reg] = {}
        for sp in splits:
            agg[reg][sp] = {}
            for n_seeds, label in [(6, "seeds6"), (8, "seeds8")]:
                tags = [f"{reg}_s{s}" for s in range(n_seeds)]
                agg[reg][sp][label] = {
                    k: summary_stats([per_run[t][sp][k] for t in tags])
                    for k in [
                        "acc_originals",
                        "auc_originals",
                        "acc_heldout25",
                        "text_only_acc_heldout25",
                        "cluster_flip_heldout25",
                        "pairwise_flip_heldout25",
                        "cluster_flip_seen25",
                        "cluster_flip_all49",
                        "dispersion_heldout25",
                    ]
                }
                agg[reg][sp][label]["per_phenomenon_heldout"] = {
                    ph: summary_stats([per_run[t][sp]["per_phenomenon_heldout"][ph]["cluster_flip_heldout6"] for t in tags])
                    for ph in PHENOMENA
                }

    tests_8 = {}
    for sp in splits:
        va = [per_run[f"augmented_s{s}"][sp]["cluster_flip_heldout25"] for s in range(8)]
        vc = [per_run[f"canonical_s{s}"][sp]["cluster_flip_heldout25"] for s in range(8)]
        vd = [per_run[f"adversarial_s{s}"][sp]["cluster_flip_heldout25"] for s in range(8)]
        tests_8[sp] = {
            "aug_vs_can": mwu_cliff(va, vc),
            "aug_vs_adv": mwu_cliff(va, vd),
            "adv_vs_can": mwu_cliff(vd, vc),
        }

    save_json({"aggregate": agg, "mwu_tests_8seed": tests_8, "per_run": per_run}, os.path.join(OUT_ROOT, "s2_ood_transfer_heldout.json"))


if __name__ == "__main__":
    main()
