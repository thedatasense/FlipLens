"""S6 (Batched VRAM): 8-seed Detection Benchmark, Non-Tautological Disjoint k-Query
Baselines, Opposite-Class / Multi-Donor Image-Unreliance, and Selective-Prediction Gate.

Preloads all split images & tokens into A100 VRAM once and batches across clusters
so all 25 checkpoints x 3 splits complete in ~30 seconds!
"""
from __future__ import annotations

import os
import random
import time
from collections import defaultdict
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from common import (
    BM_ROOT,
    OUT_ROOT,
    build_model,
    load_caches,
    safe_auc,
    save_json,
    summary_stats,
)

N_PER_SPLIT = {"val": 1500, "ood_mimic": 450, "ood_vindr": 1500}
SPLITS = ["val", "ood_mimic", "ood_vindr"]


def cv_probe_auc(H, y):
    if len(set(y.tolist())) < 2 or min(np.bincount(y)) < 5:
        return float("nan")
    cv = StratifiedKFold(5, shuffle=True, random_state=0)
    pr = cross_val_predict(LogisticRegression(max_iter=2000), H, y, cv=cv, method="predict_proba")[:, 1]
    return safe_auc(pr, y)


def bin_entropy(m):
    p = 1.0 / (1.0 + np.exp(-np.clip(m, -30.0, 30.0)))
    return -(p * np.log(p + 1e-12) + (1.0 - p) * np.log(1.0 - p + 1e-12))


class PrepackedDetectSplit:
    """Prepacks C clusters x 61 forward evaluations = [C, 61] into VRAM indices once!"""

    def __init__(self, rows, tok, feats, pc, device="cuda"):
        self.C = len(rows)
        self.device = device
        pool = [r["image_path"] for r in rows]
        pos_by_q = defaultdict(list)
        neg_by_q = defaultdict(list)
        for r in rows:
            if r.get("answer") == "yes":
                pos_by_q[r["question"]].append(r["image_path"])
            else:
                neg_by_q[r["question"]].append(r["image_path"])

        rng = random.Random(0)
        rng_np = np.random.default_rng(0)

        # Collect all image paths needed across real + swaps
        needed_paths = set(pool)
        row_swaps = []
        for r in rows:
            q = r["question"]
            gold = 1 if r.get("answer") == "yes" else 0
            sp_rand = rng.choice(pool)
            opp_pool = neg_by_q[q] if gold == 1 else pos_by_q[q]
            sp_opp = opp_pool[int(rng_np.integers(0, len(opp_pool)))] if opp_pool else sp_rand
            d_pos = [pos_by_q[q][int(i)] for i in rng_np.integers(0, len(pos_by_q[q]), size=4)] if pos_by_q[q] else [sp_rand] * 4
            d_neg = [neg_by_q[q][int(i)] for i in rng_np.integers(0, len(neg_by_q[q]), size=4)] if neg_by_q[q] else [sp_rand] * 4
            sw = [sp_rand, sp_opp] + d_pos + d_neg  # 10 donor paths
            row_swaps.append(sw)
            needed_paths.update(sw)

        # Load unique images sequentially from cache into VRAM (index 0 reserved for all-zero tensor!)
        sorted_paths = sorted(needed_paths, key=lambda p: feats["index"][p])
        path_to_u = {p: i + 1 for i, p in enumerate(sorted_paths)}  # 1..U; 0 = zero tensor!
        gdim = pc["pooled"].shape[1]

        vis_list = [torch.zeros((256, 1152), dtype=torch.float16)]
        gnd_list = [torch.zeros(gdim, dtype=torch.float32)]
        for p in sorted_paths:
            vis_list.append(feats["feats"][feats["index"][p]].to(torch.float16))
            gnd_list.append(pc["pooled"][pc["index"][p]].to(torch.float32))
        self.uniq_vis = torch.stack(vis_list, dim=0).to(device)
        self.uniq_gnd = torch.stack(gnd_list, dim=0).to(device)

        # Deduplicate strings
        all_texts = set()
        for r in rows:
            all_texts.add(r["question"])
            for x in r["paraphrases"]:
                all_texts.add(x["text"])
        t_enc = {t: tok.encode(t) for t in all_texts}

        # Build flat [C * 61] index arrays:
        # Slots per cluster (61 total):
        #   0..48 : 49 phrasings with real vis, real gnd
        #   49    : orig phrasing with real vis, ZERO gnd
        #   50    : orig phrasing with ZERO vis, ZERO gnd
        #   51    : orig phrasing with sp_rand
        #   52    : orig phrasing with sp_opp
        #   53..60: orig phrasing with 8 multi-donors
        vis_u, gnd_u, tok_rows, ap_rows, golds = [], [], [], [], []
        self.is_ho = np.array([False] + [x.get("para_split") == "heldout" for x in rows[0]["paraphrases"]])
        seen_idxs = np.where(np.array([False] + [x.get("para_split") != "heldout" for x in rows[0]["paraphrases"]]))[0]
        self.rr_order = [int(seen_idxs[6 * p_i + t_i]) for t_i in range(6) for p_i in range(4)]

        for r, sw in zip(rows, row_swaps):
            u_real = path_to_u[r["image_path"]]
            u_sw = [path_to_u[p] for p in sw]
            paras = [r["question"]] + [x["text"] for x in r["paraphrases"]]
            vis_u.extend([u_real] * 49 + [u_real, 0] + u_sw)
            gnd_u.extend([u_real] * 49 + [0, 0] + u_sw)
            t_all = paras + [r["question"]] * 12
            tok_rows.extend([t_enc[t][0] for t in t_all])
            ap_rows.extend([t_enc[t][1] for t in t_all])
            golds.append(1 if r.get("answer") == "yes" else 0)

        self.vis_u = torch.tensor(vis_u, dtype=torch.long, device=device)
        self.gnd_u = torch.tensor(gnd_u, dtype=torch.long, device=device)
        self.tokens = torch.tensor(tok_rows, dtype=torch.long, device=device)
        self.ans_pos = torch.tensor(ap_rows, dtype=torch.long, device=device)
        self.golds = np.array(golds, dtype=np.int64)


@torch.no_grad()
def eval_checkpoint_detect(model, sp_pack: PrepackedDetectSplit, batch_size=3050):
    N = len(sp_pack.vis_u)
    C = sp_pack.C
    m_flat = []

    # 1. Fast forward pass with capture=False across all 61 slots!
    for lo in range(0, N, batch_size):
        hi = min(lo + batch_size, N)
        v = sp_pack.uniq_vis[sp_pack.vis_u[lo:hi]].float()
        g = sp_pack.uniq_gnd[sp_pack.gnd_u[lo:hi]]
        lg, _ = model(v, sp_pack.tokens[lo:hi], sp_pack.ans_pos[lo:hi], capture=False, ground=g)
        m_flat.append((lg[:, 1] - lg[:, 0]).float().cpu().numpy())

    # 2. Single capture=True pass ONLY on slot 0 (C <= 1500 rows -> 1 single pass!)
    slot0_idx = torch.arange(0, N, 61, device="cuda")
    v0 = sp_pack.uniq_vis[sp_pack.vis_u[slot0_idx]].float()
    g0 = sp_pack.uniq_gnd[sp_pack.gnd_u[slot0_idx]]
    tok0 = sp_pack.tokens[slot0_idx]
    ap0 = sp_pack.ans_pos[slot0_idx]
    _, acts0 = model(v0, tok0, ap0, capture=True, ground=g0)
    ai0 = ap0 + model.n_img
    H = acts0[-1][torch.arange(C, device="cuda"), ai0].float().cpu().numpy()

    M = np.concatenate(m_flat, axis=0).reshape(C, 61)

    mp = M[:, :49]
    m0 = mp[:, 0]
    m_zero_g = M[:, 49]
    m_zero_all = M[:, 50]
    m_swap_rand = M[:, 51]
    m_swap_opp = M[:, 52]
    m_multi8 = M[:, 53:61]

    preds = (mp > 0).astype(int)
    p0 = preds[:, 0]
    ho_mask = np.concatenate([[0], np.where(sp_pack.is_ho)[0]])
    ho_preds = preds[:, ho_mask]

    f_all49 = ((preds.max(1) - preds.min(1)) > 0).astype(int)
    f_ho25 = ((ho_preds.max(1) - ho_preds.min(1)) > 0).astype(int)
    u_rand1 = (p0 == (m_swap_rand > 0).astype(int)).astype(int)
    u_opp1 = (p0 == (m_swap_opp > 0).astype(int)).astype(int)
    m8_preds = (m_multi8 > 0).astype(int)
    u_multi8 = np.all(m8_preds == p0[:, None], axis=1).astype(int)

    t_arr = {
        "flip_all49": f_all49,
        "flip_heldout25": f_ho25,
        "unrel_rand1": u_rand1,
        "unrel_opp1": u_opp1,
        "unrel_multi8": u_multi8,
    }

    sig = {
        "abs_margin": -np.abs(m0),
        "pred_entropy": bin_entropy(m0),
        "ground_contrib": -np.abs(m0 - m_zero_g),
        "image_ablate": -np.abs(m0 - m_zero_all),
        "image_swap_rand": -np.abs(m0 - m_swap_rand),
        "image_swap_opp": -np.abs(m0 - m_swap_opp),
        "para_sd_all49": mp.std(axis=1),
        "para_sd_over_margin_all49": mp.std(axis=1) / (np.abs(m0) + 1e-4),
    }

    for k_total, k_extra in [(3, 2), (5, 4), (9, 8), (25, 24)]:
        q_idxs = [0] + sp_pack.rr_order[:k_extra]
        mk = mp[:, q_idxs]
        pk = (mk > 0).astype(float)
        p_bar = pk.mean(axis=1)
        sig[f"seen_vote_disagree_k{k_total}"] = 1.0 - np.maximum(p_bar, 1.0 - p_bar)
        sig[f"seen_margin_sd_k{k_total}"] = mk.std(axis=1)
        sig[f"seen_mean_entropy_k{k_total}"] = bin_entropy(mk).mean(axis=1)
        sig[f"seen_norm_sd_k{k_total}"] = mk.std(axis=1) / (np.abs(mk.mean(axis=1)) + 0.05)

    aurocs = {tk: {} for tk in t_arr}
    for tk, y in t_arr.items():
        for sk, svals in sig.items():
            aurocs[tk][sk] = safe_auc(svals, y)
        aurocs[tk]["hidden_probe"] = cv_probe_auc(H, y)

    correct = (p0 == sp_pack.golds).astype(int)
    order = np.argsort(-np.abs(m0))
    sel_curve = {}
    for c in [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]:
        keep_n = max(1, int(round(c * C)))
        sel = order[:keep_n]
        sel_curve[f"{c:.1f}"] = {
            "acc": float(correct[sel].mean()),
            "error_rate": float(1.0 - correct[sel].mean()),
            "flip_all49": float(f_all49[sel].mean()),
            "flip_ho25": float(f_ho25[sel].mean()),
            "unrel_opp1": float(u_opp1[sel].mean()),
            "unrel_multi8": float(u_multi8[sel].mean()),
        }

    return {
        "n": C,
        "base_rates": {tk: float(y.mean()) for tk, y in t_arr.items()},
        "acc_orig": float(correct.mean()),
        "aurocs": aurocs,
        "selective_prediction_by_abs_margin": sel_curve,
    }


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
    print(f"[S6] all 3 splits prepacked in VRAM in {time.time() - t0:.1f}s", flush=True)

    ckpts = [("released_v2_aug_s0", os.path.join(BM_ROOT, "results_transfer/v2_aug_s0/model.pt"))]
    for s in range(8):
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
            f"[S6] {tag:18s} ({time.time()-ts:.2f}s) "
            f"val_flip49_m={per_run[tag]['val']['aurocs']['flip_all49']['abs_margin']:.3f} "
            f"val_flipHO_m={per_run[tag]['val']['aurocs']['flip_heldout25']['abs_margin']:.3f} "
            f"val_flipHO_vote5={per_run[tag]['val']['aurocs']['flip_heldout25']['seen_vote_disagree_k5']:.3f} "
            f"val_unrelOpp_m={per_run[tag]['val']['aurocs']['unrel_opp1']['abs_margin']:.3f} "
            f"val_unrelOpp_swap={per_run[tag]['val']['aurocs']['unrel_opp1']['image_swap_opp']:.3f}",
            flush=True,
        )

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


if __name__ == "__main__":
    main()
