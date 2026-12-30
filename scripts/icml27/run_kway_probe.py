"""Resumable K-way FlipLens training + Generalized S4 patching + Generalized S6 detection.

Runs on Colab Pro (L4 High-RAM recommended) or any single-GPU server.
Automatically resumes completed `(regime, seed)` checkpoints and syncs outputs
to `hf://buckets/binesh/tbucket/<bucket-out>` after every seed.

What it measures for K-way tasks (k8_finding, k4_mcq, k4_count):
  1. Training across 3 regimes (augmented, canonical, adversarial) x N seeds
     with strict 50/50 train/heldout template split (NANO_PARA_HELDOUT=1).
  2. Generalized S4 Mechanistic Patching (true pre-RMSNorm hooks):
     - Prefix-to-answer handoff across layers L_0..L_{depth-1}
     - Disjoint 50/50 discovery/test global SVD subspace patching for
       r in [1, 2, 4, K-1, 8, 16] vs. matched random rank-r controls
     - 0-parameter pair-specific 1D (w_{c_canon} - w_{c_para}) patching
     - Full (K-1)-D readout_subspace() patching
     - Singular-value cumulative variance spectrum (tests adversarial rank collapse!)
  3. Generalized S6 Detection & Gating (on 24 unseen held-out templates):
     - 1-pass top2_margin (m_12), predictive_entropy (H(p)), max_prob (p_(1)), margin_prob
     - Disjoint k=5 seen-template vote disagreement, semantic entropy, mean entropy,
       and boundary-normalized spread
     - 5-fold hidden-state logistic probe
     - Reports AUROC, AUPRC, FPR@95TPR + runner-up capture rate P(c_flip == c_2)
     - K-way 8-donor image-swap grounding audit + selective prediction curves by m_12
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import random
import time
from collections import defaultdict

import numpy as np
import torch
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from torch.utils.data import DataLoader

from babygemma import metrics as Mx
from babygemma.dataset import (
    Ex,
    NanoDataset,
    collate,
    load_feature_cache,
    load_pooled_cache,
    lookup_cache_idx,
    make_eval_clusters,
    make_training_examples,
)
from babygemma.gemma_model import BabyGemmaVLM, n_params
from babygemma.tokenizer import build_gemma_tokenizer
from babygemma.training import set_seed

TASK_ANSWERS = {
    "k8_finding": [
        "normal", "cardiomegaly", "effusion", "pneumothorax",
        "atelectasis", "consolidation", "nodule", "infiltrates",
    ],
    "k4_mcq": ["A", "B", "C", "D"],
    "k4_count": ["0", "1", "2", "3"],
}


def _summary_stats(vals: list[float]) -> dict:
    arr = np.asarray([v for v in vals if v is not None and np.isfinite(v)], dtype=np.float64)
    n = len(arr)
    if n == 0:
        return {"n": 0, "mean": float("nan"), "std": float("nan"), "ci95": [float("nan"), float("nan")]}
    mean = float(arr.mean())
    sd = float(arr.std(ddof=1)) if n > 1 else 0.0
    if n > 1:
        rng = np.random.default_rng(0)
        boots = arr[rng.integers(0, n, size=(4000, n))].mean(axis=1)
        ci = [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]
    else:
        ci = [mean, mean]
    return {"n": n, "mean": mean, "std": sd, "ci95": ci, "per_seed": [float(x) for x in arr]}


def _cliffs_delta(x: list[float], y: list[float]) -> float:
    ax = np.asarray([v for v in x if np.isfinite(v)], dtype=np.float64)
    ay = np.asarray([v for v in y if np.isfinite(v)], dtype=np.float64)
    if len(ax) == 0 or len(ay) == 0:
        return float("nan")
    gt = np.sum(ax[:, None] > ay[None, :])
    lt = np.sum(ax[:, None] < ay[None, :])
    return float((gt - lt) / (len(ax) * len(ay)))


def _mwu(x: list[float], y: list[float]) -> dict:
    ax = [v for v in x if np.isfinite(v)]
    ay = [v for v in y if np.isfinite(v)]
    if len(ax) < 2 or len(ay) < 2:
        return {"p": float("nan"), "cliffs_delta": float("nan")}
    res = stats.mannwhitneyu(ax, ay, alternative="two-sided")
    return {"p": float(res.pvalue), "cliffs_delta": _cliffs_delta(ax, ay)}


def _random_orthonormal(r: int, d: int, rng: np.random.Generator, device: torch.device) -> torch.Tensor:
    G = rng.standard_normal((d, r)).astype(np.float32)
    Q, _ = np.linalg.qr(G)
    return torch.from_numpy(Q.T).to(device)


@torch.no_grad()
def _capture_pre_norm_ans(model: BabyGemmaVLM, vis, toks, ap, gnd, device):
    B = vis.shape[0]
    ai = ap + model.n_img
    ar = torch.arange(B, device=device)
    raw = {}
    handles = []
    for L in range(model.cfg.depth):
        def _mk(layer_i):
            def _hk(_m, _i, out):
                hs = out[0] if isinstance(out, tuple) else out
                raw[layer_i] = hs[ar, ai].detach().clone()
            return _hk
        handles.append(model.gemma.layers[L].register_forward_hook(_mk(L)))
    try:
        kw = {"ground": gnd} if model.use_ground else {}
        logits, _ = model(vis, toks, ap, capture=False, **kw)
    finally:
        for h in handles:
            h.remove()
    return logits.detach(), [raw[L] for L in range(model.cfg.depth)]


@torch.no_grad()
def _patch_ans_basis(model: BabyGemmaVLM, vis, toks, ap, gnd, layer: int, donor_vecs, U=None, positions: str = "ans"):
    device = vis.device
    B = vis.shape[0]
    ai = ap + model.n_img
    ar = torch.arange(B, device=device)

    def _hk(_m, _i, out):
        hs = out[0] if isinstance(out, tuple) else out
        hs = hs.clone()
        if positions == "ans":
            cur = hs[ar, ai]
            if U is None:
                hs[ar, ai] = donor_vecs
            elif U.dim() == 2:
                hs[ar, ai] = cur + ((donor_vecs - cur) @ U.T) @ U
            else:
                # per-item [B, r, dim]
                diff = (donor_vecs - cur).unsqueeze(1)
                proj = torch.bmm(torch.bmm(diff, U.transpose(1, 2)), U).squeeze(1)
                hs[ar, ai] = cur + proj
        elif positions == "text":
            hs[:, model.ans_offset:] = donor_vecs[:, model.ans_offset:]
        return (hs,) + tuple(out[1:]) if isinstance(out, tuple) else hs

    handle = model.gemma.layers[layer].register_forward_hook(_hk)
    try:
        kw = {"ground": gnd} if model.use_ground else {}
        logits, _ = model(vis, toks, ap, **kw)
    finally:
        handle.remove()
    return logits.argmax(-1).detach().cpu().numpy()


@torch.no_grad()
def run_s4_kway_patching(
    model: BabyGemmaVLM,
    rows: list[dict],
    tok,
    feats: dict,
    pc: dict | None,
    answer_stoi: dict[str, int],
    device: torch.device,
    max_clusters: int = 800,
    seed: int = 0,
) -> dict:
    """Generalized S4: disjoint discovery/test global SVD rank-r vs. random control,
    pair-specific 1D (w_{c_canon} - w_{c_para}), and full (K-1)-D readout_subspace()."""
    model.eval()
    rng_py = random.Random(seed)
    rng_np = np.random.default_rng(seed)
    if len(rows) > max_clusters:
        rows = rng_py.sample(rows, max_clusters)

    K = model.num_classes
    depth = model.cfg.depth
    dim = model.cfg.dim
    ranks = sorted({r for r in [1, 2, 4, K - 1, 8, 16] if 1 <= r <= dim})

    # Find flipped (canonical, paraphrase) pairs per cluster
    flip_pairs = []
    for r in rows:
        paras = [p["text"] for p in r["paraphrases"] if p.get("para_split", "train") == "heldout"]
        if not paras:
            paras = [p["text"] for p in r["paraphrases"]]
        if not paras:
            continue
        texts = [r["question"]] + paras
        fidx = lookup_cache_idx(feats, r["image_path"])
        if fidx is None:
            continue
        vis1 = feats["feats"][fidx].float().unsqueeze(0).to(device)
        gnd1 = None
        if model.use_ground and pc is not None:
            gidx = lookup_cache_idx(pc, r["image_path"])
            gnd1 = (pc["pooled"][gidx].float() if gidx is not None else torch.zeros(pc["pooled"].shape[1])).unsqueeze(0).to(device)
        encs = [tok.encode(t) for t in texts]
        toks_t = torch.tensor([e[0] for e in encs], dtype=torch.long, device=device)
        ap_t = torch.tensor([e[1] for e in encs], dtype=torch.long, device=device)
        kw = {"ground": gnd1.expand(len(texts), -1)} if model.use_ground else {}
        logits, _ = model(vis1.expand(len(texts), -1, -1), toks_t, ap_t, **kw)
        preds = logits.argmax(-1).cpu().numpy()
        c_canon = int(preds[0])
        for pi in range(1, len(texts)):
            if int(preds[pi]) != c_canon:
                flip_pairs.append({
                    "image_path": r["image_path"],
                    "t_canon": texts[0],
                    "t_para": texts[pi],
                    "c_canon": c_canon,
                    "c_para": int(preds[pi]),
                })
                break  # 1 flipped pair per cluster keeps clusters disjoint

    if len(flip_pairs) < 8:
        return {"n_flip_clusters": len(flip_pairs), "note": "too_few_flips"}

    rng_py.shuffle(flip_pairs)
    mid = len(flip_pairs) // 2
    disc, test = flip_pairs[:mid], flip_pairs[mid:]

    def _pack_batch(pairs, key):
        vis_l, gnd_l, tok_l, ap_l = [], [], [], []
        for p in pairs:
            fi = lookup_cache_idx(feats, p["image_path"])
            vis_l.append(feats["feats"][fi].float())
            if model.use_ground and pc is not None:
                gi = lookup_cache_idx(pc, p["image_path"])
                gnd_l.append(pc["pooled"][gi].float() if gi is not None else torch.zeros(pc["pooled"].shape[1]))
            ids, ap = tok.encode(p[key])
            tok_l.append(ids)
            ap_l.append(ap)
        vis = torch.stack(vis_l).to(device)
        gnd = torch.stack(gnd_l).to(device) if gnd_l else None
        toks = torch.tensor(tok_l, dtype=torch.long, device=device)
        ap = torch.tensor(ap_l, dtype=torch.long, device=device)
        return vis, toks, ap, gnd

    # Capture discovery diffs and test donor/target activations
    dc_v, dc_t, dc_a, dc_g = _pack_batch(disc, "t_canon")
    dp_v, dp_t, dp_a, dp_g = _pack_batch(disc, "t_para")
    _, disc_canon_L = _capture_pre_norm_ans(model, dc_v, dc_t, dc_a, dc_g, device)
    _, disc_para_L = _capture_pre_norm_ans(model, dp_v, dp_t, dp_a, dp_g, device)

    tc_v, tc_t, tc_a, tc_g = _pack_batch(test, "t_canon")
    tp_v, tp_t, tp_a, tp_g = _pack_batch(test, "t_para")
    _, test_canon_L = _capture_pre_norm_ans(model, tc_v, tc_t, tc_a, tc_g, device)
    _, _ = _capture_pre_norm_ans(model, tp_v, tp_t, tp_a, tp_g, device)

    c_targets = np.array([p["c_canon"] for p in test], dtype=np.int64)
    U_kminus1 = model.readout_subspace().to(device)  # [K-1, dim]
    pair_dirs = torch.stack([
        model.pairwise_readout_direction(p["c_canon"], p["c_para"], normalize=True)
        for p in test
    ], dim=0).unsqueeze(1).to(device)  # [B, 1, dim]

    ans_full_rec, pair_1d_rec, kminus1_rec = [], [], []
    svd_rec = {f"r{r}": [] for r in ranks}
    rand_rec = {f"r{r}": [] for r in ranks}
    sv_cumvar_L = {}

    for L in range(depth):
        # Full ans_pos replacement
        pr = _patch_ans_basis(model, tp_v, tp_t, tp_a, tp_g, L, test_canon_L[L], U=None)
        ans_full_rec.append(float(np.mean(pr == c_targets)))

        # Pair-specific 0-parameter 1D direction (w_{c_canon} - w_{c_para})
        pr = _patch_ans_basis(model, tp_v, tp_t, tp_a, tp_g, L, test_canon_L[L], U=pair_dirs)
        pair_1d_rec.append(float(np.mean(pr == c_targets)))

        # Full (K-1)-D readout subspace
        pr = _patch_ans_basis(model, tp_v, tp_t, tp_a, tp_g, L, test_canon_L[L], U=U_kminus1)
        kminus1_rec.append(float(np.mean(pr == c_targets)))

        # Global SVD basis fitted strictly on discovery clusters
        D = (disc_canon_L[L] - disc_para_L[L]).float()
        _, S, Vh = torch.linalg.svd(D, full_matrices=False)
        ev = (S ** 2) / torch.clamp((S ** 2).sum(), min=1e-12)
        cum = torch.cumsum(ev, dim=0).cpu().numpy()
        sv_cumvar_L[f"L{L}"] = {f"r{r}": float(cum[min(r - 1, len(cum) - 1)]) for r in ranks}

        for r in ranks:
            Ur = Vh[:r].to(dtype=test_canon_L[L].dtype, device=device)
            pr_s = _patch_ans_basis(model, tp_v, tp_t, tp_a, tp_g, L, test_canon_L[L], U=Ur)
            svd_rec[f"r{r}"].append(float(np.mean(pr_s == c_targets)))
            Q = _random_orthonormal(r, dim, rng_np, device).to(dtype=test_canon_L[L].dtype)
            pr_q = _patch_ans_basis(model, tp_v, tp_t, tp_a, tp_g, L, test_canon_L[L], U=Q)
            rand_rec[f"r{r}"].append(float(np.mean(pr_q == c_targets)))

    return {
        "n_flip_clusters": len(flip_pairs),
        "n_disc": len(disc),
        "n_test": len(test),
        "num_classes": K,
        "ans_full_recovery": ans_full_rec,
        "pair_specific_1d_recovery": pair_1d_rec,
        "readout_kminus1_recovery": kminus1_rec,
        "heldout_svd_recovery": svd_rec,
        "random_subspace_control": rand_rec,
        "sv_cumvar": sv_cumvar_L,
    }


def _cv_probe_auroc(H: np.ndarray, y: np.ndarray) -> dict:
    if len(set(y.tolist())) < 2 or min(np.bincount(y)) < 5:
        return {"auroc": float("nan"), "auprc": float("nan"), "fpr95": float("nan")}
    cv = StratifiedKFold(5, shuffle=True, random_state=0)
    pr = cross_val_predict(LogisticRegression(max_iter=2000), H, y, cv=cv, method="predict_proba")[:, 1]
    return {
        "auroc": Mx.safe_auroc(pr, y),
        "auprc": Mx.safe_auprc(pr, y),
        "fpr95": Mx.fpr_at_tpr(pr, y, 0.95),
    }


@torch.no_grad()
def run_s6_kway_detection(
    model: BabyGemmaVLM,
    rows: list[dict],
    tok,
    feats: dict,
    pc: dict | None,
    answer_stoi: dict[str, int],
    device: torch.device,
    max_clusters: int = 800,
    seed: int = 0,
) -> dict:
    """Generalized S6: leak-free heldout-24 flip detection comparing 1-pass
    m_12, H(p), p_(1), margin_prob vs. disjoint k=5 self-consistency / semantic entropy
    and hidden-state probe, plus runner-up capture and 8-donor swap gating."""
    model.eval()
    rng = random.Random(seed)
    rng_np = np.random.default_rng(seed)
    if len(rows) > max_clusters:
        rows = rng.sample(rows, max_clusters)
    if not rows:
        return {"n": 0}

    # Build donor pool grouped by class for K-way image swapping
    by_class: dict[str, list[str]] = defaultdict(list)
    for r in rows:
        by_class[r["answer"]].append(r["image_path"])
    all_imgs = [r["image_path"] for r in rows]

    K = model.num_classes
    m12_orig, ent_orig, mprob_orig, p1_orig = [], [], [], []
    y_flip_ho, y_err, y_unrel8 = [], [], []
    k5_vote_dis, k5_sem_ent, k5_mean_ent, k5_norm_sd = [], [], [], []
    hid_list = []
    ru_logits_all, ru_clusters_all, ru_orig_all = [], [], []
    orig_correct = []

    for ci, r in enumerate(rows):
        fi = lookup_cache_idx(feats, r["image_path"])
        if fi is None:
            continue
        vis_real = feats["feats"][fi].float().to(device)
        gnd_real = None
        if model.use_ground and pc is not None:
            gi = lookup_cache_idx(pc, r["image_path"])
            gnd_real = (pc["pooled"][gi].float() if gi is not None else torch.zeros(pc["pooled"].shape[1])).to(device)

        seen_p = [p["text"] for p in r["paraphrases"] if p.get("para_split", "train") == "train"]
        ho_p = [p["text"] for p in r["paraphrases"] if p.get("para_split", "train") == "heldout"]
        if not ho_p:
            ho_p = seen_p
        k5_texts = seen_p[:5] if len(seen_p) >= 5 else seen_p
        all_texts = [r["question"]] + ho_p + k5_texts

        encs = [tok.encode(t) for t in all_texts]
        toks_t = torch.tensor([e[0] for e in encs], dtype=torch.long, device=device)
        ap_t = torch.tensor([e[1] for e in encs], dtype=torch.long, device=device)
        P = len(all_texts)
        kw = {"ground": gnd_real.unsqueeze(0).expand(P, -1)} if model.use_ground else {}
        logits, acts = model(vis_real.unsqueeze(0).expand(P, -1, -1), toks_t, ap_t, capture=True, **kw)
        lg = logits.detach().float().cpu().numpy()

        # Hidden state at answer position of canonical phrasing (slot 0)
        h0 = acts[-1][0, ap_t[0] + model.n_img].detach().float().cpu().numpy()
        hid_list.append(h0)

        n_ho = len(ho_p)
        lg_orig = lg[0:1]
        lg_ho = lg[1 : 1 + n_ho]
        lg_k5 = lg[1 + n_ho :]

        c_orig = int(np.argmax(lg_orig[0]))
        gold = answer_stoi[r["answer"]]
        orig_correct.append(int(c_orig == gold))
        y_err.append(int(c_orig != gold))

        preds_ho = np.argmax(lg_ho, axis=-1)
        flipped = int(np.any(preds_ho != c_orig))
        y_flip_ho.append(flipped)

        m12_orig.append(float(Mx.top2_margin(lg_orig)[0]))
        ent_orig.append(float(Mx.predictive_entropy(lg_orig)[0]))
        p1_orig.append(float(Mx.max_prob(lg_orig)[0]))
        mprob_orig.append(float(Mx.margin_prob(lg_orig)[0]))

        # Runner-up capture arrays (canonical + heldout)
        ru_logits_all.append(np.concatenate([lg_orig, lg_ho], axis=0))
        ru_clusters_all.extend([ci] * (1 + n_ho))
        ru_orig_all.extend([True] + [False] * n_ho)

        # Disjoint k=5 self-consistency / semantic entropy
        if len(lg_k5) >= 2:
            pk5 = np.argmax(lg_k5, axis=-1)
            counts = np.bincount(pk5, minlength=K).astype(np.float64)
            probs = counts / counts.sum()
            sem_ent = float(-np.sum(probs[probs > 0] * np.log(probs[probs > 0])))
            k5_vote_dis.append(float(1.0 - probs.max()))
            k5_sem_ent.append(sem_ent)
            k5_mean_ent.append(float(np.mean(Mx.predictive_entropy(lg_k5))))
            m12_k5 = Mx.top2_margin(lg_k5)
            k5_norm_sd.append(float(np.std(m12_k5) / (np.mean(m12_k5) + 1e-6)))
        else:
            k5_vote_dis.append(0.0)
            k5_sem_ent.append(0.0)
            k5_mean_ent.append(ent_orig[-1])
            k5_norm_sd.append(0.0)

        # K-way 8-donor image-swap invariance (prefer other-class donors!)
        other_imgs = [p for cls_k, ps in by_class.items() if cls_k != r["answer"] for p in ps]
        pool = other_imgs if len(other_imgs) >= 8 else all_imgs
        donors = [pool[int(i)] for i in rng_np.integers(0, len(pool), size=8)]
        d_vis, d_gnd = [], []
        for dp in donors:
            dfi = lookup_cache_idx(feats, dp)
            d_vis.append(feats["feats"][dfi].float() if dfi is not None else torch.zeros(256, 1152))
            if model.use_ground and pc is not None:
                dgi = lookup_cache_idx(pc, dp)
                d_gnd.append(pc["pooled"][dgi].float() if dgi is not None else torch.zeros(pc["pooled"].shape[1]))
        dv = torch.stack(d_vis).to(device)
        dt = toks_t[0:1].expand(8, -1)
        da = ap_t[0:1].expand(8)
        dkw = {"ground": torch.stack(d_gnd).to(device)} if model.use_ground else {}
        d_logits, _ = model(dv, dt, da, **dkw)
        d_preds = d_logits.argmax(-1).cpu().numpy()
        y_unrel8.append(int(np.all(d_preds == c_orig)))

    n_eval = len(y_flip_ho)
    if n_eval == 0:
        return {"n": 0}

    yf = np.asarray(y_flip_ho, dtype=np.int64)
    yu = np.asarray(y_unrel8, dtype=np.int64)
    m12_arr = np.asarray(m12_orig, dtype=np.float64)
    ent_arr = np.asarray(ent_orig, dtype=np.float64)
    p1_arr = np.asarray(p1_orig, dtype=np.float64)
    mp_arr = np.asarray(mprob_orig, dtype=np.float64)

    def _pack(score_arr, label_arr):
        return {
            "auroc": Mx.safe_auroc(score_arr, label_arr),
            "auprc": Mx.safe_auprc(score_arr, label_arr),
            "fpr95": Mx.fpr_at_tpr(score_arr, label_arr, 0.95),
        }

    ru = Mx.runner_up_capture_rate(
        np.concatenate(ru_logits_all, axis=0),
        ru_clusters_all,
        orig_mask=ru_orig_all,
    )

    # Selective prediction by top-2 margin m_12
    order = np.argsort(-m12_arr)
    sel = {}
    for cov in (0.5, 0.6, 0.7, 0.8, 0.9, 1.0):
        k = max(1, int(round(cov * n_eval)))
        idx_k = order[:k]
        sel[f"{cov:.1f}"] = {
            "acc": float(np.mean(np.asarray(orig_correct)[idx_k])),
            "flip_ho24": float(np.mean(yf[idx_k])),
            "unrel_multi8": float(np.mean(yu[idx_k])),
        }

    return {
        "n": n_eval,
        "acc_orig": float(np.mean(orig_correct)),
        "flip_rate_ho24": float(yf.mean()),
        "unrel_multi8_rate": float(yu.mean()),
        "runner_up_capture": ru,
        "detect_flip": {
            "neg_top2_margin_1pass": _pack(-m12_arr, yf),
            "pred_entropy_1pass": _pack(ent_arr, yf),
            "neg_max_prob_1pass": _pack(-p1_arr, yf),
            "neg_margin_prob_1pass": _pack(-mp_arr, yf),
            "k5_vote_disagree": _pack(np.asarray(k5_vote_dis), yf),
            "k5_semantic_entropy": _pack(np.asarray(k5_sem_ent), yf),
            "k5_mean_entropy": _pack(np.asarray(k5_mean_ent), yf),
            "k5_norm_sd": _pack(np.asarray(k5_norm_sd), yf),
            "hidden_probe_5fold": _cv_probe_auroc(np.stack(hid_list), yf),
        },
        "detect_unrel_multi8": {
            "neg_top2_margin_1pass": _pack(-m12_arr, yu),
            "pred_entropy_1pass": _pack(ent_arr, yu),
            "hidden_probe_5fold": _cv_probe_auroc(np.stack(hid_list), yu),
        },
        "selective_by_top2_margin": sel,
    }


def _train_one(
    index: list[dict],
    answer_words: list[str],
    tok,
    feats: dict,
    pc: dict | None,
    regime: str,
    seed: int,
    steps: int,
    batch_size: int,
    lr: float,
    depth: int,
    dim: int,
    device: torch.device,
) -> tuple[BabyGemmaVLM, dict]:
    set_seed(seed)
    answer_stoi = {w: i for i, w in enumerate(answer_words)}
    class_ids = [tok.stoi[w] for w in answer_words]
    model = BabyGemmaVLM(
        vocab_size=len(tok),
        dim=dim,
        depth=depth,
        max_len=getattr(tok, "max_len", 32),
        yes_id=class_ids[-1],
        no_id=class_ids[0],
        class_ids=class_ids,
        use_ground=pc is not None,
        ground_dim=pc["pooled"].shape[1] if pc is not None else 1152,
    ).to(device)

    val_rows = [r for r in index if r["split"] == "val"]
    val_ex = [Ex(r["image_path"], r["question"], r["answer"], "original", i) for i, r in enumerate(val_rows)]
    val_ds = NanoDataset(val_ex, tok, feats, pooled=pc, answer_stoi=answer_stoi)

    train_ex = make_training_examples(index, regime, seed=seed)
    train_ds = NanoDataset(train_ex, tok, feats, pooled=pc, answer_stoi=answer_stoi)
    loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, collate_fn=collate,
        drop_last=True, num_workers=2, pin_memory=device.type == "cuda",
    )
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.02)
    lossf = torch.nn.CrossEntropyLoss()

    eval_every = max(100, steps // 20)
    patience = 8
    best_acc, best_state, bad, best_step = -1.0, None, 0, 0
    step, done = 0, False
    model.train()
    while not done:
        for b in loader:
            vis = b["vision"].to(device)
            kw = {"ground": b["ground"].to(device)} if model.use_ground else {}
            logits, _ = model(vis, b["tokens"].to(device), b["ans_pos"].to(device), **kw)
            loss = lossf(logits, b["answer"].to(device))
            opt.zero_grad()
            loss.backward()
            opt.step()
            step += 1
            if step % eval_every == 0:
                vp, va, _, _ = Mx.predict(model, val_ds, device)
                vacc = Mx.accuracy(vp, va)
                model.train()
                if vacc > best_acc + 1e-4:
                    best_acc, best_state, bad, best_step = vacc, copy.deepcopy(model.state_dict()), 0, step
                else:
                    bad += 1
                if bad >= patience:
                    done = True
                    break
            if step >= steps:
                done = True
                break
    if best_state is not None:
        model.load_state_dict(best_state)

    info = {
        "regime": regime,
        "seed": seed,
        "num_classes": len(answer_words),
        "answer_words": answer_words,
        "trainable_params": n_params(model),
        "n_train": len(train_ex),
        "best_step": best_step,
        "val_acc": best_acc,
    }
    return model, info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=list(TASK_ANSWERS.keys()), required=True)
    ap.add_argument("--index", required=True)
    ap.add_argument("--feats", required=True)
    ap.add_argument("--pooled", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--regimes", nargs="+", default=["augmented", "canonical", "adversarial"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4, 5, 6, 7])
    ap.add_argument("--steps", type=int, default=12000)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--depth", type=int, default=6)
    ap.add_argument("--dim", type=int, default=384)
    ap.add_argument("--max-eval-clusters", type=int, default=800)
    ap.add_argument("--bucket-out", default=None, help="Remote bucket prefix under binesh/tbucket")
    args = ap.parse_args()

    os.environ["NANO_PARA_HELDOUT"] = "1"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.out, exist_ok=True)

    index = json.load(open(args.index))
    answer_words = TASK_ANSWERS[args.task]
    answer_stoi = {w: i for i, w in enumerate(answer_words)}
    max_len = 48 if args.task == "k4_mcq" else 24
    tok = build_gemma_tokenizer(index, max_len=max_len, answer_words=tuple(answer_words))
    feats = load_feature_cache(args.feats)
    pc = load_pooled_cache(args.pooled) if args.pooled and os.path.exists(args.pooled) else None

    splits = [sp for sp in ("val", "ood_vindr", "ood_chexpert") if any(r["split"] == sp for r in index)]
    print(f"[kway] task={args.task} K={len(answer_words)} vocab={len(tok)} splits={splits} device={device}", flush=True)

    per_run = {}
    for reg in args.regimes:
        for s in args.seeds:
            tag = f"{reg}_s{s}"
            run_dir = os.path.join(args.out, tag)
            res_path = os.path.join(run_dir, "result.json")
            ckpt_path = os.path.join(run_dir, "model.pt")
            if os.path.exists(res_path):
                print(f"[resume] skipping completed {tag}", flush=True)
                per_run[tag] = json.load(open(res_path))
                continue

            t0 = time.time()
            os.makedirs(run_dir, exist_ok=True)
            model, info = _train_one(
                index, answer_words, tok, feats, pc, reg, s,
                args.steps, args.batch_size, args.lr, args.depth, args.dim, device,
            )
            torch.save(model.state_dict(), ckpt_path)

            s4_res = {}
            s6_res = {}
            for sp in splits:
                rows_sp = [r for r in index if r["split"] == sp]
                s4_res[sp] = run_s4_kway_patching(
                    model, rows_sp, tok, feats, pc, answer_stoi, device,
                    max_clusters=args.max_eval_clusters, seed=s,
                )
                s6_res[sp] = run_s6_kway_detection(
                    model, rows_sp, tok, feats, pc, answer_stoi, device,
                    max_clusters=args.max_eval_clusters, seed=s,
                )

            rec = {"info": info, "s4_patching": s4_res, "s6_detection": s6_res, "elapsed_sec": time.time() - t0}
            with open(res_path, "w") as f:
                json.dump(rec, f, indent=2)
            per_run[tag] = rec
            print(f"[done] {tag} val_acc={info['val_acc']:.3f} ({rec['elapsed_sec']:.1f}s)", flush=True)

            if args.bucket_out:
                try:
                    from bucket_io import sync_to_bucket

                    sync_to_bucket(args.out, args.bucket_out)
                except Exception as e:
                    print(f"[warn] bucket sync failed: {e}", flush=True)

    # Aggregate across seeds
    agg = {}
    for reg in args.regimes:
        runs = [per_run[f"{reg}_s{s}"] for s in args.seeds if f"{reg}_s{s}" in per_run]
        if not runs:
            continue
        reg_agg = {"val_acc": _summary_stats([r["info"]["val_acc"] for r in runs]), "splits": {}}
        for sp in splits:
            s6s = [r["s6_detection"][sp] for r in runs if r["s6_detection"].get(sp, {}).get("n", 0) > 0]
            if not s6s:
                continue
            det_keys = list(s6s[0]["detect_flip"].keys())
            reg_agg["splits"][sp] = {
                "acc_orig": _summary_stats([x["acc_orig"] for x in s6s]),
                "flip_rate_ho24": _summary_stats([x["flip_rate_ho24"] for x in s6s]),
                "unrel_multi8_rate": _summary_stats([x["unrel_multi8_rate"] for x in s6s]),
                "runner_up_capture": _summary_stats([x["runner_up_capture"]["runner_up_capture"] for x in s6s]),
                "detect_flip_auroc": {k: _summary_stats([x["detect_flip"][k]["auroc"] for x in s6s]) for k in det_keys},
                "detect_flip_auprc": {k: _summary_stats([x["detect_flip"][k]["auprc"] for x in s6s]) for k in det_keys},
                "detect_flip_fpr95": {k: _summary_stats([x["detect_flip"][k]["fpr95"] for x in s6s]) for k in det_keys},
            }
        agg[reg] = reg_agg

    mwu = {}
    for sp in splits:
        mwu[sp] = {}
        pairs = [("augmented", "canonical"), ("augmented", "adversarial"), ("adversarial", "canonical")]
        for a, b in pairs:
            if a in agg and b in agg and sp in agg[a]["splits"] and sp in agg[b]["splits"]:
                mwu[sp][f"{a}_vs_{b}"] = _mwu(
                    agg[a]["splits"][sp]["flip_rate_ho24"].get("per_seed", []),
                    agg[b]["splits"][sp]["flip_rate_ho24"].get("per_seed", []),
                )

    summary = {"task": args.task, "answer_words": answer_words, "aggregate": agg, "mwu_flip_ho24": mwu}
    sum_path = os.path.join(args.out, "summary.json")
    with open(sum_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"[kway] wrote summary -> {sum_path}")

    if args.bucket_out:
        try:
            from bucket_io import sync_to_bucket

            sync_to_bucket(args.out, args.bucket_out)
        except Exception as e:
            print(f"[warn] final bucket sync failed: {e}", flush=True)


if __name__ == "__main__":
    main()
