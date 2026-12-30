"""Metrics for the NanoVLM: flip rate, accuracy, grounding gap, layer-wise
dispersion. Mirrors the toy's metrics (same flip-rate definition) but reads the
[B,256,1152] vision features and the n_img offset for the ANS position.
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np
import torch
from torch.utils.data import DataLoader

from babygemma.dataset import collate


@torch.no_grad()
def predict(model, dataset, device, batch_size=256, zero_vision=False):
    model.eval()
    loader = DataLoader(dataset, batch_size=batch_size, collate_fn=collate)
    preds, answers, clusters, phen = [], [], [], []
    for b in loader:
        vis = b["vision"].to(device)
        gnd = b["ground"].to(device) if "ground" in b else None
        if zero_vision:
            vis = torch.zeros_like(vis)
            if gnd is not None:
                gnd = torch.zeros_like(gnd)   # ablate the grounding token too
        kw = {"ground": gnd} if getattr(model, "use_ground", False) else {}
        logits, _ = model(vis, b["tokens"].to(device), b["ans_pos"].to(device), **kw)
        preds.extend(logits.argmax(-1).cpu().tolist())
        answers.extend(b["answer"].tolist())
        clusters.extend(b["cluster_id"].tolist())
        phen.extend(b["phenomenon"])
    return preds, answers, clusters, phen


def accuracy(preds, answers):
    return float(np.mean([p == a for p, a in zip(preds, answers)])) if preds else 0.0


def flip_rate(preds, clusters):
    by = defaultdict(list)
    for p, c in zip(preds, clusters):
        by[c].append(p)
    if not by:
        return 0.0
    return float(np.mean([len(set(ps)) > 1 for ps in by.values()]))


def flip_labels(preds, clusters):
    by = defaultdict(list)
    for p, c in zip(preds, clusters):
        by[c].append(p)
    return {c: len(set(ps)) > 1 for c, ps in by.items()}


@torch.no_grad()
def layerwise_dispersion(model, dataset, device, batch_size=256):
    model.eval()
    loader = DataLoader(dataset, batch_size=batch_size, collate_fn=collate)
    per_layer = defaultdict(lambda: defaultdict(list))
    for b in loader:
        idx = (b["ans_pos"] + model.n_img).to(device)
        kw = {"ground": b["ground"].to(device)} if getattr(model, "use_ground", False) else {}
        _, acts = model(b["vision"].to(device), b["tokens"].to(device),
                        b["ans_pos"].to(device), capture=True, **kw)
        B = b["tokens"].shape[0]
        for li, h in enumerate(acts):
            vecs = h[torch.arange(B, device=device), idx].cpu().numpy()
            for j in range(B):
                per_layer[li][int(b["cluster_id"][j])].append(vecs[j])
    out = {}
    for li, clusters in per_layer.items():
        out[li] = {cid: _mpcd(np.stack(v)) for cid, v in clusters.items()}
    return out


def _mpcd(mat):
    if mat.shape[0] < 2:
        return 0.0
    n = mat / (np.linalg.norm(mat, axis=1, keepdims=True) + 1e-8)
    sim = n @ n.T
    iu = np.triu_indices(mat.shape[0], k=1)
    return float(np.mean(1.0 - sim[iu]))


def point_biserial(disp_by_cluster, flips):
    xs, ys = [], []
    for cid, d in disp_by_cluster.items():
        if cid in flips:
            xs.append(d)
            ys.append(1.0 if flips[cid] else 0.0)
    if len(set(ys)) < 2 or np.std(xs) == 0:
        return 0.0
    return float(np.corrcoef(xs, ys)[0, 1])


# ---------------------------------------------------------------------------
# K-way uncertainty, flip-detection, and runner-up capture metrics
# ---------------------------------------------------------------------------

@torch.no_grad()
def predict_logits(model, dataset, device, batch_size=256, zero_vision=False):
    """Return (logits [N, K] float32 ndarray, answers, clusters, phenomena)."""
    model.eval()
    loader = DataLoader(dataset, batch_size=batch_size, collate_fn=collate)
    all_logits, answers, clusters, phen = [], [], [], []
    for b in loader:
        vis = b["vision"].to(device)
        gnd = b["ground"].to(device) if "ground" in b else None
        if zero_vision:
            vis = torch.zeros_like(vis)
            if gnd is not None:
                gnd = torch.zeros_like(gnd)
        kw = {"ground": gnd} if getattr(model, "use_ground", False) else {}
        logits, _ = model(vis, b["tokens"].to(device), b["ans_pos"].to(device), **kw)
        all_logits.append(logits.detach().float().cpu().numpy())
        answers.extend(b["answer"].tolist())
        clusters.extend(b["cluster_id"].tolist())
        phen.extend(b["phenomenon"])
    arr = np.concatenate(all_logits, axis=0) if all_logits else np.zeros((0, 0), dtype=np.float32)
    return arr, answers, clusters, phen


def _softmax_np(logits: np.ndarray) -> np.ndarray:
    z = np.asarray(logits, dtype=np.float64)
    z = z - np.max(z, axis=-1, keepdims=True)
    e = np.exp(np.clip(z, -60.0, 60.0))
    return e / np.sum(e, axis=-1, keepdims=True)


def top2_margin(logits: np.ndarray) -> np.ndarray:
    """Top-2 logit margin m_12 = z_(1) - z_(2) >= 0."""
    z = np.asarray(logits, dtype=np.float64)
    part = np.sort(z, axis=-1)
    return part[..., -1] - part[..., -2]


def predictive_entropy(logits: np.ndarray) -> np.ndarray:
    """Shannon entropy H(softmax(z)) in nats."""
    p = _softmax_np(logits)
    return -np.sum(p * np.log(np.clip(p, 1e-12, 1.0)), axis=-1)


def max_prob(logits: np.ndarray) -> np.ndarray:
    """Maximum softmax probability p_(1)."""
    return np.max(_softmax_np(logits), axis=-1)


def margin_prob(logits: np.ndarray) -> np.ndarray:
    """Top-2 probability margin p_(1) - p_(2)."""
    p = _softmax_np(logits)
    part = np.sort(p, axis=-1)
    return part[..., -1] - part[..., -2]


def runner_up_capture_rate(logits: np.ndarray, clusters, orig_mask=None) -> dict:
    """Among clusters that flip relative to their canonical/first phrasing, compute
    the fraction of flipped items whose predicted class equals the canonical runner-up c_2."""
    z = np.asarray(logits, dtype=np.float64)
    preds = np.argmax(z, axis=-1)
    order = np.argsort(z, axis=-1)
    top1 = order[:, -1]
    top2 = order[:, -2]

    by_cluster: dict[int, list[int]] = defaultdict(list)
    for i, c in enumerate(clusters):
        by_cluster[int(c)].append(i)

    n_flipped_clusters = 0
    n_flipped_items = 0
    n_captured = 0
    for c, idxs in by_cluster.items():
        if orig_mask is not None:
            orig_candidates = [i for i in idxs if orig_mask[i]]
            ref = orig_candidates[0] if orig_candidates else idxs[0]
        else:
            ref = idxs[0]
        c1, c2 = int(top1[ref]), int(top2[ref])
        flipped = [i for i in idxs if i != ref and int(preds[i]) != c1]
        if flipped:
            n_flipped_clusters += 1
            for i in flipped:
                n_flipped_items += 1
                if int(preds[i]) == c2:
                    n_captured += 1
    rate = float(n_captured / n_flipped_items) if n_flipped_items > 0 else float("nan")
    return {
        "runner_up_capture": rate,
        "n_flipped_clusters": n_flipped_clusters,
        "n_flipped_items": n_flipped_items,
        "n_captured": n_captured,
    }


def safe_auroc(scores, y) -> float:
    """AUROC where HIGHER score predicts y == 1 (tie-aware Mann-Whitney formula)."""
    s = np.asarray(scores, dtype=np.float64)
    yt = np.asarray(y, dtype=np.int64)
    mask = np.isfinite(s)
    s, yt = s[mask], yt[mask]
    n_pos = int(np.sum(yt == 1))
    n_neg = int(np.sum(yt == 0))
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(s, kind="mergesort")
    s_sorted = s[order]
    ranks = np.empty_like(s_sorted, dtype=np.float64)
    i = 0
    n = len(s_sorted)
    while i < n:
        j = i + 1
        while j < n and s_sorted[j] == s_sorted[i]:
            j += 1
        ranks[i:j] = 0.5 * (i + 1 + j)
        i = j
    yt_sorted = yt[order]
    rank_sum_pos = float(np.sum(ranks[yt_sorted == 1]))
    return float((rank_sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def safe_auprc(scores, y) -> float:
    """Average precision (AUPRC) where HIGHER score predicts y == 1 (tie-aware)."""
    s = np.asarray(scores, dtype=np.float64)
    yt = np.asarray(y, dtype=np.int64)
    mask = np.isfinite(s)
    s, yt = s[mask], yt[mask]
    n_pos = int(np.sum(yt == 1))
    if n_pos == 0 or n_pos == len(yt):
        return float("nan")
    order = np.argsort(-s, kind="mergesort")
    s_sorted = s[order]
    yt_sorted = yt[order]
    # group ties at the same score threshold (matches sklearn average_precision_score)
    distinct = np.where(np.diff(s_sorted) != 0)[0]
    thr_idxs = np.r_[distinct, len(yt_sorted) - 1]
    tps = np.cumsum(yt_sorted)[thr_idxs]
    fps = (1 + thr_idxs) - tps
    prec = tps / np.maximum(tps + fps, 1)
    rec = tps / n_pos
    prev_rec = np.r_[0.0, rec[:-1]]
    return float(np.sum((rec - prev_rec) * prec))


def fpr_at_tpr(scores, y, target_tpr: float = 0.95) -> float:
    """Minimum FPR achieved at TPR >= target_tpr (HIGHER score predicts y == 1)."""
    s = np.asarray(scores, dtype=np.float64)
    yt = np.asarray(y, dtype=np.int64)
    mask = np.isfinite(s)
    s, yt = s[mask], yt[mask]
    n_pos = int(np.sum(yt == 1))
    n_neg = int(np.sum(yt == 0))
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(-s, kind="mergesort")
    s_sorted = s[order]
    yt_sorted = yt[order]
    distinct = np.where(np.diff(s_sorted) != 0)[0]
    thr_idxs = np.r_[distinct, len(yt_sorted) - 1]
    tps = np.cumsum(yt_sorted)[thr_idxs]
    fps = (1 + thr_idxs) - tps
    tprs = tps / n_pos
    fprs = fps / n_neg
    valid = np.where(tprs >= target_tpr)[0]
    if len(valid) == 0:
        return 1.0
    return float(fprs[valid[0]])
