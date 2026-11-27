"""Shared utilities for the 2026-11-27 FlipLens strengthening experiment suite.

Uses VRAM-resident deduplicated image tensors + string-deduplicated tokenization
(`FastDataset`, exported as `NanoDataset` for drop-in compatibility) so 25-checkpoint
sweeps run in seconds on A100-80GB GPUs with zero CPU/disk bottleneck.
"""
from __future__ import annotations

import json
import os
import random
import sys
from collections import defaultdict

sys.path.insert(0, "/home/bsada1/babymedgemma/src")
os.environ.setdefault("NANO_INDEX", "/home/bsada1/babymedgemma/data/index_transfer.json")
os.environ.setdefault("NANO_FEATS", "/home/bsada1/babymedgemma/cache/transfer_feats.pt")
os.environ.setdefault("NANO_POOLED", "/home/bsada1/babymedgemma/cache/transfer_pooled.pt")
os.environ.setdefault("NANO_GEMMA_TOK", "1")
os.environ.setdefault("NANO_MAXLEN", "20")

import numpy as np
import torch
from scipy import stats
from sklearn.metrics import roc_auc_score

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

from babygemma.data_index import build_index
from babygemma.dataset import ANSWER_STOI, Ex, build_tokenizer, collate
from babygemma.gemma_model import BabyGemmaVLM

BM_ROOT = "/home/bsada1/babymedgemma"
OUT_ROOT = "/home/bsada1/babymedgemma/results_strengthen_2026-11-27"
PHENOMENA = [
    "lexical_substitution",
    "syntactic_restructuring",
    "scope_quantification",
    "specificity_modulation",
]


class _IdRot(torch.nn.Module):
    def __init__(self, base):
        super().__init__()
        self.base = base

    def forward(self, x, position_ids):
        cos, sin = self.base(x, position_ids)
        return torch.ones_like(cos), torch.zeros_like(sin)


class NoPEVLM(BabyGemmaVLM):
    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.gemma.rotary_emb = _IdRot(self.gemma.rotary_emb)
        if hasattr(self.gemma, "rotary_emb_local"):
            self.gemma.rotary_emb_local = _IdRot(self.gemma.rotary_emb_local)


class FastDataset:
    """Deduplicates unique images onto GPU fp16 VRAM and unique texts onto GPU int64
    once at construction time. Supports both fast batched GPU forward passes and
    single-item indexing `ds[i]`."""

    def __init__(self, examples: list[Ex], tok, feats, pooled=None, device="cuda"):
        self.examples = examples
        self.device = device
        n = len(examples)

        # Deduplicate image paths & gather in sorted cache index order for sequential read
        uniq_paths = sorted({e.image_path for e in examples}, key=lambda p: feats["index"].get(p, -1))
        path_to_u = {p: i for i, p in enumerate(uniq_paths)}
        f_indices = [feats["index"].get(p, -1) for p in uniq_paths]

        vis_list = []
        f_tensor = feats["feats"]
        for fi in f_indices:
            if fi >= 0:
                vis_list.append(f_tensor[fi].to(torch.float16))
            else:
                vis_list.append(torch.zeros((256, 1152), dtype=torch.float16))
        self.uniq_vis = torch.stack(vis_list, dim=0).to(device)  # [U, 256, 1152] fp16 in VRAM

        if pooled is not None:
            gdim = pooled["pooled"].shape[1]
            p_tensor = pooled["pooled"]
            g_list = []
            for p in uniq_paths:
                gi = pooled["index"].get(p, -1)
                g_list.append(p_tensor[gi].to(torch.float32) if gi >= 0 else torch.zeros(gdim, dtype=torch.float32))
            self.uniq_gnd = torch.stack(g_list, dim=0).to(device)  # [U, 1152] fp32 in VRAM
        else:
            self.uniq_gnd = torch.zeros((len(uniq_paths), 1), dtype=torch.float32, device=device)

        self.img_idx = torch.tensor([path_to_u[e.image_path] for e in examples], dtype=torch.long, device=device)

        # Deduplicate strings (~686 unique strings max!) for instant zero-vision evaluation
        uniq_texts = sorted({e.text for e in examples})
        text_to_ti = {t: i for i, t in enumerate(uniq_texts)}
        text_enc = [tok.encode(t) for t in uniq_texts]
        self.uniq_tokens = torch.tensor([te[0] for te in text_enc], dtype=torch.long, device=device)
        self.uniq_ans_pos = torch.tensor([te[1] for te in text_enc], dtype=torch.long, device=device)
        self.text_idx = np.array([text_to_ti[e.text] for e in examples], dtype=np.int64)
        t_idx_gpu = torch.from_numpy(self.text_idx).to(device)
        self.tokens = self.uniq_tokens[t_idx_gpu]
        self.ans_pos = self.uniq_ans_pos[t_idx_gpu]
        self.answers_np = np.array([ANSWER_STOI[e.answer] for e in examples], dtype=np.int64)
        self.clusters_np = np.array([e.cluster_id for e in examples], dtype=np.int64)
        self.phenomena = [e.phenomenon or "original" for e in examples]

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, i):
        ui = int(self.img_idx[i].item())
        return {
            "vision": self.uniq_vis[ui].float().cpu(),
            "ground": self.uniq_gnd[ui].float().cpu(),
            "tokens": self.tokens[i].cpu(),
            "ans_pos": int(self.ans_pos[i].item()),
            "answer": int(self.answers_np[i]),
            "cluster_id": int(self.clusters_np[i]),
            "phenomenon": self.phenomena[i],
        }


# Export FastDataset as NanoDataset so all scripts get VRAM acceleration automatically
NanoDataset = FastDataset


def load_caches():
    feat_path = os.environ["NANO_FEATS"]
    pool_path = os.environ["NANO_POOLED"]
    try:
        df = torch.load(feat_path, map_location="cpu", mmap=True, weights_only=False)
    except TypeError:
        df = torch.load(feat_path, map_location="cpu")
    try:
        dp = torch.load(pool_path, map_location="cpu", mmap=True, weights_only=False)
    except TypeError:
        dp = torch.load(pool_path, map_location="cpu")
    feats = {"index": {p: i for i, p in enumerate(df["paths"])}, "feats": df["feats"]}
    pooled = {"index": {p: i for i, p in enumerate(dp["paths"])}, "pooled": dp["pooled"]}
    idx = build_index()
    tok = build_tokenizer(idx)
    return idx, tok, feats, pooled


def build_model(tok, ckpt_path, dim=384, depth=6, use_ground=True, nope=False, ground_dim=1152, device="cuda"):
    cls = NoPEVLM if nope else BabyGemmaVLM
    m = cls(
        vocab_size=len(tok),
        dim=dim,
        depth=depth,
        max_len=tok.max_len,
        yes_id=tok.stoi["yes"],
        no_id=tok.stoi["no"],
        use_ground=use_ground,
        ground_dim=ground_dim,
    ).to(device)
    sd = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    missing, unexpected = m.load_state_dict(sd, strict=False)
    missing = [k for k in missing if "rotary" not in k]
    assert not missing and not unexpected, f"Mismatch loading {ckpt_path}: {missing[:3]} / {unexpected[:3]}"
    m.eval()
    return m


def safe_auc(scores, labels):
    y = np.asarray(labels)
    s = np.asarray(scores)
    if len(set(y.tolist())) < 2:
        return float("nan")
    return float(roc_auc_score(y, s))


def summary_stats(vals, n_boot=10000, seed=0):
    arr = np.asarray([v for v in vals if v is not None and not np.isnan(v)], dtype=float)
    if len(arr) == 0:
        return {"n": 0, "mean": None, "std": None, "ci95": [None, None], "per_seed": []}
    if len(arr) == 1:
        v = float(arr[0])
        return {"n": 1, "mean": v, "std": 0.0, "ci95": [v, v], "per_seed": [v]}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = arr[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {
        "n": int(len(arr)),
        "mean": float(arr.mean()),
        "std": float(arr.std(ddof=1)),
        "ci95": [float(lo), float(hi)],
        "min": float(arr.min()),
        "max": float(arr.max()),
        "per_seed": [float(x) for x in arr],
    }


def mwu_cliff(a, b):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    p = float(stats.mannwhitneyu(a, b, alternative="two-sided").pvalue)
    n = len(a) * len(b)
    delta = float((sum(x > y for x in a for y in b) - sum(x < y for x in a for y in b)) / n)
    return {"p": p, "cliffs_delta": delta}


def cluster_and_pairwise_flip(preds, clusters):
    by = defaultdict(list)
    for p, c in zip(preds, clusters):
        by[int(c)].append(int(p))
    if not by:
        return 0.0, 0.0
    c_flips = []
    pair_disagree = 0
    pair_total = 0
    for ps in by.values():
        k = len(ps)
        n1 = sum(ps)
        n0 = k - n1
        c_flips.append(1.0 if (n0 > 0 and n1 > 0) else 0.0)
        if k >= 2:
            pair_disagree += n0 * n1
            pair_total += k * (k - 1) // 2
    return float(np.mean(c_flips)), (float(pair_disagree / pair_total) if pair_total else 0.0)


def orig_vs_subset_flip(preds, clusters, is_orig, subset_mask):
    orig_pred = {}
    sub_preds = defaultdict(list)
    for p, c, o, m in zip(preds, clusters, is_orig, subset_mask):
        c = int(c)
        if o:
            orig_pred[c] = int(p)
        elif m:
            sub_preds[c].append(int(p))
    any_f, pw_f = [], []
    for c, op in orig_pred.items():
        sp = sub_preds.get(c, [])
        if not sp:
            continue
        diffs = [1.0 if x != op else 0.0 for x in sp]
        any_f.append(1.0 if any(diffs) else 0.0)
        pw_f.extend(diffs)
    return (float(np.mean(any_f)) if any_f else 0.0), (float(np.mean(pw_f)) if pw_f else 0.0)


def dispersion_ratio(margins, clusters):
    by = defaultdict(list)
    for m, c in zip(margins, clusters):
        by[int(c)].append(float(m))
    within = [np.std(v) for v in by.values() if len(v) > 1]
    between = np.std([np.mean(v) for v in by.values()])
    return float(np.mean(within) / (between + 1e-8))


@torch.no_grad()
def forward_dataset(model, ds: FastDataset, batch_size=2048, zero_vision=False, device="cuda"):
    if zero_vision:
        # Exact deduplicated evaluation over the ~14..686 unique strings!
        ut = ds.uniq_tokens
        uap = ds.uniq_ans_pos
        U = ut.shape[0]
        zv = torch.zeros((U, 256, 1152), dtype=torch.float32, device=device)
        zg = torch.zeros((U, ds.uniq_gnd.shape[1]), dtype=torch.float32, device=device)
        kw = {"ground": zg} if getattr(model, "use_ground", False) else {}
        lg, _ = model(zv, ut, uap, **kw)
        umarg = (lg[:, 1] - lg[:, 0]).float().cpu().numpy()
        upred = lg.argmax(-1).cpu().numpy()
        return umarg[ds.text_idx], upred[ds.text_idx], ds.answers_np.copy(), ds.clusters_np.copy()

    n = len(ds)
    marg, pred = [], []
    for lo in range(0, n, batch_size):
        hi = min(lo + batch_size, n)
        ui = ds.img_idx[lo:hi]
        v = ds.uniq_vis[ui].float()
        g = ds.uniq_gnd[ui]
        kw = {"ground": g} if getattr(model, "use_ground", False) else {}
        lg, _ = model(v, ds.tokens[lo:hi], ds.ans_pos[lo:hi], **kw)
        marg.append((lg[:, 1] - lg[:, 0]).float().cpu().numpy())
        pred.append(lg.argmax(-1).cpu().numpy())
    return np.concatenate(marg), np.concatenate(pred), ds.answers_np.copy(), ds.clusters_np.copy()


def build_split_examples(idx, split, max_clusters=0, originals_only=False, sample_seed=0):
    rows = [r for r in idx if r["split"] == split]
    if max_clusters and len(rows) > max_clusters:
        rows = random.Random(sample_seed).sample(rows, max_clusters)
    ex, questions, is_orig, is_heldout, phens = [], [], [], [], []
    for c, r in enumerate(rows):
        ex.append(Ex(r["image_path"], r["question"], r["answer"], "original", c))
        questions.append(r["question"])
        is_orig.append(True)
        is_heldout.append(False)
        phens.append("original")
        if not originals_only:
            for p in r["paraphrases"]:
                ex.append(Ex(r["image_path"], p["text"], r["answer"], p.get("phenomenon"), c))
                questions.append(r["question"])
                is_orig.append(False)
                is_heldout.append(p.get("para_split") == "heldout")
                phens.append(p.get("phenomenon", "unknown"))
    return ex, np.array(questions), np.array(is_orig), np.array(is_heldout), np.array(phens)


def save_json(obj, path):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)
    print(f"[saved] {path}", flush=True)
