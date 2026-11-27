"""S7: 8-seed Unsupervised TopK SAE & Jacobian Lens Triangulation on existing
augmented_s0..s7 and adversarial_s0..s7 checkpoints (GPU 7).

Evaluates:
  1. TopK SAE (dict=2048, topk=16) fitted at Layer 1 and Layer 4 on the answer-position
     pre-norm residual stream across all 8 augmented seeds:
       - Reconstruction variance explained (R^2)
       - Max |cosine| of unsupervised SAE dictionary directions with the causal flip
         direction (mean yes-pred minus no-pred within flipped clusters), compared against
         PCA top-20 max |cosine| and max-of-2048 random unit directions!
  2. First-order Jacobian lens across all 8 augmented seeds (L0..L5):
       - Within-cluster lens-margin divergence on flip vs non-flip clusters, ratio,
         and point-biserial correlation with cluster flipping.
"""
from __future__ import annotations

import os
import time
from collections import Counter, defaultdict
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from common import (
    BM_ROOT,
    OUT_ROOT,
    NanoDataset,
    build_model,
    build_split_examples,
    collate,
    load_caches,
    save_json,
    summary_stats,
)


class TopKSAE(nn.Module):
    def __init__(self, d, m=2048, k=16):
        super().__init__()
        self.k = k
        self.b_pre = nn.Parameter(torch.zeros(d))
        self.enc = nn.Linear(d, m)
        self.dec = nn.Linear(m, d, bias=False)

    def forward(self, x):
        z = self.enc(x - self.b_pre)
        topv, topi = z.topk(self.k, dim=-1)
        zk = torch.zeros_like(z).scatter_(-1, topi, F.relu(topv))
        return self.dec(zk) + self.b_pre, zk

    @torch.no_grad()
    def normalize_decoder(self):
        self.dec.weight.data = F.normalize(self.dec.weight.data, dim=0)


def fit_sae_and_score(acts_layer, cids, preds, m_dict=2048, k_top=16, steps=2500, seed=0, device="cuda"):
    torch.manual_seed(seed)
    X = acts_layer.to(device)
    mu, sd = X.mean(0), X.std(0) + 1e-6
    Xn = (X - mu) / sd

    sae = TopKSAE(X.shape[1], m_dict, k_top).to(device)
    sae.b_pre.data = Xn.mean(0).clone()
    opt = torch.optim.Adam(sae.parameters(), lr=1e-3)
    n = Xn.shape[0]
    for step in range(steps):
        gidx = torch.randint(0, n, (512,), device=device)
        recon, _ = sae(Xn[gidx])
        loss = F.mse_loss(recon, Xn[gidx])
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 500 == 0:
            sae.normalize_decoder()
    sae.normalize_decoder()
    sae.eval()
    with torch.no_grad():
        rec_all, _ = sae(Xn)
        r2 = float(1.0 - F.mse_loss(rec_all, Xn) / (Xn.var() + 1e-8))
        # Decoder directions mapped back to standardized space Xn
        feat_dirs = F.normalize(sae.dec.weight.detach(), dim=0).T.cpu().numpy()  # [m, d]

    # Causal flip direction in standardized space Xn (oriented yes minus no so signs don't cancel!)
    Xn_np = Xn.cpu().numpy()
    by_c = defaultdict(list)
    for i, (c, pr) in enumerate(zip(cids, preds)):
        by_c[int(c)].append((i, int(pr)))
    diffs_signed = []
    diffs_maj = []
    for c, items in by_c.items():
        ps = [pr for _, pr in items]
        if len(set(ps)) < 2:
            continue
        i_yes = next(i for i, pr in items if pr == 1)
        i_no = next(i for i, pr in items if pr == 0)
        diffs_signed.append(Xn_np[i_yes] - Xn_np[i_no])
        maj = Counter(ps).most_common(1)[0][0]
        id_d = next(i for i, pr in items if pr == maj)
        id_t = next(i for i, pr in items if pr != maj)
        diffs_maj.append(Xn_np[id_d] - Xn_np[id_t])

    # Top-1 SVD direction of signed flip differences (sign-invariant causal axis)
    Dmat = np.stack(diffs_signed, axis=0)
    _, _, Vt_flip = np.linalg.svd(Dmat, full_matrices=False)
    fdir_svd = Vt_flip[0]
    fdir_svd = fdir_svd / (np.linalg.norm(fdir_svd) + 1e-8)

    fdir_maj = np.mean(diffs_maj, axis=0)
    fdir_maj = fdir_maj / (np.linalg.norm(fdir_maj) + 1e-8)

    # Unsupervised PCA baseline on Xn
    Xc = Xn_np - Xn_np.mean(0)
    _, _, Vt_pca = np.linalg.svd(Xc, full_matrices=False)
    pca20 = Vt_pca[:20]

    # Best-of-2048 random unit directions null (fair multiple-comparisons baseline matching dict size!)
    rng = np.random.default_rng(seed + 999)
    R = rng.standard_normal((m_dict, X.shape[1]))
    R = R / (np.linalg.norm(R, axis=1, keepdims=True) + 1e-8)

    return {
        "r2": r2,
        "n_flip_clusters": len(diffs_signed),
        "sae_max_cos_svd_dir": float(np.max(np.abs(feat_dirs @ fdir_svd))),
        "pca20_max_cos_svd_dir": float(np.max(np.abs(pca20 @ fdir_svd))),
        "rand2048_max_cos_svd_dir": float(np.max(np.abs(R @ fdir_svd))),
        "rand_mean_cos_svd_dir": float(np.mean(np.abs(R @ fdir_svd))),
        "sae_max_cos_maj_dir": float(np.max(np.abs(feat_dirs @ fdir_maj))),
        "pca20_max_cos_maj_dir": float(np.max(np.abs(pca20 @ fdir_maj))),
        "rand2048_max_cos_maj_dir": float(np.max(np.abs(R @ fdir_maj))),
    }


def run_jacobian_lens(model, ds, cids, preds, n_fit=256, device="cuda"):
    depth = model.cfg.depth
    dim = model.cfg.dim
    Jsum = [torch.zeros(dim, device=device) for _ in range(depth)]
    Hsum = [torch.zeros(dim, device=device) for _ in range(depth)]
    msum, n = 0.0, 0

    captured = {}
    handles = []
    for L in range(depth):
        def mk(L):
            def hook(mod, inp, out):
                hs = out[0] if isinstance(out, tuple) else out
                hs.retain_grad()
                captured[L] = hs
            return hook
        handles.append(model.gemma.layers[L].register_forward_hook(mk(L)))

    # Fit Jacobian on first n_fit items in batched gradient mode (chunk=32)
    model.eval()
    for lo in range(0, min(n_fit, len(ds)), 32):
        hi = min(lo + 32, min(n_fit, len(ds)))
        B = hi - lo
        ui = ds.img_idx[lo:hi]
        v = ds.uniq_vis[ui].float()
        g = ds.uniq_gnd[ui]
        toks = ds.tokens[lo:hi]
        ap = ds.ans_pos[lo:hi]
        model.zero_grad(set_to_none=True)
        captured.clear()
        logits, _ = model(v, toks, ap, ground=g)
        margins = logits[:, 1] - logits[:, 0]
        margins.sum().backward()
        ai = ap + model.n_img
        ar = torch.arange(B, device=device)
        for L in range(depth):
            Jsum[L] += captured[L].grad[ar, ai].detach().sum(0)
            Hsum[L] += captured[L][ar, ai].detach().sum(0)
        msum += float(margins.detach().sum().item())
        n += B
    for h in handles:
        h.remove()

    J = [Jsum[L] / n for L in range(depth)]
    Hbar = [Hsum[L] / n for L in range(depth)]
    mbar = msum / n

    # Read lens margins across entire ds in VRAM batches
    cap_eval = {}
    handles = []
    for L in range(depth):
        def mk(L):
            def hook(mod, inp, out):
                cap_eval[L] = (out[0] if isinstance(out, tuple) else out).detach()
            return hook
        handles.append(model.gemma.layers[L].register_forward_hook(mk(L)))

    lm_rows = []
    with torch.no_grad():
        for lo in range(0, len(ds), 2048):
            hi = min(lo + 2048, len(ds))
            B = hi - lo
            ui = ds.img_idx[lo:hi]
            cap_eval.clear()
            model(ds.uniq_vis[ui].float(), ds.tokens[lo:hi], ds.ans_pos[lo:hi], ground=ds.uniq_gnd[ui])
            ai = ds.ans_pos[lo:hi] + model.n_img
            ar = torch.arange(B, device=device)
            pl = []
            for L in range(depth):
                h = cap_eval[L][ar, ai]
                lm = mbar + ((h - Hbar[L]) * J[L]).sum(-1)
                pl.append(lm.cpu().numpy())
            lm_rows.append(np.stack(pl, axis=1))
    for h in handles:
        h.remove()
    LM = np.concatenate(lm_rows, axis=0)  # [N, depth]

    by_c_lm = defaultdict(list)
    by_c_p = defaultdict(list)
    for c, pr, row in zip(cids, preds, LM):
        by_c_lm[int(c)].append(row)
        by_c_p[int(c)].append(int(pr))

    flips = {c: len(set(ps)) > 1 for c, ps in by_c_p.items()}
    c_list = sorted(by_c_lm.keys())
    c_div = {c: np.stack(by_c_lm[c], axis=0).std(axis=0) for c in c_list}
    div_flip = np.mean([c_div[c] for c in c_list if flips[c]], axis=0)
    div_noflip = np.mean([c_div[c] for c in c_list if not flips[c]], axis=0)
    ratio = div_flip / (div_noflip + 1e-9)
    y = np.array([1.0 if flips[c] else 0.0 for c in c_list])
    pb = [float(np.corrcoef([c_div[c][L] for c in c_list], y)[0, 1]) for L in range(depth)]
    return {
        "div_flip": div_flip.tolist(),
        "div_noflip": div_noflip.tolist(),
        "ratio": ratio.tolist(),
        "point_biserial": pb,
    }


def main():
    t0 = time.time()
    idx, tok, feats, pc = load_caches()
    gdim = pc["pooled"].shape[1]
    ex_v, _, _, _, _ = build_split_examples(idx, "val", max_clusters=1500)
    ds = NanoDataset(ex_v, tok, feats, pooled=pc)
    print(f"[S7] ready in {time.time()-t0:.1f}s ({len(ds)} examples)", flush=True)

    per_seed = {}
    for s in range(8):
        ts = time.time()
        ck = os.path.join(BM_ROOT, f"results_transfer_grid/B/augmented_s{s}/model.pt")
        m = build_model(tok, ck, ground_dim=gdim)

        # Capture raw pre-norm activations at L1 and L4
        cap = {}
        handles = []
        for L in [1, 4]:
            def mk(L):
                def hook(mod, inp, out):
                    cap[L] = (out[0] if isinstance(out, tuple) else out).detach()
                return hook
            handles.append(m.gemma.layers[L].register_forward_hook(mk(L)))

        acts_L1, acts_L4, preds = [], [], []
        with torch.no_grad():
            for lo in range(0, len(ds), 2048):
                hi = min(lo + 2048, len(ds))
                B = hi - lo
                ui = ds.img_idx[lo:hi]
                cap.clear()
                lg, _ = m(ds.uniq_vis[ui].float(), ds.tokens[lo:hi], ds.ans_pos[lo:hi], ground=ds.uniq_gnd[ui])
                ai = ds.ans_pos[lo:hi] + m.n_img
                ar = torch.arange(B, device="cuda")
                acts_L1.append(cap[1][ar, ai].cpu())
                acts_L4.append(cap[4][ar, ai].cpu())
                preds.extend(lg.argmax(-1).cpu().tolist())
        cids = ds.clusters_np.tolist()
        for h in handles:
            h.remove()
        A1 = torch.cat(acts_L1, dim=0)
        A4 = torch.cat(acts_L4, dim=0)

        sae_L1 = fit_sae_and_score(A1, cids, preds, seed=s)
        sae_L4 = fit_sae_and_score(A4, cids, preds, seed=s + 10)
        jlens = run_jacobian_lens(m, ds, cids, preds)
        per_seed[f"s{s}"] = {"sae_L1": sae_L1, "sae_L4": sae_L4, "jlens": jlens}
        print(
            f"[S7] s{s} ({time.time()-ts:.1f}s) L4_R2={sae_L4['r2']:.3f} "
            f"L4_cos_svd={sae_L4['sae_max_cos_svd_dir']:.3f} (pca={sae_L4['pca20_max_cos_svd_dir']:.3f}, randMax={sae_L4['rand2048_max_cos_svd_dir']:.3f}) "
            f"jlens_ratio_L0={jlens['ratio'][0]:.2f} pb_L4={jlens['point_biserial'][4]:.2f}",
            flush=True,
        )

    agg = {
        "sae_L1": {k: summary_stats([per_seed[f"s{s}"]["sae_L1"][k] for s in range(8)]) for k in per_seed["s0"]["sae_L1"]},
        "sae_L4": {k: summary_stats([per_seed[f"s{s}"]["sae_L4"][k] for s in range(8)]) for k in per_seed["s0"]["sae_L4"]},
        "jlens": {
            k: [summary_stats([per_seed[f"s{s}"]["jlens"][k][L] for s in range(8)]) for L in range(6)]
            for k in ["div_flip", "div_noflip", "ratio", "point_biserial"]
        },
    }
    save_json({"aggregate": agg, "per_seed": per_seed}, os.path.join(OUT_ROOT, "s7_sae_jlens_8seed.json"))


if __name__ == "__main__":
    main()
