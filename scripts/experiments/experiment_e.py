"""Experiment E: causal patching on real chest X-rays (FlipLens / baby-MedGemma).

Supports:
  1. Answer-position (`ans_pos`) full activation transplant per decoder layer using
     exact pre-norm forward hooks on `model.gemma.layers[L]` (avoiding the post-RMSNorm
     `hidden_states[-1]` scale mismatch at the final layer), with a non-flip-cluster
     disruption control.
  2. Cross-cluster held-out low-rank subspace patching (`--ranks 1 4`), fitting an
     orthonormal SVD basis U_r on a 50% discovery split of flipped clusters and
     evaluating flip restoration on the disjoint 50% held-out test split against
     dimension-matched random orthonormal subspaces.
"""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter, defaultdict

import numpy as np
import torch

from babygemma import metrics as Mx
from babygemma.training import train_model


def _one(ds, i, device):
    it = ds[i]
    return (
        it["vision"].unsqueeze(0).to(device),
        it["tokens"].unsqueeze(0).to(device),
        torch.tensor([it["ans_pos"]], device=device),
        it["ground"].unsqueeze(0).to(device),
    )


@torch.no_grad()
def _capture_prenorm(model, vis, tok, ap, ground=None):
    layers = model.gemma.layers if hasattr(model, "gemma") else model.blocks
    raw = {}
    handles = []
    for L in range(len(layers)):
        def mk(L):
            def hook(mod, inp, out):
                hs = out[0] if isinstance(out, tuple) else out
                raw[L] = hs.detach().clone()
            return hook
        handles.append(layers[L].register_forward_hook(mk(L)))
    try:
        kw = {"ground": ground} if getattr(model, "use_ground", False) else {}
        logits, _ = model(vis, tok, ap, capture=False, **kw)
    finally:
        for h in handles:
            h.remove()
    return logits, [raw[L] for L in range(len(layers))]


@torch.no_grad()
def _patch_pred(model, vis, tok, ap, layer, donor_vec, ai_t, basis=None, ground=None):
    seq = model.n_img + model.cfg.max_len
    donor = torch.zeros(1, seq, model.cfg.dim, device=vis.device)
    donor[0, ai_t] = donor_vec
    spec = {"layer": layer, "donor": donor, "positions": "ans"}
    if basis is not None:
        spec["basis"] = basis
    kw = {"ground": ground} if getattr(model, "use_ground", False) else {}
    logits, _ = model(vis, tok, ap, patch=spec, **kw)
    return int(logits.argmax(-1))


def _random_orthonormal(r, d, rng, device):
    G = rng.standard_normal((d, r)).astype(np.float32)
    Q, _ = np.linalg.qr(G)
    return torch.from_numpy(Q.T).to(device)


def run(steps, seed, regime, max_clusters, out, lr=3e-4, use_ground=False, ranks=(1, 4)):
    art = train_model(regime=regime, seed=seed, steps=steps, lr=lr, use_ground=use_ground)
    model, ds, device = art["model"], art["eval_ds"], art["device"]
    model.eval()
    depth = model.cfg.depth
    dim = model.cfg.dim

    preds, _, clusters, _ = Mx.predict(model, ds, device)
    idx_by_c = defaultdict(list)
    for i, c in enumerate(clusters):
        idx_by_c[c].append(i)

    flip_cids = [c for c, idxs in idx_by_c.items() if len(set(preds[i] for i in idxs)) >= 2]
    nonflip_cids = [c for c, idxs in idx_by_c.items() if len(set(preds[i] for i in idxs)) == 1 and len(idxs) >= 2]

    rng = np.random.default_rng(seed + 100)
    rng.shuffle(flip_cids)
    rng.shuffle(nonflip_cids)
    flip_sel = flip_cids[: min(max_clusters * 2, len(flip_cids))]
    nonflip_sel = nonflip_cids[: min(max_clusters, len(nonflip_cids))]

    # Collect pre-norm activations on flipped clusters
    items = []
    for c in flip_sel:
        idxs = idx_by_c[c]
        cps = [preds[i] for i in idxs]
        maj = Counter(cps).most_common(1)[0][0]
        di = next(i for i in idxs if preds[i] == maj)
        ti = next(i for i in idxs if preds[i] != maj)
        vd, td, ad, gd = _one(ds, di, device)
        vt, tt, at, gt = _one(ds, ti, device)
        _, acts_d = _capture_prenorm(model, vd, td, ad, gd if use_ground else None)
        _, acts_t = _capture_prenorm(model, vt, tt, at, gt if use_ground else None)
        ai_d = int(ad.item()) + model.n_img
        ai_t = int(at.item()) + model.n_img
        items.append({
            "maj": maj,
            "sign": 1.0 if maj == 1 else -1.0,
            "vt": vt, "tt": tt, "at": at, "gt": gt, "ai_t": ai_t,
            "dvec": [acts_d[L][0, ai_d] for L in range(depth)],
            "tvec": [acts_t[L][0, ai_t] for L in range(depth)],
        })

    n_half = len(items) // 2
    disc_items = items[:n_half]
    test_items = items[n_half:] if n_half >= 4 else items

    # Fit discovery SVD subspaces per layer
    U_svd = {L: {} for L in range(depth)}
    if len(disc_items) >= max(ranks, default=1):
        for L in range(depth):
            Dmat = torch.stack([it["sign"] * (it["dvec"][L] - it["tvec"][L]) for it in disc_items], dim=0).float()
            _, _, Vh = torch.linalg.svd(Dmat, full_matrices=False)
            for r in ranks:
                if r <= Vh.shape[0]:
                    U_svd[L][r] = Vh[:r].contiguous()

    R_ctl = {L: {r: _random_orthonormal(r, dim, rng, device) for r in ranks} for L in range(depth)}

    ntar = len(test_items)
    rec_full = np.zeros(depth)
    ctl_r1 = np.zeros(depth)
    rec_svd = {r: np.zeros(depth) for r in ranks}
    ctl_svd = {r: np.zeros(depth) for r in ranks}

    for it in test_items:
        maj = it["maj"]
        for L in range(depth):
            dv, tv = it["dvec"][L], it["tvec"][L]
            if _patch_pred(model, it["vt"], it["tt"], it["at"], L, dv, it["ai_t"], basis=None, ground=it["gt"]) == maj:
                rec_full[L] += 1
            rb = R_ctl[L][1] if 1 in R_ctl[L] else _random_orthonormal(1, dim, rng, device)
            if _patch_pred(model, it["vt"], it["tt"], it["at"], L, dv, it["ai_t"], basis=rb, ground=it["gt"]) == maj:
                ctl_r1[L] += 1
            for r in ranks:
                if r in U_svd[L]:
                    if _patch_pred(model, it["vt"], it["tt"], it["at"], L, dv, it["ai_t"], basis=U_svd[L][r], ground=it["gt"]) == maj:
                        rec_svd[r][L] += 1
                if _patch_pred(model, it["vt"], it["tt"], it["at"], L, dv, it["ai_t"], basis=R_ctl[L][r], ground=it["gt"]) == maj:
                    ctl_svd[r][L] += 1

    disr = np.zeros(depth)
    nnf = len(nonflip_sel)
    for c in nonflip_sel:
        idxs = idx_by_c[c]
        same = preds[idxs[0]]
        vd, td, ad, gd = _one(ds, idxs[0], device)
        vt, tt, at, gt = _one(ds, idxs[1], device)
        _, acts_d = _capture_prenorm(model, vd, td, ad, gd if use_ground else None)
        ai_d = int(ad.item()) + model.n_img
        ai_t = int(at.item()) + model.n_img
        for L in range(depth):
            if _patch_pred(model, vt, tt, at, L, acts_d[L][0, ai_d], ai_t, ground=gt) != same:
                disr[L] += 1

    def nrm(a, n):
        return (a / n).tolist() if n else []

    rr, cc = nrm(rec_full, ntar), nrm(ctl_r1, ntar)
    net = [rr[L] - cc[L] for L in range(len(rr))]
    locus = next((L for L, v in enumerate(net) if v >= 0.3), None)
    result = {
        **art["result"],
        "n_discovery": len(disc_items),
        "n_flip_targets": ntar,
        "n_nonflip_controls": nnf,
        "recovery_ans_full_by_layer": rr,
        "recovery_rank1_by_layer": nrm(rec_svd[1], ntar) if 1 in rec_svd else rr,
        "control_rank1_by_layer": cc,
        "net_rank1_by_layer": [
            (rec_svd[1][L] - ctl_svd[1][L]) / ntar for L in range(depth)
        ] if (ntar and 1 in rec_svd) else net,
        "heldout_svd_recovery_by_rank": {f"r{r}": nrm(rec_svd[r], ntar) for r in ranks},
        "random_subspace_control_by_rank": {f"r{r}": nrm(ctl_svd[r], ntar) for r in ranks},
        "nonflip_disruption_by_layer": nrm(disr, nnf),
        "locus_depth_net30": locus,
    }
    print(f"[exp_e] disc={len(disc_items)} test={ntar} nonflip={nnf} locus={locus}")
    for L in range(depth):
        if rr:
            r1s = result["heldout_svd_recovery_by_rank"].get("r1", rr)[L]
            print(f"  L{L}: ans_full {rr[L]:.2f} | heldout_r1 {r1s:.2f} | ctl {cc[L]:.2f}")
    if out:
        os.makedirs(out, exist_ok=True)
        json.dump(result, open(os.path.join(out, "experiment_e.json"), "w"), indent=2)
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=12000)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--regime", default="adversarial")
    ap.add_argument("--max-clusters", type=int, default=60)
    ap.add_argument("--arch", default="gemma", help="Kept for CLI backward compatibility (BabyGemmaVLM is standard).")
    ap.add_argument("--grounding-token", action="store_true")
    ap.add_argument("--ranks", type=int, nargs="+", default=[1, 4])
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    run(a.steps, a.seed, a.regime, a.max_clusters, a.out, lr=a.lr, use_ground=a.grounding_token, ranks=tuple(a.ranks))


if __name__ == "__main__":
    main()
