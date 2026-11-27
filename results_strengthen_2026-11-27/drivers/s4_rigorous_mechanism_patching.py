"""S4 (Batched VRAM): Rigorous mechanistic localization on existing 8-seed grid checkpoints
(augmented, canonical, adversarial x seeds 0..7).

Batches all test clusters into single tensor calls per layer/rank so all 24 checkpoints
finish in ~30 seconds total!
"""
from __future__ import annotations

import os
import time
from collections import Counter, defaultdict
import numpy as np
import torch

from common import (
    BM_ROOT,
    OUT_ROOT,
    NanoDataset,
    build_model,
    build_split_examples,
    forward_dataset,
    load_caches,
    save_json,
    summary_stats,
)


@torch.no_grad()
def capture_raw_layers_batch(model, ds, indices):
    """Capture TRUE pre-norm output at ans_pos for every layer L=0..depth-1, plus post-norm[-1],
    in a single GPU batch over `indices`."""
    idx_t = torch.tensor(indices, dtype=torch.long, device="cuda")
    ui = ds.img_idx[idx_t]
    v = ds.uniq_vis[ui].float()
    g = ds.uniq_gnd[ui]
    toks = ds.tokens[idx_t]
    ap = ds.ans_pos[idx_t]
    ai = ap + model.n_img
    B = len(indices)
    ar = torch.arange(B, device="cuda")

    raw = {}
    handles = []
    depth = model.cfg.depth
    for L in range(depth):
        def mk(L):
            def hook(mod, inp, out):
                hs = out[0] if isinstance(out, tuple) else out
                raw[L] = hs[ar, ai].detach().clone()  # [B, dim]
            return hook
        handles.append(model.gemma.layers[L].register_forward_hook(mk(L)))
    try:
        kw = {"ground": g} if model.use_ground else {}
        _, acts_hf = model(v, toks, ap, capture=True, **kw)
    finally:
        for h in handles:
            h.remove()
    post_last = acts_hf[-1][ar, ai].detach().clone()  # [B, dim]
    return v, toks, ap, g, ai, [raw[L] for L in range(depth)], post_last


@torch.no_grad()
def patch_ans_subspace_batch(model, v, toks, ap, g, ai, layer, donor_vecs, U=None):
    """Batched ans_pos patch across all B test clusters simultaneously!
    U is None (full replacement), [r, dim] (shared subspace), or [B, 1, dim] (per-item 1D)."""
    B = v.shape[0]
    ar = torch.arange(B, device="cuda")

    def hook(mod, inp, out):
        hs = out[0] if isinstance(out, tuple) else out
        hs = hs.clone()
        cur = hs[ar, ai]  # [B, dim]
        if U is None:
            hs[ar, ai] = donor_vecs
        elif U.dim() == 2:
            hs[ar, ai] = cur + ((donor_vecs - cur) @ U.T) @ U
        else:
            # U: [B, 1, dim]
            diff = (donor_vecs - cur).unsqueeze(1)  # [B, 1, dim]
            proj = torch.bmm(torch.bmm(diff, U.transpose(1, 2)), U).squeeze(1)
            hs[ar, ai] = cur + proj
        return (hs,) + tuple(out[1:]) if isinstance(out, tuple) else hs

    handle = model.gemma.layers[layer].register_forward_hook(hook)
    try:
        kw = {"ground": g} if model.use_ground else {}
        lg, _ = model(v, toks, ap, **kw)
    finally:
        handle.remove()
    return lg.argmax(-1).cpu().numpy()


def random_orthonormal(r, d, rng):
    G = rng.standard_normal((d, r)).astype(np.float32)
    Q, _ = np.linalg.qr(G)
    return torch.from_numpy(Q.T).cuda()


def main():
    t0 = time.time()
    idx, tok, feats, pc = load_caches()
    gdim = pc["pooled"].shape[1]
    ex_v2k, _, _, _, _ = build_split_examples(idx, "val", max_clusters=2000)
    ds = NanoDataset(ex_v2k, tok, feats, pooled=pc)
    print(f"[S4] caches & VRAM dataset ready in {time.time() - t0:.1f}s", flush=True)

    ranks = [1, 2, 4, 8, 16, 32]
    regimes = ["augmented", "canonical", "adversarial"]
    per_run = {}

    for reg in regimes:
        for s in range(8):
            tag = f"{reg}_s{s}"
            ts = time.time()
            ck = os.path.join(BM_ROOT, f"results_transfer_grid/B/{tag}/model.pt")
            m = build_model(tok, ck, ground_dim=gdim)
            depth = m.cfg.depth
            dim = m.cfg.dim

            W = m.gemma.get_input_embeddings().weight.detach()
            u_lm = W[m.yes_id] - W[m.no_id]
            u_lm = (u_lm / u_lm.norm()).unsqueeze(0)  # [1, dim]

            _, preds, _, clu = forward_dataset(m, ds)
            idx_by_c = defaultdict(list)
            for i, c in enumerate(clu):
                idx_by_c[int(c)].append(i)

            flip_cids = [c for c, idxs in idx_by_c.items() if len(set(preds[idxs].tolist())) >= 2]
            nonflip_cids = [c for c, idxs in idx_by_c.items() if len(set(preds[idxs].tolist())) == 1 and len(idxs) >= 2]

            rng_np = np.random.default_rng(s + 100)
            rng_np.shuffle(flip_cids)
            rng_np.shuffle(nonflip_cids)
            flip_sel = flip_cids[: min(200, len(flip_cids))]
            nonflip_sel = nonflip_cids[: min(100, len(nonflip_cids))]

            n_half = len(flip_sel) // 2
            disc_cids = flip_sel[:n_half]
            test_cids = flip_sel[n_half:]

            def pair_indices(cids):
                d_idxs, t_idxs, majs, signs = [], [], [], []
                for c in cids:
                    idxs = idx_by_c[c]
                    cps = [int(preds[i]) for i in idxs]
                    maj = Counter(cps).most_common(1)[0][0]
                    di = next(i for i in idxs if int(preds[i]) == maj)
                    ti = next(i for i in idxs if int(preds[i]) != maj)
                    d_idxs.append(di)
                    t_idxs.append(ti)
                    majs.append(maj)
                    signs.append(1.0 if maj == 1 else -1.0)
                return d_idxs, t_idxs, np.array(majs), torch.tensor(signs, device="cuda").unsqueeze(1)

            dd_i, dt_i, _, d_signs = pair_indices(disc_cids)
            _, _, _, _, _, raw_disc_d, _ = capture_raw_layers_batch(m, ds, dd_i)
            _, _, _, _, _, raw_disc_t, _ = capture_raw_layers_batch(m, ds, dt_i)

            td_i, tt_i, test_majs, _ = pair_indices(test_cids)
            vd, tok_d, ap_d, gd, ai_d, raw_test_d, post_test_d5 = capture_raw_layers_batch(m, ds, td_i)
            vt, tok_t, ap_t, gt, ai_t, raw_test_t, post_test_t5 = capture_raw_layers_batch(m, ds, tt_i)

            # Fit shared SVD bases U_r per layer on discovery clusters ONLY
            U_by_layer = {}
            sv_cumvar_by_layer = {}
            cos_top1_with_lm = []
            for L in range(depth):
                Dmat = (d_signs * (raw_disc_d[L] - raw_disc_t[L])).float()
                _, S, Vh = torch.linalg.svd(Dmat, full_matrices=False)
                s2 = (S ** 2).cpu().numpy()
                cum = np.cumsum(s2) / (s2.sum() + 1e-12)
                sv_cumvar_by_layer[f"L{L}"] = {f"r{r}": float(cum[min(r, len(cum)) - 1]) for r in [1, 2, 4, 8, 16]}
                U_by_layer[L] = {r: Vh[:r].contiguous() for r in ranks if r <= Vh.shape[0]}
                cos_top1_with_lm.append(float(torch.abs((Vh[0:1] @ u_lm.T)).item()))

            R_by_layer = {L: {r: random_orthonormal(r, dim, rng_np) for r in ranks} for L in range(depth)}

            ans_full_rec = []
            qprefix_rec = []
            lm_dir_rec = []
            heldout_rank_rec = {r: [] for r in ranks}
            random_rank_ctl = {r: [] for r in ranks}

            for L in range(depth):
                dv = raw_test_d[L]
                tv = raw_test_t[L]
                p_full = patch_ans_subspace_batch(m, vt, tok_t, ap_t, gt, ai_t, L, dv, U=None)
                ans_full_rec.append(float((p_full == test_majs).mean()))

                # Question-prefix sufficiency: run donor sequence, overwrite ans_pos with target's tv
                p_qpref = patch_ans_subspace_batch(m, vd, tok_d, ap_d, gd, ai_d, L, tv, U=None)
                qprefix_rec.append(float((p_qpref == test_majs).mean()))

                p_lm = patch_ans_subspace_batch(m, vt, tok_t, ap_t, gt, ai_t, L, dv, U=u_lm)
                lm_dir_rec.append(float((p_lm == test_majs).mean()))

                for r in ranks:
                    if r in U_by_layer[L]:
                        pr = patch_ans_subspace_batch(m, vt, tok_t, ap_t, gt, ai_t, L, dv, U=U_by_layer[L][r])
                        heldout_rank_rec[r].append(float((pr == test_majs).mean()))
                    else:
                        heldout_rank_rec[r].append(float("nan"))
                    pc_r = patch_ans_subspace_batch(m, vt, tok_t, ap_t, gt, ai_t, L, dv, U=R_by_layer[L][r])
                    random_rank_ctl[r].append(float((pc_r == test_majs).mean()))

            # Buggy post-norm L5 check (batch per-item 1D)
            diff5 = post_test_d5 - post_test_t5
            b5 = (diff5 / (diff5.norm(dim=-1, keepdim=True) + 1e-8)).unsqueeze(1)  # [B, 1, dim]
            p_buggy5 = patch_ans_subspace_batch(m, vt, tok_t, ap_t, gt, ai_t, depth - 1, post_test_d5, U=b5)
            buggy_postnorm_L5_rec = float((p_buggy5 == test_majs).mean())

            # Non-flip disruption control
            disr = None
            if len(nonflip_sel) > 0:
                nf_d = [idx_by_c[c][0] for c in nonflip_sel]
                nf_t = [idx_by_c[c][1] for c in nonflip_sel]
                nf_same = np.array([int(preds[i]) for i in nf_d])
                _, _, _, _, _, raw_nf_d, _ = capture_raw_layers_batch(m, ds, nf_d)
                vnf, toknf, apnf, gnf, ainf, _, _ = capture_raw_layers_batch(m, ds, nf_t)
                disr = []
                for L in range(depth):
                    pnf = patch_ans_subspace_batch(m, vnf, toknf, apnf, gnf, ainf, L, raw_nf_d[L], U=None)
                    disr.append(float((pnf != nf_same).mean()))

            per_run[tag] = {
                "n_flip_total_in_2k": len(flip_cids),
                "n_discovery": len(disc_cids),
                "n_heldout_test": len(test_cids),
                "n_nonflip_ctl": len(nonflip_sel),
                "ans_full_recovery": ans_full_rec,
                "question_prefix_recovery": qprefix_rec,
                "lm_readout_1d_recovery": lm_dir_rec,
                "buggy_postnorm_L5_recovery": buggy_postnorm_L5_rec,
                "nonflip_disruption": disr,
                "heldout_svd_recovery": {f"r{r}": heldout_rank_rec[r] for r in ranks},
                "random_subspace_control": {f"r{r}": random_rank_ctl[r] for r in ranks},
                "heldout_svd_net_recovery": {
                    f"r{r}": [heldout_rank_rec[r][L] - random_rank_ctl[r][L] for L in range(depth)] for r in ranks
                },
                "sv_cumvar_by_layer": sv_cumvar_by_layer,
                "cos_top1_svd_with_lm_head": cos_top1_with_lm,
            }
            print(
                f"[S4] {tag:16s} ({time.time()-ts:.2f}s) n_test={len(test_cids)} "
                f"full_L4={ans_full_rec[4]:.2f} full_L5={ans_full_rec[5]:.2f} (buggyL5={buggy_postnorm_L5_rec:.2f}) "
                f"heldout_r1_L4={heldout_rank_rec[1][4]:.2f} heldout_r4_L4={heldout_rank_rec[4][4]:.2f} "
                f"lm1d_L5={lm_dir_rec[5]:.2f}",
                flush=True,
            )

    agg = {}
    for reg in regimes:
        tags = [f"{reg}_s{s}" for s in range(8)]
        agg[reg] = {
            "ans_full_recovery": [summary_stats([per_run[t]["ans_full_recovery"][L] for t in tags]) for L in range(6)],
            "question_prefix_recovery": [summary_stats([per_run[t]["question_prefix_recovery"][L] for t in tags]) for L in range(6)],
            "lm_readout_1d_recovery": [summary_stats([per_run[t]["lm_readout_1d_recovery"][L] for t in tags]) for L in range(6)],
            "buggy_postnorm_L5_recovery": summary_stats([per_run[t]["buggy_postnorm_L5_recovery"] for t in tags]),
            "nonflip_disruption": [
                summary_stats([per_run[t]["nonflip_disruption"][L] for t in tags if per_run[t]["nonflip_disruption"] is not None])
                for L in range(6)
            ],
            "cos_top1_svd_with_lm_head": [summary_stats([per_run[t]["cos_top1_svd_with_lm_head"][L] for t in tags]) for L in range(6)],
            "heldout_svd_recovery": {
                f"r{r}": [summary_stats([per_run[t]["heldout_svd_recovery"][f"r{r}"][L] for t in tags]) for L in range(6)]
                for r in ranks
            },
            "random_subspace_control": {
                f"r{r}": [summary_stats([per_run[t]["random_subspace_control"][f"r{r}"][L] for t in tags]) for L in range(6)]
                for r in ranks
            },
            "heldout_svd_net_recovery": {
                f"r{r}": [summary_stats([per_run[t]["heldout_svd_net_recovery"][f"r{r}"][L] for t in tags]) for L in range(6)]
                for r in ranks
            },
            "sv_cumvar_L4": {
                f"r{r}": summary_stats([per_run[t]["sv_cumvar_by_layer"]["L4"][f"r{r}"] for t in tags])
                for r in [1, 2, 4, 8, 16]
            },
        }

    save_json({"aggregate": agg, "per_run": per_run}, os.path.join(OUT_ROOT, "s4_rigorous_mechanism_patching.json"))


if __name__ == "__main__":
    main()
