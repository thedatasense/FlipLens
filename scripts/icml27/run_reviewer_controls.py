"""ICML 2027 Reviewer Controls & K-Way S4/Selective Summary Exporter.

Subcommands:
  1. `export-s4`:
       Aggregates `s4_patching` (layer curves, SVD ranks, 1D pairwise, (K-1)-D readout,
       random subspace control, singular-value cumvar) and `s6_detection.selective_by_top2_margin`
       across all saved `<regime>_s<seed>/result.json` runs for `k8_finding`, `k4_mcq`,
       or `k4_count` into a compact Git-friendly JSON file.

  2. `orth-complement`:
       Runs the 383-D orthogonal-complement `(I - d d^T)` (and `(I - U^T U)` for K>2)
       pre-RMSNorm answer-position patching control across layers L0..L5 on:
         (a) Binary `saillab/FlipLens` (14.1M probe) over held-out flipped clusters
             from `index_padchest_balanced_full.json` + `medsiglip_{feats,pooled}.pt`.
         (b) Optional K-way `BabyGemmaVLM` checkpoints (`--kway-dir`, `--kway-index`,
             `--kway-feats`, `--kway-pooled`) testing both `(I - P_{d_12})` (383-D)
             and `(I - P_U)` (`384 - (K-1)`-D).
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import random
from pathlib import Path


def _stat(vals: list[float]) -> dict:
    clean = [float(v) for v in vals if v is not None and not math.isnan(float(v))]
    n = len(clean)
    if n == 0:
        return {"n": 0, "mean": float("nan"), "std": float("nan")}
    mean = sum(clean) / n
    std = math.sqrt(sum((x - mean) ** 2 for x in clean) / (n - 1)) if n > 1 else 0.0
    return {"n": n, "mean": mean, "std": std}


def _load_feats_fresh(feats_path: str) -> dict:
    import torch
    from babygemma.dataset import _attach_basename_index

    d = torch.load(feats_path, map_location="cpu")
    idx = {p: i for i, p in enumerate(d["paths"])} if "paths" in d else dict(d["index"])
    return _attach_basename_index({"index": idx, "feats": d["feats"]})


def _load_pooled_fresh(pooled_path: str | None) -> dict | None:
    if not pooled_path or not os.path.exists(pooled_path):
        return None
    import torch
    from babygemma.dataset import _attach_basename_index

    d = torch.load(pooled_path, map_location="cpu")
    idx = {p: i for i, p in enumerate(d["paths"])} if "paths" in d else dict(d["index"])
    return _attach_basename_index({"index": idx, "pooled": d["pooled"]})


def export_s4_and_selective(runs_dir: str, task: str, out_path: str) -> dict:
    per_run = {}
    for p in sorted(glob.glob(os.path.join(runs_dir, "*", "result.json"))):
        tag = os.path.basename(os.path.dirname(p))
        with open(p, encoding="utf-8") as f:
            per_run[tag] = json.load(f)

    regimes = sorted({tag.rsplit("_s", 1)[0] for tag in per_run if "_s" in tag})
    agg: dict = {"task": task, "n_runs": len(per_run), "regimes": {}}

    for reg in regimes:
        runs = [v for k, v in sorted(per_run.items()) if k.startswith(f"{reg}_s")]
        splits = sorted({sp for r in runs for sp in r.get("s6_detection", {}).keys()})
        reg_out: dict = {"n_seeds": len(runs), "splits": {}}

        for sp in splits:
            sp_out: dict = {}
            # 1. Aggregate S4 patching curves across seeds with >=8 flipped clusters
            s4s = [
                r["s4_patching"][sp]
                for r in runs
                if sp in r.get("s4_patching", {}) and "ans_full_recovery" in r["s4_patching"][sp]
            ]
            if s4s:
                depth = len(s4s[0]["ans_full_recovery"])
                s4_agg: dict = {
                    "n_seeds_with_flips": len(s4s),
                    "n_flip_clusters": _stat([float(x["n_flip_clusters"]) for x in s4s]),
                    "n_test": _stat([float(x["n_test"]) for x in s4s]),
                }
                for curve_key in ("ans_full_recovery", "pair_specific_1d_recovery", "readout_kminus1_recovery"):
                    if curve_key in s4s[0]:
                        s4_agg[curve_key] = [_stat([float(x[curve_key][li]) for x in s4s]) for li in range(depth)]
                for dict_key in ("heldout_svd_recovery", "random_subspace_control"):
                    if dict_key in s4s[0]:
                        s4_agg[dict_key] = {
                            rk: [_stat([float(x[dict_key][rk][li]) for x in s4s if rk in x[dict_key]]) for li in range(depth)]
                            for rk in s4s[0][dict_key]
                        }
                if "sv_cumvar" in s4s[0]:
                    s4_agg["sv_cumvar"] = {
                        lk: {
                            rk: _stat([float(x["sv_cumvar"][lk][rk]) for x in s4s if lk in x["sv_cumvar"] and rk in x["sv_cumvar"][lk]])
                            for rk in s4s[0]["sv_cumvar"][lk]
                        }
                        for lk in s4s[0]["sv_cumvar"]
                    }
                sp_out["s4_patching"] = s4_agg

            # 2. Aggregate selective gating curves across seeds
            sels = [
                r["s6_detection"][sp]["selective_by_top2_margin"]
                for r in runs
                if sp in r.get("s6_detection", {}) and "selective_by_top2_margin" in r["s6_detection"][sp]
            ]
            if sels:
                covs = sorted(sels[0].keys())
                sp_out["selective_by_top2_margin"] = {
                    cov: {
                        mk: _stat([float(s[cov][mk]) for s in sels if cov in s and mk in s[cov]])
                        for mk in ("acc", "flip_ho24", "unrel_multi8")
                    }
                    for cov in covs
                }
            reg_out["splits"][sp] = sp_out
        agg["regimes"][reg] = reg_out

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(agg, f, indent=2)
    print(f"[export-s4] wrote {out_path} ({len(per_run)} runs)")
    return agg


def run_binary_orth_complement(
    model_id: str,
    index_path: str,
    feats_path: str,
    pooled_path: str,
    max_clusters: int = 1500,
    seed: int = 0,
) -> dict:
    """Test 1D readout `P_d` vs. full 383-D orthogonal complement `(I - d d^T)` on binary `saillab/FlipLens`."""
    import numpy as np
    import torch
    from transformers import AutoModel
    from babygemma.dataset import lookup_cache_idx

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = AutoModel.from_pretrained(model_id, trust_remote_code=True).to(device).eval()
    feats = _load_feats_fresh(feats_path)
    pc = _load_pooled_fresh(pooled_path)

    rows = [r for r in json.load(open(index_path)) if r.get("split") == "val"]
    rng = random.Random(seed)
    if len(rows) > max_clusters:
        rows = rng.sample(rows, max_clusters)

    flip_pairs = []
    with torch.no_grad():
        for r in rows:
            fi = lookup_cache_idx(feats, r["image_path"])
            gi = lookup_cache_idx(pc, r["image_path"]) if pc is not None else None
            if fi is None or gi is None:
                continue
            held = [p["text"] for p in r.get("paraphrases", []) if p.get("para_split", "heldout") == "heldout"]
            if not held:
                held = [p["text"] for p in r.get("paraphrases", [])]
            texts = [r["question"]] + held
            ids, ap = model.encode_questions(texts)
            ids, ap = ids.to(device), ap.to(device)
            vf = feats["feats"][fi].float().unsqueeze(0).to(device).expand(len(texts), -1, -1)
            gnd = pc["pooled"][gi].float().unsqueeze(0).to(device).expand(len(texts), -1)
            preds = model(input_ids=ids, vision_features=vf, ground=gnd, ans_pos=ap).logits.argmax(-1).cpu().numpy()
            c0 = int(preds[0])
            for pi in range(1, len(texts)):
                if int(preds[pi]) != c0:
                    flip_pairs.append((fi, gi, texts[0], texts[pi], c0))
                    break

    if not flip_pairs:
        return {"model": model_id, "n_flip_clusters": 0}

    B = len(flip_pairs)
    vf_b = torch.stack([feats["feats"][p[0]].float() for p in flip_pairs]).to(device)
    gnd_b = torch.stack([pc["pooled"][p[1]].float() for p in flip_pairs]).to(device)
    ids_c, ap_c = model.encode_questions([p[2] for p in flip_pairs])
    ids_p, ap_p = model.encode_questions([p[3] for p in flip_pairs])
    ids_c, ap_c = ids_c.to(device), ap_c.to(device)
    ids_p, ap_p = ids_p.to(device), ap_p.to(device)
    c_targets = np.asarray([p[4] for p in flip_pairs], dtype=np.int64)

    _, canon_layers = model.capture_pre_norm_layers(ids_c, vf_b, ground=gnd_b, ans_pos=ap_c)
    d_vec = model.readout_direction(normalize=True).to(device)  # [384]
    depth = len(model.gemma.layers)
    ar = torch.arange(B, device=device)
    ans_idx_c = ap_c + model.n_img
    ans_idx_p = ap_p + model.n_img

    full_384, readout_1d, orth_383 = [], [], []
    with torch.no_grad():
        for li in range(depth):
            donor_ans = canon_layers[li][ar, ans_idx_c]  # [B, 384]

            for mode_name, bucket in [("full", full_384), ("1d", readout_1d), ("orth", orth_383)]:
                def _hook(_mod, _inp, output, _mode=mode_name, _donor=donor_ans):
                    hs = output[0] if isinstance(output, tuple) else output
                    hs = hs.clone()
                    cur = hs[ar, ans_idx_p]
                    diff = _donor.to(cur.dtype) - cur
                    d_cast = d_vec.to(cur.dtype)
                    proj_1d = (diff @ d_cast).unsqueeze(-1) * d_cast.unsqueeze(0)
                    if _mode == "full":
                        hs[ar, ans_idx_p] = _donor.to(cur.dtype)
                    elif _mode == "1d":
                        hs[ar, ans_idx_p] = cur + proj_1d
                    else:
                        hs[ar, ans_idx_p] = cur + (diff - proj_1d)
                    return (hs,) + tuple(output[1:]) if isinstance(output, tuple) else hs

                h = model.gemma.layers[li].register_forward_hook(_hook)
                try:
                    pr = model(input_ids=ids_p, vision_features=vf_b, ground=gnd_b, ans_pos=ap_p).logits.argmax(-1).cpu().numpy()
                finally:
                    h.remove()
                bucket.append(float(np.mean(pr == c_targets)))

    return {
        "model": model_id,
        "n_eval_clusters": len(rows),
        "n_flip_clusters": B,
        "hidden_dim": int(d_vec.numel()),
        "layers": [f"L{i}" for i in range(depth)],
        "full_384d_recovery": full_384,
        "readout_1d_recovery": readout_1d,
        "orth_complement_383d_recovery": orth_383,
    }


def run_kway_orth_complement(
    kway_dir: str,
    task: str,
    index_path: str,
    feats_path: str,
    pooled_path: str,
    max_clusters: int = 600,
) -> dict:
    """Test 1D pairwise & (K-1)-D readout subspaces vs. their 383-D & (384-(K-1))-D orthogonal complements across augmented seeds."""
    import numpy as np
    import torch
    from babygemma.dataset import lookup_cache_idx
    from babygemma.gemma_model import BabyGemmaVLM
    from babygemma.tokenizer import build_gemma_tokenizer
    from run_kway_probe import TASK_ANSWERS, _capture_pre_norm_ans

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    index = json.load(open(index_path))
    answer_words = TASK_ANSWERS[task]
    max_len = 48 if task == "k4_mcq" else 24
    tok = build_gemma_tokenizer(index, max_len=max_len, answer_words=tuple(answer_words))
    class_ids = [tok.stoi[w] for w in answer_words]
    feats = _load_feats_fresh(feats_path)
    pc = _load_pooled_fresh(pooled_path)
    val_rows = [r for r in index if r["split"] == "val"]

    ckpts = sorted(glob.glob(os.path.join(kway_dir, "augmented_s*", "model.pt")))
    per_seed = []

    for ck in ckpts:
        tag = os.path.basename(os.path.dirname(ck))
        s = int(tag.split("_s")[-1])
        rng = random.Random(s)
        rows = rng.sample(val_rows, min(max_clusters, len(val_rows)))

        model = BabyGemmaVLM(
            vocab_size=len(tok), dim=384, depth=6, max_len=getattr(tok, "max_len", max_len),
            yes_id=class_ids[-1], no_id=class_ids[0], class_ids=class_ids,
            use_ground=pc is not None, ground_dim=pc["pooled"].shape[1] if pc is not None else 1152,
        ).to(device)
        model.load_state_dict(torch.load(ck, map_location=device))
        model.eval()

        flip_pairs = []
        with torch.no_grad():
            for r in rows:
                fi = lookup_cache_idx(feats, r["image_path"])
                if fi is None:
                    continue
                gi = lookup_cache_idx(pc, r["image_path"]) if pc is not None else None
                held = [p["text"] for p in r.get("paraphrases", []) if p.get("para_split", "train") == "heldout"]
                texts = [r["question"]] + held
                encs = [tok.encode(t) for t in texts]
                toks_t = torch.tensor([e[0] for e in encs], dtype=torch.long, device=device)
                ap_t = torch.tensor([e[1] for e in encs], dtype=torch.long, device=device)
                vis1 = feats["feats"][fi].float().unsqueeze(0).to(device).expand(len(texts), -1, -1)
                kw = {}
                if model.use_ground and pc is not None:
                    g1 = (pc["pooled"][gi].float() if gi is not None else torch.zeros(pc["pooled"].shape[1])).unsqueeze(0).to(device)
                    kw["ground"] = g1.expand(len(texts), -1)
                preds = model(vis1, toks_t, ap_t, **kw)[0].argmax(-1).cpu().numpy()
                c0 = int(preds[0])
                for pi in range(1, len(texts)):
                    if int(preds[pi]) != c0:
                        flip_pairs.append((fi, gi, texts[0], texts[pi], c0, int(preds[pi])))
                        break

        if len(flip_pairs) < 4:
            continue

        B = len(flip_pairs)
        vf_b = torch.stack([feats["feats"][p[0]].float() for p in flip_pairs]).to(device)
        gnd_b = torch.stack([pc["pooled"][p[1]].float() for p in flip_pairs]).to(device) if pc is not None else None
        ec = [tok.encode(p[2]) for p in flip_pairs]
        ep = [tok.encode(p[3]) for p in flip_pairs]
        tc_t = torch.tensor([e[0] for e in ec], dtype=torch.long, device=device)
        tc_a = torch.tensor([e[1] for e in ec], dtype=torch.long, device=device)
        tp_t = torch.tensor([e[0] for e in ep], dtype=torch.long, device=device)
        tp_a = torch.tensor([e[1] for e in ep], dtype=torch.long, device=device)
        c_targets = np.asarray([p[4] for p in flip_pairs], dtype=np.int64)

        _, canon_L = _capture_pre_norm_ans(model, vf_b, tc_t, tc_a, gnd_b, device)
        U_km1 = model.readout_subspace().to(device)  # [K-1, 384]
        pair_dirs = torch.stack([
            model.pairwise_readout_direction(p[4], p[5], normalize=True) for p in flip_pairs
        ], dim=0).to(device)  # [B, 384]

        ar = torch.arange(B, device=device)
        ans_idx = tp_a + model.n_img
        depth = model.cfg.depth
        curves = {k: [] for k in ("full_384d", "pair_1d", "orth_pair_383d", "readout_km1", "orth_km1")}

        with torch.no_grad():
            for li in range(depth):
                donor_ans = canon_L[li]
                for mode_name in curves:
                    def _hook(_mod, _inp, out, _m=mode_name, _d=donor_ans):
                        hs = out[0] if isinstance(out, tuple) else out
                        hs = hs.clone()
                        cur = hs[ar, ans_idx]
                        diff = _d.to(cur.dtype) - cur
                        pd = pair_dirs.to(cur.dtype)
                        p1 = (diff * pd).sum(-1, keepdim=True) * pd
                        U = U_km1.to(cur.dtype)
                        pU = (diff @ U.T) @ U
                        if _m == "full_384d":
                            hs[ar, ans_idx] = _d.to(cur.dtype)
                        elif _m == "pair_1d":
                            hs[ar, ans_idx] = cur + p1
                        elif _m == "orth_pair_383d":
                            hs[ar, ans_idx] = cur + (diff - p1)
                        elif _m == "readout_km1":
                            hs[ar, ans_idx] = cur + pU
                        elif _m == "orth_km1":
                            hs[ar, ans_idx] = cur + (diff - pU)
                        return (hs,) + tuple(out[1:]) if isinstance(out, tuple) else hs

                    h = model.gemma.layers[li].register_forward_hook(_hook)
                    try:
                        kw = {"ground": gnd_b} if model.use_ground and gnd_b is not None else {}
                        pr = model(vf_b, tp_t, tp_a, **kw)[0].argmax(-1).cpu().numpy()
                    finally:
                        h.remove()
                    curves[mode_name].append(float(np.mean(pr == c_targets)))
        per_seed.append({"seed": s, "n_flip_clusters": B, **curves})

    if not per_seed:
        return {"task": task, "n_seeds": 0}
    depth = len(per_seed[0]["full_384d"])
    return {
        "task": task,
        "n_seeds": len(per_seed),
        "n_flip_clusters": _stat([float(x["n_flip_clusters"]) for x in per_seed]),
        "curves": {
            k: [_stat([x[k][li] for x in per_seed]) for li in range(depth)]
            for k in ("full_384d", "pair_1d", "orth_pair_383d", "readout_km1", "orth_km1")
        },
    }


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_exp = sub.add_parser("export-s4")
    p_exp.add_argument("--runs-dir", required=True)
    p_exp.add_argument("--task", required=True)
    p_exp.add_argument("--out", required=True)

    p_orth = sub.add_parser("orth-complement")
    p_orth.add_argument("--model-id", default="saillab/FlipLens")
    p_orth.add_argument("--bin-index", required=True)
    p_orth.add_argument("--bin-feats", required=True)
    p_orth.add_argument("--bin-pooled", required=True)
    p_orth.add_argument("--max-clusters", type=int, default=1500)
    p_orth.add_argument("--kway-dir", default=None)
    p_orth.add_argument("--kway-task", default="k4_mcq")
    p_orth.add_argument("--kway-index", default=None)
    p_orth.add_argument("--kway-feats", default=None)
    p_orth.add_argument("--kway-pooled", default=None)
    p_orth.add_argument("--out", required=True)

    args = ap.parse_args()
    if args.cmd == "export-s4":
        export_s4_and_selective(args.runs_dir, args.task, args.out)
    elif args.cmd == "orth-complement":
        out = {
            "binary_fliplens": run_binary_orth_complement(
                args.model_id, args.bin_index, args.bin_feats, args.bin_pooled,
                max_clusters=args.max_clusters,
            )
        }
        if args.kway_dir and args.kway_index and args.kway_feats:
            out[f"kway_{args.kway_task}"] = run_kway_orth_complement(
                args.kway_dir, args.kway_task, args.kway_index, args.kway_feats, args.kway_pooled,
            )
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(out, f, indent=2)
        print(f"[orth-complement] wrote {args.out}")
        print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
