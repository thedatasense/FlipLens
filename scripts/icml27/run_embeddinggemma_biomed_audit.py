"""Zero-shot EmbeddingGemma-for-Biomedicine vs. MedSigLIP-448 Comparison Audit.

Compares Google's late-2026 biomedical multimodal encoder (`google/embeddinggemma-biomed`,
440M active, Gemma 4 bidirectional, 8K text window) against `google/medsiglip-448`
on CheXlocalize:
  1. Same-patient lesion selectivity: cos(img_orig, txt) - cos(img_lesion, txt)
     vs. exact matched-area background control cos(img_orig, txt) - cos(img_bg, txt).
  2. Paraphrase embedding stability: mean pairwise cosine distance and zero-shot
     sign-flip rate across 12 meaning-preserving paraphrases per finding.

Uses bfloat16/float32 only (per EmbeddingGemma-Biomed model card: do NOT use float16).
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
from PIL import Image

from babygemma.templates import paraphrases_for
from run_chexlocalize_grounding import (
    _paired_stats,
    decode_segmentation_mask,
    load_chexlocalize_cases,
    matched_background_mask,
    occlude_image,
)

EMBGEMMA_ID = "google/embeddinggemma-biomed"
MEDSIGLIP_ID = "google/medsiglip-448"


def _l2_norm(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-8)


def _mean_pairwise_cos_dist(embs: np.ndarray) -> float:
    e = _l2_norm(embs)
    if e.shape[0] < 2:
        return 0.0
    sim = e @ e.T
    iu = np.triu_indices(e.shape[0], k=1)
    return float(np.mean(1.0 - sim[iu]))


def _encode_medsiglip(images: list[Image.Image], texts: list[str], device: str):
    import torch
    from transformers import AutoModel, AutoProcessor

    dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
    assert dtype in (torch.bfloat16, torch.float32)
    proc = AutoProcessor.from_pretrained(MEDSIGLIP_ID)
    mdl = AutoModel.from_pretrained(MEDSIGLIP_ID, torch_dtype=dtype).to(device).eval()
    p_dtype = next(mdl.parameters()).dtype
    assert p_dtype in (torch.bfloat16, torch.float32), f"Unexpected dtype {p_dtype}"
    print(f"[enc-audit] {MEDSIGLIP_ID} loaded with param_dtype={p_dtype}", flush=True)
    im_chunks, tx_chunks = [], []
    bs = 32
    with torch.no_grad():
        for lo in range(0, len(images), bs):
            im_in = proc(images=images[lo : lo + bs], return_tensors="pt").to(device)
            if "pixel_values" in im_in:
                im_in["pixel_values"] = im_in["pixel_values"].to(dtype)
            out_im = mdl.get_image_features(**im_in)
            if not isinstance(out_im, torch.Tensor):
                out_im = out_im.pooler_output
            im_chunks.append(out_im.float().cpu().numpy())

        for lo in range(0, len(texts), bs):
            tx_in = proc(text=texts[lo : lo + bs], padding="max_length", truncation=True, return_tensors="pt").to(device)
            out_tx = mdl.get_text_features(**tx_in)
            if not isinstance(out_tx, torch.Tensor):
                out_tx = out_tx.pooler_output
            tx_chunks.append(out_tx.float().cpu().numpy())
    del mdl
    torch.cuda.empty_cache()
    return _l2_norm(np.concatenate(im_chunks, axis=0)), _l2_norm(np.concatenate(tx_chunks, axis=0))


def _encode_embeddinggemma(images: list[Image.Image], texts: list[str], device: str):
    import torch

    # Per model card: ALWAYS use bfloat16 or float32 (never float16), L2-norm in float32.
    dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
    assert dtype in (torch.bfloat16, torch.float32)
    try:
        from sentence_transformers import SentenceTransformer  # type: ignore

        mdl = SentenceTransformer(
            EMBGEMMA_ID,
            device=device,
            model_kwargs={"dtype": dtype},
            config_kwargs={"audio_config": None},
        )
        p_dtypes = {p.dtype for p in mdl.parameters()}
        assert p_dtypes <= {torch.bfloat16, torch.float32}, f"Unexpected dtypes {p_dtypes} on {EMBGEMMA_ID}"
        print(f"[enc-audit] {EMBGEMMA_ID} (SentenceTransformer) loaded with param_dtypes={p_dtypes}", flush=True)
        im_inputs = [{"image": im} for im in images]
        im_e = mdl.encode(im_inputs, batch_size=32, normalize_embeddings=False, convert_to_numpy=True)
        tx_e = mdl.encode(texts, batch_size=32, normalize_embeddings=False, convert_to_numpy=True)
        del mdl
        torch.cuda.empty_cache()
        return _l2_norm(im_e), _l2_norm(tx_e)
    except Exception as st_err:
        from transformers import AutoModel, AutoProcessor

        print(f"[enc-audit] SentenceTransformer fallback ({type(st_err).__name__}: {st_err}); using AutoModel bf16", flush=True)
        proc = AutoProcessor.from_pretrained(EMBGEMMA_ID)
        mdl = AutoModel.from_pretrained(EMBGEMMA_ID, dtype=dtype).to(device).eval()
        p_dtypes = {p.dtype for p in mdl.parameters()}
        assert p_dtypes <= {torch.bfloat16, torch.float32}, f"Unexpected dtypes {p_dtypes} on {EMBGEMMA_ID}"
        print(f"[enc-audit] {EMBGEMMA_ID} (AutoModel) loaded with param_dtypes={p_dtypes}", flush=True)
        im_chunks, tx_chunks = [], []
        bs = 16
        with torch.no_grad():
            for lo in range(0, len(images), bs):
                batch_ims = images[lo : lo + bs]
                im_in = proc(text=["<|image|>"] * len(batch_ims), images=[[im] for im in batch_ims], padding=True, return_tensors="pt").to(device)
                if "pixel_values" in im_in:
                    im_in["pixel_values"] = im_in["pixel_values"].to(dtype)
                im_out = mdl(**im_in)
                if getattr(im_out, "pooler_output", None) is not None:
                    im_t = im_out.pooler_output
                else:
                    mask = im_in["attention_mask"].unsqueeze(-1).float()
                    im_t = (im_out.last_hidden_state.float() * mask).sum(1) / mask.sum(1).clamp(min=1.0)
                im_chunks.append(im_t.float().cpu().numpy())

            for lo in range(0, len(texts), bs):
                tx_in = proc(text=texts[lo : lo + bs], padding=True, truncation=True, return_tensors="pt").to(device)
                tx_out = mdl(**tx_in)
                tx_t = tx_out.pooler_output if getattr(tx_out, "pooler_output", None) is not None else tx_out.last_hidden_state.mean(1)
                tx_chunks.append(tx_t.float().cpu().numpy())
        del mdl
        torch.cuda.empty_cache()
        return _l2_norm(np.concatenate(im_chunks, axis=0)), _l2_norm(np.concatenate(tx_chunks, axis=0))


def run_encoder_audit(cases: list[dict], encoder_name: str, mode: str, n_bg: int, n_paras: int, device: str) -> dict:
    t0 = time.time()
    # Collect images and unique paraphrase texts
    valid_cases = []
    all_imgs: list[Image.Image] = []
    img_offsets = []
    unique_texts: list[str] = []
    txt_idx: dict[str, int] = {}

    for ci, c in enumerate(cases):
        img = Image.open(c["image_path"]).convert("RGB")
        w, h = img.size
        try:
            lmask = decode_segmentation_mask(c["seg"], (h, w))
            if int(lmask.sum()) < 50:
                continue
            fg = np.asarray(img.convert("L")) > 5
            bg_masks = [matched_background_mask(lmask, seed=ci * 100 + m, valid_mask=fg) for m in range(n_bg)]
        except Exception:
            continue
        paras = [f"is there {c['phrase']}?"] + [p["text"] for p in paraphrases_for(c["phrase"])[: n_paras - 1]]
        for t in paras:
            if t not in txt_idx:
                txt_idx[t] = len(unique_texts)
                unique_texts.append(t)
        img_offsets.append(len(all_imgs))
        all_imgs.append(img)
        all_imgs.append(occlude_image(img, lmask, mode))
        for bm in bg_masks:
            all_imgs.append(occlude_image(img, bm, mode))
        valid_cases.append((c, paras))

    if not valid_cases:
        return {"encoder": encoder_name, "n": 0}

    fn = _encode_embeddinggemma if encoder_name == "embeddinggemma-biomed" else _encode_medsiglip
    im_e, tx_e = fn(all_imgs, unique_texts, device)

    lesion_drops, bg_drops, para_mpcd, sim_spreads = [], [], [], []
    for (c, paras), off in zip(valid_cases, img_offsets):
        tids = [txt_idx[t] for t in paras]
        t_mat = tx_e[tids]
        v_orig = im_e[off]
        v_les = im_e[off + 1]
        v_bgs = im_e[off + 2 : off + 2 + n_bg]

        s_orig = float(v_orig @ t_mat[0])
        s_les = float(v_les @ t_mat[0])
        s_bg = float(np.mean(v_bgs @ t_mat[0]))
        lesion_drops.append(s_orig - s_les)
        bg_drops.append(s_orig - s_bg)
        para_mpcd.append(_mean_pairwise_cos_dist(t_mat))
        sim_spreads.append(float(np.std(t_mat @ v_orig)))

    return {
        "encoder": EMBGEMMA_ID if encoder_name == "embeddinggemma-biomed" else MEDSIGLIP_ID,
        "occlusion_mode": mode,
        "n_cases": len(valid_cases),
        "n_paras": n_paras,
        "lesion_vs_bg": _paired_stats(lesion_drops, bg_drops),
        "mean_paraphrase_cos_dist": float(np.mean(para_mpcd)),
        "mean_orig_img_sim_sd_across_paras": float(np.mean(sim_spreads)),
        "elapsed_sec": time.time() - t0,
    }


def main():
    import torch

    ap = argparse.ArgumentParser()
    ap.add_argument("--seg-jsons", nargs="+", required=True)
    ap.add_argument("--img-root", required=True)
    ap.add_argument("--encoders", nargs="+", choices=["medsiglip-448", "embeddinggemma-biomed"],
                    default=["medsiglip-448", "embeddinggemma-biomed"])
    ap.add_argument("--mode", choices=["mean", "blur", "zero"], default="mean")
    ap.add_argument("--n-bg", type=int, default=3)
    ap.add_argument("--n-paras", type=int, default=12)
    ap.add_argument("--max-cases", type=int, default=200)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    cases = load_chexlocalize_cases(args.seg_jsons, args.img_root, max_cases=args.max_cases)
    print(f"[enc-audit] loaded {len(cases)} lesion cases on {device}", flush=True)

    results = {}
    for enc in args.encoders:
        print(f"[enc-audit] running {enc}...", flush=True)
        results[enc] = run_encoder_audit(cases, enc, args.mode, args.n_bg, args.n_paras, device)
        print(json.dumps(results[enc], indent=2), flush=True)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"[enc-audit] saved {args.out}")


if __name__ == "__main__":
    main()
