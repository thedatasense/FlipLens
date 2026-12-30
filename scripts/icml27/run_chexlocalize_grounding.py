"""CheXlocalize Same-Patient Causal Lesion-Occlusion Grounding Audit.

Eliminates the matched-patient noise floor (+/- 3-5 margin units) identified in
Appendix A of detecting_flips_and_image_unreliance.md by intervening on the
EXACT SAME radiograph using radiologist-annotated pathology masks from
`chexlocalize_seg/gt_segmentations_{val,test}.json`:

  1. Original radiograph
  2. Lesion-occluded radiograph (GT pathology mask replaced with mean/blurred fill)
  3. Matched-area background-occluded control (exact same pixel area, zero overlap
     with the GT lesion mask, M random seeds inside the image foreground)

Supports:
  - FlipLens (HuggingFace `saillab/FlipLens` or local checkpoints: binary or K-way)
  - Deployed VLMs (`google/medgemma-4b-it`, `google/medgemma-1.5-4b-it`,
    `google/medgemma-2-E4B-it`, `Qwen/Qwen2.5-VL-7B-Instruct`,
    `Qwen/Qwen3-VL-8B-Instruct`, `Qwen/Qwen3.5-4B`)
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import math
import os
import random
import re
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

CHEX_TO_PHRASE = {
    "Cardiomegaly": "cardiomegaly",
    "Pleural Effusion": "pleural effusion",
    "Pneumothorax": "pneumothorax",
    "Atelectasis": "atelectasis",
    "Consolidation": "consolidation",
    "Edema": "edema",
    "Lung Lesion": "nodule",
    "Airspace Opacity": "infiltrates",
    "Enlarged Cardiomediastinum": "cardiomegaly",
}


# ---------------------------------------------------------------------------
# Multi-format segmentation mask decoder (pure NumPy + PIL; pycocotools optional)
# ---------------------------------------------------------------------------

def _decode_coco_rle_string(counts_str: str | bytes, h: int, w: int) -> np.ndarray:
    """Decode COCO compressed RLE (LEB128 string) without requiring pycocotools."""
    if isinstance(counts_str, bytes):
        s = counts_str.decode("ascii")
    else:
        s = counts_str
    cnts: list[int] = []
    p = 0
    m = len(s)
    while p < m:
        x = 0
        k = 0
        more = 1
        while more:
            c = ord(s[p]) - 48
            x |= (c & 0x1F) << (5 * k)
            more = c & 0x20
            p += 1
            k += 1
            if not more and (c & 0x10):
                x |= -1 << (5 * k)
        if len(cnts) > 2:
            x += cnts[-2]
        cnts.append(x)
    return _decode_uncompressed_rle(cnts, h, w)


def _decode_uncompressed_rle(counts: list[int], h: int, w: int) -> np.ndarray:
    """Decode Fortran-order COCO uncompressed RLE counts into bool [H, W]."""
    total = h * w
    flat = np.zeros(total, dtype=bool)
    idx = 0
    val = False
    for c in counts:
        c = int(c)
        if val and c > 0:
            end = min(idx + c, total)
            flat[idx:end] = True
        idx += c
        val = not val
        if idx >= total:
            break
    return flat.reshape((h, w), order="F")


def decode_segmentation_mask(seg, image_hw: tuple[int, int]) -> np.ndarray:
    """Decode polygon list, COCO RLE dict (compressed or uncompressed), or binary
    ndarray/nested list into a boolean mask of shape (H, W)."""
    h, w = image_hw
    if isinstance(seg, np.ndarray):
        mask = seg.astype(bool)
        if mask.shape != (h, w):
            pil = Image.fromarray(mask.astype(np.uint8) * 255).resize((w, h), Image.NEAREST)
            mask = np.asarray(pil) > 127
        return mask

    if isinstance(seg, dict) and "counts" in seg and "size" in seg:
        sh, sw = int(seg["size"][0]), int(seg["size"][1])
        counts = seg["counts"]
        try:
            from pycocotools import mask as coco_mask  # type: ignore

            m = coco_mask.decode(seg).astype(bool)
        except Exception:
            if isinstance(counts, (str, bytes)):
                m = _decode_coco_rle_string(counts, sh, sw)
            else:
                m = _decode_uncompressed_rle(list(counts), sh, sw)
        if m.shape != (h, w):
            pil = Image.fromarray(m.astype(np.uint8) * 255).resize((w, h), Image.NEAREST)
            m = np.asarray(pil) > 127
        return m

    # Polygon(s): list of [x1, y1, x2, y2, ...] or list of [(x, y), ...]
    if isinstance(seg, list) and len(seg) > 0:
        # Nested 2D binary array check
        if isinstance(seg[0], list) and len(seg[0]) == w and len(seg) == h:
            return np.asarray(seg, dtype=np.float32) > 0.5
        canvas = Image.new("L", (w, h), 0)
        draw = ImageDraw.Draw(canvas)
        polys = seg if isinstance(seg[0], (list, tuple)) else [seg]
        for poly in polys:
            if not poly:
                continue
            if isinstance(poly[0], (list, tuple)) and len(poly[0]) == 2:
                pts = [(float(x), float(y)) for x, y in poly]
            elif len(poly) >= 6:
                pts = [(float(poly[i]), float(poly[i + 1])) for i in range(0, len(poly) - 1, 2)]
            else:
                continue
            if len(pts) >= 3:
                draw.polygon(pts, fill=1, outline=1)
        return np.asarray(canvas, dtype=np.uint8) > 0

    raise ValueError(f"Unsupported segmentation mask format: {type(seg)}")


# ---------------------------------------------------------------------------
# Causal same-patient occlusion helpers (exact area match, zero overlap)
# ---------------------------------------------------------------------------

def matched_background_mask(
    lesion_mask: np.ndarray,
    seed: int = 0,
    valid_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Construct a contiguous-when-possible background occlusion mask with:
      - EXACT same pixel area as `lesion_mask`
      - ZERO overlap with `lesion_mask`
      - Restricted to `valid_mask` (or non-lesion foreground) whenever sufficient pixels exist.
    """
    lm = np.asarray(lesion_mask, dtype=bool)
    h, w = lm.shape
    target_area = int(lm.sum())
    if target_area == 0:
        return np.zeros_like(lm, dtype=bool)

    available = ~lm
    if valid_mask is not None:
        cand = available & np.asarray(valid_mask, dtype=bool)
        if int(cand.sum()) >= target_area:
            available = cand
    if int(available.sum()) < target_area:
        raise ValueError(
            f"Not enough non-lesion pixels ({int(available.sum())}) to match lesion area ({target_area})."
        )

    rng = np.random.default_rng(seed)
    ys_av, xs_av = np.nonzero(available)

    # First try placing a compact square/box centered at a random available pixel,
    # then expand or trim deterministically so area == target_area with zero overlap.
    pick = int(rng.integers(0, len(ys_av)))
    cy, cx = int(ys_av[pick]), int(xs_av[pick])
    dist2 = (ys_av - cy) ** 2 + (xs_av - cx) ** 2
    order = np.argsort(dist2, kind="mergesort")
    chosen = order[:target_area]

    bg = np.zeros_like(lm, dtype=bool)
    bg[ys_av[chosen], xs_av[chosen]] = True
    return bg


def occlude_image(pil_img: Image.Image, mask: np.ndarray, mode: str = "mean") -> Image.Image:
    """Replace pixels where mask == True with local mean or blurred image values."""
    arr = np.asarray(pil_img.convert("RGB"), dtype=np.float32)
    m = np.asarray(mask, dtype=bool)
    if m.shape[:2] != arr.shape[:2]:
        m = np.asarray(Image.fromarray(m.astype(np.uint8) * 255).resize((arr.shape[1], arr.shape[0]), Image.NEAREST)) > 127
    if not m.any():
        return pil_img.convert("RGB").copy()
    out = arr.copy()
    if mode == "mean":
        fill = arr[~m].mean(axis=0) if (~m).any() else arr.mean(axis=(0, 1))
        out[m] = fill
    elif mode == "blur":
        blurred = np.asarray(pil_img.convert("RGB").filter(ImageFilter.GaussianBlur(radius=25)), dtype=np.float32)
        out[m] = blurred[m]
    elif mode == "zero":
        out[m] = 0.0
    else:
        raise ValueError(f"Unknown occlusion mode: {mode}")
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))


def _resolve_chex_path(img_key: str, img_root: str) -> str | None:
    """Resolve CheXlocalize image key (e.g. patient64741_study1_view1_frontal) to disk path."""
    if os.path.exists(img_key):
        return img_key
    m = re.search(r"(patient\d+)[/_](study\d+)[/_](view\d+_\w+)", img_key)
    if m:
        pat = os.path.join(img_root, "**", m.group(1), m.group(2), f"{m.group(3)}*")
        hits = glob.glob(pat, recursive=True)
        if hits:
            return hits[0]
    stem = os.path.splitext(os.path.basename(img_key))[0]
    hits = glob.glob(os.path.join(img_root, "**", f"{stem}.*"), recursive=True)
    return hits[0] if hits else None


def load_chexlocalize_cases(seg_json_paths: list[str], img_root: str, max_cases: int = 0) -> list[dict]:
    """Load positive (image, finding, segmentation) cases from CheXlocalize JSONs."""
    cases = []
    for sp in seg_json_paths:
        if not os.path.exists(sp):
            continue
        data = json.load(open(sp))
        for img_key, findings_dict in sorted(data.items()):
            ip = _resolve_chex_path(img_key, img_root)
            if not ip or not isinstance(findings_dict, dict):
                continue
            for finding, seg in findings_dict.items():
                if finding not in CHEX_TO_PHRASE or not seg:
                    continue
                # Skip empty masks encoded as dict/list with zero counts
                if isinstance(seg, dict) and seg.get("counts") in ([], ""):
                    continue
                cases.append({
                    "image_key": img_key,
                    "image_path": ip,
                    "finding": finding,
                    "phrase": CHEX_TO_PHRASE[finding],
                    "seg": seg,
                })
    if max_cases and len(cases) > max_cases:
        cases = random.Random(0).sample(cases, max_cases)
    return cases


def _paired_stats(lesion_drops: list[float], bg_drops: list[float]) -> dict:
    ld = np.asarray(lesion_drops, dtype=np.float64)
    bd = np.asarray(bg_drops, dtype=np.float64)
    diff = ld - bd
    n = len(diff)
    if n == 0:
        return {"n": 0}
    sd = float(diff.std(ddof=1)) if n > 1 else 0.0
    cohens_d = float(diff.mean() / sd) if sd > 0 else float("nan")
    try:
        from scipy.stats import wilcoxon

        p_val = float(wilcoxon(diff, alternative="greater").pvalue) if np.any(diff != 0) else 1.0
    except Exception:
        p_val = float("nan")
    return {
        "n": n,
        "mean_drop_lesion": float(ld.mean()),
        "std_drop_lesion": float(ld.std(ddof=1)) if n > 1 else 0.0,
        "mean_drop_bg": float(bd.mean()),
        "std_drop_bg": float(bd.std(ddof=1)) if n > 1 else 0.0,
        "mean_paired_diff": float(diff.mean()),
        "frac_lesion_gt_bg": float(np.mean(diff > 0)),
        "lesion_selectivity_ratio": float(ld.mean() / (abs(bd.mean()) + 1e-6)),
        "cohens_d": cohens_d,
        "wilcoxon_p_greater": p_val,
    }


def eval_fliplens_hf(cases: list[dict], model_id: str, mode: str, n_bg: int, out_path: str) -> dict:
    """Evaluate HuggingFace `saillab/FlipLens` (v2.1) on paired lesion vs. background occlusions."""
    import torch
    import torch.nn.functional as F
    from transformers import AutoModel, AutoProcessor
    from babygemma.templates import paraphrases_for

    device = "cuda" if torch.cuda.is_available() else "cpu"
    enc_dtype = torch.bfloat16 if device == "cuda" else torch.float32
    model = AutoModel.from_pretrained(model_id, trust_remote_code=True).to(device).eval()
    ms_proc = AutoProcessor.from_pretrained("google/medsiglip-448")
    ms_enc = AutoModel.from_pretrained("google/medsiglip-448", torch_dtype=enc_dtype).to(device).eval()

    def _encode_batch(pil_images: list[Image.Image]):
        big = [im.resize((896, 896)) for im in pil_images]
        px = ms_proc(images=big, return_tensors="pt", size={"height": 896, "width": 896})["pixel_values"].to(device, enc_dtype)
        hs = ms_enc.vision_model(pixel_values=px, interpolate_pos_encoding=True).last_hidden_state
        bsz, n_tok, dim = hs.shape
        g = int(n_tok ** 0.5)
        k = max(1, g // 16)
        grid = hs.float().transpose(1, 2).reshape(bsz, dim, g, g)
        patch = F.avg_pool2d(grid, k, k).flatten(2).transpose(1, 2)
        px2 = ms_proc(images=pil_images, return_tensors="pt")["pixel_values"].to(device, enc_dtype)
        im_feat = ms_enc.get_image_features(pixel_values=px2)
        if not isinstance(im_feat, torch.Tensor):
            im_feat = im_feat.pooler_output
        ground = F.normalize(im_feat.float(), dim=-1)
        return patch, ground

    per_case = []
    lesion_drops, bg_drops, route_flips = [], [], []
    high_conf_ld, high_conf_bd = [], []

    for ci, c in enumerate(cases):
        img = Image.open(c["image_path"]).convert("RGB")
        w, h = img.size
        try:
            lmask = decode_segmentation_mask(c["seg"], (h, w))
            if int(lmask.sum()) < 50:
                continue
            arr_gray = np.asarray(img.convert("L"))
            fg = arr_gray > 5
            bg_masks = [matched_background_mask(lmask, seed=ci * 100 + m, valid_mask=fg) for m in range(n_bg)]
        except Exception as e:
            continue

        paras = [f"is there {c['phrase']}?"] + [p["text"] for p in paraphrases_for(c["phrase"])[:7]]
        imgs_batch = [img, occlude_image(img, lmask, mode)] + [occlude_image(img, bm, mode) for bm in bg_masks]

        with torch.no_grad():
            vf, gnd = _encode_batch(imgs_batch)
            ids, ap = model.encode_questions(paras)
            ids, ap = ids.to(device), ap.to(device)

            # Score all (image_variant x paraphrase) pairs
            P = len(paras)
            V = len(imgs_batch)
            margins = np.zeros((V, P), dtype=np.float32)
            for vi in range(V):
                out = model.predict_with_margin(
                    input_ids=ids,
                    vision_features=vf[vi : vi + 1].expand(P, -1, -1),
                    ground=gnd[vi : vi + 1].expand(P, -1),
                    ans_pos=ap,
                )
                margins[vi] = out["margin"].detach().float().cpu().numpy()

        # Canonical phrasing (index 0)
        m_orig = float(margins[0, 0])
        m_les = float(margins[1, 0])
        m_bg = float(np.mean(margins[2:, 0]))
        d_les = m_orig - m_les
        d_bg = m_orig - m_bg
        lesion_drops.append(d_les)
        bg_drops.append(d_bg)
        if abs(m_orig) >= 1.0:
            high_conf_ld.append(d_les)
            high_conf_bd.append(d_bg)

        # Same-patient paraphrase route-flip: does at least one paraphrase rely strongly
        # on the lesion (drop > 0.5) while another stays insensitive (drop <= 0.1)?
        d_les_all = margins[0] - margins[1]
        rflip = int(np.max(d_les_all) > 0.5 and np.min(d_les_all) <= 0.1)
        route_flips.append(rflip)

        per_case.append({
            "image_key": c["image_key"],
            "finding": c["finding"],
            "lesion_area_frac": float(lmask.mean()),
            "m_orig": m_orig,
            "m_lesion": m_les,
            "m_bg_mean": m_bg,
            "drop_lesion": d_les,
            "drop_bg": d_bg,
            "lesion_route_flip": rflip,
            "drop_lesion_by_para": [float(x) for x in d_les_all],
        })
        if (ci + 1) % 25 == 0:
            print(f"[chexloc] {ci + 1}/{len(cases)} processed", flush=True)

    res = {
        "model": model_id,
        "occlusion_mode": mode,
        "n_bg_controls": n_bg,
        "all_cases": _paired_stats(lesion_drops, bg_drops),
        "high_conf_abs_m_ge_1": _paired_stats(high_conf_ld, high_conf_bd),
        "lesion_route_flip_rate": float(np.mean(route_flips)) if route_flips else float("nan"),
        "per_case": per_case,
    }
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(res, f, indent=2)
    print(f"[chexloc] saved {out_path}: {res['all_cases']}")
    return res


def eval_deployed_vlm_chexloc(
    cases: list[dict], model_type: str, mode: str, n_bg: int, out_path: str, load_4bit: bool = False
) -> dict:
    """Evaluate deployed MedGemma 1/1.5/2 or Qwen2.5-VL/3-VL/3.5 on paired lesion vs. background occlusions."""
    import torch
    from run_deployed_vlm_kway import _choice_token_ids, _format_inputs, load_vlm

    mdl, proc, mid = load_vlm(model_type, load_4bit=load_4bit)
    device = next(mdl.parameters()).device
    no_id, yes_id = _choice_token_ids(proc.tokenizer, ["No", "Yes"])

    per_case, lesion_drops, bg_drops = [], [], []
    high_conf_ld, high_conf_bd = [], []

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

        prompt = (
            f"You are a medical imaging expert. Is there {c['phrase']} in this chest radiograph? "
            "Respond with only Yes or No.\nAnswer:"
        )
        imgs_batch = [img, occlude_image(img, lmask, mode)] + [occlude_image(img, bm, mode) for bm in bg_masks]
        margins = []
        with torch.no_grad():
            for im_v in imgs_batch:
                inp = _format_inputs(model_type, proc, im_v, prompt, device)
                lg = mdl(**inp, use_cache=False).logits[0, -1]
                margins.append(float((lg[yes_id] - lg[no_id]).float().cpu().item()))

        m_orig, m_les, m_bg = margins[0], margins[1], float(np.mean(margins[2:]))
        d_les, d_bg = m_orig - m_les, m_orig - m_bg
        lesion_drops.append(d_les)
        bg_drops.append(d_bg)
        if abs(m_orig) >= 1.0:
            high_conf_ld.append(d_les)
            high_conf_bd.append(d_bg)
        per_case.append({
            "image_key": c["image_key"],
            "finding": c["finding"],
            "lesion_area_frac": float(lmask.mean()),
            "m_orig": m_orig,
            "m_lesion": m_les,
            "m_bg_mean": m_bg,
            "drop_lesion": d_les,
            "drop_bg": d_bg,
        })
        if (ci + 1) % 25 == 0:
            print(f"[chexloc:{model_type}] {ci + 1}/{len(cases)} processed", flush=True)

    res = {
        "model": mid,
        "model_type": model_type,
        "load_4bit": load_4bit,
        "occlusion_mode": mode,
        "n_bg_controls": n_bg,
        "all_cases": _paired_stats(lesion_drops, bg_drops),
        "high_conf_abs_m_ge_1": _paired_stats(high_conf_ld, high_conf_bd),
        "per_case": per_case,
    }
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(res, f, indent=2)
    print(f"[chexloc:{model_type}] saved {out_path}: {res['all_cases']}")
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seg-jsons", nargs="+", required=True)
    ap.add_argument("--img-root", required=True)
    ap.add_argument(
        "--model-type",
        choices=[
            "fliplens",
            "medgemma-4b",
            "medgemma-1.5-4b",
            "medgemma-2-e4b",
            "qwen2.5-vl-7b",
            "qwen3-vl-8b",
            "qwen3.5-4b",
        ],
        default="fliplens",
    )
    ap.add_argument("--model-id", default="saillab/FlipLens")
    ap.add_argument("--load-4bit", action="store_true", help="4-bit NF4 quant for tighter VRAM")
    ap.add_argument("--mode", choices=["mean", "blur", "zero"], default="mean")
    ap.add_argument("--n-bg", type=int, default=3)
    ap.add_argument("--max-cases", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    cases = load_chexlocalize_cases(args.seg_jsons, args.img_root, max_cases=args.max_cases)
    print(f"[chexloc] loaded {len(cases)} valid lesion cases")
    if args.model_type == "fliplens":
        eval_fliplens_hf(cases, args.model_id, args.mode, args.n_bg, args.out)
    else:
        eval_deployed_vlm_chexloc(cases, args.model_type, args.mode, args.n_bg, args.out, load_4bit=args.load_4bit)


if __name__ == "__main__":
    main()
