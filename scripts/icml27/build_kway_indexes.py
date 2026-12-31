"""Build balanced K-way FlipLens indexes (K=8 Finding, K=4 Differential MCQ, K=4 Count)
from the datasets cached in hf://buckets/binesh/tbucket.

Tasks built:
  - k8_finding : 8-way primary thoracic finding classification
                 ("normal", "cardiomegaly", "effusion", "pneumothorax",
                  "atelectasis", "consolidation", "nodule", "infiltrates")
  - k4_mcq     : 4-way differential MCQ ("A", "B", "C", "D") balanced 25% per letter
                 (1 positive finding + 3 negative findings from the same radiograph)
  - k4_count   : 4-way ordinal finding count ("0", "1", "2", "3" for 0, 1, 2, 3+)

Splits:
  - train / val    : PadChest (derived from fliplens_cache/index_padchest_balanced_full.json
                     or padchest_questions.csv), split deterministically by patient/image id
  - ood_vindr      : VinDr-CXR (unseen hospital)
  - ood_chexpert   : CheXlocalize / CheXpert (unseen hospital)

Optional `--encode-missing` runs frozen MedSigLIP-448 (896x896) on any OOD images
not yet present in medsiglip_feats.pt / medsiglip_pooled.pt and writes merged caches.
"""
from __future__ import annotations

import argparse
import csv
import glob
import hashlib
import json
import os
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

from babygemma.templates import (
    count_paraphrases,
    mcq_paraphrases,
    multiclass_finding_paraphrases,
)

# Canonical 8-class vocabulary shared across PadChest, VinDr, and CheXpert/CheXlocalize.
FINDINGS_7 = [
    "cardiomegaly",
    "effusion",
    "pneumothorax",
    "atelectasis",
    "consolidation",
    "nodule",
    "infiltrates",
]
K8_CLASSES = ["normal"] + FINDINGS_7
K4_MCQ_CLASSES = ["A", "B", "C", "D"]
K4_COUNT_CLASSES = ["0", "1", "2", "3"]

# Map source dataset label names -> canonical FINDINGS_7 key (or None if unmapped).
LABEL_CANON = {
    "cardiomegaly": "cardiomegaly",
    "effusion": "effusion",
    "pleural effusion": "effusion",
    "pneumothorax": "pneumothorax",
    "atelectasis": "atelectasis",
    "consolidation": "consolidation",
    "nodule": "nodule",
    "nodule/mass": "nodule",
    "mass": "nodule",
    "infiltration": "infiltrates",
    "infiltrates": "infiltrates",
    "airspace opacity": "infiltrates",
    "lung opacity": "infiltrates",
    "edema": "infiltrates",
}

PHRASE_DISPLAY = {
    "cardiomegaly": "cardiomegaly",
    "effusion": "pleural effusion",
    "pneumothorax": "pneumothorax",
    "atelectasis": "atelectasis",
    "consolidation": "consolidation",
    "nodule": "nodule",
    "infiltrates": "infiltrates",
}

CHEX_COLS = {
    "Cardiomegaly": "cardiomegaly",
    "Pleural Effusion": "effusion",
    "Pneumothorax": "pneumothorax",
    "Atelectasis": "atelectasis",
    "Consolidation": "consolidation",
    "Lung Lesion": "nodule",
    "Airspace Opacity": "infiltrates",
}


def _hash_split(key: str, train_frac: float = 0.85) -> str:
    h = int(hashlib.md5(key.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    return "train" if h < train_frac else "val"


def _extract_patient_id(image_path: str, source: str) -> str:
    """Best-effort patient ID extraction so train/val never leaks the same patient."""
    base = os.path.basename(image_path)
    if source == "chexpert":
        m = re.search(r"(patient\d+)", image_path)
        if m:
            return f"cxp:{m.group(1)}"
    if source == "nih":
        m = re.match(r"(\d+)_\d+", base)
        if m:
            return f"nih:{m.group(1)}"
    if source == "padchest":
        # PadChest ImageID often shares prefix before '_' for same study/patient
        stem = os.path.splitext(base)[0]
        return f"pc:{stem.split('_')[0]}"
    return f"{source}:{base}"


def _canon_finding_from_text(text: str) -> str | None:
    t = text.strip().lower()
    if t in LABEL_CANON:
        return LABEL_CANON[t]
    for raw, canon in LABEL_CANON.items():
        if raw in t:
            return canon
    return None


def load_padchest_labels_from_index(index_path: str) -> dict[str, set[str]]:
    """Recover per-image multi-label finding sets from PadChest balanced JSON index."""
    rows = json.load(open(index_path))
    img_labels: dict[str, set[str]] = defaultdict(set)
    for r in rows:
        ip = r.get("image_path")
        if not ip:
            continue
        img_labels.setdefault(ip, set())
        ans = str(r.get("answer", "")).strip().lower()
        q = str(r.get("question", "")).strip().lower()
        if ans == "yes":
            ph = _canon_finding_from_text(q)
            if ph:
                img_labels[ip].add(ph)
    return dict(img_labels)


def load_vindr_labels(vindr_csv: str, png_dir: str | None = None) -> dict[str, set[str]]:
    """Load VinDr-CXR image->finding set from vindr_questions_full.csv."""
    img_labels: dict[str, set[str]] = defaultdict(set)
    path_by_id: dict[str, str] = {}
    if png_dir and os.path.isdir(png_dir):
        for p in glob.glob(os.path.join(png_dir, "**", "*.png"), recursive=True):
            path_by_id[os.path.splitext(os.path.basename(p))[0]] = p
    with open(vindr_csv, newline="") as f:
        for r in csv.DictReader(f):
            iid = (r.get("image_id") or "").strip()
            if not iid:
                continue
            if path_by_id:
                if iid not in path_by_id:
                    continue
                key = path_by_id[iid]
            else:
                key = f"{iid}.png"
            img_labels.setdefault(key, set())
            ph = _canon_finding_from_text(r.get("gt_finding", ""))
            if ph:
                img_labels[key].add(ph)
    return dict(img_labels)


def load_chexlocalize_labels(csv_paths: list[str], img_root: str | None = None) -> dict[str, set[str]]:
    """Load CheXlocalize/CheXpert val+test image->finding sets."""
    img_labels: dict[str, set[str]] = defaultdict(set)
    for cp in csv_paths:
        if not os.path.exists(cp):
            continue
        with open(cp, newline="") as f:
            for r in csv.DictReader(f):
                rel = (r.get("Path") or r.get("path") or r.get("image_path") or "").strip()
                if not rel:
                    continue
                # Normalize path relative to img_root if provided
                if img_root:
                    # Handle paths like "CheXpert-v1.0/valid/patient..." or "CheXpert/val/patient..."
                    m = re.search(r"(patient\d+/.+)$", rel)
                    if m:
                        cands = glob.glob(os.path.join(img_root, "**", m.group(1)), recursive=True)
                        if not cands:
                            continue
                        key = cands[0]
                    else:
                        cand = os.path.join(img_root, rel)
                        key = cand if os.path.exists(cand) else rel
                else:
                    key = rel
                img_labels.setdefault(key, set())
                for col, canon in CHEX_COLS.items():
                    val = str(r.get(col, "")).strip()
                    if val in ("1", "1.0", "true", "True"):
                        img_labels[key].add(canon)
    return dict(img_labels)


def load_nih_labels(
    nih_csv: str,
    nih_img_dir: str,
    per_group: int = 550,
    seed: int = 0,
    fetch_from_bucket: str | None = None,
) -> dict[str, set[str]]:
    """Load patient-disjoint stratified NIH ChestX-ray14 image->finding sets.

    Selects up to `per_group` images for each single-label K8 class and each
    ordinal count (0, 1, 2, 3+), optionally batch-downloading only the selected
    PNGs from `hf://buckets/<bucket>/nih/<Image Index>`.
    """
    nih_map = {
        "Cardiomegaly": "cardiomegaly",
        "Effusion": "effusion",
        "Pneumothorax": "pneumothorax",
        "Atelectasis": "atelectasis",
        "Consolidation": "consolidation",
        "Nodule": "nodule",
        "Mass": "nodule",
        "Infiltration": "infiltrates",
        "Edema": "infiltrates",
    }
    rng = random.Random(seed)
    os.makedirs(nih_img_dir, exist_ok=True)

    raw_by_img: dict[str, set[str]] = {}
    groups: dict[str, list[str]] = defaultdict(list)
    with open(nih_csv, newline="") as f:
        for r in csv.DictReader(f):
            iid = (r.get("Image Index") or "").strip()
            if not iid or iid.startswith("._"):
                continue
            raw_labs = [x.strip() for x in (r.get("Finding Labels") or "").split("|") if x.strip()]
            if raw_labs == ["No Finding"]:
                mapped: set[str] = set()
            else:
                mapped = {nih_map[x] for x in raw_labs if x in nih_map}
                # Skip images that have other NIH abnormalities outside FINDINGS_7 when calling "normal"
                if not mapped and any(x != "No Finding" for x in raw_labs):
                    continue
            raw_by_img[iid] = mapped
            if len(mapped) == 0:
                groups["k8:normal"].append(iid)
            elif len(mapped) == 1:
                groups[f"k8:{next(iter(mapped))}"].append(iid)
            groups[f"cnt:{min(len(mapped), 3)}"].append(iid)

    selected: set[str] = set()
    for g_key, cands in sorted(groups.items()):
        pool = sorted(cands)
        rng.shuffle(pool)
        selected.update(pool[:per_group])

    if fetch_from_bucket:
        to_dl = [
            (f"nih/{iid}", os.path.join(nih_img_dir, iid))
            for iid in sorted(selected)
            if not os.path.exists(os.path.join(nih_img_dir, iid))
        ]
        if to_dl:
            print(f"[nih] downloading {len(to_dl)} selected PNGs from hf://buckets/{fetch_from_bucket}/nih/ ...", flush=True)
            from bucket_io import resolve_hf_token
            from huggingface_hub import download_bucket_files  # type: ignore

            tok = resolve_hf_token()
            chunk_sz = 500
            for lo in range(0, len(to_dl), chunk_sz):
                download_bucket_files(fetch_from_bucket, files=to_dl[lo : lo + chunk_sz], token=tok)

    out: dict[str, set[str]] = {}
    for iid in sorted(selected):
        p = os.path.join(nih_img_dir, iid)
        if os.path.exists(p):
            out[p] = raw_by_img[iid]
    return out


def _source_for_path(image_path: str, default_source: str) -> str:
    if default_source != "in_domain":
        return default_source
    base = os.path.basename(image_path)
    if re.match(r"^\d{8}_\d{3}\.png$", base):
        return "nih"
    return "padchest"


def _balance_records(
    records: list[dict],
    rng: random.Random,
    cap_per_class: int = 0,
    required_classes: list[str] | None = None,
) -> list[dict]:
    """Strictly uniformly balance records (exact 1/K per class). Never returns unbalanced fallbacks."""
    by: dict[str, list[dict]] = defaultdict(list)
    for r in records:
        by[r["answer"]].append(r)
    classes = list(required_classes) if required_classes is not None else sorted(by.keys())
    if len(classes) < 2:
        return []
    if any(len(by.get(c, [])) == 0 for c in classes):
        return []
    n = min(len(by[c]) for c in classes)
    if cap_per_class > 0:
        n = min(n, cap_per_class)
    if n < 2:
        return []
    out = []
    for k in sorted(classes):
        out.extend(rng.sample(by[k], n))
    rng.shuffle(out)
    return out


def build_k8_finding_records(
    img_labels: dict[str, set[str]],
    source: str,
    split_fn,
    rng: random.Random,
    cap_per_class: int = 0,
    prefer_single_label: bool = True,
) -> list[dict]:
    """Build strictly 1/8-balanced 8-way primary finding records.

    Prefers pure single-label radiographs first; if a rare finding has fewer
    single-label cases than other classes in a split, tops up ONLY under-represented
    classes using multi-label radiographs (2-label before 3-label), assigning each
    image at most once to its rarest present finding.
    """
    paras = multiclass_finding_paraphrases()
    single_by_split: dict[str, list[tuple[str, str, str]]] = defaultdict(list)
    multi_by_split: dict[str, list[tuple[int, str, list[str], str]]] = defaultdict(list)

    for ip, labs in sorted(img_labels.items()):
        src = _source_for_path(ip, source)
        sp = split_fn(ip, src) if source == "in_domain" else split_fn(ip)
        mapped = sorted(labs & set(FINDINGS_7))
        if len(mapped) == 0:
            single_by_split[sp].append((ip, "normal", src))
        elif len(mapped) == 1:
            single_by_split[sp].append((ip, mapped[0], src))
        elif not prefer_single_label:
            single_by_split[sp].append((ip, rng.choice(mapped), src))
        else:
            multi_by_split[sp].append((len(mapped), ip, mapped, src))

    by_split: dict[str, list[dict]] = defaultdict(list)
    cid = 0
    all_splits = sorted(set(single_by_split) | set(multi_by_split))
    for sp in all_splits:
        chosen = list(single_by_split[sp])
        counts = Counter(cls for _, cls, _ in chosen)
        if prefer_single_label and multi_by_split[sp]:
            # Top up rare positive classes using lowest-cardinality multi-label images first
            target_goal = max(counts.values()) if counts else 0
            if cap_per_class > 0:
                sp_cap = int(cap_per_class * (0.85 if sp == "train" else 0.15)) if sp in ("train", "val") else cap_per_class
                target_goal = min(max(target_goal, sp_cap), sp_cap)
            for _, ip, mapped, src in sorted(multi_by_split[sp], key=lambda x: (x[0], x[1])):
                rarest_cls = min(mapped, key=lambda c: (counts[c], c))
                if target_goal == 0 or counts[rarest_cls] < target_goal:
                    chosen.append((ip, rarest_cls, src))
                    counts[rarest_cls] += 1

        for ip, cls, src in chosen:
            by_split[sp].append({
                "uid": f"{src}_k8:{cid}",
                "image_path": ip,
                "question": "what is the primary finding on this chest x-ray?",
                "answer": cls,
                "paraphrases": paras,
                "split": sp,
                "source": src,
                "patient_id": _extract_patient_id(ip, src),
            })
            cid += 1

    out = []
    for sp, recs in by_split.items():
        if sp in ("train", "val"):
            cap = int(cap_per_class * (0.85 if sp == "train" else 0.15)) if cap_per_class else 0
        else:
            cap = cap_per_class
        out.extend(_balance_records(recs, rng, cap_per_class=cap, required_classes=K8_CLASSES))
    return out


def build_k4_mcq_records(
    img_labels: dict[str, set[str]],
    source: str,
    split_fn,
    rng: random.Random,
    cap_per_class: int = 0,
) -> list[dict]:
    """Build balanced 4-way differential MCQ records (A/B/C/D at exactly 25% each)."""
    by_split: dict[str, list[dict]] = defaultdict(list)
    cid = 0
    pos_idx = 0
    for ip, labs in sorted(img_labels.items()):
        pos = sorted(labs & set(FINDINGS_7))
        neg = [f for f in FINDINGS_7 if f not in labs]
        if not pos or len(neg) < 3:
            continue
        src = _source_for_path(ip, source)
        gt = rng.choice(pos)
        distractors = rng.sample(neg, 3)
        # Rotate true option position round-robin for strict 25% A/B/C/D balance
        letter_i = pos_idx % 4
        pos_idx += 1
        options_keys = distractors.copy()
        options_keys.insert(letter_i, gt)
        options_disp = [PHRASE_DISPLAY[k] for k in options_keys]
        ans_letter = K4_MCQ_CLASSES[letter_i]
        q_canon = (
            f"which finding is present? "
            f"A) {options_disp[0]} B) {options_disp[1]} C) {options_disp[2]} D) {options_disp[3]}"
        )
        sp = split_fn(ip, src) if source == "in_domain" else split_fn(ip)
        by_split[sp].append({
            "uid": f"{src}_mcq:{cid}",
            "image_path": ip,
            "question": q_canon,
            "answer": ans_letter,
            "gt_finding": gt,
            "options": options_disp,
            "paraphrases": mcq_paraphrases(options_disp),
            "split": sp,
            "source": src,
            "patient_id": _extract_patient_id(ip, src),
        })
        cid += 1
    out = []
    for sp, recs in by_split.items():
        if sp in ("train", "val"):
            cap = int(cap_per_class * (0.85 if sp == "train" else 0.15)) if cap_per_class else 0
        else:
            cap = cap_per_class
        out.extend(_balance_records(recs, rng, cap_per_class=cap, required_classes=K4_MCQ_CLASSES))
    return out


def build_k4_count_records(
    img_labels: dict[str, set[str]],
    source: str,
    split_fn,
    rng: random.Random,
    cap_per_class: int = 0,
) -> list[dict]:
    """Build balanced 4-way ordinal finding-count records (0, 1, 2, 3+)."""
    paras = count_paraphrases()
    by_split: dict[str, list[dict]] = defaultdict(list)
    cid = 0
    for ip, labs in sorted(img_labels.items()):
        src = _source_for_path(ip, source)
        cnt = min(len(labs & set(FINDINGS_7)), 3)
        ans = str(cnt)
        sp = split_fn(ip, src) if source == "in_domain" else split_fn(ip)
        by_split[sp].append({
            "uid": f"{src}_cnt:{cid}",
            "image_path": ip,
            "question": "how many thoracic findings are present (0, 1, 2, or 3 for 3+)?",
            "answer": ans,
            "paraphrases": paras,
            "split": sp,
            "source": src,
            "patient_id": _extract_patient_id(ip, src),
        })
        cid += 1
    out = []
    for sp, recs in by_split.items():
        if sp in ("train", "val"):
            cap = int(cap_per_class * (0.85 if sp == "train" else 0.15)) if cap_per_class else 0
        else:
            cap = cap_per_class
        out.extend(_balance_records(recs, rng, cap_per_class=cap, required_classes=K4_COUNT_CLASSES))
    return out


def encode_missing_images(
    image_paths: list[str],
    base_feats_path: str | None,
    base_pooled_path: str | None,
    out_feats_path: str,
    out_pooled_path: str,
    batch_size: int = 32,
) -> None:
    """Encode any image paths not in the base cache with MedSigLIP-448 (896x896)
    and write merged fp16 patch-feature + attention-pooled caches."""
    import torch
    from PIL import Image
    from babygemma.vision import IMAGE_SIZE, MODEL_ID

    existing_f_paths, existing_f = [], None
    existing_p_paths, existing_p = [], None
    if base_feats_path and os.path.exists(base_feats_path):
        d = torch.load(base_feats_path, map_location="cpu")
        existing_f_paths = list(d["paths"])
        existing_f = d["feats"]
    if base_pooled_path and os.path.exists(base_pooled_path):
        d = torch.load(base_pooled_path, map_location="cpu")
        existing_p_paths = list(d["paths"])
        existing_p = d["pooled"]

    have_base = {os.path.basename(p) for p in existing_f_paths} & {
        os.path.basename(p) for p in existing_p_paths
    }
    missing = [p for p in sorted(set(image_paths)) if os.path.basename(p) not in have_base and os.path.exists(p)]
    print(f"[encode] already cached={len(have_base)}, missing on disk={len(missing)}", flush=True)
    if not missing:
        if base_feats_path and out_feats_path != base_feats_path:
            torch.save({"paths": existing_f_paths, "feats": existing_f}, out_feats_path)
        if base_pooled_path and out_pooled_path != base_pooled_path:
            torch.save({"paths": existing_p_paths, "pooled": existing_p}, out_pooled_path)
        return

    from transformers import AutoModel, AutoProcessor
    import torch.nn.functional as F

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
    proc = AutoProcessor.from_pretrained(MODEL_ID)
    mdl = AutoModel.from_pretrained(MODEL_ID, dtype=dtype).to(device).eval()
    vmodel = mdl.vision_model

    new_paths, new_feats, new_pooled = [], [], []
    with torch.no_grad():
        for lo in range(0, len(missing), batch_size):
            chunk = missing[lo : lo + batch_size]
            imgs, valid_p = [], []
            for p in chunk:
                try:
                    imgs.append(Image.open(p).convert("RGB"))
                    valid_p.append(p)
                except Exception:
                    continue
            if not imgs:
                continue
            big = [im.resize((IMAGE_SIZE, IMAGE_SIZE)) for im in imgs]
            px = proc(images=big, return_tensors="pt",
                      size={"height": IMAGE_SIZE, "width": IMAGE_SIZE})["pixel_values"].to(device, dtype)
            out = vmodel(pixel_values=px, interpolate_pos_encoding=True)
            hs = out.last_hidden_state  # [B, 4096, 1152]
            B, N, D = hs.shape
            g = int(N ** 0.5)
            k = max(1, g // 16)
            grid = hs.float().transpose(1, 2).reshape(B, D, g, g)
            pooled_patch = F.avg_pool2d(grid, kernel_size=k, stride=k).flatten(2).transpose(1, 2)
            px_448 = proc(images=imgs, return_tensors="pt")["pixel_values"].to(device, dtype)
            im_feat = mdl.get_image_features(pixel_values=px_448)
            if not isinstance(im_feat, torch.Tensor):
                im_feat = im_feat.pooler_output
            gnd = F.normalize(im_feat.float(), dim=-1)
            new_paths.extend(valid_p)
            new_feats.append(pooled_patch.half().cpu())
            new_pooled.append(gnd.half().cpu())
            if (lo // batch_size) % 10 == 0:
                print(f"  encoded {min(lo + batch_size, len(missing))}/{len(missing)}", flush=True)

    all_f_paths = existing_f_paths + new_paths
    all_f = torch.cat(([existing_f] if existing_f is not None else []) + new_feats, dim=0)
    all_p_paths = existing_p_paths + new_paths
    all_p = torch.cat(([existing_p] if existing_p is not None else []) + new_pooled, dim=0)

    os.makedirs(os.path.dirname(os.path.abspath(out_feats_path)), exist_ok=True)
    torch.save({"paths": all_f_paths, "feats": all_f}, out_feats_path)
    torch.save({"paths": all_p_paths, "pooled": all_p}, out_pooled_path)
    print(f"[encode] saved {len(all_f_paths)} features -> {out_feats_path}, {out_pooled_path}")


def _print_stats(name: str, recs: list[dict]) -> None:
    print(f"\n[{name}] total={len(recs)} unique_imgs={len({r['image_path'] for r in recs})}")
    train_pids = {r["patient_id"] for r in recs if r["split"] == "train"}
    val_pids = {r["patient_id"] for r in recs if r["split"] == "val"}
    print(f"  train/val patient overlap={len(train_pids & val_pids)} (must be 0)")
    for sp in ("train", "val", "ood_vindr", "ood_chexpert"):
        sub = [r for r in recs if r["split"] == sp]
        if not sub:
            continue
        cnt = Counter(r["answer"] for r in sub)
        print(f"  {sp:12s} n={len(sub):6d}  classes={dict(sorted(cnt.items()))}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["k8_finding", "k4_mcq", "k4_count", "all"], default="all")
    ap.add_argument("--padchest-index", default="/content/fliplens_cache/index_padchest_balanced_full.json")
    ap.add_argument("--nih-csv", default=None, help="Path to NIH Data_Entry_2017_v2020.csv")
    ap.add_argument("--nih-img-dir", default="/content/nih")
    ap.add_argument("--auto-nih", action="store_true",
                    help="Auto-fetch NIH Data_Entry CSV from HF and stratified PNGs from bucket/nih/")
    ap.add_argument("--nih-per-group", type=int, default=550)
    ap.add_argument("--bucket", default="binesh/tbucket")
    ap.add_argument("--vindr-csv", default=None)
    ap.add_argument("--vindr-png-dir", default=None)
    ap.add_argument("--chex-csvs", nargs="*", default=[])
    ap.add_argument("--chex-img-dir", default=None)
    ap.add_argument("--out-dir", default="/content/kway_data")
    ap.add_argument("--cap-per-class", type=int, default=1500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--encode-missing", action="store_true")
    ap.add_argument("--base-feats", default="/content/fliplens_cache/medsiglip_feats.pt")
    ap.add_argument("--base-pooled", default="/content/fliplens_cache/medsiglip_pooled.pt")
    ap.add_argument("--batch-size", type=int, default=48)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)

    pc_labels = load_padchest_labels_from_index(args.padchest_index) if os.path.exists(args.padchest_index) else {}
    print(f"[labels] padchest images={len(pc_labels)}")

    nih_csv = args.nih_csv
    if args.auto_nih and (not nih_csv or not os.path.exists(nih_csv)):
        from huggingface_hub import hf_hub_download  # type: ignore

        nih_csv = hf_hub_download(
            "alkzar90/NIH-Chest-X-ray-dataset",
            "data/Data_Entry_2017_v2020.csv",
            repo_type="dataset",
        )
    nih_labels = (
        load_nih_labels(
            nih_csv,
            args.nih_img_dir,
            per_group=args.nih_per_group,
            seed=args.seed,
            fetch_from_bucket=args.bucket if args.auto_nih else None,
        )
        if nih_csv and os.path.exists(nih_csv)
        else {}
    )
    print(f"[labels] nih images={len(nih_labels)}")

    in_dom_labels = {**pc_labels, **nih_labels}
    print(f"[labels] combined in-domain (padchest+nih) images={len(in_dom_labels)}")

    vindr_labels = load_vindr_labels(args.vindr_csv, args.vindr_png_dir) if args.vindr_csv and os.path.exists(args.vindr_csv) else {}
    print(f"[labels] vindr images={len(vindr_labels)}")
    chex_labels = load_chexlocalize_labels(args.chex_csvs, args.chex_img_dir) if args.chex_csvs else {}
    print(f"[labels] chexpert images={len(chex_labels)}")

    tasks = ["k8_finding", "k4_mcq", "k4_count"] if args.task == "all" else [args.task]
    needed_imgs: set[str] = set()
    in_dom_split = lambda ip, src: _hash_split(_extract_patient_id(ip, src), 0.85)

    for task in tasks:
        recs: list[dict] = []
        if task == "k8_finding":
            if in_dom_labels:
                recs += build_k8_finding_records(in_dom_labels, "in_domain", in_dom_split, rng, args.cap_per_class)
            if vindr_labels:
                recs += build_k8_finding_records(vindr_labels, "vindr", lambda _: "ood_vindr", rng, args.cap_per_class)
            if chex_labels:
                recs += build_k8_finding_records(chex_labels, "chexpert", lambda _: "ood_chexpert", rng, args.cap_per_class)
        elif task == "k4_mcq":
            if in_dom_labels:
                recs += build_k4_mcq_records(in_dom_labels, "in_domain", in_dom_split, rng, args.cap_per_class)
            if vindr_labels:
                recs += build_k4_mcq_records(vindr_labels, "vindr", lambda _: "ood_vindr", rng, args.cap_per_class)
            if chex_labels:
                recs += build_k4_mcq_records(chex_labels, "chexpert", lambda _: "ood_chexpert", rng, args.cap_per_class)
        elif task == "k4_count":
            if in_dom_labels:
                recs += build_k4_count_records(in_dom_labels, "in_domain", in_dom_split, rng, args.cap_per_class)
            if vindr_labels:
                recs += build_k4_count_records(vindr_labels, "vindr", lambda _: "ood_vindr", rng, args.cap_per_class)
            if chex_labels:
                recs += build_k4_count_records(chex_labels, "chexpert", lambda _: "ood_chexpert", rng, args.cap_per_class)

        out_path = os.path.join(args.out_dir, f"index_{task}.json")
        with open(out_path, "w") as f:
            json.dump(recs, f)
        _print_stats(task, recs)
        print(f"  wrote {out_path}")
        needed_imgs.update(r["image_path"] for r in recs)

    if args.encode_missing:
        encode_missing_images(
            sorted(needed_imgs),
            args.base_feats if os.path.exists(args.base_feats) else None,
            args.base_pooled if os.path.exists(args.base_pooled) else None,
            os.path.join(args.out_dir, "kway_feats.pt"),
            os.path.join(args.out_dir, "kway_pooled.pt"),
            batch_size=args.batch_size,
        )


if __name__ == "__main__":
    main()
