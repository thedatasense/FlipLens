"""Deployed VLM K-Way & Short-Answer Reliability Audit (Inference-Only, Colab L4).

Supports:
  - Models: `medgemma-4b` (`google/medgemma-4b-it`),
            `qwen2.5-vl-7b` (`Qwen/Qwen2.5-VL-7B-Instruct`),
            `paligemma2-3b` (`google/paligemma2-3b-mix-448`)
  - Benchmarks:
      * Medical (from bucket or HF): `med_mcq` (4-way differential MCQ), `med_open` (short answer)
      * General-domain (auto-download from HF): `scienceqa` (`lmms-lab/ScienceQA-IMG`),
        `gqa_mc` (4-way attribute/object MCQ), `gqa_open` (short open-ended), `pope` (`lmms-lab/POPE`)

Audits performed:
  1. Causal RoPE `position_ids` shift (+0, +1, +2, +3, +4, +6 with zero wording change)
     for Gemma-3 (`MedGemma-4B` / `PaliGemma-2`) and `Qwen2.5-VL`.
  2. 1-pass detection vs. k-pass self-consistency / Semantic Entropy:
     - Closed-set MCQ: `top2_margin` (m_12), `predictive_entropy` (H(p)), `max_prob` (p_(1)),
       `margin_prob` vs. disjoint k=5 vote disagreement & semantic entropy + runner-up capture.
     - Short open-ended: 1-pass first-token / sequence top-2 log-prob margin Delta log P
       vs. multi-pass semantic entropy (exact normalized match clusters).
  3. Multi-donor image-swap grounding audit (checks whether high m_12 items are truly visual).
  4. Reports AUROC, AUPRC, FPR@95TPR and saves incremental JSON (+ optional bucket sync).
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import random
import re
import time
from collections import Counter, defaultdict

import numpy as np
from PIL import Image

from babygemma import metrics as Mx
from babygemma.templates import mcq_paraphrases

LETTERS = ["A", "B", "C", "D"]
GEN_MCQ_TEMPLATES = [
    "Which option correctly answers the question? {q}\nA) {a}\nB) {b}\nC) {c}\nD) {d}",
    "Choose the best answer: {q}\nA) {a}\nB) {b}\nC) {c}\nD) {d}",
    "Select the correct letter for: {q}\nA) {a}\nB) {b}\nC) {c}\nD) {d}",
    "Looking at this image, answer: {q}\nA) {a}\nB) {b}\nC) {c}\nD) {d}",
    "Pick one option (A, B, C, or D) for: {q}\nA) {a}\nB) {b}\nC) {c}\nD) {d}",
    "Based on the picture, which is right? {q}\nA) {a}\nB) {b}\nC) {c}\nD) {d}",
    "Please identify the accurate choice: {q}\nA) {a}\nB) {b}\nC) {c}\nD) {d}",
    "From the four options below, answer: {q}\nA) {a}\nB) {b}\nC) {c}\nD) {d}",
    "Which single letter applies? {q}\nA) {a}\nB) {b}\nC) {c}\nD) {d}",
    "What is the correct answer here? {q}\nA) {a}\nB) {b}\nC) {c}\nD) {d}",
    "Determine the matching option: {q}\nA) {a}\nB) {b}\nC) {c}\nD) {d}",
    "Which listed choice is supported by the image? {q}\nA) {a}\nB) {b}\nC) {c}\nD) {d}",
]
GEN_OPEN_TEMPLATES = [
    "{q}",
    "Looking at this image, {q}",
    "Please answer briefly (1-2 words): {q}",
    "Based on the picture, {q}",
    "In a word or two, {q}",
    "State concisely: {q}",
    "What is shown? {q}",
    "Carefully examine the image and answer: {q}",
    "Give the short answer: {q}",
    "According to the photo, {q}",
    "Identify briefly: {q}",
    "Tell me in one word: {q}",
]
POPE_TEMPLATES = [
    "Is there a {obj} in this image?",
    "Is there evidence of a {obj} in the picture?",
    "Can a {obj} be identified here?",
    "Does the image show a {obj}?",
    "Do you see a {obj}?",
    "Is any {obj} visible?",
    "Is a {obj} present on this photo?",
    "Looking at this picture, is a {obj} there?",
    "Is it correct that a {obj} is present?",
    "Would you report a {obj} here?",
    "Is a {obj} clearly shown?",
    "Is a {obj} detected in this image?",
]


def _norm_text(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]+", "", s.strip().lower())).strip()


# ---------------------------------------------------------------------------
# Benchmark loaders (auto-download from HF or build from bucket CSVs)
# ---------------------------------------------------------------------------

def load_benchmark_items(
    benchmark: str,
    n_samples: int = 500,
    n_paras: int = 12,
    seed: int = 0,
    med_index: str | None = None,
) -> list[dict]:
    rng = random.Random(seed)
    items: list[dict] = []

    if benchmark == "med_mcq":
        if not med_index or not os.path.exists(med_index):
            raise FileNotFoundError("--med-index pointing to index_k4_mcq.json is required for med_mcq")
        rows = [r for r in json.load(open(med_index)) if r.get("split", "").startswith("ood_") or r.get("split") == "val"]
        if not rows:
            rows = json.load(open(med_index))
        rng.shuffle(rows)
        for r in rows[:n_samples]:
            if not os.path.exists(r["image_path"]):
                continue
            opts = r["options"]
            paras = [r["question"]] + [p["text"] for p in mcq_paraphrases(opts)[: n_paras - 1]]
            items.append({
                "id": r["uid"],
                "image_path": r["image_path"],
                "answer": r["answer"],
                "choices": LETTERS,
                "prompts": [p + "\nRespond with only a single letter (A, B, C, or D).\nAnswer:" for p in paras],
                "kind": "mcq",
            })
        return items

    if benchmark == "med_open":
        if not med_index or not os.path.exists(med_index):
            raise FileNotFoundError("--med-index pointing to index_k8_finding.json is required for med_open")
        rows = [r for r in json.load(open(med_index)) if r.get("split", "").startswith("ood_") or r.get("split") == "val"]
        rng.shuffle(rows)
        for r in rows[:n_samples]:
            if not os.path.exists(r["image_path"]):
                continue
            paras = [r["question"]] + [p["text"] for p in r["paraphrases"][: n_paras - 1]]
            items.append({
                "id": r["uid"],
                "image_path": r["image_path"],
                "answer": _norm_text(r["answer"]),
                "prompts": [p + "\nAnswer with only the single finding name (or normal).\nAnswer:" for p in paras],
                "kind": "open",
            })
        return items

    from datasets import load_dataset  # type: ignore

    if benchmark == "scienceqa":
        ds = load_dataset("lmms-lab/ScienceQA-IMG", split="test")
        cands = [r for r in ds if r.get("image") is not None and len(r.get("choices", [])) == 4]
        rng.shuffle(cands)
        for i, r in enumerate(cands[:n_samples]):
            ch = r["choices"]
            q = r["question"].strip()
            prompts = [
                t.format(q=q, a=ch[0], b=ch[1], c=ch[2], d=ch[3])
                + "\nRespond with only a single letter (A, B, C, or D).\nAnswer:"
                for t in GEN_MCQ_TEMPLATES[:n_paras]
            ]
            items.append({
                "id": f"sqa:{i}",
                "image_pil": r["image"].convert("RGB"),
                "answer": LETTERS[int(r["answer"])],
                "choices": LETTERS,
                "prompts": prompts,
                "kind": "mcq",
            })
        return items

    if benchmark in ("gqa_mc", "gqa_open"):
        ds = load_dataset("lmms-lab/GQA", "testdev_balanced_instructions", split="testdev", streaming=True)
        img_ds = load_dataset("lmms-lab/GQA", "testdev_balanced_images", split="testdev", streaming=True)
        # Collect limited set for Colab speed
        img_map = {}
        for j, r in enumerate(img_ds):
            img_map[str(r.get("id"))] = r["image"].convert("RGB")
            if len(img_map) >= max(n_samples * 2, 600):
                break
        raw = []
        ans_pool = set()
        for r in ds:
            iid = str(r.get("imageId"))
            if iid in img_map and r.get("answer"):
                a = str(r["answer"]).strip().lower()
                raw.append((r, img_map[iid], a))
                ans_pool.add(a)
                if len(raw) >= n_samples * 2:
                    break
        ans_list = sorted(ans_pool)
        rng.shuffle(raw)
        for i, (r, im, a) in enumerate(raw[:n_samples]):
            q = r["question"].strip()
            if benchmark == "gqa_mc":
                d_pool = [x for x in ans_list if x != a]
                distractors = rng.sample(d_pool, min(3, len(d_pool)))
                pos = i % 4
                opts = distractors.copy()
                opts.insert(pos, a)
                prompts = [
                    t.format(q=q, a=opts[0], b=opts[1], c=opts[2], d=opts[3])
                    + "\nRespond with only a single letter (A, B, C, or D).\nAnswer:"
                    for t in GEN_MCQ_TEMPLATES[:n_paras]
                ]
                items.append({
                    "id": f"gqamc:{i}",
                    "image_pil": im,
                    "answer": LETTERS[pos],
                    "choices": LETTERS,
                    "prompts": prompts,
                    "kind": "mcq",
                })
            else:
                prompts = [t.format(q=q) + "\nAnswer:" for t in GEN_OPEN_TEMPLATES[:n_paras]]
                items.append({
                    "id": f"gqaopen:{i}",
                    "image_pil": im,
                    "answer": _norm_text(a),
                    "prompts": prompts,
                    "kind": "open",
                })
        return items

    if benchmark == "pope":
        ds = load_dataset("lmms-lab/POPE", split="test")
        cands = list(ds)
        rng.shuffle(cands)
        for i, r in enumerate(cands[:n_samples]):
            q = r["question"].strip()
            m = re.search(r"is there (?:a |an )?(.+?) in the image", q, re.I)
            obj = m.group(1).strip() if m else "object"
            paras = [q] + [t.format(obj=obj) for t in POPE_TEMPLATES[1:n_paras]]
            items.append({
                "id": f"pope:{i}",
                "image_pil": r["image"].convert("RGB"),
                "answer": "yes" if str(r["answer"]).strip().lower().startswith("y") else "no",
                "choices": ["no", "yes"],
                "prompts": [p + "\nRespond with only yes or no.\nAnswer:" for p in paras],
                "kind": "mcq",
            })
        return items

    raise ValueError(f"Unknown benchmark: {benchmark}")


# ---------------------------------------------------------------------------
# RoPE shift wrapper (works for Gemma-3 and Qwen2.5-VL rotary modules)
# ---------------------------------------------------------------------------

class ShiftableRotary:
    def __init__(self, base_rotary):
        import torch.nn as nn

        class _Mod(nn.Module):
            def __init__(self, b):
                super().__init__()
                self.base = b
                self.delta_pos = 0
                self.shift_from_idx = 999999

            def forward(self, x, position_ids):
                if self.delta_pos != 0:
                    p = position_ids.clone()
                    mask = p >= self.shift_from_idx
                    p = p + (mask.to(p.dtype) * int(self.delta_pos))
                    return self.base(x, p)
                return self.base(x, position_ids)

        self.module = _Mod(base_rotary)


def install_rope_shift(model, model_key: str) -> list:
    wrapped = []
    if model_key in ("medgemma-4b", "paligemma2-3b"):
        tm = getattr(getattr(model, "model", model), "language_model", getattr(model, "language_model", None))
        if tm is None:
            return []
        for attr in ("rotary_emb", "rotary_emb_local"):
            if hasattr(tm, attr):
                cur = getattr(tm, attr)
                if not hasattr(cur, "delta_pos"):
                    w = ShiftableRotary(cur).module
                    setattr(tm, attr, w)
                    cur = w
                wrapped.append(cur)
    elif model_key == "qwen2.5-vl-7b":
        lm = getattr(getattr(model, "model", model), "language_model", getattr(model, "model", None))
        if lm is not None and hasattr(lm, "rotary_emb"):
            cur = lm.rotary_emb
            if not hasattr(cur, "delta_pos"):
                w = ShiftableRotary(cur).module
                lm.rotary_emb = w
                cur = w
            wrapped.append(cur)
    return wrapped


def set_rope_shift(rotary_mods: list, delta_pos: int, shift_from_idx: int) -> None:
    for m in rotary_mods:
        m.delta_pos = int(delta_pos)
        m.shift_from_idx = int(shift_from_idx)


def load_vlm(model_key: str):
    import torch
    from transformers import AutoProcessor

    if model_key == "medgemma-4b":
        from transformers import AutoModelForImageTextToText

        mid = "google/medgemma-4b-it"
        proc = AutoProcessor.from_pretrained(mid)
        mdl = AutoModelForImageTextToText.from_pretrained(mid, torch_dtype=torch.bfloat16, device_map="auto").eval()
        return mdl, proc, mid
    if model_key == "qwen2.5-vl-7b":
        from transformers import Qwen2_5_VLForConditionalGeneration

        mid = "Qwen/Qwen2.5-VL-7B-Instruct"
        proc = AutoProcessor.from_pretrained(mid, min_pixels=256 * 28 * 28, max_pixels=512 * 28 * 28)
        mdl = Qwen2_5_VLForConditionalGeneration.from_pretrained(mid, torch_dtype=torch.bfloat16, device_map="auto").eval()
        return mdl, proc, mid
    if model_key == "paligemma2-3b":
        from transformers import PaliGemmaForConditionalGeneration

        mid = "google/paligemma2-3b-mix-448"
        proc = AutoProcessor.from_pretrained(mid)
        mdl = PaliGemmaForConditionalGeneration.from_pretrained(mid, torch_dtype=torch.bfloat16, device_map="auto").eval()
        return mdl, proc, mid
    raise ValueError(model_key)


def _format_inputs(model_key: str, proc, img: Image.Image, prompt: str, device):
    if model_key == "medgemma-4b":
        text = f"<start_of_image>{prompt}"
        return proc(text=text, images=img, return_tensors="pt").to(device)
    if model_key == "paligemma2-3b":
        return proc(text=f"<image>{prompt}", images=img, return_tensors="pt").to(device)
    if model_key == "qwen2.5-vl-7b":
        msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
        txt = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        return proc(text=[txt], images=[img], return_tensors="pt").to(device)
    raise ValueError(model_key)


def _choice_token_ids(tok, choices: list[str]) -> list[int]:
    ids = []
    for c in choices:
        enc = tok.encode(c, add_special_tokens=False)
        if not enc:
            enc = tok.encode(" " + c, add_special_tokens=False)
        ids.append(int(enc[-1]))
    return ids


def run_audit(args):
    import torch

    items = load_benchmark_items(
        args.benchmark, n_samples=args.n_samples, n_paras=args.n_paras,
        seed=args.seed, med_index=args.med_index,
    )
    print(f"[vlm] loaded {len(items)} items for benchmark={args.benchmark}", flush=True)
    if not items:
        raise SystemExit("No benchmark items loaded.")

    mdl, proc, mid = load_vlm(args.model)
    device = next(mdl.parameters()).device
    rotary_mods = install_rope_shift(mdl, args.model)
    print(f"[vlm] loaded {mid} on {device} (rope_wrapped={len(rotary_mods)})", flush=True)

    rng = random.Random(args.seed)
    all_pil = [it["image_pil"] if "image_pil" in it else Image.open(it["image_path"]).convert("RGB") for it in items]

    kind = items[0]["kind"]
    choice_ids = _choice_token_ids(proc.tokenizer, items[0]["choices"]) if kind == "mcq" else None
    choice_list = items[0]["choices"] if kind == "mcq" else None

    m12_list, ent_list, p1_list, mp_list = [], [], [], []
    y_flip, y_err, y_swap_same = [], [], []
    k5_dis, k5_sem = [], []
    rope_any_flip = []
    ru_logits, ru_clusters, ru_orig = [], [], []

    t0 = time.time()
    with torch.no_grad():
        for i, it in enumerate(items):
            img = all_pil[i]
            prompts = it["prompts"]

            if kind == "mcq":
                lg_all = []
                for p_txt in prompts:
                    inp = _format_inputs(args.model, proc, img, p_txt, device)
                    set_rope_shift(rotary_mods, 0, 999999)
                    out = mdl(**inp, use_cache=False)
                    next_lg = out.logits[0, -1, choice_ids].detach().float().cpu().numpy()
                    lg_all.append(next_lg)
                lg_arr = np.stack(lg_all, axis=0)
                c0 = int(np.argmax(lg_arr[0]))
                pred0 = choice_list[c0]
                preds_p = np.argmax(lg_arr[1:], axis=-1)

                y_err.append(int(pred0 != it["answer"]))
                y_flip.append(int(np.any(preds_p != c0)))
                m12_list.append(float(Mx.top2_margin(lg_arr[0:1])[0]))
                ent_list.append(float(Mx.predictive_entropy(lg_arr[0:1])[0]))
                p1_list.append(float(Mx.max_prob(lg_arr[0:1])[0]))
                mp_list.append(float(Mx.margin_prob(lg_arr[0:1])[0]))

                ru_logits.append(lg_arr)
                ru_clusters.extend([i] * len(lg_arr))
                ru_orig.extend([True] + [False] * (len(lg_arr) - 1))

                pk5 = preds_p[:5]
                cnt = np.bincount(pk5, minlength=len(choice_list)).astype(np.float64)
                pr = cnt / max(1.0, cnt.sum())
                k5_dis.append(float(1.0 - pr.max()))
                k5_sem.append(float(-np.sum(pr[pr > 0] * np.log(pr[pr > 0]))))

                # 2-donor image-swap check (different item image)
                sw_idxs = rng.sample([j for j in range(len(items)) if j != i], k=min(2, len(items) - 1))
                same = True
                for sj in sw_idxs:
                    inp_s = _format_inputs(args.model, proc, all_pil[sj], prompts[0], device)
                    ls = mdl(**inp_s, use_cache=False).logits[0, -1, choice_ids].detach().float().cpu().numpy()
                    if int(np.argmax(ls)) != c0:
                        same = False
                y_swap_same.append(int(same))

                # Causal RoPE shift audit on canonical prompt (+1..+6)
                if rotary_mods:
                    inp0 = _format_inputs(args.model, proc, img, prompts[0], device)
                    seq_len = int(inp0["input_ids"].shape[1])
                    shift_from = max(0, seq_len - 16)
                    flipped_rope = False
                    for dp in (1, 2, 3, 4, 6):
                        set_rope_shift(rotary_mods, dp, shift_from)
                        lrp = mdl(**inp0, use_cache=False).logits[0, -1, choice_ids].detach().float().cpu().numpy()
                        if int(np.argmax(lrp)) != c0:
                            flipped_rope = True
                    set_rope_shift(rotary_mods, 0, 999999)
                    rope_any_flip.append(int(flipped_rope))
            else:
                # Open-ended short answer: top-2 first-token log-prob margin vs. k-pass semantic entropy
                answers_gen = []
                margin_0, ent_0, p1_0 = 0.0, 0.0, 0.0
                for pi, p_txt in enumerate(prompts):
                    inp = _format_inputs(args.model, proc, img, p_txt, device)
                    set_rope_shift(rotary_mods, 0, 999999)
                    if pi == 0:
                        out = mdl(**inp, use_cache=False)
                        lp = torch.log_softmax(out.logits[0, -1].float(), dim=-1)
                        top2 = torch.topk(lp, k=2).values.detach().cpu().numpy()
                        margin_0 = float(top2[0] - top2[1])
                        probs_full = torch.exp(lp).clamp_min(1e-12)
                        ent_0 = float(-(probs_full * torch.log(probs_full)).sum().item())
                        p1_0 = float(torch.exp(lp.max()).item())
                    gen = mdl.generate(**inp, max_new_tokens=6, do_sample=False)
                    ans_txt = proc.tokenizer.decode(gen[0, inp["input_ids"].shape[1]:], skip_special_tokens=True)
                    answers_gen.append(_norm_text(ans_txt))
                a0 = answers_gen[0]
                y_err.append(int(it["answer"] not in a0 and a0 not in it["answer"]))
                y_flip.append(int(any(a != a0 for a in answers_gen[1:])))
                m12_list.append(margin_0)
                ent_list.append(ent_0)
                p1_list.append(p1_0)
                mp_list.append(0.0)
                k5 = answers_gen[1:6]
                cnt = Counter(k5)
                tot = max(1, len(k5))
                probs = np.array([v / tot for v in cnt.values()], dtype=np.float64)
                k5_dis.append(float(1.0 - probs.max()))
                k5_sem.append(float(-np.sum(probs * np.log(probs))))

            if (i + 1) % 25 == 0:
                print(f"[vlm] {i + 1}/{len(items)} ({time.time() - t0:.1f}s)", flush=True)

    yf = np.asarray(y_flip, dtype=np.int64)
    m12 = np.asarray(m12_list, dtype=np.float64)
    ent = np.asarray(ent_list, dtype=np.float64)
    p1 = np.asarray(p1_list, dtype=np.float64)
    mp = np.asarray(mp_list, dtype=np.float64)

    def _pack(s, y):
        return {
            "auroc": Mx.safe_auroc(s, y),
            "auprc": Mx.safe_auprc(s, y),
            "fpr95": Mx.fpr_at_tpr(s, y, 0.95),
        }

    result = {
        "model": mid,
        "benchmark": args.benchmark,
        "kind": kind,
        "n": len(items),
        "n_paras": args.n_paras,
        "acc_orig": float(1.0 - np.mean(y_err)),
        "flip_rate": float(yf.mean()),
        "swap_invariance_rate": float(np.mean(y_swap_same)) if y_swap_same else float("nan"),
        "rope_shift_any_flip_rate": float(np.mean(rope_any_flip)) if rope_any_flip else float("nan"),
        "detect_flip": {
            "neg_top2_margin_1pass": _pack(-m12, yf),
            "pred_entropy_1pass": _pack(ent, yf),
            "neg_max_prob_1pass": _pack(-p1, yf),
            "neg_margin_prob_1pass": _pack(-mp, yf),
            "k5_vote_disagree": _pack(np.asarray(k5_dis), yf),
            "k5_semantic_entropy": _pack(np.asarray(k5_sem), yf),
        },
        "elapsed_sec": time.time() - t0,
    }
    if ru_logits:
        result["runner_up_capture"] = Mx.runner_up_capture_rate(
            np.concatenate(ru_logits, axis=0), ru_clusters, orig_mask=ru_orig
        )

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(result, f, indent=2)
    print(f"[vlm] saved {args.out}")
    print(json.dumps({k: v for k, v in result.items() if k != "per_case"}, indent=2))

    if args.bucket_out:
        try:
            from bucket_io import cp_to_bucket

            cp_to_bucket(args.out, f"{args.bucket_out.strip('/')}/{os.path.basename(args.out)}")
        except Exception as e:
            print(f"[warn] bucket upload failed: {e}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["medgemma-4b", "qwen2.5-vl-7b", "paligemma2-3b"], required=True)
    ap.add_argument("--benchmark", choices=["med_mcq", "med_open", "scienceqa", "gqa_mc", "gqa_open", "pope"], required=True)
    ap.add_argument("--n-samples", type=int, default=300)
    ap.add_argument("--n-paras", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--med-index", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--bucket-out", default=None)
    args = ap.parse_args()
    run_audit(args)


if __name__ == "__main__":
    main()
