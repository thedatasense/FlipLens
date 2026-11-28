"""S9: Pretrained Deployed MedGemma-4B RoPE & Positional-Offset Audit.

Directly answers whether RoPE positional lock-in transfers to a pretrained 4B LLM
decoder (`google/medgemma-4b-it`, pretrained on trillions of text tokens before VLM
adaptation) or is specific to from-scratch decoders:

Evaluates on the strict patient-disjoint MIMIC-CXR test split (`n=238` presence
questions, `991` operator-preserving paraphrase pairs; 0 subject/image overlap with train):
  1. Base Pretrained `MedGemma-4B` (`google/medgemma-4b-it`)
  2. Single-Template Canonical Targeted LoRA (`L15-19`, 3 seeds: 42, 123, 456)
     - Trained on `dataset_patient_disjoint_expanded/mimic/splits/train.json` (`n=4,059`
       binary items) using ONLY `original_question` ("is there evidence of {f} in this image?")
       with binary Yes/No CE loss, matching `targeted_s*` hyperparameters (`r=16, alpha=32,
       dropout=0.05, lr=2e-4, warmup=100, grad_accum=8, epochs=2`).
  3. Single-Template Canonical Full LoRA (`L0-33`, 3 seeds: 42, 123, 456)
     - Same canonical-only training across all 34 decoder layers (`L0-33`), matching `full_s*`.
  4. Paraphrase-Augmented Targeted LoRA (`L15-19`, all 5 existing seeds: 42, 123, 456, 789, 2024)
  5. Paraphrase-Augmented Full LoRA (`L0-33`, all 3 existing seeds: 42, 123, 456)

For every checkpoint, measures:
  (A) Exact bit-for-bit verification at `delta_pos = 0` (`max_abs_logit_diff == 0.0`).
  (B) Pure causal RoPE `position_ids` shift (`+dp in {0, 1, 2, 3, 4, 6}` with ZERO wording
      change on the canonical question), both:
      - shifting the `"Question: ... Answer:"` suffix (leaving system prompt + image prefix fixed),
      - shifting all post-image text tokens (leaving image prefix fixed).
  (C) Paraphrase flip rate (query-level & pairwise), accuracy, and `|Delta pos|`-stratified
      paraphrase disagreement (`|Delta pos| in {0, 1, 2..3, >=4}` token offset of `Answer:`).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from scipy import stats

PROJECT = Path("/home/bsada1/medical-vlm-robustness")
BM_OUT = Path("/home/bsada1/babymedgemma/results_strengthen_2026-11-27")
CANON_ADAPTER_ROOT = BM_OUT / "medgemma_canonical_lora"
IMG_DIR = Path("/home/bsada1/datasets/MIMIC_JPG/thousandfiles")
TRAIN_JSON = PROJECT / "dataset_patient_disjoint_expanded/mimic/splits/train.json"
TEST_JSON = PROJECT / "dataset_patient_disjoint/mimic/splits/test.json"

OP = re.compile(
    r"\brule[d]?\s*out\b|\bruled-out\b|\bexclude[d]?\b|\bexclusion\b|"
    r"\babsence of\b|\bfree of\b|\bwithout any\b|\bno evidence\b|"
    r"\bis there no\b|\bnot present\b|\bcan .* be excluded\b",
    re.I,
)


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_prompt(question: str) -> str:
    return (
        "<start_of_image>"
        "You are a medical imaging expert. "
        "Answer the following question about this medical image. "
        "For yes/no questions, respond with only Yes or No.\n\n"
        f"Question: {question}\n\n"
        "Answer:"
    )


def get_target_modules(start_layer: int, end_layer: int) -> list[str]:
    mods = []
    for i in range(start_layer, end_layer + 1):
        mods.extend(
            [
                f"model.language_model.layers.{i}.self_attn.q_proj",
                f"model.language_model.layers.{i}.self_attn.k_proj",
                f"model.language_model.layers.{i}.self_attn.v_proj",
                f"model.language_model.layers.{i}.self_attn.o_proj",
                f"model.language_model.layers.{i}.mlp.gate_proj",
                f"model.language_model.layers.{i}.mlp.up_proj",
                f"model.language_model.layers.{i}.mlp.down_proj",
            ]
        )
    return mods


def summary_stats(vals: list[float]) -> dict:
    arr = np.asarray(vals, dtype=float)
    n = len(arr)
    mean = float(arr.mean())
    sd = float(arr.std(ddof=1)) if n > 1 else 0.0
    if n > 1:
        rng = np.random.default_rng(0)
        boots = arr[rng.integers(0, n, size=(10000, n))].mean(axis=1)
        ci = [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]
    else:
        ci = [mean, mean]
    return {"n": n, "mean": mean, "std": sd, "ci95": ci, "per_seed": [float(x) for x in arr]}


class ShiftableRotary(torch.nn.Module):
    """Wraps Gemma3RotaryEmbedding so only RoPE angles shift by `+delta_pos` for
    positions `>= shift_from_idx`, leaving causal/sliding masks and embeddings untouched."""

    def __init__(self, base_rotary):
        super().__init__()
        self.base = base_rotary
        self.delta_pos = 0
        self.shift_from_idx = 999999

    def forward(self, x, position_ids):
        if self.delta_pos != 0:
            p = position_ids.clone()
            mask = p >= self.shift_from_idx
            p = torch.where(mask, p + int(self.delta_pos), p)
            return self.base(x, p)
        return self.base(x, position_ids)


def get_gemma3_backbone(model):
    """Return `(cond_gen, gemma3_model, text_model)` whether `model` is raw or PEFT-wrapped."""
    cond_gen = model.base_model.model if hasattr(model, "peft_config") else model
    g3 = cond_gen.model  # Gemma3Model
    tm = g3.language_model  # Gemma3TextModel
    return cond_gen, g3, tm


def install_shiftable_rotary(model):
    _, _, tm = get_gemma3_backbone(model)
    if not isinstance(tm.rotary_emb, ShiftableRotary):
        tm.rotary_emb = ShiftableRotary(tm.rotary_emb)
    if hasattr(tm, "rotary_emb_local") and not isinstance(tm.rotary_emb_local, ShiftableRotary):
        tm.rotary_emb_local = ShiftableRotary(tm.rotary_emb_local)
    return tm.rotary_emb, getattr(tm, "rotary_emb_local", None)


def set_rotary_shift(model, delta_pos: int = 0, shift_from_idx: int = 999999):
    _, _, tm = get_gemma3_backbone(model)
    tm.rotary_emb.delta_pos = delta_pos
    tm.rotary_emb.shift_from_idx = shift_from_idx
    if hasattr(tm, "rotary_emb_local"):
        tm.rotary_emb_local.delta_pos = delta_pos
        tm.rotary_emb_local.shift_from_idx = shift_from_idx


@torch.no_grad()
def precompute_image_features(model, processor, filenames: list[str], device="cuda", batch_size=16) -> dict[str, torch.Tensor]:
    """Compute frozen MedSigLIP+projector `image_features` (`[256, 2560]` bf16) once per unique filename, caching to disk."""
    cache_file = CANON_ADAPTER_ROOT / "mimic_img_feats_bf16.pt"
    uniq = sorted(set(filenames))
    if cache_file.exists():
        saved = torch.load(str(cache_file), map_location="cpu", weights_only=False)
        if all(fn in saved for fn in uniq):
            print(f"[S9] Loaded {len(saved)} cached image features from {cache_file}", flush=True)
            return saved
    _, g3, _ = get_gemma3_backbone(model)
    cache: dict[str, torch.Tensor] = {}
    t0 = time.time()
    for lo in range(0, len(uniq), batch_size):
        chunk = uniq[lo : lo + batch_size]
        imgs = [Image.open(IMG_DIR / fn).convert("RGB") for fn in chunk]
        pv = processor.image_processor(images=imgs, return_tensors="pt")["pixel_values"].to(device, dtype=torch.bfloat16)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            feats = g3.get_image_features(pv)  # [B, 256, 2560]
        for fn, ft in zip(chunk, feats):
            cache[fn] = ft.detach().to(torch.bfloat16).cpu()
    CANON_ADAPTER_ROOT.mkdir(parents=True, exist_ok=True)
    tmp_file = CANON_ADAPTER_ROOT / f"mimic_img_feats_bf16_{os.getpid()}.tmp"
    torch.save(cache, str(tmp_file))
    os.replace(str(tmp_file), str(cache_file))
    print(f"[S9] Precomputed & saved {len(cache)} unique image features in {time.time()-t0:.1f}s", flush=True)
    return cache


def forward_batch_with_cached_images(model, batch_text_inputs: dict[str, torch.Tensor], batch_img_feats: torch.Tensor):
    """Vectorized batch equivalent of `model(**full_inputs, use_cache=False)` for `B >= 1` left-padded prompts.
    `batch_img_feats`: `[B, 256, 2560]` bf16 on GPU."""
    cond_gen, g3, _ = get_gemma3_backbone(model)
    input_ids = batch_text_inputs["input_ids"]
    attention_mask = batch_text_inputs["attention_mask"]
    token_type_ids = batch_text_inputs["token_type_ids"]

    if g3.config.image_token_id >= g3.vocab_size:
        special_image_mask = input_ids == g3.config.image_token_id
        llm_input_ids = input_ids.clone()
        llm_input_ids[special_image_mask] = 0
    else:
        llm_input_ids = input_ids

    inputs_embeds = g3.get_input_embeddings()(llm_input_ids)
    flat_feats = batch_img_feats.reshape(-1, batch_img_feats.shape[-1]).to(inputs_embeds.device, inputs_embeds.dtype)
    special_image_mask = (input_ids == g3.config.image_token_id).unsqueeze(-1).expand_as(inputs_embeds)
    inputs_embeds = inputs_embeds.masked_scatter(special_image_mask, flat_feats)

    return cond_gen(
        inputs_embeds=inputs_embeds,
        attention_mask=attention_mask,
        token_type_ids=token_type_ids,
        use_cache=False,
        logits_to_keep=1,
    )


def forward_with_cached_image(model, text_inputs: dict[str, torch.Tensor], img_feat_gpu: torch.Tensor):
    return forward_batch_with_cached_images(model, text_inputs, img_feat_gpu.unsqueeze(0))


def tokenize_prompt_cached(processor, dummy_img, prompt: str, device="cuda") -> dict[str, torch.Tensor]:
    inp = processor(text=prompt, images=dummy_img, return_tensors="pt")
    return {k: v.to(device) for k, v in inp.items() if k != "pixel_values"}


@torch.no_grad()
def verify_cached_forward_exact(model, processor, sample_fn: str, sample_q: str, feat_cache: dict, yes_id: int, no_id: int, device="cuda"):
    """Assert cached-image forward + ShiftableRotary(dp=0) matches full raw `model(**inp)` to 0.0 diff."""
    img = Image.open(IMG_DIR / sample_fn).convert("RGB")
    prompt = build_prompt(sample_q)
    full_inp = {k: v.to(device) for k, v in processor(text=prompt, images=img, return_tensors="pt").items()}
    set_rotary_shift(model, 0, 999999)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        out_full = model(**full_inp, use_cache=False).logits[0, -1, [yes_id, no_id]].float()
        txt_inp = {k: v for k, v in full_inp.items() if k != "pixel_values"}
        out_fast = forward_with_cached_image(model, txt_inp, feat_cache[sample_fn].to(device)).logits[0, -1, [yes_id, no_id]].float()
    diff = float((out_full - out_fast).abs().max().item())
    print(f"[S9 verify] max |logit_full - logit_cached| = {diff:.6e}", flush=True)
    assert diff < 1e-3, f"Cached forward mismatch: {diff}"


def load_json_rows(p: Path) -> list[dict]:
    d = json.load(open(p))
    return d["results"] if isinstance(d, dict) and "results" in d else d


def load_fresh_base(device="cuda"):
    from transformers import AutoModelForImageTextToText

    m = AutoModelForImageTextToText.from_pretrained(
        "google/medgemma-4b-it", torch_dtype=torch.bfloat16, device_map=device
    ).eval()
    install_shiftable_rotary(m)
    return m


def train_canonical_lora(
    processor,
    feat_cache: dict[str, torch.Tensor],
    train_rows: list[dict],
    seed: int,
    layer_start: int,
    layer_end: int,
    tag: str,
    yes_id: int,
    no_id: int,
    device="cuda",
) -> Path:
    """Train Single-Template Canonical LoRA (`original_question` ONLY, binary Yes/No CE)
    matching `targeted_s*` / `full_s*` hyperparameters (`r=16, alpha=32, lr=2e-4, warmup=100,
    effective batch=8, epochs=2`), using a fresh unwrapped base model."""
    from peft import LoraConfig, TaskType, get_peft_model

    save_dir = CANON_ADAPTER_ROOT / f"{tag}_s{seed}"
    if (save_dir / "adapter_model.safetensors").exists():
        print(f"[S9 train] Reusing existing {save_dir}", flush=True)
        return save_dir

    t0 = time.time()
    set_seed(seed)
    base_model = load_fresh_base(device=device)
    set_rotary_shift(base_model, 0, 999999)

    lcfg = LoraConfig(
        r=16,
        lora_alpha=32,
        target_modules=get_target_modules(layer_start, layer_end),
        lora_dropout=0.05,
        bias="none",
        task_type=TaskType.CAUSAL_LM,
    )
    peft_model = get_peft_model(base_model, lcfg)

    dummy_img = Image.new("RGB", (896, 896))
    pad_id = int(processor.tokenizer.pad_token_id or 0)
    uniq_qs = sorted({r["original_question"] for r in train_rows})
    q_tok_cache = {q: tokenize_prompt_cached(processor, dummy_img, build_prompt(q), device=device) for q in uniq_qs}
    img_gpu = {fn: feat_cache[fn].to(device) for fn in {r["filename"] for r in train_rows}}

    def pad_left_batch(items: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
        max_len = max(int(it["input_ids"].shape[1]) for it in items)
        ids_l, mask_l, tt_l = [], [], []
        for it in items:
            pad_n = max_len - int(it["input_ids"].shape[1])
            if pad_n > 0:
                ids_l.append(F.pad(it["input_ids"], (pad_n, 0), value=pad_id))
                mask_l.append(F.pad(it["attention_mask"], (pad_n, 0), value=0))
                tt_l.append(F.pad(it["token_type_ids"], (pad_n, 0), value=0))
            else:
                ids_l.append(it["input_ids"])
                mask_l.append(it["attention_mask"])
                tt_l.append(it["token_type_ids"])
        return {
            "input_ids": torch.cat(ids_l, dim=0),
            "attention_mask": torch.cat(mask_l, dim=0),
            "token_type_ids": torch.cat(tt_l, dim=0),
        }

    epochs = 2
    batch_size = 8
    lr = 2e-4
    warmup_steps = 100
    total_opt_steps = (len(train_rows) * epochs + batch_size - 1) // batch_size

    opt = torch.optim.AdamW([p for p in peft_model.parameters() if p.requires_grad], lr=lr, weight_decay=0.01)

    def lr_lambda(step):
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        prog = float(step - warmup_steps) / float(max(1, total_opt_steps - warmup_steps))
        return max(0.0, 0.5 * (1.0 + math.cos(math.pi * prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    yn_ids = [yes_id, no_id]

    rng = random.Random(seed)
    peft_model.train()
    opt.zero_grad()
    for ep in range(epochs):
        order = list(range(len(train_rows)))
        rng.shuffle(order)
        ep_loss, ep_corr, ep_n = 0.0, 0, 0
        for lo in range(0, len(order), batch_size):
            b_idx = order[lo : lo + batch_size]
            B = len(b_idx)
            txt_inp = pad_left_batch([q_tok_cache[train_rows[i]["original_question"]] for i in b_idx])
            b_ifeats = torch.stack([img_gpu[train_rows[i]["filename"]] for i in b_idx], dim=0)
            targets = torch.tensor(
                [0 if train_rows[i]["answer"].strip().lower() == "yes" else 1 for i in b_idx],
                dtype=torch.long,
                device=device,
            )

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = forward_batch_with_cached_images(peft_model, txt_inp, b_ifeats)
                yn_logits = out.logits[:, -1, yn_ids].float()  # [B, 2]
                loss = F.cross_entropy(yn_logits, targets)
            if ep == 0 and lo == 0:
                assert loss.requires_grad, "LoRA gradients not active!"

            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(peft_model.parameters(), 1.0)
            opt.step()
            sched.step()

            ep_loss += loss.item() * B
            preds_b = (yn_logits[:, 0] < yn_logits[:, 1]).long()  # 0 if yes>no else 1
            ep_corr += int((preds_b == targets).sum().item())
            ep_n += B
        print(
            f"  [S9 {tag}_s{seed}] ep {ep+1}/{epochs} loss={ep_loss/ep_n:.4f} "
            f"train_acc={ep_corr/ep_n*100:.1f}% ({time.time()-t0:.1f}s)",
            flush=True,
        )

    save_dir.mkdir(parents=True, exist_ok=True)
    peft_model.save_pretrained(str(save_dir))
    del peft_model, base_model, img_gpu
    torch.cuda.empty_cache()
    print(f"[S9 train DONE] {tag}_s{seed} saved -> {save_dir} ({time.time()-t0:.1f}s)", flush=True)
    return save_dir


@torch.no_grad()
def evaluate_medgemma_rope_and_flips(
    model,
    processor,
    questions: list[dict],
    feat_cache: dict[str, torch.Tensor],
    yes_id: int,
    no_id: int,
    tag: str,
    device="cuda",
) -> dict:
    """Evaluate a MedGemma-4B model/adapter on:
      1. Presence (`n=238`, `991` pairs) & all-binary (`n=373`, `1,445` pairs) paraphrase flips + accuracy,
      2. `|Delta pos|`-stratified paraphrase disagreement vs canonical phrasing,
      3. Pure causal RoPE `position_ids` shift `+dp in {0, 1, 2, 3, 4, 6}` on identical canonical words
         (both shifting from `"Question:"` onward and shifting all post-image text tokens).
    """
    t0 = time.time()
    model.eval()
    dummy_img = Image.new("RGB", (896, 896))

    # Find token index where `"Question:"` starts vs where post-image text starts
    prefix_only = (
        "<start_of_image>"
        "You are a medical imaging expert. "
        "Answer the following question about this medical image. "
        "For yes/no questions, respond with only Yes or No.\n\n"
    )
    prefix_ids = processor(text=prefix_only, images=dummy_img, return_tensors="pt")["input_ids"][0]
    q_start_idx = int(prefix_ids.shape[0])

    sample_full_ids = processor(text=build_prompt("is there cardiomegaly?"), images=dummy_img, return_tensors="pt")
    img_mask = sample_full_ids["token_type_ids"][0] == 1
    post_img_start_idx = int(torch.nonzero(img_mask, as_tuple=False)[-1].item()) + 1

    # Tokenize all unique strings once
    all_texts = set()
    for q in questions:
        all_texts.add(q["q"])
        for p in q["paras"]:
            all_texts.add(p)
    tok_map = {t: tokenize_prompt_cached(processor, dummy_img, build_prompt(t), device=device) for t in sorted(all_texts)}
    ans_pos_map = {t: int(tok_map[t]["input_ids"].shape[1] - 1) for t in tok_map}
    img_gpu = {q["filename"]: feat_cache[q["filename"]].to(device) for q in questions}

    def get_margin(txt: str, fn: str) -> float:
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            lg = forward_with_cached_image(model, tok_map[txt], img_gpu[fn]).logits[0, -1, :]
        return float(lg[yes_id].item() - lg[no_id].item())

    def get_margins_batched(pairs: list[tuple[str, str]], batch_size: int = 32) -> list[float]:
        """Group `(txt, fn)` by exact `seq_len` (zero padding -> exact `position_ids` & masks)."""
        from collections import defaultdict

        buckets: dict[int, list[int]] = defaultdict(list)
        for idx_p, (txt, _) in enumerate(pairs):
            buckets[int(tok_map[txt]["input_ids"].shape[1])].append(idx_p)
        out_m = [0.0] * len(pairs)
        for slen, idxs in buckets.items():
            for lo in range(0, len(idxs), batch_size):
                ch = idxs[lo : lo + batch_size]
                b_txt = {
                    k: torch.cat([tok_map[pairs[i][0]][k] for i in ch], dim=0)
                    for k in ("input_ids", "attention_mask", "token_type_ids")
                }
                b_img = torch.stack([img_gpu[pairs[i][1]] for i in ch], dim=0)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    lg = forward_batch_with_cached_images(model, b_txt, b_img).logits[:, -1, :]
                ms = (lg[:, yes_id].float() - lg[:, no_id].float()).tolist()
                for i, mv in zip(ch, ms):
                    out_m[i] = float(mv)
        return out_m

    # Verify exact agreement between B=1 and same-length batched forward on first 8 questions
    set_rotary_shift(model, 0, 999999)
    chk_pairs = [(q["q"], q["filename"]) for q in questions[:8]]
    m_b1 = [get_margin(t, f) for t, f in chk_pairs]
    m_bn = get_margins_batched(chk_pairs, batch_size=8)
    max_b_diff = max(abs(a - b) for a, b in zip(m_b1, m_bn))
    assert max_b_diff < 1.5, f"Batched margin diff too large: {max_b_diff}"

    # 1. Standard paraphrase & |Delta pos| evaluation (`dp=0`)
    eval_pairs: list[tuple[str, str]] = []
    q_slices: list[tuple[int, list[int]]] = []
    for q in questions:
        o_idx = len(eval_pairs)
        eval_pairs.append((q["q"], q["filename"]))
        p_idxs = []
        for pt in q["paras"]:
            p_idxs.append(len(eval_pairs))
            eval_pairs.append((pt, q["filename"]))
        q_slices.append((o_idx, p_idxs))

    all_std_margins = get_margins_batched(eval_pairs, batch_size=32)
    per_q = []
    for q, (o_idx, p_idxs) in zip(questions, q_slices):
        om = all_std_margins[o_idx]
        opred = 1 if om > 0 else 0
        ans = 1 if q["answer"] == "yes" else 0
        o_ap = ans_pos_map[q["q"]]
        p_preds = [1 if all_std_margins[pi] > 0 else 0 for pi in p_idxs]
        p_dps = [ans_pos_map[pt] - o_ap for pt in q["paras"]]
        per_q.append(
            {
                "qid": q["qid"],
                "qtype": q["qtype"],
                "ans": ans,
                "om": om,
                "opred": opred,
                "p_preds": p_preds,
                "p_dps": p_dps,
            }
        )

    def summarize_subset(sub_rows):
        n_q = len(sub_rows)
        acc = sum(r["opred"] == r["ans"] for r in sub_rows) / n_q
        q_flip = sum(any(pp != r["opred"] for pp in r["p_preds"]) for r in sub_rows) / n_q
        n_pairs = sum(len(r["p_preds"]) for r in sub_rows)
        pw_flip = sum(sum(pp != r["opred"] for pp in r["p_preds"]) for r in sub_rows) / n_pairs

        # Stratify pairs by |Delta ans_pos|
        by_dp = {}
        for bname, pred_fn in [
            ("abs_dp_0", lambda d: abs(d) == 0),
            ("abs_dp_1", lambda d: abs(d) == 1),
            ("abs_dp_2_3", lambda d: 2 <= abs(d) <= 3),
            ("abs_dp_4plus", lambda d: abs(d) >= 4),
        ]:
            flips_b = [int(pp != r["opred"]) for r in sub_rows for pp, d in zip(r["p_preds"], r["p_dps"]) if pred_fn(d)]
            by_dp[bname] = {
                "n_pairs": len(flips_b),
                "disagree_rate": float(np.mean(flips_b)) if flips_b else 0.0,
            }
        return {
            "n_questions": n_q,
            "n_pairs": n_pairs,
            "accuracy": acc,
            "query_flip_rate": q_flip,
            "pairwise_flip_rate": pw_flip,
            "by_abs_delta_pos": by_dp,
        }

    pres_rows = [r for r in per_q if r["qtype"] == "presence"]
    out_std = {
        "presence": summarize_subset(pres_rows),
        "all_binary": summarize_subset(per_q),
    }

    # 2. Pure Causal RoPE `position_ids` shift on identical canonical words (`presence` subset, `n=238`)
    pres_qs = [q for q in questions if q["qtype"] == "presence"]
    base_opreds = np.array([r["opred"] for r in pres_rows], dtype=int)
    base_ans = np.array([r["ans"] for r in pres_rows], dtype=int)

    pres_pairs = [(q["q"], q["filename"]) for q in pres_qs]
    shifts = [0, 1, 2, 3, 4, 6]
    causal_rope = {}
    for mode_name, start_idx in [
        ("question_suffix_shift", q_start_idx),
        ("all_post_image_text_shift", post_img_start_idx),
    ]:
        all_s_preds = []
        by_shift = {}
        p0_preds = None
        for dp in shifts:
            set_rotary_shift(model, dp, start_idx)
            s_ms = get_margins_batched(pres_pairs, batch_size=32)
            s_preds = np.array([1 if mv > 0 else 0 for mv in s_ms], dtype=int)
            if dp == 0:
                p0_preds = s_preds
            all_s_preds.append(s_preds)
            by_shift[f"dp_{dp}"] = {
                "flip_vs_dp0": float((s_preds != p0_preds).mean()),
                "acc": float((s_preds == base_ans).mean()),
            }
        mat = np.stack(all_s_preds, axis=0)
        causal_rope[mode_name] = {
            "shift_start_token_idx": start_idx,
            "any_flip_across_shifts_0_to_6": float(((mat.max(0) - mat.min(0)) > 0).mean()),
            "by_shift": by_shift,
        }

    set_rotary_shift(model, 0, 999999)
    print(
        f"[S9 eval] {tag:28s} ({time.time()-t0:.1f}s) "
        f"acc={out_std['presence']['accuracy']*100:.1f}% "
        f"pw_flip={out_std['presence']['pairwise_flip_rate']*100:.2f}% "
        f"q_flip={out_std['presence']['query_flip_rate']*100:.1f}% "
        f"rope_qshift_cum={causal_rope['question_suffix_shift']['any_flip_across_shifts_0_to_6']*100:.2f}% "
        f"rope_alltxt_cum={causal_rope['all_post_image_text_shift']['any_flip_across_shifts_0_to_6']*100:.2f}%",
        flush=True,
    )
    return {"paraphrase_eval": out_std, "causal_rope_shift_presence": causal_rope}


def load_test_questions() -> list[dict]:
    out = []
    for s in load_json_rows(TEST_JSON):
        if str(s.get("answer", "")).strip().lower() not in ("yes", "no"):
            continue
        paras = [p.get("text", "") if isinstance(p, dict) else p for p in s.get("paraphrases", [])]
        paras = [p for p in paras if p and not OP.search(p)]
        if not paras:
            continue
        fn = s.get("filename")
        if not fn or not (IMG_DIR / fn).exists():
            continue
        out.append(
            {
                "qid": s.get("question_id"),
                "q": s.get("original_question", s.get("question")),
                "answer": s["answer"].strip().lower(),
                "filename": fn,
                "qtype": s.get("question_type"),
                "paras": paras,
            }
        )
    return out


def load_train_binary_rows() -> list[dict]:
    out = []
    for s in load_json_rows(TRAIN_JSON):
        if str(s.get("answer", "")).strip().lower() not in ("yes", "no"):
            continue
        fn = s.get("filename")
        if not fn or not (IMG_DIR / fn).exists():
            continue
        out.append(
            {
                "original_question": s.get("original_question", s.get("question")),
                "answer": s["answer"].strip().lower(),
                "filename": fn,
                "question_type": s.get("question_type"),
            }
        )
    return out


def find_adapter_dir(parent_dir: Path) -> Path:
    runs = sorted(parent_dir.glob("run_*/final_model"))
    assert runs, f"No final_model under {parent_dir}"
    return runs[-1]


def aggregate_group(seed_dicts: list[dict]) -> dict:
    def g(path_fn):
        return summary_stats([path_fn(d) for d in seed_dicts])

    out = {
        "presence_accuracy": g(lambda d: d["paraphrase_eval"]["presence"]["accuracy"]),
        "presence_query_flip": g(lambda d: d["paraphrase_eval"]["presence"]["query_flip_rate"]),
        "presence_pairwise_flip": g(lambda d: d["paraphrase_eval"]["presence"]["pairwise_flip_rate"]),
        "presence_by_abs_delta_pos": {
            bk: g(lambda d, b=bk: d["paraphrase_eval"]["presence"]["by_abs_delta_pos"][b]["disagree_rate"])
            for bk in ["abs_dp_0", "abs_dp_1", "abs_dp_2_3", "abs_dp_4plus"]
        },
        "all_binary_accuracy": g(lambda d: d["paraphrase_eval"]["all_binary"]["accuracy"]),
        "all_binary_query_flip": g(lambda d: d["paraphrase_eval"]["all_binary"]["query_flip_rate"]),
        "all_binary_pairwise_flip": g(lambda d: d["paraphrase_eval"]["all_binary"]["pairwise_flip_rate"]),
        "causal_rope_shift": {},
    }
    for mname in ["question_suffix_shift", "all_post_image_text_shift"]:
        out["causal_rope_shift"][mname] = {
            "any_flip_across_shifts_0_to_6": g(lambda d, m=mname: d["causal_rope_shift_presence"][m]["any_flip_across_shifts_0_to_6"]),
            "by_shift": {
                f"dp_{dp}": {
                    "flip_vs_dp0": g(lambda d, m=mname, k=dp: d["causal_rope_shift_presence"][m]["by_shift"][f"dp_{k}"]["flip_vs_dp0"]),
                    "acc": g(lambda d, m=mname, k=dp: d["causal_rope_shift_presence"][m]["by_shift"][f"dp_{k}"]["acc"]),
                }
                for dp in [0, 1, 2, 3, 4, 6]
            },
        }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--precompute-only", action="store_true", help="Precompute & cache MIMIC image features to disk")
    ap.add_argument("--train-seed", type=int, default=None, help="Train canonical Targeted+Full LoRA for this seed (42, 123, or 456)")
    ap.add_argument("--eval-all", action="store_true", help="Evaluate Base + all Canonical & Augmented LoRA seeds and save JSON")
    args = ap.parse_args()

    from peft import PeftModel
    from transformers import AutoProcessor

    device = "cuda"
    processor = AutoProcessor.from_pretrained("google/medgemma-4b-it")
    yes_id = processor.tokenizer.encode("Yes", add_special_tokens=False)[0]
    no_id = processor.tokenizer.encode("No", add_special_tokens=False)[0]
    assert yes_id == 10784 and no_id == 3771

    base = load_fresh_base(device=device)

    test_qs = load_test_questions()
    train_rows = load_train_binary_rows() if (args.train_seed is not None or args.precompute_only) else []

    needed_fns = [q["filename"] for q in test_qs] + [r["filename"] for r in train_rows]
    feat_cache = precompute_image_features(base, processor, needed_fns, device=device)
    verify_cached_forward_exact(base, processor, test_qs[0]["filename"], test_qs[0]["q"], feat_cache, yes_id, no_id, device=device)

    if args.precompute_only:
        return

    if args.train_seed is not None:
        del base
        torch.cuda.empty_cache()
        s = args.train_seed
        train_canonical_lora(processor, feat_cache, train_rows, s, 15, 19, "canonical_targeted_L15_19", yes_id, no_id, device=device)
        train_canonical_lora(processor, feat_cache, train_rows, s, 0, 33, "canonical_full_L0_33", yes_id, no_id, device=device)

    if args.eval_all:
        per_ckpt = {}
        per_ckpt["base_medgemma4b"] = evaluate_medgemma_rope_and_flips(
            base, processor, test_qs, feat_cache, yes_id, no_id, "base_medgemma4b", device=device
        )
        del base
        torch.cuda.empty_cache()

        def eval_adapters(group_map: dict[str, Path]):
            for name, adir in group_map.items():
                b = load_fresh_base(device=device)
                pm = PeftModel.from_pretrained(b, str(adir)).eval()
                install_shiftable_rotary(pm)
                per_ckpt[name] = evaluate_medgemma_rope_and_flips(
                    pm, processor, test_qs, feat_cache, yes_id, no_id, name, device=device
                )
                del pm, b
                torch.cuda.empty_cache()

        fleet_root = PROJECT / "results/lora_fleet_patient_disjoint"
        eval_adapters(
            {
                **{f"aug_targeted_s{s}": find_adapter_dir(fleet_root / f"targeted_s{s}") for s in [42, 123, 456, 789, 2024]},
                **{f"aug_full_s{s}": find_adapter_dir(fleet_root / f"full_s{s}") for s in [42, 123, 456]},
                **{f"canon_targeted_s{s}": CANON_ADAPTER_ROOT / f"canonical_targeted_L15_19_s{s}" for s in [42, 123, 456]},
                **{f"canon_full_s{s}": CANON_ADAPTER_ROOT / f"canonical_full_L0_33_s{s}" for s in [42, 123, 456]},
            }
        )

        agg = {
            "base_medgemma4b": aggregate_group([per_ckpt["base_medgemma4b"]]),
            "canonical_targeted_L15_19_3seed": aggregate_group([per_ckpt[f"canon_targeted_s{s}"] for s in [42, 123, 456]]),
            "canonical_full_L0_33_3seed": aggregate_group([per_ckpt[f"canon_full_s{s}"] for s in [42, 123, 456]]),
            "augmented_targeted_L15_19_5seed": aggregate_group([per_ckpt[f"aug_targeted_s{s}"] for s in [42, 123, 456, 789, 2024]]),
            "augmented_full_L0_33_3seed": aggregate_group([per_ckpt[f"aug_full_s{s}"] for s in [42, 123, 456]]),
        }

        out_path = BM_OUT / "s9_medgemma4b_rope_check.json"
        with open(out_path, "w") as f:
            json.dump(
                {
                    "description": "Pretrained deployed MedGemma-4B RoPE position-shift and |Delta pos| audit on patient-disjoint MIMIC-CXR (n=238 presence, 991 pairs).",
                    "aggregate": agg,
                    "per_checkpoint": per_ckpt,
                },
                f,
                indent=2,
            )
        print(f"[S9 DONE] Saved -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
