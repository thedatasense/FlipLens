"""Generate 4 self-contained, nbformat-4 Colab Pro notebooks under notebooks/.

All notebooks:
  - Authenticate via Colab Secret `HF_TOKEN` (never printed or hardcoded)
  - Sync inputs directly from `hf://buckets/binesh/tbucket/` to local `/content/` SSD
  - Auto-save results back to `hf://buckets/binesh/tbucket/fliplens_icml27/`
  - Work identically with "Run All" OR Antigravity CLI (`agy`) in Colab terminal
"""
from __future__ import annotations

import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
NB_DIR = ROOT / "notebooks"


def md_cell(text: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in text.rstrip("\n").split("\n")],
    }


def code_cell(code: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in code.rstrip("\n").split("\n")],
    }


def make_nb(cells: list[dict], accelerator: str = "L4") -> dict:
    return {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "accelerator": "GPU",
            "colab": {
                "gpuType": accelerator,
                "provenance": [],
            },
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
                "version": "3.11",
            },
        },
        "cells": cells,
    }


def _common_setup_cell(extra_pip: str = "") -> str:
    return f"""# @title 1. Setup repo, packages, and HF_TOKEN (Colab Secret)
import os, subprocess, sys

# Resolve HF_TOKEN from Colab Secrets or env (never printed)
if not os.environ.get("HF_TOKEN"):
    try:
        from google.colab import userdata
        tok = userdata.get("HF_TOKEN")
        if tok:
            os.environ["HF_TOKEN"] = tok
    except Exception:
        pass
assert os.environ.get("HF_TOKEN"), "Add HF_TOKEN to Colab Secrets (key icon on left) first."

!pip install -q "huggingface_hub>=1.5.0" "transformers>=4.57" "scipy" "scikit-learn" "matplotlib" "Pillow" {extra_pip}

REPO_URL = "https://github.com/thedatasense/FlipLens.git"  # @param {{type:"string"}}
REPO_DIR = "/content/FlipLens"
if not os.path.exists(REPO_DIR):
    !git clone --depth 1 {{REPO_URL}} {{REPO_DIR}}
else:
    !git -C {{REPO_DIR}} pull --ff-only

os.environ["PYTHONPATH"] = f"{{REPO_DIR}}/src:{{REPO_DIR}}/scripts/icml27"
sys.path.insert(0, f"{{REPO_DIR}}/src")
sys.path.insert(0, f"{{REPO_DIR}}/scripts/icml27")
!nvidia-smi --query-gpu=name,memory.total --format=csv,noheader"""


def build_nb1() -> dict:
    return make_nb([
        md_cell("""# 01 — FlipLens K-Way Probe (`K=8` Finding, `K=4` Differential MCQ, `K=4` Count)

**Runtime:** Colab Pro **L4 + High-RAM** (~6–8 hrs total for full 8-seed × 3-regime grid; resumable per seed, ~14 CU).

**What this runs (100% self-contained from `hf://buckets/binesh/tbucket/`):**
1. Syncs `fliplens_cache/` (2.7 GB), VinDr PNG/CSV, and CheXlocalize labels/images to `/content/`.
2. Builds balanced patient/image-disjoint indexes for **`k8_finding`**, **`k4_mcq`**, and **`k4_count`**, encoding any missing OOD images once with frozen MedSigLIP-448.
3. Trains `augmented`, `canonical`, and `adversarial` across seeds `0..7` (resuming automatically from completed runs).
4. Runs **Generalized S4 Patching** (global SVD rank-$r$ vs. random control, 0-parameter pair-specific 1D $w_{c_1}-w_{c_2}$, full $(K-1)$-D readout subspace, singular-value spectrum).
5. Runs **Generalized S6 Detection** (1-pass $m_{12}$ vs. $H(p)$ vs. $p_{(1)}$ vs. disjoint $k=5$ self-consistency/semantic entropy + hidden probe, reporting AUROC/AUPRC/FPR@95TPR, runner-up capture, and 8-donor swap gating).

> **Antigravity CLI (`agy`) one-line Colab prompt:**
> `Run /content/FlipLens/scripts/icml27/run_kway_probe.py for k8_finding and k4_mcq in the background after syncing binesh/tbucket/fliplens_cache, log progress to /content/kway.log, and sync checkpoints back to hf://buckets/binesh/tbucket/fliplens_icml27/.`"""),
        code_cell(_common_setup_cell()),
        code_cell("""# @title 2. Sync cache & OOD cohorts from binesh/tbucket
from bucket_io import sync_from_bucket, cp_from_bucket

BUCKET = "binesh/tbucket"  # @param {type:"string"}
BUCKET_OUT = "fliplens_icml27"  # @param {type:"string"}

sync_from_bucket("fliplens_cache", "/content/fliplens_cache", bucket=BUCKET)
cp_from_bucket("repo/dataset/vindr/vindr_questions_full.csv", "/content/vindr/vindr_questions_full.csv", bucket=BUCKET)
sync_from_bucket("chexlocalize_seg", "/content/chexlocalize_seg", bucket=BUCKET, include=["*.csv", "*.json"])

# Optional: sync VinDr PNG cache & CheXpert images for full OOD evaluation (toggle off for faster smoke test)
SYNC_OOD_IMAGES = True  # @param {type:"boolean"}
if SYNC_OOD_IMAGES:
    sync_from_bucket("vindr/png_cache", "/content/vindr/png_cache", bucket=BUCKET)
    sync_from_bucket("chexlocalize/CheXpert", "/content/chexlocalize/CheXpert", bucket=BUCKET)
print("Sync complete.")"""),
        code_cell("""# @title 3. Build balanced K-way indexes & encode any missing OOD images
TASK = "all"  # @param ["k8_finding", "k4_mcq", "k4_count", "all"]
CAP_PER_CLASS = 1500  # @param {type:"integer"}
ENCODE_MISSING = True  # @param {type:"boolean"}

enc_flag = "--encode-missing" if ENCODE_MISSING else ""
!PYTHONPATH=/content/FlipLens/src:/content/FlipLens/scripts/icml27 python /content/FlipLens/scripts/icml27/build_kway_indexes.py \\
  --task {TASK} \\
  --padchest-index /content/fliplens_cache/index_padchest_balanced_full.json \\
  --vindr-csv /content/vindr/vindr_questions_full.csv \\
  --vindr-png-dir /content/vindr/png_cache \\
  --chex-csvs /content/chexlocalize_seg/val_labels.csv /content/chexlocalize_seg/test_labels.csv \\
  --chex-img-dir /content/chexlocalize/CheXpert \\
  --out-dir /content/kway_data \\
  --cap-per-class {CAP_PER_CLASS} \\
  --base-feats /content/fliplens_cache/medsiglip_feats.pt \\
  --base-pooled /content/fliplens_cache/medsiglip_pooled.pt \\
  {enc_flag}"""),
        code_cell("""# @title 4. Train & evaluate K-way FlipLens (auto-resumes per seed + syncs to bucket)
import os

RUN_TASK = "k8_finding"  # @param ["k8_finding", "k4_mcq", "k4_count"]
SEEDS = "0 1 2 3 4 5 6 7"  # @param {type:"string"}
STEPS = 12000  # @param {type:"integer"}
MAX_EVAL_CLUSTERS = 800  # @param {type:"integer"}

feats_path = "/content/kway_data/kway_feats.pt" if os.path.exists("/content/kway_data/kway_feats.pt") else "/content/fliplens_cache/medsiglip_feats.pt"
pooled_path = "/content/kway_data/kway_pooled.pt" if os.path.exists("/content/kway_data/kway_pooled.pt") else "/content/fliplens_cache/medsiglip_pooled.pt"

!PYTHONPATH=/content/FlipLens/src:/content/FlipLens/scripts/icml27 python /content/FlipLens/scripts/icml27/run_kway_probe.py \\
  --task {RUN_TASK} \\
  --index /content/kway_data/index_{RUN_TASK}.json \\
  --feats {feats_path} \\
  --pooled {pooled_path} \\
  --out /content/out/{RUN_TASK} \\
  --seeds {SEEDS} \\
  --steps {STEPS} \\
  --max-eval-clusters {MAX_EVAL_CLUSTERS} \\
  --bucket-out {BUCKET_OUT}/{RUN_TASK}"""),
        code_cell("""# @title 5. Inspect summary metrics & plot 1-pass m_12 vs H(p) vs k-pass
import json, matplotlib.pyplot as plt, numpy as np

summary_path = f"/content/out/{RUN_TASK}/summary.json"
summary = json.load(open(summary_path))
aug_val = summary["aggregate"]["augmented"]["splits"]["val"]
print(f"Task: {summary['task']}  Acc: {aug_val['acc_orig']['mean']:.3f}  "
      f"HO24 Flip: {aug_val['flip_rate_ho24']['mean']:.3f}  "
      f"Runner-up capture: {aug_val['runner_up_capture']['mean']:.3f}")

det_names = [
    ("neg_top2_margin_1pass", "m_12 (1-pass)"),
    ("pred_entropy_1pass", "H(p) (1-pass)"),
    ("neg_max_prob_1pass", "p_(1) (1-pass)"),
    ("k5_vote_disagree", "Vote dis. (k=5)"),
    ("k5_semantic_entropy", "Sem. Ent. (k=5)"),
    ("hidden_probe_5fold", "Hidden probe"),
]
labels = [lbl for _, lbl in det_names]
aurocs = [aug_val["detect_flip_auroc"][k]["mean"] for k, _ in det_names]
auprcs = [aug_val["detect_flip_auprc"][k]["mean"] for k, _ in det_names]

x = np.arange(len(labels))
fig, ax = plt.subplots(figsize=(9, 4.5))
ax.bar(x - 0.18, aurocs, 0.35, label="AUROC")
ax.bar(x + 0.18, auprcs, 0.35, label="AUPRC")
ax.set_xticks(x); ax.set_xticklabels(labels, rotation=20, ha="right")
ax.set_ylim(0, 1.05); ax.set_ylabel("Score")
ax.set_title(f"{RUN_TASK}: Single-pass top-2 margin vs. entropy & k-pass baselines")
ax.legend(); ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
plt.tight_layout(); plt.savefig(f"/content/out/{RUN_TASK}/detect_comparison.png", dpi=200)
plt.show()"""),
    ], accelerator="L4")


def build_nb2() -> dict:
    return make_nb([
        md_cell(r"""# 02 — CheXlocalize Same-Patient Lesion-Occlusion Grounding Audit

**Runtime:** Colab Pro **L4 (24 GB)** (~30–60 min, ~2 CU).

**What this runs:**
Eliminates the matched-patient noise floor ($\pm 3\text{--}5$) from observational swaps by occluding **radiologist-segmented pathology masks** vs. **exact matched-area background regions** on the **exact same CheXpert radiograph** (5th unseen hospital!). Supports:
- `saillab/FlipLens` (v2.1 probe)
- `google/medgemma-4b-it`, `google/medgemma-1.5-4b-it` (Gemma 3 + SigLIP), `google/medgemma-2-E4B-it` (Gemma 4 + native vision + p-RoPE; toggle `LOAD_4BIT=True` if VRAM is tight)
- `Qwen/Qwen2.5-VL-7B-Instruct`, `Qwen/Qwen3-VL-8B-Instruct`, `Qwen/Qwen3.5-4B` (hybrid Gated DeltaNet)
- **Zero-shot encoder comparison (Cell 5):** `google/embeddinggemma-biomed` (440M active, Gemma 4 bidirectional, `bf16` only—never `fp16`) vs. `google/medsiglip-448`

> **HF gated-model note:** Accept license terms on Hugging Face before running `medgemma-2-E4B-it`, `medgemma-1.5-4b-it`, or `embeddinggemma-biomed` (`Qwen3-VL`/`Qwen3.5` are ungated).

> **Antigravity CLI (`agy`) one-line Colab prompt:**
> `Sync chexlocalize and chexlocalize_seg from binesh/tbucket, run /content/FlipLens/scripts/icml27/run_chexlocalize_grounding.py for fliplens, medgemma-1.5-4b, and medgemma-2-e4b (with --load-4bit if L4 OOMs), plus run_embeddinggemma_biomed_audit.py comparing embeddinggemma-biomed vs medsiglip-448, summarize lesion vs background drops, and upload all JSONs to fliplens_icml27/chexlocalize/.`"""),
        code_cell(_common_setup_cell('"accelerate" "bitsandbytes" "sentence-transformers"')),
        code_cell("""# @title 2. Sync CheXlocalize images and radiologist masks from binesh/tbucket
from bucket_io import sync_from_bucket

BUCKET = "binesh/tbucket"  # @param {type:"string"}
BUCKET_OUT = "fliplens_icml27/chexlocalize"  # @param {type:"string"}

sync_from_bucket("chexlocalize/CheXpert", "/content/chexlocalize/CheXpert", bucket=BUCKET)
sync_from_bucket("chexlocalize_seg", "/content/chexlocalize_seg", bucket=BUCKET, include=["*.json", "*.csv"])
print("CheXlocalize ready.")"""),
        code_cell("""# @title 3. Run paired lesion-vs-background occlusion audit
MODEL_TYPE = "fliplens"  # @param ["fliplens", "medgemma-2-e4b", "medgemma-1.5-4b", "medgemma-4b", "qwen3.5-4b", "qwen3-vl-8b", "qwen2.5-vl-7b"]
LOAD_4BIT = False  # @param {type:"boolean"}
OCCLUSION_MODE = "mean"  # @param ["mean", "blur", "zero"]
N_BG = 3  # @param {type:"integer"}
MAX_CASES = 300  # @param {type:"integer"}

q_flag = "--load-4bit" if (LOAD_4BIT and MODEL_TYPE != "fliplens") else ""
out_json = f"/content/out_chexloc/{MODEL_TYPE}_{OCCLUSION_MODE}.json"
!PYTHONPATH=/content/FlipLens/src:/content/FlipLens/scripts/icml27 python /content/FlipLens/scripts/icml27/run_chexlocalize_grounding.py \\
  --seg-jsons /content/chexlocalize_seg/gt_segmentations_val.json /content/chexlocalize_seg/gt_segmentations_test.json \\
  --img-root /content/chexlocalize/CheXpert \\
  --model-type {MODEL_TYPE} \\
  {q_flag} \\
  --mode {OCCLUSION_MODE} \\
  --n-bg {N_BG} \\
  --max-cases {MAX_CASES} \\
  --out {out_json}

from bucket_io import cp_to_bucket
cp_to_bucket(out_json, f"{BUCKET_OUT}/{MODEL_TYPE}_{OCCLUSION_MODE}.json", bucket=BUCKET)"""),
        code_cell("""# @title 4. Plot paired lesion-occlusion vs. matched-area background drops
import json, matplotlib.pyplot as plt, numpy as np

d = json.load(open(out_json))
print("All cases:", json.dumps(d["all_cases"], indent=2))
print("High-conf |m|>=1:", json.dumps(d["high_conf_abs_m_ge_1"], indent=2))

ld = [r["drop_lesion"] for r in d["per_case"]]
bd = [r["drop_bg"] for r in d["per_case"]]
fig, ax = plt.subplots(figsize=(6.5, 4.5))
ax.scatter(bd, ld, alpha=0.45, s=20)
lim = max(max(abs(x) for x in ld + bd), 1.0)
ax.plot([-lim, lim], [-lim, lim], "--", color="gray", lw=1)
ax.set_xlabel("Matched-area background drop (Δm_bg)")
ax.set_ylabel("Radiologist lesion drop (Δm_lesion)")
ax.set_title(f"{MODEL_TYPE}: Same-patient lesion selectivity (d={d['all_cases']['cohens_d']:.2f})")
ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
plt.tight_layout(); plt.savefig(f"/content/out_chexloc/{MODEL_TYPE}_scatter.png", dpi=200)
plt.show()"""),
        code_cell("""# @title 5. Zero-shot encoder comparison: EmbeddingGemma-Biomed vs. MedSigLIP-448 (bf16 only)
ENC_MAX_CASES = 200  # @param {type:"integer"}
ENC_N_PARAS = 12  # @param {type:"integer"}
enc_out = f"/content/out_chexloc/embeddinggemma_biomed_vs_medsiglip_{OCCLUSION_MODE}.json"

!PYTHONPATH=/content/FlipLens/src:/content/FlipLens/scripts/icml27 python /content/FlipLens/scripts/icml27/run_embeddinggemma_biomed_audit.py \\
  --seg-jsons /content/chexlocalize_seg/gt_segmentations_val.json /content/chexlocalize_seg/gt_segmentations_test.json \\
  --img-root /content/chexlocalize/CheXpert \\
  --encoders medsiglip-448 embeddinggemma-biomed \\
  --mode {OCCLUSION_MODE} \\
  --n-bg {N_BG} \\
  --n-paras {ENC_N_PARAS} \\
  --max-cases {ENC_MAX_CASES} \\
  --out {enc_out}

from bucket_io import cp_to_bucket
cp_to_bucket(enc_out, f"{BUCKET_OUT}/embeddinggemma_biomed_vs_medsiglip_{OCCLUSION_MODE}.json", bucket=BUCKET)"""),
    ], accelerator="L4")


def build_nb3() -> dict:
    return make_nb([
        md_cell("""# 03 — Deployed Medical VLM Audit (`MedGemma 2 / 1.5 / 1`, `Qwen3.5 / 3-VL / 2.5-VL`, 4-Way MCQ & Short-Answer)

**Runtime:** Colab Pro **L4 (24 GB)** (~1.5–2.5 hrs, ~4–6 CU).

**What this runs:**
- Evaluates **`google/medgemma-2-E4B-it`** (Gemma 4 + native vision + `p-RoPE` — toggle `LOAD_4BIT=True` if VRAM is tight), **`google/medgemma-1.5-4b-it`** (Gemma 3 + SigLIP), **`google/medgemma-4b-it`**, **`Qwen/Qwen3.5-4B`** (hybrid `Gated DeltaNet`, `enable_thinking=False`), **`Qwen/Qwen3-VL-8B-Instruct`**, **`Qwen/Qwen2.5-VL-7B-Instruct`**, and **`google/paligemma2-3b-mix-448`** on balanced **4-way differential MCQ** (`med_mcq`) and **short open-ended finding naming** (`med_open`) over unseen VinDr/CheXpert radiographs from `binesh/tbucket`.
- Measures **causal RoPE / p-RoPE shift (`+1..+6`)**, **1-pass $m_{12}$ / top-2 beam margin vs. $H(p)$ vs. $k$-pass Semantic Entropy**, **AUROC/AUPRC/FPR@95TPR**, **runner-up capture rate**, and **image-swap invariance**.

> **HF gated-model note:** Accept license terms for `google/medgemma-2-E4B-it` and `google/medgemma-1.5-4b-it` first (`Qwen3.5`/`Qwen3-VL` are ungated). Skip `medgemma-2-26B-A4B-it` on L4 (needs A100 80 GB).

> **Antigravity CLI (`agy`) one-line Colab prompt:**
> `Sync vindr and chexlocalize from binesh/tbucket, build index_k4_mcq.json and index_k8_finding.json, and run /content/FlipLens/scripts/icml27/run_deployed_vlm_kway.py comparing medgemma-2-e4b vs medgemma-1.5-4b (plus qwen3.5-4b) on med_mcq (add --load-4bit for medgemma-2-e4b if L4 OOMs), logging to /content/med_vlm.log and uploading JSONs to fliplens_icml27/deployed_med/.`"""),
        code_cell(_common_setup_cell('"accelerate" "bitsandbytes" "datasets" "qwen-vl-utils"')),
        code_cell("""# @title 2. Sync unseen-hospital images & build medical 4-way MCQ + 8-way open indexes
from bucket_io import sync_from_bucket, cp_from_bucket

BUCKET = "binesh/tbucket"  # @param {type:"string"}
BUCKET_OUT = "fliplens_icml27/deployed_med"  # @param {type:"string"}

cp_from_bucket("repo/dataset/vindr/vindr_questions_full.csv", "/content/vindr/vindr_questions_full.csv", bucket=BUCKET)
sync_from_bucket("vindr/png_cache", "/content/vindr/png_cache", bucket=BUCKET)
sync_from_bucket("chexlocalize_seg", "/content/chexlocalize_seg", bucket=BUCKET, include=["*.csv"])
sync_from_bucket("chexlocalize/CheXpert", "/content/chexlocalize/CheXpert", bucket=BUCKET)

!PYTHONPATH=/content/FlipLens/src:/content/FlipLens/scripts/icml27 python /content/FlipLens/scripts/icml27/build_kway_indexes.py \\
  --task all \\
  --padchest-index /nonexistent \\
  --vindr-csv /content/vindr/vindr_questions_full.csv \\
  --vindr-png-dir /content/vindr/png_cache \\
  --chex-csvs /content/chexlocalize_seg/val_labels.csv /content/chexlocalize_seg/test_labels.csv \\
  --chex-img-dir /content/chexlocalize/CheXpert \\
  --out-dir /content/med_eval_data \\
  --cap-per-class 300"""),
        code_cell("""# @title 3. Run deployed medical VLM audit
MODEL = "medgemma-2-e4b"  # @param ["medgemma-2-e4b", "medgemma-1.5-4b", "medgemma-4b", "qwen3.5-4b", "qwen3-vl-8b", "qwen2.5-vl-7b", "paligemma2-3b"]
LOAD_4BIT = False  # @param {type:"boolean"}
BENCHMARK = "med_mcq"  # @param ["med_mcq", "med_open"]
N_SAMPLES = 250  # @param {type:"integer"}
N_PARAS = 12  # @param {type:"integer"}

q_flag = "--load-4bit" if LOAD_4BIT else ""
med_idx = "/content/med_eval_data/index_k4_mcq.json" if BENCHMARK == "med_mcq" else "/content/med_eval_data/index_k8_finding.json"
out_json = f"/content/out_med_vlm/{MODEL}_{BENCHMARK}.json"

!PYTHONPATH=/content/FlipLens/src:/content/FlipLens/scripts/icml27 python /content/FlipLens/scripts/icml27/run_deployed_vlm_kway.py \\
  --model {MODEL} \\
  {q_flag} \\
  --benchmark {BENCHMARK} \\
  --n-samples {N_SAMPLES} \\
  --n-paras {N_PARAS} \\
  --med-index {med_idx} \\
  --out {out_json} \\
  --bucket-out {BUCKET_OUT}"""),
        code_cell("""# @title 4. Summary table
import json
r = json.load(open(out_json))
print(f"Model: {r['model']} ({r.get('arch_tag', '')}, 4bit={r.get('load_4bit', False)}) | Benchmark: {r['benchmark']} | n={r['n']}")
print(f"Acc={r['acc_orig']:.3f}  Flip={r['flip_rate']:.3f}  RoPE-shift-flip={r['rope_shift_any_flip_rate']:.3f}  Swap-inv={r['swap_invariance_rate']:.3f}")
if "runner_up_capture" in r:
    print("Runner-up capture:", r["runner_up_capture"])
print("\\nDetector            AUROC   AUPRC   FPR@95")
for k, v in r["detect_flip"].items():
    print(f"{k:22s} {v['auroc']:.3f}   {v['auprc']:.3f}   {v['fpr95']:.3f}")"""),
    ], accelerator="L4")


def build_nb4() -> dict:
    return make_nb([
        md_cell(r"""# 04 — General-Domain VLM Transfer (`Qwen3.5-4B`, `Qwen3-VL-8B`, `Qwen2.5-VL-7B`, `MedGemma-2-E4B`, `PaliGemma-2-3B`)

**Runtime:** Colab Pro **L4 (24 GB)** (~2–3 hrs, ~5–8 CU).

**Why this matters for ICML:** Directly neutralizes the *"chest-X-ray only / Gemma-only / standard-RoPE-only"* objection by showing that:
1. Pretraining RoPE / p-RoPE / hybrid `Gated DeltaNet` inoculation and paraphrase reliability generalize across modern architectures (`Qwen3.5-4B` hybrid early-fusion with `enable_thinking=False`, `Qwen3-VL-8B`, `Qwen2.5-VL-7B`, `MedGemma-2-E4B` Gemma 4 `p-RoPE`, `PaliGemma-2-3B`).
2. **1-pass top-2 margin $m_{12}$ (and top-2 beam/first-token $\Delta \log P$ for open-ended)** beats $H(p)$ and $k$-pass self-consistency / Semantic Entropy on natural-image 4-way MCQ (`ScienceQA-IMG`, `GQA-MC`) and short open-ended VQA (`GQA-Open`).
3. **Runner-up capture** confirms flips jump across the $(c_1, c_2)$ decision boundary.

> **Antigravity CLI (`agy`) one-line Colab prompt:**
> `Run /content/FlipLens/scripts/icml27/run_deployed_vlm_kway.py for qwen3.5-4b and qwen3-vl-8b (hybrid Gated DeltaNet vs MRoPE) on scienceqa, gqa_mc, and pope (n=300 each; add --load-4bit if L4 OOMs), log to /content/general.log, and upload JSON outputs to fliplens_icml27/general_vlm/.`"""),
        code_cell(_common_setup_cell('"accelerate" "bitsandbytes" "datasets" "qwen-vl-utils"')),
        code_cell("""# @title 2. Run general-domain K-way & open-ended audit (auto-downloads from HF)
MODEL = "qwen3.5-4b"  # @param ["qwen3.5-4b", "qwen3-vl-8b", "qwen2.5-vl-7b", "medgemma-2-e4b", "medgemma-1.5-4b", "paligemma2-3b"]
LOAD_4BIT = False  # @param {type:"boolean"}
BENCHMARK = "scienceqa"  # @param ["scienceqa", "gqa_mc", "gqa_open", "pope"]
N_SAMPLES = 300  # @param {type:"integer"}
N_PARAS = 12  # @param {type:"integer"}
BUCKET_OUT = "fliplens_icml27/general_vlm"  # @param {type:"string"}

q_flag = "--load-4bit" if LOAD_4BIT else ""
out_json = f"/content/out_general/{MODEL}_{BENCHMARK}.json"
!PYTHONPATH=/content/FlipLens/src:/content/FlipLens/scripts/icml27 python /content/FlipLens/scripts/icml27/run_deployed_vlm_kway.py \\
  --model {MODEL} \\
  {q_flag} \\
  --benchmark {BENCHMARK} \\
  --n-samples {N_SAMPLES} \\
  --n-paras {N_PARAS} \\
  --out {out_json} \\
  --bucket-out {BUCKET_OUT}"""),
        code_cell("""# @title 3. Summary table & comparison chart
import json, matplotlib.pyplot as plt, numpy as np

r = json.load(open(out_json))
print(f"Model: {r['model']} ({r.get('arch_tag', '')}, 4bit={r.get('load_4bit', False)}) | Benchmark: {r['benchmark']} | n={r['n']}")
print(f"Acc={r['acc_orig']:.3f}  Flip={r['flip_rate']:.3f}  RoPE-shift-flip={r['rope_shift_any_flip_rate']:.3f}  Swap-inv={r['swap_invariance_rate']:.3f}")
if "runner_up_capture" in r:
    print("Runner-up capture:", r["runner_up_capture"])

keys = list(r["detect_flip"].keys())
aurocs = [r["detect_flip"][k]["auroc"] for k in keys]
auprcs = [r["detect_flip"][k]["auprc"] for k in keys]
x = np.arange(len(keys))
fig, ax = plt.subplots(figsize=(9, 4.2))
ax.bar(x - 0.18, aurocs, 0.35, label="AUROC")
ax.bar(x + 0.18, auprcs, 0.35, label="AUPRC")
ax.set_xticks(x); ax.set_xticklabels(keys, rotation=22, ha="right")
ax.set_ylim(0, 1.05); ax.set_ylabel("Score")
ax.set_title(f"{MODEL} on {BENCHMARK}: 1-pass vs. k-pass flip detection")
ax.legend(); ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
plt.tight_layout(); plt.savefig(f"/content/out_general/{MODEL}_{BENCHMARK}.png", dpi=200)
plt.show()"""),
    ], accelerator="L4")


def main():
    NB_DIR.mkdir(parents=True, exist_ok=True)
    builders = {
        "01_fliplens_kway_probe.ipynb": build_nb1,
        "02_chexlocalize_lesion_grounding.ipynb": build_nb2,
        "03_deployed_med_mcq_audit.ipynb": build_nb3,
        "04_general_vlm_transfer.ipynb": build_nb4,
    }
    for fname, fn in builders.items():
        path = NB_DIR / fname
        nb = fn()
        with open(path, "w", encoding="utf-8") as f:
            json.dump(nb, f, indent=2)
        print(f"Wrote {path} ({len(nb['cells'])} cells)")


if __name__ == "__main__":
    main()
