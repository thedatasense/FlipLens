---
license: other
license_name: health-ai-developer-foundations
license_link: https://developers.google.com/health-ai-developer-foundations/terms
library_name: transformers
tags:
  - medical
  - chest-x-ray
  - vision-language-model
  - interpretability
  - mechanistic-interpretability
  - uncertainty-quantification
  - research
base_model:
  - google/medsiglip-448
  - google/medgemma-4b-it
pipeline_tag: visual-question-answering
---

# FlipLens (v2.1)

A controlled, **MedGemma-faithful** 14.1M-parameter chest radiograph probe: a frozen
`google/medsiglip-448` encoder run at `896 x 896` feeding a compact 6-layer, 384-wide
**Gemma-3** decoder (256 pooled patch tokens + 1 global summary token), with binary
`yes`/`no` answers read directly from the tied Gemma-3 language-model head. Built to
isolate the causal origin, readout mechanism, evaluation pitfalls, and single-pass
detection of **Paraphrase Sensitivity Failure (PSF)** in medical vision-language models.

- Code & evaluation suite: **[github.com/thedatasense/FlipLens](https://github.com/thedatasense/FlipLens)**
- Paper & reproducibility package: **[github.com/thedatasense/FlipLens-paper](https://github.com/thedatasense/FlipLens-paper)**
- PSF-Med benchmark: **[huggingface.co/datasets/saillab/psf-med](https://huggingface.co/datasets/saillab/psf-med)**
- Interactive write-up: **[bineshkumar.me/phd-thesis/causality](https://bineshkumar.me/phd-thesis/causality/)**
- Live single-pass flip-detector demo: **[bineshkumar.me/phd-thesis/explorer/#margin-demo](https://bineshkumar.me/phd-thesis/explorer/#margin-demo)**

> **Scope.** A controlled research probe, **not a clinical diagnostic model**. It answers
> binary presence questions across 14 thoracic findings using MedGemma's SentencePiece
> tokenizer pruned to the 141 vocabulary pieces in this corpus. Not a medical device; not
> for clinical use.

---

## What's New in v2.1

`v2.1.0` preserves the exact `v1.0`/`v2.0` weights (`v2_aug_s0`, bit-identical logits) while
extending `modeling_babymedgemma.py` and the model card with our leak-free held-out
adversarial suite (`S8`) and pretrained **MedGemma-4B** RoPE transfer audit (`S9`):

1. **Single-pass flip detector (`predict_with_margin`):** Returns binary answers, signed
   margin $m = z_{\text{yes}} - z_{\text{no}}$, $|m|$, and monotone-equivalent binary
   predictive entropy $H(\sigma(m))$ in one forward pass.
2. **Causal subspace & RoPE helpers (`capture_pre_norm_layers`, `patch_layer_subspace`, `readout_direction`, `audit_rope_shift`):**
   Exposes true pre-RMSNorm decoder block activations $[L_0, \dots, L_5]$ (avoiding
   Gemma-3's post-RMSNorm `last_hidden_state` scale mismatch), rank-$r$ or 1D
   $w_{\text{yes}} - w_{\text{no}}$ residual patching, batched `encode_questions`, and pure
   rotary-angle position shifts (`audit_rope_shift`) with causal/sliding masks left intact.
3. **Complete 8-seed & 4B transfer benchmarks (`S1`--`S9`):** Strictly withheld 24-template
   double-OOD regime transfer across all three regimes, developmental vs. pretrained
   **MedGemma-4B** RoPE inoculation and canonical-LoRA audit, disjoint cross-cluster SVD
   subspace patching, clinical prevalence shift audits, and leak-free single-pass vs.
   multi-pass flip detection.

---

## 1. Visual Grounding & Zero-Shot Hospital Transfer

Trained on 86,288 per-finding 50/50 balanced binary questions from **NIH ChestX-ray14** and
**PadChest-GR**, and evaluated zero-shot on **MIMIC-CXR** and **VinDr-CXR** (unseen
hospitals). Per-finding balancing pins any vision-ablated (text-only) strategy at `0.500`:

| Evaluation cohort | $n$ | Released Acc. | 8-seed Acc. | Released AUROC | 8-seed AUROC | 8-seed Cluster Flip (%) |
|---|---:|---:|---:|---:|---:|---:|
| In-distribution (held-out images) | 15,112 | 0.748 | 0.751 ± 0.003 | 0.827 | 0.829 ± 0.002 | 4.8 ± 1.2 |
| **MIMIC-CXR (unseen hospital)** | 450 | 0.671 | 0.670 ± 0.014 | **0.743** | **0.738 ± 0.004** | 4.3 ± 1.6 |
| **VinDr-CXR (unseen hospital)** | 5,478 | 0.686 | 0.674 ± 0.015 | **0.756** | **0.749 ± 0.017** | 6.4 ± 2.0 |
| VinDr-CXR (ex. pleural thickening) | 5,224 | 0.700 | 0.688 ± 0.016 | **0.769** | **0.763 ± 0.017** | 6.2 ± 1.9 |
| Vision-ablated floor (all splits) | -- | 0.500 | 0.500 ± 0.000 | 0.500 | 0.500 ± 0.000 | -- |

*(Note: NIH validation splits by image hash rather than patient [69.8% patient overlap], so
patient- and hospital-disjoint generalization rests on MIMIC-CXR and VinDr-CXR. On
VinDr-CXR, pneumothorax transfers unchanged [AUROC 0.903 vs. 0.899], while pleural
thickening inverts [AUROC 0.332] due to cross-cohort label criteria.)*

---

## 2. Four Core Findings & Deployed 4B Transfer

### A. Training-phrasing provenance, RoPE lock-in, and MedGemma-4B transfer
Varying only the training-phrasing distribution across 8 seeds per regime sets the binary
cluster flip rate (pairwise flip rates in brackets) and transfers intact when **all 24 test
templates are strictly withheld from training in every regime** across validation and both
unseen hospitals (Mann-Whitney $p = 1.6 \times 10^{-4}$, Cliff's $|\delta| = 1.00$ across all
three validation pairs and against `Augmented` in every hospital):

| Training regime | All 48 (%) | Unseen 24 (Val, %) | Unseen 24 (MIMIC, %) | Unseen 24 (VinDr, %) | Accuracy (%) | Dispersion |
|---|---:|---:|---:|---:|---:|---:|
| **Augmented** (all paraphrases) | **4.8 ± 1.2** `[0.7]` | **25.7 ± 3.7** `[5.1]` | **23.9 ± 5.9** `[4.8]` | **27.0 ± 5.0** `[5.5]` | 75.3 ± 0.4 | 0.023 ± 0.004 |
| **Canonical** (1 fixed phrasing) | 67.1 ± 11.5 `[20.7]` | 66.8 ± 5.0 `[21.4]` | 73.1 ± 6.4 `[23.4]` | 80.9 ± 7.8 `[26.2]` | 66.8 ± 1.9 | 0.498 ± 0.146 |
| **Adversarial** (register shortcut) | 88.4 ± 1.6 `[42.2]` | 88.4 ± 4.9 `[31.7]` | 89.0 ± 7.6 `[30.3]` | 93.2 ± 4.5 `[33.9]` | 58.1 ± 1.2 | 1.362 ± 0.091 |

- **From-scratch decomposition:** Decoder depth and width (`3x544`, `12x272`) preserve the
  regime ordering, while disabling RoPE (`NoPE`) halves canonical flips (`37.2% ± 3.8%`):
  shifting text rotary `position_ids` by $+1\dots+6$ on the **exact canonical words** flips
  canonical RoPE on **42.6%** of clusters vs. **5.3%** after adding just $k=1$ training
  paraphrase (`1.9%` augmented, `0.0%` NoPE), explaining why $k=1$ already cuts
  unseen-template flips to `27.1%` across unseen syntactic, scope, and specificity phenomena.
- **Transfer check on pretrained `MedGemma-4B` (`S9`, $n=238$ patient-disjoint MIMIC-CXR questions, 991 pairs):**
  Running the identical causal rotary-shift intervention on deployed `google/medgemma-4b-it`
  shows that trillions of variable-length pretraining tokens **permanently inoculate RoPE
  against positional lock-in** (`≤ 2.1%` cumulative flips across Base `2.1%`, 3-seed
  single-template Canonical LoRA `0.7%–0.8%`, and Paraphrase-Augmented LoRA `1.3%–1.7%`),
  whereas **lexical-register sensitivity persists in full**: single-template Canonical LoRA
  leaves query-level flips at **`17.4% ± 0.6%`** (`6.2%` pairwise) on $L_{15\text{--}19}$ and
  **`15.3% ± 1.8%`** (`5.2%` pairwise) on $L_{0\text{--}33}$ (near Base's `19.3% / 8.6%`),
  while matched Paraphrase-Augmented LoRA halves flips to **`8.1% ± 1.9%`** (`3.6%` pairwise)
  and **`7.8% ± 1.2%`** (`2.9%` pairwise) at matched accuracy (`84.8%` vs. `84.2%`).

### B. Low-rank, language-side, readout-stage mechanism
Using true pre-RMSNorm block hooks and 50/50 disjoint discovery/test cluster splits across
all 24 regime checkpoints:
- Question-prefix tokens hand off phrasing information to the answer position in $L_0\text{--}L_2$
  (prefix sufficiency `0.537 -> 0.000`; answer-position sufficiency `0.638 -> 1.000`, with
  non-flip disruption $\le 0.002$).
- A shared **rank-1 SVD direction** fitted on discovery clusters restores **92.9%** of
  held-out natural flips at $L_4$ (**97.7%** at rank 4 vs. `1.9%` random rank-4 control),
  and the **0-parameter 1D tied LM-head vector** $w_{\text{yes}} - w_{\text{no}}$ alone
  restores **99.0%--100.0%** from $L_3$ onward.

### C. Why binary accuracy fails to certify image use under shift
On balanced splits with matched priors, FlipLens separates real radiographs (`0.751` acc /
`0.829` AUROC), training without the summary token (`0.730 / 0.806`), summary permutation
(`0.541 / 0.563`), and full radiograph permutation (`0.498 / 0.498`). Under decision-boundary
shifts, binary accuracy compresses toward the `0.500` blind floor while per-finding margin
AUROC preserves visual ranking:
- **Adversarial yes-register prompt on FlipLens:** `57.3%` accuracy vs. **`0.779`** AUROC (`0.497` shuffled).
- **NIH clinical prevalence prior shift on FlipLens:** `55.0%` accuracy (`53.9%` at $\pi=0.05$) vs. **`0.818`** AUROC.
- **Earlier weakly coupled 1,841-question probe on NIH:** `50.1% / 52.2% / 52.6%` accuracy vs. `0.500 / 0.502 / 0.604` AUROC.

### D. Single-pass flip detection vs. shortcut reliance
On a binary readout, $|m|$ and predictive entropy $H(\sigma(m))$ rank items identically.
Across 8 augmented seeds, 1-pass $|m|$ beats leak-free disjoint $k=5$ paraphrase querying
and hidden-state probing for catching unseen-template flips:

| Detector (catching flips on 24 unseen phrasings) | Passes | Validation | MIMIC-CXR | VinDr-CXR |
|---|---:|---:|---:|---:|
| **Absolute margin $\|m\| \equiv H(\sigma(m))$** | **1** | **0.939 ± 0.018** | **0.974 ± 0.013** | **0.933 ± 0.059** |
| Boundary-normalized spread $\mathrm{SD}_5(m)/\|\bar{m}_5\|$ | 5 | 0.927 ± 0.025 | 0.965 ± 0.022 | 0.902 ± 0.114 |
| Hidden-state logistic probe (5-fold CV) | 1 + fit | 0.780 ± 0.060 | 0.740 ± 0.107 | 0.822 ± 0.061 |
| Disjoint paraphrase vote disagreement | 5 | 0.693 ± 0.022 | 0.722 ± 0.077 | 0.721 ± 0.085 |
| Disjoint paraphrase margin spread $\mathrm{SD}_5(m)$ | 5 | 0.603 ± 0.069 | 0.608 ± 0.128 | 0.555 ± 0.111 |

*(Released checkpoint all-49 flip AUROC: `0.923 / 0.974 / 0.974` for $|m|$.)*
Abstaining on the lowest 20% of $|m|$ cuts augmented flips eightfold (`4.8% -> 0.6%`),
whereas per-case image-swap labels on grounded models reduce to prediction error plus
question-level bias once de-circularized, and under an adversarial shortcut 80% $|m|$
gating retains **41.4%** eight-donor image-invariant predictions (`38.9% -> 41.4%`).

### E. Synthesis: Controlled FlipLens vs. Deployed 4B--7B Medical VLMs

| Axis | Controlled FlipLens finding (14.1M) | Deployed VLM counterpart (4B--7B) |
|---|---|---|
| **Origin, RoPE & coverage** | Regimes move flips `4.8% <-> 67.1% <-> 88.4%`; from-scratch RoPE lock-in (`42.6%`) breaks at $k=1$ (`5.3%`), leaving `~37%` lexical flips | Pretraining inoculates MedGemma-4B RoPE (`<= 2.1%` shift flips); canonical LoRA keeps lexical flips (`17.4%` query / `6.2%` pair) vs. augmented LoRA (`8.1% / 3.6%`) |
| **Readout mechanism** | Prefix-to-answer handoff in $L_0\text{--}L_2$; held-out $r=1$ SVD (`92.9%`) & 1D $w_{\text{yes}}-w_{\text{no}}$ (`99.0%`) restore flips | Lens-free transplant places commit at $L_{16}$ of 34; narrow-band LoRA prevents flips upstream |
| **Accuracy vs. grounding** | Register bias (`57.3%` acc / `0.779` AUROC) & clinical priors (`55.0% / 0.818`) hide visual ranking | Skewed prevalence and language priors yield high consistency/accuracy without image use |
| **Detection & gating** | 1-pass $\|m\|$ catches flips (`0.939--0.974`); shortcut gates retain `41.4%` 8-donor image invariance | 1-pass binary entropy catches flips (`0.821--0.83` AUROC); confidence gates select text-driven slices without swap audits |

---

## Quickstart (`transformers`)

```python
import torch
from transformers import AutoModel
from PIL import Image

model = AutoModel.from_pretrained("saillab/FlipLens", trust_remote_code=True).eval()

# 1. Standard VQA + single-pass flip-instability screen
input_ids, ans_pos = model.encode_questions([
    "is there pleural effusion?",
    "do you observe pleural effusion?",
])
vision_features, ground = model.encode_images([Image.open("cxr.png").convert("RGB")] * 2)

out = model.predict_with_margin(
    input_ids=input_ids,
    vision_features=vision_features,
    ground=ground,
    ans_pos=ans_pos,
)
print(out["answers"])       # ['yes', 'yes'] or ['no', 'no']
print(out["abs_margin"])    # single-pass |m| confidence (higher = more paraphrase-stable)
print(out["flip_entropy"])  # monotone-equivalent binary predictive entropy H(sigma(m))

# 2. Pre-RMSNorm residual capture & 1D readout subspace patching (Section 5)
logits, pre_norm_layers = model.capture_pre_norm_layers(
    input_ids=input_ids, vision_features=vision_features, ground=ground, ans_pos=ans_pos
)
w_readout = model.readout_direction()  # unit (w_yes - w_no) in R^384
patched_out = model.patch_layer_subspace(
    input_ids=input_ids[1:],
    vision_features=vision_features[1:],
    layer=4,
    donor_act=pre_norm_layers[4][:1],
    basis=w_readout,
    ground=ground[1:],
    ans_pos=ans_pos[1:],
)

# 3. Pure causal RoPE position-shift audit with zero wording change (Section 4)
rope_audit = model.audit_rope_shift(
    input_ids=input_ids[:1], vision_features=vision_features[:1], ground=ground[:1], ans_pos=ans_pos[:1]
)
print("Any flip across +1..+6 RoPE shifts:", bool(rope_audit["any_flip"][0]))
```

`encode_images` requires gated HuggingFace access to `google/medsiglip-448` and
`encode_questions` uses `google/medgemma-4b-it`'s tokenizer.

## Repository Structure

```
config.json               model configuration (fliplens_version: "2.1.0")
model.safetensors         14.1M Gemma-3 decoder + vision/grounding projection weights (bit-identical to v1.0/v2.0)
modeling_babymedgemma.py  self-contained Transformers wrapper + v2.1 mechanistic & RoPE helpers
```

## Citation

```bibtex
@article{sadanandan2026fliplens,
  title   = {FlipLens: A Controlled Probe of Paraphrase Sensitivity, Image Reliance, and Single-Pass Detection in Medical VLMs},
  author  = {Sadanandan, Binesh and Behzadan, Vahid},
  year    = {2026},
  note    = {SAIL Lab, University of New Haven}
}
```
