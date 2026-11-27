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

# FlipLens (v2.0)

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

## What's New in v2.0

`v2.0.0` preserves the exact `v1.0` weights (`v2_aug_s0`, bit-identical logits) while
upgrading `modeling_babymedgemma.py` and the model card with the full 8-seed paper suite:

1. **Built-in single-pass flip detector (`predict_with_margin`):** Returns binary answers,
   signed margin $m = z_{\text{yes}} - z_{\text{no}}$, $|m|$, and monotone-equivalent
   binary predictive entropy $H(\sigma(m))$ in one forward pass.
2. **Mechanistic hooks (`capture_pre_norm_layers`, `readout_direction`, `text_pos_offset`):**
   Exposes true pre-RMSNorm decoder block activations $[L_0, \dots, L_5]$ (avoiding
   Gemma-3's post-RMSNorm `last_hidden_state` scale mismatch), the 0-parameter 1D tied
   readout vector $w_{\text{yes}} - w_{\text{no}}$, batched `encode_questions`, and causal
   RoPE position-shift offsets.
3. **Updated 8-seed empirical benchmarks:** Double-OOD regime transfer, RoPE positional
   lock-in resolution, disjoint cross-cluster SVD subspace patching, clinical prevalence
   shift audits, and leak-free single-pass vs. multi-pass flip detection.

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

## 2. Four Core Findings

### A. Training-phrasing provenance & RoPE positional lock-in
Varying only the training-phrasing distribution across 8 seeds per regime sets the binary
cluster flip rate and transfers intact to **24 unseen templates on unseen hospitals**
(Mann-Whitney $p = 1.6 \times 10^{-4}$, Cliff's $|\delta| = 1.00$):

| Training regime | All 48 (%) | Unseen 24 (Val, %) | Unseen 24 (MIMIC, %) | Unseen 24 (VinDr, %) | Accuracy (%) | Dispersion |
|---|---:|---:|---:|---:|---:|---:|
| **Augmented** (all paraphrases) | **4.8 ± 1.2** | **25.7 ± 3.7** | **23.9 ± 5.9** | **27.0 ± 5.0** | 75.3 ± 0.4 | 0.023 ± 0.004 |
| **Canonical** (1 fixed phrasing) | 67.1 ± 11.5 | 66.8 ± 5.0 | 73.1 ± 6.4 | 80.9 ± 7.8 | 66.8 ± 1.9 | 0.498 ± 0.146 |
| **Adversarial** (register shortcut) | 88.4 ± 1.6 | 90.1 ± 5.4 | 89.4 ± 6.2 | 91.7 ± 5.9 | 58.1 ± 1.2 | 1.362 ± 0.091 |

Decoder depth and width (`3x544`, `12x272`) leave this ordering unchanged, while disabling
RoPE (`NoPE`) halves canonical flips (`37.2% ± 3.8%`): shifting text rotary `position_ids`
by $+1\dots+6$ on the **exact canonical words** flips canonical RoPE on **42.6%** of
clusters vs. **5.3%** after adding just $k=1$ training paraphrase (`1.9%` augmented, `0.0%`
NoPE), explaining why $k=1$ already cuts unseen-template flips to `27.1%` across unseen
syntactic, scope, and specificity phenomena.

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

---

## Quickstart (`transformers`)

```python
import torch
from transformers import AutoModel
from PIL import Image

model = AutoModel.from_pretrained("saillab/FlipLens", trust_remote_code=True).eval()

# 1. Standard VQA + single-pass flip-instability screen (v2.0)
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

# 2. Pre-RMSNorm residual capture & 0-parameter readout axis for mechanistic analysis
logits, pre_norm_layers = model.capture_pre_norm_layers(
    input_ids=input_ids, vision_features=vision_features, ground=ground, ans_pos=ans_pos
)
w_readout = model.readout_direction()  # unit (w_yes - w_no) in R^384
```

`encode_images` requires gated HuggingFace access to `google/medsiglip-448` and
`encode_questions` uses `google/medgemma-4b-it`'s tokenizer.

## Repository Structure

```
config.json               model configuration (fliplens_version: "2.0.0")
model.safetensors         14.1M Gemma-3 decoder + vision/grounding projection weights
modeling_babymedgemma.py  self-contained Transformers wrapper + v2.0 mechanistic helpers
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
