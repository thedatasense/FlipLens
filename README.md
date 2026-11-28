# FlipLens (`baby-MedGemma` Probe)

A controlled, **MedGemma-faithful** 14.1M-parameter chest radiograph probe for causally
isolating where **Paraphrase Sensitivity Failure (PSF)** in medical vision-language models
originates, how it commits in the decoder readout, when binary accuracy hides visual
grounding, and what single-pass confidence gates can and cannot detect.

- Model weights (`v2.1`): **[huggingface.co/saillab/FlipLens](https://huggingface.co/saillab/FlipLens)**
- Paper & reproducibility repository: **[github.com/thedatasense/FlipLens-paper](https://github.com/thedatasense/FlipLens-paper)**
- PSF-Med benchmark: **[huggingface.co/datasets/saillab/psf-med](https://huggingface.co/datasets/saillab/psf-med)**
- Interactive write-up: **[bineshkumar.me/phd-thesis/causality](https://bineshkumar.me/phd-thesis/causality/)**
- Live single-pass flip-detector demo: **[bineshkumar.me/phd-thesis/explorer/#margin-demo](https://bineshkumar.me/phd-thesis/explorer/#margin-demo)**

> **Scope.** FlipLens is a controlled research probe, **not a clinical medical VQA model**.
> It answers binary presence questions across 14 thoracic findings using MedGemma's
> SentencePiece vocabulary pruned to the 141 pieces in this corpus. Not a medical device;
> not for clinical use.

---

## Architecture

```
chest X-ray ──► MedSigLIP-448 at 896x896 (frozen, 429M)
                  ├── 4096 patches avg-pooled to 256 tokens ──┐
                  └── 1 attention-pooled summary token ───────┼─► inline prefix (257 tokens)
question (paraphrase) ──► pruned MedGemma SentencePiece ──────┤
                                                              ▼
                                     6-layer, 384-wide Gemma-3 decoder (14.1M)
                                     RoPE · RMSNorm · GQA (6 Q / 2 KV) · GeGLU
                                                              ▼
                                  m = z_yes - z_no read from tied Gemma-3 LM head
```

Trained on **86,288 per-finding 50/50 balanced binary questions** from NIH ChestX-ray14
(83,328) and PadChest-GR (2,960), holding out **MIMIC-CXR** ($n=450$) and **VinDr-CXR**
($n=5,478$) as unseen hospitals. Because every split is balanced per finding, any
vision-ablated strategy scores `0.500` by construction, and all accuracy above `0.500` is
visual.

---

## Headline Results (8-Seed Suites & 4B Transfer)

### 1. Zero-shot visual grounding across unseen hospitals (`results_strengthen_2026-11-27/s1_ood_transfer_grid.json`)

| Evaluation cohort | $n$ | Released Acc. | 8-seed Acc. | Released AUROC | 8-seed AUROC | 8-seed Flip (%) |
|---|---:|---:|---:|---:|---:|---:|
| In-distribution (held-out images) | 15,112 | 0.748 | 0.751 ± 0.003 | 0.827 | 0.829 ± 0.002 | 4.8 ± 1.2 |
| **MIMIC-CXR (unseen hospital)** | 450 | 0.671 | 0.670 ± 0.014 | **0.743** | **0.738 ± 0.004** | 4.3 ± 1.6 |
| **VinDr-CXR (unseen hospital)** | 5,478 | 0.686 | 0.674 ± 0.015 | **0.756** | **0.749 ± 0.017** | 6.4 ± 2.0 |
| VinDr-CXR (ex. pleural thickening) | 5,224 | 0.700 | 0.688 ± 0.016 | **0.769** | **0.763 ± 0.017** | 6.2 ± 1.9 |
| Vision-ablated floor (all splits) | -- | 0.500 | 0.500 ± 0.000 | 0.500 | 0.500 ± 0.000 | -- |

### 2. Data provenance, RoPE lock-in, and pretrained `MedGemma-4B` transfer (`s1`, `s3`, `s8`, `s9`)
- **Double-OOD regime transfer (`s8_adversarial_heldout_clean.json`):** Varying only the
  training-phrasing distribution moves cluster flip rates from **`4.8% ± 1.2%`** (`augmented`)
  to **`67.1% ± 11.5%`** (`canonical`) and **`88.4% ± 1.6%`** (`adversarial`), and transfers
  zero-shot when **all 24 test templates are strictly withheld from training in every regime**:
  `25.7%` vs. `66.8%` vs. `88.4%` on validation, `23.9%` vs. `73.1%` vs. `89.0%` on
  MIMIC-CXR, and `27.0%` vs. `80.9%` vs. `93.2%` on VinDr-CXR (Cliff's $|\delta| = 1.00$
  across all validation pairs and against `augmented` in every hospital).
- **From-scratch RoPE lock-in (`s3_nope_position_and_dose.json`):** Decoder depth/width
  (`3x544`, `12x272`) preserve the regime ordering, while `NoPE` halves canonical flips
  (`37.2% ± 3.8%`). Shifting text RoPE `position_ids` by $+1\dots+6$ on the **exact canonical
  words** flips canonical RoPE on **`42.6%`** of clusters vs. **`5.3%`** at dose $k=1$,
  explaining why $k=1$ produces a step-function drop (`27.1%`) across unseen syntactic,
  scope, and specificity templates.
- **Pretrained `MedGemma-4B` transfer check (`s9_medgemma4b_rope_check.json`):** Running the
  identical causal rotary-shift intervention on deployed `google/medgemma-4b-it` ($n=238$
  patient-disjoint MIMIC-CXR presence questions, 991 pairs) shows that broad text pretraining
  **permanently inoculates RoPE against positional lock-in** (`≤ 2.1%` cumulative flips across
  Base `2.1%`, 3-seed single-template Canonical LoRA `0.7%–0.8%`, and Paraphrase-Augmented
  LoRA `1.3%–1.7%`), whereas **lexical-register sensitivity survives pretraining**:
  single-template Canonical LoRA leaves query-level flips at **`17.4% ± 0.6%`** (`6.2%`
  pairwise) on $L_{15\text{--}19}$ and **`15.3% ± 1.8%`** (`5.2%` pairwise) on $L_{0\text{--}33}$
  (near Base's `19.3% / 8.6%`), while matched Paraphrase-Augmented LoRA halves flips to
  **`8.1% ± 1.9%`** (`3.6%` pairwise) and **`7.8% ± 1.2%`** (`2.9%` pairwise).

### 3. Readout mechanism & disjoint subspace patching (`s4`, `s7`, `scripts/experiments/experiment_e.py`)
- Using true pre-RMSNorm decoder block hooks across $L_0\text{--}L_5$, question-prefix
  sufficiency decays (`0.537 -> 0.000`) as answer-position sufficiency climbs
  (`0.638 -> 1.000`).
- Fitting a shared rank-$r$ SVD subspace on 50% discovery clusters restores **`92.9%`**
  ($r=1$) and **`97.7%`** ($r=4$) of flips on the 50% disjoint held-out clusters at $L_4$,
  while the **0-parameter 1D tied LM-head vector** $w_{\text{yes}} - w_{\text{no}}$ alone
  restores **`99.0%`--`100.0%`** across $L_3\text{--}L_5$ (corroborated across 8 seeds by
  TopK SAEs at $|\cos| = 0.724$ and a Jacobian lens).

### 4. Boundary-shift accuracy failure (`s5`)
- When thresholds shift under yes-register shortcuts (`57.3%` acc vs. `0.779` AUROC) or NIH
  clinical disease prevalence priors (`55.0%` acc vs. `0.818` AUROC; `53.9%` at $\pi=0.05$),
  binary accuracy compresses toward the `0.500` blind floor on FlipLens while per-finding
  margin AUROC preserves visual discrimination (matching the `0.501/0.522/0.526` acc vs.
  `0.500/0.502/0.604` AUROC existence proof on the earlier 1,841-question probe).

### 5. Single-pass flip detection vs. shortcut gating (`s6`)
- Single-pass $|m| \equiv H(\sigma(m))$ detects flips on 24 unseen templates at AUROC
  **`0.939 / 0.974 / 0.933`** (Val / MIMIC-CXR / VinDr-CXR), outperforming leak-free
  disjoint $k=5$ vote disagreement (`0.693 / 0.722 / 0.721`), raw spread $\mathrm{SD}_5(m)$
  (`0.603 / 0.608 / 0.555`), and hidden-state probing (`0.780 / 0.740 / 0.822`).
- Retaining top-80% $|m|$ cuts `augmented` flips `4.8% -> 0.6%` (`0.3%` 8-donor image
  invariance), whereas on `adversarial` shortcut models it retains **`41.4%`** 8-donor
  image-invariant predictions (`38.9% -> 41.4%`).

---

## Repository Layout

| Path | Description |
|---|---|
| `src/babygemma/` | Core Gemma-3 probe model, MedSigLIP feature dataset (with leak-free `NANO_PARA_HELDOUT` across all regimes), tokenizer, training & metrics |
| `scripts/data/` | `build_transfer_index.py` (builds the balanced multi-cohort index from local datasets), MedSigLIP caching |
| `scripts/train/` | Training drivers for regime grids, held-out template splits, dose-response, and decoder variants |
| `scripts/experiments/` | Causal subspace patching (`experiment_e.py`), divergence (`experiment_a.py`), TopK SAE (`sae.py`), Jacobian lens (`jlens.py`) |
| `scripts/analysis/` | Zero-shot hospital transfer (`eval_transfer.py`), threshold sweep, flip detection (`detect.py`), route-flip pilot |
| `scripts/hf/` | Self-contained HuggingFace `v2.1` wrapper (`modeling_babymedgemma.py`) and exporter (`convert_to_hf.py`) |
| `results_transfer/` & `results_transfer_grid/` | Released checkpoint evaluation and 8-seed regime grid outputs |
| `results_readiness_2026-11-22/` | 8-seed held-out template, architecture-variant (`3x544`, `12x272`, `NoPE`), and dose ($k=1..24$) outputs |
| `results_strengthen_2026-11-27/` | Full `S1`--`S9` strengthening suite JSONs (including clean 8-seed unseen `Adversarial` `s8` and pretrained `MedGemma-4B` RoPE check `s9`) and drivers (`drivers/`) |

---

## Quickstart

### Load from HuggingFace (`saillab/FlipLens`)

```python
from transformers import AutoModel
from PIL import Image

model = AutoModel.from_pretrained("saillab/FlipLens", trust_remote_code=True).eval()
input_ids, ans_pos = model.encode_questions(["is there cardiomegaly?"])
vision_features, ground = model.encode_images([Image.open("cxr.png").convert("RGB")])

out = model.predict_with_margin(
    input_ids=input_ids, vision_features=vision_features, ground=ground, ans_pos=ans_pos
)
print(out["answers"][0], float(out["abs_margin"][0]), float(out["flip_entropy"][0]))

# Mechanistic helpers: pre-RMSNorm capture, 1D readout patching, and causal RoPE shift
logits, pre_layers = model.capture_pre_norm_layers(
    input_ids=input_ids, vision_features=vision_features, ground=ground, ans_pos=ans_pos
)
w_readout = model.readout_direction()
rope_audit = model.audit_rope_shift(
    input_ids=input_ids, vision_features=vision_features, ground=ground, ans_pos=ans_pos
)
```

### Reproduce from source

```bash
pip install -e .
# Package and verify HuggingFace v2.1 export against local cache:
NANO_INDEX=data/index_transfer.json NANO_GEMMA_TOK=1 NANO_MAXLEN=20 \
  PYTHONPATH=src python scripts/hf/convert_to_hf.py
```

## License

Code is released for research use; MedSigLIP and MedGemma components are subject to the
[Health AI Developer Foundations terms](https://developers.google.com/health-ai-developer-foundations/terms).
