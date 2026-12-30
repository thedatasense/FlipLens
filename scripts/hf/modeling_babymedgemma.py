"""Transformers wrapper for FlipLens (v2.1.0, MedGemma-faithful probe).

    from transformers import AutoModel
    model = AutoModel.from_pretrained("saillab/FlipLens", trust_remote_code=True).eval()

Architecture highlights:
  * Frozen MedSigLIP-448 encoder run at 896x896 (4,096 patches pooled to 256 visual
    tokens, matching MedGemma's image-token budget) plus 1 attention-pooled global
    summary token (257 visual prefix tokens total).
  * Compact 6-layer, 384-wide Gemma-3 decoder (14,078,592 trainable parameters) with
    RoPE, RMSNorm, grouped-query attention (6 Q / 2 KV), GeGLU, and causal prefix fusion.
  * MedGemma's SentencePiece tokenizer pruned to the 141 pieces used by the corpus,
    with yes/no answers read directly from the tied Gemma-3 language-model head.
  * Trained on 86,288 per-finding-balanced chest X-ray questions (NIH ChestX-ray14 +
    PadChest-GR), pinning the vision-ablated floor at 0.500 and transferring zero-shot
    to MIMIC-CXR and VinDr-CXR.

Capabilities in v2.1.0 (100% backward-compatible with v1.0/v2.0 checkpoints and calls):
  * `encode_questions(texts)` for batched tokenization.
  * `predict_with_margin(...)` returning binary predictions alongside signed margin `m`,
    `|m|`, and monotone-equivalent binary predictive entropy `H(sigma(m))` for single-pass
    paraphrase-flip detection.
  * `capture_pre_norm_layers(...)` returning true pre-RMSNorm decoder block outputs
    `[L0..L5]` for causal activation/subspace patching, `patch_layer_subspace(...)` for
    rank-r / 1D subspace interventions, and `readout_direction()` for the 0-parameter
    tied LM-head vector `w_yes - w_no`.
  * `audit_rope_shift(...)` and `text_pos_offset` in `forward(...)` for pure causal RoPE
    position-shift experiments with zero wording change (shifting rotary angles only while
    leaving causal/sliding masks untouched).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import PretrainedConfig, PreTrainedModel
from transformers.modeling_outputs import SequenceClassifierOutput

__version__ = "2.1.0"

IMAGE_SIZE = 896        # MedGemma's input resolution
POOL_TO = 16            # 16x16 = 256 image tokens, MedGemma's budget
POOLED_SIZE = 448       # MedSigLIP's native resolution for its pooling head


class BabyMedGemmaConfig(PretrainedConfig):
    model_type = "baby_medgemma"

    def __init__(self, vocab_size=141, hidden_size=384, num_hidden_layers=6,
                 n_img=256, vision_dim=1152, max_len=20,
                 use_ground=True, ground_dim=1152,
                 tokenizer_name="google/medgemma-4b-it", tokenizer_hf_ids=None,
                 yes_id=None, no_id=None, fliplens_version="2.1.0", **kwargs):
        super().__init__(**kwargs)
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.num_hidden_layers = num_hidden_layers
        self.n_img = n_img
        self.vision_dim = vision_dim
        self.max_len = max_len
        self.use_ground = use_ground
        self.ground_dim = ground_dim
        self.tokenizer_name = tokenizer_name
        self.tokenizer_hf_ids = tokenizer_hf_ids or []
        self.yes_id = yes_id if yes_id is not None else vocab_size - 1
        self.no_id = no_id if no_id is not None else vocab_size - 2
        self.fliplens_version = fliplens_version
        self.num_labels = 2
        self.id2label = {0: "no", 1: "yes"}
        self.label2id = {"no": 0, "yes": 1}


def _gemma_text_config(c: BabyMedGemmaConfig):
    from transformers import Gemma3TextConfig
    dim, seq = c.hidden_size, c.n_img + c.max_len
    heads = max(2, dim // 64)
    return Gemma3TextConfig(
        hidden_size=dim, num_hidden_layers=c.num_hidden_layers,
        num_attention_heads=heads, num_key_value_heads=max(1, heads // 3),
        head_dim=dim // heads, intermediate_size=dim * 4, vocab_size=c.vocab_size,
        max_position_embeddings=seq + 8, sliding_window=seq + 8, rope_theta=10000.0,
        attn_logit_softcapping=None, final_logit_softcapping=None,
    )


class BabyMedGemmaForVQA(PreTrainedModel):
    config_class = BabyMedGemmaConfig
    main_input_name = "input_ids"

    def __init__(self, config: BabyMedGemmaConfig):
        super().__init__(config)
        from transformers import Gemma3TextModel
        self.gemma = Gemma3TextModel(_gemma_text_config(config))
        self.vproj = nn.Sequential(
            nn.LayerNorm(config.vision_dim), nn.Linear(config.vision_dim, config.hidden_size),
            nn.GELU(), nn.Linear(config.hidden_size, config.hidden_size))
        if config.use_ground:
            self.gproj = nn.Sequential(
                nn.LayerNorm(config.ground_dim), nn.Linear(config.ground_dim, config.hidden_size))
        self.n_patch = config.n_img
        self.n_img = config.n_img + (1 if config.use_ground else 0)
        self._hf2c = {h: i + 2 for i, h in enumerate(config.tokenizer_hf_ids)}
        self._tok = None
        self.post_init()

    def _build_inputs_embeds(self, input_ids, vision_features, ground=None):
        B = input_ids.shape[0]
        parts = []
        if self.config.use_ground:
            if ground is None:
                ground = torch.zeros(B, self.config.ground_dim,
                                     device=input_ids.device, dtype=self.dtype)
            parts.append(self.gproj(ground.to(self.dtype)).unsqueeze(1))
        parts.append(self.vproj(vision_features.to(self.dtype)))
        parts.append(self.gemma.get_input_embeddings()(input_ids))
        return torch.cat(parts, dim=1)

    # --- forward -----------------------------------------------------------
    def forward(self, input_ids=None, vision_features=None, ground=None,
                ans_pos=None, labels=None, output_hidden_states: bool = False,
                position_ids=None, text_pos_offset: int = 0, **kwargs):
        if vision_features is None:
            raise ValueError("vision_features required: pooled MedSigLIP patch tokens "
                             "[B, 256, 1152] (see encode_images)")
        B = input_ids.shape[0]
        if ans_pos is None:                      # [ans] token id is 1
            ans_pos = (input_ids == 1).float().argmax(dim=-1)
        embeds = self._build_inputs_embeds(input_ids, vision_features, ground)

        rot_handles = []
        if position_ids is None and text_pos_offset != 0:
            offset = int(text_pos_offset)
            start = self.n_img

            def _shift_pre_hook(_mod, args):
                x, pos = args[0], args[1]
                p = pos.clone()
                p = torch.where(p >= start, p + offset, p)
                return (x, p) + tuple(args[2:])

            rot_handles.append(self.gemma.rotary_emb.register_forward_pre_hook(_shift_pre_hook))
            if hasattr(self.gemma, "rotary_emb_local"):
                rot_handles.append(self.gemma.rotary_emb_local.register_forward_pre_hook(_shift_pre_hook))
        try:
            gemma_out = self.gemma(
                inputs_embeds=embeds,
                position_ids=position_ids,
                output_hidden_states=output_hidden_states,
            )
        finally:
            for h in rot_handles:
                h.remove()

        hidden = gemma_out.last_hidden_state
        idx = ans_pos.to(hidden.device) + self.n_img
        pooled = hidden[torch.arange(B, device=hidden.device), idx]
        W = self.gemma.get_input_embeddings().weight          # tied LM head
        logits = pooled @ W[[self.config.no_id, self.config.yes_id]].T   # [B,2] = [no,yes]
        loss = F.cross_entropy(logits, labels) if labels is not None else None
        return SequenceClassifierOutput(
            loss=loss,
            logits=logits,
            hidden_states=gemma_out.hidden_states if output_hidden_states else None,
        )

    # --- mechanistic & single-pass detection helpers (v2.1) ----------------
    def readout_direction(self, normalize: bool = True) -> torch.Tensor:
        """Return the 0-parameter tied LM-head vector w_yes - w_no in R^{hidden_size}."""
        W = self.gemma.get_input_embeddings().weight
        d = (W[self.config.yes_id] - W[self.config.no_id]).detach()
        return F.normalize(d, dim=-1) if normalize else d

    @torch.no_grad()
    def capture_pre_norm_layers(self, input_ids, vision_features, ground=None, ans_pos=None):
        """Return (logits, [L0, ..., L_{depth-1}]) with true pre-RMSNorm block outputs."""
        captured = [None] * len(self.gemma.layers)
        handles = []
        for li, block in enumerate(self.gemma.layers):
            def _make_hook(idx):
                def _hook(_mod, _inp, out):
                    h = out[0] if isinstance(out, tuple) else out
                    captured[idx] = h.detach()
                return _hook
            handles.append(block.register_forward_hook(_make_hook(li)))
        try:
            out = self.forward(input_ids=input_ids, vision_features=vision_features,
                               ground=ground, ans_pos=ans_pos)
        finally:
            for h in handles:
                h.remove()
        return out.logits, captured

    @torch.no_grad()
    def patch_layer_subspace(self, input_ids, vision_features, layer: int, donor_act: torch.Tensor,
                             basis: torch.Tensor | None = None, positions: str = "ans",
                             ground=None, ans_pos=None):
        """Patch pre-RMSNorm residual activations at `layer` from `donor_act` (`[B, N, D]`),
        either full-vector (`basis=None`) or projected onto orthonormal `basis` (`[r, D]` or `[D]`)."""
        B = input_ids.shape[0]
        if ans_pos is None:
            ans_pos = (input_ids == 1).float().argmax(dim=-1)
        ans_idx = ans_pos.to(input_ids.device) + self.n_img
        if basis is not None and basis.ndim == 1:
            basis = F.normalize(basis, dim=-1).unsqueeze(0)

        def _patch_hook(_mod, _inp, output):
            hs = output[0] if isinstance(output, tuple) else output
            d = donor_act.to(hs.device, hs.dtype)
            mask = torch.zeros(B, hs.shape[1], 1, device=hs.device, dtype=hs.dtype)
            if positions == "all":
                mask[:] = 1.0
            elif positions == "ans":
                mask[torch.arange(B, device=hs.device), ans_idx] = 1.0
            elif positions == "prefix":
                for bi in range(B):
                    mask[bi, self.n_img : int(ans_idx[bi].item())] = 1.0
            elif positions == "text":
                mask[:, self.n_img:] = 1.0
            else:
                raise ValueError(f"Unknown positions={positions!r}")
            if basis is None:
                rep = d
            else:
                U = basis.to(hs.device, hs.dtype)
                rep = hs + ((d - hs) @ U.T) @ U
            patched = hs * (1.0 - mask) + rep * mask
            return (patched,) + tuple(output[1:]) if isinstance(output, tuple) else patched

        handle = self.gemma.layers[layer].register_forward_hook(_patch_hook)
        try:
            return self.forward(input_ids=input_ids, vision_features=vision_features,
                                ground=ground, ans_pos=ans_pos)
        finally:
            handle.remove()

    @torch.no_grad()
    def audit_rope_shift(self, input_ids, vision_features, ground=None, ans_pos=None,
                         shifts: tuple[int, ...] = (0, 1, 2, 3, 4, 6)):
        """Pure causal RoPE position-shift intervention (zero wording change)."""
        base_logits = self.forward(input_ids=input_ids, vision_features=vision_features,
                                   ground=ground, ans_pos=ans_pos, text_pos_offset=0).logits
        base_pred = base_logits.argmax(dim=-1)
        by_shift = {}
        all_preds = [base_pred]
        for dp in shifts:
            lg = base_logits if dp == 0 else self.forward(
                input_ids=input_ids, vision_features=vision_features,
                ground=ground, ans_pos=ans_pos, text_pos_offset=int(dp)
            ).logits
            pr = lg.argmax(dim=-1)
            if dp != 0:
                all_preds.append(pr)
            by_shift[int(dp)] = {
                "logits": lg,
                "margin": lg[:, 1] - lg[:, 0],
                "flipped_vs_0": pr != base_pred,
            }
        stacked = torch.stack(all_preds, dim=0)
        any_flip = (stacked.max(dim=0).values - stacked.min(dim=0).values) > 0
        return {"by_shift": by_shift, "any_flip": any_flip}

    @torch.no_grad()
    def predict_with_margin(self, input_ids, vision_features, ground=None, ans_pos=None):
        """Single-pass inference + flip-instability screen (|margin| and binary entropy)."""
        logits = self.forward(input_ids=input_ids, vision_features=vision_features,
                              ground=ground, ans_pos=ans_pos).logits
        margin = logits[:, 1] - logits[:, 0]
        p_yes = torch.sigmoid(margin.clamp(-30.0, 30.0))
        entropy = -(p_yes * torch.log(p_yes + 1e-12) + (1.0 - p_yes) * torch.log(1.0 - p_yes + 1e-12))
        preds = [self.config.id2label[int(i)] for i in (margin > 0).long().tolist()]
        return {
            "logits": logits,
            "answers": preds,
            "margin": margin,
            "abs_margin": margin.abs(),
            "flip_entropy": entropy,
        }

    # --- tokenization & vision helpers -------------------------------------
    def encode_question(self, text: str):
        """Tokenize one question with MedGemma's SentencePiece, mapped into the pruned table."""
        return self.encode_questions([text])

    def encode_questions(self, texts: list[str]):
        """Batch-tokenize questions into (input_ids [B, max_len], ans_pos [B])."""
        if self._tok is None:
            from transformers import AutoTokenizer
            self._tok = AutoTokenizer.from_pretrained(self.config.tokenizer_name)
        all_ids, all_ap = [], []
        for text in texts:
            hf = self._tok(text.lower(), add_special_tokens=False)["input_ids"]
            ids = [self._hf2c[i] for i in hf if i in self._hf2c][: self.config.max_len - 1]
            ids = ids + [1]                                   # [ans]
            ans_pos = len(ids) - 1
            ids = ids + [0] * (self.config.max_len - len(ids))
            all_ids.append(ids)
            all_ap.append(ans_pos)
        return torch.tensor(all_ids, dtype=torch.long), torch.tensor(all_ap, dtype=torch.long)

    @staticmethod
    @torch.no_grad()
    def encode_images(pil_images, device="cpu", dtype=torch.float32):
        """-> (vision_features [B,256,1152], ground [B,1152]).
        Needs gated access to google/medsiglip-448."""
        from transformers import AutoModel, AutoProcessor
        proc = AutoProcessor.from_pretrained("google/medsiglip-448")
        enc = AutoModel.from_pretrained("google/medsiglip-448").to(device).eval()
        big = [im.resize((IMAGE_SIZE, IMAGE_SIZE)) for im in pil_images]
        px = proc(images=big, return_tensors="pt",
                  size={"height": IMAGE_SIZE, "width": IMAGE_SIZE})["pixel_values"].to(device)
        out = enc.vision_model(pixel_values=px, interpolate_pos_encoding=True).last_hidden_state
        B, N, D = out.shape
        g = int(N ** 0.5)
        k = max(1, g // POOL_TO)
        grid = out.float().transpose(1, 2).reshape(B, D, g, g)
        patch = F.avg_pool2d(grid, k, k).flatten(2).transpose(1, 2)      # [B,256,1152]
        px2 = proc(images=pil_images, return_tensors="pt")["pixel_values"].to(device)
        im_feat = enc.get_image_features(pixel_values=px2)
        if not isinstance(im_feat, torch.Tensor):
            im_feat = im_feat.pooler_output
        ground = F.normalize(im_feat.float(), dim=-1)
        return patch.to(dtype), ground.to(dtype)
