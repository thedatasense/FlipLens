"""S8: Clean 8-seed held-out-24 Adversarial training & double-OOD evaluation.

Eliminates the Table 2 sampling asymmetry: in `dataset.py:113-120`, `NANO_PARA_HELDOUT=1`
filtered `augmented` training paraphrases to `para_split == 'train'` (24 train-half
templates, 6 per phenomenon), whereas `adversarial` sampled from all 48 templates.

Here we train 8 `adversarial` seeds (`s0..s7`) with `paras` strictly restricted to
`para_split == 'train'` (12 yes-register templates: 6 lexical + 6 specificity;
12 no-register templates: 6 scope + 6 syntactic), withholding all 24 `heldout`
templates completely from training while preserving the exact grid/held-out training
recipe (`lr=5e-4, weight_decay=0.02, batch_size=128, steps=12000, eval_every=500,
patience=12, use_ground=True`).

Usage:
  # Shard worker (runs specified seeds):
  CUDA_VISIBLE_DEVICES=1 python s8_adversarial_heldout_clean.py --seeds 0,1
  # Final aggregation across all 8 seeds + existing augmented/canonical held-out seeds:
  CUDA_VISIBLE_DEVICES=1 python s8_adversarial_heldout_clean.py --aggregate-only
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import random
import time

import numpy as np
import torch

from common import (
    ANSWER_STOI,
    BM_ROOT,
     BabyGemmaVLM,
    Ex,
    NanoDataset,
    OUT_ROOT,
    PHENOMENA,
    build_model,
    build_split_examples,
    cluster_and_pairwise_flip,
    dispersion_ratio,
    forward_dataset,
    load_caches,
    mwu_cliff,
    orig_vs_subset_flip,
    safe_auc,
    save_json,
    summary_stats,
)
from babygemma.dataset import ADV_NO, ADV_YES, _balance
from babygemma.gemma_model import n_params


CKPT_DIR = os.path.join(OUT_ROOT, "B_heldout_adv_clean")


def set_seed(s: int):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def make_clean_heldout_adv_examples(index, seed: int, adv_strength: float = 0.9) -> list[Ex]:
    """Identical RNG sequence & logic to `dataset.make_training_examples(..., 'adversarial')`,
    except `paras` is restricted strictly to `para_split == 'train'` (the 24 train-half templates)."""
    rng = random.Random(seed)
    train = [r for r in index if r["split"] == "train"]
    examples: list[Ex] = []
    n_heldout_leaked = 0
    for cid, r in enumerate(train):
        ans = r["answer"]
        paras = [p for p in r["paraphrases"] if p.get("para_split", "train") == "train"]
        assert len(paras) == 24, f"Expected 24 train-half paraphrases, got {len(paras)}"
        want = ADV_YES if ans == "yes" else ADV_NO
        aligned = [p for p in paras if p.get("phenomenon") in want]
        other = [p for p in paras if p.get("phenomenon") not in want]
        assert len(aligned) == 12 and len(other) == 12
        pool = aligned if rng.random() < adv_strength else other
        chosen = rng.choice(pool)
        if chosen.get("para_split") == "heldout":
            n_heldout_leaked += 1
        examples.append(Ex(r["image_path"], chosen["text"], ans, chosen.get("phenomenon"), cid))
    assert n_heldout_leaked == 0
    examples = _balance(examples, rng)
    return examples


def verify_zero_template_leakage(train_ex: list[Ex], eval_heldout_ex: list[Ex]):
    """Verify zero string overlap between non-original held-out test phrasings and training examples."""
    train_texts = {e.text for e in train_ex}
    ho_only_texts = {e.text for e in eval_heldout_ex if e.phenomenon != "original"}
    overlap = train_texts & ho_only_texts
    assert not overlap, f"LEAK DETECTED: {len(overlap)} held-out strings in train_ex!"


def train_one_seed(seed: int, idx, tok, feats, pc, val_orig_ds: NanoDataset, val_ho2k_ds: NanoDataset, device="cuda"):
    t0 = time.time()
    set_seed(seed)
    gdim = pc["pooled"].shape[1]
    model = BabyGemmaVLM(
        vocab_size=len(tok),
        dim=384,
        depth=6,
        max_len=getattr(tok, "max_len", 20),
        yes_id=tok.stoi["yes"],
        no_id=tok.stoi["no"],
        use_ground=True,
        ground_dim=gdim,
    ).to(device)

    train_ex = make_clean_heldout_adv_examples(idx, seed=seed, adv_strength=0.9)
    verify_zero_template_leakage(train_ex, val_ho2k_ds.examples)
    train_ds = NanoDataset(train_ex, tok, feats, pooled=pc, device=device)

    n_train = len(train_ds)
    batch_size = 128
    steps = 12000
    lr = 5e-4
    eval_every = 500
    patience = 12

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.02)
    lossf = torch.nn.CrossEntropyLoss()
    ans_gpu = torch.from_numpy(train_ds.answers_np).to(device)

    gen = torch.Generator(device="cpu").manual_seed(seed)
    best_acc, best_state, bad, best_step = -1.0, None, 0, 0
    step, done = 0, False

    model.train()
    while not done:
        perm = torch.randperm(n_train, generator=gen).to(device)
        n_batches = n_train // batch_size  # drop_last=True
        for bi in range(n_batches):
            b_idx = perm[bi * batch_size : (bi + 1) * batch_size]
            ui = train_ds.img_idx[b_idx]
            vis = train_ds.uniq_vis[ui].float()
            gnd = train_ds.uniq_gnd[ui]
            toks = train_ds.tokens[b_idx]
            ap = train_ds.ans_pos[b_idx]
            yb = ans_gpu[b_idx]

            logits, _ = model(vis, toks, ap, ground=gnd)
            loss = lossf(logits, yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            step += 1

            if step % eval_every == 0:
                model.eval()
                _, vp, va, _ = forward_dataset(model, val_orig_ds, device=device)
                vacc = float((vp == va).mean())
                model.train()
                if vacc > best_acc + 1e-4:
                    best_acc = vacc
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                    bad = 0
                    best_step = step
                else:
                    bad += 1
                if step % 1500 == 0:
                    print(
                        f"  [adv_clean s{seed}] step {step}/{steps} loss={loss.item():.4f} "
                        f"val_acc={vacc:.3f} best={best_acc:.3f}@{best_step}",
                        flush=True,
                    )
                if bad >= patience:
                    done = True
                    break
            if step >= steps:
                done = True
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()

    _, preds, answers, clusters = forward_dataset(model, val_ho2k_ds, device=device)
    _, p_ni, a_ni, _ = forward_dataset(model, val_ho2k_ds, zero_vision=True, device=device)
    acc = float((preds == answers).mean())
    acc_ni = float((p_ni == a_ni).mean())
    c_flip, pw_flip = cluster_and_pairwise_flip(preds, clusters)

    outdir = os.path.join(CKPT_DIR, f"adversarial_s{seed}")
    os.makedirs(outdir, exist_ok=True)
    torch.save(model.state_dict(), os.path.join(outdir, "model.pt"))
    res = {
        "regime": "adversarial_heldout_clean",
        "para_split_train_only": True,
        "n_train_templates": 24,
        "n_withheld_templates": 24,
        "seed": seed,
        "steps": steps,
        "lr": lr,
        "depth": 6,
        "dim": 384,
        "early_stop_step": best_step,
        "val_acc": best_acc,
        "use_ground": True,
        "n_train": n_train,
        "n_eval_clusters": 2000,
        "trainable_params": n_params(model),
        "accuracy": acc,
        "accuracy_vision_ablated": acc_ni,
        "grounding_gap": acc - acc_ni,
        "flip_rate": c_flip,
        "pairwise_flip_rate": pw_flip,
        "wall_seconds": round(time.time() - t0, 2),
    }
    save_json(res, os.path.join(outdir, "result.json"))
    print(
        f"[S8 train DONE] s{seed} ({res['wall_seconds']:.1f}s) stop@{best_step} "
        f"val_orig_acc={best_acc:.3f} ho25_acc={acc:.3f} ni={acc_ni:.3f} ho25_flip={c_flip*100:.1f}%",
        flush=True,
    )
    return res


def ckpt_for_clean(reg: str, s: int) -> str:
    if reg == "adversarial":
        return os.path.join(CKPT_DIR, f"adversarial_s{s}/model.pt")
    if s < 6:
        return os.path.join(BM_ROOT, f"results_transfer_heldout/B/{reg}_s{s}/model.pt")
    return os.path.join(BM_ROOT, f"results_readiness_2026-11-22/B_heldout/{reg}_s{s}/model.pt")


def score_split(marg, pred, ans, pz, clu, is_orig, is_heldout, phens):
    keep_ho = is_orig | is_heldout
    keep_seen = is_orig | (~is_heldout)
    c_ho, pw_ho = cluster_and_pairwise_flip(pred[keep_ho], clu[keep_ho])
    c_seen, pw_seen = cluster_and_pairwise_flip(pred[keep_seen], clu[keep_seen])
    c_all, pw_all = cluster_and_pairwise_flip(pred, clu)
    per_phen = {}
    for ph in PHENOMENA:
        mk_ho = is_orig | ((phens == ph) & is_heldout)
        cho, pwho = cluster_and_pairwise_flip(pred[mk_ho], clu[mk_ho])
        _, orig_pw_ho = orig_vs_subset_flip(pred, clu, is_orig, (phens == ph) & is_heldout)
        per_phen[ph] = {
            "cluster_flip_heldout6": cho,
            "pairwise_flip_heldout6": pwho,
            "orig_disagree_heldout6": orig_pw_ho,
        }
    return {
        "acc_originals": float((pred[is_orig] == ans[is_orig]).mean()),
        "auc_originals": safe_auc(marg[is_orig], ans[is_orig]),
        "acc_heldout25": float((pred[keep_ho] == ans[keep_ho]).mean()),
        "text_only_acc_heldout25": float((pz[keep_ho] == ans[keep_ho]).mean()),
        "cluster_flip_heldout25": c_ho,
        "pairwise_flip_heldout25": pw_ho,
        "cluster_flip_seen25": c_seen,
        "pairwise_flip_seen25": pw_seen,
        "cluster_flip_all49": c_all,
        "pairwise_flip_all49": pw_all,
        "dispersion_heldout25": dispersion_ratio(marg[keep_ho], clu[keep_ho]),
        "per_phenomenon_heldout": per_phen,
    }


def run_aggregate(idx, tok, feats, pc):
    gdim = pc["pooled"].shape[1]
    splits = {}
    for sp, mc in [("val", 2000), ("ood_mimic", 0), ("ood_vindr", 2000)]:
        ex, q, o, ho, ph = build_split_examples(idx, sp, max_clusters=mc)
        splits[sp] = (NanoDataset(ex, tok, feats, pooled=pc), o, ho, ph)

    regimes = ["augmented", "canonical", "adversarial"]
    per_run = {}
    for reg in regimes:
        for s in range(8):
            tag = f"{reg}_s{s}"
            m = build_model(tok, ckpt_for_clean(reg, s), ground_dim=gdim)
            per_run[tag] = {}
            for sp, (ds, o, ho, ph) in splits.items():
                marg, pred, ans, clu = forward_dataset(m, ds)
                _, pz, _, _ = forward_dataset(m, ds, zero_vision=True)
                per_run[tag][sp] = score_split(marg, pred, ans, pz, clu, o, ho, ph)
            print(
                f"[S8 eval] {tag:16s} "
                f"val_unseen={per_run[tag]['val']['cluster_flip_heldout25']*100:.1f}% "
                f"mimic_unseen={per_run[tag]['ood_mimic']['cluster_flip_heldout25']*100:.1f}% "
                f"vindr_unseen={per_run[tag]['ood_vindr']['cluster_flip_heldout25']*100:.1f}%",
                flush=True,
            )

    agg = {}
    for reg in regimes:
        agg[reg] = {}
        for sp in splits:
            agg[reg][sp] = {}
            for n_seeds, label in [(6, "seeds6"), (8, "seeds8")]:
                tags = [f"{reg}_s{s}" for s in range(n_seeds)]
                agg[reg][sp][label] = {
                    k: summary_stats([per_run[t][sp][k] for t in tags])
                    for k in [
                        "acc_originals",
                        "auc_originals",
                        "acc_heldout25",
                        "text_only_acc_heldout25",
                        "cluster_flip_heldout25",
                        "pairwise_flip_heldout25",
                        "cluster_flip_seen25",
                        "cluster_flip_all49",
                        "dispersion_heldout25",
                    ]
                }
                agg[reg][sp][label]["per_phenomenon_heldout"] = {
                    ph: summary_stats([per_run[t][sp]["per_phenomenon_heldout"][ph]["cluster_flip_heldout6"] for t in tags])
                    for ph in PHENOMENA
                }

    tests_8 = {}
    for sp in splits:
        va = [per_run[f"augmented_s{s}"][sp]["cluster_flip_heldout25"] for s in range(8)]
        vc = [per_run[f"canonical_s{s}"][sp]["cluster_flip_heldout25"] for s in range(8)]
        vd = [per_run[f"adversarial_s{s}"][sp]["cluster_flip_heldout25"] for s in range(8)]
        tests_8[sp] = {
            "aug_vs_can": mwu_cliff(va, vc),
            "aug_vs_adv": mwu_cliff(va, vd),
            "adv_vs_can": mwu_cliff(vd, vc),
        }

    out_path = os.path.join(OUT_ROOT, "s8_adversarial_heldout_clean.json")
    save_json(
        {
            "description": "All 3 regimes strictly withhold the 24 held-out test templates during training (8 seeds per regime).",
            "aggregate": agg,
            "mwu_tests_8seed": tests_8,
            "per_run": per_run,
        },
        out_path,
    )
    print(f"[S8] Saved clean double-OOD summary -> {out_path}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=str, default="")
    ap.add_argument("--aggregate-only", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    idx, tok, feats, pc = load_caches()
    print(f"[S8] caches loaded in {time.time() - t0:.1f}s", flush=True)

    if not args.aggregate_only:
        seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
        val_rows = [r for r in idx if r["split"] == "val"]
        val_orig_ex = [Ex(r["image_path"], r["question"], r["answer"], "original", i) for i, r in enumerate(val_rows)]
        val_orig_ds = NanoDataset(val_orig_ex, tok, feats, pooled=pc)

        ex_v2k, _, o_v2k, ho_v2k, _ = build_split_examples(idx, "val", max_clusters=2000)
        ex_ho2k = [e for e, keep in zip(ex_v2k, o_v2k | ho_v2k) if keep]
        val_ho2k_ds = NanoDataset(ex_ho2k, tok, feats, pooled=pc)

        for s in seeds:
            train_one_seed(s, idx, tok, feats, pc, val_orig_ds, val_ho2k_ds)
    else:
        run_aggregate(idx, tok, feats, pc)


if __name__ == "__main__":
    main()
