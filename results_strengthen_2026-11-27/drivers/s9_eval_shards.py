"""Evaluate a single MedGemma-4B adapter checkpoint to a per-checkpoint JSON shard,
or merge all 15 checkpoint shards into `s9_medgemma4b_rope_check.json`."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from peft import PeftModel
from transformers import AutoProcessor

from s9_medgemma4b_rope_check import (
    BM_OUT,
    CANON_ADAPTER_ROOT,
    PROJECT,
    aggregate_group,
    evaluate_medgemma_rope_and_flips,
    find_adapter_dir,
    install_shiftable_rotary,
    load_fresh_base,
    load_test_questions,
    precompute_image_features,
)

SHARD_DIR = BM_OUT / "s9_ckpt_shards"


def get_all_specs() -> dict[str, Path | None]:
    fleet_root = PROJECT / "results/lora_fleet_patient_disjoint"
    return {
        "base_medgemma4b": None,
        **{f"aug_targeted_s{s}": find_adapter_dir(fleet_root / f"targeted_s{s}") for s in [42, 123, 456, 789, 2024]},
        **{f"aug_full_s{s}": find_adapter_dir(fleet_root / f"full_s{s}") for s in [42, 123, 456]},
        **{f"canon_targeted_s{s}": CANON_ADAPTER_ROOT / f"canonical_targeted_L15_19_s{s}" for s in [42, 123, 456]},
        **{f"canon_full_s{s}": CANON_ADAPTER_ROOT / f"canonical_full_L0_33_s{s}" for s in [42, 123, 456]},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpts", type=str, default="", help="Comma-separated checkpoint keys to evaluate")
    ap.add_argument("--merge", action="store_true")
    args = ap.parse_args()

    SHARD_DIR.mkdir(parents=True, exist_ok=True)
    specs = get_all_specs()

    if args.ckpts:
        processor = AutoProcessor.from_pretrained("google/medgemma-4b-it")
        yes_id = processor.tokenizer.encode("Yes", add_special_tokens=False)[0]
        no_id = processor.tokenizer.encode("No", add_special_tokens=False)[0]
        test_qs = load_test_questions()
        b0 = load_fresh_base("cuda")
        feat_cache = precompute_image_features(b0, processor, [q["filename"] for q in test_qs], device="cuda")
        del b0

        for name in [x.strip() for x in args.ckpts.split(",") if x.strip()]:
            out_f = SHARD_DIR / f"{name}.json"
            if out_f.exists():
                print(f"[shard] Reusing {out_f}", flush=True)
                continue
            adir = specs[name]
            b = load_fresh_base("cuda")
            if adir is None:
                res = evaluate_medgemma_rope_and_flips(b, processor, test_qs, feat_cache, yes_id, no_id, name, device="cuda")
                del b
            else:
                pm = PeftModel.from_pretrained(b, str(adir)).eval()
                install_shiftable_rotary(pm)
                res = evaluate_medgemma_rope_and_flips(pm, processor, test_qs, feat_cache, yes_id, no_id, name, device="cuda")
                del pm, b
            with open(out_f, "w") as f:
                json.dump(res, f, indent=2)
            print(f"[shard] Saved {out_f}", flush=True)

    if args.merge:
        per_ckpt = {}
        for name in specs:
            p = SHARD_DIR / f"{name}.json"
            assert p.exists(), f"Missing shard: {p}"
            per_ckpt[name] = json.load(open(p))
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
        print(f"[S9 MERGED] Saved -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
