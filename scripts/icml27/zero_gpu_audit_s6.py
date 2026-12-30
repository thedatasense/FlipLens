"""Zero-GPU audit computing AUPRC, FPR@95TPR, FPR@90TPR, and 95% bootstrap CIs
for the existing FlipLens binary detection artifacts.

Pure stdlib implementation (no numpy/sklearn/torch required) so it runs on any
Python 3.10+ CPU environment.

Reads:
  - results_transfer/detect.json
  - results_transfer/detect_percase.json
  - results_strengthen_2026-11-27/s6_detection_8seed_and_gating.json

Writes:
  - results_strengthen_2026-11-27/s6_auprc_fpr95_audit.json
"""
from __future__ import annotations

import json
import math
import os
import random

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DETECT_JSON = os.path.join(ROOT, "results_transfer", "detect.json")
PERCASE_JSON = os.path.join(ROOT, "results_transfer", "detect_percase.json")
S6_JSON = os.path.join(ROOT, "results_strengthen_2026-11-27", "s6_detection_8seed_and_gating.json")
OUT_JSON = os.path.join(ROOT, "results_strengthen_2026-11-27", "s6_auprc_fpr95_audit.json")


def _filter_finite(scores, labels):
    out_s, out_y = [], []
    for s, y in zip(scores, labels):
        if s is None or y is None:
            continue
        sf = float(s)
        if not math.isfinite(sf):
            continue
        out_s.append(sf)
        out_y.append(int(y))
    return out_s, out_y


def auroc(scores, labels) -> float:
    """Tie-aware Mann-Whitney AUROC (HIGHER score predicts label == 1)."""
    s, y = _filter_finite(scores, labels)
    n_pos = sum(y)
    n_neg = len(y) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    pairs = sorted(zip(s, y), key=lambda t: t[0])
    rank_sum_pos = 0.0
    i = 0
    n = len(pairs)
    while i < n:
        j = i + 1
        while j < n and pairs[j][0] == pairs[i][0]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        for k in range(i, j):
            if pairs[k][1] == 1:
                rank_sum_pos += avg_rank
        i = j
    return (rank_sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def auprc(scores, labels) -> float:
    """Tie-aware Average Precision / AUPRC (HIGHER score predicts label == 1)."""
    s, y = _filter_finite(scores, labels)
    n_pos = sum(y)
    if n_pos == 0 or n_pos == len(y):
        return float("nan")
    pairs = sorted(zip(s, y), key=lambda t: -t[0])
    tps = 0
    fps = 0
    prev_rec = 0.0
    ap = 0.0
    i = 0
    n = len(pairs)
    while i < n:
        j = i
        sc = pairs[i][0]
        while j < n and pairs[j][0] == sc:
            if pairs[j][1] == 1:
                tps += 1
            else:
                fps += 1
            j += 1
        rec = tps / n_pos
        prec = tps / (tps + fps)
        ap += (rec - prev_rec) * prec
        prev_rec = rec
        i = j
    return ap


def fpr_at_tpr(scores, labels, target_tpr: float = 0.95) -> float:
    """Minimum FPR achieved at TPR >= target_tpr (HIGHER score predicts label == 1)."""
    s, y = _filter_finite(scores, labels)
    n_pos = sum(y)
    n_neg = len(y) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    pairs = sorted(zip(s, y), key=lambda t: -t[0])
    tps = 0
    fps = 0
    i = 0
    n = len(pairs)
    while i < n:
        j = i
        sc = pairs[i][0]
        while j < n and pairs[j][0] == sc:
            if pairs[j][1] == 1:
                tps += 1
            else:
                fps += 1
            j += 1
        if (tps / n_pos) >= target_tpr:
            return fps / n_neg
        i = j
    return 1.0


def bootstrap_ci(scores, labels, fn, n_boot: int = 1000, seed: int = 0) -> list[float]:
    s, y = _filter_finite(scores, labels)
    n = len(s)
    if n == 0 or sum(y) in (0, n):
        return [float("nan"), float("nan")]
    rng = random.Random(seed)
    vals = []
    for _ in range(n_boot):
        idxs = [rng.randrange(n) for _ in range(n)]
        bs = [s[k] for k in idxs]
        by = [y[k] for k in idxs]
        if sum(by) in (0, n):
            continue
        v = fn(bs, by)
        if math.isfinite(v):
            vals.append(v)
    if not vals:
        return [float("nan"), float("nan")]
    vals.sort()
    lo = vals[int(0.025 * (len(vals) - 1))]
    hi = vals[int(0.975 * (len(vals) - 1))]
    return [round(lo, 6), round(hi, 6)]


def eval_detector(scores, labels, n_boot: int = 1000) -> dict:
    s, y = _filter_finite(scores, labels)
    base_rate = sum(y) / len(y) if y else float("nan")
    r_auroc = auroc(s, y)
    r_auprc = auprc(s, y)
    r_fpr95 = fpr_at_tpr(s, y, 0.95)
    r_fpr90 = fpr_at_tpr(s, y, 0.90)
    return {
        "n": len(y),
        "n_pos": sum(y),
        "base_rate": round(base_rate, 6),
        "auroc": round(r_auroc, 6),
        "auroc_ci95": bootstrap_ci(s, y, auroc, n_boot=n_boot),
        "auprc": round(r_auprc, 6),
        "auprc_ci95": bootstrap_ci(s, y, auprc, n_boot=n_boot),
        "auprc_lift_over_base": round(r_auprc / base_rate, 3) if base_rate > 0 else float("nan"),
        "fpr_at_95tpr": round(r_fpr95, 6),
        "fpr_at_90tpr": round(r_fpr90, 6),
    }


def selective_curve(abs_margins, flips, corrects, coverages=(0.5, 0.6, 0.7, 0.8, 0.9, 1.0)) -> dict:
    rows = sorted(zip(abs_margins, flips, corrects), key=lambda t: -t[0])
    n = len(rows)
    out = {}
    for cov in coverages:
        k = max(1, int(round(cov * n)))
        sub = rows[:k]
        out[f"{cov:.1f}"] = {
            "n": k,
            "min_abs_margin": round(sub[-1][0], 6),
            "acc": round(sum(t[2] for t in sub) / k, 6),
            "flip_rate": round(sum(t[1] for t in sub) / k, 6),
        }
    return out


def main():
    detect = json.load(open(DETECT_JSON))
    percase_ref = json.load(open(PERCASE_JSON))
    s6 = json.load(open(S6_JSON))

    out = {
        "description": (
            "Zero-GPU AUPRC, FPR@95TPR, FPR@90TPR, and 95% bootstrap CI audit "
            "on released FlipLens (v2_aug_s0) per-case records from detect.json, "
            "cross-checked against detect_percase.json and s6_detection_8seed_and_gating.json."
        ),
        "source_files": {
            "detect_json": "results_transfer/detect.json",
            "detect_percase_json": "results_transfer/detect_percase.json",
            "s6_json": "results_strengthen_2026-11-27/s6_detection_8seed_and_gating.json",
        },
        "splits": {},
        "s6_8seed_augmented_auroc_context": {},
    }

    for sp in ("val", "ood_mimic", "ood_vindr"):
        rows = detect[sp]["percase"]
        abs_m = [r["abs_margin"] for r in rows]
        neg_abs_m = [-m for m in abs_m]
        para_sd = [r["para_sd"] for r in rows]
        norm_sd = [r["para_sd"] / (r["abs_margin"] + 1e-8) for r in rows]
        swap_d = [r["swap_delta"] for r in rows]
        neg_swap_d = [-d for d in swap_d]
        y_flip = [int(r["flip"]) for r in rows]
        y_unrel = [int(r["unreliant"]) for r in rows]
        y_err = [1 - int(r["correct"]) for r in rows]
        corrects = [int(r["correct"]) for r in rows]

        # Cross-check against detect_percase.json
        ref_auroc = percase_ref[sp]["auroc_flip"]
        got_auroc = auroc(neg_abs_m, y_flip)

        out["splits"][sp] = {
            "n": len(rows),
            "flip_rate": round(sum(y_flip) / len(rows), 6),
            "unreliant_rate": round(sum(y_unrel) / len(rows), 6),
            "error_rate": round(sum(y_err) / len(rows), 6),
            "crosscheck_abs_margin_flip_auroc_ref": round(ref_auroc, 6),
            "crosscheck_abs_margin_flip_auroc_got": round(got_auroc, 6),
            "crosscheck_abs_diff": round(abs(got_auroc - ref_auroc), 6),
            "detect_flip": {
                "neg_abs_margin_1pass": eval_detector(neg_abs_m, y_flip),
                "para_sd_raw_kpass": eval_detector(para_sd, y_flip),
                "para_sd_over_margin_kpass": eval_detector(norm_sd, y_flip),
                "swap_delta_2pass": eval_detector(swap_d, y_flip),
            },
            "detect_error": {
                "neg_abs_margin_1pass": eval_detector(neg_abs_m, y_err),
                "para_sd_raw_kpass": eval_detector(para_sd, y_err),
                "para_sd_over_margin_kpass": eval_detector(norm_sd, y_err),
            },
            "detect_unreliant_rand1": {
                "neg_abs_margin_1pass": eval_detector(neg_abs_m, y_unrel),
                "neg_swap_delta_2pass": eval_detector(neg_swap_d, y_unrel),
                "para_sd_raw_kpass": eval_detector(para_sd, y_unrel),
            },
            "selective_prediction_abs_margin": selective_curve(abs_m, y_flip, corrects),
        }

    # Include compact 8-seed AUROC summary from s6 for side-by-side reference
    aug_agg = s6.get("aggregate", {}).get("augmented", {})
    for sp in ("val", "ood_mimic", "ood_vindr"):
        sp_d = aug_agg.get(sp, {}).get("aurocs", {}).get("flip_heldout25", {})
        if sp_d:
            out["s6_8seed_augmented_auroc_context"][sp] = {
                k: {
                    "mean": round(v["mean"], 6),
                    "std": round(v["std"], 6),
                    "n": v["n"],
                }
                for k, v in sp_d.items()
                if k in (
                    "abs_margin",
                    "pred_entropy",
                    "hidden_probe",
                    "seen_vote_disagree_k5",
                    "seen_margin_sd_k5",
                    "seen_norm_sd_k5",
                    "para_sd_over_margin_all49",
                )
            }

    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    with open(OUT_JSON, "w") as f:
        json.dump(out, f, indent=2)

    print(f"Wrote {OUT_JSON}")
    for sp in ("val", "ood_mimic", "ood_vindr"):
        df = out["splits"][sp]["detect_flip"]
        print(f"\n=== {sp} (n={out['splits'][sp]['n']}, flip_rate={out['splits'][sp]['flip_rate']:.4f}) ===")
        for name, m in df.items():
            print(
                f"  {name:28s} AUROC={m['auroc']:.4f}  AUPRC={m['auprc']:.4f} "
                f"({m['auprc_lift_over_base']:.1f}x base)  FPR@95={m['fpr_at_95tpr']:.4f}  FPR@90={m['fpr_at_90tpr']:.4f}"
            )


if __name__ == "__main__":
    main()
