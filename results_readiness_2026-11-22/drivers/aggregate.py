"""Aggregate the readiness-audit runs: per-seed values, mean, SD, 95% bootstrap CI.

    python aggregate.py > ../aggregate.json
"""
from __future__ import annotations

import glob, json, os, random, statistics as st

R = "/home/bsada1/babymedgemma/results_readiness_2026-11-22"
GRID = "/home/bsada1/babymedgemma/results_transfer_grid/B"
HELD = "/home/bsada1/babymedgemma/results_transfer_heldout/B"
PATCH = "/home/bsada1/babymedgemma/results_transfer_patch"
random.seed(0)


def boot_ci(vals, n=10000):
    if len(vals) < 2:
        return [None, None]
    means = sorted(st.fmean(random.choices(vals, k=len(vals))) for _ in range(n))
    return [means[int(0.025 * n)], means[int(0.975 * n) - 1]]


def summ(vals, seeds=None):
    vals = [v for v in vals if v is not None]
    if not vals:
        return None
    return {"n": len(vals), "seeds": seeds, "per_seed": [round(v, 5) for v in vals],
            "mean": round(st.fmean(vals), 5),
            "std": round(st.stdev(vals), 5) if len(vals) > 1 else 0.0,
            "ci95": [round(x, 5) if x is not None else None for x in boot_ci(vals)]}


def rj(path):
    try:
        return json.load(open(path))
    except Exception:
        return None


def collect(pattern, fname="result.json"):
    out = {}
    for d in sorted(glob.glob(pattern)):
        r = rj(os.path.join(d, fname))
        if r is not None:
            out[os.path.basename(d)] = r
    return out


agg = {"failures": []}

# ---- failures: any train dir without its result file ----
for d in sorted(glob.glob(f"{R}/*/**/", recursive=True)):
    if any(x in d for x in ("drivers", "smoke", "A_eval", "C_eval", "release_check")):
        continue
    if os.path.exists(os.path.join(d, "log.txt")):
        has = (os.path.exists(os.path.join(d, "result.json"))
               or os.path.exists(os.path.join(d, "experiment_e.json")))
        if not has:
            agg["failures"].append(d)

# ---- calibration ----
agg["calibration"] = {
    "heldout_augmented_s0": {"new": rj(f"{R}/calibration/heldout_augmented_s0/result.json"),
                             "existing": rj(f"{HELD}/augmented_s0/result.json")},
    "patch_augmented_s0": {"new": rj(f"{R}/calibration/patch_augmented_s0/experiment_e.json"),
                           "existing": rj(f"{PATCH}/augmented_s0/experiment_e.json")},
}

# ---- Block B1: held-out phrasing at 8 seeds (existing s0-5 + new s6-7) ----
b1 = {}
for regime in ["augmented", "canonical", "adversarial"]:
    rows, seeds = [], []
    for s in range(8):
        r = rj(f"{HELD}/{regime}_s{s}/result.json") if s < 6 else \
            rj(f"{R}/B_heldout/{regime}_s{s}/result.json")
        if r:
            rows.append(r); seeds.append(s)
    b1[regime] = {
        "flip": summ([r["flip_rate"] for r in rows], seeds),
        "accuracy": summ([r["accuracy"] for r in rows], seeds),
        "new_seeds_only": {s: rows[i]["flip_rate"] for i, s in enumerate(seeds) if s >= 6},
    }
agg["B1_heldout_8seeds"] = b1

# ---- Block B2: transplant at 8 seeds ----
b2 = {}
for regime in ["augmented", "adversarial"]:
    rows, seeds = [], []
    for s in range(8):
        r = rj(f"{PATCH}/{regime}_s{s}/experiment_e.json") if s < 3 else \
            rj(f"{R}/B_patch/{regime}_s{s}/experiment_e.json")
        if r:
            rows.append(r); seeds.append(s)
    L = len(rows[0]["net_rank1_by_layer"]) if rows else 0
    b2[regime] = {
        "seeds": seeds,
        "net_by_layer": {f"L{l}": summ([r["net_rank1_by_layer"][l] for r in rows], seeds)
                         for l in range(L)},
        "control_by_layer": {f"L{l}": summ([r["control_rank1_by_layer"][l] for r in rows], seeds)
                             for l in range(L)},
        # a seed can have an empty disruption list (no non-flip clusters sampled)
        "disruption_by_layer": {f"L{l}": summ(
            [r["nonflip_disruption_by_layer"][l] for r in rows
             if len(r["nonflip_disruption_by_layer"]) > l],
            [s for r, s in zip(rows, seeds) if len(r["nonflip_disruption_by_layer"]) > l])
            for l in range(L)},
    }
agg["B2_patch_8seeds"] = b2

# ---- Block A ----
a = {}
for variant, pat in [("noground", f"{R}/A_eval/noground_s*"),
                     ("grid_grounded_real", f"{R}/A_eval/grounded_real_s*"),
                     ("grid_grounded_shuffle", f"{R}/A_eval/grounded_shuffle_s*"),
                     ("pinned_grounded_real", f"{R}/A_eval/pinned_grounded_real_s*"),
                     ("pinned_grounded_shuffle", f"{R}/A_eval/pinned_grounded_shuffle_s*")]:
    evals = collect(pat, "eval.json")
    if not evals:
        continue
    a[variant] = {}
    for sp in ["val", "ood_mimic", "ood_vindr"]:
        rows = [(k, v[sp]) for k, v in sorted(evals.items()) if sp in v]
        seeds = [int(k.rsplit("_s", 1)[1]) for k, _ in rows]
        a[variant][sp] = {
            "acc": summ([v["acc_originals"] for _, v in rows], seeds),
            "auc_pooled": summ([v["auc_pooled_originals"] for _, v in rows], seeds),
            "auc_per_finding": summ([v["auc_per_finding_mean"] for _, v in rows], seeds),
            "text_only": summ([v["text_only_acc_originals"] for _, v in rows], seeds),
        }
agg["A_section6_current_probe"] = a
# training-side stats for the two trained A variants
for variant in ["A_noground", "A_grounded"]:
    rows = collect(f"{R}/{variant}/augmented_s*")
    if rows:
        seeds = [int(k.rsplit("_s", 1)[1]) for k in sorted(rows)]
        vals = [rows[k] for k in sorted(rows)]
        agg[f"{variant}_train"] = {
            "flip": summ([r["flip_rate"] for r in vals], seeds),
            "accuracy": summ([r["accuracy"] for r in vals], seeds),
            "text_only": summ([r["accuracy_vision_ablated"] for r in vals], seeds),
        }

# ---- Block C: dose-response ----
c = {}
for k in [1, 2, 4, 8, 16, 24, 48]:
    evals = collect(f"{R}/C_eval/k{k}_s*", "eval.json")
    trains = collect(f"{R}/C_dose/k{k}_s*") if k <= 16 else (
        {f"s{s}": rj(f"{HELD}/augmented_s{s}/result.json") for s in range(4)} if k == 24
        else {f"s{s}": rj(f"{GRID}/augmented_s{s}/result.json") for s in range(4)})
    if not evals:
        continue
    seeds = [int(kk.rsplit("_s", 1)[1]) for kk in sorted(evals)]
    ev = [evals[kk]["val"] for kk in sorted(evals)]
    c[f"k{k}"] = {
        "flip_all": summ([v["flip_all_phrasings"] for v in ev], seeds),
        "flip_heldout": summ([v["flip_heldout_phrasings"] for v in ev], seeds),
        "acc_originals": summ([v["acc_originals"] for v in ev], seeds),
        "heldout_seen_in_training": k == 48,
        "train_accuracy": summ([t["accuracy"] for t in trains.values() if t]) if trains else None,
    }
agg["C_dose_response"] = c

# ---- Block D: architecture variants ----
d = {}
for vname in ["shallow_d3w544", "deep_d12w272", "nope_d6w384"]:
    d[vname] = {}
    for regime in ["augmented", "canonical", "adversarial"]:
        rows = collect(f"{R}/D_arch/{vname}/{regime}_s*")
        if not rows:
            continue
        seeds = [int(k.rsplit("_s", 1)[1]) for k in sorted(rows)]
        vals = [rows[k] for k in sorted(rows)]
        d[vname][regime] = {
            "flip": summ([r["flip_rate"] for r in vals], seeds),
            "accuracy": summ([r["accuracy"] for r in vals], seeds),
            "text_only": summ([r["accuracy_vision_ablated"] for r in vals], seeds),
            "trainable_params": vals[0]["trainable_params"],
        }
agg["D_architecture"] = d

# ---- Part 4: released-weights Table 1 reproduction ----
agg["P4_table1_repro"] = rj(f"{R}/release_check/table1_repro.json")

print(json.dumps(agg, indent=1))
