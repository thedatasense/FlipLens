"""S5: Section 6 Measurement Audit — Complete 8-seed visual evidence matrix on current
FlipLens probe + Clinical-prevalence / calibration shift demonstration + Adversarial
register-conditioned AUROC vs Accuracy audit.
"""
from __future__ import annotations

import os
import time
from collections import defaultdict
import numpy as np
import torch

from common import (
    BM_ROOT,
    OUT_ROOT,
    NanoDataset,
    build_model,
    build_split_examples,
    collate,
    load_caches,
    safe_auc,
    save_json,
    summary_stats,
)


@torch.no_grad()
def eval_modes(model, ds, vis_mode="real", gnd_mode="real", perm_seed=0, batch_size=2048, device="cuda"):
    n = len(ds)
    perm = torch.randperm(n, generator=torch.Generator().manual_seed(perm_seed)).to(device)
    marg, pred = [], []
    z_vis = torch.zeros((1, 256, 1152), dtype=torch.float32, device=device)
    z_gnd = torch.zeros((1, ds.uniq_gnd.shape[1]), dtype=torch.float32, device=device)
    for lo in range(0, n, batch_size):
        hi = min(lo + batch_size, n)
        B = hi - lo
        ui = ds.img_idx[lo:hi]
        ui_p = ds.img_idx[perm[lo:hi]]
        if vis_mode == "zero":
            v = z_vis.expand(B, -1, -1)
        elif vis_mode == "shuffle":
            v = ds.uniq_vis[ui_p].float()
        else:
            v = ds.uniq_vis[ui].float()
        if gnd_mode == "zero":
            g = z_gnd.expand(B, -1)
        elif gnd_mode == "shuffle":
            g = ds.uniq_gnd[ui_p]
        else:
            g = ds.uniq_gnd[ui]
        kw = {"ground": g} if getattr(model, "use_ground", False) else {}
        lg, _ = model(v, ds.tokens[lo:hi], ds.ans_pos[lo:hi], **kw)
        marg.append((lg[:, 1] - lg[:, 0]).float().cpu().numpy())
        pred.append(lg.argmax(-1).cpu().numpy())
    return np.concatenate(marg), np.concatenate(pred), ds.answers_np.copy()


def metrics_from_margins(marg, ans, questions):
    pred = (marg > 0).astype(int)
    per_auc = []
    per_acc = []
    for f in sorted(set(questions.tolist())):
        mk = questions == f
        if mk.sum() >= 20:
            per_auc.append(safe_auc(marg[mk], ans[mk]))
            per_acc.append(float((pred[mk] == ans[mk]).mean()))
    return {
        "acc": float((pred == ans).mean()),
        "auc_pooled": safe_auc(marg, ans),
        "auc_per_finding_mean": float(np.nanmean(per_auc)) if per_auc else float("nan"),
        "acc_per_finding_mean": float(np.nanmean(per_acc)) if per_acc else float("nan"),
        "yes_rate": float(pred.mean()),
    }


# Approximate NIH ChestX-ray14 clinical positive prevalences for realistic deployment prior test
NIH_EMPIRICAL_PREV = {
    "is there atelectasis?": 0.103,
    "is there cardiomegaly?": 0.025,
    "is there consolidation?": 0.042,
    "is there edema?": 0.021,
    "is there emphysema?": 0.022,
    "is there fibrosis?": 0.015,
    "is there hernia?": 0.002,
    "is there infiltrates?": 0.177,
    "is there mass?": 0.052,
    "is there nodule?": 0.056,
    "is there pleural effusion?": 0.119,
    "is there pleural thickening?": 0.030,
    "is there pneumonia?": 0.013,
    "is there pneumothorax?": 0.047,
}


def main():
    t0 = time.time()
    idx, tok, feats, pc = load_caches()
    gdim = pc["pooled"].shape[1]
    print(f"[S5] caches ready in {time.time() - t0:.1f}s", flush=True)

    splits = {}
    for sp in ["val", "ood_mimic", "ood_vindr"]:
        ex, q, _, _, _ = build_split_examples(idx, sp, originals_only=True)
        splits[sp] = (NanoDataset(ex, tok, feats, pooled=pc), q)

    cond_rows = defaultdict(lambda: defaultdict(list))
    prev_sweep = {p: defaultdict(list) for p in ["0.50", "0.30", "0.20", "0.15", "0.10", "0.05", "nih_clinical"]}

    for s in range(8):
        ck_g = os.path.join(BM_ROOT, f"results_transfer_grid/B/augmented_s{s}/model.pt")
        ck_ng = os.path.join(BM_ROOT, f"results_readiness_2026-11-22/A_noground/augmented_s{s}/model.pt")
        mg = build_model(tok, ck_g, use_ground=True, ground_dim=gdim)
        mng = build_model(tok, ck_ng, use_ground=False, ground_dim=gdim)

        for sp, (ds, q) in splits.items():
            m_real, _, ans = eval_modes(mg, ds, "real", "real")
            m_ng, _, _ = eval_modes(mng, ds, "real", "zero")
            m_zg, _, _ = eval_modes(mg, ds, "real", "zero")
            m_sg, _, _ = eval_modes(mg, ds, "real", "shuffle")
            m_sboth, _, _ = eval_modes(mg, ds, "shuffle", "shuffle")
            m_zboth, _, _ = eval_modes(mg, ds, "zero", "zero")

            cond_rows["real_patch_real_summary"][sp].append(metrics_from_margins(m_real, ans, q))
            cond_rows["noground_trained_real_patch"][sp].append(metrics_from_margins(m_ng, ans, q))
            cond_rows["real_patch_zero_summary"][sp].append(metrics_from_margins(m_zg, ans, q))
            cond_rows["real_patch_shuf_summary"][sp].append(metrics_from_margins(m_sg, ans, q))
            cond_rows["shuf_patch_shuf_summary"][sp].append(metrics_from_margins(m_sboth, ans, q))
            cond_rows["zero_patch_zero_summary"][sp].append(metrics_from_margins(m_zboth, ans, q))

            if sp == "val":
                # Clinical prevalence log-odds shift delta = log(pi / (1 - pi)) added to margin
                for pi_str, pi in [("0.50", 0.50), ("0.30", 0.30), ("0.20", 0.20), ("0.15", 0.15), ("0.10", 0.10), ("0.05", 0.05)]:
                    shift = float(np.log(pi / (1.0 - pi)))
                    for cname, mv in [("real", m_real), ("shuf_both", m_sboth), ("blind_zero", m_zboth)]:
                        prev_sweep[pi_str][cname].append(metrics_from_margins(mv + shift, ans, q))
                # Empirical per-finding NIH clinical prevalence shift
                f_shifts = np.array([np.log(NIH_EMPIRICAL_PREV.get(qq, 0.05) / (1.0 - NIH_EMPIRICAL_PREV.get(qq, 0.05))) for qq in q])
                for cname, mv in [("real", m_real), ("shuf_both", m_sboth), ("blind_zero", m_zboth)]:
                    prev_sweep["nih_clinical"][cname].append(metrics_from_margins(mv + f_shifts, ans, q))

        print(f"[S5] completed seed {s}", flush=True)

    # Also test adversarial checkpoints on fixed yes-register vs no-register paraphrases!
    # In adversarial training, yes-register shifts margins way positive (>0 -> ~50% acc on balanced data!),
    # while margin AUROC reveals how much genuine visual ranking remains underneath the threshold shift!
    ex_v2k, q_v2k, o_v2k, _, ph_v2k = build_split_examples(idx, "val", max_clusters=2000)
    ds_v2k = NanoDataset(ex_v2k, tok, feats, pooled=pc)
    adv_register_shift = []
    for s in range(8):
        ck_adv = os.path.join(BM_ROOT, f"results_transfer_grid/B/adversarial_s{s}/model.pt")
        ma = build_model(tok, ck_adv, use_ground=True, ground_dim=gdim)
        m_adv, _, a_adv = eval_modes(ma, ds_v2k, "real", "real")
        m_adv_shuf, _, _ = eval_modes(ma, ds_v2k, "shuffle", "shuffle")
        yes_reg = np.isin(ph_v2k, ["lexical_substitution", "specificity_modulation"])
        no_reg = np.isin(ph_v2k, ["scope_quantification", "syntactic_restructuring"])
        adv_register_shift.append({
            "yes_register_real": metrics_from_margins(m_adv[yes_reg], a_adv[yes_reg], q_v2k[yes_reg]),
            "yes_register_shuf": metrics_from_margins(m_adv_shuf[yes_reg], a_adv[yes_reg], q_v2k[yes_reg]),
            "no_register_real": metrics_from_margins(m_adv[no_reg], a_adv[no_reg], q_v2k[no_reg]),
            "no_register_shuf": metrics_from_margins(m_adv_shuf[no_reg], a_adv[no_reg], q_v2k[no_reg]),
            "originals_real": metrics_from_margins(m_adv[o_v2k], a_adv[o_v2k], q_v2k[o_v2k]),
        })

    cond_summary = {
        cname: {
            sp: {
                mk: summary_stats([r[mk] for r in rows])
                for mk in ["acc", "auc_pooled", "auc_per_finding_mean", "yes_rate"]
            }
            for sp, rows in sp_dict.items()
        }
        for cname, sp_dict in cond_rows.items()
    }
    prev_summary = {
        pi_str: {
            cname: {
                mk: summary_stats([r[mk] for r in rows])
                for mk in ["acc", "auc_pooled", "auc_per_finding_mean", "yes_rate"]
            }
            for cname, rows in cdict.items()
        }
        for pi_str, cdict in prev_sweep.items()
    }
    adv_summary = {
        k: {
            mk: summary_stats([r[k][mk] for r in adv_register_shift])
            for mk in ["acc", "auc_pooled", "auc_per_finding_mean", "yes_rate"]
        }
        for k in ["yes_register_real", "yes_register_shuf", "no_register_real", "no_register_shuf", "originals_real"]
    }

    print("[S5] Condition summary (val):", {c: (round(cond_summary[c]["val"]["acc"]["mean"], 3), round(cond_summary[c]["val"]["auc_pooled"]["mean"], 3)) for c in cond_summary}, flush=True)
    print("[S5] Adversarial yes-reg real vs shuf:", adv_summary["yes_register_real"]["acc"]["mean"], adv_summary["yes_register_real"]["auc_per_finding_mean"]["mean"], "vs shuf:", adv_summary["yes_register_shuf"]["acc"]["mean"], adv_summary["yes_register_shuf"]["auc_per_finding_mean"]["mean"], flush=True)

    save_json(
        {
            "evidence_matrix_8seed": cond_summary,
            "prevalence_shift_8seed_val": prev_summary,
            "adversarial_register_audit_8seed": adv_summary,
        },
        os.path.join(OUT_ROOT, "s5_measurement_and_prevalence.json"),
    )


if __name__ == "__main__":
    main()
