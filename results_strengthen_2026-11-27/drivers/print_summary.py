"""Clean summary printer for all completed FlipLens strengthening suites."""
from __future__ import annotations

import json
import os

R = "/home/bsada1/babymedgemma/results_strengthen_2026-11-27"


def main():
    s1 = json.load(open(f"{R}/s1_ood_transfer_grid.json"))
    print("=== S1: TABLE 1 8-SEED AUGMENTED TRANSFER ===")
    for sp in ["val_full_orig", "ood_mimic", "ood_vindr_full_orig"]:
        a = s1["aggregate"]["augmented"][sp]
        print(
            f"  {sp:20s}: acc={a['acc']['mean']:.4f}+/-{a['acc']['std']:.4f} "
            f"[{a['acc']['ci95'][0]:.4f},{a['acc']['ci95'][1]:.4f}] | "
            f"auc={a['auc_pooled']['mean']:.4f}+/-{a['auc_pooled']['std']:.4f} "
            f"[{a['auc_pooled']['ci95'][0]:.4f},{a['auc_pooled']['ci95'][1]:.4f}] | "
            f"pf_auc={a['auc_per_finding_mean']['mean']:.4f} | txt0={a['text_only_acc']['mean']:.4f}"
        )
    vd_ex = s1["aggregate"]["augmented"]["ood_vindr_full_orig"]
    print(
        f"  vindr ex-PT (8-seed): acc={vd_ex['acc_ex_pt']['mean']:.4f} "
        f"auc_pooled={vd_ex['auc_pooled_ex_pt']['mean']:.4f} "
        f"pf_auc={vd_ex['auc_per_finding_ex_pt']['mean']:.4f}"
    )

    print("\n=== S1: CROSS-HOSPITAL REGIME FLIP & ACCURACY (8 SEEDS, ALL 49 PHRASINGS) ===")
    for reg in ["augmented", "canonical", "adversarial"]:
        for sp in ["val_2k", "ood_mimic", "ood_vindr_2k"]:
            a = s1["aggregate"][reg][sp]
            print(
                f"  {reg:11s} {sp:12s}: c_flip={a['cluster_flip_all49']['mean']*100:5.1f}+/-{a['cluster_flip_all49']['std']*100:4.1f}% "
                f"| pw_flip={a['pairwise_flip_all49']['mean']*100:5.1f}% "
                f"| acc_all={a['acc_all_phrasings']['mean']*100:5.1f}% "
                f"| disp={a['dispersion_ratio']['mean']:.3f}+/-{a['dispersion_ratio']['std']:.3f} "
                f"| txt0={a['text_only_acc']['mean']*100:5.1f}%"
            )
    print("  MWU tests S1:", {sp: s1["mwu_tests"][sp]["cluster_flip_all49"] for sp in ["val_2k", "ood_mimic", "ood_vindr_2k"]})

    s2 = json.load(open(f"{R}/s2_ood_transfer_heldout.json"))
    print("\n=== S2: DOUBLE OOD (UNSEEN PHRASINGS x UNSEEN HOSPITALS, 8 SEEDS) ===")
    for reg in ["augmented", "canonical", "adversarial"]:
        for sp in ["val", "ood_mimic", "ood_vindr"]:
            a = s2["aggregate"][reg][sp]["seeds8"]
            print(
                f"  {reg:11s} {sp:10s}: unseen_cflip={a['cluster_flip_heldout25']['mean']*100:5.1f}+/-{a['cluster_flip_heldout25']['std']*100:4.1f}% "
                f"[{a['cluster_flip_heldout25']['ci95'][0]*100:4.1f},{a['cluster_flip_heldout25']['ci95'][1]*100:4.1f}] "
                f"| pw={a['pairwise_flip_heldout25']['mean']*100:5.1f}% | acc_ho={a['acc_heldout25']['mean']*100:5.1f}%"
            )
    print("  MWU tests S2 (8-seed):", s2["mwu_tests_8seed"])

    s5 = json.load(open(f"{R}/s5_measurement_and_prevalence.json"))
    print("\n=== S5: EVIDENCE MATRIX & PREVALENCE SHIFT (8 SEEDS) ===")
    for k, v in s5["evidence_matrix_8seed"].items():
        print(
            f"  {k:28s}: val={v['val']['acc']['mean']:.3f}/{v['val']['auc_pooled']['mean']:.3f} "
            f"| mimic={v['ood_mimic']['acc']['mean']:.3f}/{v['ood_mimic']['auc_pooled']['mean']:.3f} "
            f"| vindr={v['ood_vindr']['acc']['mean']:.3f}/{v['ood_vindr']['auc_pooled']['mean']:.3f}"
        )
    for pi, v in s5["prevalence_shift_8seed_val"].items():
        print(
            f"  prev pi={pi:12s}: real acc={v['real']['acc']['mean']:.3f} (pf_auc={v['real']['auc_per_finding_mean']['mean']:.3f}, pool_auc={v['real']['auc_pooled']['mean']:.3f}) "
            f"| shuf acc={v['shuf_both']['acc']['mean']:.3f} (pf_auc={v['shuf_both']['auc_per_finding_mean']['mean']:.3f}) "
            f"| blind acc={v['blind_zero']['acc']['mean']:.3f}"
        )
    for k, v in s5["adversarial_register_audit_8seed"].items():
        print(f"  adv {k:20s}: acc={v['acc']['mean']:.3f} pf_auc={v['auc_per_finding_mean']['mean']:.3f} pool_auc={v['auc_pooled']['mean']:.3f} yes={v['yes_rate']['mean']:.3f}")

    s6 = json.load(open(f"{R}/s6_detection_8seed_and_gating.json"))
    print("\n=== S6: DETECTION 8-SEED AUGMENTED ===")
    for sp in ["val", "ood_mimic", "ood_vindr"]:
        a = s6["aggregate"]["augmented"][sp]["aurocs"]
        br = s6["aggregate"]["augmented"][sp]["base_rates"]
        print(
            f"  [{sp}] base_rates: flip49={br['flip_all49']['mean']*100:.1f}%, flipHO25={br['flip_heldout25']['mean']*100:.1f}%, "
            f"unrel_rand1={br['unrel_rand1']['mean']*100:.1f}%, unrel_opp1={br['unrel_opp1']['mean']*100:.1f}%, unrel_multi8={br['unrel_multi8']['mean']*100:.1f}%"
        )
        for tk in ["flip_all49", "flip_heldout25", "unrel_rand1", "unrel_opp1", "unrel_multi8"]:
            keys = [
                "abs_margin",
                "pred_entropy",
                "hidden_probe",
                "para_sd_all49",
                "para_sd_over_margin_all49",
                "seen_vote_disagree_k5",
                "seen_margin_sd_k5",
                "seen_norm_sd_k5",
                "seen_vote_disagree_k25",
                "image_ablate",
                "image_swap_rand",
                "image_swap_opp",
            ]
            row = {k: f"{a[tk][k]['mean']:.3f}+/-{a[tk][k]['std']:.3f}" for k in keys if k in a[tk]}
            print(f"    {tk:15s}: {row}")

    print("\n=== S6: REGIME CONTRAST ON FLIP DETECTION & SELECTIVE GATE (VAL) ===")
    for reg in ["augmented", "canonical", "adversarial"]:
        a = s6["aggregate"][reg]["val"]
        print(
            f"  {reg:11s}: |m| flip49 AUROC={a['aurocs']['flip_all49']['abs_margin']['mean']:.3f}+/-{a['aurocs']['flip_all49']['abs_margin']['std']:.3f} "
            f"| |m| unrel_opp1 AUROC={a['aurocs']['unrel_opp1']['abs_margin']['mean']:.3f} "
            f"| swap_opp unrel_opp1 AUROC={a['aurocs']['unrel_opp1']['image_swap_opp']['mean']:.3f} "
            f"| unrel_multi8 base={a['base_rates']['unrel_multi8']['mean']*100:.1f}%"
        )
        for cov in ["1.0", "0.8", "0.6", "0.4", "0.2"]:
            sc = a["selective_prediction_by_abs_margin"][cov]
            print(
                f"    cov={cov}: acc={sc['acc']['mean']*100:5.1f}% flip49={sc['flip_all49']['mean']*100:5.1f}% "
                f"unrel_opp1={sc['unrel_opp1']['mean']*100:5.1f}% unrel_m8={sc['unrel_multi8']['mean']*100:5.1f}%"
            )

    if os.path.exists(f"{R}/s3_nope_position_and_dose.json"):
        s3 = json.load(open(f"{R}/s3_nope_position_and_dose.json"))
        print("\n=== S3: DOSE RESPONSE, ARCH & CAUSAL POSITION SHIFT ===")
        for k, v in s3["causal_position_shift"].items():
            print(
                f"  pos {k:16s}: any_0..6={v['any_flip_across_shifts_0_to_6']['mean']*100:5.1f}% "
                + " ".join(f"dp{dp}={v['by_shift'][f'dp_{dp}']['flip_vs_dp0']['mean']*100:4.1f}%" for dp in [1, 2, 3, 4, 6])
            )
        for k, v in s3["dose_response"].items():
            sv = v["summary"]["val_2k"]
            sm = v["summary"]["ood_mimic"]
            sd = v["summary"]["ood_vindr_2k"]
            phens = {ph[:4]: f"{sv['per_phenomenon_heldout'][ph]['mean']*100:.1f}%" for ph in sv["per_phenomenon_heldout"]}
            print(
                f"  dose {k:14s}: val_ho={sv['cluster_flip_heldout25']['mean']*100:5.1f}+/-{sv['cluster_flip_heldout25']['std']*100:4.1f}% "
                f"| mimic_ho={sm['cluster_flip_heldout25']['mean']*100:5.1f}% | vindr_ho={sd['cluster_flip_heldout25']['mean']*100:5.1f}% "
                f"| acc={sv['acc_orig']['mean']*100:5.1f}% | phen_ho={phens}"
            )


if __name__ == "__main__":
    main()
