"""Generate jobs.json for the readiness audit, in block order A, B, C, D, then evals."""
import json, os

R = "/home/bsada1/babymedgemma/results_readiness_2026-11-22"
D = os.path.join(R, "drivers")
PY = "python"
TRAIN = "/home/bsada1/babymedgemma/scripts/train/train.py"
GRID = "/home/bsada1/babymedgemma/results_transfer_grid/B"
HELD = "/home/bsada1/babymedgemma/results_transfer_heldout/B"

jobs = []

def J(name, cmd, out, env=None):
    jobs.append({"name": name, "cmd": cmd, "out": out, "env": env or {}})

# ---- Calibration: do the inferred B configs reproduce the existing seed-0 files? ----
out = f"{R}/calibration/heldout_augmented_s0"
J("CAL:heldout_augmented_s0",
  [PY, TRAIN, "--regime", "augmented", "--seed", "0", "--steps", "12000",
   "--lr", "5e-4", "--grounding-token", "--out", out],
  out, {"NANO_PARA_HELDOUT": "1"})
out = f"{R}/calibration/patch_augmented_s0"
J("CAL:patch_augmented_s0",
  [PY, f"{D}/patch_e.py", "--regime", "augmented", "--seed", "0",
   "--steps", "12000", "--max-clusters", "60", "--out", out], out)

# ---- Block A: 8 ungrounded trainings (the "no pooled image summary" variant)
#      + 8 grounded trainings at the pinned commit (the "correct summary" variant;
#      the grid checkpoints predate the pinned commit, so these also reproduce
#      Table 2's augmented row) ----
for s in range(8):
    out = f"{R}/A_noground/augmented_s{s}"
    J(f"A:noground_s{s}",
      [PY, TRAIN, "--regime", "augmented", "--seed", str(s), "--steps", "12000",
       "--lr", "5e-4", "--out", out], out)
for s in range(8):
    out = f"{R}/A_grounded/augmented_s{s}"
    J(f"A:grounded_s{s}",
      [PY, TRAIN, "--regime", "augmented", "--seed", str(s), "--steps", "12000",
       "--lr", "5e-4", "--grounding-token", "--out", out], out)

# ---- Block B1: held-out phrasing, missing seeds (s6 aug runs separately) ----
for regime in ["canonical", "adversarial"]:
    for s in [6, 7]:
        out = f"{R}/B_heldout/{regime}_s{s}"
        J(f"B1:heldout_{regime}_s{s}",
          [PY, TRAIN, "--regime", regime, "--seed", str(s), "--steps", "12000",
           "--lr", "5e-4", "--grounding-token", "--out", out],
          out, {"NANO_PARA_HELDOUT": "1"})
out = f"{R}/B_heldout/augmented_s7"
J("B1:heldout_augmented_s7",
  [PY, TRAIN, "--regime", "augmented", "--seed", "7", "--steps", "12000",
   "--lr", "5e-4", "--grounding-token", "--out", out],
  out, {"NANO_PARA_HELDOUT": "1"})

# ---- Block B2: rank-1 transplant, seeds 3-7 (existing: 0-2) ----
for regime in ["augmented", "adversarial"]:
    for s in range(3, 8):
        out = f"{R}/B_patch/{regime}_s{s}"
        J(f"B2:patch_{regime}_s{s}",
          [PY, f"{D}/patch_e.py", "--regime", regime, "--seed", str(s),
           "--steps", "12000", "--max-clusters", "60", "--out", out], out)

# ---- Block C: coverage dose-response, GLOBAL nested template subset of the
#      24-template train half (train_dose.py; the committed NANO_PARA_SAMPLE
#      samples per question and does not restrict coverage) ----
for k in [1, 2, 4, 8, 16]:
    for s in range(4):
        out = f"{R}/C_dose/k{k}_s{s}"
        J(f"C:k{k}_s{s}",
          [PY, f"{D}/train_dose.py", "--k", str(k), "--seed", str(s),
           "--steps", "12000", "--lr", "5e-4", "--out", out], out)
# k=24 reuses results_transfer_heldout augmented s0-s3; k=48 reuses the grid s0-s3.

# ---- Block D: architecture control, 3 variants x 3 regimes x 4 seeds ----
VARIANTS = {
    "shallow_d3w544": ["--depth", "3", "--dim", "544"],
    "deep_d12w272": ["--depth", "12", "--dim", "272"],
    "nope_d6w384": ["--depth", "6", "--dim", "384", "--nope"],
}
for vname, vargs in VARIANTS.items():
    for regime in ["augmented", "canonical", "adversarial"]:
        for s in range(4):
            out = f"{R}/D_arch/{vname}/{regime}_s{s}"
            J(f"D:{vname}_{regime}_s{s}",
              [PY, f"{D}/train_variant.py", "--regime", regime, "--seed", str(s),
               "--steps", "12000", "--lr", "5e-4", "--grounding-token",
               *vargs, "--out", out], out)

# ---- Part 4: Table 1 reproduction from the RELEASED weights ----
HF_CKPT = ("/tmp/claude-1012/-home-bsada1-medical-vlm-robustness/"
           "c4d63c4a-5d98-416a-8f8b-9d7de0373628/scratchpad/hf_fliplens/model.safetensors")
out = f"{R}/release_check"
J("P4:table1_repro_released_weights",
  [PY, f"{D}/eval_ckpt.py", "--ckpt", HF_CKPT, "--out", f"{out}/table1_repro.json",
   "--splits", "val", "ood_mimic", "ood_vindr", "--originals-only"], out)

# ---- Block A evals: grid augmented ckpts real vs shuffled ground; noground ckpts ----
for s in range(8):
    ck = f"{GRID}/augmented_s{s}/model.pt"
    for mode in ["real", "shuffle"]:
        out = f"{R}/A_eval/grounded_{mode}_s{s}"
        J(f"Aeval:grounded_{mode}_s{s}",
          [PY, f"{D}/eval_ckpt.py", "--ckpt", ck, "--out", f"{out}/eval.json",
           "--splits", "val", "ood_mimic", "ood_vindr", "--originals-only",
           "--ground-mode", mode], out)
    ckn = f"{R}/A_noground/augmented_s{s}/model.pt"
    out = f"{R}/A_eval/noground_s{s}"
    J(f"Aeval:noground_s{s}",
      [PY, f"{D}/eval_ckpt.py", "--ckpt", ckn, "--out", f"{out}/eval.json",
       "--splits", "val", "ood_mimic", "ood_vindr", "--originals-only",
       "--no-ground"], out)
    ckg = f"{R}/A_grounded/augmented_s{s}/model.pt"
    for mode in ["real", "shuffle"]:
        out = f"{R}/A_eval/pinned_grounded_{mode}_s{s}"
        J(f"Aeval:pinned_grounded_{mode}_s{s}",
          [PY, f"{D}/eval_ckpt.py", "--ckpt", ckg, "--out", f"{out}/eval.json",
           "--splits", "val", "ood_mimic", "ood_vindr", "--originals-only",
           "--ground-mode", mode], out)

# ---- Block C evals: flip on all phrasings + held-out half, 2000-cluster val ----
def c_eval(name, ck, out):
    J(name, [PY, f"{D}/eval_ckpt.py", "--ckpt", ck, "--out", f"{out}/eval.json",
             "--splits", "val", "--max-clusters", "2000", "--skip-textonly"], out)

for k in [1, 2, 4, 8, 16]:
    for s in range(4):
        c_eval(f"Ceval:k{k}_s{s}", f"{R}/C_dose/k{k}_s{s}/model.pt",
               f"{R}/C_eval/k{k}_s{s}")
for s in range(4):
    c_eval(f"Ceval:k24_s{s}", f"{HELD}/augmented_s{s}/model.pt", f"{R}/C_eval/k24_s{s}")
    c_eval(f"Ceval:k48_s{s}", f"{GRID}/augmented_s{s}/model.pt", f"{R}/C_eval/k48_s{s}")

# evals depend on training outputs -> run as a second scheduler pass
train_jobs = [j for j in jobs if j["name"].split(":")[0] in ("CAL", "A", "B1", "B2", "C", "D")]
eval_jobs = [j for j in jobs if j not in train_jobs]
json.dump(train_jobs, open(f"{D}/jobs_train.json", "w"), indent=1)
json.dump(eval_jobs, open(f"{D}/jobs_eval.json", "w"), indent=1)
print("training jobs:", len(train_jobs), "| eval jobs:", len(eval_jobs))
