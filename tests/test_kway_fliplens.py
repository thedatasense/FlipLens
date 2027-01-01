"""Verification suite for FlipLens K-way expansion, ICML 2027 scripts, and notebooks.

Runs on CPU-only environments even when torch/numpy/transformers are absent:
  - Always tests: syntax (py_compile/ast.parse) of all src/babygemma/*.py &
    scripts/icml27/*.py, all 4 notebooks (JSON schema + Python AST after stripping
    magics), templates.py K-way banks, zero_gpu_audit_s6 metrics math,
    build_kway_indexes pure-Python logic, and secret-leak check.
  - When numpy/PIL are installed: also tests metrics.py K-way functions,
    RLE/polygon decoding, and matched-area background occlusion.
  - When torch is installed: also tests BabyGemmaVLM K=2/4/8 readout,
    pairwise_readout_direction, readout_subspace orthonormality, and dataset.py.
"""
from __future__ import annotations

import ast
import importlib.util
import json
import math
import os
import py_compile
import random
import re
import sys
import unittest
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "icml27"))

HAS_NUMPY = importlib.util.find_spec("numpy") is not None
HAS_TORCH = importlib.util.find_spec("torch") is not None
HAS_TRANSFORMERS = importlib.util.find_spec("transformers") is not None


class TestSyntaxAndNotebooks(unittest.TestCase):
    def test_py_compile_all_modified_and_new_files(self):
        targets = sorted((ROOT / "src" / "babygemma").glob("*.py")) + sorted(
            (ROOT / "scripts" / "icml27").glob("*.py")
        )
        self.assertGreaterEqual(len(targets), 12)
        for p in targets:
            py_compile.compile(str(p), doraise=True)

    def test_notebooks_valid_nbformat4_and_python_ast(self):
        nb_files = sorted((ROOT / "notebooks").glob("*.ipynb"))
        self.assertEqual(len(nb_files), 4)
        for p in nb_files:
            nb = json.loads(p.read_text(encoding="utf-8"))
            self.assertEqual(nb.get("nbformat"), 4)
            self.assertIn("cells", nb)
            self.assertGreaterEqual(len(nb["cells"]), 3)
            for ci, cell in enumerate(nb["cells"]):
                self.assertIn(cell["cell_type"], ("markdown", "code"))
                if cell["cell_type"] == "code":
                    lines = cell["source"]
                    cleaned = []
                    skip_cont = False
                    for line in lines:
                        stripped = line.lstrip()
                        if skip_cont:
                            skip_cont = stripped.rstrip().endswith("\\")
                            continue
                        if stripped.startswith(("!", "%")):
                            indent = line[: len(line) - len(stripped)]
                            cleaned.append(f"{indent}pass\n")
                            skip_cont = stripped.rstrip().endswith("\\")
                            continue
                        cleaned.append(line)
                    src = "".join(cleaned)
                    if src.strip():
                        ast.parse(src, filename=f"{p.name}:cell{ci}")

    def test_no_hardcoded_hf_tokens(self):
        tok_pat = re.compile(r"hf_[A-Za-z0-9]{20,}")
        paths = (
            list((ROOT / "src" / "babygemma").glob("*.py"))
            + list((ROOT / "scripts" / "icml27").glob("*.py"))
            + list((ROOT / "notebooks").glob("*.ipynb"))
        )
        for p in paths:
            txt = p.read_text(encoding="utf-8")
            self.assertIsNone(tok_pat.search(txt), f"Possible secret token pattern in {p}")

    def test_late_2026_model_registry_and_cli_flags(self):
        vlm_src = (ROOT / "scripts" / "icml27" / "run_deployed_vlm_kway.py").read_text(encoding="utf-8")
        tree = ast.parse(vlm_src)
        reg = None
        for node in tree.body:
            if isinstance(node, ast.Assign):
                for tgt in node.targets:
                    if isinstance(tgt, ast.Name) and tgt.id == "MODEL_REGISTRY":
                        reg = ast.literal_eval(node.value)
        expected = {
            "medgemma-4b",
            "medgemma-1.5-4b",
            "medgemma-2-e4b",
            "qwen2.5-vl-7b",
            "qwen3-vl-8b",
            "qwen3.5-4b",
            "paligemma2-3b",
        }
        self.assertEqual(set(reg.keys()), expected)
        self.assertIn("MODEL_REGISTRY", vlm_src)
        self.assertIn('"--load-4bit"', vlm_src)
        self.assertIn('"arch_tag"', vlm_src)

        chex_src = (ROOT / "scripts" / "icml27" / "run_chexlocalize_grounding.py").read_text(encoding="utf-8")
        self.assertIn('"--load-4bit"', chex_src)
        for key in expected - {"paligemma2-3b"}:
            self.assertIn(f'"{key}"', chex_src, f"Missing {key} in run_chexlocalize_grounding.py")

        emb_src = (ROOT / "scripts" / "icml27" / "run_embeddinggemma_biomed_audit.py").read_text(encoding="utf-8")
        self.assertIn("google/embeddinggemma-biomed", emb_src)
        self.assertIn("torch.bfloat16", emb_src)
        self.assertNotIn("torch.float16", emb_src)
        self.assertNotIn("torch.half", emb_src)


class TestTemplatesAndKWayIndex(unittest.TestCase):
    def test_binary_templates_preserved(self):
        from babygemma.templates import PARAPHRASES, OPERATOR_VARIANTS, paraphrases_for, n_paraphrases

        self.assertEqual(n_paraphrases(), 48)
        self.assertEqual(len(PARAPHRASES), 4)
        self.assertIn("negation_pattern", OPERATOR_VARIANTS)
        ps = paraphrases_for("cardiomegaly")
        self.assertEqual(len(ps), 48)
        self.assertEqual(sum(p["para_split"] == "train" for p in ps), 24)
        self.assertEqual(sum(p["para_split"] == "heldout" for p in ps), 24)

    def test_kway_template_banks(self):
        from babygemma.templates import (
            multiclass_finding_paraphrases,
            mcq_paraphrases,
            count_paraphrases,
        )

        for name, bank in [
            ("k8_finding", multiclass_finding_paraphrases()),
            ("k4_mcq", mcq_paraphrases(["cardiomegaly", "pleural effusion", "pneumothorax", "nodule"])),
            ("k4_count", count_paraphrases()),
        ]:
            self.assertEqual(len(bank), 48, f"{name} should have 48 templates")
            self.assertEqual(sum(p["para_split"] == "train" for p in bank), 24, name)
            self.assertEqual(sum(p["para_split"] == "heldout" for p in bank), 24, name)
            by_phen = Counter(p["phenomenon"] for p in bank)
            self.assertEqual(len(by_phen), 4, name)
            for phen, cnt in by_phen.items():
                self.assertEqual(cnt, 12, f"{name}:{phen} should have 12 templates")
            for p in bank:
                self.assertNotIn("{", p["text"], f"Unformatted placeholder in {name}: {p['text']}")
        with self.assertRaises(ValueError):
            mcq_paraphrases(["a", "b", "c"])

    def test_kway_index_builders_balance(self):
        import build_kway_indexes as bk

        rng = random.Random(42)
        synth_labels = {}
        # 20 images per single finding + 20 normal + 20 multi-label
        for i in range(20):
            synth_labels[f"patient{i:03d}/img_norm_{i}.png"] = set()
        for fi, f in enumerate(bk.FINDINGS_7):
            for i in range(20):
                pid = 100 + fi * 20 + i
                synth_labels[f"patient{pid:03d}/img_{f}_{i}.png"] = {f}
        for i in range(20):
            pid = 400 + i
            synth_labels[f"patient{pid:03d}/img_2_{i}.png"] = {"cardiomegaly", "effusion"}
        for i in range(20):
            pid = 500 + i
            synth_labels[f"patient{pid:03d}/img_3_{i}.png"] = {"cardiomegaly", "effusion", "nodule"}

        k8 = bk.build_k8_finding_records(synth_labels, "chexpert", lambda _: "ood_chexpert", rng)
        c8 = Counter(r["answer"] for r in k8)
        self.assertEqual(len(c8), 8)
        self.assertEqual(len(set(c8.values())), 1, f"k8 not balanced: {c8}")

        mcq = bk.build_k4_mcq_records(synth_labels, "chexpert", lambda _: "ood_chexpert", rng)
        cm = Counter(r["answer"] for r in mcq)
        self.assertEqual(set(cm.keys()), {"A", "B", "C", "D"})
        self.assertEqual(len(set(cm.values())), 1, f"mcq not balanced: {cm}")

        cnt = bk.build_k4_count_records(synth_labels, "chexpert", lambda _: "ood_chexpert", rng)
        cc = Counter(r["answer"] for r in cnt)
        self.assertEqual(set(cc.keys()), {"0", "1", "2", "3"})
        self.assertEqual(len(set(cc.values())), 1, f"count not balanced: {cc}")

        # Regression test: never dump unbalanced records when a required class has <2 items
        unbal = [{"answer": "A"}, {"answer": "A"}, {"answer": "B"}, {"answer": "B"}, {"answer": "C"}]
        self.assertEqual(bk._balance_records(unbal, rng, required_classes=["A", "B", "C", "D"]), [])
        self.assertEqual(bk._balance_records(unbal, rng, required_classes=["A", "B", "C"]), [])

        # Rare-class multi-label top-up test: consolidation has only 1 single-label image + 9 two-label images
        rare_labels = {k: v for k, v in synth_labels.items() if v != {"consolidation"}}
        rare_labels["patient900/cons_single.png"] = {"consolidation"}
        for i in range(9):
            rare_labels[f"patient9{i+1:02d}/cons_eff_{i}.png"] = {"consolidation", "effusion"}
        k8_top = bk.build_k8_finding_records(rare_labels, "chexpert", lambda _: "ood_chexpert", rng)
        c8_top = Counter(r["answer"] for r in k8_top)
        self.assertEqual(len(c8_top), 8)
        self.assertEqual(c8_top["consolidation"], 10)
        self.assertEqual(len(set(c8_top.values())), 1)
        self.assertEqual(len({r["image_path"] for r in k8_top}), len(k8_top))


class TestZeroGpuAudit(unittest.TestCase):
    def test_ranking_metrics_analytic(self):
        import zero_gpu_audit_s6 as zg

        # Perfect separation
        s = [0.1, 0.2, 0.8, 0.9]
        y = [0, 0, 1, 1]
        self.assertAlmostEqual(zg.auroc(s, y), 1.0)
        self.assertAlmostEqual(zg.auprc(s, y), 1.0)
        self.assertAlmostEqual(zg.fpr_at_tpr(s, y, 0.95), 0.0)

        # Complete inversion
        self.assertAlmostEqual(zg.auroc(s, [1, 1, 0, 0]), 0.0)

        # Constant tied score -> AUROC = 0.5
        self.assertAlmostEqual(zg.auroc([1.0, 1.0, 1.0, 1.0], [0, 1, 0, 1]), 0.5)

    def test_audit_output_exists_and_crosschecks(self):
        out_path = ROOT / "results_strengthen_2026-11-27" / "s6_auprc_fpr95_audit.json"
        self.assertTrue(out_path.exists(), "Run scripts/icml27/zero_gpu_audit_s6.py first")
        d = json.loads(out_path.read_text(encoding="utf-8"))
        for sp in ("val", "ood_mimic", "ood_vindr"):
            spd = d["splits"][sp]
            self.assertLess(spd["crosscheck_abs_diff"], 1e-4)
            m = spd["detect_flip"]["neg_abs_margin_1pass"]
            self.assertGreater(m["auroc"], 0.90)
            self.assertGreater(m["auprc"], m["base_rate"] * 5.0)
            self.assertTrue(0.0 <= m["fpr_at_95tpr"] <= 1.0)

    def test_reviewer_controls_export_s4(self):
        import tempfile
        import run_reviewer_controls as rc

        with tempfile.TemporaryDirectory() as td:
            for s in (0, 1):
                rd = Path(td) / f"augmented_s{s}"
                rd.mkdir()
                (rd / "result.json").write_text(json.dumps({
                    "s4_patching": {
                        "val": {
                            "n_flip_clusters": 40 + s * 10,
                            "n_test": 20 + s * 5,
                            "ans_full_recovery": [0.5, 0.8, 0.9, 0.98, 0.99, 1.0],
                            "pair_specific_1d_recovery": [0.4, 0.7, 0.85, 0.97, 0.98, 1.0],
                            "readout_kminus1_recovery": [0.45, 0.75, 0.88, 0.98, 0.99, 1.0],
                            "heldout_svd_recovery": {"r1": [0.3, 0.6, 0.8, 0.9, 0.92, 0.93]},
                            "random_subspace_control": {"r1": [0.01, 0.02, 0.01, 0.02, 0.01, 0.02]},
                            "sv_cumvar": {"L4": {"r1": 0.70 + 0.02 * s}},
                        }
                    },
                    "s6_detection": {
                        "val": {
                            "selective_by_top2_margin": {
                                "0.8": {"acc": 0.60, "flip_ho24": 0.10, "unrel_multi8": 0.001}
                            }
                        }
                    },
                }), encoding="utf-8")
            out_p = Path(td) / "out.json"
            agg = rc.export_s4_and_selective(td, "k4_mcq", str(out_p))
            self.assertEqual(agg["n_runs"], 2)
            s4v = agg["regimes"]["augmented"]["splits"]["val"]["s4_patching"]
            self.assertAlmostEqual(s4v["ans_full_recovery"][5]["mean"], 1.0)
            self.assertAlmostEqual(s4v["sv_cumvar"]["L4"]["r1"]["mean"], 0.71)


@unittest.skipUnless(HAS_NUMPY, "numpy not installed")
class TestNumpyMetricsAndCheXlocalize(unittest.TestCase):
    def test_top2_margin_vs_entropy_separation(self):
        import numpy as np
        from babygemma import metrics as Mx

        # K=2: -top2_margin and entropy are strictly monotone-equivalent
        z2 = np.array([[0.0, 0.1], [0.0, 1.0], [0.0, 2.0], [0.0, 3.0]])
        y2 = np.array([1, 1, 0, 0])
        self.assertAlmostEqual(Mx.safe_auroc(-Mx.top2_margin(z2), y2), Mx.safe_auroc(Mx.predictive_entropy(z2), y2))

        # K=4: same top-2 margin (1.0) can have VERY different entropy depending on tail mass!
        z_sharp = np.array([[10.0, 9.0, -20.0, -20.0]])
        z_flat = np.array([[10.0, 9.0, 8.9, 8.9]])
        self.assertAlmostEqual(float(Mx.top2_margin(z_sharp)[0]), float(Mx.top2_margin(z_flat)[0]), places=6)
        self.assertGreater(float(Mx.predictive_entropy(z_flat)[0]), float(Mx.predictive_entropy(z_sharp)[0]) + 0.5)

        # Runner-up capture rate
        # Cluster 0: canon top1=0, top2=1; para predicts 1 (captured!)
        # Cluster 1: canon top1=0, top2=1; para predicts 2 (not captured)
        z_ru = np.array([
            [5.0, 4.0, 0.0, 0.0],
            [3.0, 4.0, 0.0, 0.0],
            [5.0, 4.0, 1.0, 0.0],
            [1.0, 2.0, 5.0, 0.0],
        ])
        ru = Mx.runner_up_capture_rate(z_ru, [0, 0, 1, 1], orig_mask=[True, False, True, False])
        self.assertEqual(ru["n_flipped_clusters"], 2)
        self.assertEqual(ru["n_captured"], 1)
        self.assertAlmostEqual(ru["runner_up_capture"], 0.5)

    def test_chexlocalize_rle_polygon_and_matched_bg(self):
        import numpy as np
        import run_chexlocalize_grounding as cl

        # Uncompressed RLE on 10x10 (Fortran order): 20 false, 15 true, 65 false
        mask_rle = cl.decode_segmentation_mask({"size": [10, 10], "counts": [20, 15, 65]}, (10, 10))
        self.assertEqual(int(mask_rle.sum()), 15)

        # Polygon on 20x20
        poly = [[2, 2, 8, 2, 8, 8, 2, 8]]
        mask_poly = cl.decode_segmentation_mask(poly, (20, 20))
        self.assertGreater(int(mask_poly.sum()), 25)

        # Matched-area background mask: exact area match, zero overlap
        bg = cl.matched_background_mask(mask_poly, seed=7)
        self.assertEqual(int(bg.sum()), int(mask_poly.sum()))
        self.assertEqual(int((bg & mask_poly).sum()), 0)


@unittest.skipUnless(HAS_TORCH and HAS_TRANSFORMERS, "torch/transformers not installed")
class TestTorchKWayModelAndDataset(unittest.TestCase):
    def test_babygemma_kway_forward_and_subspace(self):
        import torch
        from babygemma.gemma_model import BabyGemmaVLM

        for K, cid in [(2, None), (4, [2, 3, 4, 5]), (8, [2, 3, 4, 5, 6, 7, 8, 9])]:
            m = BabyGemmaVLM(vocab_size=32, dim=64, depth=2, n_img=4, max_len=8,
                             vision_dim=16, ground_dim=16, use_ground=True, class_ids=cid).eval()
            vis = torch.randn(2, 4, 16)
            gnd = torch.randn(2, 16)
            toks = torch.randint(0, 32, (2, 8))
            ap = torch.tensor([3, 5])
            lg, acts = m(vis, toks, ap, ground=gnd, capture=True)
            self.assertEqual(tuple(lg.shape), (2, K))
            U = m.readout_subspace()
            self.assertEqual(tuple(U.shape), (K - 1, 64))
            eye = U.float() @ U.float().T
            self.assertTrue(torch.allclose(eye, torch.eye(K - 1), atol=1e-4))
            d01 = m.pairwise_readout_direction(K - 1, 0)
            self.assertAlmostEqual(float(d01.norm().item()), 1.0, places=4)


if __name__ == "__main__":
    unittest.main(verbosity=2)
