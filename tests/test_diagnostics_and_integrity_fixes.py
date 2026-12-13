"""Regression tests for GUIDO integrity, diagnostic, and API hardening fixes.

Uses only stdlib + NumPy so it runs both under `python -m unittest` and `pytest`
without requiring optional ML or API runtime dependencies.
"""
from __future__ import annotations

import ast
import logging
import sys
import unittest
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.validation.diagnostics import diagnose_predictions


def _load_verify_cited_pmids():
    """Load verify_cited_pmids directly from groq_validator.py without requiring groq SDK."""
    src = (ROOT / "src" / "llm" / "groq_validator.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    ns: Dict[str, Any] = {
        "logger": logging.getLogger("test_groq_validator"),
        "Any": Any,
        "Dict": Dict,
        "List": List,
    }
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            getattr(t, "id", None) == "_PMID_LIST_KEYS" for t in node.targets
        ):
            exec(compile(ast.Module([node], type_ignores=[]), "groq_validator.py", "exec"), ns)
        if isinstance(node, ast.FunctionDef) and node.name == "verify_cited_pmids":
            exec(compile(ast.Module([node], type_ignores=[]), "groq_validator.py", "exec"), ns)
    return ns["verify_cited_pmids"]


class TestDiagnostics(unittest.TestCase):
    def test_detects_constant_collapse_and_underpowered_split(self):
        yt = [0, 0, 1, 1, 0, 0, 0, 0]
        yp = [0.247904] * 8
        ypr = [0] * 8
        diag = diagnose_predictions(yt, yp, ypr)
        self.assertEqual(diag["confusion_matrix"], {"tp": 0, "tn": 6, "fp": 0, "fn": 2})
        self.assertTrue(diag["constant_prediction_collapse"])
        self.assertTrue(diag["single_class_prediction"])
        self.assertTrue(diag["underpowered_events"])
        self.assertEqual(diag["unique_probs"], 1)
        self.assertGreaterEqual(len(diag["warnings"]), 2)

    def test_healthy_well_powered_predictions_have_no_warnings(self):
        rng = np.random.default_rng(7)
        yt = np.array([0] * 40 + [1] * 40)
        yp = np.clip(
            np.concatenate([rng.normal(0.2, 0.08, 40), rng.normal(0.8, 0.08, 40)]),
            0.0,
            1.0,
        )
        diag = diagnose_predictions(yt, yp)
        self.assertFalse(diag["constant_prediction_collapse"])
        self.assertFalse(diag["underpowered_events"])
        self.assertEqual(diag["warnings"], [])

    def test_non_finite_probabilities_are_flagged(self):
        yt = [0, 1] * 25
        yp = [0.2, 0.8] * 24 + [float("nan"), float("inf")]
        diag = diagnose_predictions(yt, yp)
        self.assertTrue(any("non-finite" in w for w in diag["warnings"]))

    def test_mismatched_lengths_raise_value_error(self):
        with self.assertRaises(ValueError):
            diagnose_predictions([0, 1], [0.5])


class TestPmidVerification(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.verify_cited_pmids = staticmethod(_load_verify_cited_pmids())

    def test_filters_hallucinated_pmids_and_normalizes_prefix(self):
        abstracts = [{"pmid": "11111111"}, {"pmid": "22222222"}]
        result = {
            "supporting_pmids": ["11111111", "PMID:22222222", "99999999"],
            "contradicting_pmids": ["88888888"],
        }
        out = self.verify_cited_pmids(result, abstracts)
        self.assertEqual(out["supporting_pmids"], ["11111111", "22222222"])
        self.assertEqual(out["contradicting_pmids"], [])
        self.assertEqual(out["verified_pmids"], ["11111111", "22222222"])
        self.assertEqual(out["unverified_pmids"], ["88888888", "99999999"])
        self.assertFalse(out["citation_verification_passed"])

    def test_passes_when_all_citations_are_grounded(self):
        abstracts = [{"pmid": "11111111"}]
        result = {"supporting_pmids": ["PMID:11111111"]}
        out = self.verify_cited_pmids(result, abstracts)
        self.assertTrue(out["citation_verification_passed"])
        self.assertEqual(out["unverified_pmids"], [])


class TestIntegrityGuards(unittest.TestCase):
    def test_retrain_cli_batch_norm_is_opt_in(self):
        src = (ROOT / "retrain_fixed.py").read_text(encoding="utf-8")
        self.assertNotIn("--no-batch-norm", src)
        self.assertIn('parser.add_argument("--batch-norm", action="store_true"', src)
        self.assertIn("normalize_batches=args.batch_norm", src)

    def test_fallback_audit_outputs_are_explicitly_tagged(self):
        for rel in ("src/api/app.py", "scripts/generate_predictions_and_audit.py"):
            src = (ROOT / rel).read_text(encoding="utf-8")
            self.assertIn('"source": "static_fallback"', src, msg=rel)
            self.assertIn('"llm_verified": False', src, msg=rel)
            self.assertIn('"fallback_reason"', src, msg=rel)

    def test_evaluations_endpoint_checks_traversal_and_lfs(self):
        src = (ROOT / "src" / "api" / "app.py").read_text(encoding="utf-8")
        self.assertIn("results_root not in project_dir.parents", src)
        self.assertIn("version https://git-lfs.github.com/spec/v1", src)
        self.assertIn("status_code=503", src)

    def test_retrain_supports_kaggle_gpu_and_env_dirs(self):
        src = (ROOT / "retrain_fixed.py").read_text(encoding="utf-8")
        self.assertIn("GUIDO_XENA_DIR", src)
        self.assertIn("GUIDO_MODELS_DIR", src)
        self.assertIn("GUIDO_RESULTS_DIR", src)
        self.assertIn('parser.add_argument("--device"', src)
        self.assertIn("def resolve_compute_device(", src)
        self.assertIn("len(np.unique(y_te)) < 2", src)


if __name__ == "__main__":
    unittest.main()
