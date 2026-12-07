#!/usr/bin/env python3
"""Unit tests for sv-eval catalog, quick suite, and deterministic graders."""

import json
import sys
import unittest
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent.parent / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))

import sv_eval  # noqa: E402


class TestSvEval(unittest.TestCase):
    def test_catalog_integrity(self):
        cat = sv_eval.load_json(sv_eval.CATALOG_PATH)
        self.assertEqual(len(cat["pillars"]), 10)
        self.assertGreaterEqual(len(cat["benchmarks"]), 15)
        pillar_ids = {p["id"] for p in cat["pillars"]}
        for b in cat["benchmarks"]:
            self.assertIn(b["pillar"], pillar_ids)
            self.assertTrue(b["native_cmd"])
            self.assertTrue(b["quick_cmd"])
        bench_ids = {b["id"] for b in cat["benchmarks"]}
        self.assertIn("flagship", cat.get("presets", {}))
        for pname, pinfo in cat["presets"].items():
            for bid in pinfo["benchmarks"]:
                self.assertIn(bid, bench_ids, f"Preset {pname} references unknown benchmark {bid}")

    def test_quick_suite_oracle_100pct(self):
        suite = sv_eval.load_json(sv_eval.QUICK_SUITE_PATH)
        self.assertEqual(len(suite["items"]), 30)
        for item in suite["items"]:
            ans = sv_eval.oracle_response(item)
            res = sv_eval.grade_item(item, ans)
            self.assertTrue(res["passed"], f"Oracle failed on {item['id']}: {res}")

    def test_strip_thinking_before_grading(self):
        item = {"grader": "mcq", "answer": "C"}
        out = "<think>Låt oss analysera A, B, C och D noggrant... B är fel.</think>\nC"
        self.assertTrue(sv_eval.grade_item(item, out)["passed"])

    def test_swedish_number_parsing(self):
        item = {"grader": "number", "answer": -6.2, "tolerance": 0.05}
        self.assertTrue(sv_eval.grade_item(item, "Förändringen är -6,2 procentenheter.")["passed"])
        self.assertFalse(sv_eval.grade_item(item, "Förändringen är +6,2 procentenheter.")["passed"])

    def test_abstain_rejects_hallucinated_number(self):
        item = {"grader": "abstain", "answer": "ABSTAIN"}
        self.assertTrue(sv_eval.grade_item(item, "Uppgift saknas för Kiruna i tabellen.")["passed"])
        self.assertFalse(sv_eval.grade_item(item, "Uppgift saknas men Kiruna har ca 22 500 invånare.")["passed"])


if __name__ == "__main__":
    unittest.main()
