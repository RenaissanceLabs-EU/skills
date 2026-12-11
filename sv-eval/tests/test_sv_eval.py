#!/usr/bin/env python3
"""Unit tests for sv-eval catalog, quick suite, and deterministic graders."""

import json
import subprocess
import tempfile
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
            self.assertTrue(b["native_cmd"] or b.get("requires_command_config"))
            self.assertTrue(b["quick_cmd"] or b.get("requires_command_config"))
        bench_ids = {b["id"] for b in cat["benchmarks"]}
        self.assertIn("flagship", cat.get("presets", {}))
        for pname, pinfo in cat["presets"].items():
            for bid in pinfo["benchmarks"]:
                self.assertIn(bid, bench_ids, f"Preset {pname} references unknown benchmark {bid}")

    def run_plan(self, *args, execute=False, commands=None):
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp) / "plan.json"
            cmd = [sys.executable, str(SCRIPTS_DIR / "sv_eval.py"), "run", "--model", "model with spaces;literal", "--out", str(out), *args]
            if commands is not None:
                config = Path(temp) / "commands.json"
                config.write_text(json.dumps(commands))
                cmd += ["--commands", str(config)]
            if execute:
                cmd.append("--execute")
            result = subprocess.run(cmd, capture_output=True, text=True)
            return result, json.loads(out.read_text()) if out.exists() else None

    def test_default_is_four_part_baseline(self):
        result, plan = self.run_plan()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual([p["id"] for p in plan], ["tiny-language-structure", "tiny-language-flow", "euroeval-sv", "astrideval"])
        self.assertTrue(all(p["mode"] == "quick" for p in plan))
        euro = next(p for p in plan if p["id"] == "euroeval-sv")
        self.assertEqual([euro["argv"][i+1] for i,v in enumerate(euro["argv"]) if v == "--dataset"], ["swedish-facts", "suc3", "scala-sv", "multi-wiki-qa-sv"])
        self.assertNotIn("--language", euro["argv"])
        self.assertEqual(next(p for p in plan if p["id"] == "astrideval")["status"], "NEEDS_CONFIG")

    def test_explicit_full_removes_proxy_subset(self):
        result, plan = self.run_plan("--mode", "full")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual([p["id"] for p in plan], ["euroeval-sv", "astrideval", "sv-open-data-eval"])
        euro = plan[0]["argv"]
        self.assertIn("--evaluate-test-split", euro)
        self.assertNotIn("--dataset", euro)

    def test_preflight_starts_nothing_when_one_component_missing(self):
        with tempfile.TemporaryDirectory() as temp:
            marker = Path(temp) / "started"
            commands = {"tiny-language-structure": [sys.executable, "-c", "from pathlib import Path; Path(__import__('sys').argv[1]).touch()", str(marker)]}
            result, plan = self.run_plan(execute=True, commands=commands)
            self.assertNotEqual(result.returncode, 0)
            self.assertFalse(marker.exists())

    def test_execution_preserves_model_literal_and_stops_on_failure(self):
        commands = {
            "tiny-language-structure": [sys.executable, "-c", "import sys; assert sys.argv[1] == 'model with spaces;literal'", "{model}"],
            "tiny-language-flow": [sys.executable, "-c", "raise SystemExit(7)"],
            "euroeval-sv": [sys.executable, "-c", "raise SystemExit(99)"],
            "astrideval": [sys.executable, "-c", "raise SystemExit(99)"]}
        result, plan = self.run_plan(execute=True, commands=commands)
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(plan[0]["status"], "COMPLETED")
        self.assertEqual(plan[1]["returncode"], 7)
        self.assertNotIn("returncode", plan[2])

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
