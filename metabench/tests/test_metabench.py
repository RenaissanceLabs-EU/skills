import json
import os
import subprocess
import sys
import tempfile
import unittest

SKILL_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPT = os.path.join(SKILL_DIR, "scripts", "metabench.py")
SAMPLE_SUITE = os.path.join(SKILL_DIR, "suites", "swedish-and-math-and-code.yaml")


class TestMetabench(unittest.TestCase):
    def _run(self, *args):
        return subprocess.run([sys.executable, SCRIPT, *args], capture_output=True, text=True, check=True)

    def test_shorthand_dry_run_swedish_math_code(self):
        res = self._run("my-org/sv-model-7b", SAMPLE_SUITE, "--dry-run", "--format", "json")
        rec = json.loads(res.stdout)
        self.assertEqual(rec["artifact"], "my-org/sv-model-7b")
        self.assertEqual(rec["seed"], 42)
        self.assertTrue(rec["dry_run"])
        self.assertEqual(len(rec["results"]), 5)
        self.assertIn("my-org/sv-model-7b", rec["results"][0]["command"])

    def test_deterministic_execution_and_compare(self):
        with tempfile.TemporaryDirectory() as td:
            suite_p = os.path.join(td, "mini.yaml")
            with open(suite_p, "w", encoding="utf-8") as f:
                f.write("""name: Mini Deterministic Suite
version: 1.0
seed: 42

defaults:
  limit: 10

benchmarks:
  - id: sv-check
    capability: swedish
    weight: 2.0
    runner: python
    metric: acc
    command: python3 -c "import os; print('acc:', 0.85 if os.environ['METABENCH_ARTIFACT']=='v2' else 0.70)"
    metric_regex: "acc:\\s*([0-9.]+)"
    pass_threshold: 0.75

  - id: math-check
    capability: math
    weight: 1.0
    runner: python
    metric: score
    command: python3 -c "import json, os; print(json.dumps({'score': 0.90 if os.environ['METABENCH_ARTIFACT']=='v2' else 0.80}))"
    metric_json_path: score
    pass_threshold: 0.75
""")
            out_v1 = os.path.join(td, "v1.json")
            out_v2 = os.path.join(td, "v2.json")
            self._run("v1", suite_p, "--out", out_v1, "--run-dir", os.path.join(td, "r1"))
            self._run("v2", suite_p, "--out", out_v2, "--run-dir", os.path.join(td, "r2"))

            with open(out_v1, encoding="utf-8") as f:
                r1 = json.load(f)
            with open(out_v2, encoding="utf-8") as f:
                r2 = json.load(f)

            self.assertFalse(r1["all_thresholds_passed"])
            self.assertTrue(r2["all_thresholds_passed"])
            self.assertAlmostEqual(r1["aggregate_score"], (0.70 * 2 + 0.80) / 3, places=4)
            self.assertAlmostEqual(r2["aggregate_score"], (0.85 * 2 + 0.90) / 3, places=4)

            cmp_out = self._run("compare", out_v1, out_v2).stdout
            self.assertIn("+0.1500", cmp_out)
            self.assertIn("+0.1000", cmp_out)

    def test_list_suites(self):
        res = self._run("list-suites")
        self.assertIn("swedish-and-math-and-code.yaml", res.stdout)


if __name__ == "__main__":
    unittest.main()
