import json
import os
import stat
import subprocess
import sys
import tempfile
import unittest

SKILL_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPT = os.path.join(SKILL_DIR, "scripts", "metabench.py")
SUITE_SV = os.path.join(SKILL_DIR, "suites", "swedish-and-math-and-code.json")


def _write_exe(path, body):
    with open(path, "w", encoding="utf-8") as f:
        f.write(body)
    os.chmod(path, os.stat(path).st_mode | stat.S_IEXEC)


class TestMetabench(unittest.TestCase):
    def _run(self, *args, env=None, check=True):
        return subprocess.run([sys.executable, SCRIPT, *args], capture_output=True, text=True, env=env, check=check)

    def test_dry_run_bundled_suite(self):
        res = self._run("Qwen/Qwen2.5-7B-Instruct", SUITE_SV, "--dry-run", "--format", "json")
        data = json.loads(res.stdout)
        self.assertEqual(data["model"], "Qwen/Qwen2.5-7B-Instruct")
        self.assertEqual(len(data["plan"]), 3)
        self.assertEqual(data["plan"][0]["command"][:4], ["euroeval", "--model", "Qwen/Qwen2.5-7B-Instruct", "--language"])
        self.assertIn("pretrained=Qwen/Qwen2.5-7B-Instruct", data["plan"][1]["command"])
        self.assertIn("--confirm_run_unsafe_code", data["plan"][2]["command"])

    def test_real_execution_reads_native_lm_eval_and_euroeval_files_and_compares(self):
        with tempfile.TemporaryDirectory() as td:
            bin_dir = os.path.join(td, "bin")
            os.makedirs(bin_dir)

            # Stub lm_eval that writes real lm-eval results_*.json structure
            _write_exe(os.path.join(bin_dir, "lm_eval"), """#!/usr/bin/env python3
import json, os, sys
if "--version" in sys.argv:
    print("0.4.7")
    sys.exit(0)
out_idx = sys.argv.index("--output_path") + 1
task = sys.argv[sys.argv.index("--tasks") + 1]
model_arg = sys.argv[sys.argv.index("--model_args") + 1]
is_v2 = "v2" in model_arg
os.makedirs(sys.argv[out_idx], exist_ok=True)
payload = {
    "lm_eval_version": "0.4.7",
    "results": {
        task: {
            "exact_match,strict-match": 0.82 if is_v2 else 0.71,
            "exact_match_stderr,strict-match": 0.012
        }
    }
}
with open(os.path.join(sys.argv[out_idx], "results_2026-12-04.json"), "w") as f:
    json.dump(payload, f)
""")

            # Stub euroeval that writes real euroeval_benchmark_results.jsonl in cwd
            _write_exe(os.path.join(bin_dir, "euroeval"), """#!/usr/bin/env python3
import json, sys
if "--version" in sys.argv:
    print("12.3.0")
    sys.exit(0)
model = sys.argv[sys.argv.index("--model") + 1]
is_v2 = "v2" in model
rows = [
    {"dataset": "suc3", "dataset_languages": ["sv"], "euroeval_version": "12.3.0", "results": {"total": {"micro_f1": 86.5 if is_v2 else 81.0, "micro_f1_se": 0.9}}},
    {"dataset": "swerec", "dataset_languages": ["sv"], "euroeval_version": "12.3.0", "results": {"total": {"mcc": 79.2 if is_v2 else 74.0, "mcc_se": 1.1}}},
]
with open("euroeval_benchmark_results.jsonl", "w") as f:
    for r in rows:
        f.write(json.dumps(r) + "\\n")
""")

            env = os.environ.copy()
            env["PATH"] = bin_dir + os.pathsep + env.get("PATH", "")

            r1_dir = os.path.join(td, "run_v1")
            r2_dir = os.path.join(td, "run_v2")
            res1 = self._run("org/model-v1", SUITE_SV, "--out-dir", r1_dir, "--format", "json", env=env)
            res2 = self._run("org/model-v2", SUITE_SV, "--out-dir", r2_dir, "--format", "json", env=env)

            t1 = json.loads(res1.stdout)
            t2 = json.loads(res2.stdout)
            self.assertFalse(t1["any_failed"])
            self.assertFalse(t2["any_failed"])
            # 2 EuroEval datasets + 2 lm_eval tasks = 4 rows
            self.assertEqual(len(t1["rows"]), 4)
            self.assertEqual(t1["rows"][0]["harness_version"], "12.3.0")
            self.assertEqual(t1["rows"][2]["harness_version"], "0.4.7")

            cmp_md = self._run("compare", r1_dir, r2_dir, env=env).stdout
            self.assertIn("+5.5000", cmp_md)
            self.assertIn("+0.1100", cmp_md)

    def test_failure_is_loud_and_exits_nonzero(self):
        with tempfile.TemporaryDirectory() as td:
            bin_dir = os.path.join(td, "bin")
            os.makedirs(bin_dir)
            _write_exe(os.path.join(bin_dir, "lm_eval"), "#!/usr/bin/env python3\nimport sys\nsys.exit(2)\n")
            _write_exe(os.path.join(bin_dir, "euroeval"), "#!/usr/bin/env python3\nimport sys\nsys.exit(0)\n")
            env = os.environ.copy()
            env["PATH"] = bin_dir + os.pathsep + env.get("PATH", "")

            run_dir = os.path.join(td, "fail_run")
            proc = self._run("org/model-v1", SUITE_SV, "--out-dir", run_dir, env=env, check=False)
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("FAILED (exit=2)", proc.stdout)
            self.assertIn("FAILED (no result file)", proc.stdout)


if __name__ == "__main__":
    unittest.main()
