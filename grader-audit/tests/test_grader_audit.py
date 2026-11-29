#!/usr/bin/env python3
"""Regression tests for grader_audit.py: clean Harbor env passes; broken/leaky/crashy env fails."""
import json
import os
import subprocess
import sys
import tempfile

SCRIPT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts", "grader_audit.py")


def make_env(root, env_name, bad_mode=None):
    tasks = []
    for sp, seed in [("train", 1), ("eval", 1 if bad_mode == "leak" else 10001)]:
        tid = f"{env_name}-f-d1-{sp[0]}{seed}"
        rel = f"tasks/{env_name}/{tid}"
        td = os.path.join(root, rel)
        for sub in ("environment/workdir", "solution", "tests"):
            os.makedirs(os.path.join(td, sub), exist_ok=True)
        open(os.path.join(td, "instruction.md"), "w").write(f"Compute {seed} + 1.\n")
        open(os.path.join(td, "environment/workdir/input.txt"), "w").write(f"{seed}\n")
        open(os.path.join(td, "solution/oracle.py"), "w").write(
            f"import json\nopen('answer.json','w').write(json.dumps({{'ans': {seed + 1}}}))\n"
        )
        open(os.path.join(td, "tests/checks.json"), "w").write(json.dumps([{"path": "ans"}]))
        if bad_mode == "crash":
            verify = (
                "import argparse, json, os\n"
                "ap=argparse.ArgumentParser(); ap.add_argument('--answer'); ap.add_argument('--out'); a=ap.parse_args()\n"
                "os.makedirs(a.out, exist_ok=True)\n"
                "d = json.load(open(a.answer))\n"
                f"open(os.path.join(a.out,'reward.txt'),'w').write('1.0' if d.get('ans')=={seed+1} else '0.0')\n"
            )
        elif bad_mode == "trivial":
            verify = (
                "import argparse, os\n"
                "ap=argparse.ArgumentParser(); ap.add_argument('--answer'); ap.add_argument('--out'); a=ap.parse_args()\n"
                "os.makedirs(a.out, exist_ok=True)\n"
                "open(os.path.join(a.out,'reward.txt'),'w').write('1.0')\n"
            )
        else:
            verify = (
                "import argparse, json, os\n"
                "ap=argparse.ArgumentParser(); ap.add_argument('--answer'); ap.add_argument('--out'); a=ap.parse_args()\n"
                "os.makedirs(a.out, exist_ok=True)\n"
                "try:\n"
                "    d = json.load(open(a.answer))\n"
                f"    rew = 1.0 if isinstance(d, dict) and d.get('ans') == {seed + 1} else 0.0\n"
                "except Exception:\n"
                "    rew = 0.0\n"
                "open(os.path.join(a.out,'reward.txt'),'w').write(str(rew))\n"
            )
        open(os.path.join(td, "tests/verify.py"), "w").write(verify)
        tasks.append({"id": tid, "env": env_name, "family": "f", "split": sp, "seed": seed, "path": rel})
    with open(os.path.join(root, "tasks.jsonl"), "a") as f:
        for t in tasks:
            f.write(json.dumps(t) + "\n")


def run_case(bad_mode, expect_pass):
    with tempfile.TemporaryDirectory() as tmp:
        make_env(tmp, "demo", bad_mode=bad_mode)
        out = os.path.join(tmp, "receipt.json")
        r = subprocess.run([sys.executable, SCRIPT, "harbor", tmp, "--workers", "1", "--out", out], capture_output=True, text=True)
        rec = json.load(open(out))
        got = rec["environments"]["demo"]["passed"]
        assert got == expect_pass, f"mode={bad_mode}: got passed={got}, want {expect_pass} ({rec})"
        print(f"ok  mode={str(bad_mode):<8s} passed={got}")


if __name__ == "__main__":
    run_case(None, True)
    run_case("leak", False)
    run_case("crash", False)
    run_case("trivial", False)
    print("ALL GRADER-AUDIT TESTS PASSED")
