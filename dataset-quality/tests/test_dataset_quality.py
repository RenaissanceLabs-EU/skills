#!/usr/bin/env python3
"""Regression tests for dataset_quality.py across pretrain, SFT, preference, and RL datasets."""
import gzip
import json
import os
import subprocess
import sys
import tempfile

SCRIPT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts", "dataset_quality.py")


def run_cli(*args):
    r = subprocess.run([sys.executable, SCRIPT, *args], capture_output=True, text=True)
    assert r.returncode == 0, f"CLI failed ({r.returncode}):\nSTDOUT:\n{r.stdout}\nSTDERR:\n{r.stderr}"
    return r.stdout


def write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")


def clean_pretrain_rows():
    topics = [
        "Hydroelectric turbines convert the kinetic energy of flowing rivers into electrical power using rotating blades connected to synchronous generators. Engineers calibrate spillway capacity for seasonal snowmelt variations across northern mountain basins.",
        "In nineteenth-century botanical expeditions, naturalists pressed alpine specimens between absorbent cotton sheets and recorded altitude, soil alkalinity, and flowering dates in leather-bound field journals for European herbaria.",
        "Modern relational database engines rely on write-ahead logging to guarantee durability across sudden power failures. Before dirty pages reach disk, every transaction record is flushed sequentially to an append-only log file.",
        "Sourdough fermentation depends on a symbiotic culture of wild yeasts and lactic acid bacteria. Longer cold proofing at four degrees Celsius slows yeast gas production while allowing enzymatic proteolysis to deepen flavor.",
        "Marine biologists studying deep hydrothermal vents discovered chemosynthetic ecosystems that thrive without sunlight. Specialized bacteria oxidize hydrogen sulfide emerging from basalt fissures to fix inorganic carbon into organic nutrients.",
        "Archival bookbinders repair brittle acidic paper by deacidifying leaves in an aqueous calcium bicarbonate bath and lining tears with translucent Japanese kozo tissue pasted using reversible wheat starch.",
        "Solar flares accelerate charged particles along interplanetary magnetic field lines. When coronal mass ejections strike Earth's magnetosphere, geomagnetic currents can induce voltage spikes across high-latitude transmission transformers.",
        "Urban transit planners evaluate bus rapid transit corridors by measuring boarding dwell times, signal priority delays, and headway regularity rather than looking only at peak theoretical vehicle speed.",
        "Acoustic violin makers tap-tune spruce soundboards to balance stiffness against mass. Subtle variations in annual growth-ring spacing influence how overtones radiate across the bridge and soundpost assembly.",
        "Compilers perform static single assignment transformations so that every variable has exactly one definition site. This representation simplifies constant propagation, dead code elimination, and register allocation passes.",
        "Glaciologists drill ice cores several kilometers deep in Antarctica to analyze trapped prehistoric air bubbles. Isotope ratios of oxygen and deuterium reveal ancient atmospheric temperatures spanning hundreds of thousands of years.",
        "Coastal salt marshes buffer storm surges by dissipating wave energy through dense cordgrass stems while trapping suspended mineral sediment that gradually raises marsh elevation alongside rising sea levels.",
    ]
    return [{"text": t} for t in topics]


def test_pretrain_clean_vs_dirty():
    with tempfile.TemporaryDirectory() as tmp:
        clean_p = os.path.join(tmp, "clean.jsonl")
        dirty_p = os.path.join(tmp, "dirty.jsonl")
        out_c = os.path.join(tmp, "clean_rec.json")
        out_d = os.path.join(tmp, "dirty_rec.json")

        write_jsonl(clean_p, clean_pretrain_rows())
        run_cli("eval", clean_p, "--out", out_c)
        rc = json.load(open(out_c))
        assert rc["dataset_type"] == "pretrain"
        assert rc["quality_score"] >= 85.0, f"Expected clean pretrain >= 85, got {rc}"
        assert rc["verdict"] == "ready"
        assert rc["critical_flags"] == 0

        # Dirty pretrain: exact dupes, near-dupes, boilerplate, HTML, mojibake, exposed secret
        base = "Subscribe to our newsletter! Cookie policy applies. All rights reserved. <div><span>Click here</span></div> " * 3
        dirty_rows = [
            {"text": base},
            {"text": base},  # exact dup
            {"text": base + " extra"},  # near dup
            {"text": "Broken encoding Ã© â€™ \ufffd with secret key sk-1234567890abcdefghijklmno and email test@example.com"},
            {"text": "short"},
            {"text": "TODO [INSERT CONTENT HERE] lorem ipsum dolor sit amet"},
        ] * 3
        write_jsonl(dirty_p, dirty_rows)
        run_cli("eval", dirty_p, "--out", out_d)
        rd = json.load(open(out_d))
        assert rd["quality_score"] < 65.0, f"Expected dirty pretrain < 65, got {rd['quality_score']}"
        assert rd["verdict"] == "high_risk"
        assert rd["critical_flags"] >= 1
        reasons = {i["reason"] for i in rd["top_issues"]}
        assert "exposed_secrets_or_keys" in reasons
        assert "exact_duplicates" in reasons

        # Test compare and report subcommands
        rep = run_cli("report", out_c)
        assert "Dataset Quality Receipt" in rep
        cmp_out = run_cli("compare", out_d, out_c)
        assert "Dataset Quality Comparison" in cmp_out
        print(f"ok  pretrain clean={rc['quality_score']} dirty={rd['quality_score']}")


def test_sft_clean_and_dirty():
    with tempfile.TemporaryDirectory() as tmp:
        clean_p = os.path.join(tmp, "sft_clean.jsonl")
        dirty_p = os.path.join(tmp, "sft_dirty.jsonl")
        out_c = os.path.join(tmp, "sft_c.json")
        out_d = os.path.join(tmp, "sft_d.json")

        clean_rows = [
            {"messages": [
                {"role": "user", "content": "Explain why binary search requires a sorted array."},
                {"role": "assistant", "content": "<think>Binary search halves the search interval by comparing the midpoint to the target.</think>\nBinary search relies on monotonic ordering so that comparing the target with the middle element safely eliminates half of the remaining candidates in O(log n) steps."},
            ]},
            {"messages": [
                {"role": "user", "content": "How does HTTP keep-alive reduce latency?"},
                {"role": "assistant", "content": "Persistent connections reuse a single TCP socket across multiple HTTP requests, avoiding repeated three-way handshakes and TLS negotiation overhead."},
            ]},
            {"messages": [
                {"role": "user", "content": "What is the difference between a process and a thread?"},
                {"role": "assistant", "content": "Processes own isolated virtual memory address spaces, whereas threads within the same process share heap memory and file descriptors while maintaining separate stacks and registers."},
            ]},
            {"messages": [
                {"role": "user", "content": "Why do relational databases use B-trees for indexes?"},
                {"role": "assistant", "content": "B-trees keep high branching factors that match disk page sizes, minimizing I/O seeks while supporting both point lookups and ordered range scans efficiently."},
            ]},
            {"messages": [
                {"role": "user", "content": "Summarize how public-key digital signatures verify authorship."},
                {"role": "assistant", "content": "The sender hashes the message and signs the digest with their private key; anyone holding the matching public key can verify that the message was neither forged nor altered."},
            ]},
        ]
        write_jsonl(clean_p, clean_rows)
        run_cli("eval", clean_p, "--out", out_c)
        rc = json.load(open(out_c))
        assert rc["dataset_type"] == "sft"
        assert rc["quality_score"] >= 85.0, f"Expected clean SFT >= 85, got {rc}"

        dirty_rows = [
            {"messages": [
                {"role": "user", "content": "Tell me about photosynthesis."},
                {"role": "assistant", "content": "As an AI language model, let us delve into the ever-evolving landscape of photosynthesis. ```python\ndef f():"},
            ]},
            {"messages": [
                {"role": "user", "content": "Solve 12 * 14."},
                {"role": "assistant", "content": "<think>12 times 14 is 168"},  # unclosed think
            ]},
            {"messages": [
                {"role": "user", "content": "Hello"},
                {"role": "user", "content": "Are you there?"},  # broken alternation + dangling user
            ]},
        ] * 4
        write_jsonl(dirty_p, dirty_rows)
        run_cli("eval", dirty_p, "--out", out_d)
        rd = json.load(open(out_d))
        assert rd["dimensions"]["posttrain"]["score"] < 60.0
        assert rd["dimensions"]["schema"]["score"] < 70.0
        print(f"ok  sft clean={rc['quality_score']} dirty={rd['quality_score']}")


def test_preference_length_bias_and_identical():
    with tempfile.TemporaryDirectory() as tmp:
        p = os.path.join(tmp, "pref.jsonl")
        out = os.path.join(tmp, "pref_rec.json")
        rows = []
        for i in range(15):
            if i < 3:
                # Identical chosen & rejected
                rows.append({"prompt": f"Question {i}: explain gravity.", "chosen": "Gravity attracts masses.", "rejected": "Gravity attracts masses."})
            else:
                # Systematically much longer chosen (verbosity bias)
                rows.append({
                    "prompt": f"Explain concept number {i} in physics clearly.",
                    "chosen": f"Concept {i} involves conservation laws, experimental verification, and mathematical symmetry across inertial reference frames in classical and modern mechanics.",
                    "rejected": f"Concept {i} is a rule.",
                })
        write_jsonl(p, rows)
        run_cli("eval", p, "--out", out)
        rec = json.load(open(out))
        assert rec["dataset_type"] == "preference"
        sch_reasons = {x["reason"] for x in rec["dimensions"]["schema"]["penalties"]}
        pt_reasons = {x["reason"] for x in rec["dimensions"]["posttrain"]["penalties"]}
        assert "identical_chosen_rejected" in sch_reasons
        assert "preference_length_bias" in pt_reasons
        print(f"ok  preference score={rec['quality_score']} posttrain={rec['dimensions']['posttrain']['score']}")


def test_rl_degenerate_and_leakage():
    with tempfile.TemporaryDirectory() as tmp:
        p = os.path.join(tmp, "rl.jsonl")
        out = os.path.join(tmp, "rl_rec.json")
        rows = []
        for i in range(12):
            rows.append({
                "prompt": f"Problem {i}: compute the result. Hint: the answer is exact_target_string_42.",
                "ground_truth": "exact_target_string_42",
            })
        write_jsonl(p, rows)
        run_cli("eval", p, "--out", out)
        rec = json.load(open(out))
        assert rec["dataset_type"] == "rl"
        pt_reasons = {x["reason"] for x in rec["dimensions"]["posttrain"]["penalties"]}
        assert "degenerate_answer_distribution" in pt_reasons
        assert "answer_leaked_in_prompt" in pt_reasons
        print(f"ok  rl score={rec['quality_score']} posttrain={rec['dimensions']['posttrain']['score']}")


def test_train_eval_contamination():
    with tempfile.TemporaryDirectory() as tmp:
        tr = os.path.join(tmp, "train.jsonl")
        ev = os.path.join(tmp, "eval.jsonl")
        out = os.path.join(tmp, "contam.json")
        rows = clean_pretrain_rows()
        write_jsonl(tr, rows)
        write_jsonl(ev, [rows[0], rows[1]])  # 2 exact leaks!
        run_cli("eval", tr, "--eval-path", ev, "--out", out)
        rec = json.load(open(out))
        contam = rec["dimensions"]["dedup"]["metrics"]["contamination"]
        assert contam["exact_overlap_count"] == 2
        assert rec["critical_flags"] >= 1
        assert rec["verdict"] == "high_risk"
        print(f"ok  contamination exact_overlap={contam['exact_overlap_count']} verdict={rec['verdict']}")


def test_gzip_and_code_domain():
    with tempfile.TemporaryDirectory() as tmp:
        gz_p = os.path.join(tmp, "code.jsonl.gz")
        out = os.path.join(tmp, "code_rec.json")
        code_rows = [
            {"text": "def quicksort(arr):\n    if len(arr) <= 1:\n        return arr\n    pivot = arr[len(arr) // 2]\n    left = [x for x in arr if x < pivot]\n    mid = [x for x in arr if x == pivot]\n    right = [x for x in arr if x > pivot]\n    return quicksort(left) + mid + quicksort(right)\n"},
            {"text": "class LRUCache:\n    def __init__(self, cap: int):\n        self.cap = cap\n        self.data = {}\n    def get(self, key: int) -> int:\n        if key not in self.data:\n            return -1\n        val = self.data.pop(key)\n        self.data[key] = val\n        return val\n"},
            {"text": "async function fetchJson(url, opts = {}) {\n  const res = await fetch(url, { headers: { 'Accept': 'application/json' }, ...opts });\n  if (!res.ok) throw new Error(`HTTP ${res.status}`);\n  return res.json();\n}\n"},
        ]
        with gzip.open(gz_p, "wt", encoding="utf-8") as f:
            for r in code_rows:
                f.write(json.dumps(r) + "\n")
        run_cli("eval", gz_p, "--domain", "code", "--out", out)
        rec = json.load(open(out))
        assert rec["domain"] == "code"
        assert rec["quality_score"] >= 80.0, f"Code domain should not over-penalize symbols: {rec}"
        print(f"ok  gzip+code score={rec['quality_score']}")


if __name__ == "__main__":
    test_pretrain_clean_vs_dirty()
    test_sft_clean_and_dirty()
    test_preference_length_bias_and_identical()
    test_rl_degenerate_and_leakage()
    test_train_eval_contamination()
    test_gzip_and_code_domain()
    print("ALL DATASET-QUALITY TESTS PASSED")
