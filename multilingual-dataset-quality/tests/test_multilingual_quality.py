import json
import os
import subprocess
import sys
import tempfile
import unittest

SKILL_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPT = os.path.join(SKILL_DIR, "scripts", "multilingual_quality.py")


class TestMultilingualQuality(unittest.TestCase):
    def _run(self, *args):
        return subprocess.run([sys.executable, SCRIPT, *args], capture_output=True, text=True, check=True)

    def test_iso2859_sampling_plan_scales_with_lot_size(self):
        p_small = json.loads(self._run("plan", "--lot-size", "50").stdout)
        p_med = json.loads(self._run("plan", "--lot-size", "5000").stdout)
        p_large = json.loads(self._run("plan", "--lot-size", "500000").stdout)
        self.assertEqual(p_small["target_sample_size"], 8)
        self.assertEqual(p_med["target_sample_size"], 200)
        self.assertEqual(p_large["target_sample_size"], 800)
        self.assertEqual(p_med["code_letter"], "L")

    def test_swedish_native_batch_released(self):
        rows = [
            {"instruction": f"Fråga {i}: Förklara varför allemansrätten är viktig i Sverige.", "output": "Allemansrätten ger alla människor rätt att vistas i naturen, plocka bär och svamp samt tälta ett dygn under ansvar."}
            for i in range(15)
        ]
        with tempfile.TemporaryDirectory() as td:
            p = os.path.join(td, "sv.jsonl")
            out = os.path.join(td, "rec.json")
            with open(p, "w", encoding="utf-8") as f:
                for r in rows:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
            self._run("eval", p, "--lang", "sv", "--stage", "sft", "--provenance", "native-human", "--license", "cc-by-4.0", "--seed", "42", "--out", out, "--format", "json")
            rec = json.load(open(out, encoding="utf-8"))
            self.assertGreaterEqual(rec["score"], 88)
            self.assertEqual(rec["grade"], "A")
            self.assertEqual(rec["qc_disposition"], "RELEASED")
            self.assertEqual(rec["qc_certificate"]["lot_size"], 15)
            self.assertEqual(rec["qc_certificate"]["actual_rows_sampled"], 3)  # ISO 2859-1 Code B (N=15 -> n=3)
            self.assertEqual(rec["qc_certificate"]["defects_found"]["critical"], 0)
            self.assertIn("char_entropy_bits", rec["entropic_metrics"])
            self.assertIn("bigram_perplexity", rec["entropic_metrics"])
            self.assertIn("cross_doc_redundancy", rec["entropic_metrics"])

    def test_wrong_language_batch_rejected(self):
        rows = [
            {"text": f"Row {i}: This is completely English text accidentally uploaded into a Swedish dataset with no Swedish words at all."}
            for i in range(10)
        ]
        with tempfile.TemporaryDirectory() as td:
            p = os.path.join(td, "bad_sv.jsonl")
            out = os.path.join(td, "rec.json")
            with open(p, "w", encoding="utf-8") as f:
                for r in rows:
                    f.write(json.dumps(r) + "\n")
            self._run("eval", p, "--lang", "sv", "--stage", "pretraining", "--provenance", "translated", "--license", "unknown", "--out", out, "--format", "json")
            rec = json.load(open(out, encoding="utf-8"))
            self.assertEqual(rec["qc_disposition"], "REJECTED")
            self.assertGreater(rec["qc_certificate"]["defects_found"]["major"], 0)

    def test_rubric_list_and_lookup(self):
        res = self._run("rubric", "--list-languages")
        self.assertIn("sv", res.stdout)
        self.assertIn("yo", res.stdout)
        res_yo = self._run("rubric", "--lang", "yo")
        data = json.loads(res_yo.stdout)
        self.assertEqual(data["name"], "Yoruba")
        self.assertIn("ẹ", data["required_diacritics"])


if __name__ == "__main__":
    unittest.main()
