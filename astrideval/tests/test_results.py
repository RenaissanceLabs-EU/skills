"""Offline checks; native fixtures use the caller's AstridEval source checkout."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import runpy
import tempfile
import unittest
from unittest.mock import patch

SPEC = importlib.util.spec_from_file_location("astrideval_results", Path(__file__).parents[1] / "scripts/results.py")
RESULTS = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(RESULTS)
CHECKOUT = os.environ.get("ASTRID_TEST_CHECKOUT")


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


class PresentationTests(unittest.TestCase):
    def test_partial_unknown_lower_preserves_resolved_components(self):
        value = {"overall_score": None, "score_lower_bound": 50., "score_upper_bound": 100.}
        self.assertEqual(RESULTS.display_score(value, "lower"), "50.00")
        self.assertEqual(RESULTS.display_score(value, "bounds"), "50.00–100.00")

    def test_point_score_is_not_formatted_as_a_range(self):
        value = {"overall_score": 75., "score_lower_bound": 75., "score_upper_bound": 75.}
        self.assertEqual(RESULTS.display_score(value, "bounds"), "75.00")

    def test_duplicate_labels_fail_before_loading_evidence(self):
        with self.assertRaisesRegex(ValueError, "Duplicate model labels"):
            RESULTS.build_report("/unused", [("same", "/unused-a"), ("same", "/unused-b")])


@unittest.skipUnless(CHECKOUT, "Set ASTRID_TEST_CHECKOUT to exercise the real native aggregator")
class NativeFixtureTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.checkout = Path(CHECKOUT).resolve()
        self.aggregate_path = self.checkout / RESULTS.AGGREGATE
        self.native = runpy.run_path(str(self.aggregate_path))["aggregate_observations"]
        self.one = self.fixture("one")
        self.two = self.fixture("two")

    def fixture(self, label):
        root = self.root / label
        cases = [
            {"id": "a", "family_id": "f1", "eligible": True, "display_type": "swedish_language"},
            {"id": "b", "family_id": "f1", "eligible": True, "display_type": "swedish_language"},
            {"id": "c", "family_id": "f2", "eligible": True, "display_type": "code"},
        ]
        rows = []
        for case in cases:
            for repeat in range(2):
                score = 0. if case["id"] == "a" and repeat == 1 else 1.
                row = {"case_id": case["id"], "case": case, "repeat": repeat,
                       "sm_score": score, "score_lower_bound": score, "score_upper_bound": score,
                       "status": "deterministic"}
                if case["id"] == "c" and repeat == 0:
                    row.pop("sm_score")
                    row.update(score_lower_bound=.5, score_upper_bound=1., status="bounded_unresolved")
                rows.append(row)
        aggregate = self.native(cases, 2, rows)
        candidate = {"model": "openai-api/gateway/example/" + label, "generation": {"max_tokens": 16384}}
        manifest = {"mode": "full", "repeats": 2, "case_ids": ["a", "b", "c"],
                    "planned_observations": 6, "run_id": label, "candidate": candidate,
                    "benchmark_id": "fixture", "release_sha256": "fixture-release",
                    "dataset_source": {"revision": "fixture-revision"}}
        execution = {"candidate": {**candidate, "id": "external-candidate",
                                   "generation_origin": "standard_prediction_import"}, "scoring_id": "score-" + label,
                     "source_hashes": {RESULTS.AGGREGATE: hashlib.sha256(self.aggregate_path.read_bytes()).hexdigest()},
                     "grader_policy": {"policy_id": "fixture"},
                     "judges": {"scalar_checker": {"model": "fixture-primary"},
                                "evidence_judge": {"model": "fixture-secondary"}}}
        summary = {"aggregate": aggregate, "scoring_id": execution["scoring_id"],
                   "configured_judging": {"primary_role": "checker"},
                   "protocol_complete": False, "completion_stage": "complete_with_errors"}
        exported = {**aggregate, "scoring_id": execution["scoring_id"], "run_id": label}
        for name, value in [("standard-run.json", manifest), ("execution.json", execution),
                            ("summary.json", summary), ("interchange/summary.json", exported)]:
            write_json(root / name, value)
        self.write_rows(root, rows)
        return root

    def write_rows(self, root, rows):
        (root / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")

    def rows(self, root):
        return [json.loads(line) for line in (root / "results.jsonl").read_text().splitlines()]

    def change(self, root, name, mutate):
        value = RESULTS.read_json(root / name)
        mutate(value)
        write_json(root / name, value)

    def compare(self, *runs, policy="bounds"):
        return RESULTS.build_report(self.checkout, [(p.name, p) for p in runs], policy)

    def test_weighting_repeats_and_partial_lower_bound(self):
        report = self.compare(self.one, self.two, policy="lower")
        a = report["models"][0]["aggregate"]
        self.assertEqual((a["score_lower_bound"], a["score_upper_bound"]), (75., 87.5))
        self.assertEqual((a["planned_families"], a["planned_observations"], a["resolved_observations"]), (2, 6, 5))
        self.assertIn("| **Overall** | **75.00** | **75.00** |", RESULTS.markdown(report))
        self.assertEqual(report["models"][0]["categories"]["code"]["score_lower_bound"], 75.)

    def test_missing_slot_fails_without_smaller_denominator(self):
        self.write_rows(self.one, self.rows(self.one)[:-1])
        with self.assertRaisesRegex(ValueError, "Missing planned"):
            self.compare(self.one)

    def test_duplicate_observation_fails(self):
        rows = self.rows(self.one)
        self.write_rows(self.one, rows + rows[:1])
        with self.assertRaisesRegex(ValueError, "Duplicate or unplanned"):
            self.compare(self.one)

    def test_stale_native_summary_fails(self):
        self.change(self.one, "summary.json", lambda d: d["aggregate"].update(score_lower_bound=99.))
        with self.assertRaisesRegex(ValueError, "summary is stale"):
            self.compare(self.one)

    def test_stale_interchange_export_fails(self):
        self.change(self.one, "interchange/summary.json", lambda d: d.update(score_lower_bound=99.))
        with self.assertRaisesRegex(ValueError, "Interchange export"):
            self.compare(self.one)

    def test_smoke_is_not_a_full_result(self):
        self.change(self.one, "standard-run.json", lambda d: d.update(mode="smoke"))
        with self.assertRaisesRegex(ValueError, "smoke export"):
            self.compare(self.one)

    def test_candidate_generation_mismatch_fails(self):
        self.change(self.one, "execution.json", lambda d: d["candidate"].update(generation={"max_tokens": 32}))
        with self.assertRaisesRegex(ValueError, "Candidate identities disagree"):
            self.compare(self.one)

    def test_incompatible_dataset_revision_fails(self):
        self.change(self.two, "standard-run.json", lambda d: d["dataset_source"].update(revision="different"))
        with self.assertRaisesRegex(ValueError, "Incompatible cohort"):
            self.compare(self.one, self.two)

    def test_different_judge_fails(self):
        self.change(self.two, "execution.json", lambda d: d["judges"]["scalar_checker"].update(model="different"))
        with self.assertRaisesRegex(ValueError, "judge configuration"):
            self.compare(self.one, self.two)

    def test_hash_mismatch_does_not_execute_aggregate_module(self):
        checkout = self.root / "wrong-source"
        path = checkout / RESULTS.AGGREGATE
        path.parent.mkdir(parents=True)
        path.write_text("raise AssertionError('must not execute mismatched source')\n")
        with self.assertRaisesRegex(ValueError, "source differs"):
            RESULTS.load_run("one", self.one, path)

    def test_family_cannot_span_categories(self):
        rows = self.rows(self.one)
        for row in rows:
            if row["case_id"] == "b":
                row["case"]["display_type"] = "code"
        self.write_rows(self.one, rows)
        with self.assertRaisesRegex(ValueError, "spans multiple categories"):
            self.compare(self.one)

    def test_cli_makes_no_network_calls_and_preserves_input_bytes(self):
        before = {p: p.read_bytes() for p in self.one.rglob("*") if p.is_file()}
        output = self.root / "comparison"
        with patch("socket.socket", side_effect=AssertionError("Network use is forbidden")), patch("sys.stdout"):
            rc = RESULTS.main(["--astrid-checkout", str(self.checkout), "--run", "one=" + str(self.one),
                               "--out", str(output), "--score-policy", "lower"])
        self.assertEqual(rc, 0)
        self.assertEqual(before, {p: p.read_bytes() for p in self.one.rglob("*") if p.is_file()})
        self.assertEqual(RESULTS.read_json(output / "comparison.json")["score_policy"], "lower")

    def test_output_cannot_be_inside_saved_evidence(self):
        with patch("sys.stderr"):
            rc = RESULTS.main(["--astrid-checkout", str(self.checkout), "--run", "one=" + str(self.one),
                               "--out", str(self.one / "derived")])
        self.assertEqual(rc, 2)
        self.assertFalse((self.one / "derived").exists())


if __name__ == "__main__":
    unittest.main()
