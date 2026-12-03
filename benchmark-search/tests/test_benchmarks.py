"""Behavioral tests: source parsing, retrieval constraints, failure recovery and agent protocol."""
import contextlib
import gzip
import io
import json
from pathlib import Path
import sqlite3
import sys
import tarfile
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import benchmarks as b
import registry_sources as s
import retrieval_intent as purpose


class CatalogTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.snap = self.root / "sources"
        self.db = self.root / "benchmarks.db"
        rows = [
            {"key": "math", "name": "Arithmetic Reasoning", "description": "Solve mathematical word problems", "source_url": "https://example.org/math", "languages": ["eng-Latn"], "modalities": ["text"], "tasks": ["mathematics"], "metrics": ["exact_match"], "dataset_license": "mit", "commands": [{"template": "inspect eval math", "status": "template"}]},
            {"key": "code", "name": "Program Repair", "description": "Fix bugs in software repositories. Coding agents use tools.", "source_url": "https://example.org/code", "languages": [], "modalities": [], "tasks": ["coding"], "metrics": ["pass@1"], "family_hint": "repair"},
            {"key": "code2", "name": "Program Repair Variant", "description": "Fix bugs in software repositories", "source_url": "https://example.org/code2", "languages": ["sv"], "modalities": ["text"], "tasks": ["coding"], "family_hint": "repair"},
            {"key": "sv", "name": "Swedish Clinical Questions", "description": "Medical question answering", "source_url": "https://example.org/sv", "languages": ["swe-Latn"], "modalities": ["text"], "tasks": ["medical"], "dataset_license": "cc-by-nc-4.0"},
        ]
        self.input = self.root / "input.jsonl"
        self.input.write_text("\n".join(json.dumps(r) for r in rows))
        b.import_records(self.input, "test-registry", self.snap)
        b.build(self.db, [self.snap])
        self.con = b.connect(self.db)

    def tearDown(self):
        self.con.close()
        self.temp.cleanup()

    def test_exact_name_ranks_first(self):
        result = b.search(self.con, "Program Repair")
        self.assertEqual(result["records"][0]["name"], "Program Repair")

    def test_natural_language_synonyms(self):
        result = b.search(self.con, "find benchmarks for coding")
        self.assertTrue(any(r["name"] == "Program Repair" for r in result["records"]))

    def test_filters_combine_and_normalize_language(self):
        result = b.search(self.con, lang=["swe"], modality=["text"], domain=["medical"])
        self.assertEqual([r["key"] for r in result["records"]], ["sv"])

    def test_unknown_language_is_not_assumed_english(self):
        result = b.search(self.con, lang=["en"])
        self.assertEqual([r["key"] for r in result["records"]], ["math"])

    def test_declared_license_filter_excludes_unknown(self):
        result = b.search(self.con, license="mit")
        self.assertEqual([r["key"] for r in result["records"]], ["math"])

    def test_inferred_language_requires_opt_in(self):
        self.con.execute("DELETE FROM facets WHERE field='languages' AND value='sv'")
        self.con.commit()
        self.assertEqual(b.search(self.con, lang=["sv"])["total"], 0)
        self.assertEqual(b.search(self.con, lang=["sv"], include_inferred=True)["total"], 1)

    def test_search_does_not_interpret_fts_syntax(self):
        for query in ('" OR *', 'name:math AND NOT (', "x'; DROP TABLE benchmarks; --"):
            b.search(self.con, query)
        self.assertEqual(b.stats(self.con)["records"], 4)

    def test_match_all_is_stricter(self):
        self.assertEqual(b.search(self.con, "arithmetic software", match="all")["total"], 0)
        self.assertGreater(b.search(self.con, "arithmetic software", match="any")["total"], 0)

    def test_pagination_is_stable(self):
        full = b.search(self.con, limit=4)["records"]
        split = b.search(self.con, limit=2)["records"] + b.search(self.con, limit=2, offset=2)["records"]
        self.assertEqual([r["id"] for r in full], [r["id"] for r in split])

    def test_show_ambiguous_names_do_not_silently_pick(self):
        self.con.execute("UPDATE benchmarks SET name_key=? WHERE id=?", (s.norm("Arithmetic Reasoning"), "test-registry:code"))
        self.assertRaisesRegex(ValueError, "Ambiguous", b.show, self.con, "Arithmetic Reasoning")
        self.assertEqual(b.show(self.con, "test-registry:math")["key"], "math")

    def test_plan_covers_domains_without_repeating_family(self):
        result = b.plan(self.con, "", capabilities=["math", "coding", "robotics"], limit=4)
        self.assertEqual(result["uncovered_capabilities"], ["robotics"])
        keys = [b.family_key(r) for r in result["benchmarks"]]
        self.assertEqual(len(keys), len(set(keys)))
        self.assertIn("math", result["covered_capabilities"])
        self.assertIn("coding", result["covered_capabilities"])

    def test_stats_count_records_not_facet_occurrences(self):
        self.assertEqual(b.stats(self.con, by="source")["groups"], [{"value": "test-registry", "records": 4}])
        self.assertEqual(b.stats(self.con, lang=["sv"])["records"], 2)

    def test_sql_readonly_and_cte(self):
        self.assertEqual(b.readonly_sql(self.db, "WITH x AS (SELECT count(*) n FROM benchmarks) SELECT n FROM x")["rows"][0]["n"], 4)
        for query in ("DELETE FROM benchmarks", "ATTACH DATABASE '/tmp/nope.db' AS x", "PRAGMA writable_schema=ON", "SELECT load_extension('foo')"):
            with self.assertRaises(sqlite3.Error):
                b.readonly_sql(self.db, query)
        self.assertEqual(b.stats(self.con)["records"], 4)

    def test_build_failure_preserves_working_database(self):
        p = self.snap / "test-registry.jsonl.gz"
        p.write_bytes(b"corrupt")
        self.assertRaisesRegex(ValueError, "checksum", b.build, self.db, [self.snap])
        self.assertEqual(b.stats(self.con)["records"], 4)

    def test_custom_source_override(self):
        other = self.root / "other"
        b.import_records(self.input, "test-registry", other)
        self.assertEqual(len(b.snapshot_files([self.snap, other])), 1)

    def test_target_filter_is_enforced(self):
        record = {"key": "judge", "name": "A factuality judge", "source_url": "https://example.org/judge", "evaluation": {"capabilities": ["factuality"], "target": "detector"}}
        self.input.write_text(json.dumps(record))
        b.import_records(self.input, "judge-registry", self.snap)
        b.build(self.db, [self.snap])
        con = b.connect(self.db)
        try:
            result = b.search(con, "hallucinations", target="detector")
            self.assertEqual([r["key"] for r in result["records"]], ["judge"])
        finally:
            con.close()

    def test_migration_preserves_custom_snapshots(self):
        self.con.execute("UPDATE meta SET value='1' WHERE key='schema_version'")
        self.con.commit()
        con = b.ensure(self.db)
        try:
            self.assertEqual(b.stats(con)["records"], 4)
            self.assertEqual([x["source"] for x in b.stats(con)["sources"]], ["test-registry"])
        finally:
            con.close()

    def test_new_source_snapshot_is_picked_up_automatically(self):
        self.input.write_text(json.dumps({"key": "new", "name": "New benchmark", "source_url": "https://example.org/new"}))
        b.import_records(self.input, "new-registry", self.snap)
        con = b.ensure(self.db)
        try:
            self.assertEqual(b.stats(con)["records"], 5)
        finally:
            con.close()

    def test_hybrid_preserves_exact_name_and_hard_filters(self):
        import semantic_index
        ids = {row[1]: row[0] for row in self.con.execute("SELECT rid,id FROM benchmarks")}
        def rank(con, db, query, allowed, limit):
            ordered = [ids["test-registry:code2"], ids["test-registry:math"], ids["test-registry:code"]]
            return [(rid, 0.9 - i * 0.1) for i, rid in enumerate(ordered) if rid in allowed], {"model": "test-encoder"}
        with patch.object(semantic_index, "rank", side_effect=rank):
            result = b.search(self.con, "Program Repair", semantic=True)
            self.assertEqual(result["records"][0]["key"], "code")
            self.assertEqual(b.search(self.con, "arithmetic software", semantic=True, match="all")["total"], 0)
            filtered = b.search(self.con, "Program Repair", semantic=True, lang=["en"])
            self.assertTrue(all("en" in r["languages"] for r in filtered["records"]))

    def test_failed_refresh_does_not_replace_snapshot(self):
        old = (self.snap / "test-registry.jsonl.gz").read_bytes()
        with patch.object(s, "refresh_one", side_effect=RuntimeError("network unavailable")):
            result = s.refresh(["test-registry"], self.snap, self.root / "cache")
        self.assertEqual(result[0]["status"], "failed")
        self.assertEqual((self.snap / "test-registry.jsonl.gz").read_bytes(), old)

    def test_interface_gate_and_abstention(self):
        fake = {"source": "lm-eval", "protocol": {"output_type": "multiple_choice"}}
        self.assertEqual(b.compatibility(fake, "text-generation")[0], "incompatible")
        self.assertEqual(b.compatibility(fake, "loglikelihood")[0], "compatible")
        result = b.route(self.con, "software", interface="embedding", strict_types=True)
        self.assertTrue(result["abstain"])
        self.assertIsNone(result["calibrated_confidence"])

    def test_mcp_initialization_and_search_and_error(self):
        requests = [
            {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
            {"jsonrpc": "2.0", "method": "notifications/initialized"},
            {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
            {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "search_benchmarks", "arguments": {"query": "arithmetic", "limit": 2}}},
            {"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "search_benchmarks", "arguments": {"limit": "bad"}}},
        ]
        incoming, outgoing = io.StringIO("\n".join(json.dumps(x) for x in requests)), io.StringIO()
        with patch.object(sys, "stdin", incoming), contextlib.redirect_stdout(outgoing):
            b.mcp_server(self.con)
        replies = [json.loads(x) for x in outgoing.getvalue().splitlines()]
        self.assertEqual([x["id"] for x in replies], [1, 2, 3, 4])
        self.assertEqual(len(replies[1]["result"]["tools"]), 5)
        self.assertFalse(replies[2]["result"]["isError"])
        self.assertTrue(replies[3]["result"]["isError"])


class RankingTests(unittest.TestCase):
    def test_unseen_evaluation_with_right_purpose_beats_qa_overlap(self):
        distractor = {"id": "test:qa", "name": "Everyday QA", "description": "Answer questions instead of making up an answer", "domains": []}
        relevant = {"id": "test:uncertainty", "name": "A newly imported uncertainty evaluation", "domains": [], "evaluation": {"capabilities": ["abstention", "factuality"], "target": "generator", "basis": "editorial primary-source metadata"}}
        ranked, intent = purpose.rerank([distractor, relevant], "knowing when to abstain instead of making up an answer")
        self.assertEqual(ranked[0]["id"], relevant["id"])
        self.assertEqual(intent["target"], "generator")

    def test_generator_and_detector_are_distinct_targets(self):
        records = [
            {"id": "t:detector", "name": "Summary detector", "evaluation": {"capabilities": ["factuality", "grounding"], "target": "detector", "basis": "editorial metadata"}},
            {"id": "t:generator", "name": "Grounded writer", "evaluation": {"capabilities": ["factuality", "grounding"], "target": "generator", "basis": "editorial metadata"}},
        ]
        generation, _ = purpose.rerank(records, "grounded summarization factual consistency")
        detection, _ = purpose.rerank(records, "evaluate a detector of unsupported claims")
        self.assertEqual(generation[0]["id"], "t:generator")
        self.assertEqual(detection[0]["id"], "t:detector")
        self.assertTrue(detection[1]["ranking_explanation"]["target_mismatch"])

    def test_face_upscaling_is_not_factual_hallucination(self):
        self.assertFalse(purpose.interpret("face hallucination and image super-resolution")["capabilities"])

    def test_recognition_and_negated_detector_role(self):
        self.assertEqual(purpose.interpret("recognition of fabricated answers")["target"], "detector")
        self.assertEqual(purpose.interpret("hallucinations in generators, not detectors")["target"], "generator")

    def test_summary_grounding_does_not_prefer_object_presence(self):
        visual = {"id": "t:visual", "name": "Object presence", "evaluation": {"capabilities": ["factuality", "grounding", "vision-grounding"], "target": "generator", "basis": "editorial metadata"}}
        textual = {"id": "t:text", "name": "Document grounded generation", "evaluation": {"capabilities": ["factuality", "grounding", "summarization"], "target": "generator", "basis": "editorial metadata"}}
        ranked, _ = purpose.rerank([visual, textual], "grounded summarization factual consistency")
        self.assertEqual(ranked[0]["id"], "t:text")
        self.assertGreater(ranked[1]["ranking_explanation"]["modality_penalty"], 0)

    def test_soft_diversity_does_not_fill_top_with_variants(self):
        records = [{"id": "t:" + str(i), "name": "Variant " + str(i), "evaluation": {"capabilities": ["factuality"], "target": "generator", "basis": "editorial metadata", "family": "one"}} for i in range(5)]
        alternative = {"id": "t:other", "name": "A second factual benchmark", "evaluation": {"capabilities": ["factuality"], "target": "generator", "basis": "editorial metadata", "family": "two"}}
        ranked, _ = purpose.rerank(records + [alternative], "benchmark hallucinations")
        self.assertIn("t:other", [r["id"] for r in ranked[:3]])

    def test_profiles_distinguish_recommended_metrics_from_declared(self):
        data = purpose.curated_data()
        self.assertEqual({r["name"] for r in data["records"]}, {"FActScore", "FACTS Grounding", "FaithBench", "RAGTruth", "HaluEval"})
        for r in data["records"]:
            self.assertTrue(r["evaluation"]["evidence"])
            self.assertTrue(r["recommended_metrics"])
            self.assertTrue(r["evaluation"]["caveats"])


class ParserTests(unittest.TestCase):
    def test_paired_catalog_union_preserves_membership_and_conflicts(self):
        row = {"name": "Example", "type": "benchmark", "task": "Grounded responses", "modality": "text/LLM", "metric": "accuracy", "categories": ["Factuality"], "url": "https://example.org/paper"}
        conflict = {**row, "metric": "F1"}
        rows = list(s.catalog_records([("https://benchmarks.ml/benchmarks.json", [row, conflict]), ("https://evals.ml/evals.json", [row])]))
        self.assertEqual(len(rows), 2)
        self.assertEqual(sorted(len(r["catalog_memberships"]) for r in rows), [1, 2])
        self.assertEqual(len({r["id"] for r in rows}), 2)

    def test_catalog_keeps_dataset_type_and_unknown_primary_link(self):
        row, = list(s.catalog_records([("https://benchmarks.ml/benchmarks.json", [{"name": "A corpus", "type": "dataset", "modality": "multimodal", "task": "Training corpus", "categories": []}])]))
        self.assertEqual(row["kind"], "dataset")
        self.assertFalse(row["links"])
        self.assertFalse(row["modalities"])
        self.assertEqual(row["metadata_license"], "not-specified")

    def test_yaml_inheritance_retains_protocol_and_overrides_metric(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            folder = root / "lm_eval/tasks/example"
            folder.mkdir(parents=True)
            (folder / "_default_template_yaml").write_text("dataset_path: org/data\ntest_split: test\nnum_fewshot: 5\nmetric_list:\n  - metric: acc\noutput_type: multiple_choice\n")
            (folder / "child.yaml").write_text("include: _default_template_yaml\ntask: example_v2\nmetric_list:\n  - metric: exact_match\n")
            record, = list(s.yaml_records("lm-eval", root, "abc"))
            self.assertEqual(record["dataset_ids"], ["org/data"])
            self.assertEqual(record["protocol"]["num_fewshot"], 5)
            self.assertEqual(record["metrics"], ["exact_match"])
            self.assertEqual(record["splits"], ["test"])

    def test_yaml_include_cannot_read_outside_source(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "root"
            folder = root / "lm_eval/tasks/example"
            folder.mkdir(parents=True)
            (Path(temp) / "secret.yaml").write_text("dataset_path: secret/data\n")
            (folder / "test.yaml").write_text("include: ../../../../secret.yaml\ntask: test\n")
            record, = list(s.yaml_records("lm-eval", root, "abc"))
            self.assertFalse(record["dataset_ids"])
            self.assertTrue(record["protocol"]["include_warnings"])

    def test_python_metadata_is_parsed_without_execution(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            p = root / "mteb/tasks/retrieval/task.py"
            p.parent.mkdir(parents=True)
            sentinel = root / "executed"
            p.write_text("from pathlib import Path\nPath(" + repr(str(sentinel)) + ").write_text('BAD')\nclass Example:\n metadata = TaskMetadata(name='Example',description='Document retrieval',eval_langs=['swe-Latn'],dataset={'path':'org/data','revision':'abc'},type='Retrieval',main_score='ndcg_at_10',modalities=['text'],eval_splits=['test'],license='mit')\n")
            record, = list(s.mteb_records("mteb", root, "abc"))
            self.assertFalse(sentinel.exists())
            self.assertEqual(record["languages"], ["sv"])
            self.assertEqual(record["metrics"], ["ndcg_at_10"])

    def test_tar_skips_traversal_links_and_large_assets(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            archive = root / "source.tar"
            with tarfile.open(archive, "w") as tar:
                for name in ("repo/ok.py", "repo/_default_template_yaml", "repo/../../escaped.py", "repo/data.bin"):
                    info = tarfile.TarInfo(name)
                    content = b"pass\n"
                    info.size = len(content)
                    tar.addfile(info, io.BytesIO(content))
                link = tarfile.TarInfo("repo/link.py")
                link.type, link.linkname = tarfile.SYMTYPE, "/etc/passwd"
                tar.addfile(link)
            s.read_archive(archive, root / "out")
            self.assertEqual({p.name for p in (root / "out").iterdir()}, {"ok.py", "_default_template_yaml"})


class ShippedSnapshotTests(unittest.TestCase):
    def test_every_shipped_snapshot_is_valid_and_ids_are_unique(self):
        seen = set()
        for path in b.snapshot_files([b.BUNDLED]):
            manifest, records = b.read_snapshot(path)
            self.assertGreater(len(records), 0)
            self.assertTrue(manifest["metadata_license"])
            for record in records:
                self.assertNotIn(record["id"], seen)
                seen.add(record["id"])
                self.assertTrue(record["source_url"].startswith("https://"))
                self.assertIn(record["kind"], ("implementation", "suite", "scenario", "benchmark", "dataset", "leaderboard", "environment", "arena"))


if __name__ == "__main__":
    unittest.main()
