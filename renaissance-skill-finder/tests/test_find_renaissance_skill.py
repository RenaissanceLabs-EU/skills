"""Unit tests for find_renaissance_skill.py (offline, standard-library only)."""

from __future__ import annotations

import contextlib
import io
import json
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
import find_renaissance_skill as finder


SAMPLE_CATALOG = {
    "generated": "2026-12-15",
    "count": 3,
    "skills": [
        {
            "name": "astrideval",
            "title": "AstridEval",
            "tagline": "Run and safely resume Swedish model evaluations with the native AstridEval runner.",
            "description": "Evaluate language models on Swedish tasks with traceable category scores.",
            "category": "Evaluation & Trust",
            "url": "https://skills.renaissancelabs.eu/skill/astrideval/",
        },
        {
            "name": "hf-dataset-search",
            "title": "Hugging Face dataset search",
            "tagline": "Search metadata for every public dataset on the Hugging Face Hub.",
            "description": "Local metadata search by meaning, keyword, or SQL without downloading datasets.",
            "category": "Data & Hub",
            "url": "https://skills.renaissancelabs.eu/skill/hf-dataset-search/",
        },
        {
            "name": "tt-text-judge",
            "title": "TT Text Judge",
            "tagline": "Traceable LLM-as-judge evaluator for Swedish text against TT-språket.",
            "description": "Deterministic rubric scoring Swedish writing quality against 30 TT-språket rules.",
            "category": "Evaluation & Trust",
            "url": "https://skills.renaissancelabs.eu/skill/tt-text-judge/",
        },
    ],
}


class FindRenaissanceSkillTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.catalog_path = os.path.join(self._tmp.name, "skills.json")
        with open(self.catalog_path, "w", encoding="utf-8") as fh:
            json.dump(SAMPLE_CATALOG, fh)
        self.catalog_url = f"file://{self.catalog_path}"

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_tokenize_supports_nordic_characters(self) -> None:
        self.assertIn("språket", finder.tokenize("TT-språket"))

    def test_exact_name_ranks_first(self) -> None:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = finder.main(["--url", self.catalog_url, "--query", "astrideval", "--json"])
        self.assertEqual(rc, 0)
        data = json.loads(buf.getvalue())
        self.assertEqual(data["skills"][0]["name"], "astrideval")

    def test_category_filter(self) -> None:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = finder.main(["--url", self.catalog_url, "--category", "data & hub", "--json"])
        self.assertEqual(rc, 0)
        data = json.loads(buf.getvalue())
        self.assertEqual([s["name"] for s in data["skills"]], ["hf-dataset-search"])

    def test_list_returns_all(self) -> None:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = finder.main(["--url", self.catalog_url, "--list", "--json"])
        self.assertEqual(rc, 0)
        data = json.loads(buf.getvalue())
        self.assertEqual(data["matched_count"], 3)

    def test_unreachable_catalog_returns_exit_2(self) -> None:
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            rc = finder.main(["--url", "file:///nonexistent/path/skills.json", "--list"])
        self.assertEqual(rc, 2)
        self.assertIn("ERROR:", err.getvalue())


if __name__ == "__main__":
    unittest.main()
