#!/usr/bin/env python3
"""Reproducible retrieval ablation over a small, human-authored regression set.

Compares candidate retrieval alone with evaluation-purpose reranking on the SAME
catalog. Labels describe relevant evaluations, not universal benchmark quality.
"""
import argparse
import json
from pathlib import Path
import sys

import benchmarks as b


def evaluate(con, cases, semantic=False):
    rows = []
    for case in cases:
        expected = {name.casefold() for name in case["relevant"]}
        variants = {}
        for label, raw in (("baseline", True), ("purpose_ranked", False)):
            result = b.search(con, case["query"], semantic=semantic, limit=10, _raw_rank=raw)
            records = result["records"]
            relevant = [i + 1 for i, r in enumerate(records) if r["name"].casefold() in expected or r.get("evaluation", {}).get("family", "").casefold() in expected or (case.get("required_language") and case["required_language"] in r.get("languages", []))]
            role_errors = sum(1 for r in records[:3] if case.get("target") and r.get("evaluation", {}).get("target") and r["evaluation"]["target"] != case["target"])
            variants[label] = {"first_relevant_rank": min(relevant) if relevant else None, "hit_at_3": bool(relevant and min(relevant) <= 3), "reciprocal_rank_at_10": 1 / min(relevant) if relevant else 0, "target_mismatches_at_3": role_errors, "top_3": [r["name"] for r in records[:3]]}
        rows.append({"query": case["query"], "split": case["split"], **variants})
    summary = {}
    for variant in ("baseline", "purpose_ranked"):
        summary[variant] = {"cases": len(rows), "hit_at_3": sum(r[variant]["hit_at_3"] for r in rows) / len(rows), "mrr_at_10": sum(r[variant]["reciprocal_rank_at_10"] for r in rows) / len(rows), "target_mismatches_at_3": sum(r[variant]["target_mismatches_at_3"] for r in rows)}
    return {"mode": "hybrid" if semantic else "lexical", "summary": summary, "cases": rows, "limits": "Small authored regression/paraphrase set, not independently labeled comprehensive relevance judgments or a calibrated guarantee. Baseline uses the same enriched catalog, isolating the ranking change."}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--db", type=Path, default=b.DEFAULT_DB)
    p.add_argument("--cases", type=Path, default=Path(__file__).resolve().parents[1] / "tests/retrieval_cases.json")
    p.add_argument("--semantic", action="store_true")
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    con = b.ensure(args.db)
    try:
        report = evaluate(con, json.loads(args.cases.read_text()), args.semantic)
    finally:
        con.close()
    if args.output:
        args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({"mode": report["mode"], "summary": report["summary"], "failures": [r for r in report["cases"] if not r["purpose_ranked"]["hit_at_3"]]}, ensure_ascii=False, indent=2))
    return 0 if all(r["purpose_ranked"]["hit_at_3"] for r in report["cases"] if r["split"] != "control") else 1


if __name__ == "__main__":
    raise SystemExit(main())
