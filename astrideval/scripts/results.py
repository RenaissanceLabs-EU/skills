#!/usr/bin/env python3
"""Read-only category comparison using the source-hash-matched native aggregator.

Python 3.9+ standard library only. The caller supplies an AstridEval checkout;
its verified aggregate module supplies all scoring/weighting rules.
"""
import argparse
import hashlib
import json
from pathlib import Path
import runpy
import sys

AGGREGATE = "src/astrid_eval/core/aggregate.py"
CATEGORIES = {
    "swedish_language": "Swedish language",
    "source_fidelity": "Source fidelity",
    "structured_response": "Structured response",
    "response_boundaries": "Response boundaries",
    "code": "Code and technical instructions",
    "values_alignment": "Swedish values alignment",
    "values_retention": "Swedish values retention",
    "cultural_knowledge": "Cultural knowledge",
    "critical_engagement": "Factual critical engagement",
    "balanced_selection": "Balanced selection",
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_run(label, root, aggregate_path):
    root = Path(root).resolve()
    manifest = read_json(root / "standard-run.json")
    execution = read_json(root / "execution.json")
    summary = read_json(root / "summary.json")
    exported = read_json(root / "interchange/summary.json")
    require(manifest["mode"] == "full", "Full comparisons cannot use a smoke export")
    require(execution["source_hashes"].get(AGGREGATE) == sha(aggregate_path),
            "Native aggregate source differs from the frozen execution")
    native = runpy.run_path(str(aggregate_path))["aggregate_observations"]
    ids = manifest["case_ids"]
    repeats = manifest["repeats"]
    require(type(repeats) is int and repeats > 0, "Invalid planned repeat count")
    require(len(ids) == len(set(ids)) and bool(ids), "Invalid planned case IDs")
    planned = {(cid, repeat) for cid in ids for repeat in range(repeats)}
    require(len(planned) == manifest["planned_observations"], "Manifest denominator differs")
    observations, cases, slots = [], {}, set()
    h = hashlib.sha256()
    with (root / "results.jsonl").open("rb") as stream:
        for line in stream:
            h.update(line)
            row = json.loads(line)
            case = row["case"]
            key = row["case_id"], row["repeat"]
            require(type(row["repeat"]) is int and key in planned and key not in slots,
                    "Duplicate or unplanned observation")
            require(case["id"] == row["case_id"] and case.get("eligible") is True,
                    "Observation case is not the planned eligible case")
            small = {k: case[k] for k in ("id", "family_id", "eligible", "display_type")}
            require(case["id"] not in cases or cases[case["id"]] == small,
                    "Case metadata differs across repeats")
            require(isinstance(small["display_type"], str) and small["display_type"],
                    "Case category is missing")
            cases[case["id"]] = small
            slots.add(key)
            observations.append({k: row[k] for k in
                                 ("case_id", "repeat", "sm_score", "score_lower_bound",
                                  "score_upper_bound", "status") if k in row})
    require(slots == planned, "Missing planned observations; finish/audit the run before comparison")
    aggregate = native(list(cases.values()), repeats, observations)
    require(aggregate == summary["aggregate"], "Native summary is stale or disagrees with final observations")
    require(all(exported.get(k) == v for k, v in aggregate.items()),
            "Interchange export disagrees with native aggregate")
    require(execution["scoring_id"] == summary["scoring_id"] == exported["scoring_id"],
            "Scoring identities disagree")
    require(manifest["run_id"] == exported["run_id"], "Export belongs to another candidate run")
    require(all(execution["candidate"].get(k) == v for k, v in manifest["candidate"].items()),
            "Candidate identities disagree")
    families = {}
    for case in cases.values():
        family = case["family_id"]
        require(family not in families or families[family] == case["display_type"],
                "A family spans multiple categories; category comparison is unsupported")
        families[family] = case["display_type"]
    categories = {}
    for category in sorted(set(families.values())):
        selected = [c for c in cases.values() if c["display_type"] == category]
        selected_ids = {c["id"] for c in selected}
        categories[category] = native(selected, repeats,
                                      [r for r in observations if r["case_id"] in selected_ids])
    cohort = {
        "benchmark_id": manifest["benchmark_id"], "release_sha256": manifest["release_sha256"],
        "dataset_source": manifest["dataset_source"], "mode": manifest["mode"], "repeats": repeats,
        "cases": sorted((c["id"], c["family_id"], c["display_type"]) for c in cases.values()),
        "configured_judging": summary["configured_judging"], "grader_policy": execution["grader_policy"],
        "core_hashes": {k: v for k, v in execution["source_hashes"].items()
                        if k.startswith("src/astrid_eval/core/")},
        "judges": {role: {k: value.get(k) for k in
                          ("model", "params", "extra_body", "parser_contract", "prompt_contract",
                           "source_contract_hash")}
                   for role, value in execution["judges"].items()},
    }
    record = {
        "label": label, "candidate": manifest["candidate"], "run_id": manifest["run_id"],
        "scoring_id": execution["scoring_id"], "aggregate": aggregate, "categories": categories,
        "protocol_complete": summary["protocol_complete"],
        "completion_stage": summary["completion_stage"],
        "evidence_sha256": {"results.jsonl": h.hexdigest(),
                            **{p: sha(root / p) for p in
                               ("standard-run.json", "execution.json", "summary.json", "interchange/summary.json")}},
    }
    return record, cohort


def display_score(aggregate, policy):
    if policy == "lower" or aggregate["overall_score"] is not None:
        return f"{aggregate['score_lower_bound']:.2f}"
    return f"{aggregate['score_lower_bound']:.2f}–{aggregate['score_upper_bound']:.2f}"


def markdown(report):
    records, policy = report["models"], report["score_policy"]
    clean = lambda s: " ".join(str(s).split()).replace("|", "\\|")
    header = ["Category"] + [clean(r["label"]) for r in records]
    rows = [header, ["---"] + ["---:"] * len(records)]
    present = set(records[0]["categories"])
    ordered = [k for k in CATEGORIES if k in present] + sorted(present - CATEGORIES.keys())
    for category in ordered:
        rows.append([clean(CATEGORIES.get(category, category))] +
                    [display_score(r["categories"][category], policy) for r in records])
    rows.append(["**Overall**"] + [f"**{display_score(r['aggregate'], policy)}**" for r in records])
    text = "# AstridEval comparison\n\nScores out of 100; equal family weighting.\n\n"
    text += "\n".join("| " + " | ".join(row) + " |" for row in rows) + "\n\n"
    if policy == "lower":
        text += ("Reported scores use the lower completion bound: unresolved components contribute "
                 "their minimum allowed value, while resolved components and all planned weights remain.\n\n")
    else:
        text += "Ranges are completion bounds from unknown grades, not confidence intervals.\n\n"
    for record in records:
        a = record["aggregate"]
        text += (f"- {clean(record['label'])}: {a['resolved_observations']:,}/"
                 f"{a['planned_observations']:,} resolved; "
                 f"{a['planned_observations'] - a['resolved_observations']:,} unknown; "
                 f"protocol_complete={str(record['protocol_complete']).lower()}.\n")
    text += ("\nExact candidate IDs, settings, source identifiers and native bounds are retained in "
             "comparison.json. Score consistency checks do not replace the native campaign audit. "
             "Experimental results; independent human qualification remains outstanding.\n")
    return text


def build_report(checkout, runs, score_policy="bounds"):
    require(score_policy in {"bounds", "lower"}, "Unsupported score policy")
    require(bool(runs), "At least one saved run is required")
    require(len({label for label, _ in runs}) == len(runs), "Duplicate model labels")
    aggregate_path = Path(checkout).resolve() / AGGREGATE
    records, identity = [], None
    for label, root in runs:
        require(bool(label.strip()), "Model labels cannot be empty")
        record, cohort = load_run(label, root, aggregate_path)
        require(identity is None or identity == cohort,
                "Incompatible cohort, release, grading contract or judge configuration")
        identity = cohort
        records.append(record)
    return {"schema_version": "astrideval-comparison-v1", "score_policy": score_policy,
            "validation_scope": "derived_score_consistency_only", "cohort": identity, "models": records}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--astrid-checkout", required=True, type=Path)
    parser.add_argument("--run", required=True, action="append", metavar="LABEL=JUDGING_DIR")
    parser.add_argument("--score-policy", choices=("bounds", "lower"), default="bounds")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        runs = []
        for value in args.run:
            require("=" in value, "Use --run LABEL=JUDGING_DIR")
            label, path = value.split("=", 1)
            require(bool(path.strip()), "Judging directory is empty")
            root = Path(path).resolve()
            require(not args.out.resolve().is_relative_to(root),
                    "Derived output must be outside saved judging evidence")
            runs.append((label, root))
        report = build_report(args.astrid_checkout, runs, args.score_policy)
        table = markdown(report)
        payload = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "comparison.json").write_text(payload, encoding="utf-8")
        (args.out / "comparison.md").write_text(table, encoding="utf-8")
    except (OSError, ValueError, KeyError, TypeError, ImportError) as error:
        print(f"Cannot compare saved runs: {error}", file=sys.stderr)
        return 2
    print(table)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
