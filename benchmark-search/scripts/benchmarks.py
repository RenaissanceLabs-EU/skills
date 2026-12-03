#!/usr/bin/env python3
"""Search the world's benchmark registries locally. Python 3.9+, no core dependencies."""
import argparse
import csv
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import re
import sqlite3
import sys
import tempfile

from registry_sources import SOURCES, derive, language, norm, now, refresh, slug, write_snapshot
from retrieval_intent import all_profiles, annotate, curated_data, infer_evaluation, interpret, profile_digest, rerank

ROOT = Path(__file__).resolve().parents[1]
BUNDLED = ROOT / "assets" / "sources"
DEFAULT_DB = Path(os.environ.get("BENCHMARK_DB", str(Path(os.environ.get("XDG_CACHE_HOME", str(Path.home() / ".cache"))) / "renaissance-benchmarks" / "benchmarks.db")))
SCHEMA_VERSION = 3
STOP = set("a an the and or for of to in on with how what which best benchmark benchmarks evaluate evaluation evaluating test tests model models llm llms find me can i my we our use using need want suitable".split())
EXPANSIONS = {
    "sv": ["swedish", "swe"], "swedish": ["sv", "swe"],
    "en": ["english", "eng"], "english": ["en", "eng"],
    "zh": ["chinese", "zho"], "chinese": ["zh", "zho"],
    "math": ["mathematics", "mathematical", "arithmetic"], "mathematics": ["math", "mathematical"],
    "coding": ["programming", "code", "software"], "code": ["coding", "programming"],
    "agents": ["agent", "agentic", "tool", "browser"], "agent": ["agents", "agentic"],
    "retrieval": ["embedding", "embeddings", "reranking"], "embeddings": ["embedding", "retrieval", "similarity"],
    "safety": ["harmful", "toxicity", "jailbreak", "robustness"],
    "vision": ["visual", "image", "vqa"], "audio": ["speech", "asr", "acoustic"],
    "medical": ["clinical", "biomedical", "health"],
    "reasoning": ["logical", "logic", "deduction"],
    "multilingual": ["translation", "crosslingual"],
}


def connect(path):
    con = sqlite3.connect(str(path))
    con.row_factory = sqlite3.Row
    return con


def snapshot_files(directories):
    """Later directories override earlier snapshots source-by-source."""
    found = {}
    for directory in directories:
        for path in sorted(Path(directory).glob("*.jsonl.gz")):
            found[path.name[:-9]] = path
    return list(found.values())


def read_snapshot(path):
    manifest_path = path.with_name(path.name[:-9] + ".json")
    if not manifest_path.exists():
        raise ValueError("Missing source manifest for " + str(path))
    manifest = json.loads(manifest_path.read_text())
    packed = path.read_bytes()
    if hashlib.sha256(packed).hexdigest() != manifest.get("snapshot_sha256"):
        raise ValueError("Snapshot checksum mismatch: " + str(path))
    records = [json.loads(line) for line in gzip.decompress(packed).decode().splitlines() if line.strip()]
    if len(records) != manifest.get("records"):
        raise ValueError("Snapshot count mismatch: " + str(path))
    for r in records:
        if not isinstance(r.get("id"), str) or not r.get("name") or r.get("source") != manifest["source"]:
            raise ValueError("Invalid record in " + str(path))
    return manifest, records


def build(db, directories):
    files = snapshot_files(directories)
    if not files:
        raise ValueError("No source snapshots found. Run refresh or supply --snapshot-dir.")
    db = Path(db)
    db.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix="benchmarks-", suffix=".db", dir=db.parent)
    os.close(fd)
    temp = Path(name)
    try:
        con = connect(temp)
        con.executescript("""
        CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
        CREATE TABLE sources (id TEXT PRIMARY KEY, manifest TEXT NOT NULL);
        CREATE TABLE benchmarks (
            rid INTEGER PRIMARY KEY, id TEXT UNIQUE NOT NULL, source TEXT NOT NULL,
            name TEXT NOT NULL, name_key TEXT NOT NULL, kind TEXT NOT NULL,
            family_hint TEXT, description TEXT, dataset_license TEXT, record TEXT NOT NULL
        );
        CREATE INDEX benchmark_source ON benchmarks(source);
        CREATE INDEX benchmark_name ON benchmarks(name_key);
        CREATE TABLE facets (rid INTEGER NOT NULL, field TEXT NOT NULL, value TEXT NOT NULL,
            PRIMARY KEY(rid,field,value));
        CREATE INDEX facet_lookup ON facets(field,value,rid);
        CREATE VIRTUAL TABLE search USING fts5(name, aliases, description, tasks, domains,
            languages, modalities, metrics, datasets, tokenize='unicode61 remove_diacritics 2');
        """)
        counts = {}
        profiles = all_profiles()
        for path in files:
            manifest, records = read_snapshot(path)
            con.execute("INSERT INTO sources VALUES (?,?)", (manifest["source"], json.dumps(manifest, ensure_ascii=False)))
            counts[manifest["source"]] = len(records)
            for record in records:
                r = derive(annotate(record.copy(), profiles))
                r["retrieved_at"] = manifest["retrieved_at"]
                r["source_snapshot_sha256"] = manifest["snapshot_sha256"]
                r["source_is_archive"] = bool(manifest.get("archive"))
                r["source_revision"] = manifest.get("revision") or r.get("source_revision")
                cur = con.execute("INSERT INTO benchmarks(id,source,name,name_key,kind,family_hint,description,dataset_license,record) VALUES (?,?,?,?,?,?,?,?,?)", (r["id"], r["source"], r["name"], norm(r["name"]), r["kind"], r.get("family_hint"), r.get("description", ""), r.get("dataset_license"), json.dumps(r, ensure_ascii=False)))
                rid = cur.lastrowid
                for field in ("tasks", "domains", "languages", "modalities", "metrics", "dataset_ids", "inferred_languages", "inferred_modalities"):
                    for val in r.get(field, []):
                        if isinstance(val, str):
                            con.execute("INSERT OR IGNORE INTO facets VALUES (?,?,?)", (rid, field, val.casefold()))
                ev = infer_evaluation(r)
                for capability in ev.get("capabilities", []):
                    con.execute("INSERT OR IGNORE INTO facets VALUES (?,?,?)", (rid, "evaluation_capabilities", capability))
                if ev.get("target"):
                    con.execute("INSERT OR IGNORE INTO facets VALUES (?,?,?)", (rid, "evaluation_target", ev["target"]))
                from urllib.parse import urlsplit
                for url in r.get("catalog_memberships", []):
                    con.execute("INSERT OR IGNORE INTO facets VALUES (?,?,?)", (rid, "catalogs", urlsplit(url).netloc.casefold()))
                if r.get("commands"):
                    con.execute("INSERT INTO facets VALUES (?,?,?)", (rid, "has_commands", "yes"))
                langs = r.get("languages", []) + r.get("inferred_languages", [])
                lang_names = [name for name, code in __import__("registry_sources").LANG_CODES.items() if code in langs]
                con.execute("INSERT INTO search(rowid,name,aliases,description,tasks,domains,languages,modalities,metrics,datasets) VALUES (?,?,?,?,?,?,?,?,?,?)", (rid, r["name"], " ".join([r.get("task_name", ""), r.get("family_hint", "")] + r.get("aliases", []) + ev.get("capabilities", []) + ev.get("use_cases", [])), r.get("description", ""), " ".join(r.get("tasks", [])), " ".join(r.get("domains", [])), " ".join(langs + lang_names), " ".join(r.get("modalities", []) + r.get("inferred_modalities", [])), " ".join(r.get("metrics", [])), " ".join(r.get("dataset_ids", []))))
        for key, val in {"schema_version": SCHEMA_VERSION, "built_at": now(), "evaluation_profile_sha256": profile_digest(), "source_directories": [str(Path(x).resolve()) for x in directories]}.items():
            con.execute("INSERT INTO meta VALUES (?,?)", (key, json.dumps(val)))
        con.commit()
        integrity = con.execute("PRAGMA integrity_check").fetchone()[0]
        if integrity != "ok":
            raise ValueError("Database integrity check: " + integrity)
        con.close()
        temp.replace(db)
        return {"database": str(db), "records": sum(counts.values()), "sources": counts, "built_at": now()}
    finally:
        temp.unlink(missing_ok=True)


def ensure(db):
    if not Path(db).exists():
        build(db, [BUNDLED])
    con = connect(db)
    version = con.execute("SELECT value FROM meta WHERE key='schema_version'").fetchone()
    previous_dirs = con.execute("SELECT value FROM meta WHERE key='source_directories'").fetchone()
    dirs = json.loads(previous_dirs[0]) if previous_dirs else [str(BUNDLED)]
    profile = con.execute("SELECT value FROM meta WHERE key='evaluation_profile_sha256'").fetchone()
    stale = not version or json.loads(version[0]) != SCHEMA_VERSION or not profile or json.loads(profile[0]) != profile_digest()
    if not stale:
        expected = {}
        for path in snapshot_files(dirs):
            manifest = path.with_name(path.name[:-9] + ".json")
            if not manifest.exists():
                stale = True
                break
            data = json.loads(manifest.read_text())
            expected[data["source"]] = data
        actual = {row[0]: json.loads(row[1]) for row in con.execute("SELECT id,manifest FROM sources")}
        stale = stale or expected != actual
    if stale:
        # Preserve custom source directories on automatic migration.
        if any(not Path(d).is_dir() for d in dirs):
            con.close()
            raise ValueError("Index needs rebuilding, but an original source directory is missing. Supply its location with build --snapshot-dir.")
        con.close()
        build(db, dirs)
        con = connect(db)
    return con


def compile_query(query, match="any", expand=True):
    tokens = re.findall(r"[^\W_]+", query.casefold(), flags=re.UNICODE)
    tokens = list(dict.fromkeys(t for t in tokens if t not in STOP))[:30]
    groups = []
    for token in tokens:
        terms = [token] + (EXPANSIONS.get(token, []) if expand else [])
        groups.append("(" + " OR ".join('"' + x.replace('"', '""') + '"' for x in terms) + ")")
    if expand and match != "all":
        groups.extend('"' + capability + '"' for capability in interpret(query)["capabilities"])
    return (" AND " if match == "all" else " OR ").join(groups), tokens


def filters_sql(options):
    clauses, values = [], []
    for field in ("source", "kind"):
        vals = options.get(field) or []
        vals = vals if isinstance(vals, list) else [vals]
        if vals:
            clauses.append("b." + field + " IN (" + ",".join("?" for _ in vals) + ")")
            values.extend(vals)
    for opt, facet in (("domain", "domains"), ("lang", "languages"), ("modality", "modalities"), ("metric", "metrics"), ("task", "tasks"), ("dataset", "dataset_ids")):
        vals = options.get(opt) or []
        vals = vals if isinstance(vals, list) else [vals]
        for value in vals:
            value = language(value) if opt == "lang" else value.casefold()
            fields = [facet]
            if options.get("include_inferred") and opt in ("lang", "modality"):
                fields.append("inferred_" + facet)
            clauses.append("EXISTS (SELECT 1 FROM facets f WHERE f.rid=b.rid AND f.field IN (" + ",".join("?" for _ in fields) + ") AND f.value=?)")
            values.extend(fields + [value])
    if options.get("has_runner"):
        clauses.append("EXISTS (SELECT 1 FROM facets f WHERE f.rid=b.rid AND f.field='has_commands')")
    if options.get("exclude_archive"):
        clauses.append("b.source != 'papers-with-code'")
    if options.get("license"):
        clauses.append("lower(b.dataset_license)=?")
        values.append(options["license"].casefold())
    if options.get("target"):
        clauses.append("EXISTS (SELECT 1 FROM facets f WHERE f.rid=b.rid AND f.field='evaluation_target' AND f.value=?)")
        values.append(options["target"])
    if options.get("catalog"):
        clauses.append("EXISTS (SELECT 1 FROM facets f WHERE f.rid=b.rid AND f.field='catalogs' AND f.value=?)")
        values.append(options["catalog"].casefold())
    return clauses, values


def search(con, query="", **options):
    if options.get("semantic"):
        return hybrid_search(con, query, **options)
    expression, tokens = compile_query(query, options.get("match", "any"), not options.get("literal"))
    clauses, values = filters_sql(options)
    join = ""
    order = "b.name COLLATE NOCASE,b.id"
    order_values = []
    if expression:
        join = " JOIN search ON search.rowid=b.rid"
        clauses.insert(0, "search MATCH ?")
        values.insert(0, expression)
        order = "CASE WHEN b.name_key=? THEN 0 ELSE 1 END,bm25(search,10,7,1,3,2,2,2,1,2),b.id"
        order_values = [norm(query)]
    where = " WHERE " + " AND ".join(clauses) if clauses else ""
    base = " FROM benchmarks b" + join + where
    total = con.execute("SELECT count(*)" + base, values).fetchone()[0]
    limit = min(1000, max(1, int(options.get("limit", 20))))
    offset = max(0, int(options.get("offset", 0)))
    intent = interpret(query)
    purpose_rank = not options.get("literal") and not options.get("_raw_rank") and bool(intent["capabilities"])
    window = max(1000, offset + limit) if purpose_rank else limit
    rows = con.execute("SELECT b.record" + base + " ORDER BY " + order + " LIMIT ? OFFSET ?", values + order_values + [window, 0 if purpose_rank else offset]).fetchall()
    hits = []
    for row in rows:
        r = json.loads(row[0])
        haystack = json.dumps({k: r.get(k) for k in ("name", "description", "tasks", "domains", "languages", "dataset_ids", "family_hint")}, ensure_ascii=False).casefold()
        r["matched_terms"] = [t for t in tokens if any(x in haystack for x in [t] + EXPANSIONS.get(t, []))]
        hits.append(r)
    if purpose_rank:
        hits, intent = rerank(hits, query, options.get("target"))
        hits = hits[offset:offset + limit]
    return {"query": query, "query_intent": intent, "search_method": ("SQLite FTS5 BM25 with synonym expansion and evaluation-purpose reranking" if purpose_rank else "SQLite FTS5 BM25 with explicit synonym expansion") if not options.get("literal") else "SQLite FTS5 BM25 without expansion", "candidate_window_limited": total > window if purpose_rank else False, "match": options.get("match", "any"), "total": total, "offset": offset, "returned": len(hits), "records": hits, "coverage_note": "Registry records include configurations and suites; counts are not counts of unique worldwide benchmarks. Unknown language/modality metadata is excluded by strict filters."}


def hybrid_search(con, query, **options):
    from semantic_index import rank
    if not query.strip():
        raise ValueError("Semantic search requires a query.")
    clauses, values = filters_sql(options)
    where = " WHERE " + " AND ".join(clauses) if clauses else ""
    allowed = {r[0] for r in con.execute("SELECT b.rid FROM benchmarks b" + where, values)}
    # Dense retrieval must honor an explicitly requested all-terms constraint too.
    if options.get("match") == "all":
        expression, _ = compile_query(query, "all", not options.get("literal"))
        if expression:
            allowed.intersection_update(row[0] for row in con.execute("SELECT rowid FROM search WHERE search MATCH ?", (expression,)))
    db = con.execute("PRAGMA database_list").fetchone()[2]
    dense, metadata = rank(con, db, query, allowed, 1000)
    minimum = float(options.get("min_similarity", 0.15))
    dense = [(rid, score) for rid, score in dense if score >= minimum]
    lexical = search(con, query, **{**options, "semantic": False, "_raw_rank": True, "limit": 1000, "offset": 0})
    by_id = {row[1]: row[0] for row in con.execute("SELECT rid,id FROM benchmarks")}
    scores, similarities = {}, {}
    for i, (rid, score) in enumerate(dense):
        scores[rid] = 1 / (60 + i + 1)
        similarities[rid] = score
    for i, record in enumerate(lexical["records"]):
        rid = by_id[record["id"]]
        scores[rid] = scores.get(rid, 0) + 1 / (60 + i + 1)
    ranked = sorted(scores, key=lambda rid: (-scores[rid], rid))
    offset = max(0, int(options.get("offset", 0)))
    limit = min(1000, max(1, int(options.get("limit", 20))))
    records = []
    lexical_matches = {r["id"]: r.get("matched_terms", []) for r in lexical["records"]}
    for rid in ranked:
        r = json.loads(con.execute("SELECT record FROM benchmarks WHERE rid=?", (rid,)).fetchone()[0])
        r["matched_terms"] = lexical_matches.get(r["id"], [])
        r["retrieval"] = {"rrf_score": scores[rid], "cosine_similarity": similarities.get(rid), "calibrated_probability": None}
        records.append(r)
    intent = interpret(query)
    if not options.get("literal") and not options.get("_raw_rank"):
        records, intent = rerank(records, query, options.get("target"), {r["id"]: r["retrieval"]["rrf_score"] for r in records})
    # Fusion must not displace an exact identity query with a near-name variant.
    records.sort(key=lambda r: norm(r["name"]) != norm(query))
    records = records[offset:offset + limit]
    return {"query": query, "query_intent": intent, "search_method": "hybrid BM25 + local model2vec dense retrieval, reciprocal-rank fusion k=60, evaluation-purpose reranking", "embedding_model": metadata["model"], "eligible_records": len(allowed), "total": len(ranked), "returned": len(records), "offset": offset, "candidate_window_limited": len(allowed) > 1000, "records": records, "coverage_note": "Ranking fuses up to 1000 lexical and 1000 dense candidates after hard filters. Purpose scoring matches declared/annotated evaluation capabilities and distinguishes generators from detectors. Scores are not calibrated probabilities or universal benchmark quality ratings."}


def compatibility(record, interface):
    if not interface:
        return "unspecified", "No model interface supplied."
    source = record["source"]
    output = record.get("protocol", {}).get("output_type")
    if source == "mteb":
        return ("compatible", "MTEB embedding task metadata.") if interface == "embedding" else ("incompatible", "MTEB uses an embedding/retrieval model interface.")
    if interface == "embedding" and source in ("lm-eval", "lmms-eval", "inspect", "opencompass"):
        return "incompatible", "This implementation targets generative/log-likelihood model adapters."
    if source == "lm-eval" and output in ("multiple_choice", "loglikelihood", "loglikelihood_rolling"):
        return ("compatible", "Task requires likelihood scoring; supplied interface supports it.") if interface == "loglikelihood" else ("incompatible", "Task requires log-likelihood scoring, not a completion-only interface.")
    if source == "lm-eval" and output == "generate_until":
        if interface == "text-generation":
            return "compatible", "Task declares text generation; inspect prompting and model adapter."
        return "unknown", "Task declares text generation; supplied interface needs adapter review."
    if source == "lmms-eval" and interface in ("text-generation", "loglikelihood"):
        return "unknown", "Multimodal evaluation framework: verify required input modalities before using a text-only model."
    return "unknown", "Insufficient explicit interface metadata. Read primary documentation."


def route(con, query, interface=None, beam=3, strict_types=False, **options):
    """Typed, multi-branch retrieval inspired by the One Model router, without borrowed confidence."""
    if interface and interface not in ("text-generation", "loglikelihood", "embedding", "multimodal", "agent"):
        raise ValueError("Unsupported model interface")
    if not 1 <= int(beam) <= 10:
        raise ValueError("beam must be between 1 and 10")
    wanted = min(1000, max(1, int(options.get("limit", 10))))
    results = search(con, query, **{**options, "limit": 1000, "offset": 0})
    candidates, rejected, unknown = [], [], 0
    for r in results["records"]:
        state, reason = compatibility(r, interface)
        r["compatibility"] = {"status": state, "reason": reason}
        if state == "incompatible" or (strict_types and state != "compatible"):
            rejected.append({"id": r["id"], "reason": reason})
            continue
        unknown += int(state == "unknown")
        candidates.append(r)
    candidates.sort(key=lambda r: r["compatibility"]["status"] != "compatible")
    domain_scores = {}
    explicit = set(derive({"name": query}).get("domains", []))
    for i, r in enumerate(candidates[:100]):
        for domain in r.get("domains", []):
            domain_scores[domain] = domain_scores.get(domain, 0) + 1 / (i + 1)
    branches = sorted(domain_scores, key=lambda d: (d not in explicit, -domain_scores[d], d))[:int(beam)]
    # Keep one representative per branch first; then fill by retrieval rank.
    chosen, used = [], set()
    for branch in branches:
        candidate = next((r for r in candidates if branch in r.get("domains", []) and family_key(r) not in used), None)
        if candidate:
            used.add(family_key(candidate))
            chosen.append(candidate)
            if len(chosen) == wanted:
                break
    for r in candidates:
        if len(chosen) >= wanted:
            break
        if family_key(r) not in used:
            used.add(family_key(r))
            chosen.append(r)
    return {"query": query, "abstain": not bool(chosen), "abstention_reason": "No catalog evidence survived retrieval and interface constraints." if not chosen else None, "calibrated_confidence": None,
            "routing_trace": {"gate_0": {"interface": interface, "strict_types": strict_types, "rejected_records": len(rejected), "unknown_compatibility_retained": unknown}, "gate_1": {"domain_beam": branches, "beam_width": beam, "basis": "query domain cues and reciprocal-rank votes; heuristic, not a trained classifier"}, "gate_2": {"method": results["search_method"], "candidate_window": len(results["records"]), "total_retrieval_matches": results["total"]}},
            "records": chosen, "returned": len(chosen), "total": results["total"], "rejection_examples": rejected[:10], "limits": ["Compatibility checks cover explicitly known interface mismatches; unknown metadata does not establish suitability.", "The router has not been calibrated on independently labeled benchmark-selection queries. Abstention currently detects absence of supporting candidates, not all out-of-distribution requests.", "No logarithmic end-to-end complexity claim: FTS is indexed, but optional dense retrieval scans the local embedding matrix."]}


def show(con, identifier):
    row = con.execute("SELECT record FROM benchmarks WHERE id=?", (identifier,)).fetchone()
    if row:
        return json.loads(row[0])
    rows = con.execute("SELECT record FROM benchmarks WHERE name_key=? ORDER BY source,id", (norm(identifier),)).fetchall()
    if len(rows) == 1:
        return json.loads(rows[0][0])
    if rows:
        raise ValueError("Ambiguous name. Use an exact source-qualified ID:\n" + "\n".join(json.loads(r[0])["id"] for r in rows[:30]))
    raise ValueError("Unknown benchmark ID or exact name: " + identifier + ". Use search first.")


def stats(con, by=None, **options):
    clauses, values = filters_sql(options)
    where = " WHERE " + " AND ".join(clauses) if clauses else ""
    total = con.execute("SELECT count(*) FROM benchmarks b" + where, values).fetchone()[0]
    sources = [json.loads(row[0]) for row in con.execute("SELECT manifest FROM sources ORDER BY id")]
    result = {"records": total, "sources": sources, "schema_version": SCHEMA_VERSION, "coverage_note": "Open-ended registry federation, not an exhaustive census. Source retrieval time does not establish benchmark publication date or current validity."}
    if by:
        if by in ("source", "kind", "dataset_license"):
            rows = con.execute("SELECT coalesce(b." + by + ",'unknown') AS value,count(*) AS records FROM benchmarks b" + where + " GROUP BY 1 ORDER BY 2 DESC,1", values)
        else:
            field = {"domain": "domains", "language": "languages", "modality": "modalities", "metric": "metrics", "task": "tasks", "catalog": "catalogs"}.get(by)
            if not field:
                raise ValueError("Unsupported stats facet")
            condition = " AND " if clauses else " WHERE "
            rows = con.execute("SELECT f.value,count(DISTINCT b.rid) AS records FROM benchmarks b JOIN facets f ON f.rid=b.rid" + where + condition + "f.field=? GROUP BY f.value ORDER BY records DESC,f.value", values + [field])
        result["groups"] = [dict(x) for x in rows]
    return result


def family_key(r):
    # Diversity heuristic only. Never presented as authoritative entity resolution.
    return norm(r.get("evaluation", {}).get("family") or r.get("family_hint") or r["name"])


def plan(con, query, capabilities=None, **options):
    capabilities = list(dict.fromkeys(capabilities or []))
    unknown = [x for x in capabilities if x not in __import__("registry_sources").DOMAIN_RULES]
    if unknown:
        raise ValueError("Unknown capabilities: " + ", ".join(unknown) + ". Run stats --by domain for observed domains.")
    requested = set(capabilities)
    limit = min(30, max(1, int(options.get("limit", 6))))
    candidates = search(con, query, **{**options, "limit": 1000, "offset": 0})
    pool = list(candidates["records"])
    if not options.get("kind"):
        pool = [r for r in pool if r["kind"] not in ("dataset", "leaderboard") or r.get("evaluation")]
    # Capabilities are coverage requests, not a requirement that every result covers all.
    if requested:
        pool = [r for r in pool if requested.intersection(r.get("domains", []))]
    chosen, families, covered, rank = [], set(), set(), {r["id"]: i for i, r in enumerate(pool)}
    while pool and len(chosen) < limit:
        def score(r):
            fresh_domains = (set(r.get("domains", [])) & requested) - covered
            evidence = r.get("domain_evidence", {})
            support = sum(2 if set(evidence.get(d, [])).intersection({"name", "tasks", "evaluation"}) else 0.25 for d in fresh_domains)
            if r.get("source_is_secondary"):
                support *= 0.5
            return (support, 1 / (1 + rank[r["id"]]), bool(r.get("commands")), not r.get("source_is_archive"))
        best = max(pool, key=score)
        pool.remove(best)
        family = family_key(best)
        if family in families:
            continue
        if best.get("protocol", {}).get("superseded_by"):
            continue
        families.add(family)
        covered.update(set(best.get("domains", [])) & requested)
        selected = best.copy()
        selected["selection_reason"] = {"matched_terms": best.get("matched_terms", []), "requested_capabilities": sorted(set(best.get("domains", [])) & requested), "has_command_evidence": bool(best.get("commands")), "ranking_explanation": best.get("ranking_explanation"), "family_diversity_basis": "normalized upstream family hint; heuristic, not verified equivalence"}
        chosen.append(selected)
    return {"query": query, "status": "draft; validate primary documentation before execution", "requested_capabilities": capabilities, "covered_capabilities": sorted(covered), "uncovered_capabilities": sorted(requested - covered), "candidate_records_considered": len(candidates["records"]), "candidate_records_total": candidates["total"], "candidate_window_limited": candidates["total"] > len(candidates["records"]), "benchmarks": chosen,
            "required_protocol_fields": ["model ID and immutable revision", "framework revision", "dataset revision, config and evaluation split", "prompt/chat template and few-shot examples", "decoding settings, token budget and samples per task", "tools, sandbox and judge model where applicable", "metric, scorer revision and answer extraction", "per-item outputs, confidence intervals and repeated runs where appropriate"],
            "interpretation": ["Selection uses query relevance, inferred domain coverage, command availability and family diversity. It is not a validated measure of benchmark quality or independence.", "A published command is evidence of an integration, not proof it will run in your environment. No benchmark or model code has been executed.", "Include a private task-specific holdout and check train/evaluation overlap; public benchmark scores alone do not establish deployment suitability."]}


def readonly_sql(db, query):
    con = sqlite3.connect(Path(db).resolve().as_uri() + "?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA query_only=ON")
    def authorize(action, arg1, arg2, database, trigger):
        allowed = {sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_RECURSIVE}
        if action == sqlite3.SQLITE_FUNCTION:
            return sqlite3.SQLITE_DENY if (arg2 or "").lower() in ("load_extension", "writefile", "readfile") else sqlite3.SQLITE_OK
        return sqlite3.SQLITE_OK if action in allowed else sqlite3.SQLITE_DENY
    con.set_authorizer(authorize)
    import time
    started = time.monotonic()
    con.set_progress_handler(lambda: int(time.monotonic() - started > 10), 10000)
    try:
        rows = con.execute(query).fetchmany(1001)
        return {"rows": [dict(r) for r in rows[:1000]], "truncated": len(rows) > 1000}
    finally:
        con.close()


def import_records(path, source, output):
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,62}", source) or source in SOURCES:
        raise ValueError("Use a new lowercase source name (not a built-in registry).")
    rows = []
    for line in Path(path).read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if not isinstance(r, dict) or not isinstance(r.get("name"), str) or not r["name"].strip() or not isinstance(r.get("source_url"), str) or not r["source_url"].startswith(("https://", "http://")):
            raise ValueError("Each record requires a name and a primary source_url.")
        key = r.get("key") or slug(r["name"])
        if not isinstance(key, str) or not key or len(key) > 1024:
            raise ValueError("Record key must be a nonempty string of at most 1024 characters.")
        r.update({"id": source + ":" + key, "key": key, "source": source, "kind": r.get("kind", "benchmark")})
        if r["kind"] not in ("benchmark", "implementation", "suite", "scenario", "candidate", "dataset", "leaderboard", "environment", "arena"):
            raise ValueError("Unsupported record kind")
        for field in ("tasks", "languages", "modalities", "metrics", "dataset_ids", "splits", "paper_urls", "commands", "aliases"):
            r.setdefault(field, [])
            if not isinstance(r[field], list):
                raise ValueError(field + " must be a list")
        for field in ("tasks", "languages", "modalities", "metrics", "dataset_ids", "splits", "paper_urls", "aliases"):
            if any(not isinstance(x, str) for x in r[field]):
                raise ValueError(field + " must contain strings")
        r.setdefault("description", "")
        r.setdefault("protocol", {})
        r.setdefault("dataset_license", None)
        r.setdefault("metadata_license", "unknown")
        if not isinstance(r["description"], str) or not isinstance(r["protocol"], dict) or not isinstance(r["metadata_license"], str) or not (r["dataset_license"] is None or isinstance(r["dataset_license"], str)):
            raise ValueError("Invalid description, protocol or license field type.")
        if "evaluation" in r:
            ev = r["evaluation"]
            if not isinstance(ev, dict) or ev.get("target") not in (None, "generator", "detector", "retriever"):
                raise ValueError("evaluation must describe a generator, detector, retriever or unknown target.")
            for field in ("capabilities", "use_cases", "caveats", "evidence"):
                if not isinstance(ev.get(field, []), list) or any(not isinstance(x, str) for x in ev.get(field, [])):
                    raise ValueError("evaluation." + field + " must be a string list.")
            for field in ("basis", "family"):
                if field in ev and not isinstance(ev[field], str):
                    raise ValueError("evaluation." + field + " must be a string.")
        for cmd in r["commands"]:
            if not isinstance(cmd, dict) or not isinstance(cmd.get("template"), str) or cmd.get("status") not in ("template", "upstream-example"):
                raise ValueError("Commands require a template string and status template or upstream-example.")
            cmd.setdefault("evidence", r["source_url"])
        r.setdefault("content_sha256", hashlib.sha256(line.encode()).hexdigest())
        rows.append(derive(r))
    licenses = sorted({r["metadata_license"] for r in rows})
    return write_snapshot(source, rows, output, {"upstream": "local JSONL import", "metadata_license": ", ".join(licenses), "coverage": "User-provided records; primary source verification is the importer's responsibility."})


def emit(data, fmt="json"):
    records = data.get("records") if isinstance(data, dict) else None
    if not isinstance(records, list):
        records = data.get("benchmarks") if isinstance(data, dict) else None
    if fmt == "json" or not isinstance(records, list):
        print(json.dumps(data, ensure_ascii=False, indent=2))
    elif fmt == "jsonl":
        for row in records:
            print(json.dumps(row, ensure_ascii=False))
    elif fmt == "ids":
        for row in records:
            print(row["id"])
    elif fmt == "csv":
        writer = csv.DictWriter(sys.stdout, fieldnames=["id", "name", "source", "kind", "domains", "languages", "modalities", "metrics", "source_url"])
        writer.writeheader()
        for row in records:
            writer.writerow({k: "; ".join(row.get(k, [])) if isinstance(row.get(k), list) else row.get(k, "") for k in writer.fieldnames})
    else:
        print(f"{'NAME':38} {'SOURCE':17} {'KIND':15} DOMAINS")
        for row in records:
            print(f"{row['name'][:37]:38} {row['source']:17} {row['kind']:15} {', '.join(row.get('domains', []))}")
            print("  " + row["id"])
        print(f"\n{len(records)} shown / {data.get('total', len(records))} matching registry records")


def mcp_server(con):
    """Read-only MCP stdio server using newline-delimited JSON-RPC, protocol 2024-11-05."""
    common = {"query": {"type": "string"}, "limit": {"type": "integer", "minimum": 1, "maximum": 1000}, "source": {"type": "array", "items": {"type": "string"}}, "domain": {"type": "array", "items": {"type": "string"}}, "lang": {"type": "array", "items": {"type": "string"}}, "modality": {"type": "array", "items": {"type": "string"}}, "has_runner": {"type": "boolean"}, "exclude_archive": {"type": "boolean"}, "include_inferred": {"type": "boolean"}, "semantic": {"type": "boolean"}, "target": {"type": "string", "enum": ["generator", "detector", "retriever"]}, "catalog": {"type": "string", "enum": ["benchmarks.ml", "evals.ml"]}}
    definitions = [
        {"name": "search_benchmarks", "description": "Search local benchmark metadata. Returns evidence URLs, source retrieval dates and protocol details. Counts include variants.", "inputSchema": {"type": "object", "properties": common, "additionalProperties": False}},
        {"name": "get_benchmark", "description": "Get a benchmark by exact source-qualified ID, or an unambiguous exact name.", "inputSchema": {"type": "object", "properties": {"id": {"type": "string"}}, "required": ["id"], "additionalProperties": False}},
        {"name": "benchmark_stats", "description": "Inspect registry coverage, source provenance and retrieval dates.", "inputSchema": {"type": "object", "properties": {"by": {"type": "string", "enum": ["source", "kind", "domain", "language", "modality", "metric", "task", "dataset_license", "catalog"]}}, "additionalProperties": False}},
        {"name": "plan_evaluation", "description": "Draft a diverse evaluation suite with evidence and explicit coverage gaps. Does not execute evaluations.", "inputSchema": {"type": "object", "properties": {**common, "capabilities": {"type": "array", "items": {"type": "string"}}}, "additionalProperties": False}},
        {"name": "route_benchmarks", "description": "Route a typed evaluation need through interface checks, a domain beam and benchmark retrieval. Reports unknowns and abstains when no evidence survives.", "inputSchema": {"type": "object", "properties": {**common, "interface": {"type": "string", "enum": ["text-generation", "loglikelihood", "embedding", "multimodal", "agent"]}, "beam": {"type": "integer"}, "strict_types": {"type": "boolean"}}, "additionalProperties": False}},
    ]
    schemas = {d["name"]: d["inputSchema"] for d in definitions}
    for line in sys.stdin:
        message = None
        try:
            message = json.loads(line)
            if not isinstance(message, dict):
                raise ValueError("JSON-RPC request must be an object")
            if "id" not in message:
                continue
            method, params = message.get("method"), message.get("params") or {}
            if method == "initialize":
                result = {"protocolVersion": "2024-11-05", "capabilities": {"tools": {"listChanged": False}}, "serverInfo": {"name": "renaissance-benchmarks", "version": "1.0.0"}}
            elif method == "ping":
                result = {}
            elif method == "tools/list":
                result = {"tools": definitions}
            elif method == "tools/call":
                name, arguments = params.get("name"), params.get("arguments") or {}
                try:
                    if name not in schemas:
                        raise ValueError("Unknown tool")
                    allowed = schemas[name]["properties"]
                    if not isinstance(arguments, dict) or set(arguments) - set(allowed):
                        raise ValueError("Unsupported tool arguments")
                    for key in schemas[name].get("required", []):
                        if key not in arguments:
                            raise ValueError("Missing argument: " + key)
                    for key, value in arguments.items():
                        typ = allowed[key]["type"]
                        valid = {"string": isinstance(value, str), "boolean": isinstance(value, bool), "integer": isinstance(value, int) and not isinstance(value, bool), "array": isinstance(value, list) and all(isinstance(x, str) for x in value)}[typ]
                        if not valid:
                            raise ValueError("Invalid type for " + key)
                    if name == "search_benchmarks":
                        value = search(con, **arguments)
                    elif name == "get_benchmark":
                        value = show(con, arguments["id"])
                    elif name == "benchmark_stats":
                        value = stats(con, **arguments)
                    elif name == "route_benchmarks":
                        value = route(con, **{"query": "", **arguments})
                    else:
                        value = plan(con, **{"query": "", **arguments})
                    result = {"content": [{"type": "text", "text": json.dumps(value, ensure_ascii=False)}], "isError": False}
                except (ValueError, RuntimeError, KeyError, TypeError, sqlite3.Error) as exc:
                    result = {"content": [{"type": "text", "text": str(exc)}], "isError": True}
            else:
                print(json.dumps({"jsonrpc": "2.0", "id": message["id"], "error": {"code": -32601, "message": "Method not found"}}), flush=True)
                continue
            print(json.dumps({"jsonrpc": "2.0", "id": message["id"], "result": result}), flush=True)
        except (ValueError, TypeError, KeyError) as exc:
            print(json.dumps({"jsonrpc": "2.0", "id": message.get("id") if isinstance(message, dict) else None, "error": {"code": -32700, "message": str(exc)}}), flush=True)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--db", type=Path, default=DEFAULT_DB, help="SQLite index path (or set BENCHMARK_DB)")
    sub = p.add_subparsers(dest="command", required=True)
    b = sub.add_parser("build", help="Build an offline index from bundled and/or refreshed snapshots")
    b.add_argument("--snapshot-dir", action="append", type=Path, default=[])
    r = sub.add_parser("refresh", help="Fetch public registry metadata; never run evaluation code")
    r.add_argument("--source", action="append", choices=list(SOURCES))
    r.add_argument("--output", type=Path)
    r.add_argument("--cache", type=Path)
    r.add_argument("--workers", type=int, default=3, choices=range(1, 9))
    for name in ("search", "plan", "route", "stats", "export"):
        s = sub.add_parser(name)
        if name != "stats":
            s.add_argument("query", nargs="*", help="Natural language topic or benchmark name")
            s.add_argument("--limit", type=int, default=6 if name == "plan" else 20)
            s.add_argument("--offset", type=int, default=0)
            s.add_argument("--match", choices=["any", "all"], default="any")
            s.add_argument("--literal", action="store_true", help="Disable synonym expansion")
            s.add_argument("--semantic", action="store_true", help="Fuse local dense retrieval with keyword search (run embed first)")
            s.add_argument("--min-similarity", type=float, default=0.15, help="Uncalibrated dense similarity cutoff; lexical matches are retained")
        for flag in ("source", "kind", "domain", "lang", "modality", "metric", "task", "dataset"):
            s.add_argument("--" + flag, action="append")
        s.add_argument("--license", help="Exact declared dataset license; unknowns excluded")
        s.add_argument("--has-runner", action="store_true", help="Require an evidenced command or command template")
        s.add_argument("--target", choices=["generator", "detector", "retriever"], help="Require an annotated/inferred evaluation target; unknowns excluded")
        s.add_argument("--catalog", choices=["benchmarks.ml", "evals.ml"], help="Filter membership in the paired public catalogs")
        s.add_argument("--exclude-archive", action="store_true")
        s.add_argument("--include-inferred", action="store_true", help="Allow heuristic language/modality matches")
        s.add_argument("--out", choices=["json", "table", "jsonl", "csv", "ids"], default="json" if name in ("plan", "route", "stats", "export") else "table")
        if name == "stats":
            s.add_argument("--by", choices=["source", "kind", "domain", "language", "modality", "metric", "task", "dataset_license", "catalog"])
        if name == "plan":
            s.add_argument("--capability", action="append", default=[])
        if name == "route":
            s.add_argument("--interface", choices=["text-generation", "loglikelihood", "embedding", "multimodal", "agent"])
            s.add_argument("--beam", type=int, default=3)
            s.add_argument("--strict-types", action="store_true")
    s = sub.add_parser("show")
    s.add_argument("id")
    c = sub.add_parser("compare")
    c.add_argument("ids", nargs="+")
    q = sub.add_parser("sql", help="Read-only SQL over benchmarks, facets, sources and meta")
    q.add_argument("query")
    i = sub.add_parser("import", help="Import additional sourced benchmark metadata as JSONL")
    i.add_argument("path", type=Path)
    i.add_argument("--source", required=True)
    i.add_argument("--output", type=Path)
    sub.add_parser("mcp", help="Run a read-only MCP server over stdio")
    em = sub.add_parser("embed", help="Build an optional dense index with local model2vec embeddings")
    em.add_argument("--model", default="minishlab/potion-multilingual-128M")
    em.add_argument("--batch-size", type=int, default=256)
    return p


def main(argv=None):
    args = vars(parser().parse_args(argv))
    db, command = args.pop("db"), args.pop("command")
    try:
        if command == "build":
            emit(build(db, [BUNDLED] + args["snapshot_dir"]))
            return 0
        if command == "refresh":
            output = args["output"] or db.parent / "sources"
            cache = args["cache"] or db.parent / "downloads"
            results = refresh(args["source"] or list(SOURCES), output, cache, args["workers"])
            index = build(db, [BUNDLED, output])
            emit({"refresh": results, "index": index, "note": "Failed sources retain their previous snapshots. Inspect source status; failures return exit code 1."})
            return int(any(r["status"] != "ok" for r in results))
        if command == "import":
            output = args["output"] or db.parent / "sources"
            manifest = import_records(args["path"], args["source"], output)
            emit({"import": manifest, "index": build(db, [BUNDLED, output])})
            return 0
        con = ensure(db)
        try:
            if command in ("search", "export"):
                fmt = args.pop("out")
                query = " ".join(args.pop("query"))
                emit(search(con, query, **args), fmt)
            elif command == "plan":
                fmt = args.pop("out")
                query = " ".join(args.pop("query"))
                capabilities = args.pop("capability")
                emit(plan(con, query, capabilities, **args), fmt)
            elif command == "route":
                fmt = args.pop("out")
                query = " ".join(args.pop("query"))
                emit(route(con, query, **args), fmt)
            elif command == "embed":
                from semantic_index import embed
                emit(embed(con, db, args["model"], args["batch_size"]))
            elif command == "stats":
                fmt = args.pop("out")
                result = stats(con, **args)
                # Surface most recent refresh failures without changing successful retrieval times.
                path = db.parent / "sources" / "refresh-status.json"
                if path.exists():
                    result["latest_refresh_attempts"] = json.loads(path.read_text())
                emit(result, fmt)
            elif command == "show":
                emit(show(con, args["id"]))
            elif command == "compare":
                emit({"benchmarks": [show(con, x) for x in args["ids"]], "note": "Compare protocols and variants before comparing scores; same name is not proof of equivalence."})
            elif command == "sql":
                emit(readonly_sql(db, args["query"]))
            elif command == "mcp":
                mcp_server(con)
        finally:
            con.close()
        return 0
    except (ValueError, RuntimeError, sqlite3.Error, OSError, json.JSONDecodeError) as exc:
        print("benchmark-search: " + str(exc), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
