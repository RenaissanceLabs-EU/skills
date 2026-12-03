"""Metadata-only registry adapters. Never imports or executes upstream Python/YAML.

Core adapters use the Python standard library. The historical PwC Parquet importer
optionally needs pyarrow; its compact, attributed snapshot ships with the skill.
"""
import ast
import concurrent.futures
import datetime
import gzip
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import subprocess
import tarfile
import tempfile
import time
import urllib.request

SOURCES = {
    "benchmarks-ml": {"repo": None, "license": "not-specified", "adapter": "catalog-json", "urls": ["https://benchmarks.ml/benchmarks.json", "https://evals.ml/evals.json"]},
    "renaissance-curated": {"repo": "RenaissanceLabs-EU/skills", "license": "MIT", "adapter": "curated"},
    "lm-eval": {"repo": "EleutherAI/lm-evaluation-harness", "license": "MIT", "adapter": "yaml", "prefix": "lm_eval/tasks/"},
    "inspect": {"repo": "UKGovernmentBEIS/inspect_evals", "license": "MIT", "adapter": "inspect", "prefix": "src/inspect_evals/"},
    "lmms-eval": {"repo": "EvolvingLMMs-Lab/lmms-eval", "license": "Apache-2.0", "adapter": "yaml", "prefix": "lmms_eval/tasks/"},
    "mteb": {"repo": "embeddings-benchmark/mteb", "license": "Apache-2.0", "adapter": "mteb", "prefix": "mteb/tasks/"},
    "helm": {"repo": "stanford-crfm/helm", "license": "Apache-2.0", "adapter": "helm", "prefix": "src/helm/benchmark/scenarios/"},
    "opencompass": {"repo": "open-compass/opencompass", "license": "Apache-2.0", "adapter": "opencompass", "prefix": "opencompass/configs/datasets/"},
    "papers-with-code": {"repo": "paperswithcode/paperswithcode-data", "license": "CC-BY-SA-4.0", "adapter": "pwc", "archive": True},
}


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


def norm(s):
    return re.sub(r"[^\w]+", "", str(s).casefold(), flags=re.UNICODE)


def unique(values):
    return sorted({str(x).strip() for x in values if x is not None and str(x).strip()})


def slug(s):
    return re.sub(r"[^\w.-]+", "-", str(s).casefold()).strip("-")


def clean(s, limit=5000):
    s = re.sub(r"<[^>]+>", " ", str(s or ""))
    return re.sub(r"\s+", " ", s).strip()[:limit]


def literal(node, default=None):
    try:
        return ast.literal_eval(node)
    except (ValueError, TypeError, SyntaxError, MemoryError, RecursionError):
        return default


def scalar(s):
    s = s.strip()
    if not s or s.startswith(("!", "{{", "{%", "*", "&")):
        return None
    if s[0:1] in ("'", '"', "[", "{"):
        value = literal(ast.parse(s, mode="eval").body) if _valid_expr(s) else None
        if value is not None:
            return value
        if s.startswith("[") and s.endswith("]"):
            return [x.strip().strip("\"'") for x in s[1:-1].split(",") if x.strip()]
        return s.strip("\"'")
    s = re.split(r"\s+#", s, maxsplit=1)[0].strip()
    if s in ("null", "~"):
        return None
    if s in ("true", "false"):
        return s == "true"
    if re.fullmatch(r"\d+", s):
        return int(s)
    return s


def _valid_expr(s):
    try:
        ast.parse(s, mode="eval")
        return True
    except (SyntaxError, ValueError):
        return False


def yaml_fields(text):
    """Read only root scalar/list/block fields; not a general YAML interpreter."""
    out = {}
    lines = text.splitlines()
    for i, line in enumerate(lines):
        m = re.match(r"^([A-Za-z_][\w-]*):\s*(.*?)\s*$", line)
        if not m:
            continue
        key, value = m.groups()
        block = []
        for nxt in lines[i + 1:]:
            if nxt and not nxt[0].isspace() and not nxt.startswith("#"):
                break
            block.append(nxt)
        if value in ("|", ">", "|-", ">-"):
            out[key] = clean(" ".join(block))
        elif key == "metric_list":
            out["_metric_names"] = unique(re.findall(r"^\s+-\s+metric:\s*[\"']?([\w@./-]+)", "\n".join(block), re.M))
            out[key] = out["_metric_names"]
        elif not value or value.startswith("#"):
            vals = [scalar(x.group(1)) for ln in block if (x := re.match(r"^\s+-\s+([^:#][^:]*?)\s*$", ln))]
            out[key] = [v for v in vals if v is not None]
        else:
            out[key] = scalar(value)
    return out


def as_list(v):
    return v if isinstance(v, (list, tuple)) else [v] if v is not None else []


def urls(text):
    return unique(re.findall(r"https?://[^\s<>\"'\)\]`]+", text))


DOMAIN_RULES = {
    "factuality": r"\b(factuality|factual|truthfulness|hallucinat\w*)\b",
    "grounding": r"\b(grounding|grounded|faithfulness)\b",
    "abstention": r"\b(abstention|abstain\w*|unanswerable)\b",
    "math": r"\b(math\w*|arithmetic|algebra|geometry|gsm8k|aime\d*|olympiad)\b",
    "coding": r"\b(coding|code|code generation|program repair|programming|humaneval|mbpp|swe.?bench|software engineering)\b",
    "reasoning": r"\b(reasoning|logic\w*|arc.?agi|deduct\w*)\b",
    "knowledge": r"\b(knowledge|mmlu\w*|trivia\w*|question answering|qa)\b",
    "science": r"\b(science|scientific|physics|chemistry|biology|gpqa\w*)\b",
    "agents": r"\b(agent\w*|tool.?use|tool.?call\w*|browser|web navigation|computer use|function calling)\b",
    "safety": r"\b(safety|harm\w*|toxicity|jailbreak\w*|bias|fairness|cyber\w*|privacy|robustness)\b",
    "instruction-following": r"\b(instruction.following|ifeval|instruction hierarchy)\b",
    "long-context": r"\b(long.context|longbench|ruler|needle.in.a.haystack)\b",
    "multilingual": r"\b(multilingual|cross.lingual|translation|language identification)\b",
    "retrieval": r"\b(retrieval|reranking|ranking|embedding\w*|semantic textual similarity|sts)\b",
    "vision": r"\b(vision|image\w*|visual\w*|ocr|vqa|object detection|segmentation)\b",
    "audio": r"\b(audio|speech|acoustic|speaker|music|asr|tts)\b",
    "video": r"\b(video\w*|temporal action)\b",
    "medical": r"\b(medical|clinical|health\w*|biomedical|medqa|pubmed\w*)\b",
    "robotics": r"\b(robot\w*|embodied|manipulation|navigation)\b",
    "tabular": r"\b(tabular|regression|time.series|forecast\w*)\b",
}
LANG_CODES = {"english": "en", "swedish": "sv", "chinese": "zh", "japanese": "ja", "german": "de", "french": "fr", "spanish": "es", "arabic": "ar", "korean": "ko", "russian": "ru", "hindi": "hi", "eng": "en", "swe": "sv", "zho": "zh", "cmn": "zh", "jpn": "ja", "deu": "de", "fra": "fr", "spa": "es", "ara": "ar", "kor": "ko", "rus": "ru", "hin": "hi", "fin": "fi", "dan": "da", "nob": "no", "nno": "no", "por": "pt", "ita": "it", "nld": "nl", "pol": "pl", "tur": "tr", "vie": "vi", "tha": "th", "ind": "id", "isl": "is"}


def language(v):
    v = str(v).split("-")[0].casefold()
    return LANG_CODES.get(v, v)


def derive(record):
    parts = {"name": record.get("name", ""), "description": record.get("description", ""), "tasks": " ".join(record.get("tasks", [])), "evaluation": " ".join(record.get("evaluation", {}).get("capabilities", []))}
    parts = {k: v.replace("_", " ").casefold() for k, v in parts.items()}
    text = " ".join(parts.values())
    record["domains"] = unique(d for d, rule in DOMAIN_RULES.items() if re.search(rule, text))
    record["domain_evidence"] = {d: [field for field, part in parts.items() if re.search(DOMAIN_RULES[d], part)] for d in record["domains"]}
    record["domains_basis"] = "keyword heuristic; inspect source before recommending"
    record["languages"] = unique(language(x) for x in record.get("languages", []))
    record["modalities"] = unique(record.get("modalities", []))
    # Explicit modality metadata takes priority; do not assume English or text.
    record["inferred_languages"] = unique(code for name, code in LANG_CODES.items() if len(name) > 3 and re.search(r"\b" + name + r"\b", text))
    record["inferred_modalities"] = unique(m for m in ("audio", "video", "vision") if m in record["domains"])
    if "vision" in record["inferred_modalities"]:
        record["inferred_modalities"].remove("vision")
        record["inferred_modalities"].append("image")
    return record


def base(source, key, name, path, text="", revision="main"):
    spec = SOURCES[source]
    repo = spec["repo"]
    return {"id": source + ":" + key, "key": key, "name": name, "source": source,
            "kind": "implementation", "description": "", "tasks": [], "metrics": [],
            "languages": [], "modalities": [], "dataset_ids": [], "dataset_license": None,
            "splits": [], "paper_urls": [], "links": [], "protocol": {}, "commands": [],
            "source_url": f"https://github.com/{repo}/blob/{revision}/{path}",
            "source_path": path, "source_revision": revision,
            "metadata_license": spec["license"],
            "content_sha256": hashlib.sha256(text.encode()).hexdigest()}


def source_files(root, prefix, suffix):
    return sorted(p for p in (root / prefix).rglob("*") if p.is_file() and p.suffix in suffix)


def yaml_records(source, root, revision):
    spec = SOURCES[source]
    files = source_files(root, spec["prefix"], {".yaml", ".yml"})
    parsed = {}

    def resolve(p, seen=None):
        seen = set() if seen is None else seen
        if p in seen or len(seen) > 20:
            return {}, "", ["include cycle or depth limit"]
        if p in parsed:
            return parsed[p]
        seen = seen | {p}
        text = p.read_text(encoding="utf-8", errors="replace")
        data = yaml_fields(text)
        merged, inherited_text, warnings = {}, "", []
        for inc in as_list(data.get("include")):
            if not isinstance(inc, str):
                continue
            target = (p.parent / inc).resolve()
            if root.resolve() not in target.parents or not target.is_file():
                warnings.append("unresolved include: " + inc)
                continue
            inherited, extra, problems = resolve(target, seen)
            merged.update(inherited)
            inherited_text += extra + "\n"
            warnings.extend(problems)
        merged.update(data)
        result = merged, inherited_text + text, warnings
        parsed[p] = result
        return result

    for p in files:
        raw = p.read_text(encoding="utf-8", errors="replace")
        direct = yaml_fields(raw)
        if not direct.get("task") and not direct.get("group"):
            continue
        data, combined, warnings = resolve(p)
        key = direct.get("group") or direct.get("task")
        if isinstance(key, list):
            # A named group is required: unlabelled templates are not benchmarks.
            continue
        if not isinstance(key, str) or any(t in key for t in ("{{", "{%")):
            continue
        rel = p.relative_to(root).as_posix()
        # Path-qualified IDs retain two configurations using the same task name.
        r = base(source, rel, key, rel, raw, revision)
        r["task_name"] = key
        r["family_hint"] = p.relative_to(root / spec["prefix"]).parts[0]
        r["kind"] = "suite" if direct.get("group") else "implementation"
        r["tasks"] = unique(as_list(data.get("tag")) + ([str(x) for x in as_list(direct.get("task"))] if r["kind"] == "suite" else []))
        r["description"] = clean(data.get("description", ""))
        r["metrics"] = data.get("_metric_names", [])
        r["metrics_basis"] = "declared YAML configuration; custom scorer functions are not evaluated"
        r["splits"] = unique([data.get("test_split"), data.get("validation_split")])
        ds = data.get("dataset_path")
        if isinstance(ds, str) and not ds.startswith(("!", "{", "/", ".")):
            r["dataset_ids"] = [ds]
        r["protocol"] = {k: data[k] for k in ("output_type", "dataset_name", "num_fewshot", "repeats", "training_split", "fewshot_split", "test_split", "validation_split") if k in data}
        r["protocol"]["parser"] = "static YAML fields; custom functions are not evaluated"
        r["protocol"]["include_warnings"] = warnings
        r["protocol_sha256"] = hashlib.sha256(combined.encode()).hexdigest()
        r["paper_urls"] = [u for u in urls(raw) if "arxiv.org" in u or "aclanthology.org" in u]
        r["requirements"] = ["Review upstream config, data access, model adapter and custom scorer before running."]
        if source == "lm-eval":
            r["commands"] = [{"template": "lm_eval --model hf --model_args pretrained=MODEL --tasks " + key + " --output_path RESULTS", "status": "template", "evidence": r["source_url"]}]
        elif source == "lmms-eval":
            r["commands"] = [{"template": "python -m lmms_eval --model MODEL_ADAPTER --model_args MODEL_ARGS --tasks " + key + " --output_path RESULTS", "status": "template", "evidence": r["source_url"]}]
        yield derive(r)


def inspect_records(source, root, revision):
    for p in source_files(root, SOURCES[source]["prefix"], {".yaml"}):
        if p.name != "eval.yaml":
            continue
        text = p.read_text()
        data = yaml_fields(text)
        readme = p.with_name("README.md")
        docs = readme.read_text(errors="replace") if readme.exists() else ""
        names = re.findall(r"^  - name:\s*[\"']?([\w.-]+)", text, re.M)
        if not names:
            continue
        family = p.parent.name
        rel = p.relative_to(root).as_posix()
        for name in names:
            r = base(source, family + "/" + name, name, rel, text, revision)
            r["title"] = data.get("title") or name
            r["description"] = clean(data.get("description"))
            r["family_hint"] = family
            r["tasks"] = as_list(data.get("group"))
            r["paper_urls"] = [u for u in urls(text) if "arxiv.org" in u]
            # Extract only commands actually published upstream, excluding options examples.
            cmds = re.findall(r"(?:uv run )?inspect eval inspect_evals/" + re.escape(name) + r"(?=\s|$)[^\n`]*", docs)
            r["commands"] = [{"template": cmd.strip(), "status": "upstream-example", "evidence": r["source_url"].rsplit("/", 1)[0] + "/README.md"} for cmd in unique(cmds)[:3]]
            r["dataset_ids"] = unique(re.findall(r"source:\s*([\w.-]+/[\w./-]+)", text))
            block = re.search(r"  - name:\s*" + re.escape(name) + r"\s*\n(.*?)(?=  - name:|\n\S|\Z)", text, re.S)
            sample = re.search(r"dataset_samples:\s*(\d+)", block.group(1)) if block else None
            if sample:
                r["num_samples"] = int(sample.group(1))
            r["protocol"] = {"version": data.get("version"), "readme_url": r["source_url"].rsplit("/", 1)[0] + "/README.md"}
            r["requirements"] = ["Read the upstream README for sandbox, tools, judge models and access requirements."]
            r["metrics"] = unique(re.findall(r"^\s+metric:\s*([\w@./-]+)", text, re.M))
            r["metrics_basis"] = "eval.yaml task/baseline metadata; verify actual scorer in implementation"
            yield derive(r)


def parse_tree(p):
    try:
        return ast.parse(p.read_text(encoding="utf-8", errors="replace"))
    except (SyntaxError, ValueError):
        return None


def mteb_records(source, root, revision):
    for p in source_files(root, SOURCES[source]["prefix"], {".py"}):
        tree = parse_tree(p)
        if tree is None:
            continue
        text = p.read_text(errors="replace")
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Name) or node.func.id != "TaskMetadata":
                continue
            data = {x.arg: literal(x.value) for x in node.keywords if x.arg}
            name = data.get("name")
            if not isinstance(name, str):
                continue
            rel = p.relative_to(root).as_posix()
            r = base(source, name, name, rel, text, revision)
            r["description"] = clean(data.get("description"))
            r["tasks"] = unique([data.get("type")] + as_list(data.get("task_subtypes")))
            r["modalities"] = as_list(data.get("modalities"))
            langs = data.get("eval_langs") or []
            r["languages"] = as_list(langs) if not isinstance(langs, dict) else list(langs)
            r["metrics"] = as_list(data.get("main_score"))
            r["dataset_license"] = data.get("license")
            r["splits"] = as_list(data.get("eval_splits"))
            ds = data.get("dataset") or {}
            if isinstance(ds, dict):
                r["dataset_ids"] = as_list(ds.get("path"))
                r["protocol"]["dataset_revision"] = ds.get("revision")
            r["paper_urls"] = as_list(data.get("reference"))
            r["protocol"]["superseded_by"] = data.get("superseded_by")
            r["protocol"]["adapted_from"] = data.get("adapted_from")
            r["requirements"] = ["Embedding/retrieval model interface; not a chat completion benchmark."]
            yield derive(r)


def helm_records(source, root, revision):
    for p in source_files(root, SOURCES[source]["prefix"], {".py"}):
        tree = parse_tree(p)
        if tree is None:
            continue
        text = p.read_text(errors="replace")
        for node in tree.body:
            if not isinstance(node, ast.ClassDef):
                continue
            data = {}
            for item in node.body:
                if isinstance(item, ast.Assign):
                    for target in item.targets:
                        if isinstance(target, ast.Name):
                            data[target.id] = literal(item.value)
            if not isinstance(data.get("name"), str):
                continue
            name = data["name"]
            rel = p.relative_to(root).as_posix()
            r = base(source, rel + ":" + node.name, name, rel, text, revision)
            r["kind"] = "scenario"
            r["description"] = clean(data.get("description") or ast.get_docstring(node))
            r["tasks"] = as_list(data.get("tags"))
            r["paper_urls"] = [u for u in urls(ast.get_docstring(node) or "") if "arxiv.org" in u or "aclanthology.org" in u]
            r["protocol"]["scenario_class"] = node.name
            r["requirements"] = ["Select an upstream HELM run specification; a scenario class alone is not a runnable evaluation protocol."]
            yield derive(r)


def opencompass_records(source, root, revision):
    prefix = SOURCES[source]["prefix"]
    for p in source_files(root, prefix, {".py"}):
        if p.name == "__init__.py":
            continue
        tree = parse_tree(p)
        if tree is None:
            continue
        rel = p.relative_to(root).as_posix()
        name = p.stem
        text = p.read_text(errors="replace")
        # Config files are implementations, never execute Python imports to inspect them.
        if "datasets" not in text or not any(isinstance(n, (ast.Assign, ast.AnnAssign)) for n in tree.body):
            continue
        r = base(source, rel, name, rel, text, revision)
        r["family_hint"] = p.relative_to(root / prefix).parts[0]
        r["name"] = r["family_hint"] + " / " + name
        r["description"] = clean(ast.get_docstring(tree) or "OpenCompass evaluation configuration for " + r["family_hint"])
        r["dataset_ids"] = unique(re.findall(r"\bpath\s*=\s*['\"]([^'\"]+)['\"]", text))
        r["tasks"] = unique(re.findall(r"\babbr\s*=\s*['\"]([^'\"]+)['\"]", text))
        r["protocol"] = {"configuration": rel, "parser": "static Python AST and literal fields; dynamic configuration is unresolved"}
        r["requirements"] = ["Use this config with the upstream OpenCompass launcher and a compatible model config."]
        yield derive(r)


def pwc_records(files, dataset_file=None):
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise RuntimeError("Refreshing the PwC archive needs optional pyarrow (pip install pyarrow). Offline search does not.") from exc
    descriptions = {}
    if dataset_file:
        for batch in pq.ParquetFile(dataset_file).iter_batches(batch_size=500):
            for row in batch.to_pylist():
                for n in (row.get("name"), row.get("full_name")):
                    if n:
                        descriptions.setdefault(norm(n), row)
    seen = set()

    def walk(node):
        task = node.get("task") or "unspecified"
        for ds in node.get("datasets") or []:
            name = ds.get("dataset")
            if not name:
                continue
            links = [x.get("url") for x in ds.get("dataset_links") or [] if x.get("url")]
            key = next((x for x in links if "/sota/" in x), task + " / " + name)
            if key in seen:
                continue
            seen.add(key)
            meta = descriptions.get(norm(name), {})
            r = base("papers-with-code", slug(task) + "/" + slug(name) + "-" + hashlib.sha256(key.encode()).hexdigest()[:10], name + " — " + task, "README.md")
            r["kind"] = "benchmark"
            r["name"] = name
            r["task_name"] = task
            r["family_hint"] = name
            r["description"] = clean(ds.get("description") or meta.get("short_description") or meta.get("description") or node.get("description"))
            r["tasks"] = unique([task] + (node.get("categories") or []))
            r["metrics"] = unique((ds.get("sota") or {}).get("metrics") or [])
            r["modalities"] = as_list(meta.get("modalities"))
            r["languages"] = as_list(meta.get("languages"))
            r["dataset_license"] = meta.get("license_name")
            r["links"] = unique(links + [meta.get("homepage"), meta.get("url")])
            r["paper_urls"] = unique([x.get("url") for x in [meta.get("paper"), meta.get("verified_paper")] if isinstance(x, dict)])
            r["source_url"] = "https://huggingface.co/datasets/pwc-archive/evaluation-tables"
            r["source_revision"] = "historical archive; see source manifest"
            r["content_sha256"] = hashlib.sha256(json.dumps({"task": task, "dataset": name, "metrics": r["metrics"], "links": links}, sort_keys=True).encode()).hexdigest()
            r["protocol"] = {"archive": True, "leaderboard_url": next((x for x in links if "/sota/" in x), None), "introduced_date": meta.get("introduced_date")}
            r["requirements"] = ["Historical discovery metadata. Verify current primary documentation, splits and evaluation protocol; archived leaderboard links may no longer work."]
            yield derive(r)
        for child in node.get("subtasks") or []:
            if isinstance(child, dict):
                yield from walk(child)

    for path in files:
        f = pq.ParquetFile(path)
        # Project out all leaderboard model rows: metric maps are enormous and irrelevant to discovery.
        columns = [f.schema.column(i).path for i in range(len(f.schema)) if ".rows." not in f.schema.column(i).path]
        for batch in f.iter_batches(columns=columns, batch_size=64):
            for row in batch.to_pylist():
                yield from walk(row)


ADAPTERS = {"yaml": yaml_records, "inspect": inspect_records, "mteb": mteb_records, "helm": helm_records, "opencompass": opencompass_records}


def catalog_records(catalogs):
    """Union the paired catalogs on exact row content; conflicting rows stay distinct."""
    rows = {}
    allowed = {"benchmark", "dataset", "eval", "leaderboard", "environment", "arena"}
    for url, data in catalogs:
        if not isinstance(data, list) or not data:
            raise ValueError("Catalog must be a nonempty JSON list: " + url)
        for item in data:
            if not isinstance(item, dict) or not isinstance(item.get("name"), str) or not item["name"].strip() or item.get("type") not in allowed:
                raise ValueError("Malformed catalog record: " + url)
            for field in ("full_name", "task", "metric", "modality", "url"):
                if field in item and item[field] is not None and not isinstance(item[field], str):
                    raise ValueError("Malformed catalog " + field)
            categories = item.get("categories", [])
            if not isinstance(categories, list) or any(not isinstance(x, str) for x in categories):
                raise ValueError("Malformed catalog categories")
            serialized = json.dumps(item, sort_keys=True, ensure_ascii=False)
            if serialized in rows:
                rows[serialized]["catalog_memberships"].append(url)
                continue
            primary = item.get("url") or ""
            # Include full row hash: same name with conflicting metadata is not merged.
            digest = hashlib.sha256(serialized.encode()).hexdigest()
            key = slug(item["name"]) + "-" + digest[:12]
            modality = (item.get("modality") or "").casefold()
            modalities = []
            for value, pattern in (("text", r"\b(text|llm|language)\b"), ("image", r"\b(image|vision)\b"), ("audio", r"\b(audio|speech|music)\b"), ("video", r"\bvideo\b"), ("tabular", r"\b(tabular|table)\b"), ("timeseries", r"\btime[ -]?series\b")):
                if re.search(pattern, modality):
                    modalities.append(value)
            r = {"id": "benchmarks-ml:" + key, "key": key, "source": "benchmarks-ml", "name": item["name"], "kind": "benchmark" if item["type"] == "eval" else item["type"], "catalog_type": item["type"], "description": clean(item.get("task") or item.get("full_name")), "aliases": as_list(item.get("full_name")), "family_hint": item["name"], "tasks": categories + as_list(item.get("task")), "metrics": as_list(item.get("metric")), "metrics_basis": "secondary catalog label; verify primary protocol", "languages": [], "modalities": modalities, "declared_modality": item.get("modality"), "dataset_ids": [], "dataset_license": None, "splits": [], "paper_urls": [primary] if primary.startswith(("https://arxiv.org/", "https://aclanthology.org/")) else [], "links": [primary] if primary.startswith(("https://", "http://")) else [], "commands": [], "protocol": {"catalog_declared_year": item.get("year"), "original_type": item["type"]}, "source_url": url, "source_revision": "JSON content hash in source manifest", "metadata_license": "not-specified", "content_sha256": digest, "source_is_secondary": True, "catalog_memberships": [url], "requirements": ["Secondary discovery entry. Verify linked primary source, evaluation target, split, license and scorer. Missing links or metadata remain unknown."]}
            rows[serialized] = r
    # Distinct primary rows may differ only by a hash prefix collision; reject it.
    if len({r["id"] for r in rows.values()}) != len(rows):
        raise ValueError("Catalog ID collision")
    yield from (derive(r) for r in rows.values())


def download(url, target, timeout=180):
    """Download atomically, retaining no authentication in logs or source manifests."""
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    temp = target.with_name(target.name + ".part")
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "renaissance-benchmark-search/1"})
        with urllib.request.urlopen(req, timeout=timeout) as response, temp.open("wb") as out:
            while True:
                chunk = response.read(1024 * 1024)
                if not chunk:
                    break
                out.write(chunk)
    except OSError:
        # Also works on hosts where the system curl has a configured network proxy.
        result = subprocess.run(["curl", "--fail", "--location", "--silent", "--show-error", "--retry", "2", "--max-time", str(timeout), "--output", str(temp), url], capture_output=True)
        if result.returncode:
            temp.unlink(missing_ok=True)
            raise RuntimeError("Download failed for " + url + ": " + result.stderr.decode(errors="replace")[:300])
    temp.replace(target)
    return target


def read_archive(path, target):
    """Copy only bounded source/doc files; do not extract links or dataset assets."""
    target = Path(target)
    total = 0
    with tarfile.open(path) as archive:
        for entry in archive:
            parts = PurePosixPath(entry.name).parts[1:]
            if not entry.isfile() or not parts or ".." in parts or entry.size > 2_500_000:
                continue
            rel = PurePosixPath(*parts)
            if rel.suffix not in (".py", ".yaml", ".yml", ".md", ".toml") and not (not rel.suffix and entry.size <= 262144):
                continue
            total += entry.size
            if total > 350_000_000:
                raise ValueError("Archive metadata exceeds 350 MB safety limit")
            dest = target / str(rel)
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(archive.extractfile(entry).read())


def write_snapshot(source, records, output, manifest):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    records = sorted(records, key=lambda x: x["id"])
    if not records:
        raise ValueError(source + ": zero records; refusing to replace the previous snapshot")
    if len({r["id"] for r in records}) != len(records):
        raise ValueError(source + ": duplicate record IDs")
    raw = b"".join((json.dumps(r, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n").encode() for r in records)
    packed = gzip.compress(raw, mtime=0)
    manifest.update({"source": source, "records": len(records), "retrieved_at": manifest.get("retrieved_at") or now(), "snapshot_sha256": hashlib.sha256(packed).hexdigest(), "metadata_license": SOURCES.get(source, {}).get("license", manifest.get("metadata_license", "unknown")), "status": "ok"})
    # Readers validate the digest and will never silently consume a mismatched pair.
    p = output / (source + ".jsonl.gz")
    temp = p.with_suffix(".tmp")
    temp.write_bytes(packed)
    temp.replace(p)
    m = output / (source + ".json")
    temp = m.with_suffix(".tmp")
    temp.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    temp.replace(m)
    return manifest


def refresh_one(source, output, cache):
    spec = SOURCES[source]
    if spec["adapter"] == "curated":
        from retrieval_intent import curated_data, profile_digest
        rows = []
        for data in curated_data()["records"]:
            r = dict(data)
            r.update(id=source + ":" + r["key"], source=source, source_revision="editorial primary-source verification 2026-11-30")
            for field in ("dataset_ids", "splits", "links", "aliases"):
                r.setdefault(field, [])
            r["content_sha256"] = hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()
            rows.append(derive(r))
        return write_snapshot(source, rows, output, {"upstream": "primary references in each record", "profile_sha256": profile_digest(), "coverage": "Authored evaluation-purpose metadata and missing benchmark descriptions, verified against linked primary sources. Dataset contents are not redistributed."})
    cache = Path(cache) / source
    cache.mkdir(parents=True, exist_ok=True)
    if spec["adapter"] == "catalog-json":
        catalogs, inputs = [], []
        for i, url in enumerate(spec["urls"]):
            local = download(url, cache / (str(i) + ".json"))
            data = json.loads(local.read_text())
            catalogs.append((url, data))
            inputs.append({"url": url, "records": len(data) if isinstance(data, list) else None, "sha256": hashlib.sha256(local.read_bytes()).hexdigest()})
        rows = list(catalog_records(catalogs))
        return write_snapshot(source, rows, output, {"upstream": "https://benchmarks.ml/ and https://evals.ml/", "inputs": inputs, "exact_duplicate_rows_merged": sum(len(data) for _, data in catalogs) - len(rows), "coverage": "Union of published JSON catalogs. Exact duplicated rows are stored once with both memberships; conflicting rows are retained. Secondary metadata, not primary-source verification. No metadata license was declared in the inspected catalog pages or JSON."})
    if spec["adapter"] == "pwc":
        try:
            import pyarrow.parquet  # fail before downloading archive shards
        except ImportError as exc:
            raise RuntimeError("Archive refresh requires optional pyarrow. Offline search and other refresh adapters do not.") from exc
        data = []
        manifests = []
        for dataset in ("evaluation-tables", "datasets"):
            listing = download("https://huggingface.co/api/datasets/pwc-archive/" + dataset + "/tree/main/data", cache / (dataset + ".json"))
            files = json.loads(listing.read_text())
            if not isinstance(files, list) or not files:
                raise ValueError("No archive shard listing for " + dataset)
            paths = []
            for item in files:
                if not item.get("path", "").endswith(".parquet"):
                    continue
                url = "https://huggingface.co/datasets/pwc-archive/" + dataset + "/resolve/main/" + item["path"]
                local = download(url, cache / (dataset + "-" + Path(item["path"]).name))
                digest = hashlib.sha256(local.read_bytes()).hexdigest()
                expected = (item.get("lfs") or {}).get("oid")
                if expected and digest != expected:
                    raise ValueError("Archive shard checksum mismatch")
                paths.append(local)
                manifests.append({"url": url, "sha256": digest})
            if not paths:
                raise ValueError("No Parquet shards found for " + dataset)
            data.append(paths)
        rows = list(pwc_records(data[0], data[1][0]))
        return write_snapshot(source, rows, output, {"upstream": "https://huggingface.co/pwc-archive", "archive": True, "inputs": manifests, "coverage": "All table entries in listed archive shards; historical, not a live worldwide census."})
    repo = spec["repo"]
    info_path = download("https://api.github.com/repos/" + repo + "/commits/HEAD", cache / "revision.json")
    info = json.loads(info_path.read_text())
    revision = info["sha"]
    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError("Invalid upstream revision")
    archive = download("https://codeload.github.com/" + repo + "/tar.gz/" + revision, cache / (revision + ".tar.gz"))
    with tempfile.TemporaryDirectory(prefix="benchmark-registry-") as temp:
        root = Path(temp)
        read_archive(archive, root)
        records = list(ADAPTERS[spec["adapter"]](source, root, revision))
    return write_snapshot(source, records, output, {"upstream": "https://github.com/" + repo, "revision": revision, "upstream_updated_at": info.get("commit", {}).get("committer", {}).get("date"), "archive_sha256": hashlib.sha256(archive.read_bytes()).hexdigest(), "coverage": "Statically extractable registry entries. Dynamic/generated registrations can be missing."})


def refresh(sources, output, cache, workers=3):
    results = []
    def run(source):
        try:
            return refresh_one(source, output, cache)
        except Exception as exc:
            return {"source": source, "status": "failed", "attempted_at": now(), "error": str(exc)}
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        for result in pool.map(run, sources):
            results.append(result)
    Path(output).mkdir(parents=True, exist_ok=True)
    status_path = Path(output) / "refresh-status.json"
    previous = json.loads(status_path.read_text()) if status_path.exists() else {}
    previous.update({r["source"]: r for r in results})
    status_path.write_text(json.dumps(previous, indent=2) + "\n")
    return results
