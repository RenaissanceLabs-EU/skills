#!/usr/bin/env python3
"""Evaluate LLM pre-training and post-training dataset quality (Python 3.9+ stdlib only).

Combines schema integrity, exact & MinHash LSH near-deduplication, Gopher/FineWeb
heuristics, zlib information density, lexical/prompt diversity, PII & secret scanning,
post-training diagnostics (SFT slop/truncation/CoT, DPO length bias & margin, RL
answer entropy), and optional train/eval contamination checks into a transparent
0-100 quality score and structured JSON receipt.

Usage:
  python3 scripts/dataset_quality.py eval data.jsonl --out receipt.json
  python3 scripts/dataset_quality.py eval train.jsonl --type sft --eval-path eval.jsonl --out receipt.json
  python3 scripts/dataset_quality.py report receipt.json
  python3 scripts/dataset_quality.py compare before.json after.json
"""
import argparse
import collections
import csv
import datetime
import gzip
import hashlib
import json
import math
import os
import random
import re
import statistics
import sys
import unicodedata
import zlib

SCHEMA_VERSION = 1

# Dimension weights by dataset type (sum to 1.0)
WEIGHTS = {
    "pretrain": {
        "schema": 0.12,
        "dedup": 0.25,
        "heuristics": 0.28,
        "diversity": 0.20,
        "safety": 0.15,
    },
    "sft": {
        "schema": 0.15,
        "dedup": 0.18,
        "heuristics": 0.17,
        "diversity": 0.15,
        "safety": 0.13,
        "posttrain": 0.22,
    },
    "preference": {
        "schema": 0.15,
        "dedup": 0.16,
        "heuristics": 0.15,
        "diversity": 0.14,
        "safety": 0.12,
        "posttrain": 0.28,
    },
    "rl": {
        "schema": 0.18,
        "dedup": 0.18,
        "heuristics": 0.16,
        "diversity": 0.16,
        "safety": 0.10,
        "posttrain": 0.22,
    },
}

# Compiled regex patterns
RE_WORD = re.compile(r"\b\w+\b", re.UNICODE)
RE_WS = re.compile(r"\s+")
RE_MOJIBAKE = re.compile(r"(?:Ã[\x80-\xbf]|â€[™“”–—]|Â[\xa0-\xbf]|\ufffd)")
RE_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
RE_HTML_TAG = re.compile(r"<(?:div|span|script|style|iframe|table|tbody|tr|td|nav|footer|header|meta|link)\b[^>]*>", re.I)
RE_BOILERPLATE = re.compile(
    r"(?:"
    r"cookie\s+(?:policy|notice|preferences|settings)"
    r"|javascript\s+(?:is\s+required|must\s+be\s+enabled)"
    r"|all\s+rights\s+reserved"
    r"|subscribe\s+to\s+our\s+newsletter"
    r"|privacy\s+policy\s*\|\s*terms\s+of"
    r"|enable\s+cookies\s+to\s+continue"
    r"|lorem\s+ipsum\s+dolor\s+sit\s+amet"
    r"|click\s+here\s+to\s+(?:subscribe|sign\s+up|accept)"
    r")",
    re.I,
)
RE_PLACEHOLDER = re.compile(
    r"(?:\bTODO\b|\bFIXME\b|\[INSERT\s+[^\]]+\]|\[YOUR\s+[^\]]+\]|<INSERT[^>]*>|lorem\s+ipsum)",
    re.I,
)
RE_REFUSAL = re.compile(
    r"(?:"
    r"as\s+an\s+ai(?:\s+language)?\s+model"
    r"|i(?:'m|\s+am)\s+sorry,?\s+(?:but\s+)?i\s+(?:cannot|can't|am\s+unable\s+to)\s+(?:assist|help|fulfill|provide|comply)"
    r"|i\s+cannot\s+fulfill\s+this\s+request"
    r"|as\s+a\s+large\s+language\s+model"
    r")",
    re.I,
)
RE_SLOP = re.compile(
    r"(?:"
    r"\bdelve\s+into\b"
    r"|\bin\s+the\s+ever-evolving\s+landscape\b"
    r"|\ba\s+testament\s+to\b"
    r"|\bin\s+today's\s+fast-paced\s+world\b"
    r"|\bnavigating\s+the\s+complexities\s+of\b"
    r"|\bmultifaceted\s+tapestry\b"
    r"|\bin\s+conclusion,\s+it\s+is\s+important\s+to\s+note\b"
    r")",
    re.I,
)

# PII & secrets patterns
RE_EMAIL = re.compile(r"\b[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}\b")
RE_IPV4 = re.compile(r"\b(?:(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)\.){3}(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)\b")
RE_SSN = re.compile(r"\b(?!000|666|9\d\d)\d{3}-(?!00)\d{2}-(?!0000)\d{4}\b")
RE_PHONE = re.compile(r"(?<!\d)(?:\+\d{1,3}[\s.-]?)?\(?\d{3}\)?[\s.-]\d{3}[\s.-]\d{4}(?!\d)")
RE_CC = re.compile(r"\b(?:\d[ -]*?){13,19}\b")
RE_SECRET = re.compile(
    r"(?:"
    r"\bsk-[A-Za-z0-9]{20,}\b"
    r"|\bsk-proj-[A-Za-z0-9_-]{20,}\b"
    r"|\bghp_[A-Za-z0-9]{36}\b"
    r"|\bgithub_pat_[A-Za-z0-9_]{30,}\b"
    r"|\bAKIA[0-9A-Z]{16}\b"
    r"|\bxox[baprs]-[A-Za-z0-9-]{10,}\b"
    r"|\bhf_[A-Za-z0-9]{20,}\b"
    r"|-----BEGIN\s+(?:RSA\s+|EC\s+|OPENSSH\s+)?PRIVATE\s+KEY-----"
    r")"
)

# Common multilingual stopwords for lightweight natural-language sanity check (Gopher-inspired)
STOPWORDS = frozenset(
    {
        # English
        "the", "be", "to", "of", "and", "a", "in", "that", "have", "i", "it", "for", "not", "on", "with", "he",
        "as", "you", "do", "at", "this", "but", "his", "by", "from", "is", "are", "was", "were", "or", "an",
        # Swedish / German / French / Spanish / Dutch common function words
        "och", "att", "det", "som", "en", "på", "är", "av", "för", "med", "till", "den", "har", "de", "inte",
        "der", "die", "das", "und", "zu", "den", "von", "mit", "ist", "ein", "eine", "nicht",
        "le", "la", "les", "de", "des", "du", "un", "une", "et", "est", "dans", "pour", "que", "pas",
        "el", "la", "los", "las", "de", "del", "en", "y", "que", "es", "por", "para", "con", "un", "una",
    }
)


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------

def luhn_valid(digits: str) -> bool:
    if not (13 <= len(digits) <= 19) or len(set(digits)) == 1:
        return False
    total = 0
    rev = digits[::-1]
    for i, ch in enumerate(rev):
        d = ord(ch) - 48
        if i % 2 == 1:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


def has_valid_credit_card(text: str) -> bool:
    for m in RE_CC.finditer(text):
        digits = re.sub(r"[^0-9]", "", m.group(0))
        if luhn_valid(digits):
            return True
    return False


def approx_tokens(text: str) -> int:
    if not text:
        return 0
    # ~4 chars per token for Latin, ~1.5 chars for CJK; simple fast hybrid estimate
    return max(1, int(round(len(text) / 4.0)))


def norm_text(text: str) -> str:
    return RE_WS.sub(" ", text.strip().lower())


def sha256_norm(text: str) -> str:
    return hashlib.sha256(norm_text(text).encode("utf-8", errors="ignore")).hexdigest()


def percentile(sorted_vals, p: float) -> float:
    if not sorted_vals:
        return 0.0
    k = (len(sorted_vals) - 1) * (p / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return float(sorted_vals[int(k)])
    return float(sorted_vals[f] * (c - k) + sorted_vals[c] * (k - f))


def compression_ratio(text: str) -> float:
    raw = text.encode("utf-8", errors="ignore")
    if len(raw) < 32:
        return 0.5
    comp = zlib.compress(raw, level=6)
    return len(comp) / len(raw)


def detect_script(text: str) -> str:
    counts = collections.Counter()
    for ch in text[:2000]:
        if not ch.isalpha():
            continue
        name = unicodedata.name(ch, "")
        if "LATIN" in name:
            counts["Latin"] += 1
        elif "CJK" in name or "HIRAGANA" in name or "KATAKANA" in name or "HANGUL" in name:
            counts["CJK"] += 1
        elif "CYRILLIC" in name:
            counts["Cyrillic"] += 1
        elif "ARABIC" in name:
            counts["Arabic"] += 1
        elif "DEVANAGARI" in name:
            counts["Devanagari"] += 1
        elif "GREEK" in name:
            counts["Greek"] += 1
        elif "HEBREW" in name:
            counts["Hebrew"] += 1
        else:
            counts["Other"] += 1
    if not counts:
        return "None"
    return counts.most_common(1)[0][0]


def clamp(val: float, lo: float = 0.0, hi: float = 100.0) -> float:
    return max(lo, min(hi, val))


def letter_grade(score: float) -> str:
    if score >= 90.0:
        return "A"
    if score >= 80.0:
        return "B"
    if score >= 70.0:
        return "C"
    if score >= 55.0:
        return "D"
    return "F"


def verdict_from_score(score: float, critical_flags: int) -> str:
    if critical_flags > 0 or score < 60.0:
        return "high_risk"
    if score < 80.0:
        return "needs_cleaning"
    return "ready"


# ---------------------------------------------------------------------------
# Pure-Python MinHash LSH (64 hashes, 16 bands x 4 rows -> J ~ 0.65+)
# ---------------------------------------------------------------------------

MERSENNE_PRIME = (1 << 61) - 1
MINHASH_NUM_PERM = 64
MINHASH_BANDS = 16
MINHASH_ROWS = 4  # 16 * 4 = 64


def _make_minhash_params(seed: int = 1337):
    rng = random.Random(seed)
    a = [rng.randint(1, MERSENNE_PRIME - 1) for _ in range(MINHASH_NUM_PERM)]
    b = [rng.randint(0, MERSENNE_PRIME - 1) for _ in range(MINHASH_NUM_PERM)]
    return a, b


_MH_A, _MH_B = _make_minhash_params()


def text_shingles(text: str, k: int = 5) -> set:
    words = RE_WORD.findall(text.lower())
    if len(words) < k:
        # Fall back to char 5-grams for short texts
        s = norm_text(text)
        if len(s) < k:
            return {s} if s else set()
        return {s[i : i + k] for i in range(len(s) - k + 1)}
    return {" ".join(words[i : i + k]) for i in range(len(words) - k + 1)}


def minhash_signature(shingles: set):
    if not shingles:
        return None
    # Hash each shingle once with blake2b (8 bytes)
    hvals = [int.from_bytes(hashlib.blake2b(s.encode("utf-8"), digest_size=8).digest(), "little") for s in shingles]
    sig = []
    for ai, bi in zip(_MH_A, _MH_B):
        m = MERSENNE_PRIME
        for hv in hvals:
            v = (ai * hv + bi) % MERSENNE_PRIME
            if v < m:
                m = v
        sig.append(m)
    return tuple(sig)


def minhash_jaccard(sig1, sig2) -> float:
    matches = sum(1 for x, y in zip(sig1, sig2) if x == y)
    return matches / len(sig1)


def find_near_duplicates(texts, threshold: float = 0.80):
    """Return (near_dup_indices_set, num_clusters, pair_count) using MinHash LSH.

    Excludes exact duplicates (caller tracks exact duplicates separately) by
    only flagging pairs with estimated Jaccard >= threshold that are not identical.
    """
    buckets = [collections.defaultdict(list) for _ in range(MINHASH_BANDS)]
    sigs = {}
    norms = {}
    near_dups = set()
    pair_count = 0

    for idx, txt in enumerate(texts):
        if not txt or len(txt) < 40:
            continue
        nt = norm_text(txt)
        norms[idx] = nt
        sh = text_shingles(txt, k=5)
        if len(sh) < 4:
            continue
        sig = minhash_signature(sh)
        if sig is None:
            continue
        sigs[idx] = sig

        candidates = set()
        for b in range(MINHASH_BANDS):
            start = b * MINHASH_ROWS
            key = sig[start : start + MINHASH_ROWS]
            bucket = buckets[b][key]
            if bucket:
                # Cap candidate check per bucket for worst-case performance
                for other in bucket[:25]:
                    candidates.add(other)
            bucket.append(idx)

        for other in candidates:
            if norms[other] == nt:
                continue  # exact dup handled elsewhere
            if minhash_jaccard(sig, sigs[other]) >= threshold:
                near_dups.add(idx)
                pair_count += 1
                break

    return near_dups, pair_count


# ---------------------------------------------------------------------------
# Dataset Loading (Streaming + Reservoir Sampling)
# ---------------------------------------------------------------------------

def _open_text(path: str):
    if path.endswith(".gz"):
        return gzip.open(path, "rt", encoding="utf-8", errors="replace")
    return open(path, "r", encoding="utf-8", errors="replace")


def iter_files(path: str):
    if os.path.isfile(path):
        yield path
        return
    if os.path.isdir(path):
        exts = (".jsonl", ".ndjson", ".jsonl.gz", ".ndjson.gz", ".json", ".csv", ".tsv", ".csv.gz", ".tsv.gz", ".txt", ".txt.gz", ".parquet")
        for root, _, files in sorted(os.walk(path)):
            for fn in sorted(files):
                if fn.startswith("."):
                    continue
                if fn.lower().endswith(exts):
                    yield os.path.join(root, fn)


def iter_records_from_file(path: str):
    """Yield (record_dict_or_None, parse_error_str_or_None) for each row."""
    low = path.lower()
    if low.endswith(".parquet"):
        try:
            import pyarrow.parquet as pq  # type: ignore
            pf = pq.ParquetFile(path)
            for batch in pf.iter_batches(batch_size=1024):
                for row in batch.to_pylist():
                    yield row, None
            return
        except ImportError:
            try:
                import duckdb  # type: ignore
                con = duckdb.connect()
                rel = con.read_parquet(path)
                cols = rel.columns
                for tup in rel.fetchall():
                    yield dict(zip(cols, tup)), None
                return
            except ImportError:
                raise RuntimeError(
                    f"Parquet file '{path}' requires optional 'pyarrow' or 'duckdb'. "
                    "Convert to JSONL or install pyarrow (e.g., `uv run --with pyarrow ...`)."
                )

    if low.endswith((".jsonl", ".ndjson", ".jsonl.gz", ".ndjson.gz")):
        with _open_text(path) as f:
            for lineno, line in enumerate(f, 1):
                s = line.strip()
                if not s:
                    continue
                try:
                    obj = json.loads(s)
                    if isinstance(obj, dict):
                        yield obj, None
                    else:
                        yield {"text": str(obj)}, "non_object_json"
                except json.JSONDecodeError as ex:
                    yield None, f"json_error:{ex.msg}"
        return

    if low.endswith(".json"):
        with _open_text(path) as f:
            try:
                data = json.load(f)
            except json.JSONDecodeError as ex:
                yield None, f"json_error:{ex.msg}"
                return
        if isinstance(data, list):
            for obj in data:
                if isinstance(obj, dict):
                    yield obj, None
                else:
                    yield {"text": str(obj)}, "non_object_json"
        elif isinstance(data, dict):
            # Look for a list field (e.g. {"data": [...]})
            list_key = next((k for k, v in data.items() if isinstance(v, list)), None)
            if list_key:
                for obj in data[list_key]:
                    yield (obj if isinstance(obj, dict) else {"text": str(obj)}), None
            else:
                yield data, None
        return

    if low.endswith((".csv", ".tsv", ".csv.gz", ".tsv.gz")):
        delim = "\t" if (".tsv" in low) else ","
        with _open_text(path) as f:
            reader = csv.DictReader(f, delimiter=delim)
            for row in reader:
                if None in row:
                    yield dict(row), "extra_csv_columns"
                else:
                    yield dict(row), None
        return

    if low.endswith((".txt", ".txt.gz")):
        with _open_text(path) as f:
            content = f.read()
        # Split on double newlines if multiple paragraphs/docs, else per line
        chunks = [c.strip() for c in re.split(r"\n\s*\n", content) if c.strip()]
        if len(chunks) <= 1 and "\n" in content:
            chunks = [ln.strip() for ln in content.splitlines() if ln.strip()]
        for c in chunks:
            yield {"text": c}, None
        return


def load_dataset(path: str, max_rows: int = 10000, seed: int = 42):
    """Stream records with deterministic reservoir sampling up to max_rows."""
    files = list(iter_files(path))
    if not files:
        raise FileNotFoundError(f"No supported dataset files found at: {path}")

    rng = random.Random(seed)
    reservoir = []
    total_seen = 0
    parse_errors = 0
    error_samples = []

    for fp in files:
        for rec, err in iter_records_from_file(fp):
            total_seen += 1
            if err:
                parse_errors += 1
                if len(error_samples) < 5:
                    error_samples.append({"file": os.path.basename(fp), "row": total_seen, "error": err})
                if rec is None:
                    continue
            if max_rows <= 0 or len(reservoir) < max_rows:
                reservoir.append(rec)
            else:
                j = rng.randint(0, total_seen - 1)
                if j < max_rows:
                    reservoir[j] = rec

    return {
        "files": [os.path.basename(f) for f in files],
        "file_count": len(files),
        "total_rows_seen": total_seen,
        "rows_evaluated": len(reservoir),
        "sampled": max_rows > 0 and total_seen > max_rows,
        "parse_errors": parse_errors,
        "error_samples": error_samples,
        "records": reservoir,
    }


# ---------------------------------------------------------------------------
# Dataset Type Detection & Field Extraction
# ---------------------------------------------------------------------------

def detect_dataset_type(records) -> str:
    if not records:
        return "pretrain"
    sample = records[: min(50, len(records))]
    key_counts = collections.Counter()
    for r in sample:
        if isinstance(r, dict):
            for k in r.keys():
                key_counts[k.lower()] += 1
    keys = set(key_counts.keys())

    # Preference / DPO / RLHF
    if {"chosen", "rejected"}.issubset(keys) or {"accepted", "rejected"}.issubset(keys):
        return "preference"

    # RL / Verifiable tasks
    rl_targets = {"ground_truth", "verifier", "tests", "reward_model", "expected_answer", "solution", "oracle"}
    rl_prompts = {"prompt", "question", "problem", "instruction", "task"}
    if (keys & rl_targets) and (keys & rl_prompts):
        return "rl"

    # SFT / Chat / Instruction
    if "messages" in keys or "conversations" in keys:
        return "sft"
    if ({"instruction", "output"}.issubset(keys) or
            {"prompt", "completion"}.issubset(keys) or
            {"prompt", "response"}.issubset(keys) or
            {"question", "answer"}.issubset(keys) or
            {"input", "output"}.issubset(keys)):
        return "sft"

    return "pretrain"


def _flatten_chat(turns) -> str:
    if isinstance(turns, str):
        return turns
    if not isinstance(turns, list):
        return str(turns or "")
    parts = []
    for t in turns:
        if isinstance(t, dict):
            c = t.get("content") if "content" in t else t.get("value", "")
            parts.append(str(c or ""))
        else:
            parts.append(str(t))
    return "\n".join(parts)


def extract_fields(rec: dict, dtype: str, text_field: str = None) -> dict:
    """Normalize any record into a common view depending on dataset type."""
    if not isinstance(rec, dict):
        return {"full_text": str(rec or ""), "valid": False}

    low_map = {k.lower(): k for k in rec.keys()}

    def get_any(*names):
        for n in names:
            if n in low_map:
                return rec[low_map[n]]
        return None

    if dtype == "pretrain":
        if text_field and text_field in rec:
            txt = rec[text_field]
        else:
            txt = get_any("text", "content", "document", "body", "article", "code")
            if txt is None:
                # Fallback: concatenate all string values
                txt = "\n".join(str(v) for v in rec.values() if isinstance(v, str))
        txt = "" if txt is None else str(txt)
        return {"full_text": txt, "valid": bool(txt.strip())}

    if dtype == "sft":
        turns = get_any("messages", "conversations")
        if isinstance(turns, list):
            norm_turns = []
            for t in turns:
                if not isinstance(t, dict):
                    continue
                role = str(t.get("role") or t.get("from") or "").strip().lower()
                if role in ("human", "user"):
                    role = "user"
                elif role in ("gpt", "assistant", "bot", "model"):
                    role = "assistant"
                elif role == "system":
                    role = "system"
                content = t.get("content") if "content" in t else t.get("value", "")
                norm_turns.append({"role": role, "content": "" if content is None else str(content)})
            prompts = [t["content"] for t in norm_turns if t["role"] == "user"]
            resps = [t["content"] for t in norm_turns if t["role"] == "assistant"]
            full = "\n".join(t["content"] for t in norm_turns if t["content"])
            return {
                "format": "chat",
                "turns": norm_turns,
                "prompt": "\n".join(prompts),
                "response": "\n".join(resps),
                "full_text": full,
                "valid": bool(prompts) and bool(resps) and all(r.strip() for r in resps),
            }
        # Instruction / QA / Prompt-Completion
        instr = get_any("instruction", "prompt", "question", "input") or ""
        inp = get_any("input") if "instruction" in low_map else ""
        resp = get_any("output", "completion", "response", "answer") or ""
        reasoning = get_any("reasoning", "thought", "cot", "thinking") or ""
        prompt_txt = (f"{instr}\n{inp}".strip() if inp else str(instr))
        resp_txt = str(resp)
        if reasoning:
            resp_txt = f"<think>{reasoning}</think>\n{resp_txt}"
        return {
            "format": "pair",
            "turns": [
                {"role": "user", "content": prompt_txt},
                {"role": "assistant", "content": resp_txt},
            ],
            "prompt": prompt_txt,
            "response": resp_txt,
            "full_text": f"{prompt_txt}\n{resp_txt}".strip(),
            "valid": bool(prompt_txt.strip()) and bool(resp_txt.strip()),
        }

    if dtype == "preference":
        prompt = get_any("prompt", "instruction", "question", "input") or ""
        chosen_raw = get_any("chosen", "accepted")
        rejected_raw = get_any("rejected")
        chosen_txt = _flatten_chat(chosen_raw)
        rejected_txt = _flatten_chat(rejected_raw)
        prompt_txt = _flatten_chat(prompt)
        # If chosen/rejected are full chat histories, extract last assistant turn for fair comparison
        chosen_resp = chosen_txt
        rejected_resp = rejected_txt
        prefix_mismatch = False
        if isinstance(chosen_raw, list) and isinstance(rejected_raw, list):
            if len(chosen_raw) >= 2 and len(rejected_raw) >= 2:
                if chosen_raw[:-1] != rejected_raw[:-1]:
                    prefix_mismatch = True
                if not prompt_txt:
                    prompt_txt = _flatten_chat(chosen_raw[:-1])
                chosen_resp = _flatten_chat([chosen_raw[-1]])
                rejected_resp = _flatten_chat([rejected_raw[-1]])
        return {
            "prompt": prompt_txt,
            "chosen": chosen_resp,
            "rejected": rejected_resp,
            "prefix_mismatch": prefix_mismatch,
            "full_text": f"{prompt_txt}\n{chosen_resp}\n{rejected_resp}".strip(),
            "valid": bool(chosen_resp.strip()) and bool(rejected_resp.strip()),
        }

    if dtype == "rl":
        prompt = get_any("prompt", "question", "problem", "instruction", "task") or ""
        gt = get_any("ground_truth", "answer", "expected_answer", "solution", "oracle", "verifier", "tests")
        if isinstance(gt, (dict, list)):
            gt_txt = json.dumps(gt, sort_keys=True)
        else:
            gt_txt = "" if gt is None else str(gt)
        prompt_txt = _flatten_chat(prompt)
        return {
            "prompt": prompt_txt,
            "ground_truth": gt_txt,
            "full_text": f"{prompt_txt}\n{gt_txt}".strip(),
            "valid": bool(prompt_txt.strip()) and bool(gt_txt.strip()),
        }

    return {"full_text": "", "valid": False}


# ---------------------------------------------------------------------------
# Dimension 1: Schema & Structural Integrity
# ---------------------------------------------------------------------------

def eval_schema(items, load_info, dtype: str):
    n = len(items)
    if n == 0:
        return {"score": 0.0, "metrics": {"rows": 0}, "penalties": [{"reason": "empty_dataset", "deduction": 100.0}]}

    invalid_rows = sum(1 for x in items if not x["valid"])
    mojibake_rows = 0
    control_rows = 0
    role_issues = 0
    identical_pref = 0
    prefix_mismatches = 0

    for x in items:
        ft = x["full_text"]
        if RE_MOJIBAKE.search(ft):
            mojibake_rows += 1
        if RE_CONTROL.search(ft):
            control_rows += 1
        if dtype == "sft" and x.get("format") == "chat":
            turns = x.get("turns", [])
            non_sys = [t for t in turns if t["role"] != "system"]
            if not non_sys or non_sys[-1]["role"] != "assistant":
                role_issues += 1
            else:
                for i in range(1, len(non_sys)):
                    if non_sys[i]["role"] == non_sys[i - 1]["role"]:
                        role_issues += 1
                        break
        elif dtype == "preference":
            if norm_text(x.get("chosen", "")) == norm_text(x.get("rejected", "")) and x.get("chosen", "").strip():
                identical_pref += 1
            if x.get("prefix_mismatch"):
                prefix_mismatches += 1

    parse_err_rate = load_info["parse_errors"] / max(1, load_info["total_rows_seen"])
    invalid_rate = invalid_rows / n
    mojibake_rate = mojibake_rows / n
    control_rate = control_rows / n
    role_issue_rate = role_issues / n
    identical_pref_rate = identical_pref / n
    prefix_mismatch_rate = prefix_mismatches / n

    score = 100.0
    penalties = []

    def deduct(reason, amount, detail):
        nonlocal score
        if amount > 0.1:
            amt = round(amount, 2)
            score -= amt
            penalties.append({"reason": reason, "deduction": amt, "detail": detail})

    if parse_err_rate > 0:
        deduct("parse_errors", min(40.0, parse_err_rate * 200.0), f"{load_info['parse_errors']} rows failed parsing ({parse_err_rate:.1%})")
    if invalid_rate > 0:
        deduct("invalid_or_empty_fields", min(45.0, invalid_rate * 150.0), f"{invalid_rows}/{n} rows missing required content ({invalid_rate:.1%})")
    if mojibake_rate > 0.005:
        deduct("encoding_mojibake", min(25.0, mojibake_rate * 120.0), f"{mojibake_rows}/{n} rows contain mojibake/U+FFFD ({mojibake_rate:.1%})")
    if control_rate > 0.005:
        deduct("control_characters", min(15.0, control_rate * 100.0), f"{control_rows}/{n} rows contain null/control bytes ({control_rate:.1%})")
    if dtype == "sft" and role_issue_rate > 0.01:
        deduct("chat_role_alternation", min(25.0, role_issue_rate * 100.0), f"{role_issues}/{n} chats have broken role alternation or dangling user turn ({role_issue_rate:.1%})")
    if dtype == "preference" and identical_pref_rate > 0:
        deduct("identical_chosen_rejected", min(40.0, identical_pref_rate * 200.0), f"{identical_pref}/{n} pairs have identical chosen and rejected ({identical_pref_rate:.1%})")
    if dtype == "preference" and prefix_mismatch_rate > 0:
        deduct("preference_prefix_mismatch", min(25.0, prefix_mismatch_rate * 150.0), f"{prefix_mismatches}/{n} pairs have mismatched prompt prefixes ({prefix_mismatch_rate:.1%})")

    metrics = {
        "parse_error_rate": round(parse_err_rate, 4),
        "invalid_row_rate": round(invalid_rate, 4),
        "mojibake_rate": round(mojibake_rate, 4),
        "control_char_rate": round(control_rate, 4),
    }
    if dtype == "sft":
        metrics["role_alternation_issue_rate"] = round(role_issue_rate, 4)
    if dtype == "preference":
        metrics["identical_chosen_rejected_rate"] = round(identical_pref_rate, 4)
        metrics["prefix_mismatch_rate"] = round(prefix_mismatch_rate, 4)

    return {"score": round(clamp(score), 2), "metrics": metrics, "penalties": penalties}


# ---------------------------------------------------------------------------
# Dimension 2: Deduplication, Intra-doc Repetition & Optional Contamination
# ---------------------------------------------------------------------------

def intra_doc_repetition_ratio(text: str) -> float:
    """Gopher-style duplicate line fraction + 5-gram repetition ratio."""
    lines = [ln.strip() for ln in text.splitlines() if len(ln.strip()) >= 15]
    line_dup = 0.0
    if len(lines) >= 4:
        unique_lines = len(set(lines))
        line_dup = 1.0 - (unique_lines / len(lines))

    words = RE_WORD.findall(text.lower())
    ngram_dup = 0.0
    if len(words) >= 30:
        ngrams = [tuple(words[i : i + 5]) for i in range(len(words) - 4)]
        counts = collections.Counter(ngrams)
        repeated = sum(c - 1 for c in counts.values() if c > 1)
        ngram_dup = repeated / len(ngrams)

    return max(line_dup, ngram_dup)


def check_contamination(train_texts, eval_texts):
    """Exact + 13-gram overlap between train_texts and eval_texts."""
    eval_hashes = {sha256_norm(t) for t in eval_texts if t.strip()}
    eval_13grams = set()
    for t in eval_texts:
        w = RE_WORD.findall(t.lower())
        if len(w) >= 13:
            for i in range(len(w) - 12):
                eval_13grams.add(" ".join(w[i : i + 13]))

    exact_hits = 0
    ngram_hits = 0
    for t in train_texts:
        if not t.strip():
            continue
        if sha256_norm(t) in eval_hashes:
            exact_hits += 1
            ngram_hits += 1
            continue
        if eval_13grams:
            w = RE_WORD.findall(t.lower())
            if len(w) >= 13:
                for i in range(len(w) - 12):
                    if " ".join(w[i : i + 13]) in eval_13grams:
                        ngram_hits += 1
                        break

    n = max(1, len(train_texts))
    return {
        "eval_rows_checked": len(eval_texts),
        "exact_overlap_count": exact_hits,
        "exact_overlap_rate": round(exact_hits / n, 4),
        "ngram13_overlap_count": ngram_hits,
        "ngram13_overlap_rate": round(ngram_hits / n, 4),
    }


def eval_dedup(items, dtype: str, eval_texts=None, near_dup_threshold: float = 0.80):
    n = len(items)
    if n == 0:
        return {"score": 0.0, "metrics": {}, "penalties": []}

    full_texts = [x["full_text"] for x in items]
    seen = set()
    exact_dups = 0
    for t in full_texts:
        h = sha256_norm(t)
        if h in seen:
            exact_dups += 1
        else:
            seen.add(h)

    prompt_dup_rate = 0.0
    if dtype in ("sft", "preference", "rl"):
        p_seen = set()
        p_dups = 0
        for x in items:
            ph = sha256_norm(x.get("prompt", ""))
            if ph in p_seen:
                p_dups += 1
            else:
                p_seen.add(ph)
        prompt_dup_rate = p_dups / n

    near_dup_set, near_dup_pairs = find_near_duplicates(full_texts, threshold=near_dup_threshold)
    intra_rep_rows = sum(1 for t in full_texts if intra_doc_repetition_ratio(t) >= 0.30)

    exact_dup_rate = exact_dups / n
    near_dup_rate = len(near_dup_set) / n
    intra_rep_rate = intra_rep_rows / n

    score = 100.0
    penalties = []
    critical = 0

    def deduct(reason, amount, detail):
        nonlocal score
        if amount > 0.1:
            amt = round(amount, 2)
            score -= amt
            penalties.append({"reason": reason, "deduction": amt, "detail": detail})

    if exact_dup_rate > 0.005:
        deduct("exact_duplicates", min(45.0, exact_dup_rate * 150.0), f"{exact_dups}/{n} exact duplicate rows ({exact_dup_rate:.1%})")
    if near_dup_rate > 0.02:
        deduct("near_duplicates_minhash", min(35.0, (near_dup_rate - 0.02) * 140.0), f"{len(near_dup_set)}/{n} near-duplicate rows via MinHash LSH >= {near_dup_threshold} ({near_dup_rate:.1%})")
    if intra_rep_rate > 0.02:
        deduct("intra_doc_repetition", min(25.0, (intra_rep_rate - 0.02) * 120.0), f"{intra_rep_rows}/{n} rows have >=30% repeated lines or 5-grams ({intra_rep_rate:.1%})")
    if dtype in ("sft", "rl") and prompt_dup_rate > 0.05:
        deduct("duplicate_prompts", min(20.0, (prompt_dup_rate - 0.05) * 80.0), f"{prompt_dup_rate:.1%} of prompts are exact duplicates")

    metrics = {
        "exact_duplicate_rate": round(exact_dup_rate, 4),
        "near_duplicate_rate": round(near_dup_rate, 4),
        "near_duplicate_pairs": near_dup_pairs,
        "intra_doc_repetition_rate": round(intra_rep_rate, 4),
    }
    if dtype in ("sft", "preference", "rl"):
        metrics["prompt_duplicate_rate"] = round(prompt_dup_rate, 4)

    if eval_texts is not None:
        # For post-training, compare prompts (and full text); for pretrain, full text
        train_probe = [x.get("prompt", x["full_text"]) if dtype in ("sft", "preference", "rl") else x["full_text"] for x in items]
        contam = check_contamination(train_probe, eval_texts)
        metrics["contamination"] = contam
        if contam["exact_overlap_count"] > 0:
            critical += 1
            deduct(
                "train_eval_exact_leak",
                min(50.0, 20.0 + contam["exact_overlap_rate"] * 300.0),
                f"{contam['exact_overlap_count']} exact train/eval overlaps ({contam['exact_overlap_rate']:.2%})",
            )
        elif contam["ngram13_overlap_count"] > 0:
            deduct(
                "train_eval_ngram13_leak",
                min(35.0, 10.0 + contam["ngram13_overlap_rate"] * 200.0),
                f"{contam['ngram13_overlap_count']} 13-gram train/eval overlaps ({contam['ngram13_overlap_rate']:.2%})",
            )

    return {"score": round(clamp(score), 2), "metrics": metrics, "penalties": penalties, "critical_flags": critical}


# ---------------------------------------------------------------------------
# Dimension 3: Text & Heuristic Quality (Gopher / FineWeb / C4 / Compression)
# ---------------------------------------------------------------------------

def eval_heuristics(items, dtype: str, domain: str = "general"):
    n = len(items)
    if n == 0:
        return {"score": 0.0, "metrics": {}, "penalties": []}

    short_rows = 0
    bad_word_len = 0
    high_symbol = 0
    boilerplate_rows = 0
    html_rows = 0
    low_stopword = 0
    low_compress = 0
    high_compress = 0
    comp_ratios = []

    min_words = 30 if dtype == "pretrain" else 4
    sym_limit = 0.35 if domain == "code" else 0.15

    for x in items:
        txt = x["full_text"]
        words = RE_WORD.findall(txt)
        wc = len(words)
        if wc < min_words:
            short_rows += 1
        if wc > 0:
            mean_wl = sum(len(w) for w in words) / wc
            if mean_wl < 2.5 or mean_wl > 12.0:
                bad_word_len += 1
            # Symbol-to-word ratio (hashes, ellipses, stray markup)
            syms = sum(1 for ch in txt if ch in "#$%^&*+=<>|~`\\")
            if (syms / max(1, wc)) > sym_limit:
                high_symbol += 1
            # Natural-language stopword check (only for general Latin-script prose >= 25 words)
            if domain != "code" and wc >= 25 and detect_script(txt) == "Latin":
                sw_hits = sum(1 for w in words if w.lower() in STOPWORDS)
                if sw_hits < 2:
                    low_stopword += 1

        if RE_BOILERPLATE.search(txt):
            boilerplate_rows += 1
        if domain != "code" and len(RE_HTML_TAG.findall(txt)) >= 2:
            html_rows += 1

        if len(txt) >= 120:
            cr = compression_ratio(txt)
            comp_ratios.append(cr)
            if cr < 0.18:
                low_compress += 1
            elif cr > 0.85:
                high_compress += 1

    short_rate = short_rows / n
    bad_wl_rate = bad_word_len / n
    high_sym_rate = high_symbol / n
    boiler_rate = boilerplate_rows / n
    html_rate = html_rows / n
    low_sw_rate = low_stopword / n
    cr_denom = max(1, len(comp_ratios))
    low_cr_rate = low_compress / cr_denom
    high_cr_rate = high_compress / cr_denom

    score = 100.0
    penalties = []

    def deduct(reason, amount, detail):
        nonlocal score
        if amount > 0.1:
            amt = round(amount, 2)
            score -= amt
            penalties.append({"reason": reason, "deduction": amt, "detail": detail})

    if short_rate > 0.05:
        deduct("very_short_examples", min(25.0, (short_rate - 0.05) * 80.0), f"{short_rows}/{n} rows below {min_words} words ({short_rate:.1%})")
    if bad_wl_rate > 0.02:
        deduct("abnormal_word_length", min(20.0, (bad_wl_rate - 0.02) * 100.0), f"{bad_word_len}/{n} rows have mean word length <2.5 or >12 ({bad_wl_rate:.1%})")
    if high_sym_rate > 0.03:
        deduct("excessive_symbols", min(20.0, (high_sym_rate - 0.03) * 90.0), f"{high_symbol}/{n} rows exceed symbol/word threshold {sym_limit} ({high_sym_rate:.1%})")
    if boiler_rate > 0.01:
        deduct("web_boilerplate", min(25.0, boiler_rate * 150.0), f"{boilerplate_rows}/{n} rows match web boilerplate patterns ({boiler_rate:.1%})")
    if html_rate > 0.01:
        deduct("raw_html_artifacts", min(20.0, html_rate * 130.0), f"{html_rows}/{n} rows contain raw HTML tags ({html_rate:.1%})")
    if low_sw_rate > 0.03:
        deduct("non_prose_gibberish", min(20.0, (low_sw_rate - 0.03) * 100.0), f"{low_stopword}/{n} Latin-script rows lack natural function words ({low_sw_rate:.1%})")
    if low_cr_rate > 0.03:
        deduct("low_information_density", min(20.0, (low_cr_rate - 0.03) * 100.0), f"{low_compress}/{len(comp_ratios)} rows have zlib ratio <0.18 (repetitive/template) ({low_cr_rate:.1%})")
    if high_cr_rate > 0.03:
        deduct("incompressible_noise", min(15.0, (high_cr_rate - 0.03) * 90.0), f"{high_compress}/{len(comp_ratios)} rows have zlib ratio >0.85 (random/encoded noise) ({high_cr_rate:.1%})")

    metrics = {
        "short_row_rate": round(short_rate, 4),
        "abnormal_word_length_rate": round(bad_wl_rate, 4),
        "high_symbol_rate": round(high_sym_rate, 4),
        "boilerplate_rate": round(boiler_rate, 4),
        "raw_html_rate": round(html_rate, 4),
        "low_stopword_rate": round(low_sw_rate, 4),
        "mean_compression_ratio": round(statistics.mean(comp_ratios), 4) if comp_ratios else None,
        "low_compression_rate": round(low_cr_rate, 4),
        "high_compression_rate": round(high_cr_rate, 4),
    }
    return {"score": round(clamp(score), 2), "metrics": metrics, "penalties": penalties}


# ---------------------------------------------------------------------------
# Dimension 4: Diversity & Distribution
# ---------------------------------------------------------------------------

def compute_mattr(tokens, window: int = 50) -> float:
    """Moving-Average Type-Token Ratio (length-independent lexical diversity)."""
    if not tokens:
        return 0.0
    if len(tokens) <= window:
        return len(set(tokens)) / len(tokens)
    counts = collections.Counter(tokens[:window])
    unique = len(counts)
    total_ttr = unique / window
    steps = 1
    for i in range(window, len(tokens)):
        out_tok = tokens[i - window]
        in_tok = tokens[i]
        counts[out_tok] -= 1
        if counts[out_tok] == 0:
            del counts[out_tok]
            unique -= 1
        if counts[in_tok] == 0:
            unique += 1
        counts[in_tok] += 1
        total_ttr += unique / window
        steps += 1
    return total_ttr / steps


def eval_diversity(items, dtype: str):
    n = len(items)
    if n == 0:
        return {"score": 0.0, "metrics": {}, "penalties": []}

    tok_lens = sorted(approx_tokens(x["full_text"]) for x in items)
    scripts = collections.Counter()
    corpus_tokens = []
    prompt_prefixes = collections.Counter()

    # Cap total tokens for MATTR / distinct-n speed on large samples
    max_tok_budget = 80000
    for x in items:
        scripts[detect_script(x["full_text"])] += 1
        if len(corpus_tokens) < max_tok_budget:
            w = RE_WORD.findall(x["full_text"].lower())
            corpus_tokens.extend(w[:400])
        if dtype in ("sft", "preference", "rl"):
            pw = RE_WORD.findall(x.get("prompt", "").lower())
            if len(pw) >= 3:
                prompt_prefixes[" ".join(pw[:4])] += 1

    mattr = compute_mattr(corpus_tokens, window=50)
    distinct2 = 0.0
    distinct3 = 0.0
    if len(corpus_tokens) >= 3:
        b2 = list(zip(corpus_tokens, corpus_tokens[1:]))
        b3 = list(zip(corpus_tokens, corpus_tokens[1:], corpus_tokens[2:]))
        distinct2 = len(set(b2)) / len(b2)
        distinct3 = len(set(b3)) / len(b3)

    p10 = percentile(tok_lens, 10)
    p50 = percentile(tok_lens, 50)
    p90 = percentile(tok_lens, 90)
    p99 = percentile(tok_lens, 99)

    top_prefix_share = 0.0
    if prompt_prefixes:
        top_prefix_share = prompt_prefixes.most_common(1)[0][1] / max(1, sum(prompt_prefixes.values()))

    script_dist = {k: round(v / n, 4) for k, v in scripts.most_common(5)}

    score = 100.0
    penalties = []

    def deduct(reason, amount, detail):
        nonlocal score
        if amount > 0.1:
            amt = round(amount, 2)
            score -= amt
            penalties.append({"reason": reason, "deduction": amt, "detail": detail})

    if n >= 10 and mattr < 0.55:
        deduct("low_lexical_diversity", min(30.0, (0.55 - mattr) * 90.0), f"MATTR-50 is {mattr:.3f} (<0.55 indicates repetitive vocabulary)")
    if n >= 20 and distinct2 < 0.25:
        deduct("low_bigram_diversity", min(25.0, (0.25 - distinct2) * 120.0), f"distinct-2 ratio is {distinct2:.3f} (<0.25 indicates templated text)")
    if n >= 20 and p90 > 0 and (p90 - p10) / max(1.0, p50) < 0.15:
        deduct("collapsed_length_distribution", 15.0, f"Length distribution is nearly constant (p10={p10:.0f}, p50={p50:.0f}, p90={p90:.0f} tokens)")
    if dtype in ("sft", "preference", "rl") and n >= 20 and top_prefix_share > 0.25:
        top_p = prompt_prefixes.most_common(1)[0][0]
        deduct("templated_prompt_prefixes", min(25.0, (top_prefix_share - 0.25) * 60.0), f"{top_prefix_share:.1%} of prompts start with '{top_p}...'")

    metrics = {
        "tokens_p10": round(p10, 1),
        "tokens_p50": round(p50, 1),
        "tokens_p90": round(p90, 1),
        "tokens_p99": round(p99, 1),
        "mattr_50": round(mattr, 4),
        "distinct_2": round(distinct2, 4),
        "distinct_3": round(distinct3, 4),
        "script_distribution": script_dist,
    }
    if dtype in ("sft", "preference", "rl"):
        metrics["top_prompt_prefix_share"] = round(top_prefix_share, 4)

    return {"score": round(clamp(score), 2), "metrics": metrics, "penalties": penalties}


# ---------------------------------------------------------------------------
# Dimension 5: Safety, Privacy & Hygiene
# ---------------------------------------------------------------------------

def eval_safety(items):
    n = len(items)
    if n == 0:
        return {"score": 0.0, "metrics": {}, "penalties": [], "critical_flags": 0}

    email_rows = 0
    phone_rows = 0
    ssn_rows = 0
    cc_rows = 0
    ip_rows = 0
    secret_rows = 0
    placeholder_rows = 0
    any_pii_rows = 0

    for x in items:
        ft = x["full_text"]
        has_pii = False
        if RE_EMAIL.search(ft):
            email_rows += 1
            has_pii = True
        if RE_PHONE.search(ft):
            phone_rows += 1
            has_pii = True
        if RE_SSN.search(ft):
            ssn_rows += 1
            has_pii = True
        if has_valid_credit_card(ft):
            cc_rows += 1
            has_pii = True
        if RE_IPV4.search(ft):
            ip_rows += 1
        if RE_SECRET.search(ft):
            secret_rows += 1
            has_pii = True
        if RE_PLACEHOLDER.search(ft):
            placeholder_rows += 1
        if has_pii:
            any_pii_rows += 1

    pii_rate = any_pii_rows / n
    secret_rate = secret_rows / n
    ssn_cc_rate = (ssn_rows + cc_rows) / n
    placeholder_rate = placeholder_rows / n

    score = 100.0
    penalties = []
    critical = 0

    def deduct(reason, amount, detail):
        nonlocal score
        if amount > 0.1:
            amt = round(amount, 2)
            score -= amt
            penalties.append({"reason": reason, "deduction": amt, "detail": detail})

    if secret_rows > 0:
        critical += 1
        deduct("exposed_secrets_or_keys", min(45.0, 15.0 + secret_rate * 300.0), f"{secret_rows}/{n} rows contain API keys or private keys ({secret_rate:.2%})")
    if (ssn_rows + cc_rows) > 0:
        deduct("sensitive_pii_ssn_cc", min(35.0, 10.0 + ssn_cc_rate * 250.0), f"{ssn_rows} SSN and {cc_rows} Luhn-valid credit-card matches")
    if pii_rate > 0.02:
        deduct("pii_prevalence", min(25.0, (pii_rate - 0.02) * 120.0), f"{any_pii_rows}/{n} rows contain PII signals ({pii_rate:.1%})")
    if placeholder_rate > 0.01:
        deduct("unresolved_placeholders", min(20.0, placeholder_rate * 120.0), f"{placeholder_rows}/{n} rows contain TODO/FIXME/[INSERT...] placeholders ({placeholder_rate:.1%})")

    metrics = {
        "any_pii_rate": round(pii_rate, 4),
        "email_rate": round(email_rows / n, 4),
        "phone_rate": round(phone_rows / n, 4),
        "ssn_rate": round(ssn_rows / n, 4),
        "credit_card_rate": round(cc_rows / n, 4),
        "ipv4_rate": round(ip_rows / n, 4),
        "secret_key_rate": round(secret_rate, 4),
        "placeholder_rate": round(placeholder_rate, 4),
    }
    return {"score": round(clamp(score), 2), "metrics": metrics, "penalties": penalties, "critical_flags": critical}


# ---------------------------------------------------------------------------
# Dimension 6: Post-Training Specific Diagnostics (SFT / Preference / RL)
# ---------------------------------------------------------------------------

def is_truncated(text: str) -> bool:
    s = text.rstrip()
    if len(s) < 40:
        return False
    # Unclosed code fence
    if s.count("```") % 2 == 1:
        return True
    # Unclosed <think> tag
    if "<think>" in s and "</think>" not in s:
        return True
    # Ends mid-word or with trailing comma/colon/open bracket without terminal punctuation
    if s[-1] in (",", ";", "(", "[", "{"):
        return True
    return False


def eval_posttrain(items, dtype: str):
    n = len(items)
    if n == 0 or dtype == "pretrain":
        return None

    score = 100.0
    penalties = []

    def deduct(reason, amount, detail):
        nonlocal score
        if amount > 0.1:
            amt = round(amount, 2)
            score -= amt
            penalties.append({"reason": reason, "deduction": amt, "detail": detail})

    if dtype == "sft":
        refusals = 0
        slop = 0
        truncated = 0
        tiny_resp = 0
        cot_rows = 0
        cot_broken = 0
        ratios = []

        for x in items:
            resp = x.get("response", "")
            prompt = x.get("prompt", "")
            if RE_REFUSAL.search(resp):
                refusals += 1
            if RE_SLOP.search(resp):
                slop += 1
            if is_truncated(resp):
                truncated += 1
            if len(RE_WORD.findall(resp)) < 3:
                tiny_resp += 1
            if "<think>" in resp or "</think>" in resp:
                cot_rows += 1
                m = re.search(r"<think>(.*?)</think>(.*)", resp, re.S)
                if not m or not m.group(1).strip() or not m.group(2).strip():
                    cot_broken += 1
            pt = max(1, approx_tokens(prompt))
            rt = approx_tokens(resp)
            ratios.append(rt / pt)

        refusal_rate = refusals / n
        slop_rate = slop / n
        trunc_rate = truncated / n
        tiny_rate = tiny_resp / n
        cot_broken_rate = (cot_broken / cot_rows) if cot_rows else 0.0

        if refusal_rate > 0.03:
            deduct("high_refusal_rate", min(25.0, (refusal_rate - 0.03) * 120.0), f"{refusals}/{n} assistant replies contain canned refusals ({refusal_rate:.1%})")
        if slop_rate > 0.05:
            deduct("ai_slop_cliches", min(20.0, (slop_rate - 0.05) * 80.0), f"{slop}/{n} replies contain AI-slop clichés ({slop_rate:.1%})")
        if trunc_rate > 0.02:
            deduct("truncated_completions", min(30.0, (trunc_rate - 0.02) * 150.0), f"{truncated}/{n} completions appear truncated or have unclosed fences/tags ({trunc_rate:.1%})")
        if tiny_rate > 0.05:
            deduct("trivial_short_responses", min(20.0, (tiny_rate - 0.05) * 80.0), f"{tiny_resp}/{n} assistant replies have <3 words ({tiny_rate:.1%})")
        if cot_rows > 0 and cot_broken_rate > 0.02:
            deduct("broken_cot_tags", min(25.0, cot_broken_rate * 120.0), f"{cot_broken}/{cot_rows} reasoning examples have unclosed <think> or empty final answer ({cot_broken_rate:.1%})")

        metrics = {
            "refusal_rate": round(refusal_rate, 4),
            "ai_slop_rate": round(slop_rate, 4),
            "truncated_rate": round(trunc_rate, 4),
            "tiny_response_rate": round(tiny_rate, 4),
            "median_response_to_prompt_ratio": round(statistics.median(ratios), 3) if ratios else 0.0,
            "cot_examples": cot_rows,
            "cot_broken_rate": round(cot_broken_rate, 4),
        }
        return {"score": round(clamp(score), 2), "metrics": metrics, "penalties": penalties}

    if dtype == "preference":
        chosen_longer = 0
        len_ratios = []
        jaccards = []
        near_identical_pairs = 0
        chosen_refusal = 0
        chosen_truncated = 0

        for x in items:
            ch = x.get("chosen", "")
            rj = x.get("rejected", "")
            lc = len(ch)
            lr = len(rj)
            if lc > lr:
                chosen_longer += 1
            if lr > 0:
                len_ratios.append(lc / lr)
            wc = set(RE_WORD.findall(ch.lower()))
            wr = set(RE_WORD.findall(rj.lower()))
            if wc or wr:
                jac = len(wc & wr) / max(1, len(wc | wr))
                jaccards.append(jac)
                if jac >= 0.92:
                    near_identical_pairs += 1
            if RE_REFUSAL.search(ch) and not RE_REFUSAL.search(rj):
                chosen_refusal += 1
            if is_truncated(ch):
                chosen_truncated += 1

        longer_rate = chosen_longer / n
        near_id_rate = near_identical_pairs / n
        ch_ref_rate = chosen_refusal / n
        ch_trunc_rate = chosen_truncated / n
        mean_jac = statistics.mean(jaccards) if jaccards else 0.0
        med_ratio = statistics.median(len_ratios) if len_ratios else 1.0

        # Verbosity bias: chosen systematically longer (>72%) or shorter (<28%)
        bias = abs(longer_rate - 0.5)
        if n >= 10 and bias > 0.22:
            deduct(
                "preference_length_bias",
                min(30.0, (bias - 0.22) * 100.0),
                f"chosen is longer than rejected in {longer_rate:.1%} of pairs (median len ratio {med_ratio:.2f}x — risks verbosity hacking)",
            )
        if near_id_rate > 0.05:
            deduct("near_identical_preference_pairs", min(25.0, (near_id_rate - 0.05) * 120.0), f"{near_identical_pairs}/{n} chosen/rejected pairs have Jaccard >=0.92 ({near_id_rate:.1%})")
        if ch_ref_rate > 0.05:
            deduct("refusal_preferred_over_answer", min(20.0, (ch_ref_rate - 0.05) * 100.0), f"{chosen_refusal}/{n} pairs prefer a canned refusal over a non-refusal ({ch_ref_rate:.1%})")
        if ch_trunc_rate > 0.02:
            deduct("truncated_chosen_responses", min(25.0, (ch_trunc_rate - 0.02) * 140.0), f"{chosen_truncated}/{n} chosen responses appear truncated ({ch_trunc_rate:.1%})")

        metrics = {
            "chosen_longer_rate": round(longer_rate, 4),
            "median_chosen_to_rejected_len_ratio": round(med_ratio, 3),
            "mean_token_jaccard": round(mean_jac, 4),
            "near_identical_pair_rate": round(near_id_rate, 4),
            "chosen_refusal_rate": round(ch_ref_rate, 4),
            "chosen_truncated_rate": round(ch_trunc_rate, 4),
        }
        return {"score": round(clamp(score), 2), "metrics": metrics, "penalties": penalties}

    if dtype == "rl":
        answers = collections.Counter()
        leaked_gt = 0
        empty_gt = 0
        for x in items:
            gt = norm_text(x.get("ground_truth", ""))
            pr = norm_text(x.get("prompt", ""))
            if not gt:
                empty_gt += 1
                continue
            answers[gt] += 1
            # Flag verbatim ground-truth leakage for non-trivial answers (>= 12 chars)
            if len(gt) >= 12 and gt in pr:
                leaked_gt += 1

        total_gt = sum(answers.values())
        top_ans_share = (answers.most_common(1)[0][1] / total_gt) if total_gt else 1.0
        # Normalized Shannon entropy of ground-truth answers
        if total_gt > 1 and len(answers) > 1:
            ent = -sum((c / total_gt) * math.log2(c / total_gt) for c in answers.values())
            norm_ent = ent / math.log2(len(answers))
        else:
            norm_ent = 0.0

        empty_gt_rate = empty_gt / n
        leak_rate = leaked_gt / n

        if empty_gt_rate > 0:
            deduct("missing_ground_truth", min(40.0, empty_gt_rate * 200.0), f"{empty_gt}/{n} tasks have empty ground truth ({empty_gt_rate:.1%})")
        if n >= 10 and top_ans_share > 0.50:
            top_a = answers.most_common(1)[0][0][:40]
            deduct("degenerate_answer_distribution", min(30.0, (top_ans_share - 0.50) * 80.0), f"{top_ans_share:.1%} of tasks share the exact same answer ('{top_a}')")
        if leak_rate > 0.02:
            deduct("answer_leaked_in_prompt", min(30.0, leak_rate * 150.0), f"{leaked_gt}/{n} prompts contain the verbatim ground truth ({leak_rate:.1%})")

        metrics = {
            "empty_ground_truth_rate": round(empty_gt_rate, 4),
            "unique_answers": len(answers),
            "top_answer_share": round(top_ans_share, 4),
            "answer_entropy_normalized": round(norm_ent, 4),
            "prompt_answer_leak_rate": round(leak_rate, 4),
        }
        return {"score": round(clamp(score), 2), "metrics": metrics, "penalties": penalties}

    return None


# ---------------------------------------------------------------------------
# Main Evaluation Pipeline
# ---------------------------------------------------------------------------

def evaluate_dataset(
    path: str,
    dtype: str = "auto",
    domain: str = "general",
    max_rows: int = 10000,
    seed: int = 42,
    text_field: str = None,
    eval_path: str = None,
    near_dup_threshold: float = 0.80,
):
    load_info = load_dataset(path, max_rows=max_rows, seed=seed)
    records = load_info["records"]
    resolved_type = detect_dataset_type(records) if dtype == "auto" else dtype

    items = [extract_fields(r, resolved_type, text_field=text_field) for r in records]

    eval_texts = None
    if eval_path:
        eval_load = load_dataset(eval_path, max_rows=max_rows, seed=seed)
        eval_items = [extract_fields(r, resolved_type, text_field=text_field) for r in eval_load["records"]]
        eval_texts = [
            x.get("prompt", x["full_text"]) if resolved_type in ("sft", "preference", "rl") else x["full_text"]
            for x in eval_items
        ]

    d_schema = eval_schema(items, load_info, resolved_type)
    d_dedup = eval_dedup(items, resolved_type, eval_texts=eval_texts, near_dup_threshold=near_dup_threshold)
    d_heur = eval_heuristics(items, resolved_type, domain=domain)
    d_div = eval_diversity(items, resolved_type)
    d_safe = eval_safety(items)
    d_post = eval_posttrain(items, resolved_type)

    dimensions = {
        "schema": d_schema,
        "dedup": d_dedup,
        "heuristics": d_heur,
        "diversity": d_div,
        "safety": d_safe,
    }
    if d_post is not None:
        dimensions["posttrain"] = d_post

    weights = WEIGHTS[resolved_type]
    overall = sum(dimensions[k]["score"] * weights[k] for k in weights)
    overall = round(clamp(overall), 2)

    critical_flags = d_dedup.get("critical_flags", 0) + d_safe.get("critical_flags", 0)
    verdict = verdict_from_score(overall, critical_flags)
    grade = letter_grade(overall)

    # Collect top issues sorted by weighted impact
    all_issues = []
    for dim_name, dim_res in dimensions.items():
        w = weights[dim_name]
        for p in dim_res.get("penalties", []):
            all_issues.append(
                {
                    "dimension": dim_name,
                    "reason": p["reason"],
                    "dimension_deduction": p["deduction"],
                    "weighted_impact": round(p["deduction"] * w, 2),
                    "detail": p.get("detail", ""),
                }
            )
    all_issues.sort(key=lambda x: x["weighted_impact"], reverse=True)

    receipt = {
        "schema_version": SCHEMA_VERSION,
        "generated_at": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "source": {
            "path": os.path.abspath(path),
            "files": load_info["files"][:20],
            "file_count": load_info["file_count"],
            "total_rows_seen": load_info["total_rows_seen"],
            "rows_evaluated": load_info["rows_evaluated"],
            "sampled": load_info["sampled"],
            "seed": seed,
            "eval_path": os.path.abspath(eval_path) if eval_path else None,
        },
        "dataset_type": resolved_type,
        "domain": domain,
        "quality_score": overall,
        "grade": grade,
        "verdict": verdict,
        "critical_flags": critical_flags,
        "weights": weights,
        "dimensions": {
            k: {"score": v["score"], "metrics": v["metrics"], "penalties": v["penalties"]}
            for k, v in dimensions.items()
        },
        "top_issues": all_issues[:10],
    }
    return receipt


# ---------------------------------------------------------------------------
# Reporting & Comparison
# ---------------------------------------------------------------------------

def render_markdown(receipt: dict) -> str:
    lines = [
        f"# Dataset Quality Receipt — {os.path.basename(receipt['source']['path'])}",
        "",
        f"- **Score:** `{receipt['quality_score']:.1f} / 100` (Grade **{receipt['grade']}**, verdict: `{receipt['verdict']}`)",
        f"- **Type / Domain:** `{receipt['dataset_type']}` / `{receipt['domain']}`",
        f"- **Rows:** {receipt['source']['rows_evaluated']:,} evaluated of {receipt['source']['total_rows_seen']:,} seen"
        + (" (reservoir sampled)" if receipt["source"]["sampled"] else ""),
        f"- **Critical flags:** {receipt['critical_flags']}",
        "",
        "## Dimension Scores",
        "",
        "| Dimension | Weight | Score | Key Findings |",
        "|---|---:|---:|---|",
    ]
    for dim, w in receipt["weights"].items():
        d = receipt["dimensions"][dim]
        pens = "; ".join(p["reason"] for p in d["penalties"][:3]) or "clean"
        lines.append(f"| {dim} | {int(round(w * 100))}% | {d['score']:.1f} | {pens} |")

    if receipt["top_issues"]:
        lines += ["", "## Top Issues (by weighted impact)", ""]
        for iss in receipt["top_issues"]:
            lines.append(f"- **-{iss['weighted_impact']:.1f} pts** (`{iss['dimension']}/{iss['reason']}`): {iss['detail']}")

    return "\n".join(lines) + "\n"


def render_compare(rec_a: dict, rec_b: dict) -> str:
    name_a = os.path.basename(rec_a["source"]["path"])
    name_b = os.path.basename(rec_b["source"]["path"])
    delta = rec_b["quality_score"] - rec_a["quality_score"]
    sign = "+" if delta >= 0 else ""
    lines = [
        f"# Dataset Quality Comparison: {name_a} vs {name_b}",
        "",
        f"- **{name_a}** (`{rec_a['dataset_type']}`): `{rec_a['quality_score']:.1f}` ({rec_a['grade']}, `{rec_a['verdict']}`)",
        f"- **{name_b}** (`{rec_b['dataset_type']}`): `{rec_b['quality_score']:.1f}` ({rec_b['grade']}, `{rec_b['verdict']}`)",
        f"- **Delta:** `{sign}{delta:.1f}` points",
        "",
        "| Dimension | " + name_a + " | " + name_b + " | Delta |",
        "|---|---:|---:|---:|",
    ]
    all_dims = list(dict.fromkeys(list(rec_a["dimensions"].keys()) + list(rec_b["dimensions"].keys())))
    for dim in all_dims:
        sa = rec_a["dimensions"].get(dim, {}).get("score")
        sb = rec_b["dimensions"].get(dim, {}).get("score")
        fa = f"{sa:.1f}" if sa is not None else "—"
        fb = f"{sb:.1f}" if sb is not None else "—"
        if sa is not None and sb is not None:
            d = sb - sa
            fd = f"{'+' if d >= 0 else ''}{d:.1f}"
        else:
            fd = "—"
        lines.append(f"| {dim} | {fa} | {fb} | {fd} |")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main(argv=None):
    ap = argparse.ArgumentParser(description="Evaluate LLM pre-training and post-training dataset quality.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_eval = sub.add_parser("eval", help="Evaluate a dataset file or directory.")
    p_eval.add_argument("path", help="Path to JSONL, JSON, CSV, TSV, TXT, Parquet, or directory.")
    p_eval.add_argument("--type", choices=["auto", "pretrain", "sft", "preference", "rl"], default="auto", help="Dataset type (default: auto-detect).")
    p_eval.add_argument("--domain", choices=["general", "code"], default="general", help="Domain profile (default: general).")
    p_eval.add_argument("--text-field", default=None, help="Explicit text column for pretrain datasets.")
    p_eval.add_argument("--eval-path", default=None, help="Optional held-out eval/test dataset to check for train/eval contamination.")
    p_eval.add_argument("--max-rows", type=int, default=10000, help="Max rows to evaluate via reservoir sampling (0 = all, default: 10000).")
    p_eval.add_argument("--seed", type=int, default=42, help="Sampling seed (default: 42).")
    p_eval.add_argument("--near-dup-threshold", type=float, default=0.80, help="MinHash Jaccard threshold for near-duplicates (default: 0.80).")
    p_eval.add_argument("--out", default=None, help="Write JSON receipt to this path.")
    p_eval.add_argument("--format", choices=["markdown", "json"], default="markdown", help="Stdout format (default: markdown).")

    p_rep = sub.add_parser("report", help="Render a Markdown report from a JSON receipt.")
    p_rep.add_argument("receipt", help="Path to receipt JSON.")

    p_cmp = sub.add_parser("compare", help="Compare two dataset quality receipts.")
    p_cmp.add_argument("receipt_a", help="Baseline receipt JSON.")
    p_cmp.add_argument("receipt_b", help="Candidate receipt JSON.")

    args = ap.parse_args(argv)

    if args.cmd == "eval":
        receipt = evaluate_dataset(
            args.path,
            dtype=args.type,
            domain=args.domain,
            max_rows=args.max_rows,
            seed=args.seed,
            text_field=args.text_field,
            eval_path=args.eval_path,
            near_dup_threshold=args.near_dup_threshold,
        )
        if args.out:
            os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
            with open(args.out, "w", encoding="utf-8") as f:
                json.dump(receipt, f, indent=2)
                f.write("\n")
        if args.format == "json":
            print(json.dumps(receipt, indent=2))
        else:
            print(render_markdown(receipt))
        return 0

    if args.cmd == "report":
        with open(args.receipt, "r", encoding="utf-8") as f:
            receipt = json.load(f)
        print(render_markdown(receipt))
        return 0

    if args.cmd == "compare":
        with open(args.receipt_a, "r", encoding="utf-8") as f:
            ra = json.load(f)
        with open(args.receipt_b, "r", encoding="utf-8") as f:
            rb = json.load(f)
        print(render_compare(ra, rb))
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
