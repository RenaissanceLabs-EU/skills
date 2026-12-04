#!/usr/bin/env python3
"""Multilingual Dataset Quality Checker with ISO 2859-1 Pharmaceutical Batch QC Sampling.

Python 3.9+ standard library only.

Scores local or Hugging Face datasets (0-100 + A-F grade + written reason + GMP QC Certificate)
by combining:
  - ISO 2859-1 / ANSI ASQ Z1.4 acceptance sampling (lot-size-proportional seeded random sampling,
    AQL 1.0% Critical / 2.5% Major limits, and RELEASED / QUARANTINE / REJECTED disposition)
  - Per-language COMPLIN-inspired orthographic, diacritic, script, function-word, and
    anti-translationese checks across 27 languages
  - Renaissance Labs `dataset-quality` skill (auto-invoked if sibling skill is present)
  - OpenEuroLLM `propella-annotations`-inspired provenance, licence, and content value rubric

Usage:
  python3 scripts/multilingual_quality.py plan --lot-size 50000
  python3 scripts/multilingual_quality.py eval data.jsonl --lang sv --stage sft --seed 42
  python3 scripts/multilingual_quality.py eval --hf KBLab/riksdagen-records --lang sv --stage pretraining
  python3 scripts/multilingual_quality.py rubric --lang sv
  python3 scripts/multilingual_quality.py report receipt.json
"""
import argparse
import collections
import concurrent.futures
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
import subprocess
import sys
import tempfile
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
import zlib

SKILL_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUBRIC_PATH = os.path.join(SKILL_DIR, "references", "rubric.json")
SIBLING_DQ_SCRIPT = os.path.join(os.path.dirname(SKILL_DIR), "dataset-quality", "scripts", "dataset_quality.py")

RE_WORD = re.compile(r"\b\w+\b", re.UNICODE)
RE_MOJIBAKE = re.compile(r"(?:Ã[\x80-\xbf]|â€[™“”–—]|Â[\xa0-\xbf]|\ufffd)")
RE_SECRET = re.compile(r"(?:\bsk-[A-Za-z0-9]{20,}\b|\bghp_[A-Za-z0-9]{36}\b|\bAKIA[0-9A-Z]{16}\b|\bhf_[A-Za-z0-9]{20,}\b|-----BEGIN\s+(?:RSA\s+|EC\s+|OPENSSH\s+)?PRIVATE\s+KEY-----)")
RE_BOILERPLATE = re.compile(r"(?:cookie\s+policy|all\s+rights\s+reserved|subscribe\s+to\s+our\s+newsletter|lorem\s+ipsum)", re.I)
RE_WS = re.compile(r"\s+")

STAGE_TO_SKILL_TYPE = {
    "pretraining": "pretrain",
    "sft": "sft",
    "preference": "preference",
    "reasoning": "rl",
    "eval": "sft",
    "speech": "pretrain",
}

# ISO 2859-1 / ANSI ASQ Z1.4 General Inspection Level II
# (max_lot_size, code_letter, sample_size, aql_1_0_critical_ac, aql_2_5_major_ac)
ISO_2859_TABLE = [
    (8,          "A",    2,  0,  0),
    (15,         "B",    3,  0,  0),
    (25,         "C",    5,  0,  0),
    (50,         "D",    8,  0,  0),
    (90,         "E",   13,  0,  1),
    (150,        "F",   20,  0,  1),
    (280,        "G",   32,  1,  2),
    (500,        "H",   50,  1,  3),
    (1_200,      "J",   80,  2,  5),
    (3_200,      "K",  125,  3,  7),
    (10_000,     "L",  200,  5, 10),
    (35_000,     "M",  315,  7, 14),
    (150_000,    "N",  500, 10, 21),
    (500_000,    "P",  800, 14, 21),
    (10**12,     "Q", 1250, 21, 21),
]


def iso2859_plan(lot_size):
    """Return the ISO 2859-1 General Level II acceptance sampling plan for a dataset lot of size N."""
    n_lot = max(1, int(lot_size or 1))
    for max_lot, code, sample_n, ac_crit, ac_maj in ISO_2859_TABLE:
        if n_lot <= max_lot:
            eff_sample = min(n_lot, sample_n)
            return {
                "standard": "ISO 2859-1 (General Level II · AQL 1.0% Critical / 2.5% Major)",
                "lot_size": n_lot,
                "code_letter": code,
                "target_sample_size": eff_sample,
                "aql_critical_ac": ac_crit,
                "aql_critical_re": ac_crit + 1,
                "aql_major_ac": ac_maj,
                "aql_major_re": ac_maj + 1,
            }
    return {
        "standard": "ISO 2859-1 (General Level II · AQL 1.0% Critical / 2.5% Major)",
        "lot_size": n_lot,
        "code_letter": "Q",
        "target_sample_size": 1250,
        "aql_critical_ac": 21,
        "aql_critical_re": 22,
        "aql_major_ac": 21,
        "aql_major_re": 22,
    }


def load_rubric():
    with open(RUBRIC_PATH, encoding="utf-8") as f:
        return json.load(f)


def letter_grade(score):
    if score >= 90:
        return "A"
    if score >= 80:
        return "B"
    if score >= 70:
        return "C"
    if score >= 55:
        return "D"
    return "F"


def detect_script(text):
    counts = collections.Counter()
    for ch in text[:4000]:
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
    return counts.most_common(1)[0][0] if counts else "None"


def extract_text_from_row(row):
    parts = []
    def walk(v, depth=0):
        if depth > 4:
            return
        if isinstance(v, str):
            if len(v) > 2 and not v.startswith("http"):
                parts.append(v)
        elif isinstance(v, list):
            for item in v[:20]:
                walk(item, depth + 1)
        elif isinstance(v, dict):
            for k, val in v.items():
                if k in ("audio", "image", "bytes", "path"):
                    continue
                walk(val, depth + 1)
    walk(row)
    return "\n".join(parts)


def iter_local_rows(path):
    opener = gzip.open if path.endswith(".gz") else open
    base = path[:-3] if path.endswith(".gz") else path
    ext = os.path.splitext(base)[1].lower()
    with opener(path, "rt", encoding="utf-8", errors="replace") as f:
        if ext in (".jsonl", ".ndjson"):
            for line in f:
                s = line.strip()
                if not s:
                    continue
                try:
                    yield json.loads(s)
                except json.JSONDecodeError:
                    yield {"_parse_error": True, "text": s}
        elif ext == ".json":
            data = json.load(f)
            if isinstance(data, list):
                for item in data:
                    yield item
            elif isinstance(data, dict):
                yield data
        elif ext in (".csv", ".tsv"):
            reader = csv.DictReader(f, delimiter="\t" if ext == ".tsv" else ",")
            for r in reader:
                yield dict(r)
        else:
            for line in f:
                s = line.strip()
                if s:
                    yield {"text": s}


def sample_local_batch(path, seed=42, max_cap=1250):
    """Two-pass or constant-memory seeded reservoir sampling proportioned by ISO 2859-1 lot size."""
    rng = random.Random(seed)
    reservoir = []
    lot_size = 0
    for row in iter_local_rows(path):
        lot_size += 1
        if len(reservoir) < max_cap:
            reservoir.append(row)
        else:
            j = rng.randint(0, lot_size - 1)
            if j < max_cap:
                reservoir[j] = row
    plan = iso2859_plan(lot_size)
    target_n = min(len(reservoir), plan["target_sample_size"])
    if len(reservoir) > target_n:
        rng.shuffle(reservoir)
        sampled = reservoir[:target_n]
    else:
        sampled = reservoir
    return sampled, lot_size, plan, f"seeded_reservoir(seed={seed})"


def _fetch_hf_window(dataset_id, cfg, spl, offset, length, timeout=12):
    q_r = urllib.parse.urlencode({
        "dataset": dataset_id,
        "config": cfg,
        "split": spl,
        "offset": offset,
        "length": length,
    })
    url = f"https://datasets-server.huggingface.co/rows?{q_r}"
    for attempt in range(3):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "MultilingualDatasetQuality/2.0"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                rdata = json.loads(resp.read().decode("utf-8"))
            return [r.get("row", {}) for r in (rdata.get("rows") or [])]
        except urllib.error.HTTPError as e:
            if e.code == 429 and attempt < 2:
                time.sleep(0.8 * (attempt + 1))
                continue
            return []
        except Exception:
            if attempt < 1:
                time.sleep(0.4)
                continue
            return []
    return []


def fetch_hf_batch(dataset_id, seed=42, max_rows=1250, timeout=12):
    """Fetch the full ISO 2859-1 General Level II target sample size via parallel stratified random windows."""
    q = urllib.parse.urlencode({"dataset": dataset_id})
    req = urllib.request.Request(
        f"https://datasets-server.huggingface.co/splits?{q}",
        headers={"User-Agent": "MultilingualDatasetQuality/2.0"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        splits_data = json.loads(resp.read().decode("utf-8"))
    splits = splits_data.get("splits") or []
    if not splits:
        return [], 0, iso2859_plan(1), None, "hf_unavailable"
    chosen = next((s for s in splits if s.get("split") == "train"), splits[0])
    cfg, spl = chosen["config"], chosen["split"]

    # Discover exact lot size N for ISO 2859-1
    lot_size = 0
    try:
        q_sz = urllib.parse.urlencode({"dataset": dataset_id})
        req_sz = urllib.request.Request(
            f"https://datasets-server.huggingface.co/size?{q_sz}",
            headers={"User-Agent": "MultilingualDatasetQuality/2.0"},
        )
        with urllib.request.urlopen(req_sz, timeout=timeout) as resp_sz:
            sz_data = json.loads(resp_sz.read().decode("utf-8"))
        for sp in (sz_data.get("size", {}).get("splits") or []):
            if sp.get("config") == cfg and sp.get("split") == spl:
                lot_size = int(sp.get("num_rows") or 0)
                break
    except Exception:
        pass

    rng = random.Random(seed)
    rows = []
    method = f"hf_first_rows(seed={seed})"

    if lot_size > 0:
        plan = iso2859_plan(lot_size)
        want = min(max_rows, plan["target_sample_size"], lot_size)
        # Split full lot into stratified equal-width strata and draw a random 100-row window from each
        win_size = 100
        num_windows = max(1, math.ceil(want / win_size))
        windows = []
        if lot_size <= want:
            for off in range(0, lot_size, win_size):
                windows.append((off, min(win_size, lot_size - off)))
        else:
            stratum = lot_size / num_windows
            remaining = want
            for i in range(num_windows):
                length = min(win_size, remaining)
                lo = int(i * stratum)
                hi = max(lo, int((i + 1) * stratum) - length)
                off = rng.randint(lo, hi) if hi > lo else lo
                windows.append((off, length))
                remaining -= length

        with concurrent.futures.ThreadPoolExecutor(max_workers=min(6, len(windows))) as pool:
            futs = [pool.submit(_fetch_hf_window, dataset_id, cfg, spl, off, ln, timeout) for off, ln in windows]
            for fut in futs:
                rows.extend(fut.result())

        if rows:
            method = f"hf_iso2859_stratified_random(seed={seed}, strata={len(windows)}, rows={len(rows)})"

    if not rows:
        q2 = urllib.parse.urlencode({"dataset": dataset_id, "config": cfg, "split": spl})
        req2 = urllib.request.Request(
            f"https://datasets-server.huggingface.co/first-rows?{q2}",
            headers={"User-Agent": "MultilingualDatasetQuality/2.0"},
        )
        with urllib.request.urlopen(req2, timeout=timeout) as resp2:
            rows_data = json.loads(resp2.read().decode("utf-8"))
        rows = [r.get("row", {}) for r in (rows_data.get("rows") or [])[:max_rows]]
        lot_size = lot_size or len(rows)

    plan = iso2859_plan(lot_size or len(rows))
    return rows[:max_rows], (lot_size or len(rows)), plan, f"{cfg}/{spl}", method


def inspect_batch_defects(rows, texts, lang_code, rubric):
    """Per-row pharmaceutical QC defect classification (Critical / Major / Minor)."""
    rules = rubric.get("language_rules", {}).get(lang_code)
    expected_script = rules.get("script") if rules else None
    fwords = set(rules.get("function_words") or []) if rules else set()
    slop_phrases = (rules.get("anti_translationese") or []) if rules else []

    crit = 0
    maj = 0
    minor = 0
    defect_reasons = collections.Counter()

    for idx, row in enumerate(rows):
        if isinstance(row, dict) and row.get("_parse_error"):
            crit += 1
            defect_reasons["json_parse_error"] += 1
            continue
        t = extract_text_from_row(row)
        if not t.strip():
            crit += 1
            defect_reasons["empty_row"] += 1
            continue
        if RE_SECRET.search(t):
            crit += 1
            defect_reasons["exposed_secret_or_key"] += 1
            continue
        if RE_MOJIBAKE.search(t):
            crit += 1
            defect_reasons["utf8_mojibake"] += 1
            continue

        # Major linguistic/content checks
        row_major = False
        if expected_script and len(t) >= 30:
            det = detect_script(t)
            if det != "None" and det != expected_script:
                row_major = True
                defect_reasons[f"script_mismatch({det}!= {expected_script})"] += 1
        if not row_major and fwords and len(t) >= 40:
            if expected_script == "CJK":
                hits = sum(t.count(fw) for fw in fwords)
                if hits == 0:
                    row_major = True
                    defect_reasons["missing_target_language_markers"] += 1
            else:
                ws = [w.lower() for w in RE_WORD.findall(t)]
                if len(ws) >= 10 and not any(w in fwords for w in ws):
                    row_major = True
                    defect_reasons["non_target_language_leakage"] += 1
        if not row_major and slop_phrases and any(p in t.lower() for p in slop_phrases):
            row_major = True
            defect_reasons["translationese_or_ai_slop"] += 1

        if row_major:
            maj += 1
            continue

        # Minor defects
        if len(t.split()) < 4 and expected_script != "CJK":
            minor += 1
            defect_reasons["very_short_text"] += 1
        elif RE_BOILERPLATE.search(t):
            minor += 1
            defect_reasons["web_boilerplate"] += 1

    return {
        "critical": crit,
        "major": maj,
        "minor": minor,
        "top_defects": dict(defect_reasons.most_common(5)),
    }


def run_linguistic_check(texts, lang_code, rubric):
    rules = rubric.get("language_rules", {}).get(lang_code)
    joined = "\n".join(texts[:300])
    alpha_chars = [ch for ch in joined if ch.isalpha()]
    total_alpha = max(1, len(alpha_chars))
    words = [w.lower() for w in RE_WORD.findall(joined)]
    total_words = max(1, len(words))

    score = 92
    notes = []
    metrics = {"sample_docs": len(texts), "sample_words": len(words)}

    mojibake_hits = len(RE_MOJIBAKE.findall(joined))
    metrics["mojibake_hits"] = mojibake_hits
    if mojibake_hits > 0:
        score -= min(25, mojibake_hits * 4)
        notes.append(f"UTF-8 mojibake detected ({mojibake_hits} hits)")

    if not rules:
        metrics["script_detected"] = detect_script(joined)
        return max(30, min(100, score)), notes or ["Clean UTF-8 & baseline text structure"], metrics

    detected = detect_script(joined)
    expected_script = rules.get("script")
    metrics["script_detected"] = detected
    metrics["script_expected"] = expected_script
    if expected_script and detected != "None" and detected != expected_script:
        score -= 22
        notes.append(f"Script mismatch (detected {detected}, expected {expected_script})")

    req_diacritics = rules.get("required_diacritics") or []
    min_rate = float(rules.get("min_diacritic_rate") or 0.0)
    if req_diacritics and min_rate > 0:
        dset = set(req_diacritics)
        d_count = sum(1 for ch in joined.lower() if ch in dset)
        d_rate = d_count / total_alpha
        metrics["diacritic_rate"] = round(d_rate, 4)
        if d_rate < min_rate * 0.4:
            score -= 20
            notes.append(f"Low {rules['name']} diacritic rate ({d_rate:.1%} < {min_rate:.1%})")
        elif d_rate < min_rate:
            score -= 8
            notes.append(f"Below-typical {rules['name']} diacritic rate ({d_rate:.1%})")
        else:
            score += 4
            notes.append(f"Intact {rules['name']} diacritics ({d_rate:.1%})")

    fwords = set(rules.get("function_words") or [])
    if fwords:
        if expected_script == "CJK":
            fw_hits = sum(joined.count(fw) for fw in fwords)
            fw_rate = fw_hits / max(1, len(joined) / 4.0)
        else:
            fw_hits = sum(1 for w in words if w in fwords)
            fw_rate = fw_hits / total_words
        metrics["function_word_rate"] = round(fw_rate, 4)
        if fw_rate >= 0.12:
            score += 4
            notes.append(f"Strong {rules['name']} function-word density ({fw_rate:.0%})")
        elif fw_rate < 0.04:
            score -= 18
            notes.append(f"Weak {rules['name']} function-word presence ({fw_rate:.1%}, possible non-{rules['name']} leakage)")

    lower_joined = joined.lower()
    slop_hits = [p for p in (rules.get("anti_translationese") or []) if p in lower_joined]
    metrics["translationese_hits"] = len(slop_hits)
    if slop_hits:
        score -= min(15, 6 * len(slop_hits))
        notes.append(f"AI-slop / translationese phrases detected ({len(slop_hits)})")

    return max(30, min(100, round(score))), notes, metrics


def run_hygiene_check(rows, texts, stage):
    if os.path.exists(SIBLING_DQ_SCRIPT) and rows:
        skill_type = STAGE_TO_SKILL_TYPE.get(stage, "pretrain")
        with tempfile.TemporaryDirectory() as td:
            in_path = os.path.join(td, "sample.jsonl")
            out_path = os.path.join(td, "receipt.json")
            with open(in_path, "w", encoding="utf-8") as f:
                for r in rows:
                    clean = {k: v for k, v in r.items() if k not in ("audio", "image")}
                    if clean:
                        f.write(json.dumps(clean, ensure_ascii=False) + "\n")
            if os.path.getsize(in_path) > 10:
                try:
                    res = subprocess.run(
                        [sys.executable, SIBLING_DQ_SCRIPT, "eval", in_path, "--type", skill_type, "--out", out_path],
                        capture_output=True, text=True, timeout=20,
                    )
                    if res.returncode == 0 and os.path.exists(out_path):
                        rec = json.load(open(out_path, encoding="utf-8"))
                        return int(round(rec.get("quality_score", 80))), {
                            "quality_score": round(rec.get("quality_score", 0), 1),
                            "grade": rec.get("grade"),
                            "verdict": rec.get("verdict"),
                            "rows_evaluated": rec.get("rows_evaluated"),
                            "top_issues": (rec.get("top_issues") or [])[:3],
                        }
                except Exception:
                    pass

    if not texts:
        return 50, None
    hashes = [hashlib.sha256(RE_WS.sub(" ", t.strip().lower()).encode("utf-8", errors="ignore")).hexdigest() for t in texts]
    uniq_rate = len(set(hashes)) / max(1, len(hashes))
    short_rate = sum(1 for t in texts if len(t.split()) < 5) / max(1, len(texts))
    score = int(round(max(40, min(100, 92 - (1.0 - uniq_rate) * 45 - short_rate * 25))))
    return score, None


def score_provenance(prov):
    p = (prov or "native").lower()
    return {"native-human": 98, "native-curated": 92, "native": 82, "synthetic": 68, "translated": 55}.get(p, 72)


def score_license(lic):
    l = (lic or "unknown").lower()
    if l in ("cc0-1.0", "mit", "apache-2.0", "odc-by"):
        return 98
    if l.startswith("cc-by-") and "nc" not in l and "sa" not in l:
        return 92
    if "sa" in l:
        return 76
    if "nc" in l:
        return 54
    if l in ("unknown", "none", ""):
        return 42
    return 65


def shannon_entropy(counter):
    total = sum(counter.values())
    if total <= 0:
        return 0.0
    return -sum((c / total) * math.log2(c / total) for c in counter.values() if c > 0)


def compute_entropic_metrics(texts):
    """Information-theoretic & entropic diagnostics (sample-level + dataset-wide).

    Computes:
      - Character & word Shannon entropy (bits)
      - Smoothed bigram cross-entropy & pseudo-perplexity (holdout half-split + per-doc outlier rate)
      - Per-document vs joint-batch zlib bits-per-byte (cross-document redundancy / template collapse)
      - Zipf power-law exponent (alpha) & distinct-2 n-gram diversity
    """
    if not texts:
        return {}
    joined = "\n".join(texts[:500])
    char_h = shannon_entropy(collections.Counter(joined))

    doc_tokens = []
    all_words = []
    for t in texts[:500]:
        toks = [w.lower() for w in RE_WORD.findall(t)]
        if toks:
            doc_tokens.append(toks)
            all_words.extend(toks)
    word_counts = collections.Counter(all_words)
    word_h = shannon_entropy(word_counts)

    # distinct-2 bigram diversity
    bigrams = []
    for toks in doc_tokens:
        for a, b in zip(toks, toks[1:]):
            bigrams.append((a, b))
    distinct_2 = (len(set(bigrams)) / len(bigrams)) if bigrams else 0.0

    # Compression-based Kolmogorov proxy: per-doc bpb vs joint-batch bpb
    doc_bpbs = []
    for t in texts[:500]:
        raw = t.encode("utf-8", errors="ignore")
        if len(raw) >= 24:
            doc_bpbs.append((len(zlib.compress(raw, level=6)) * 8.0) / len(raw))
    mean_doc_bpb = statistics.mean(doc_bpbs) if doc_bpbs else 4.0
    raw_joint = joined.encode("utf-8", errors="ignore")
    joint_bpb = (len(zlib.compress(raw_joint, level=6)) * 8.0) / max(1, len(raw_joint))
    cross_doc_redundancy = max(0.0, 1.0 - (joint_bpb / max(0.1, mean_doc_bpb)))

    # Smoothed bigram pseudo-perplexity (train on half, evaluate on other half + per-doc outliers)
    ppl = None
    outlier_rate = 0.0
    if len(doc_tokens) >= 2 and len(all_words) >= 20:
        mid = max(1, len(doc_tokens) // 2)
        train_docs, eval_docs = doc_tokens[:mid], doc_tokens[mid:]
        uni = collections.Counter()
        bi = collections.Counter()
        for toks in train_docs:
            seq = ["<s>"] + toks + ["</s>"]
            uni.update(seq)
            bi.update(zip(seq, seq[1:]))
        vocab = max(1, len(uni))
        total_uni = sum(uni.values())
        doc_ppls = []
        tot_nll = 0.0
        tot_n = 0
        for toks in eval_docs:
            seq = ["<s>"] + toks + ["</s>"]
            d_nll = 0.0
            d_n = 0
            for a, b in zip(seq, seq[1:]):
                # Interpolated add-k smoothed bigram probability
                p_bi = (bi[(a, b)] + 0.1) / (uni[a] + 0.1 * vocab)
                p_uni = (uni[b] + 0.5) / (total_uni + 0.5 * vocab)
                p = 0.7 * p_bi + 0.3 * p_uni
                d_nll += -math.log2(max(p, 1e-12))
                d_n += 1
            if d_n > 0:
                doc_ppls.append(2.0 ** min(20.0, d_nll / d_n))
                tot_nll += d_nll
                tot_n += d_n
        if tot_n > 0:
            ppl = round(2.0 ** min(20.0, tot_nll / tot_n), 2)
        if len(doc_ppls) >= 4:
            med = statistics.median(doc_ppls)
            stdev = statistics.pstdev(doc_ppls) or 1.0
            outlier_rate = sum(1 for x in doc_ppls if x > med + 2.0 * stdev) / len(doc_ppls)

    # Zipf's law power-law slope (alpha) on top 100 word ranks
    zipf_alpha = None
    top_freqs = [c for _, c in word_counts.most_common(100) if c > 0]
    if len(top_freqs) >= 10:
        xs = [math.log(i + 1) for i in range(len(top_freqs))]
        ys = [math.log(c) for c in top_freqs]
        mx, my = statistics.mean(xs), statistics.mean(ys)
        denom = sum((x - mx) ** 2 for x in xs)
        if denom > 0:
            slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / denom
            zipf_alpha = round(-slope, 3)

    flags = []
    if char_h < 2.8:
        flags.append("low_char_entropy(repetitive)")
    elif char_h > 5.6:
        flags.append("high_char_entropy(noisy_or_encoded)")
    if cross_doc_redundancy > 0.65 and len(texts) >= 10:
        flags.append("high_cross_doc_redundancy(template_collapse)")
    if distinct_2 < 0.25 and len(bigrams) >= 50:
        flags.append("low_bigram_diversity")

    return {
        "char_entropy_bits": round(char_h, 3),
        "word_entropy_bits": round(word_h, 3),
        "bigram_perplexity": ppl,
        "high_ppl_outlier_rate": round(outlier_rate, 4),
        "mean_doc_zlib_bpb": round(mean_doc_bpb, 3),
        "joint_batch_zlib_bpb": round(joint_bpb, 3),
        "cross_doc_redundancy": round(cross_doc_redundancy, 3),
        "distinct_2": round(distinct_2, 3),
        "zipf_alpha": zipf_alpha,
        "entropic_flags": flags,
    }


def evaluate(source_name, rows, lang_code, lot_size=None, plan=None, sampling_method="full_batch", stage="sft", provenance="native-curated", license_id="unknown", domains=None, split_used=None):
    rubric = load_rubric()
    lot_n = lot_size or len(rows)
    qc_plan = plan or iso2859_plan(lot_n)
    texts = [extract_text_from_row(r) for r in rows]
    texts = [t for t in texts if len(t.strip()) >= 8]

    defects = inspect_batch_defects(rows, texts, lang_code, rubric)
    entropic = compute_entropic_metrics(texts)
    ling_score, ling_notes, ling_metrics = run_linguistic_check(texts, lang_code, rubric)
    hyg_score, skill_receipt = run_hygiene_check(rows, texts, stage)
    if entropic.get("entropic_flags"):
        hyg_score = max(40, hyg_score - min(18, 6 * len(entropic["entropic_flags"])))

    doms = domains or []
    val_score = 86 if provenance in ("native-human", "native-curated") else (76 if provenance == "synthetic" else 70)
    if doms:
        val_score = min(96, val_score + 6)
    if stage in ("reasoning", "eval", "preference"):
        val_score = min(98, val_score + 4)

    ver_score = min(100, 74 + (10 if len(rows) >= qc_plan["target_sample_size"] else 5) + (8 if skill_receipt else 0))

    dims = {
        "provenance": score_provenance(provenance),
        "license": score_license(license_id),
        "linguistic": ling_score,
        "hygiene": hyg_score,
        "value": val_score,
        "verification": ver_score,
    }
    overall = int(round(sum(dims[d["id"]] * d["weight"] for d in rubric["dimensions"])))
    grade = letter_grade(overall)

    # Pharmaceutical GMP Disposition State
    crit_fail = defects["critical"] >= qc_plan["aql_critical_re"]
    maj_fail = defects["major"] >= qc_plan["aql_major_re"]
    if crit_fail or maj_fail or overall < 60:
        disposition = "REJECTED"
        disp_reason = (
            f"Exceeded ISO 2859-1 AQL limit (critical={defects['critical']}/Re={qc_plan['aql_critical_re']}, "
            f"major={defects['major']}/Re={qc_plan['aql_major_re']})"
            if (crit_fail or maj_fail) else "Overall quality score below release threshold (<60)"
        )
    elif overall < 80 or len(rows) < qc_plan["target_sample_size"]:
        disposition = "QUARANTINE"
        disp_reason = (
            f"Sampled {len(rows)}/{qc_plan['target_sample_size']} ISO 2859-1 target rows or score 60–79; "
            f"tightened inspection or cleaning recommended"
        )
    else:
        disposition = "RELEASED"
        disp_reason = (
            f"Passed ISO 2859-1 Level II batch inspection ({len(rows)}/{lot_n} rows sampled, "
            f"critical={defects['critical']} ≤ {qc_plan['aql_critical_ac']}, major={defects['major']} ≤ {qc_plan['aql_major_ac']})"
        )

    reason_parts = [
        {"native-human": "Native human-written", "native-curated": "Native curated", "synthetic": "Synthetic generation", "translated": "Translated (−provenance)"}.get(provenance, "Native metadata"),
        license_id if license_id and license_id != "unknown" else "unspecified licence (−openness)",
    ]
    if skill_receipt:
        reason_parts.append(f"dataset-quality skill {round(skill_receipt['quality_score'])}/100 ({skill_receipt['verdict']})")
    if ling_notes:
        reason_parts.append(ling_notes[0])
    reason_parts.append(f"QC {disposition} ({len(rows)}/{lot_n} sampled)")
    reason = "; ".join(reason_parts) + "."

    lang_rule = rubric.get("language_rules", {}).get(lang_code, {})
    receipt = {
        "schema_version": 2,
        "rubric_version": rubric["version"],
        "dataset": source_name,
        "lang": lang_code,
        "stage": stage,
        "score": overall,
        "grade": grade,
        "tier": "audited" if texts else "rubric",
        "qc_disposition": disposition,
        "reason": reason,
        "dimensions": dims,
        "qc_certificate": {
            "standard": qc_plan["standard"],
            "lot_size": lot_n,
            "code_letter": qc_plan["code_letter"],
            "target_sample_size": qc_plan["target_sample_size"],
            "actual_rows_sampled": len(rows),
            "sampling_method": sampling_method,
            "aql_limits": {
                "critical_ac": qc_plan["aql_critical_ac"],
                "critical_re": qc_plan["aql_critical_re"],
                "major_ac": qc_plan["aql_major_ac"],
                "major_re": qc_plan["aql_major_re"],
            },
            "defects_found": defects,
            "disposition": disposition,
            "disposition_reason": disp_reason,
        },
        "linguistic_notes": ling_notes,
        "linguistic_metrics": ling_metrics,
        "entropic_metrics": entropic,
        "manual_grammar_checklist": lang_rule.get("grammar_checks", []),
        "audited_at": datetime.date.today().isoformat(),
    }
    if split_used:
        receipt["sample_split"] = split_used
    if skill_receipt:
        receipt["skill_receipt"] = skill_receipt
    return receipt


def format_markdown(r):
    qc = r.get("qc_certificate") or {}
    df = qc.get("defects_found") or {}
    lim = qc.get("aql_limits") or {}
    lines = [
        f"# Quality Control Certificate: `{r['dataset']}`",
        "",
        f"- **Score:** **{r['score']}/100 ({r['grade']})** · **QC Disposition:** `{r.get('qc_disposition', 'N/A')}` · Language: `{r['lang']}` · Stage: `{r['stage']}`",
        f"- **Reason:** {r['reason']}",
        "",
        "## Batch Sampling & QC Findings (ISO 2859-1)",
        "",
        f"- **Standard:** {qc.get('standard', 'ISO 2859-1')}",
        f"- **Lot Size ($N$):** {qc.get('lot_size', 0):,} · **Code Letter:** `{qc.get('code_letter', '?')}` · **Sampled ($n$):** {qc.get('actual_rows_sampled', 0)} / {qc.get('target_sample_size', 0)} target",
        f"- **Sampling Method:** `{qc.get('sampling_method', 'seeded_reservoir')}`",
        f"- **Defects Found:** Critical `{df.get('critical', 0)}` (Ac ≤ {lim.get('critical_ac', 0)}) · Major `{df.get('major', 0)}` (Ac ≤ {lim.get('major_ac', 0)}) · Minor `{df.get('minor', 0)}`",
        f"- **Disposition:** `{qc.get('disposition', 'N/A')}` — {qc.get('disposition_reason', '')}",
        "",
        "## Dimension Breakdown",
        "",
        "| Dimension | Score |",
        "|---|---:|",
    ]
    for k, v in r.get("dimensions", {}).items():
        lines.append(f"| `{k}` | {v} |")
    ent = r.get("entropic_metrics") or {}
    if ent:
        lines += [
            "",
            "## Entropic & Perplexity Diagnostics (Sample & Whole-Batch)",
            "",
            f"- **Char Entropy:** `{ent.get('char_entropy_bits')}` bits/char · **Word Entropy:** `{ent.get('word_entropy_bits')}` bits/word",
            f"- **Bigram Pseudo-Perplexity:** `{ent.get('bigram_perplexity')}` · **High-PPL Outlier Rate:** `{ent.get('high_ppl_outlier_rate')}`",
            f"- **Zlib Density:** `{ent.get('mean_doc_zlib_bpb')}` doc bpb vs `{ent.get('joint_batch_zlib_bpb')}` joint bpb (**Cross-Doc Redundancy:** `{ent.get('cross_doc_redundancy')}`)",
            f"- **Lexical Diversity (`distinct-2`):** `{ent.get('distinct_2')}` · **Zipf Slope ($\\alpha$):** `{ent.get('zipf_alpha')}`",
        ]
        if ent.get("entropic_flags"):
            lines.append(f"- **Entropic Flags:** `{', '.join(ent['entropic_flags'])}`")
    if r.get("linguistic_notes"):
        lines += ["", "## Linguistic Checks", ""] + [f"- {n}" for n in r["linguistic_notes"]]
    if r.get("manual_grammar_checklist"):
        lines += ["", "## Manual Grammar Rubric Checklist", ""] + [f"- [ ] {c}" for c in r["manual_grammar_checklist"]]
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser(description="Multilingual Dataset Quality Checker (ISO 2859-1 Batch QC)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    pl = sub.add_parser("plan", help="Compute ISO 2859-1 pharmaceutical acceptance sampling plan for lot size N")
    pl.add_argument("--lot-size", type=int, required=True, help="Total number of rows in the dataset batch")

    ev = sub.add_parser("eval", help="Evaluate a local dataset file or Hugging Face dataset ID with ISO 2859-1 random sampling")
    ev.add_argument("path", nargs="?", help="Path to local .jsonl/.json/.csv/.tsv/.txt(.gz) dataset")
    ev.add_argument("--hf", help="Hugging Face dataset ID to sample-audit via Datasets Server API")
    ev.add_argument("--lang", required=True, help="ISO 639-1 language code (e.g. sv, pl, ja, yo)")
    ev.add_argument("--stage", default="sft", choices=list(STAGE_TO_SKILL_TYPE.keys()))
    ev.add_argument("--provenance", default="native-curated", choices=["native-human", "native-curated", "native", "synthetic", "translated"])
    ev.add_argument("--license", default="unknown", dest="license_id", help="SPDX licence ID (e.g. mit, apache-2.0, cc-by-4.0)")
    ev.add_argument("--domains", default="", help="Comma-separated domains (e.g. legal,medical)")
    ev.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed for reproducible batch sampling")
    ev.add_argument("--max-rows", type=int, default=1250, help="Upper cap on sampled rows")
    ev.add_argument("--out", help="Write JSON QC Certificate receipt to path")
    ev.add_argument("--format", choices=["json", "markdown"], default="markdown")

    rb = sub.add_parser("rubric", help="Inspect per-language linguistic & grammatical rubric rules")
    rb.add_argument("--lang", help="ISO 639-1 language code")
    rb.add_argument("--list-languages", action="store_true")

    rp = sub.add_parser("report", help="Render a Markdown QC Certificate from a saved JSON receipt")
    rp.add_argument("receipt_path")

    args = ap.parse_args()
    rubric = load_rubric()

    if args.cmd == "plan":
        print(json.dumps(iso2859_plan(args.lot_size), indent=2))
        return

    if args.cmd == "rubric":
        lrules = rubric.get("language_rules", {})
        if args.list_languages or not args.lang:
            for code, rule in sorted(lrules.items()):
                print(f"{code:4s}  {rule['name']:14s}  script={rule['script']:10s}  checks={len(rule['grammar_checks'])}")
            return
        rule = lrules.get(args.lang)
        if not rule:
            print(f"No custom grammar rubric for '{args.lang}' yet; default UTF-8 + script checks apply.", file=sys.stderr)
            sys.exit(1)
        print(json.dumps(rule, indent=2, ensure_ascii=False))
        return

    if args.cmd == "report":
        rec = json.load(open(args.receipt_path, encoding="utf-8"))
        print(format_markdown(rec))
        return

    if args.cmd == "eval":
        if not args.path and not args.hf:
            ap.error("Provide either a local file path or --hf <dataset_id>")
        if args.hf:
            rows, lot_size, plan, split_used, method = fetch_hf_batch(args.hf, seed=args.seed, max_rows=args.max_rows)
            src = args.hf
        else:
            rows, lot_size, plan, method = sample_local_batch(args.path, seed=args.seed, max_cap=args.max_rows)
            split_used = None
            src = args.path
        doms = [d.strip() for d in args.domains.split(",") if d.strip()]
        rec = evaluate(
            src, rows, args.lang, lot_size=lot_size, plan=plan, sampling_method=method,
            stage=args.stage, provenance=args.provenance, license_id=args.license_id,
            domains=doms, split_used=split_used,
        )
        if args.out:
            with open(args.out, "w", encoding="utf-8") as f:
                json.dump(rec, f, indent=2, ensure_ascii=False)
        if args.format == "json":
            print(json.dumps(rec, indent=2, ensure_ascii=False))
        else:
            print(format_markdown(rec))


if __name__ == "__main__":
    main()
