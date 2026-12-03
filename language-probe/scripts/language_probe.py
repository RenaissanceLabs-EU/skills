#!/usr/bin/env python3
# /// script
# requires-python = ">=3.9"
# dependencies = ["tokenizers>=0.15", "numpy"]
# ///
"""Zero-GPU language-readiness probe for Hugging Face base models.

Per model and language it measures how efficiently the tokenizer encodes text
(fertility, bytes/token, parity vs. English on parallel text, word fragmentation,
sub-character tokens) and, optionally, how the input-embedding rows used by that
language look next to a random-row baseline (norm ratio, low-norm occurrence rate).
Only tokenizer.json, config.json and the needed embedding rows are downloaded;
embedding rows are fetched with HTTP range requests, never the whole checkpoint.

`correlate` relates the metrics to benchmark scores you supply. The probe itself
never claims a model is good at a language; it measures structure.

Subcommands:
  fetch-flores  Download parallel FLORES+ sentences (gated dataset; needs an HF token
                with access) into <dir>/<lang>.txt
  probe         Tokenizer (and optionally embedding) metrics for one or more models
  correlate     Spearman correlation (with permutation p-values) against a scores CSV
  report        Markdown summary of a probe receipt
"""
import argparse
import collections
import concurrent.futures
import csv
import datetime
import json
import math
import os
import random
import re
import struct
import sys
import urllib.error
import urllib.parse
import urllib.request

SCHEMA_VERSION = 1
HERE = os.path.dirname(os.path.abspath(__file__))
SAMPLE_CORPUS = os.path.join(os.path.dirname(HERE), "corpus", "sample")
DEFAULT_CACHE = os.path.expanduser("~/.cache/language-probe")
NON_SPACE_LANGS = {"zh", "ja", "th", "lo", "km", "my", "bo", "yue", "wuu"}
FLORES_CODES = {
    "en": "eng_Latn", "sv": "swe_Latn", "da": "dan_Latn", "nb": "nob_Latn", "nn": "nno_Latn",
    "is": "isl_Latn", "fi": "fin_Latn", "et": "est_Latn", "de": "deu_Latn", "nl": "nld_Latn",
    "fr": "fra_Latn", "es": "spa_Latn", "it": "ita_Latn", "pt": "por_Latn", "pl": "pol_Latn",
    "cs": "ces_Latn", "hu": "hun_Latn", "ro": "ron_Latn", "el": "ell_Grek", "ru": "rus_Cyrl",
    "uk": "ukr_Cyrl", "tr": "tur_Latn", "ar": "arb_Arab", "he": "heb_Hebr", "hi": "hin_Deva",
    "bn": "ben_Beng", "ko": "kor_Hang", "ja": "jpn_Jpan", "zh": "cmn_Hans", "vi": "vie_Latn",
    "th": "tha_Thai", "id": "ind_Latn", "sw": "swh_Latn",
}
EMBED_SUFFIXES = ("embed_tokens.weight", "wte.weight", "word_embeddings.weight", "tok_embeddings.weight")
RE_NON_TEXT_TOWER = re.compile(r"vision|visual|audio|image|mm_projector|multi_modal")
RE_WORD = re.compile(r"\S+")
DTYPE_SIZE = {"BF16": 2, "F16": 2, "F32": 4}


def _np():
    import numpy as np
    return np


def _tokenizers():
    try:
        import tokenizers
        return tokenizers
    except ImportError:
        sys.stderr.write("Error: the 'tokenizers' package is required. Run with `uv run -q scripts/language_probe.py ...`.\n")
        sys.exit(2)


# ---------------------------------------------------------------------------
# HTTP (token from HF_TOKEN or the standard huggingface_hub token file)
# ---------------------------------------------------------------------------

def hf_token():
    tok = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if tok:
        return tok.strip()
    path = os.path.join(os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface")), "token")
    if os.path.isfile(path):
        t = open(path, encoding="utf-8").read().strip()
        return t or None
    return None


class _DropAuthOnHostChange(urllib.request.HTTPRedirectHandler):
    """Follow redirects but never forward the Hub token to another host (e.g. the CDN)."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        new = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new is not None and urllib.parse.urlparse(newurl).hostname != urllib.parse.urlparse(req.full_url).hostname:
            new.remove_header("Authorization")
        return new


_OPENER = urllib.request.build_opener(_DropAuthOnHostChange)


def http_open(url, headers=None, timeout=60):
    h = {"User-Agent": "renaissance-labs-language-probe/1.0"}
    host = urllib.parse.urlparse(url).hostname or ""
    tok = hf_token()
    if tok and host in ("huggingface.co", "datasets-server.huggingface.co"):
        h["Authorization"] = f"Bearer {tok}"
    if headers:
        h.update(headers)
    return _OPENER.open(urllib.request.Request(url, headers=h), timeout=timeout)


def http_get(url, headers=None, timeout=60, max_bytes=None, expect_partial=False):
    with http_open(url, headers=headers, timeout=timeout) as resp:
        if expect_partial and resp.status != 206:
            raise IOError(f"server ignored the Range header (HTTP {resp.status}) for {url}")
        if max_bytes is None:
            return resp.read()
        data = resp.read(max_bytes + 1)
        if len(data) > max_bytes:
            raise IOError(f"response from {url} exceeds {max_bytes} bytes")
        return data


def hub_url(repo, fname, revision="main"):
    return f"https://huggingface.co/{urllib.parse.quote(repo, safe='/')}/resolve/{revision}/{fname}"


# ---------------------------------------------------------------------------
# Model sources: local directory or Hub repo
# ---------------------------------------------------------------------------

def model_dir(model, cache_dir):
    if os.path.isdir(model):
        return os.path.abspath(model)
    return os.path.join(cache_dir, model.replace("/", "__"))


def fetch_tokenizer_files(model, cache_dir):
    """Ensure tokenizer.json (+ config.json, tokenizer_config.json if present) are local."""
    if os.path.isdir(model):
        ok = os.path.isfile(os.path.join(model, "tokenizer.json"))
        return {"status": "ok" if ok else "missing_tokenizer", "dir": os.path.abspath(model)}
    d = model_dir(model, cache_dir)
    os.makedirs(d, exist_ok=True)
    for fname, required in (("tokenizer.json", True), ("config.json", False), ("tokenizer_config.json", False)):
        dest = os.path.join(d, fname)
        if os.path.isfile(dest):
            continue
        try:
            data = http_get(hub_url(model, fname), max_bytes=64 * 1024 * 1024)
        except urllib.error.HTTPError as ex:
            if ex.code in (401, 403):
                return {"status": "gated", "dir": d, "reason": f"HTTP {ex.code}: accept the license on the Hub and set HF_TOKEN"}
            if ex.code == 404:
                if required:
                    return {"status": "missing_tokenizer", "dir": d, "reason": "no tokenizer.json (sentencepiece-only repos are not supported)"}
                continue
            return {"status": "error", "dir": d, "reason": f"HTTP {ex.code} for {fname}"}
        except Exception as ex:  # network, timeout
            return {"status": "error", "dir": d, "reason": f"{type(ex).__name__}: {ex}"}
        with open(dest + ".part", "wb") as f:
            f.write(data)
        os.replace(dest + ".part", dest)
    return {"status": "ok", "dir": d}


# ---------------------------------------------------------------------------
# Corpus
# ---------------------------------------------------------------------------

def load_corpus(corpus_dir, langs=None):
    data = {}
    for fn in sorted(os.listdir(corpus_dir)):
        if not fn.endswith(".txt"):
            continue
        lang = fn[:-4]
        if langs and lang not in langs:
            continue
        lines = [ln.strip() for ln in open(os.path.join(corpus_dir, fn), encoding="utf-8") if ln.strip()]
        if lines:
            data[lang] = lines
    if not data:
        raise FileNotFoundError(f"no <lang>.txt files found in {corpus_dir}")
    parallel = "en" in data and len({len(v) for v in data.values()}) == 1
    return data, parallel


def is_space_delimited(lang):
    return re.split(r"[_-]", lang)[0].lower() not in NON_SPACE_LANGS


def cmd_fetch_flores(args):
    langs = [x.strip() for x in args.langs.split(",") if x.strip()]
    os.makedirs(args.out, exist_ok=True)
    wrote = 0
    for lang in langs:
        code = FLORES_CODES.get(lang, lang)
        rows = []
        offset = 0
        try:
            while len(rows) < args.n:
                length = min(100, args.n - len(rows))
                url = ("https://datasets-server.huggingface.co/rows?dataset=openlanguagedata/flores_plus"
                       f"&config={code}&split={args.split}&offset={offset}&length={length}")
                page = json.loads(http_get(url, max_bytes=32 * 1024 * 1024))
                batch = [r["row"].get("text") or r["row"].get("sentence") for r in page.get("rows", [])]
                batch = [b for b in batch if b]
                if not batch:
                    break
                rows.extend(batch)
                offset += len(batch)
        except urllib.error.HTTPError as ex:
            print(f"  [skipped] {lang} ({code}): HTTP {ex.code} (FLORES+ is gated; accept its terms on the Hub and set HF_TOKEN)")
            continue
        except Exception as ex:
            print(f"  [skipped] {lang} ({code}): {type(ex).__name__}: {ex}")
            continue
        with open(os.path.join(args.out, f"{lang}.txt"), "w", encoding="utf-8") as f:
            f.write("\n".join(r.replace("\n", " ") for r in rows) + "\n")
        wrote += 1
        print(f"  [ok] {lang} ({code}): {len(rows)} sentences")
    print(f"Wrote {wrote}/{len(langs)} languages to {args.out}")
    return 0 if wrote else 1


# ---------------------------------------------------------------------------
# Tokenizer metrics
# ---------------------------------------------------------------------------

def tokenizer_info(tok_json_path):
    j = json.load(open(tok_json_path, encoding="utf-8"))
    model = j.get("model") or {}
    pre = j.get("pre_tokenizer") or {}
    pre_types = []
    if pre.get("type") == "Sequence":
        pre_types = [p.get("type") for p in pre.get("pretokenizers", [])]
    elif pre:
        pre_types = [pre.get("type")]
    return {
        "model_type": model.get("type"),
        "byte_fallback": bool(model.get("byte_fallback", False)),
        "pre_tokenizers": pre_types,
        "unk_token": model.get("unk_token"),
    }


def tokenizer_metrics(tok, lines, lang, unk_id=None):
    space = is_space_delimited(lang)
    n_tok = n_chars = n_bytes = n_words = 0
    multi = heavy = subchar = unk = 0
    counts = collections.Counter()
    for line in lines:
        enc = tok.encode(line, add_special_tokens=False)
        ids, offs = enc.ids, enc.offsets
        n_tok += len(ids)
        n_chars += len(line)
        n_bytes += len(line.encode("utf-8"))
        counts.update(ids)
        if unk_id is not None:
            unk += sum(1 for i in ids if i == unk_id)
        # Sub-character tokens: spans that overlap a neighbour (byte pieces of one character)
        for k, (s, e) in enumerate(offs):
            if e <= s:
                continue
            prev_overlap = k > 0 and offs[k - 1][1] > s and offs[k - 1][1] > offs[k - 1][0]
            next_overlap = k + 1 < len(offs) and offs[k + 1][0] < e and offs[k + 1][1] > offs[k + 1][0]
            if prev_overlap or next_overlap:
                subchar += 1
        if space:
            j = 0
            for m in RE_WORD.finditer(line):
                ws, we = m.start(), m.end()
                n_words += 1
                while j < len(offs) and offs[j][1] <= ws:
                    j += 1
                c = 0
                k = j
                while k < len(offs) and offs[k][0] < we:
                    if offs[k][1] > ws and offs[k][1] > offs[k][0]:
                        c += 1
                    k += 1
                multi += c >= 2
                heavy += c >= 3
    res = {
        "lines": len(lines),
        "chars": n_chars,
        "bytes": n_bytes,
        "tokens": n_tok,
        "words": n_words if space else None,
        "tokens_per_word": round(n_tok / n_words, 4) if space and n_words else None,
        "tokens_per_char": round(n_tok / max(1, n_chars), 4),
        "bytes_per_token": round(n_bytes / max(1, n_tok), 4),
        "multi_token_word_rate": round(multi / n_words, 4) if space and n_words else None,
        "heavy_fragment_word_rate": round(heavy / n_words, 4) if space and n_words else None,
        "sub_char_token_rate": round(subchar / max(1, n_tok), 4),
        "unk_rate": round(unk / max(1, n_tok), 4),
        "distinct_tokens": len(counts),
    }
    return res, counts


# ---------------------------------------------------------------------------
# Embedding rows via range requests (or local safetensors)
# ---------------------------------------------------------------------------

class RowSource:
    """Reads byte ranges from a local file or a Hub file (CDN URL resolved once)."""

    def __init__(self, model, fname, cache_dir):
        self.local = None
        self.url = None
        mdir = model_dir(model, cache_dir)
        if os.path.isdir(model):
            self.local = os.path.join(mdir, fname)
            if not os.path.isfile(self.local):
                raise FileNotFoundError(self.local)
        else:
            # Resolve the redirect once so later range requests go straight to the CDN.
            with http_open(hub_url(model, fname), headers={"Range": "bytes=0-7"}) as resp:
                if resp.status != 206:
                    raise IOError(f"Range requests not supported for {model}/{fname} (HTTP {resp.status})")
                resp.read()
                self.url = resp.geturl()

    def read(self, start, end):
        """Inclusive byte range."""
        n = end - start + 1
        if self.local:
            with open(self.local, "rb") as f:
                f.seek(start)
                data = f.read(n)
        else:
            data = http_get(self.url, headers={"Range": f"bytes={start}-{end}"}, max_bytes=n, expect_partial=True)
        if len(data) != n:
            raise IOError(f"short read: got {len(data)} of {n} bytes")
        return data


def safetensors_header(src):
    n = struct.unpack("<Q", src.read(0, 7))[0]
    if n <= 0 or n > 200 * 1024 * 1024:
        raise IOError(f"implausible safetensors header length {n}")
    return json.loads(src.read(8, 8 + n - 1).decode("utf-8")), 8 + n


def _pick_embedding_name(names):
    cands = [k for k in names if k.endswith(EMBED_SUFFIXES)]
    text_only = [k for k in cands if not RE_NON_TEXT_TOWER.search(k)]
    cands = text_only or cands
    return min(cands, key=len) if cands else None


def locate_embedding(model, cache_dir):
    """Return (RowSource, tensor_meta, data_start, tensor_name)."""
    mdir = model_dir(model, cache_dir)
    index = None
    if os.path.isdir(model):
        p = os.path.join(mdir, "model.safetensors.index.json")
        if os.path.isfile(p):
            index = json.load(open(p, encoding="utf-8"))
    else:
        try:
            index = json.loads(http_get(hub_url(model, "model.safetensors.index.json"), max_bytes=32 * 1024 * 1024))
        except urllib.error.HTTPError as ex:
            if ex.code != 404:
                raise
    if index:
        name = _pick_embedding_name(index["weight_map"].keys())
        if not name:
            raise KeyError("no token-embedding tensor in weight_map")
        fname = index["weight_map"][name]
    else:
        fname, name = "model.safetensors", None
    src = RowSource(model, fname, cache_dir)
    header, data_start = safetensors_header(src)
    if name is None:
        name = _pick_embedding_name([k for k in header if k != "__metadata__"])
        if not name:
            raise KeyError("no token-embedding tensor in model.safetensors")
    meta = header[name]
    if meta["dtype"] not in DTYPE_SIZE:
        raise ValueError(f"unsupported embedding dtype {meta['dtype']}")
    return src, meta, data_start, name


def decode_rows(raw, dtype, hidden):
    np = _np()
    if dtype == "F32":
        arr = np.frombuffer(raw, dtype=np.float32)
    elif dtype == "F16":
        arr = np.frombuffer(raw, dtype=np.float16).astype(np.float32)
    else:  # BF16
        arr = (np.frombuffer(raw, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)
    return arr.reshape(-1, hidden)


def coalesce(ids, max_gap):
    ranges = []
    for i in sorted(set(ids)):
        if ranges and i - ranges[-1][1] <= max_gap + 1:
            ranges[-1][1] = i
        else:
            ranges.append([i, i])
    return ranges


def fetch_rows(src, meta, data_start, ids, max_gap=4, max_requests=3000, max_bytes=400 * 1024 * 1024, workers=16):
    np = _np()
    rows_total, hidden = meta["shape"]
    row_bytes = hidden * DTYPE_SIZE[meta["dtype"]]
    ids = [i for i in ids if 0 <= i < rows_total]
    ranges = coalesce(ids, max_gap)
    total = sum((b - a + 1) * row_bytes for a, b in ranges)
    if len(ranges) > max_requests:
        raise ValueError(f"{len(ranges)} range requests needed (> --max-requests {max_requests}); lower --tokens-per-lang")
    if total > max_bytes:
        raise ValueError(f"{total / 1e6:.0f} MB needed (> --max-embed-mb); lower --tokens-per-lang or --max-gap")
    base = data_start + meta["data_offsets"][0]

    def get(rng):
        a, b = rng
        raw = src.read(base + a * row_bytes, base + (b + 1) * row_bytes - 1)
        return a, decode_rows(raw, meta["dtype"], hidden)

    out = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        for a, block in ex.map(get, ranges):
            for k in range(block.shape[0]):
                out[a + k] = block[k]
    wanted = set(ids)
    return {i: v.astype(np.float32) for i, v in out.items() if i in wanted}, {"requests": len(ranges), "bytes": total}


def load_row_cache(path):
    np = _np()
    if not os.path.isfile(path):
        return {}
    z = np.load(path)
    return {int(i): z["rows"][k].astype(np.float32) for k, i in enumerate(z["ids"])}


def save_row_cache(path, rows):
    np = _np()
    ids = np.array(sorted(rows), dtype=np.int64)
    np.savez(path, ids=ids, rows=np.stack([rows[int(i)] for i in ids]).astype(np.float16))


def baseline_ids(n_vocab, blocks=16, block=128, seed=0):
    if n_vocab <= blocks * block:
        return list(range(n_vocab))
    rng = random.Random(seed)
    ids = set()
    for _ in range(blocks):
        s = rng.randrange(0, n_vocab - block)
        ids.update(range(s, s + block))
    return sorted(ids)


def embedding_metrics(rows, base_ids, lang_counts, special_ids):
    np = _np()
    b_ids = [i for i in base_ids if i in rows and i not in special_ids]
    B = np.stack([rows[i] for i in b_ids])
    bn = np.linalg.norm(B, axis=1)
    keep = bn > 0
    B, bn = B[keep], bn[keep]
    mu = B.mean(axis=0)
    p2, med = float(np.percentile(bn, 2)), float(np.median(bn))

    def mean_centered_cos(M):
        C = M - mu
        U = C / np.maximum(np.linalg.norm(C, axis=1, keepdims=True), 1e-12)
        n = U.shape[0]
        if n < 2:
            return None
        s = U.sum(axis=0)
        return round(float((s @ s - n) / (n * (n - 1))), 4)

    out = {"baseline": {"rows": int(B.shape[0]), "median_norm": round(med, 5), "p2_norm": round(p2, 5),
                        "mean_centered_cos": mean_centered_cos(B)}, "langs": {}}
    for lang, counts in lang_counts.items():
        ids = [i for i in counts if i in rows and i not in special_ids]
        if not ids:
            continue
        w = np.array([counts[i] for i in ids], dtype=np.float64)
        M = np.stack([rows[i] for i in ids])
        n = np.linalg.norm(M, axis=1)
        total_occ = sum(c for i, c in counts.items() if i not in special_ids)
        out["langs"][lang] = {
            "tokens_probed": len(ids),
            "occurrence_coverage": round(float(w.sum() / max(1, total_occ)), 4),
            "weighted_norm_ratio": round(float((w * n).sum() / w.sum() / med), 4) if med > 0 else None,
            "low_norm_occurrence_rate": round(float(w[n < p2].sum() / w.sum()), 4),
            "mean_centered_cos": mean_centered_cos(M),
        }
    return out


# ---------------------------------------------------------------------------
# probe
# ---------------------------------------------------------------------------

def probe_model(model, corpus, parallel, args):
    tk = _tokenizers()
    fetched = fetch_tokenizer_files(model, args.cache_dir)
    rec = {"status": fetched["status"]}
    if fetched["status"] != "ok":
        rec["reason"] = fetched.get("reason")
        return rec
    tok_path = os.path.join(fetched["dir"], "tokenizer.json")
    try:
        tok = tk.Tokenizer.from_file(tok_path)
    except Exception as ex:
        return {"status": "error", "reason": f"cannot load tokenizer.json: {ex}"}
    info = tokenizer_info(tok_path)
    unk_id = tok.token_to_id(info["unk_token"]) if info.get("unk_token") else None
    cfg_path = os.path.join(fetched["dir"], "config.json")
    cfg = json.load(open(cfg_path, encoding="utf-8")) if os.path.isfile(cfg_path) else {}
    rec.update({
        "vocab_size": tok.get_vocab_size(with_added_tokens=True),
        "base_vocab_size": tok.get_vocab_size(with_added_tokens=False),
        "tokenizer": info,
        "hidden_size": cfg.get("hidden_size") or (cfg.get("text_config") or {}).get("hidden_size"),
        "langs": {},
    })
    lang_counts = {}
    for lang, lines in corpus.items():
        m, counts = tokenizer_metrics(tok, lines, lang, unk_id=unk_id)
        rec["langs"][lang] = m
        lang_counts[lang] = counts
    if parallel:
        en_tok = rec["langs"]["en"]["tokens"]
        for lang, m in rec["langs"].items():
            m["parity_vs_en"] = round(m["tokens"] / en_tok, 4) if en_tok else None

    if args.embeddings:
        try:
            special = set()
            try:
                special = set(tok.get_added_tokens_decoder().keys())
            except Exception:
                pass
            src, meta, data_start, name = locate_embedding(model, args.cache_dir)
            embed_langs = [l for l in (args.embed_langs.split(",") if args.embed_langs else corpus.keys()) if l in lang_counts]
            top = {l: collections.Counter(dict(lang_counts[l].most_common(args.tokens_per_lang))) for l in embed_langs}
            base = baseline_ids(rec["base_vocab_size"], blocks=args.baseline_blocks, block=128)
            want = set(base)
            for c in top.values():
                want.update(c.keys())
            cache_path = os.path.join(model_dir(model, args.cache_dir), "embed_rows.npz")
            rows = load_row_cache(cache_path)
            missing = sorted(want - set(rows))
            stats = {"requests": 0, "bytes": 0}
            if missing:
                new, stats = fetch_rows(src, meta, data_start, missing, max_gap=args.max_gap,
                                        max_requests=args.max_requests, max_bytes=int(args.max_embed_mb * 1024 * 1024),
                                        workers=args.workers)
                rows.update(new)
                if not os.path.isdir(model):
                    save_row_cache(cache_path, rows)
            em = embedding_metrics(rows, base, top, special)
            em.update({"tensor": name, "dtype": meta["dtype"], "shape": meta["shape"], "fetch": stats,
                       "tokens_per_lang": args.tokens_per_lang})
            rec["embeddings"] = em
        except Exception as ex:
            rec["embeddings"] = {"status": "error", "reason": f"{type(ex).__name__}: {ex}"}
    return rec


def cmd_probe(args):
    langs = [x.strip() for x in args.langs.split(",")] if args.langs else None
    corpus, parallel = load_corpus(args.corpus, langs)
    receipt = {
        "schema_version": SCHEMA_VERSION,
        "generated_at": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "corpus": {"dir": os.path.abspath(args.corpus), "langs": sorted(corpus), "parallel": parallel,
                   "lines": {l: len(v) for l, v in corpus.items()}},
        "models": {},
    }
    for model in args.models:
        rec = probe_model(model, corpus, parallel, args)
        receipt["models"][model] = rec
        emb = rec.get("embeddings") or {}
        extra = ""
        if emb.get("status") == "error":
            extra = f" | embeddings: {emb['reason']}"
        elif emb:
            extra = f" | embeddings: {emb['fetch']['requests']} requests, {emb['fetch']['bytes'] / 1e6:.1f} MB"
        sys.stderr.write(f"  [{rec['status']}] {model}{(' (' + rec['reason'] + ')') if rec.get('reason') else ''}{extra}\n")
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(receipt, f, indent=2, ensure_ascii=False)
            f.write("\n")
    print(json.dumps(receipt, indent=2, ensure_ascii=False) if args.format == "json" else render_markdown(receipt))
    return 0


# ---------------------------------------------------------------------------
# correlate
# ---------------------------------------------------------------------------

def _ranks(xs):
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    r = [0.0] * len(xs)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        avg = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            r[order[k]] = avg
        i = j + 1
    return r


def _pearson(a, b):
    n = len(a)
    ma, mb = sum(a) / n, sum(b) / n
    va = sum((x - ma) ** 2 for x in a)
    vb = sum((y - mb) ** 2 for y in b)
    if va == 0 or vb == 0:
        return None
    return sum((x - ma) * (y - mb) for x, y in zip(a, b)) / math.sqrt(va * vb)


def spearman(x, y, permutations=10000, seed=0):
    if len(x) < 3:
        return None, None
    rx, ry = _ranks(x), _ranks(y)
    rho = _pearson(rx, ry)
    if rho is None:
        return None, None
    rng = random.Random(seed)
    ry_perm = list(ry)
    hits = 0
    for _ in range(permutations):
        rng.shuffle(ry_perm)
        r = _pearson(rx, ry_perm)
        if r is not None and abs(r) >= abs(rho) - 1e-12:
            hits += 1
    return rho, (hits + 1) / (permutations + 1)


METRICS = [
    ("tokens_per_word", "tok"), ("tokens_per_char", "tok"), ("bytes_per_token", "tok"), ("parity_vs_en", "tok"),
    ("multi_token_word_rate", "tok"), ("heavy_fragment_word_rate", "tok"), ("sub_char_token_rate", "tok"),
    ("weighted_norm_ratio", "emb"), ("low_norm_occurrence_rate", "emb"), ("mean_centered_cos", "emb"),
]


def metric_value(rec, lang, metric, kind):
    if kind == "tok":
        return (rec.get("langs") or {}).get(lang, {}).get(metric)
    return ((rec.get("embeddings") or {}).get("langs") or {}).get(lang, {}).get(metric)


def cmd_correlate(args):
    receipt = json.load(open(args.receipt, encoding="utf-8"))
    rows = []
    with open(args.scores, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            try:
                rows.append((r["model"].strip(), r["lang"].strip(), float(r["score"])))
            except (KeyError, ValueError):
                continue
    results = []
    for metric, kind in METRICS:
        xs, ys = [], []
        for model, lang, score in rows:
            rec = receipt["models"].get(model)
            if not rec or rec.get("status") != "ok":
                continue
            v = metric_value(rec, lang, metric, kind)
            if v is None:
                continue
            xs.append(float(v))
            ys.append(score)
        rho, p = spearman(xs, ys, permutations=args.permutations)
        results.append({"metric": metric, "n": len(xs), "spearman_rho": None if rho is None else round(rho, 4),
                        "permutation_p": None if p is None else round(p, 4)})
    out = {"receipt": os.path.abspath(args.receipt), "scores": os.path.abspath(args.scores), "results": results}
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2)
            f.write("\n")
    lines = ["| Metric | n | Spearman ρ | permutation p |", "|---|---:|---:|---:|"]
    for r in results:
        rho = "—" if r["spearman_rho"] is None else f"{r['spearman_rho']:+.3f}"
        p = "—" if r["permutation_p"] is None else f"{r['permutation_p']:.4f}"
        lines.append(f"| `{r['metric']}` | {r['n']} | {rho} | {p} |")
    if any(0 < r["n"] < 10 for r in results):
        lines.append("\nn < 10 for some metrics: treat these correlations as anecdotes, not evidence.")
    print("\n".join(lines))
    return 0


# ---------------------------------------------------------------------------
# report
# ---------------------------------------------------------------------------

def _fmt(v, pct=False, nd=2):
    if v is None:
        return "—"
    return f"{v:.1%}" if pct else f"{v:.{nd}f}"


def render_markdown(receipt):
    c = receipt["corpus"]
    ok = {m: r for m, r in receipt["models"].items() if r.get("status") == "ok"}
    lines = ["# Language Probe Receipt", "",
             f"- **Corpus:** `{c['dir']}` ({', '.join(c['langs'])}; parallel: {c['parallel']})",
             f"- **Models probed:** {len(ok)} ok of {len(receipt['models'])}"]
    bad = {m: r for m, r in receipt["models"].items() if r.get("status") != "ok"}
    for m, r in bad.items():
        lines.append(f"  - `{m}`: {r['status']} ({r.get('reason', '')})")
    for lang in c["langs"]:
        if lang == "en" and len(c["langs"]) > 1 and c["parallel"]:
            continue
        space = is_space_delimited(lang)
        unit = "tok/word" if space else "tok/char"
        hdr = f"| Model | {unit} | bytes/tok | parity vs en | ≥2-token words | sub-char tokens | emb norm ratio | low-norm occ. |"
        lines += ["", f"## `{lang}`", "", hdr, "|---|---:|---:|---:|---:|---:|---:|---:|"]

        def key(item):
            m = item[1]["langs"].get(lang, {})
            v = m.get("parity_vs_en") or m.get("tokens_per_word" if space else "tokens_per_char")
            return v if v is not None else 1e9

        for model, r in sorted(ok.items(), key=key):
            m = r["langs"].get(lang)
            if not m:
                continue
            e = ((r.get("embeddings") or {}).get("langs") or {}).get(lang, {})
            lines.append(
                f"| `{model}` | {_fmt(m['tokens_per_word'] if space else m['tokens_per_char'])} | {_fmt(m['bytes_per_token'])} | "
                f"{_fmt(m.get('parity_vs_en'))} | {_fmt(m['multi_token_word_rate'], pct=True)} | {_fmt(m['sub_char_token_rate'], pct=True)} | "
                f"{_fmt(e.get('weighted_norm_ratio'))} | {_fmt(e.get('low_norm_occurrence_rate'), pct=True)} |")
    return "\n".join(lines) + "\n"


def cmd_report(args):
    print(render_markdown(json.load(open(args.receipt, encoding="utf-8"))))
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description="Zero-GPU language-readiness probe for Hugging Face models.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("fetch-flores", help="Download parallel FLORES+ sentences into <out>/<lang>.txt.")
    p.add_argument("--langs", required=True, help="Comma-separated short codes, e.g. en,sv,fi,de.")
    p.add_argument("--split", default="dev", choices=["dev", "devtest"])
    p.add_argument("--n", type=int, default=200, help="Sentences per language (default 200).")
    p.add_argument("--out", required=True)
    p.set_defaults(func=cmd_fetch_flores)

    p = sub.add_parser("probe", help="Tokenizer (and optional embedding) metrics per model and language.")
    p.add_argument("models", nargs="+", help="Hub repo ids or local directories containing tokenizer.json.")
    p.add_argument("--corpus", default=SAMPLE_CORPUS, help="Directory of <lang>.txt files (default: bundled 12-sentence sample).")
    p.add_argument("--langs", default=None, help="Comma-separated subset of corpus languages.")
    p.add_argument("--embeddings", action="store_true", help="Also fetch embedding rows with range requests.")
    p.add_argument("--embed-langs", default=None, help="Languages for the embedding probe (default: all).")
    p.add_argument("--tokens-per-lang", type=int, default=300, help="Most frequent tokens per language to fetch (default 300).")
    p.add_argument("--baseline-blocks", type=int, default=16, help="Random 128-row blocks for the baseline (default 16).")
    p.add_argument("--max-gap", type=int, default=4, help="Merge row ranges separated by at most this many rows.")
    p.add_argument("--max-requests", type=int, default=3000)
    p.add_argument("--max-embed-mb", type=float, default=400.0)
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--cache-dir", default=DEFAULT_CACHE)
    p.add_argument("--out", default=None)
    p.add_argument("--format", choices=["markdown", "json"], default="markdown")
    p.set_defaults(func=cmd_probe)

    p = sub.add_parser("correlate", help="Spearman correlation of probe metrics with benchmark scores.")
    p.add_argument("receipt")
    p.add_argument("--scores", required=True, help="CSV with columns model,lang,score.")
    p.add_argument("--permutations", type=int, default=10000)
    p.add_argument("--out", default=None)
    p.set_defaults(func=cmd_correlate)

    p = sub.add_parser("report", help="Markdown summary of a probe receipt.")
    p.add_argument("receipt")
    p.set_defaults(func=cmd_report)

    args = ap.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
