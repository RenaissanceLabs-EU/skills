#!/usr/bin/env python3
# /// script
# requires-python = ">=3.9"
# dependencies = ["model2vec>=0.6", "numpy"]
# ///
"""hfmodels - a local, searchable index of Hugging Face *model* metadata.

Sister of hfmeta.py (datasets). It never downloads weights or files. It reads the public
Hub API (1000 model records per request, only the fields listed in EXPAND) and stores them in
one SQLite file. Standard library only; semantic search (`embed`, `search --semantic`) needs
numpy and model2vec, so run those with `uv run hfmodels.py ...`.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import os
import re
import shutil
import sqlite3
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone

HUB = "https://huggingface.co/api/models"
USER_AGENT = "hfmodels/0.1"
EMBED_MODEL = "minishlab/potion-multilingual-128M"
RELEASE_REPO = os.environ.get("HFMODELS_REPO", "RenaissanceLabsEU/hf-models-metadataset")

EXPAND = ["author", "baseModels", "createdAt", "disabled", "downloads", "downloadsAllTime",
          "gated", "lastModified", "library_name", "likes", "pipeline_tag", "private", "safetensors",
          "sha", "tags", "trendingScore"]


def default_db():
    if os.environ.get("HFMODELS_DB"):
        return os.environ["HFMODELS_DB"]
    cache = os.path.join(os.path.expanduser("~"), ".cache", "hfmodels", "hfmodels.db")
    here = os.path.dirname(os.path.realpath(__file__))
    for _ in range(4):
        for cand in (os.path.join(here, "hfmodels.db"), os.path.join(here, "hfmodels", "hfmodels.db")):
            if os.path.exists(cand):
                return cand
        here = os.path.dirname(here)
    return cache


DEFAULT_DB = default_db()

SCHEMA = """
CREATE TABLE IF NOT EXISTS models (
  rid INTEGER PRIMARY KEY,
  id TEXT UNIQUE NOT NULL,
  author TEXT,
  name TEXT,
  created_at TEXT,
  last_modified TEXT,
  downloads INTEGER,          -- recent (about 30 days)
  downloads_all INTEGER,      -- all time
  likes INTEGER,
  trending REAL,
  pipeline_tag TEXT,
  library TEXT,
  gated TEXT,
  disabled INTEGER,
  license TEXT,
  license_class TEXT,
  params INTEGER,             -- total parameters, from safetensors metadata (NULL if unknown)
  base_model TEXT,            -- first base model id
  base_relation TEXT,         -- finetune, adapter, merge, quantized
  n_tags INTEGER,
  sha TEXT,
  crawled_at TEXT
);
CREATE INDEX IF NOT EXISTS m_downloads ON models(downloads);
CREATE INDEX IF NOT EXISTS m_author ON models(author);
CREATE INDEX IF NOT EXISTS m_modified ON models(last_modified);
CREATE INDEX IF NOT EXISTS m_pipeline ON models(pipeline_tag);
CREATE INDEX IF NOT EXISTS m_base ON models(base_model);

CREATE TABLE IF NOT EXISTS tags (
  rid INTEGER NOT NULL, kind TEXT NOT NULL, value TEXT NOT NULL,
  PRIMARY KEY (rid, kind, value)
) WITHOUT ROWID;
CREATE INDEX IF NOT EXISTS t_kv ON tags(kind, value);

CREATE VIRTUAL TABLE IF NOT EXISTS fts USING fts5(
  id, tags, tokenize='unicode61 remove_diacritics 0'
);
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT);
"""

# Bare tags that name a file format or runtime rather than a model family.
FORMAT_TAGS = {"safetensors", "gguf", "onnx", "pytorch", "tf", "jax", "tflite", "openvino", "coreml",
               "mlx", "ggml", "tf", "rust", "keras", "tensorboard", "coreml", "ctranslate2", "llamafile"}
QUANT_TAGS = {"4-bit", "8-bit", "bitsandbytes", "awq", "gptq", "fp8", "fp4", "nvfp4", "exl2", "exl3",
              "hqq", "eetq", "compressed-tensors", "modelopt", "autoround"}
LANG_RE = re.compile(r"^[a-z]{2}$")


def now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def connect(path):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    db = sqlite3.connect(path)
    db.row_factory = sqlite3.Row
    db.execute("PRAGMA journal_mode=WAL")
    db.execute("PRAGMA synchronous=NORMAL")
    db.executescript(SCHEMA)
    return db


def license_class(lic):
    if not lic:
        return "none"
    l = lic.lower()
    if "-nc" in l or l.endswith("nc") or "noncommercial" in l or "non-commercial" in l:
        return "noncommercial"
    if l.startswith(("mit", "apache", "bsd", "cc0", "isc", "unlicense", "pddl", "wtfpl", "odc-by",
                     "cdla-permissive", "zlib", "postgresql", "ecl", "bsl", "openrail", "creativeml")):
        return "permissive"
    if l.startswith("cc-by-nd"):
        return "noderivs"
    if l.startswith(("cc-by-sa", "gpl", "agpl", "lgpl", "odbl", "cdla-sharing", "gfdl", "mpl", "eupl",
                     "osl", "cecill")):
        return "sharealike"
    if re.match(r"cc-by-\d", l) or l in ("cc-by", "cc"):
        return "permissive"
    return "other"


# ---------------------------------------------------------------- HTTP

def _reset_seconds(headers):
    m = re.search(r"t=(\d+)", headers.get("ratelimit") or "")
    return int(m.group(1)) if m else 0


def http_get(url, token=None, retries=6):
    for attempt in range(retries):
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        if token:
            req.add_header("Authorization", "Bearer " + token)
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                body, status, headers = r.read(), r.status, r.headers
        except urllib.error.HTTPError as e:
            body, status, headers = e.read(), e.code, e.headers
        except OSError as e:
            wait = 2 ** attempt * 2
            print("  network error (%s), retrying in %ds" % (e, wait), file=sys.stderr)
            time.sleep(wait)
            continue
        if status in (429, 500, 502, 503, 504):
            if attempt == retries - 1:
                return status, None, headers
            wait = _reset_seconds(headers) or int(headers.get("Retry-After") or 0) or 2 ** attempt * 5
            print("  HTTP %d, waiting %ds" % (status, wait), file=sys.stderr)
            time.sleep(min(wait, 330) + 1)
            continue
        m = re.search(r"r=(\d+);t=(\d+)", headers.get("ratelimit") or "")
        if m and int(m.group(1)) <= 2:
            print("  rate limit window used up, waiting %ss" % m.group(2), file=sys.stderr)
            time.sleep(int(m.group(2)) + 1)
        try:
            data = json.loads(body) if body else None
        except ValueError:
            data = None
        return status, data, headers
    return 0, None, {}


def next_link(headers):
    m = re.search(r'<([^>]+)>;\s*rel="next"', headers.get("Link") or "")
    return m.group(1) if m else None


# ---------------------------------------------------------------- ingest

def sane_int(x):
    return x if isinstance(x, int) and not isinstance(x, bool) and 0 <= x < 2 ** 62 else None


def upsert(db, r, stamp):
    mid = r.get("id") or r.get("modelId")
    if not mid:
        return
    tags = r.get("tags") or []
    lic, datasets, langs, arxiv, plain = None, [], [], [], []
    base_rel, base_id = None, None
    kinds = set()
    for t in tags:
        if t.startswith("license:"):
            lic = lic or t[8:]
        elif t.startswith("dataset:"):
            datasets.append(t[8:])
        elif t.startswith("arxiv:"):
            arxiv.append(t[6:])
        elif t.startswith("base_model:"):
            pass  # handled via baseModels below, which carries the relation
        elif t.startswith(("region:", "doi:", "deploy:")):
            kinds.add(("meta", t))
        elif ":" in t:
            kinds.add(("tag", t))
        elif t in FORMAT_TAGS:
            kinds.add(("format", t))
        elif LANG_RE.match(t):
            langs.append(t)
        elif t in QUANT_TAGS:
            kinds.add(("quant", t))
        else:
            plain.append(t)
    bm = r.get("baseModels") or {}
    bms = [m.get("id") for m in (bm.get("models") or []) if m.get("id")]
    if bms:
        base_id, base_rel = bms[0], bm.get("relation")
    st = r.get("safetensors") or {}
    params = sane_int(st.get("total"))
    gated = r.get("gated")
    gated = "no" if not gated else (gated if isinstance(gated, str) else "yes")
    author = r.get("author") or (mid.split("/")[0] if "/" in mid else None)
    name = mid.split("/", 1)[1] if "/" in mid else mid
    row = db.execute("SELECT rid FROM models WHERE id=?", (mid,)).fetchone()
    vals = (author, name, r.get("createdAt"), r.get("lastModified"), sane_int(r.get("downloads")),
            sane_int(r.get("downloadsAllTime")), sane_int(r.get("likes")), r.get("trendingScore"),
            r.get("pipeline_tag"), r.get("library_name"), gated, 1 if r.get("disabled") else 0,
            lic, license_class(lic), params, base_id, base_rel, len(tags), r.get("sha"), stamp)
    if row:
        rid = row[0]
        db.execute("""UPDATE models SET author=?,name=?,created_at=?,last_modified=?,downloads=?,
                      downloads_all=?,likes=?,trending=?,pipeline_tag=?,library=?,gated=?,disabled=?,
                      license=?,license_class=?,params=?,base_model=?,base_relation=?,n_tags=?,sha=?,
                      crawled_at=? WHERE rid=?""", vals + (rid,))
        db.execute("DELETE FROM tags WHERE rid=?", (rid,))
        db.execute("DELETE FROM fts WHERE rowid=?", (rid,))
    else:
        cur = db.execute("""INSERT INTO models(author,name,created_at,last_modified,downloads,downloads_all,
                         likes,trending,pipeline_tag,library,gated,disabled,license,license_class,params,
                         base_model,base_relation,n_tags,sha,crawled_at,id) VALUES
                         (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""", vals + (mid,))
        rid = cur.lastrowid
    rows = {(k, v) for k, v in kinds}
    rows |= {("dataset", d) for d in datasets} | {("language", l) for l in langs}
    rows |= {("arxiv", a) for a in arxiv} | {("arch", t) for t in plain}
    if r.get("library_name"):
        rows.add(("library", r["library_name"]))
    for m in bms[:5]:
        rows.add(("base_model", m))
    db.executemany("INSERT OR IGNORE INTO tags VALUES (?,?,?)", [(rid,) + x for x in rows])
    db.execute("INSERT INTO fts(rowid,id,tags) VALUES (?,?,?)",
               (rid, mid.replace("/", " ").replace("-", " ").replace("_", " ") + " " + mid,
                " ".join(plain + datasets[:5] + [r.get("pipeline_tag") or ""])))


def get_token():
    tok = os.environ.get("HF_TOKEN")
    if tok:
        return tok
    p = os.path.join(os.path.expanduser("~"), ".cache", "huggingface", "token")
    if os.environ.get("HFMODELS_USE_CACHED_TOKEN") and os.path.exists(p):
        return open(p).read().strip()
    return None


def cmd_crawl(args):
    db = connect(args.db)
    token = get_token()
    params = [("limit", 1000)] + [("expand[]", e) for e in EXPAND]
    scoped = bool(args.search or args.author or args.filter)
    if args.search:
        params.append(("search", args.search))
    if args.author:
        params.append(("author", args.author))
    if args.filter:
        params.append(("filter", ",".join(args.filter)))
    params += [("sort", "lastModified"), ("direction", "-1")] if args.update else \
              [("sort", "createdAt"), ("direction", "1")]
    url = HUB + "?" + urllib.parse.urlencode(params)
    state_key = None if (scoped or args.update) else "crawl_next"
    if state_key and not args.restart:
        saved = db.execute("SELECT value FROM meta WHERE key=?", (state_key,)).fetchone()
        if saved and saved[0]:
            url = saved[0]
            print("resuming earlier crawl (use --restart to start over)")
    stamp, total, pages, t0 = now(), 0, 0, time.time()
    while url:
        status, data, headers = http_get(url, token)
        if status != 200 or not isinstance(data, list):
            sys.exit("Hub API returned HTTP %s for %s" % (status, url))
        unchanged = 0
        if args.update:
            for r in data:
                row = db.execute("SELECT last_modified FROM models WHERE id=?", (r["id"],)).fetchone()
                if row and row[0] == r.get("lastModified"):
                    unchanged += 1
        with db:
            for r in data:
                if not r.get("private"):
                    upsert(db, r, stamp)
            url = next_link(headers) if data else None
            if state_key:
                db.execute("INSERT OR REPLACE INTO meta VALUES (?,?)", (state_key, url or ""))
        total += len(data)
        pages += 1
        last = data[-1].get("lastModified" if args.update else "createdAt", "")[:10] if data else ""
        print("  %8d models  page %d  at %s  %.0fs" % (total, pages, last, time.time() - t0), flush=True)
        if args.update and data and unchanged == len(data):
            print("reached models that are already up to date")
            break
        if args.max_pages and pages >= args.max_pages:
            print("stopped at --max-pages")
            break
    with db:
        if not url and state_key:
            db.execute("INSERT OR REPLACE INTO meta VALUES ('full_crawl_done', ?)", (stamp,))
        db.execute("INSERT OR REPLACE INTO meta VALUES ('last_crawl', ?)", (stamp,))
    n = db.execute("SELECT count(*) FROM models").fetchone()[0]
    print("done: %d records this run, %d models in %s" % (total, n, args.db))


# ---------------------------------------------------------------- query

SORTS = {"downloads": "downloads DESC", "downloads_all": "downloads_all DESC", "likes": "likes DESC",
         "recent": "last_modified DESC", "created": "created_at DESC", "params": "params DESC",
         "trending": "trending DESC"}


def add_filters(p):
    g = p.add_argument_group("filters")
    g.add_argument("text", nargs="*", help="full-text query over id and tags")
    g.add_argument("--task", action="append", default=[], help="pipeline_tag, e.g. text-generation")
    g.add_argument("--lang", action="append", default=[], help="language code in the tags, e.g. sv")
    g.add_argument("--library", action="append", default=[], help="transformers, diffusers, gguf-ish libs")
    g.add_argument("--tag", action="append", default=[], help="any tag value, e.g. moe, qwen3, gguf, 4-bit")
    g.add_argument("--dataset", action="append", default=[], help="trained on this dataset id")
    g.add_argument("--base-model", help="direct children of this model id")
    g.add_argument("--relation", choices=["finetune", "adapter", "merge", "quantized"])
    g.add_argument("--license", action="append", default=[])
    g.add_argument("--license-class", action="append", default=[],
                   choices=["permissive", "sharealike", "noncommercial", "noderivs", "other", "none"])
    g.add_argument("--author")
    g.add_argument("--min-downloads", type=int)
    g.add_argument("--min-likes", type=int)
    g.add_argument("--min-params", type=float, help="in billions, e.g. 7")
    g.add_argument("--max-params", type=float, help="in billions")
    g.add_argument("--modified-since", metavar="YYYY-MM-DD")
    g.add_argument("--created-since", metavar="YYYY-MM-DD")
    g.add_argument("--open", action="store_true", help="exclude gated and disabled")


def build_filters(a):
    w, p = [], []
    for kind, vals in (("pipeline", a.task), ("language", a.lang), ("library", a.library),
                       ("dataset", a.dataset)):
        for v in vals:
            if kind == "pipeline":
                w.append("m.pipeline_tag = ?")
            else:
                w.append("EXISTS (SELECT 1 FROM tags t WHERE t.rid=m.rid AND t.kind=? AND t.value=?)")
                p.append(kind)
            p.append(v)
    for v in a.tag:
        w.append("EXISTS (SELECT 1 FROM tags t WHERE t.rid=m.rid AND t.value=?)")
        p.append(v)
    if a.base_model:
        w.append("m.base_model = ?"); p.append(a.base_model)
    if a.relation:
        w.append("m.base_relation = ?"); p.append(a.relation)
    if a.license:
        w.append("m.license IN (%s)" % ",".join("?" * len(a.license))); p += a.license
    if a.license_class:
        w.append("m.license_class IN (%s)" % ",".join("?" * len(a.license_class))); p += a.license_class
    if a.author:
        w.append("m.author = ?"); p.append(a.author)
    if a.min_downloads is not None:
        w.append("m.downloads >= ?"); p.append(a.min_downloads)
    if a.min_likes is not None:
        w.append("m.likes >= ?"); p.append(a.min_likes)
    if a.min_params is not None:
        w.append("m.params >= ?"); p.append(int(a.min_params * 1e9))
    if a.max_params is not None:
        w.append("m.params <= ?"); p.append(int(a.max_params * 1e9))
    if a.modified_since:
        w.append("m.last_modified >= ?"); p.append(a.modified_since)
    if a.created_since:
        w.append("m.created_at >= ?"); p.append(a.created_since)
    if a.open:
        w.append("m.gated = 'no' AND m.disabled = 0")
    return w, p


def human(n):
    if n is None:
        return "-"
    for u, d in (("T", 1e12), ("B", 1e9), ("M", 1e6), ("K", 1e3)):
        if n >= d:
            return "%.1f%s" % (n / d, u)
    return str(n)


def cmd_search(args):
    db = connect(args.db)
    w, p = build_filters(args)
    if args.text and not args.semantic:
        q = " ".join('"%s"' % t.replace('"', "") for t in args.text)
        w.append("m.rid IN (SELECT rowid FROM fts WHERE fts MATCH ?)"); p.append(q)
    if args.semantic:
        import math
        pool = semantic_rids(args, db, " ".join(args.text), w, p)
        sims = dict(pool)
        rows = []
        ids = list(sims)
        for i in range(0, len(ids), 500):
            chunk = ids[i:i + 500]
            rows += db.execute("SELECT * FROM models WHERE rid IN (%s)" % ",".join("?" * len(chunk)),
                               chunk).fetchall()
        if args.sort in (None, "relevance"):
            # similarity from a small static model is coarse and the pool is full of near-identical
            # clones; popularity separates the real model from its hundred copies
            key = lambda r: sims[r["rid"]] + 0.06 * math.log10(1 + (r["downloads_all"] or r["downloads"] or 0))
            rows.sort(key=key, reverse=True)
        else:
            col = SORTS[args.sort].split()[0]
            rows.sort(key=lambda r: r[col] if r[col] is not None else -1, reverse=True)
        rows = rows[:args.limit]
    else:
        sql = "SELECT * FROM models m %s ORDER BY m.%s LIMIT ?" % (
            ("WHERE " + " AND ".join(w)) if w else "", SORTS[args.sort or "downloads"])
        rows = db.execute(sql, p + [args.limit]).fetchall()
    if args.out == "ids":
        print("\n".join(r["id"] for r in rows)); return
    if args.out in ("json", "jsonl", "csv"):
        recs = [dict(r) for r in rows]
        if args.out == "json":
            print(json.dumps(recs, indent=1))
        elif args.out == "jsonl":
            for r in recs: print(json.dumps(r))
        elif recs:
            wr = csv.DictWriter(sys.stdout, fieldnames=list(recs[0])); wr.writeheader(); wr.writerows(recs)
        return
    for r in rows:
        print("%-55s %-18s %8s dl %6s likes %7s params  %s %s" % (
            r["id"][:55], (r["pipeline_tag"] or "-")[:18], human(r["downloads"]), human(r["likes"]),
            human(r["params"]), r["license"] or "-",
            ("<- %s:%s" % (r["base_relation"], r["base_model"])) if r["base_model"] else ""))
    print("(%d shown)" % len(rows))


def cmd_show(args):
    db = connect(args.db)
    r = db.execute("SELECT * FROM models WHERE id=?", (args.id,)).fetchone()
    if not r:
        sys.exit("not in the index: " + args.id)
    d = dict(r)
    t = {}
    for k, v in db.execute("SELECT kind,value FROM tags WHERE rid=?", (r["rid"],)):
        t.setdefault(k, []).append(v)
    d["tags"] = t
    d["children"] = db.execute("SELECT count(*) FROM models WHERE base_model=?", (args.id,)).fetchone()[0]
    print(json.dumps(d, indent=1))


def cmd_stats(args):
    db = connect(args.db)
    if not args.by:
        n = db.execute("SELECT count(*) FROM models").fetchone()[0]
        a = db.execute("SELECT count(DISTINCT author) FROM models").fetchone()[0]
        print("%d models, %d authors; last crawl %s" % (n, a, (db.execute(
            "SELECT value FROM meta WHERE key='last_crawl'").fetchone() or ["never"])[0]))
        return
    col = {"task": "pipeline_tag", "library": "library", "license": "license",
           "license_class": "license_class", "author": "author", "base_model": "base_model",
           "relation": "base_relation"}.get(args.by)
    w, p = build_filters(args)
    wh = ("WHERE " + " AND ".join(w)) if w else ""
    if col:
        sql = "SELECT %s k, count(*) n, sum(downloads) d FROM models m %s GROUP BY %s ORDER BY n DESC LIMIT ?" % (col, wh, col)
    else:
        sql = ("SELECT t.value k, count(*) n, sum(m.downloads) d FROM models m JOIN tags t ON t.rid=m.rid "
               "AND t.kind=? %s GROUP BY t.value ORDER BY n DESC LIMIT ?") % (("AND " + " AND ".join(w)) if w else "")
        p = [args.by] + p
    for r in db.execute(sql, p + [args.limit]):
        print("%-45s %9d models %10s recent downloads" % (r["k"] or "(none)", r["n"], human(r["d"])))


# ---------------------------------------------------------------- semantic search

def vec_paths(db):
    return db + ".vec.npy", db + ".vec.rids.npy", db + ".vec.json"


def need_vector_libs():
    try:
        import numpy, model2vec  # noqa
    except ImportError:
        sys.exit("semantic search needs numpy and model2vec: run with `uv run hfmodels.py ...`")


def cmd_embed(args):
    need_vector_libs()
    import numpy as np
    from model2vec import StaticModel
    db = connect(args.db)
    model = StaticModel.from_pretrained(args.model)
    n = db.execute("SELECT max(rid) FROM models").fetchone()[0] or 0
    total = db.execute("SELECT count(*) FROM models").fetchone()[0]
    vec, rid, meta = vec_paths(args.db)
    # write straight to disk so memory stays flat however many models there are
    V = np.lib.format.open_memmap(vec, mode="w+", dtype=np.int8, shape=(total, 256))
    R = np.zeros(total, dtype=np.int64)
    pos, step = 0, 20000
    for lo in range(0, n, step):
        rows = db.execute("SELECT m.rid, m.id, m.pipeline_tag, m.library, m.base_model, "
                          "(SELECT group_concat(value,' ') FROM (SELECT value FROM tags t WHERE t.rid=m.rid "
                          "AND t.kind IN ('arch','dataset','language') LIMIT 12)) AS tg "
                          "FROM models m WHERE m.rid>? AND m.rid<=?", (lo, lo + step)).fetchall()
        if not rows:
            continue
        texts = [("%s %s %s %s %s" % (r["id"].replace("/", " ").replace("-", " ").replace("_", " "),
                                     r["pipeline_tag"] or "", r["library"] or "", r["base_model"] or "",
                                     r["tg"] or ""))[:400] for r in rows]
        e = model.encode(texts)
        e = e / np.maximum(np.linalg.norm(e, axis=1, keepdims=True), 1e-9)
        V[pos:pos + len(rows)] = np.clip(np.round(e[:, :256] * 127), -127, 127).astype(np.int8)
        R[pos:pos + len(rows)] = [r["rid"] for r in rows]
        pos += len(rows)
        if (lo // step) % 10 == 0:
            print("  embedded %d of %d" % (pos, total), flush=True)
    V.flush()
    np.save(rid, R[:pos])
    json.dump({"model": args.model, "dims": 256}, open(meta, "w"))
    print("wrote", vec, pos)


def semantic_rids(args, db, query, where, params):
    need_vector_libs()
    import numpy as np
    from model2vec import StaticModel
    vec, rid, meta = vec_paths(args.db)
    if not os.path.exists(vec):
        sys.exit("no vector index; run `uv run hfmodels.py embed` or `pull` first")
    m = json.load(open(meta))
    M, R = np.load(vec, mmap_mode="r"), np.load(rid)
    q = StaticModel.from_pretrained(m["model"]).encode([query])[0][:256]
    q = (q / max(np.linalg.norm(q), 1e-9)).astype(np.float32)
    allowed = None
    if where:
        allowed = {r[0] for r in db.execute("SELECT rid FROM models m WHERE " + " AND ".join(where), params)}
    scores = np.empty(len(R), dtype=np.float32)
    for lo in range(0, len(R), 200000):
        scores[lo:lo + 200000] = (np.asarray(M[lo:lo + 200000]).astype(np.float32) @ q) / 127.0
    if allowed is not None:
        scores[~np.isin(R, np.fromiter(allowed, dtype=np.int64, count=len(allowed)))] = -9
    n = max(args.limit * 100, 3000)
    top = set(np.argpartition(-scores, n)[:n].tolist())
    # Static-embedding similarity ranks clones of a popular model above the model itself, so also
    # take the best matches among models people actually use, and let ranking sort them out.
    pop = np.fromiter((r[0] for r in db.execute("SELECT rid FROM models WHERE downloads_all >= 10000")),
                      dtype=np.int64)
    pscores = np.where(np.isin(R, pop), scores, -9)
    top |= set(np.argpartition(-pscores, n)[:n].tolist())
    return [(int(R[i]), float(scores[i])) for i in top if scores[i] > -9]


# ---------------------------------------------------------------- pull

def _download(url, dest, token, want_sha):
    """Stream url to dest (via dest.part), checking the SHA-256 the manifest promised."""
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    if token and urllib.parse.urlparse(url).hostname == "huggingface.co":
        req.add_header("Authorization", "Bearer " + token)
    h, done, part = hashlib.sha256(), 0, dest + ".part"
    with urllib.request.urlopen(req, timeout=120) as r, open(part, "wb") as f:
        total = int(r.headers.get("Content-Length") or 0)
        last = time.time()
        for block in iter(lambda: r.read(1 << 20), b""):
            f.write(block)
            h.update(block)
            done += len(block)
            if time.time() - last > 5:
                last = time.time()
                print("  %s: %d of %s MB" % (os.path.basename(dest), done >> 20,
                                             (total >> 20) or "?"), file=sys.stderr)
    if want_sha and h.hexdigest() != want_sha:
        os.remove(part)
        sys.exit("checksum mismatch for %s; nothing was replaced" % url)
    os.replace(part, dest)


def cmd_pull(args):
    """Download a published index instead of crawling: the SQLite file and the vectors."""
    base = (args.source or "https://huggingface.co/datasets/%s/resolve/main/index" % args.repo).rstrip("/")
    token = os.environ.get("HF_TOKEN")
    target = os.path.abspath(args.db)
    folder = os.path.dirname(target)
    os.makedirs(folder, exist_ok=True)
    empty = False
    if os.path.exists(target):  # an index that other commands created but never filled
        try:
            probe = sqlite3.connect(target)
            empty = probe.execute("SELECT count(*) FROM models").fetchone()[0] == 0
            probe.close()
        except sqlite3.Error:
            pass
    if os.path.exists(target) and not (args.force or empty):
        sys.exit("%s already exists. Use --force to replace it, or --db for another path." % target)
    try:
        req = urllib.request.Request(base + "/manifest.json", headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(req, timeout=60) as r:
            manifest = json.loads(r.read())
    except (OSError, ValueError) as e:
        sys.exit("could not read %s/manifest.json (%s)" % (base, e))
    files = manifest["files"]
    need = sum(f.get("unpacked_bytes", f["bytes"]) + f["bytes"] for f in files.values())
    free = shutil.disk_usage(folder).free
    if free < need:
        sys.exit("need about %.1f GB free in %s, have %.1f GB" % (need / 1e9, folder, free / 1e9))
    print("index of %s models, crawled %s" % (manifest.get("models"), manifest.get("crawled")),
          file=sys.stderr)
    for name, f in files.items():
        if not re.fullmatch(r"hfmodels\.db(\.gz|\.vec\.npy|\.vec\.rids\.npy|\.vec\.json)", name):
            continue  # the manifest is remote data: only ever write the file names we expect
        dest = target + name[len("hfmodels.db"):]
        _download(base + "/" + name, dest, token, f.get("sha256"))
        if name.endswith(".gz"):
            print("  unpacking", file=sys.stderr)
            with gzip.open(dest, "rb") as fin, open(target + ".part", "wb") as fout:
                shutil.copyfileobj(fin, fout, 1 << 20)
            os.remove(dest)
            for leftover in (target + "-wal", target + "-shm"):
                if os.path.exists(leftover):
                    os.remove(leftover)
            os.replace(target + ".part", target)
    print("done: %s" % target)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--db", default=DEFAULT_DB)
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("crawl", help="fetch metadata for every model on the Hub (or a slice)")
    c.add_argument("--update", action="store_true")
    c.add_argument("--restart", action="store_true")
    c.add_argument("--search"); c.add_argument("--author")
    c.add_argument("--filter", action="append")
    c.add_argument("--max-pages", type=int)
    c.set_defaults(fn=cmd_crawl)
    s = sub.add_parser("search", help="query the local index")
    add_filters(s)
    s.add_argument("--semantic", action="store_true")
    s.add_argument("--sort", choices=list(SORTS) + ["relevance"], default=None,
                   help="default: downloads, or relevance blended with popularity for --semantic")
    s.add_argument("--limit", type=int, default=25)
    s.add_argument("--out", choices=["table", "json", "jsonl", "csv", "ids"], default="table")
    s.set_defaults(fn=cmd_search)
    em = sub.add_parser("embed", help="build the vector index")
    em.add_argument("--model", default=EMBED_MODEL)
    em.set_defaults(fn=cmd_embed)
    sh = sub.add_parser("show", help="everything known about one model, as JSON")
    sh.add_argument("id"); sh.set_defaults(fn=cmd_show)
    st = sub.add_parser("stats", help="index overview, or counts grouped --by task, library, license, "
                                      "license_class, author, base_model, relation, or any tag kind")
    st.add_argument("--by"); st.add_argument("--limit", type=int, default=30)
    add_filters(st)
    st.set_defaults(fn=cmd_stats)
    pl = sub.add_parser("pull", help="download a published index instead of crawling")
    pl.add_argument("--repo", default=RELEASE_REPO); pl.add_argument("--source")
    pl.add_argument("--force", action="store_true")
    pl.set_defaults(fn=cmd_pull)
    a = p.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
