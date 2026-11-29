#!/usr/bin/env python3
"""hfpeople - a local index of Hugging Face organisations and contributors.

The Hub has no "list all accounts" endpoint, so the universe of accounts is every author
that owns a public model or dataset in the sister indexes (hfmodels.db, hfmeta.db), plus the
members of the organisations. For each account it stores what the repo indexes say (counts,
downloads, top repos) and, where it has been fetched, the public profile counters from
/api/users/<name>/overview or /api/organizations/<name>/overview.

Privacy default: for individual users it stores NO full name, bio, avatar or hardware list;
only the handle, counters, join date, Pro flag and public organisation memberships. Full
names and descriptions are stored for organisations only.

Standard library only.

    python3 hfpeople.py build --models hfmodels.db --datasets hfmeta.db   # universe + aggregates
    python3 hfpeople.py crawl --max 50000        # profile counters, most-downloaded first; resumable
    python3 hfpeople.py members --max 5000       # members of organisations
    python3 hfpeople.py search --kind org --min-models 100
"""
from __future__ import annotations

import argparse
import csv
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

API = "https://huggingface.co/api"
USER_AGENT = "hfpeople/0.1"
RELEASE_REPO = os.environ.get("HFPEOPLE_REPO", "RenaissanceLabsEU/hf-people-metadataset")


def default_db():
    if os.environ.get("HFPEOPLE_DB"):
        return os.environ["HFPEOPLE_DB"]
    here = os.path.dirname(os.path.realpath(__file__))
    for _ in range(4):
        for cand in (os.path.join(here, "hfpeople.db"), os.path.join(here, "hfpeople", "hfpeople.db")):
            if os.path.exists(cand):
                return cand
        here = os.path.dirname(here)
    return os.path.join(os.path.expanduser("~"), ".cache", "hfpeople", "hfpeople.db")


DEFAULT_DB = default_db()

SCHEMA = """
CREATE TABLE IF NOT EXISTS accounts (
  name TEXT PRIMARY KEY,
  kind TEXT,                    -- user | org | NULL (not fetched yet) ; 'gone' if neither exists
  fullname TEXT, details TEXT,  -- organisations only
  is_verified INTEGER, plan TEXT,           -- organisations
  is_pro INTEGER, created_at TEXT,          -- users
  num_users INTEGER,                        -- organisations: member count
  num_models INTEGER, num_datasets INTEGER, num_spaces INTEGER, num_papers INTEGER,
  num_followers INTEGER, num_following INTEGER, num_upvotes INTEGER, num_likes INTEGER,
  num_discussions INTEGER,
  -- from the repo indexes
  idx_models INTEGER, idx_datasets INTEGER,
  idx_model_downloads INTEGER, idx_dataset_downloads INTEGER,
  idx_model_likes INTEGER, idx_dataset_likes INTEGER,
  top_model TEXT, top_dataset TEXT,
  first_repo_at TEXT, last_repo_at TEXT,
  top_tasks TEXT, top_licenses TEXT,
  score INTEGER,                -- priority: downloads across models and datasets
  fetched_at TEXT, status TEXT
);
CREATE INDEX IF NOT EXISTS a_kind ON accounts(kind);
CREATE INDEX IF NOT EXISTS a_score ON accounts(score);
CREATE INDEX IF NOT EXISTS a_status ON accounts(status, score);

CREATE TABLE IF NOT EXISTS memberships (
  org TEXT NOT NULL, user TEXT NOT NULL, source TEXT,
  PRIMARY KEY (org, user)
) WITHOUT ROWID;
CREATE INDEX IF NOT EXISTS ms_user ON memberships(user);

CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT);
"""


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


def get_token():
    tok = os.environ.get("HF_TOKEN")
    if tok:
        return tok
    p = os.path.join(os.path.expanduser("~"), ".cache", "huggingface", "token")
    if os.environ.get("HFPEOPLE_USE_CACHED_TOKEN") and os.path.exists(p):
        return open(p).read().strip()
    return None


def http_get(url, token=None, retries=6):
    for attempt in range(retries):
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        if token:
            req.add_header("Authorization", "Bearer " + token)
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                body, status, headers = r.read(), r.status, r.headers
        except urllib.error.HTTPError as e:
            body, status, headers = e.read(), e.code, e.headers
        except OSError as e:
            wait = 2 ** attempt * 2
            print("  network error (%s), retrying in %ds" % (e, wait), file=sys.stderr)
            time.sleep(wait)
            continue
        m = re.search(r"t=(\d+)", headers.get("ratelimit") or "")
        if status in (429, 500, 502, 503, 504):
            if attempt == retries - 1:
                return status, None, headers
            wait = int(m.group(1)) if m else int(headers.get("Retry-After") or 0) or 2 ** attempt * 5
            print("  HTTP %d, waiting %ds" % (status, wait), file=sys.stderr)
            time.sleep(min(wait, 330) + 1)
            continue
        m2 = re.search(r"r=(\d+);t=(\d+)", headers.get("ratelimit") or "")
        if m2 and int(m2.group(1)) <= 2:
            print("  rate limit window used up, waiting %ss" % m2.group(2), file=sys.stderr)
            time.sleep(int(m2.group(2)) + 1)
        try:
            data = json.loads(body) if body else None
        except ValueError:
            data = None
        return status, data, headers
    return 0, None, {}


def next_link(headers):
    m = re.search(r'<([^>]+)>;\s*rel="next"', headers.get("Link") or "")
    return m.group(1) if m else None


# ---------------------------------------------------------------- build

def cmd_build(args):
    """Create or refresh the account universe and the per-account aggregates from the repo indexes."""
    db = connect(args.db)
    db.execute("UPDATE accounts SET idx_models=NULL, idx_datasets=NULL, idx_model_downloads=NULL, "
               "idx_dataset_downloads=NULL, idx_model_likes=NULL, idx_dataset_likes=NULL, top_model=NULL, "
               "top_dataset=NULL, first_repo_at=NULL, last_repo_at=NULL, top_tasks=NULL, top_licenses=NULL")
    db.commit()
    for table, path in (("models", args.models), ("datasets", args.datasets)):
        if not path:
            continue
        if not os.path.exists(path):
            sys.exit("not found: " + path)
        db.execute("ATTACH DATABASE ? AS src", (os.path.abspath(path),))
        print("aggregating", table, "...", flush=True)
        t0 = time.time()
        pre = "idx_model" if table == "models" else "idx_dataset"
        top = "top_model" if table == "models" else "top_dataset"

        def step(msg, sql):
            db.execute(sql)
            print("  %s %.0fs" % (msg, time.time() - t0), flush=True)

        db.execute("DROP TABLE IF EXISTS temp.agg")
        db.execute("CREATE TEMP TABLE agg (author TEXT PRIMARY KEY, n INT, d INT, l INT, fc TEXT, lm TEXT) WITHOUT ROWID")
        step("totals", """INSERT INTO agg SELECT author, count(*), coalesce(sum(downloads),0), coalesce(sum(likes),0),
              min(created_at), max(last_modified) FROM src.%s WHERE author IS NOT NULL AND author != ''
              GROUP BY author""" % table)
        step("accounts", "INSERT OR IGNORE INTO accounts(name) SELECT author FROM temp.agg")
        step("update", """UPDATE accounts SET %ss=agg.n, %s_downloads=agg.d, %s_likes=agg.l,
              first_repo_at=CASE WHEN accounts.first_repo_at IS NULL OR agg.fc<accounts.first_repo_at
                                 THEN agg.fc ELSE accounts.first_repo_at END,
              last_repo_at=CASE WHEN accounts.last_repo_at IS NULL OR agg.lm>accounts.last_repo_at
                                THEN agg.lm ELSE accounts.last_repo_at END
              FROM temp.agg WHERE accounts.name=agg.author""" % (pre, pre, pre))
        db.execute("DROP TABLE IF EXISTS temp.topr")
        db.execute("CREATE TEMP TABLE topr (author TEXT PRIMARY KEY, id TEXT) WITHOUT ROWID")
        # most-downloaded repo per author, in one pass with a bare-column max()
        step("top repo", """INSERT INTO topr SELECT author, id FROM (SELECT author, id, max(coalesce(downloads,0))
              FROM src.%s WHERE author IS NOT NULL AND author != '' GROUP BY author)""" % table)
        step("update top", "UPDATE accounts SET %s=topr.id FROM temp.topr WHERE accounts.name=topr.author" % top)
        if table == "models":
            for col, field in (("top_tasks", "pipeline_tag"), ("top_licenses", "license")):
                db.execute("DROP TABLE IF EXISTS temp.tk")
                db.execute("CREATE TEMP TABLE tk (author TEXT PRIMARY KEY, v TEXT) WITHOUT ROWID")
                step(col, """INSERT INTO tk SELECT author, group_concat(k, ',') FROM (
                      SELECT author, k, n, row_number() OVER (PARTITION BY author ORDER BY n DESC) rn FROM (
                        SELECT author, %s k, count(*) n FROM src.models
                        WHERE %s IS NOT NULL AND author IS NOT NULL AND author != '' GROUP BY author, %s))
                      WHERE rn<=3 GROUP BY author""" % (field, field, field))
                step("update " + col, "UPDATE accounts SET %s=tk.v FROM temp.tk WHERE accounts.name=tk.author" % col)
        db.commit()
        db.execute("DETACH DATABASE src")
    db.execute("""UPDATE accounts SET score = coalesce(idx_model_downloads,0) + coalesce(idx_dataset_downloads,0)
                  + 10*coalesce(idx_model_likes,0) + 10*coalesce(idx_dataset_likes,0)""")
    db.execute("INSERT OR REPLACE INTO meta VALUES ('built_at', ?)", (now(),))
    db.commit()
    n = db.execute("SELECT count(*) FROM accounts").fetchone()[0]
    print("%d accounts in %s" % (n, args.db))


# ---------------------------------------------------------------- crawl

def store_overview(db, name, kind, d, stamp):
    g = lambda k: d.get(k)
    if kind == "org":
        db.execute("""UPDATE accounts SET kind='org', status='ok', fullname=?, details=?, is_verified=?, plan=?,
              num_users=?, num_models=?, num_datasets=?, num_spaces=?, num_papers=?, num_followers=?,
              fetched_at=? WHERE name=?""",
                   (g("fullname"), g("details"), 1 if g("isVerified") else 0, g("plan"), g("numUsers"),
                    g("numModels"), g("numDatasets"), g("numSpaces"), g("numPapers"), g("numFollowers"),
                    stamp, name))
    else:
        db.execute("""UPDATE accounts SET kind='user', status='ok', is_pro=?, created_at=?, num_models=?,
              num_datasets=?, num_spaces=?, num_papers=?, num_followers=?, num_following=?, num_upvotes=?,
              num_likes=?, num_discussions=?, fetched_at=? WHERE name=?""",
                   (1 if g("isPro") else 0, g("createdAt"), g("numModels"), g("numDatasets"), g("numSpaces"),
                    g("numPapers"), g("numFollowers"), g("numFollowing"), g("numUpvotes"), g("numLikes"),
                    g("numDiscussions"), stamp, name))
        for o in d.get("orgs") or []:
            if o.get("name"):
                db.execute("INSERT OR IGNORE INTO accounts(name) VALUES (?)", (o["name"],))
                db.execute("INSERT OR REPLACE INTO memberships VALUES (?,?,?)", (o["name"], name, "profile"))


def fetch_account(name, token, org_first):
    order = ("organizations", "users") if org_first else ("users", "organizations")
    q = urllib.request.quote(name, safe="")
    for i, kind in enumerate(order):
        status, data, _ = http_get("%s/%s/%s/overview" % (API, kind, q), token)
        if status == 200 and isinstance(data, dict):
            return ("org" if kind == "organizations" else "user"), data
        if status not in (404, 400):
            return "retry", status
    return "gone", None


def cmd_crawl(args):
    db = connect(args.db)
    token = get_token()
    where = "status IS NULL" if not args.refresh else "1=1"
    if args.min_score is not None:
        where += " AND score >= %d" % args.min_score
    limit = args.max
    rows = db.execute("SELECT name, score FROM accounts WHERE %s ORDER BY score DESC, name LIMIT ?" % where,
                      (limit,)).fetchall()
    # Heavy hitters are more often organisations; try that endpoint first for them.
    top_cut = db.execute("SELECT score FROM accounts ORDER BY score DESC LIMIT 1 OFFSET 20000").fetchone()
    top_cut = top_cut[0] if top_cut else 0
    print("%d accounts to fetch" % len(rows), flush=True)
    stamp, t0, done, ok = now(), time.time(), 0, 0
    for r in rows:
        kind, data = fetch_account(r["name"], token, (r["score"] or 0) >= top_cut and top_cut > 0)
        with db:
            if kind in ("user", "org"):
                store_overview(db, r["name"], kind, data, stamp); ok += 1
            elif kind == "gone":
                db.execute("UPDATE accounts SET status='gone', fetched_at=? WHERE name=?", (stamp, r["name"]))
            # on 'retry' leave it for a later run
        done += 1
        if done % 500 == 0:
            print("  %d fetched (%d found)  %.0fs  at score %s" % (done, ok, time.time() - t0, r["score"]),
                  flush=True)
    with db:
        db.execute("INSERT OR REPLACE INTO meta VALUES ('last_crawl', ?)", (stamp,))
    print("done: %d fetched, %d found" % (done, ok))


def cmd_members(args):
    """Members of organisations: who contributes under each org."""
    db = connect(args.db)
    token = get_token()
    q = ("SELECT name FROM accounts WHERE kind='org' AND coalesce(num_users,0)>0 "
         "AND name NOT IN (SELECT value FROM meta WHERE key LIKE 'members_done:%%' ) "
         "ORDER BY coalesce(num_users,0) DESC LIMIT ?")
    done_orgs = {k[len("members_done:"):] for (k,) in db.execute(
        "SELECT key FROM meta WHERE key LIKE 'members_done:%'")}
    orgs = [r[0] for r in db.execute("SELECT name FROM accounts WHERE kind='org' AND coalesce(num_users,0)>0 "
                                      "ORDER BY coalesce(num_users,0) DESC")]
    orgs = [o for o in orgs if o not in done_orgs][:args.max]
    print("%d organisations" % len(orgs), flush=True)
    t0, edges = time.time(), 0
    for i, org in enumerate(orgs, 1):
        url = "%s/organizations/%s/members?limit=500" % (API, urllib.request.quote(org, safe=""))
        complete = True
        while url:
            status, data, headers = http_get(url, token)
            if status != 200 or not isinstance(data, list):
                complete = False
                break
            with db:
                for m in data:
                    u = m.get("user")
                    if u and m.get("type", "user") == "user":
                        db.execute("INSERT OR IGNORE INTO accounts(name) VALUES (?)", (u,))
                        db.execute("INSERT OR IGNORE INTO memberships VALUES (?,?,?)", (org, u, "members"))
                        edges += 1
            url = next_link(headers) if data else None
        if complete:
            with db:
                db.execute("INSERT OR REPLACE INTO meta VALUES (?,?)", ("members_done:" + org, now()))
        if i % 200 == 0:
            print("  %d orgs, %d edges, %.0fs" % (i, edges, time.time() - t0), flush=True)
    print("done: %d orgs, %d member edges" % (len(orgs), edges))


# ---------------------------------------------------------------- query

SORTS = {"score": "score DESC", "followers": "num_followers DESC", "models": "coalesce(num_models, idx_models) DESC",
         "datasets": "coalesce(num_datasets, idx_datasets) DESC", "downloads": "idx_model_downloads DESC",
         "members": "num_users DESC", "likes": "num_likes DESC", "created": "created_at DESC"}


def add_filters(p):
    g = p.add_argument_group("filters")
    g.add_argument("text", nargs="*", help="substring of the handle, or of an organisation's name/description")
    g.add_argument("--kind", choices=["user", "org", "unknown"])
    g.add_argument("--min-models", type=int)
    g.add_argument("--min-datasets", type=int)
    g.add_argument("--min-followers", type=int)
    g.add_argument("--min-downloads", type=int, help="downloads across the author's models")
    g.add_argument("--task", help="among the author's top three pipeline tags")
    g.add_argument("--license", help="among the author's top three licenses")
    g.add_argument("--member-of", help="users who are public members of this organisation")
    g.add_argument("--pro", action="store_true")
    g.add_argument("--verified", action="store_true")
    g.add_argument("--active-since", metavar="YYYY-MM-DD", help="published a repo since")


def build_filters(a):
    w, p = [], []
    for t in a.text:
        w.append("(name LIKE ? OR lower(coalesce(fullname,'')) LIKE ? OR lower(coalesce(details,'')) LIKE ?)")
        p += ["%" + t + "%", "%" + t.lower() + "%", "%" + t.lower() + "%"]
    if a.kind == "unknown":
        w.append("kind IS NULL")
    elif a.kind:
        w.append("kind = ?"); p.append(a.kind)
    if a.min_models is not None:
        w.append("coalesce(num_models, idx_models, 0) >= ?"); p.append(a.min_models)
    if a.min_datasets is not None:
        w.append("coalesce(num_datasets, idx_datasets, 0) >= ?"); p.append(a.min_datasets)
    if a.min_followers is not None:
        w.append("num_followers >= ?"); p.append(a.min_followers)
    if a.min_downloads is not None:
        w.append("idx_model_downloads >= ?"); p.append(a.min_downloads)
    if a.task:
        w.append("(',' || coalesce(top_tasks,'') || ',') LIKE ?"); p.append("%," + a.task + ",%")
    if a.license:
        w.append("(',' || coalesce(top_licenses,'') || ',') LIKE ?"); p.append("%," + a.license + ",%")
    if a.member_of:
        w.append("name IN (SELECT user FROM memberships WHERE org=?)"); p.append(a.member_of)
    if a.pro:
        w.append("is_pro = 1")
    if a.verified:
        w.append("is_verified = 1")
    if a.active_since:
        w.append("last_repo_at >= ?"); p.append(a.active_since)
    return w, p


def human(n):
    if n is None:
        return "-"
    for u, d in (("B", 1e9), ("M", 1e6), ("K", 1e3)):
        if n >= d:
            return "%.1f%s" % (n / d, u)
    return str(n)


def cmd_search(args):
    db = connect(args.db)
    w, p = build_filters(args)
    sql = "SELECT * FROM accounts %s ORDER BY %s LIMIT ?" % (("WHERE " + " AND ".join(w)) if w else "",
                                                           SORTS[args.sort])
    rows = db.execute(sql, p + [args.limit]).fetchall()
    if args.out == "ids":
        print("\n".join(r["name"] for r in rows)); return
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
        print("%-28s %-5s %6s models %6s datasets %8s followers %9s dl  %s" % (
            r["name"][:28], r["kind"] or "?", human(r["num_models"] if r["num_models"] is not None else r["idx_models"]),
            human(r["num_datasets"] if r["num_datasets"] is not None else r["idx_datasets"]),
            human(r["num_followers"]), human(r["idx_model_downloads"]),
            (r["fullname"] or "")[:40]))
    print("(%d shown)" % len(rows))


def cmd_show(args):
    db = connect(args.db)
    r = db.execute("SELECT * FROM accounts WHERE name=?", (args.name,)).fetchone()
    if not r:
        sys.exit("not in the index: " + args.name)
    d = dict(r)
    d["orgs"] = [x[0] for x in db.execute("SELECT org FROM memberships WHERE user=? ORDER BY org", (args.name,))]
    d["members"] = [x[0] for x in db.execute("SELECT user FROM memberships WHERE org=? ORDER BY user LIMIT 100",
                                              (args.name,))]
    print(json.dumps(d, indent=1))


def cmd_stats(args):
    db = connect(args.db)
    q = lambda s, *a: db.execute(s, a).fetchone()[0]
    print("accounts: %d  (orgs %d, users %d, not fetched %d, gone %d)" % (
        q("SELECT count(*) FROM accounts"), q("SELECT count(*) FROM accounts WHERE kind='org'"),
        q("SELECT count(*) FROM accounts WHERE kind='user'"), q("SELECT count(*) FROM accounts WHERE status IS NULL"),
        q("SELECT count(*) FROM accounts WHERE status='gone'")))
    print("membership edges: %d across %d orgs" % (q("SELECT count(*) FROM memberships"),
                                                   q("SELECT count(DISTINCT org) FROM memberships")))
    print("built %s, last crawl %s" % ((db.execute("SELECT value FROM meta WHERE key='built_at'").fetchone() or ["-"])[0],
                                       (db.execute("SELECT value FROM meta WHERE key='last_crawl'").fetchone() or ["-"])[0]))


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
            empty = probe.execute("SELECT count(*) FROM accounts").fetchone()[0] == 0
            probe.close()
        except sqlite3.Error:
            pass
    if os.path.exists(target) and not (args.force or empty):
        sys.exit("%s already exists. Use --force to replace it, or --db for another path." % target)
    try:
        req = urllib.request.Request(base + "/manifest.json", headers={"User-Agent": USER_AGENT})
        if token:
            req.add_header("Authorization", "Bearer " + token)
        with urllib.request.urlopen(req, timeout=60) as r:
            manifest = json.loads(r.read())
    except (OSError, ValueError) as e:
        sys.exit("could not read %s/manifest.json (%s)" % (base, e))
    files = manifest["files"]
    need = sum(f.get("unpacked_bytes", f["bytes"]) + f["bytes"] for f in files.values())
    free = shutil.disk_usage(folder).free
    if free < need:
        sys.exit("need about %.1f GB free in %s, have %.1f GB" % (need / 1e9, folder, free / 1e9))
    print("index of %s accounts, crawled %s" % (manifest.get("accounts"), manifest.get("crawled")),
          file=sys.stderr)
    for name, f in files.items():
        if not re.fullmatch(r"hfpeople\.db(\.gz|\.vec\.npy|\.vec\.rids\.npy|\.vec\.json)", name):
            continue  # the manifest is remote data: only ever write the file names we expect
        dest = target + name[len("hfpeople.db"):]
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
    b = sub.add_parser("build", help="create the account universe + aggregates from the repo indexes")
    b.add_argument("--models"); b.add_argument("--datasets")
    b.set_defaults(fn=cmd_build)
    c = sub.add_parser("crawl", help="fetch public profile counters, highest download score first")
    c.add_argument("--max", type=int, default=10000)
    c.add_argument("--min-score", type=int)
    c.add_argument("--refresh", action="store_true", help="also refetch accounts already fetched")
    c.set_defaults(fn=cmd_crawl)
    m = sub.add_parser("members", help="fetch the member lists of organisations")
    m.add_argument("--max", type=int, default=1000)
    m.set_defaults(fn=cmd_members)
    s = sub.add_parser("search", help="query the local index")
    add_filters(s)
    s.add_argument("--sort", choices=list(SORTS), default="score")
    s.add_argument("--limit", type=int, default=25)
    s.add_argument("--out", choices=["table", "json", "jsonl", "csv", "ids"], default="table")
    s.set_defaults(fn=cmd_search)
    sh = sub.add_parser("show", help="everything known about one account, as JSON")
    sh.add_argument("name"); sh.set_defaults(fn=cmd_show)
    st = sub.add_parser("stats", help="index overview"); st.set_defaults(fn=cmd_stats)
    pl = sub.add_parser("pull", help="download a published index instead of crawling")
    pl.add_argument("--repo", default=RELEASE_REPO); pl.add_argument("--source")
    pl.add_argument("--force", action="store_true")
    pl.set_defaults(fn=cmd_pull)
    a = p.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
