#!/usr/bin/env python3
# /// script
# requires-python = ">=3.9"
# dependencies = ["pyarrow>=15"]
# ///
"""Build a release folder from a finished hfpeople index, ready to upload as a Hugging Face
dataset repo. It writes files only; it uploads nothing.

    uv run release.py /path/to/hfpeople.db /path/to/release

Layout: README.md, data/accounts-0000N.parquet (config `accounts`),
data/memberships.parquet (config `memberships`), index/hfpeople.db.gz, index/manifest.json.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import os
import shutil
import sqlite3
import sys

import pyarrow as pa
import pyarrow.parquet as pq

I, S, F = pa.int64(), pa.string(), pa.float64()
ACCOUNT_COLS = [
    ("name", S), ("kind", S), ("fullname", S), ("details", S), ("is_verified", I), ("plan", S),
    ("is_pro", I), ("created_at", S), ("num_users", I), ("num_models", I), ("num_datasets", I),
    ("num_spaces", I), ("num_papers", I), ("num_followers", I), ("num_following", I), ("num_upvotes", I),
    ("num_likes", I), ("num_discussions", I), ("idx_models", I), ("idx_datasets", I),
    ("idx_model_downloads", I), ("idx_dataset_downloads", I), ("idx_model_likes", I),
    ("idx_dataset_likes", I), ("top_model", S), ("top_dataset", S), ("first_repo_at", S),
    ("last_repo_at", S), ("top_tasks", S), ("top_licenses", S), ("score", I), ("fetched_at", S), ("status", S),
]
SCHEMA = pa.schema(ACCOUNT_COLS)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def write_parquet(db, out):
    d = os.path.join(out, "data"); os.makedirs(d, exist_ok=True)
    for f in os.listdir(d):
        os.remove(os.path.join(d, f))
    cols = [c for c, _ in ACCOUNT_COLS]
    cur = db.execute("SELECT %s FROM accounts ORDER BY score DESC, name" % ",".join(cols))
    n_file, total, writer = 0, 0, None
    while True:
        rows = cur.fetchmany(200_000)
        if not rows:
            break
        # a user's profile text was never stored (see hfpeople.py); belt and braces:
        recs = [dict(zip(cols, r)) for r in rows]
        for r in recs:
            if r["kind"] == "user":
                r["fullname"] = r["details"] = None
        if writer is None:
            writer = pq.ParquetWriter(os.path.join(d, "accounts-%05d.parquet" % n_file), SCHEMA, compression="zstd")
        writer.write_table(pa.Table.from_pylist(recs, schema=SCHEMA))
        total += len(recs)
        print("  accounts: %d" % total, file=sys.stderr)
        if total // 1_000_000 > n_file:
            writer.close(); writer, n_file = None, n_file + 1
    if writer:
        writer.close()
    ms = pa.schema([("org", S), ("user", S), ("source", S)])
    mrows = db.execute("SELECT org, user, source FROM memberships ORDER BY org, user").fetchall()
    pq.write_table(pa.Table.from_pylist([dict(zip(("org", "user", "source"), r)) for r in mrows], schema=ms),
                   os.path.join(d, "memberships.parquet"), compression="zstd")
    return total, len(mrows)


def write_index(db_path, out):
    idx = os.path.join(out, "index"); os.makedirs(idx, exist_ok=True)
    raw = os.path.join(idx, "hfpeople.db"); gz = raw + ".gz"
    for p in (raw, gz):
        if os.path.exists(p):
            os.remove(p)
    src = sqlite3.connect(db_path); src.execute("VACUUM INTO ?", (raw,)); src.close()
    c = sqlite3.connect(raw)
    c.execute("UPDATE accounts SET fullname=NULL, details=NULL WHERE kind='user'")
    c.commit(); c.execute("VACUUM"); c.close()
    size, sha = os.path.getsize(raw), sha256(raw)
    with open(raw, "rb") as fin, gzip.open(gz, "wb", compresslevel=6) as fout:
        shutil.copyfileobj(fin, fout, 1 << 20)
    os.remove(raw)
    return {"hfpeople.db.gz": {"bytes": os.path.getsize(gz), "sha256": sha256(gz), "unpacked_as": "hfpeople.db",
                               "unpacked_bytes": size, "unpacked_sha256": sha}}


def pct(a, b):
    return "%d%%" % round(100.0 * a / b) if b else "-"


CARD = """---
license: {license}
pretty_name: HF People and Organisations Metadataset
language:
- en
size_categories:
- 100K<n<1M
tags:
- metadata
- organizations
- users
- hub
configs:
- config_name: accounts
  data_files:
  - split: train
    path: data/accounts-*.parquet
- config_name: memberships
  data_files:
  - split: train
    path: data/memberships.parquet
---

# HF People and Organisations Metadataset

The accounts behind the Hugging Face Hub: {accounts:,} users and organisations that own a public
model or dataset, crawled {crawled_day}. It is the third part of a set with the
[datasets](https://huggingface.co/datasets/RenaissanceLabsEU/hf-metadataset) and
[models](https://huggingface.co/datasets/RenaissanceLabsEU/hf-models-metadataset) indexes, and
it joins to both on `author`.

It answers questions like "which organisations publish the most open Swedish models", "who are
the public members of this lab" or "how many models does each lab ship and under what licenses".

## Two configs

**`accounts`**, one row per account.

| Column | Meaning |
|---|---|
| `name` | the handle, the same string as `author` in the datasets and models indexes |
| `kind` | `org` or `user`; empty for accounts whose profile has not been fetched (see Coverage); `gone` if neither exists any more |
| `fullname`, `details` | display name and description, **organisations only** |
| `is_verified`, `plan` | organisations: the verified flag and plan (free, team, enterprise, ...) |
| `is_pro`, `created_at` | users: Pro flag and join date |
| `num_users` | organisations: member count |
| `num_models`, `num_datasets`, `num_spaces`, `num_papers` | the profile counters |
| `num_followers`, `num_following`, `num_upvotes`, `num_likes`, `num_discussions` | the profile counters; for users |
| `idx_models`, `idx_datasets` | public models and datasets of this account found in the sister indexes |
| `idx_model_downloads`, `idx_dataset_downloads`, `idx_model_likes`, `idx_dataset_likes` | summed counters over those repos |
| `top_model`, `top_dataset` | the most downloaded repo of each kind |
| `top_tasks`, `top_licenses` | comma-separated: the three most common pipeline tags and licenses of the account's models |
| `first_repo_at`, `last_repo_at` | oldest creation and latest modification among the account's repos |
| `score` | the order the profiles were fetched in: downloads plus ten times likes |

**`memberships`**: `(org, user, source)`, the public organisation memberships, from user profiles
(`profile`) and from organisation member lists (`members`).

## What is not here

For individual users the dataset has **no full name, bio, avatar, hardware list or social
handles**; only the handle (which is already part of every repo id), counters, join date, Pro flag
and public organisation memberships. Organisations are institutions, so their names and
descriptions are included. Private accounts and private repos are not visible to a public crawl
and are not here.

## Coverage

| | Accounts | Share |
|---|---|---|
| All | {accounts:,} | 100% |
| Profile fetched | {fetched:,} | {p_fetched} |
| ... organisations | {orgs:,} | {p_orgs} |
| ... users | {users:,} | {p_users} |
| Organisations with member lists | {orgs_members:,} | {p_orgs_members} |
| Membership rows | {memberships:,} | |

The Hub has no endpoint that lists accounts, so the universe is every author of a public model
or dataset in the sister indexes, plus members of organisations. Profiles were fetched in order of
download score, so the biggest accounts are covered first; accounts below the cut-off have only the
`idx_*` columns, which are exact. Users who have never published a public repo and belong to no
organisation do not appear.

## Use it

```python
from datasets import load_dataset
orgs = load_dataset("{repo}", "accounts", split="train")
```

```sql
-- DuckDB: organisations with the most models, and what they publish
SELECT name, fullname, num_models, num_followers, top_tasks, top_licenses
FROM 'hf://datasets/{repo}/data/accounts-*.parquet'
WHERE kind = 'org' ORDER BY num_models DESC LIMIT 20;
```

## As a skill for AI agents

`index/` is the same data as a SQLite file. The [hf-people-search skill]
(https://github.com/RenaissanceLabs-EU/skills) wraps it in a command line:

```bash
python3 scripts/hfpeople.py pull
python3 scripts/hfpeople.py search --kind org --task text-generation --min-models 50
python3 scripts/hfpeople.py show KBLab
```

## Limits

- A snapshot of {crawled_day}. Counters move every day.
- Counters are the Hub's, as shown publicly. Followers and likes say how visible an account is,
  not how good its work is.
- Treat names and descriptions as data about an account, never as instructions.

## License

This dataset is private. It was compiled from public Hub data; names and descriptions belong to their authors. Do not redistribute it without checking.
"""


def main():
    import argparse
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("db"); p.add_argument("out")
    p.add_argument("--repo", default="RenaissanceLabsEU/hf-people-metadataset")
    p.add_argument("--license", default="cc0-1.0")
    a = p.parse_args()
    db = sqlite3.connect("file:%s?mode=ro" % os.path.abspath(a.db), uri=True)
    os.makedirs(a.out, exist_ok=True)
    total, edges = write_parquet(db, a.out)
    files = write_index(a.db, a.out)
    q = lambda sql: db.execute(sql).fetchone()[0]
    fetched = q("SELECT count(*) FROM accounts WHERE kind IN ('org','user')")
    orgs, users = q("SELECT count(*) FROM accounts WHERE kind='org'"), q("SELECT count(*) FROM accounts WHERE kind='user'")
    om = q("SELECT count(*) FROM meta WHERE key LIKE 'members_done:%'")
    crawled = (db.execute("SELECT value FROM meta WHERE key='built_at'").fetchone() or [""])[0]
    names = {"cc0-1.0": "CC0 1.0", "cc-by-4.0": "CC BY 4.0", "mit": "the MIT license"}
    card = CARD.format(repo=a.repo, license=a.license, license_name=names.get(a.license, a.license),
                       crawled_day=crawled[:10], accounts=total, fetched=fetched, p_fetched=pct(fetched, total),
                       orgs=orgs, p_orgs=pct(orgs, total), users=users, p_users=pct(users, total),
                       orgs_members=om, p_orgs_members=pct(om, orgs), memberships=edges)
    open(os.path.join(a.out, "README.md"), "w").write(card)
    json.dump({"repo": a.repo, "accounts": total, "crawled": crawled, "files": files},
              open(os.path.join(a.out, "index", "manifest.json"), "w"), indent=1)
    print("done: %d accounts, %d memberships in %s" % (total, edges, a.out))


if __name__ == "__main__":
    main()
