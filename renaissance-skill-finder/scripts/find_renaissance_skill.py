#!/usr/bin/env python3
"""Query the live Renaissance Labs Skills catalog (skills.renaissancelabs.eu).

Zero third-party dependencies — uses only the Python standard library.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import urllib.error
import urllib.request
from typing import Any

CATALOG_URL = "https://skills.renaissancelabs.eu/skills.json"
DEFAULT_TIMEOUT = 15


def fetch_catalog(url: str = CATALOG_URL, timeout: int = DEFAULT_TIMEOUT) -> dict[str, Any]:
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "renaissance-skill-finder/1.0"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9åäöøæ]+", text.lower())


def score_skill(skill: dict[str, Any], query: str) -> int:
    q_lower = query.strip().lower()
    if not q_lower:
        return 1

    name = str(skill.get("name", "")).lower()
    title = str(skill.get("title", "")).lower()
    category = str(skill.get("category", "")).lower()
    tagline = str(skill.get("tagline", "")).lower()
    description = str(skill.get("description", "")).lower()

    score = 0
    if q_lower == name:
        score += 100
    elif q_lower in name:
        score += 40
    if q_lower in title:
        score += 25
    if q_lower in tagline:
        score += 15
    if q_lower in description:
        score += 10

    tokens = tokenize(q_lower)
    for tok in tokens:
        if tok == name:
            score += 30
        elif tok in name:
            score += 15
        if tok in title:
            score += 10
        if tok in category:
            score += 6
        if tok in tagline:
            score += 6
        if tok in description:
            score += 4

    return score


def format_skill(skill: dict[str, Any], score: int | None = None) -> str:
    header = f"- {skill.get('name')} [{skill.get('category', 'Uncategorized')}]"
    if score is not None:
        header += f" (score={score})"
    lines = [
        header,
        f"  {skill.get('tagline', '').strip()}",
        f"  Docs: {skill.get('url', '')}",
        f"  Install: npx skills add RenaissanceLabs-EU/skills --skill {skill.get('name')} -g -y",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Search or list skills from https://skills.renaissancelabs.eu/skills.json"
    )
    parser.add_argument("-q", "--query", default="", help="Keywords or task description to match")
    parser.add_argument("-c", "--category", default="", help="Filter by category (case-insensitive substring)")
    parser.add_argument("-l", "--list", action="store_true", help="List all skills in the catalog")
    parser.add_argument("-n", "--limit", type=int, default=5, help="Max results for --query (default: 5)")
    parser.add_argument("--json", action="store_true", help="Output matching entries as JSON")
    parser.add_argument("--url", default=CATALOG_URL, help=f"Catalog JSON URL (default: {CATALOG_URL})")
    args = parser.parse_args(argv)

    try:
        catalog = fetch_catalog(args.url)
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
        print(f"ERROR: Could not fetch live catalog from {args.url}: {exc}", file=sys.stderr)
        return 2

    skills: list[dict[str, Any]] = catalog.get("skills", [])
    if args.category:
        cat_q = args.category.lower()
        skills = [s for s in skills if cat_q in str(s.get("category", "")).lower()]

    if args.list or not args.query:
        results = [(None, s) for s in skills]
    else:
        scored = [(score_skill(s, args.query), s) for s in skills]
        scored = [(sc, s) for sc, s in scored if sc > 0]
        scored.sort(key=lambda item: (-item[0], str(item[1].get("name", ""))))
        results = scored[: max(1, args.limit)]

    if args.json:
        payload = {
            "generated": catalog.get("generated"),
            "total_catalog_count": catalog.get("count", len(catalog.get("skills", []))),
            "matched_count": len(results),
            "skills": [
                {**s, **({"match_score": sc} if sc is not None else {})}
                for sc, s in results
            ],
        }
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        return 0

    print(
        f"Renaissance Labs Skills Catalog (generated {catalog.get('generated', 'unknown')}, "
        f"{catalog.get('count', len(catalog.get('skills', [])))} total skills)"
    )
    if not results:
        print("No matching skills found.")
        return 0

    for sc, s in results:
        print(format_skill(s, sc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
