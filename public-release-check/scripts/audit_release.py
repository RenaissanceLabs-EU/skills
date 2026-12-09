#!/usr/bin/env python3
"""Zero-dependency pre-publication scientific & OPSEC release auditor.

Scans markdown, LaTeX, HTML, and Python slide/card files for:
  - FAIL: Internal HPC/OPSEC leaks (/proj/, /scratch/, SLURM project IDs, node hostnames)
  - FAIL: Gemma-derived model cards mislabeled as apache-2.0
  - FAIL: Internal venue jargon (NeurIPS-style, NeurIPS paper)
  - WARN: Unqualified superlatives (SOTA, #1, beats all) needing explicit scope verification
  - WARN: Missing Training Data & Licenses section on model cards
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

SCAN_EXTS = {".md", ".tex", ".html", ".htm", ".py", ".txt"}
SKIP_DIRS = {".git", "node_modules", ".venv", "__pycache__", "public", "dist", "build"}

FAIL_RULES = [
    ("OPSEC_ALLOC", re.compile(r"\b(?:berzelius-202\d-\d+|project_\d{6,}|snic20\d{2}-\d+-\d+|naiss20\d{2}-\d+-\d+)\b")),
    ("OPSEC_PATH", re.compile(r"/(?:proj|scratch)/[a-zA-Z0-9_/-]+")),
    ("OPSEC_NODE", re.compile(r"\b(?:node|nid)\d{3,}\b")),
    ("VENUE_LEAK", re.compile(r"\bNeurIPS(?:-style|\s+paper|\s+202\d)?\b", re.I)),
]

WARN_RULES = [
    ("UNQUALIFIED_CLAIM", re.compile(r"\b(SOTA|state-of-the-art|best-in-class|beats all|outperforms all|#1\b|nr\.?\s*1\b)", re.I)),
    ("UNVERIFIED_SPEEDUP", re.compile(r"\b\d+(?:\.\d+)?x\s+faster\b", re.I)),
    ("ARXIV_TIMELINE", re.compile(r"\barXiv\b", re.I)),
]


def iter_files(target: Path) -> list[Path]:
    if target.is_file():
        return [target]
    files: list[Path] = []
    for p in sorted(target.rglob("*")):
        if any(part in SKIP_DIRS for part in p.parts):
            continue
        if p.is_file() and p.suffix.lower() in SCAN_EXTS:
            files.append(p)
    return files


def audit_file(path: Path) -> tuple[list[str], list[str]]:
    fails: list[str] = []
    warns: list[str] = []
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except Exception as exc:
        return [f"{path}: could not read ({exc})"], []

    for lineno, line in enumerate(text.splitlines(), 1):
        for code, pat in FAIL_RULES:
            m = pat.search(line)
            if m:
                fails.append(f"[FAIL:{code}] {path}:{lineno}: matched {m.group(0)!r}")
        for code, pat in WARN_RULES:
            m = pat.search(line)
            if m:
                warns.append(f"[WARN:{code}] {path}:{lineno}: matched {m.group(0)!r} -> verify exact scope & artifact")

    if path.suffix.lower() == ".md" and "base_model:" in text:
        low = text.lower()
        if "training data" not in low and "datasets:" not in low:
            warns.append(f"[WARN:MISSING_PROVENANCE] {path}: model card missing 'Training Data & Licenses' section")
        if "gemma" in low and re.search(r"(?m)^license:\s*apache-2\.0\b", text):
            fails.append(f"[FAIL:LICENSE_MISMATCH] {path}: Gemma-based model card declares license: apache-2.0 (must be gemma)")

    return fails, warns


def main() -> int:
    ap = argparse.ArgumentParser(description="Pre-publication scientific & OPSEC release audit")
    ap.add_argument("paths", nargs="+", help="Files or directories to audit")
    args = ap.parse_args()

    all_fails: list[str] = []
    all_warns: list[str] = []
    scanned = 0
    for raw in args.paths:
        target = Path(raw).resolve()
        if not target.exists():
            all_fails.append(f"[FAIL:MISSING] {raw}: path does not exist")
            continue
        for f in iter_files(target):
            scanned += 1
            f_fails, f_warns = audit_file(f)
            all_fails.extend(f_fails)
            all_warns.extend(f_warns)

    print(f"Scanned {scanned} file(s): {len(all_fails)} FAIL, {len(all_warns)} WARN")
    for item in all_fails:
        print(" ", item)
    for item in all_warns:
        print(" ", item)

    if all_fails:
        print("VERDICT: BLOCKED (resolve all FAIL items before publishing)")
        return 1
    if all_warns:
        print("VERDICT: PASS WITH NOTES (manually verify every WARN item)")
        return 0
    print("VERDICT: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
