#!/usr/bin/env python3
"""Cached, rate-limited Python client for SCB PxWebAPI 2.0 (https://statistikdatabasen.scb.se/api/v2/).

Zero external dependencies (Python stdlib only).
License: CC0 1.0 Universal (Public Domain). Recommended citation: "Källa: SCB".
Rate limit: max 30 calls / 10s per IP, max 150,000 cells per query.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

BASE_URL = "https://statistikdatabasen.scb.se/api/v2"
USER_AGENT = "NAISS-sv-open-data/1.0 (https://huggingface.co/naiss-se)"


def _default_cache_dir() -> Path:
    root = os.environ.get("SV_OPEN_DATA_CACHE")
    if root:
        return Path(root) / "scb"
    return Path.home() / ".cache" / "sv-open-data" / "scb"


def unpack_jsonstat2(dataset: dict[str, Any], table_id: str = "") -> list[dict[str, Any]]:
    """Unpack a JSON-stat 2.0 dataset object into a list of flat Swedish-labeled dicts."""
    dim_ids: list[str] = dataset.get("id", [])
    sizes: list[int] = dataset.get("size", [])
    dimensions: dict[str, Any] = dataset.get("dimension", {})
    values = dataset.get("value", [])
    status_map = dataset.get("status", {})
    table_label = dataset.get("label", table_id)
    updated = dataset.get("updated", "")

    if not dim_ids or not sizes:
        return []

    # Build ordered (code, label) lists per dimension
    dim_entries: list[list[tuple[str, str]]] = []
    dim_labels: list[str] = []
    for d_id in dim_ids:
        d_obj = dimensions[d_id]
        dim_labels.append(d_obj.get("label", d_id))
        cat = d_obj.get("category", {})
        idx = cat.get("index", {})
        lbl = cat.get("label", {})
        if isinstance(idx, dict):
            ordered_codes = [c for c, _ in sorted(idx.items(), key=lambda kv: kv[1])]
        elif isinstance(idx, list):
            ordered_codes = list(idx)
        else:
            ordered_codes = list(lbl.keys())
        dim_entries.append([(c, lbl.get(c, c)) for c in ordered_codes])

    # Handle dict-encoded sparse values as well as dense list values
    is_dict_vals = isinstance(values, dict)
    rows: list[dict[str, Any]] = []
    for flat_idx, combo in enumerate(itertools.product(*dim_entries)):
        val = values.get(str(flat_idx)) if is_dict_vals else (
            values[flat_idx] if flat_idx < len(values) else None
        )
        row: dict[str, Any] = {
            "source": "Källa: SCB (CC0)",
            "table_id": table_id,
            "table_label": table_label,
            "updated": updated,
        }
        for d_id, (code, label) in zip(dim_ids, combo):
            row[f"{d_id}_code"] = code
            row[d_id] = label
        row["value"] = val
        if isinstance(status_map, dict) and str(flat_idx) in status_map:
            row["status"] = status_map[str(flat_idx)]
        rows.append(row)
    return rows


class SCBClient:
    """Minimal, cached client for SCB PxWebAPI 2.0."""

    def __init__(
        self,
        cache_dir: Path | None = None,
        min_interval: float = 0.4,  # 2.5 req/s (safely below 30 calls / 10s)
        timeout: int = 30,
        use_cache: bool = True,
    ) -> None:
        self.cache_dir = cache_dir or _default_cache_dir()
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.min_interval = min_interval
        self.timeout = timeout
        self.use_cache = use_cache
        self._last_req = 0.0

    def _cache_path(self, key_str: str) -> Path:
        key = hashlib.sha256(key_str.encode("utf-8")).hexdigest()[:24]
        return self.cache_dir / f"{key}.json"

    def _request_json(
        self, url: str, method: str = "GET", body: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        cache_key = f"{method}:{url}:{json.dumps(body, sort_keys=True) if body else ''}"
        cpath = self._cache_path(cache_key)
        if self.use_cache and cpath.exists():
            return json.loads(cpath.read_text(encoding="utf-8"))

        data_bytes = json.dumps(body).encode("utf-8") if body is not None else None
        headers = {"User-Agent": USER_AGENT, "Accept": "application/json"}
        if data_bytes is not None:
            headers["Content-Type"] = "application/json"

        for attempt in range(4):
            wait = self.min_interval - (time.monotonic() - self._last_req)
            if wait > 0:
                time.sleep(wait)
            self._last_req = time.monotonic()
            req = urllib.request.Request(url, data=data_bytes, headers=headers, method=method)
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    payload = json.loads(resp.read().decode("utf-8"))
                if self.use_cache:
                    cpath.write_text(
                        json.dumps(payload, ensure_ascii=False), encoding="utf-8"
                    )
                return payload
            except urllib.error.HTTPError as exc:
                if exc.code in (403, 429, 500, 502, 503, 504) and attempt < 3:
                    # SCB returns 403 on rate-limit bursts; back off cleanly
                    time.sleep(2.5 * (2**attempt))
                    continue
                err_body = exc.read().decode("utf-8", errors="replace")[:400]
                raise RuntimeError(f"SCB HTTP {exc.code} for {url}: {err_body}") from exc
            except urllib.error.URLError:
                if attempt < 3:
                    time.sleep(2.0 * (2**attempt))
                    continue
                raise
        raise RuntimeError(f"Failed SCB request: {url}")

    def search_tables(
        self, query: str, lang: str = "sv", limit: int = 15
    ) -> list[dict[str, Any]]:
        """Search SCB statistical tables by Swedish or English query."""
        qs = urllib.parse.urlencode(
            {"query": query, "lang": lang, "pageSize": min(limit, 100)}
        )
        res = self._request_json(f"{BASE_URL}/tables?{qs}")
        return res.get("tables", [])[:limit]

    def get_metadata(self, table_id: str, lang: str = "sv") -> dict[str, Any]:
        """Fetch JSON-stat 2.0 metadata for an SCB table (e.g., TAB638)."""
        qs = urllib.parse.urlencode({"lang": lang})
        return self._request_json(
            f"{BASE_URL}/tables/{urllib.parse.quote(table_id)}/metadata?{qs}"
        )

    def summarize_metadata(self, table_id: str, lang: str = "sv") -> dict[str, Any]:
        """Return compact dimension codes and sample Swedish labels for a table."""
        meta = self.get_metadata(table_id, lang=lang)
        dims = {}
        for d_id in meta.get("id", []):
            d_obj = meta["dimension"][d_id]
            cat = d_obj.get("category", {})
            lbl = cat.get("label", {})
            codes = list(lbl.keys())
            dims[d_id] = {
                "label": d_obj.get("label", d_id),
                "n_values": len(codes),
                "sample": [(c, lbl[c]) for c in codes[:8]],
                "tail": [(c, lbl[c]) for c in codes[-4:]] if len(codes) > 8 else [],
            }
        return {
            "table_id": table_id,
            "label": meta.get("label", ""),
            "updated": meta.get("updated", ""),
            "source": meta.get("source", "SCB"),
            "dimensions": dims,
        }

    def fetch_table(
        self,
        table_id: str,
        selection: dict[str, list[str]],
        lang: str = "sv",
        include_missing: bool = False,
    ) -> list[dict[str, Any]]:
        """Fetch SCB table data as unpacked Swedish-labeled records.

        Args:
            table_id: SCB table ID, e.g. "TAB638".
            selection: Mapping of dimension ID -> list of value codes, e.g.
                {"Region": ["0180", "1480"], "Tid": ["2023", "2024"]}.
                Any single-value dimension (such as ContentsCode) is auto-filled.
        """
        meta = self.get_metadata(table_id, lang=lang)
        full_sel: list[dict[str, Any]] = []
        est_cells = 1
        for d_id in meta.get("id", []):
            d_obj = meta["dimension"][d_id]
            all_codes = list(d_obj.get("category", {}).get("label", {}).keys())
            if d_id in selection:
                codes = selection[d_id]
            elif len(all_codes) == 1:
                codes = all_codes
            else:
                raise ValueError(
                    f"Missing selection for multi-value dimension '{d_id}' "
                    f"({len(all_codes)} values, sample={all_codes[:5]}). "
                    f"Run `scb_client.py meta {table_id}` to inspect codes."
                )
            est_cells *= max(len(codes), 1)
            full_sel.append({"variableCode": d_id, "valueCodes": codes})

        if est_cells > 150_000:
            raise ValueError(
                f"Query would request {est_cells:,} cells (SCB limit is 150,000). "
                "Narrow your selection."
            )

        qs = urllib.parse.urlencode({"lang": lang, "outputFormat": "json-stat2"})
        url = f"{BASE_URL}/tables/{urllib.parse.quote(table_id)}/data?{qs}"
        payload = {"selection": full_sel}
        dataset = self._request_json(url, method="POST", body=payload)
        rows = unpack_jsonstat2(dataset, table_id=table_id)
        if not include_missing:
            rows = [r for r in rows if r.get("value") is not None]
        return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="SCB PxWebAPI 2.0 CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_search = sub.add_parser("search", help="Search SCB tables")
    p_search.add_argument("query", help="Search query")
    p_search.add_argument("--lang", default="sv", choices=["sv", "en"])
    p_search.add_argument("--limit", type=int, default=15)

    p_meta = sub.add_parser("meta", help="Inspect table dimensions & value codes")
    p_meta.add_argument("table_id", help="SCB table ID (e.g. TAB638)")
    p_meta.add_argument("--lang", default="sv", choices=["sv", "en"])

    p_fetch = sub.add_parser("fetch", help="Fetch table data via JSON selection")
    p_fetch.add_argument("table_id", help="SCB table ID (e.g. TAB638)")
    p_fetch.add_argument(
        "--select",
        required=True,
        help='JSON dict of dim->codes, e.g. \'{"Region":["0180"],"Tid":["2024"]}\'',
    )
    p_fetch.add_argument("--lang", default="sv", choices=["sv", "en"])
    p_fetch.add_argument("--include-missing", action="store_true")

    args = parser.parse_args()
    client = SCBClient()

    if args.cmd == "search":
        for t in client.search_tables(args.query, lang=args.lang, limit=args.limit):
            print(
                f"{t['id']}\t[{t.get('firstPeriod','')}–{t.get('lastPeriod','')}]\t{t['label']}"
            )
    elif args.cmd == "meta":
        summary = client.summarize_metadata(args.table_id, lang=args.lang)
        json.dump(summary, sys.stdout, ensure_ascii=False, indent=2)
        print()
    elif args.cmd == "fetch":
        sel = json.loads(args.select)
        rows = client.fetch_table(
            args.table_id, sel, lang=args.lang, include_missing=args.include_missing
        )
        json.dump(rows, sys.stdout, ensure_ascii=False, indent=2)
        print()


if __name__ == "__main__":
    main()
