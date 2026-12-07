#!/usr/bin/env python3
"""Cached, rate-limited Python client for Kolada API v3 (https://api.kolada.se/v3/).

Zero external dependencies (Python stdlib only).
License note: Kolada data is free for commercial and non-commercial use.
Unmodified data must cite "Källa: Kolada".
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

BASE_URL = "https://api.kolada.se/v3"
USER_AGENT = "NAISS-sv-open-data/1.0 (https://huggingface.co/naiss-se)"


def _default_cache_dir() -> Path:
    root = os.environ.get("SV_OPEN_DATA_CACHE")
    if root:
        return Path(root) / "kolada"
    return Path.home() / ".cache" / "sv-open-data" / "kolada"


class KoladaClient:
    """Minimal, cached client for Kolada API v3."""

    def __init__(
        self,
        cache_dir: Path | None = None,
        min_interval: float = 0.15,
        timeout: int = 30,
        use_cache: bool = True,
    ) -> None:
        self.cache_dir = cache_dir or _default_cache_dir()
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.min_interval = min_interval
        self.timeout = timeout
        self.use_cache = use_cache
        self._last_req = 0.0
        self._muni_map: dict[str, dict[str, Any]] | None = None

    def _cache_path(self, url: str) -> Path:
        key = hashlib.sha256(url.encode("utf-8")).hexdigest()[:24]
        return self.cache_dir / f"{key}.json"

    def _get_json(self, url: str) -> dict[str, Any]:
        cpath = self._cache_path(url)
        if self.use_cache and cpath.exists():
            return json.loads(cpath.read_text(encoding="utf-8"))

        for attempt in range(4):
            wait = self.min_interval - (time.monotonic() - self._last_req)
            if wait > 0:
                time.sleep(wait)
            self._last_req = time.monotonic()
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    payload = json.loads(resp.read().decode("utf-8"))
                if self.use_cache:
                    cpath.write_text(
                        json.dumps(payload, ensure_ascii=False), encoding="utf-8"
                    )
                return payload
            except urllib.error.HTTPError as exc:
                if exc.code in (429, 500, 502, 503, 504) and attempt < 3:
                    time.sleep(1.5 * (2**attempt))
                    continue
                raise
            except urllib.error.URLError:
                if attempt < 3:
                    time.sleep(1.5 * (2**attempt))
                    continue
                raise
        raise RuntimeError(f"Failed to fetch {url}")

    def _get_paginated(self, path: str, params: dict[str, Any] | None = None, limit: int | None = None) -> list[dict[str, Any]]:
        query = urllib.parse.urlencode(params or {}, doseq=True)
        url = f"{BASE_URL}/{path.lstrip('/')}" + (f"?{query}" if query else "")
        out: list[dict[str, Any]] = []
        while url:
            data = self._get_json(url)
            vals = data.get("values", [])
            out.extend(vals)
            if limit is not None and len(out) >= limit:
                return out[:limit]
            url = data.get("next_url")
        return out

    def search_kpis(self, title: str, limit: int = 20) -> list[dict[str, Any]]:
        """Search Kolada KPIs by Swedish title substring."""
        return self._get_paginated(
            "kpi",
            params={"title": title, "per_page": min(limit, 100)},
            limit=limit,
        )

    def get_kpi(self, kpi_id: str) -> dict[str, Any] | None:
        """Fetch metadata for a single KPI ID (e.g., N01951)."""
        items = self._get_paginated(f"kpi/{urllib.parse.quote(kpi_id)}", limit=1)
        return items[0] if items else None

    def list_municipalities(self, muni_type: str | None = "K") -> list[dict[str, Any]]:
        """List Swedish municipalities (type='K', 290) or regions (type='L', 21)."""
        all_munis = self._get_paginated("municipality", params={"per_page": 500})
        if muni_type:
            return [m for m in all_munis if m.get("type") == muni_type]
        return all_munis

    def municipality_map(self) -> dict[str, dict[str, Any]]:
        if self._muni_map is None:
            self._muni_map = {
                m["id"]: m for m in self.list_municipalities(muni_type=None)
            }
        return self._muni_map

    def fetch_data(
        self,
        kpi_ids: list[str],
        municipality_ids: list[str],
        years: list[int | str],
        gender: str = "T",
        include_missing: bool = False,
    ) -> list[dict[str, Any]]:
        """Fetch normalized KPI observations for given KPIs, municipalities, and years.

        Args:
            kpi_ids: List of Kolada KPI IDs, e.g. ["N01951"].
            municipality_ids: List of 4-digit kommun/region codes, e.g. ["0180", "1480"].
            years: List of years, e.g. [2021, 2022, 2023, 2024].
            gender: "T" (totalt), "K" (kvinnor), "M" (män), or "ALL".
            include_missing: Keep rows where value is None (useful for abstention tasks).
        """
        k_str = ",".join(kpi_ids)
        m_str = ",".join(municipality_ids)
        y_str = ",".join(str(y) for y in years)
        raw = self._get_paginated(f"data/kpi/{k_str}/municipality/{m_str}/year/{y_str}")

        muni_map = self.municipality_map()
        kpi_meta = {kid: (self.get_kpi(kid) or {}) for kid in kpi_ids}

        rows: list[dict[str, Any]] = []
        for entry in raw:
            kid = entry.get("kpi", "")
            mid = entry.get("municipality", "")
            period = entry.get("period")
            meta = kpi_meta.get(kid, {})
            muni_name = muni_map.get(mid, {}).get("title", mid)
            for obs in entry.get("values", []):
                if obs.get("isdeleted"):
                    continue
                g = obs.get("gender", "T")
                if gender != "ALL" and g != gender:
                    continue
                val = obs.get("value")
                if val is None and not include_missing:
                    continue
                rows.append(
                    {
                        "source": "Källa: Kolada",
                        "kpi_id": kid,
                        "kpi_title": meta.get("title", kid),
                        "operating_area": meta.get("operating_area", ""),
                        "municipality_id": mid,
                        "municipality": muni_name,
                        "year": int(period) if period is not None else None,
                        "gender": g,
                        "value": val,
                        "status": obs.get("status", ""),
                    }
                )
        return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Kolada API v3 CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_kpi = sub.add_parser("search-kpi", help="Search Kolada KPIs by title")
    p_kpi.add_argument("query", help="Swedish search term")
    p_kpi.add_argument("--limit", type=int, default=15)

    p_muni = sub.add_parser("municipalities", help="List Swedish municipalities/regions")
    p_muni.add_argument("--type", default="K", choices=["K", "L", "ALL"])
    p_muni.add_argument("--filter", default="", help="Optional substring filter")

    p_data = sub.add_parser("data", help="Fetch KPI data")
    p_data.add_argument("--kpi", required=True, help="Comma-separated KPI IDs")
    p_data.add_argument("--municipality", required=True, help="Comma-separated 4-digit codes")
    p_data.add_argument("--year", required=True, help="Comma-separated years")
    p_data.add_argument("--gender", default="T", choices=["T", "K", "M", "ALL"])
    p_data.add_argument("--include-missing", action="store_true")

    args = parser.parse_args()
    client = KoladaClient()

    if args.cmd == "search-kpi":
        for k in client.search_kpis(args.query, limit=args.limit):
            print(f"{k['id']}\t[{k.get('municipality_type','')}]\t{k['title']}")
    elif args.cmd == "municipalities":
        mtype = None if args.type == "ALL" else args.type
        for m in client.list_municipalities(muni_type=mtype):
            if args.filter and args.filter.lower() not in m["title"].lower():
                continue
            print(f"{m['id']}\t[{m.get('type','')}]\t{m['title']}")
    elif args.cmd == "data":
        rows = client.fetch_data(
            kpi_ids=[x.strip() for x in args.kpi.split(",") if x.strip()],
            municipality_ids=[x.strip() for x in args.municipality.split(",") if x.strip()],
            years=[int(x.strip()) for x in args.year.split(",") if x.strip()],
            gender=args.gender,
            include_missing=args.include_missing,
        )
        json.dump(rows, sys.stdout, ensure_ascii=False, indent=2)
        print()


if __name__ == "__main__":
    main()
