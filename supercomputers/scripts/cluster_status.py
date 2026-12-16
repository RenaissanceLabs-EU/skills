#!/usr/bin/env python3
"""Zero-dependency live status & SSH reachability checker for Berzelius, LUMI, and Leonardo.

Usage:
  python3 scripts/cluster_status.py
  python3 scripts/cluster_status.py --cluster berzelius
  python3 scripts/cluster_status.py --json
"""
from __future__ import annotations

import argparse
import html
import json
import re
import socket
import ssl
import urllib.request
from typing import Any

CLUSTERS: dict[str, dict[str, Any]] = {
    "berzelius": {
        "name": "NAISS Berzelius (NSC, Linköping)",
        "status_url": "https://www.nsc.liu.se/systemstatus/",
        "keywords": ("berzelius", "hopper", "ongoing", "closed", "maintenance", "unavailable"),
        "hosts": [
            "berzelius-hopper.nsc.liu.se",
            "berzelius-hopper1.nsc.liu.se",
            "berzelius-hopper2.nsc.liu.se",
            "berzelius.nsc.liu.se",
            "berzelius1.nsc.liu.se",
            "berzelius2.nsc.liu.se",
        ],
    },
    "lumi": {
        "name": "EuroHPC LUMI (CSC, Kajaani)",
        "status_url": "https://status.lumi-supercomputer.eu/",
        "keywords": ("lumi", "operational", "degraded", "outage", "maintenance", "incident"),
        "hosts": [
            "lumi.csc.fi",
        ],
    },
    "leonardo": {
        "name": "EuroHPC Leonardo (CINECA, Bologna)",
        "status_url": "https://status.hpc.cineca.it/",
        "keywords": ("leonardo", "booster", "operational", "degraded", "maintenance", "outage"),
        "hosts": [
            "login.leonardo.cineca.it",
        ],
    },
}


def check_tcp(host: str, port: int = 22, timeout: float = 3.0) -> dict[str, Any]:
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return {"host": host, "port": port, "reachable": True, "error": None}
    except OSError as exc:
        return {"host": host, "port": port, "reachable": False, "error": str(exc)}


def fetch_status_snippets(url: str, keywords: tuple[str, ...], timeout: float = 8.0) -> dict[str, Any]:
    req = urllib.request.Request(url, headers={"User-Agent": "supercomputers-skill/1.0"})
    ctx = ssl.create_default_context()
    try:
        with urllib.request.urlopen(req, timeout=timeout, context=ctx) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
    except Exception as exc:
        return {"url": url, "ok": False, "error": str(exc), "notices": []}

    cleaned = re.sub(r"<(script|style)[^>]*>.*?</\1>", " ", raw, flags=re.S | re.I)
    text = html.unescape(re.sub(r"<[^>]+>", "\n", cleaned))
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]

    notices: list[str] = []
    seen: set[str] = set()
    for ln in lines:
        low = ln.lower()
        if any(k in low for k in keywords) and 12 <= len(ln) <= 320:
            if ln not in seen:
                seen.add(ln)
                notices.append(ln)
            if len(notices) >= 6:
                break
    return {"url": url, "ok": True, "error": None, "notices": notices}


def inspect_cluster(key: str, timeout: float) -> dict[str, Any]:
    cfg = CLUSTERS[key]
    hosts = [check_tcp(h, 22, timeout=timeout) for h in cfg["hosts"]]
    status = fetch_status_snippets(cfg["status_url"], cfg["keywords"], timeout=max(5.0, timeout * 2))
    return {
        "cluster": key,
        "name": cfg["name"],
        "status_page": status,
        "ssh_port_22": hosts,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Check live status & SSH port 22 reachability for Berzelius, LUMI, and Leonardo.")
    ap.add_argument("--cluster", choices=["all", "berzelius", "lumi", "leonardo"], default="all")
    ap.add_argument("--timeout", type=float, default=3.0, help="TCP probe timeout in seconds (default: 3.0)")
    ap.add_argument("--json", action="store_true", help="Emit machine-readable JSON")
    args = ap.parse_args()

    keys = list(CLUSTERS.keys()) if args.cluster == "all" else [args.cluster]
    report = [inspect_cluster(k, args.timeout) for k in keys]

    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return

    for item in report:
        print(f"=== {item['name']} ===")
        sp = item["status_page"]
        print(f"Status page: {sp['url']} ({'OK' if sp['ok'] else 'ERROR: ' + str(sp['error'])})")
        for n in sp["notices"]:
            print(f"  - {n}")
        print("SSH port 22:")
        for h in item["ssh_port_22"]:
            state = "UP  " if h["reachable"] else f"DOWN ({h['error']})"
            print(f"  [{state}] {h['host']}")
        print()


if __name__ == "__main__":
    main()
