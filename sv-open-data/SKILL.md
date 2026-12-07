---
name: sv-open-data
description: "Fetch official Swedish municipal, regional, and national statistics from Kolada API v3 and SCB PxWebAPI 2.0, and automatically generate 100% Python-verified Swedish SFT, GRPO/RLVR, and grounded table-RAG datasets with provenance and QC reports."
---

# Swedish Open Data Dataset Builder (`Kolada v3` + `SCB PxWebAPI 2.0`)

Discover official Swedish statistical indicators, pull live data with local disk caching and rate-limiting, and compile **zero-hallucination** Swedish datasets for SFT, verifiable RLVR (`ranking`, `diff`, `lookup`, `abstain`), grounded table-RAG, or uncontaminated 2025–2026 evals. Zero external dependencies (Python 3.9+ stdlib only).

## Data Sources, Licensing & Attribution

| Source | Endpoint | Auth | License & Attribution | Rate / Size Limits |
| :--- | :--- | :--- | :--- | :--- |
| **Kolada API v3** | `https://api.kolada.se/v3/` | None | Free for commercial & non-commercial use. **Must cite `"Källa: Kolada"`** on unmodified data (do not cite Kolada for altered/derived values without noting processing). API v2 is retired — always use `/v3/`. | Polite spacing (`0.15s` default) |
| **SCB PxWebAPI 2.0** | `https://statistikdatabasen.scb.se/api/v2/` | None | **CC0 1.0 Universal (Public Domain)**. Recommended citation: `"Källa: SCB"`. | Max **30 calls / 10s** per IP (`0.4s` spacing built in); max **150,000 cells** per query. |

Both sources contain aggregated official Swedish statistics with **zero PII**.

## Workflow

### 1. Discover Kolada KPIs & Municipalities
Search ~6,000 municipal/regional KPIs and all 290 Swedish municipalities (`K`) or 21 regions (`L`):

```bash
python3 scripts/kolada_client.py search-kpi "behöriga till yrkesprogram" --limit 10
python3 scripts/kolada_client.py municipalities --type K --filter "Uppsala"
python3 scripts/kolada_client.py data --kpi N01951 --municipality 0180,1480 --year 2022,2023,2024
```

### 2. Discover SCB Tables & Dimension Codes
Search SCB tables and inspect exact variable codes before fetching:

```bash
python3 scripts/scb_client.py search "folkmängd kommun" --limit 10
python3 scripts/scb_client.py meta TAB638
python3 scripts/scb_client.py fetch TAB638 \
  --select '{"Region":["0180","1480"],"Civilstand":["OG"],"Alder":["tot"],"Kon":["1","2"],"ContentsCode":["BE0101N1"],"Tid":["2023","2024"]}'
```

### 3. Generate Verified Swedish Datasets (`sft`, `rlvr`, or `rag`)
Every arithmetic calculation, ranking, difference, and missing-data abstention is computed in Python at the exact display precision shown in the Markdown table:

```bash
# Verifiable RLVR dataset from both Kolada v3 and SCB v2
python3 scripts/build_dataset.py \
  --source both \
  --format rlvr \
  --n 50 \
  --out data/sv_open_data_rlvr.jsonl

# Clean Swedish SFT table-QA & klarspråk dataset from custom Kolada KPIs
python3 scripts/build_dataset.py \
  --source kolada \
  --format sft \
  --kpis N01951,N00945,N15428,N00708 \
  --years 2021,2022,2023,2024 \
  --n 100 \
  --out data/kolada_sft.jsonl
```

### 4. Validate Output & QC Report
`scripts/build_dataset.py` writes a sibling `<out>.qc.json` audit file. Always verify:
1. `"qc_pass": true` and `"empty_rows": 0`.
2. `"by_source"` confirms `"Källa: Kolada"` and/or `"Källa: SCB (CC0)"` attribution on every row.
3. Spot-check 2–3 rows in the output JSONL for clean Swedish formatting (space thousands separator, comma decimals, accurate units, and natural klarspråk).

## Caching & Offline Reuse
Responses are cached on disk under `~/.cache/sv-open-data/` (override with `SV_OPEN_DATA_CACHE=/path/to/cache` to pre-fetch before offline training jobs).
