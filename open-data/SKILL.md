---
name: open-data
description: Fetch official national and municipal statistics from open government APIs across multiple countries (launching with Sweden via Kolada API v3 + SCB PxWebAPI 2.0, Denmark via Danmarks Statistik StatBank API v1, and Norway via SSB PxWebAPI 2.0 — designed to scale to all languages) and automatically generate 100% Python-verified SFT, GRPO/RLVR, and grounded Table-RAG datasets with provenance and QC reports. Zero external dependencies.
---

# Open Data (`open-data`)

Turn official, openly licensed government statistics into **100% Python-verified SFT, GRPO/RLVR, and grounded Table-RAG datasets** — starting with the Nordics (**Sweden, Denmark, and Norway**) and structured as a modular adapter registry ready to extend to any country and language.

## Quickstart

```bash
# 1. List all supported countries, APIs, and licenses
python3 scripts/open_data.py countries

# 2. Search official tables in Sweden, Denmark, or Norway (zero API key required)
python3 scripts/open_data.py search --country se --query befolkning --limit 5
python3 scripts/open_data.py search --country dk --query befolkning --limit 5
python3 scripts/open_data.py search --country no --query befolkning --limit 5

# 3. Inspect a table's dimensions and sample codes
python3 scripts/open_data.py schema --country dk --table FOLK1A
python3 scripts/open_data.py schema --country no --table 07459
python3 scripts/open_data.py schema --country se --table TAB638

# 4. Fetch live verified rows as clean JSONL
python3 scripts/open_data.py fetch-demo --country dk --out ./dk_sample.jsonl
python3 scripts/open_data.py fetch-demo --country no --out ./no_sample.jsonl
python3 scripts/open_data.py fetch-demo --country se --out ./se_sample.jsonl

# 5. Generate 100% Python-verified RLVR + grounded Table-RAG tasks across countries
python3 scripts/open_data.py build-rlvr \
  --countries se,dk,no \
  --out ./nordic_open_data_rlvr.jsonl \
  --qc-out ./nordic_open_data_rlvr.qc.json
```

## Supported Countries & Official APIs

| Country | Code | Language(s) | Official API(s) | Auth | Coverage | License |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Sweden** | `se` | `sv` | [Kolada API v3](https://api.kolada.se/v3/) + [SCB PxWebAPI 2.0](https://statistikdatabasen.scb.se/api/v2/) | None | 290 municipalities, 21 regions, ~6,000 KPIs + 3,000+ national tables | CC0 1.0 |
| **Denmark** | `dk` | `da` | [Danmarks Statistik StatBank API v1](https://api.statbank.dk/v1/) | None | 98 municipalities (*kommuner*), 5 regions, 2,300+ live tables | Open Government / CC0 |
| **Norway** | `no` | `nb`, `nn` | [SSB PxWebAPI 2.0](https://data.ssb.no/api/pxwebapi/v2/) | None | 357 municipalities (*kommuner*), 15 counties, 5,000+ tables | NLOD / CC-BY 4.0 |

### Adding New Countries / Languages

`scripts/open_data.py` uses a lightweight `CountryAdapter` interface (`search`, `schema`, `fetch_demo_rows`) with zero external dependencies (Python standard library `urllib` + `json` + `csv` only). Any country running **PxWeb / PxWebAPI 2.0** (Finland `stat.fi`, Iceland `hagstofa.is`, Estonia, Latvia, Lithuania, Switzerland, Ireland) or a REST/SDMX statistics endpoint (Eurostat, INSEE, Destatis, INE, CBS, ONS) can be added as a single self-contained adapter class without touching the RLVR generator or verifier.

## Verifiable RLVR & Grounded Table-RAG Task Families

Every generated record in `build-rlvr` is backed by live official numbers fetched directly from the statistical agency and verified deterministically in Python (`oracle_pass_rate = 100%`):

- **Exact Table Lookup (`lookup`):** Retrieve the exact official figure for a given municipality and period from a grounded Markdown table.
- **Cross-Municipality Comparison (`compare`):** Identify which municipality has the highest/lowest value or compute the exact difference between two municipalities.
- **Year-over-Year Change (`yoy_delta`):** Compute exact absolute and percentage change across two official periods, grounded in the provided table.
- **Unanswerable / Abstention (`abstention`):** Ask for a year or metric absent from the provided table so models learn faithful abstention instead of hallucinating numbers.

Each record emits full provenance (`country`, `language`, `source_api`, `table_id`, `license`, `fetched_at`, `ground_truth`, `verifier_type`) plus a companion `.qc.json` receipt.

## Provenance & Anti-Contamination Rules

- **Zero benchmark contamination:** Live municipal statistics tables are disjoint from EuroEval, MTEB, and standard LLM eval suites.
- **No synthetic hallucinated numbers:** Every ground-truth value and reference answer is computed in Python directly from the agency's API response.
- **Strict split hygiene:** When building train/val/test RLVR splits, hold out entire tables or indicators across splits to prevent memorization leakage.
