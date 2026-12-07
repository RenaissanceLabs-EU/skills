#!/usr/bin/env python3
"""Build 100% ground-truth-verified Swedish datasets from Kolada API v3 and SCB PxWebAPI 2.0.

Outputs clean JSONL in three NAISS-compatible formats:
  - sft  : Chat messages [{"role": "user", ...}, {"role": "assistant", ...}]
  - rlvr : Verifiable RL tasks (prompt, answer, answer_type, tolerance, env, metadata)
  - rag  : Grounded Swedish table-RAG + abstention rows

All numerical answers, rankings, differences, and percent changes are computed
deterministically in Python directly from official API responses — zero LLM hallucination.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

# Allow running directly as a script from any working directory
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from kolada_client import KoladaClient
from scb_client import SCBClient

# Curated, reliable Kolada KPIs spanning demographics, education, economy & labor market
DEFAULT_KOLADA_KPIS = [
    "N01951",  # Invånare totalt, antal
    "N00945",  # Invånare 65+ år, andel (%)
    "N15428",  # Elever i åk 9 behöriga till yrkesprogram, kommunala skolor, andel (%)
    "N00708",  # Arbetslöshet bland inrikes födda 20-64 år, andel (%)
]

# Representative Swedish municipalities across north/south/large/small
DEFAULT_MUNICIPALITIES = [
    "0180",  # Stockholm
    "1480",  # Göteborg
    "1280",  # Malmö
    "0380",  # Uppsala
    "0580",  # Linköping
    "1880",  # Örebro
    "1980",  # Västerås
    "2480",  # Umeå
    "2580",  # Luleå
    "0980",  # Gotland
    "2281",  # Sundsvall
    "1281",  # Lund
]


def round_display(val: float, decimals: int = 1) -> float:
    """Round a numeric value to the exact precision displayed in the Markdown table."""
    if abs(val - round(val)) < 1e-6:
        return float(int(round(val)))
    return round(val, decimals)


def fmt_sv_number(val: float, decimals: int = 1) -> str:
    """Format a number in clean Swedish style (space thousands separator, comma decimal)."""
    v = round_display(val, decimals=decimals)
    if abs(v - round(v)) < 1e-6:
        return f"{int(round(v)):,}".replace(",", " ")
    return f"{v:,.{decimals}f}".replace(",", " ").replace(".", ",")


def build_markdown_table(headers: list[str], rows: list[list[str]]) -> str:
    sep = ["---"] * len(headers)
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(sep) + " |",
    ]
    for r in rows:
        lines.append("| " + " | ".join(r) + " |")
    return "\n".join(lines)


def _format_record(
    fmt: str,
    prompt: str,
    assistant_text: str,
    verifiable_answer: Any,
    answer_type: str,
    env: str,
    context: str,
    source: str,
    tolerance: float | None = None,
    abstain: bool = False,
    meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    base_meta = {"source": source, "env": env, **(meta or {})}
    if fmt == "sft":
        return {
            "messages": [
                {"role": "user", "content": prompt},
                {"role": "assistant", "content": assistant_text},
            ],
            "metadata": base_meta,
        }
    if fmt == "rlvr":
        rec: dict[str, Any] = {
            "prompt": prompt,
            "answer": verifiable_answer,
            "answer_type": answer_type,
            "env": env,
            "abstain": abstain,
            "metadata": base_meta,
        }
        if tolerance is not None:
            rec["tolerance"] = tolerance
        return rec
    if fmt == "rag":
        return {
            "question": prompt,
            "context": context,
            "answer": assistant_text,
            "citations": [source],
            "abstain": abstain,
            "metadata": base_meta,
        }
    raise ValueError(f"Unsupported format: {fmt}")


def generate_kolada_examples(
    client: KoladaClient,
    kpi_ids: list[str],
    muni_ids: list[str],
    years: list[int],
    fmt: str,
    n_examples: int,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Generate verified Swedish table-analysis, trend, ranking & abstention rows from Kolada v3."""
    rng = random.Random(seed)
    rows = client.fetch_data(
        kpi_ids=kpi_ids,
        municipality_ids=muni_ids,
        years=years,
        gender="T",
        include_missing=True,
    )

    # Group by (kpi_id, kpi_title) -> {muni_name: {year: val}}
    by_kpi: dict[tuple[str, str], dict[str, dict[int, float | None]]] = defaultdict(
        lambda: defaultdict(dict)
    )
    for r in rows:
        key = (r["kpi_id"], r["kpi_title"])
        by_kpi[key][r["municipality"]][r["year"]] = r["value"]

    examples: list[dict[str, Any]] = []
    kpi_keys = list(by_kpi.keys())
    if not kpi_keys:
        return examples

    sorted_years = sorted(years)
    attempts = 0
    seen_prompts: set[str] = set()

    while len(examples) < n_examples and attempts < n_examples * 8:
        attempts += 1
        kpi_id, kpi_title = rng.choice(kpi_keys)
        muni_dict = by_kpi[(kpi_id, kpi_title)]
        avail_munis = [
            m
            for m, ymap in muni_dict.items()
            if sum(1 for v in ymap.values() if v is not None) >= 2
        ]
        if len(avail_munis) < 3:
            continue

        subset_munis = sorted(rng.sample(avail_munis, k=min(5, len(avail_munis))))
        # Build clean Swedish Markdown table for this slice
        table_headers = ["Kommun"] + [str(y) for y in sorted_years]
        table_rows: list[list[str]] = []
        for m in subset_munis:
            row_cells = [m]
            for y in sorted_years:
                v = muni_dict[m].get(y)
                row_cells.append(fmt_sv_number(v) if v is not None else "Uppgift saknas")
            table_rows.append(row_cells)
        md_table = build_markdown_table(table_headers, table_rows)
        context = (
            f"Nyckeltal ({kpi_id}): {kpi_title}\n"
            f"Källa: Kolada\n\n{md_table}"
        )

        task_kind = rng.choice(["ranking", "yoy_diff", "lookup", "abstain"])

        if task_kind == "ranking":
            y = rng.choice(sorted_years)
            scored = [
                (m, muni_dict[m].get(y))
                for m in subset_munis
                if muni_dict[m].get(y) is not None
            ]
            if len(scored) < 3:
                continue
            ask_max = rng.choice([True, False])
            scored.sort(key=lambda x: x[1], reverse=ask_max)
            # Avoid ties at the top
            if abs(scored[0][1] - scored[1][1]) < 1e-6:
                continue
            winner, win_val = scored[0]
            superlative = "högst" if ask_max else "lägst"
            prompt = (
                f"Utgå enbart från tabellen nedan (Källa: Kolada).\n\n"
                f"{context}\n\n"
                f"Fråga: Vilken kommun hade {superlative} värde år {y}, och vad var värdet?"
            )
            if prompt in seen_prompts:
                continue
            seen_prompts.add(prompt)
            ans_text = (
                f"Enligt tabellen hade **{winner}** {superlative} värde år {y} med "
                f"**{fmt_sv_number(win_val)}** (Källa: Kolada)."
            )
            examples.append(
                _format_record(
                    fmt=fmt,
                    prompt=prompt,
                    assistant_text=ans_text,
                    verifiable_answer=winner,
                    answer_type="string",
                    env="sv_kolada_ranking",
                    context=context,
                    source="Källa: Kolada",
                    meta={"kpi_id": kpi_id, "year": y, "value": win_val},
                )
            )

        elif task_kind == "yoy_diff":
            m = rng.choice(subset_munis)
            valid_ys = [y for y in sorted_years if muni_dict[m].get(y) is not None]
            if len(valid_ys) < 2:
                continue
            y1, y2 = valid_ys[0], valid_ys[-1]
            v1 = round_display(muni_dict[m][y1])
            v2 = round_display(muni_dict[m][y2])
            diff = round(v2 - v1, 2)
            direction = "ökade" if diff > 0 else ("minskade" if diff < 0 else "var oförändrat")
            prompt = (
                f"Utgå enbart från tabellen nedan (Källa: Kolada).\n\n"
                f"{context}\n\n"
                f"Fråga: Hur förändrades värdet för {m} mellan {y1} och {y2}? "
                f"Ange skillnaden ({y2} minus {y1})."
            )
            if prompt in seen_prompts:
                continue
            seen_prompts.add(prompt)
            sign = "+" if diff > 0 else ""
            ans_text = (
                f"För **{m}** {direction} värdet från {fmt_sv_number(v1)} år {y1} till "
                f"{fmt_sv_number(v2)} år {y2}, en förändring på **{sign}{fmt_sv_number(diff)}** "
                f"(Källa: Kolada)."
            )
            examples.append(
                _format_record(
                    fmt=fmt,
                    prompt=prompt,
                    assistant_text=ans_text,
                    verifiable_answer=diff,
                    answer_type="number",
                    tolerance=max(0.05, abs(diff) * 0.005),
                    env="sv_kolada_diff",
                    context=context,
                    source="Källa: Kolada",
                    meta={"kpi_id": kpi_id, "municipality": m, "y1": y1, "y2": y2},
                )
            )

        elif task_kind == "lookup":
            m = rng.choice(subset_munis)
            valid_ys = [y for y in sorted_years if muni_dict[m].get(y) is not None]
            if not valid_ys:
                continue
            y = rng.choice(valid_ys)
            val = round_display(muni_dict[m][y])
            prompt = (
                f"Utgå enbart från tabellen nedan (Källa: Kolada).\n\n"
                f"{context}\n\n"
                f"Fråga: Vad var värdet för {m} år {y}?"
            )
            if prompt in seen_prompts:
                continue
            seen_prompts.add(prompt)
            ans_text = (
                f"Värdet för **{m}** år {y} var **{fmt_sv_number(val)}** (Källa: Kolada)."
            )
            examples.append(
                _format_record(
                    fmt=fmt,
                    prompt=prompt,
                    assistant_text=ans_text,
                    verifiable_answer=round(val, 2),
                    answer_type="number",
                    tolerance=max(0.05, abs(val) * 0.001),
                    env="sv_kolada_lookup",
                    context=context,
                    source="Källa: Kolada",
                    meta={"kpi_id": kpi_id, "municipality": m, "year": y},
                )
            )

        elif task_kind == "abstain":
            # Either pick a genuine missing cell in the table or a year outside the table
            missing_pairs = [
                (m, y)
                for m in subset_munis
                for y in sorted_years
                if muni_dict[m].get(y) is None
            ]
            if missing_pairs:
                m, y = rng.choice(missing_pairs)
                reason = f"uppgift saknas för {m} år {y}"
            else:
                m = rng.choice(subset_munis)
                y = max(sorted_years) + 2
                reason = f"år {y} inte ingår i tabellen"
            prompt = (
                f"Utgå enbart från tabellen nedan (Källa: Kolada). "
                f"Om uppgiften saknas i underlaget ska du tydligt ange att det inte går att svara.\n\n"
                f"{context}\n\n"
                f"Fråga: Vad var värdet för {m} år {y}?"
            )
            if prompt in seen_prompts:
                continue
            seen_prompts.add(prompt)
            ans_text = (
                f"Det går inte att svara utifrån underlaget eftersom {reason} (Källa: Kolada)."
            )
            examples.append(
                _format_record(
                    fmt=fmt,
                    prompt=prompt,
                    assistant_text=ans_text,
                    verifiable_answer="ABSTAIN",
                    answer_type="abstain",
                    env="sv_kolada_abstain",
                    context=context,
                    source="Källa: Kolada",
                    abstain=True,
                    meta={"kpi_id": kpi_id, "municipality": m, "year": y},
                )
            )

    return examples


def generate_scb_examples(
    client: SCBClient,
    table_id: str,
    selection: dict[str, list[str]],
    entity_dim: str,
    time_dim: str,
    fmt: str,
    n_examples: int,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Generate verified Swedish table-QA & RLVR rows from an SCB PxWebAPI 2.0 table."""
    rng = random.Random(seed + 1000)
    rows = client.fetch_table(table_id, selection, lang="sv", include_missing=False)
    if not rows:
        return []

    table_label = rows[0]["table_label"]
    # Aggregate by (entity, time) summing any residual dimensions if present
    grid: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    for r in rows:
        ent = str(r.get(entity_dim, ""))
        t = str(r.get(time_dim, ""))
        if ent and t and r.get("value") is not None:
            grid[ent][t] += float(r["value"])

    entities = sorted(grid.keys())
    periods = sorted({t for ymap in grid.values() for t in ymap.keys()})
    if len(entities) < 2 or not periods:
        return []

    headers = [entity_dim] + periods
    table_rows = [
        [e] + [fmt_sv_number(grid[e][p]) if p in grid[e] else "Uppgift saknas" for p in periods]
        for e in entities[:8]
    ]
    md_table = build_markdown_table(headers, table_rows)
    context = f"Tabell ({table_id}): {table_label}\nKälla: SCB (CC0)\n\n{md_table}"

    examples: list[dict[str, Any]] = []
    seen_prompts: set[str] = set()
    active_entities = entities[:8]

    for _ in range(n_examples * 6):
        if len(examples) >= n_examples:
            break
        kind = rng.choice(["ranking", "diff", "lookup"])
        if kind == "ranking":
            p = rng.choice(periods)
            scored = [(e, grid[e][p]) for e in active_entities if p in grid[e]]
            if len(scored) < 2:
                continue
            ask_max = rng.choice([True, False])
            scored.sort(key=lambda x: x[1], reverse=ask_max)
            if abs(scored[0][1] - scored[1][1]) < 1e-6:
                continue
            winner, val = scored[0]
            sup = "högst" if ask_max else "lägst"
            prompt = (
                f"Utgå enbart från SCB-tabellen nedan.\n\n{context}\n\n"
                f"Fråga: Vilken kategori under {entity_dim} hade {sup} värde för {p}?"
            )
            if prompt in seen_prompts:
                continue
            seen_prompts.add(prompt)
            ans_text = (
                f"Enligt SCB-tabellen hade **{winner}** {sup} värde för {p} med "
                f"**{fmt_sv_number(val)}** (Källa: SCB)."
            )
            examples.append(
                _format_record(
                    fmt=fmt,
                    prompt=prompt,
                    assistant_text=ans_text,
                    verifiable_answer=winner,
                    answer_type="string",
                    env="sv_scb_ranking",
                    context=context,
                    source="Källa: SCB (CC0)",
                    meta={"table_id": table_id, "period": p, "value": val},
                )
            )
        elif kind == "diff" and len(periods) >= 2:
            e = rng.choice(active_entities)
            p1, p2 = periods[0], periods[-1]
            if p1 not in grid[e] or p2 not in grid[e]:
                continue
            v1 = round_display(grid[e][p1])
            v2 = round_display(grid[e][p2])
            diff = round(v2 - v1, 2)
            prompt = (
                f"Utgå enbart från SCB-tabellen nedan.\n\n{context}\n\n"
                f"Fråga: Vad är förändringen för {e} från {p1} till {p2} ({p2} minus {p1})?"
            )
            if prompt in seen_prompts:
                continue
            seen_prompts.add(prompt)
            sign = "+" if diff > 0 else ""
            ans_text = (
                f"För **{e}** förändrades värdet från {fmt_sv_number(v1)} ({p1}) till "
                f"{fmt_sv_number(v2)} ({p2}), alltså **{sign}{fmt_sv_number(diff)}** (Källa: SCB)."
            )
            examples.append(
                _format_record(
                    fmt=fmt,
                    prompt=prompt,
                    assistant_text=ans_text,
                    verifiable_answer=diff,
                    answer_type="number",
                    tolerance=max(0.05, abs(diff) * 0.005),
                    env="sv_scb_diff",
                    context=context,
                    source="Källa: SCB (CC0)",
                    meta={"table_id": table_id, "entity": e, "p1": p1, "p2": p2},
                )
            )
        elif kind == "lookup":
            e = rng.choice(active_entities)
            p = rng.choice(periods)
            if p not in grid[e]:
                continue
            val = round_display(grid[e][p])
            prompt = (
                f"Utgå enbart från SCB-tabellen nedan.\n\n{context}\n\n"
                f"Fråga: Vad är värdet för {e} för perioden {p}?"
            )
            if prompt in seen_prompts:
                continue
            seen_prompts.add(prompt)
            ans_text = (
                f"Värdet för **{e}** för {p} är **{fmt_sv_number(val)}** (Källa: SCB)."
            )
            examples.append(
                _format_record(
                    fmt=fmt,
                    prompt=prompt,
                    assistant_text=ans_text,
                    verifiable_answer=round(val, 2),
                    answer_type="number",
                    tolerance=max(0.05, abs(val) * 0.001),
                    env="sv_scb_lookup",
                    context=context,
                    source="Källa: SCB (CC0)",
                    meta={"table_id": table_id, "entity": e, "period": p},
                )
            )

    return examples


def run_qc(records: list[dict[str, Any]], fmt: str) -> dict[str, Any]:
    """Deterministic quality-control audit on generated dataset records."""
    env_counts: dict[str, int] = defaultdict(int)
    source_counts: dict[str, int] = defaultdict(int)
    empty_count = 0
    for r in records:
        meta = r.get("metadata", {})
        env_counts[meta.get("env", "unknown")] += 1
        source_counts[meta.get("source", "unknown")] += 1
        if fmt == "sft":
            if not r["messages"][0]["content"].strip() or not r["messages"][1]["content"].strip():
                empty_count += 1
        elif fmt == "rlvr":
            if not str(r.get("prompt", "")).strip() or r.get("answer") is None:
                empty_count += 1
        elif fmt == "rag":
            if not r.get("question", "").strip() or not r.get("answer", "").strip():
                empty_count += 1
    return {
        "total_rows": len(records),
        "format": fmt,
        "empty_rows": empty_count,
        "qc_pass": len(records) > 0 and empty_count == 0,
        "by_env": dict(env_counts),
        "by_source": dict(source_counts),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate verified Swedish datasets from Kolada v3 + SCB PxWebAPI 2.0"
    )
    parser.add_argument("--source", choices=["kolada", "scb", "both"], default="kolada")
    parser.add_argument("--format", choices=["sft", "rlvr", "rag"], default="rlvr")
    parser.add_argument("--out", required=True, help="Output JSONL file path")
    parser.add_argument("--n", type=int, default=40, help="Target number of examples per source")
    parser.add_argument("--seed", type=int, default=42)

    # Kolada options
    parser.add_argument(
        "--kpis",
        default=",".join(DEFAULT_KOLADA_KPIS),
        help="Comma-separated Kolada KPI IDs",
    )
    parser.add_argument(
        "--municipalities",
        default=",".join(DEFAULT_MUNICIPALITIES),
        help="Comma-separated 4-digit municipality codes",
    )
    parser.add_argument("--years", default="2021,2022,2023,2024")

    # SCB options
    parser.add_argument("--scb-table", default="TAB638", help="SCB table ID")
    parser.add_argument(
        "--scb-select",
        default='{"Region":["0180","1480","1280","0380","0580","2480"],"Civilstand":["OG","G"],"Alder":["tot"],"Kon":["1","2"],"ContentsCode":["BE0101N1"],"Tid":["2021","2022","2023","2024"]}',
        help="JSON dict of SCB dimension->codes",
    )
    parser.add_argument("--scb-entity-dim", default="Region")
    parser.add_argument("--scb-time-dim", default="Tid")

    args = parser.parse_args()
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    records: list[dict[str, Any]] = []

    if args.source in ("kolada", "both"):
        k_client = KoladaClient()
        kpis = [x.strip() for x in args.kpis.split(",") if x.strip()]
        munis = [x.strip() for x in args.municipalities.split(",") if x.strip()]
        years = [int(x.strip()) for x in args.years.split(",") if x.strip()]
        records.extend(
            generate_kolada_examples(
                k_client, kpis, munis, years, fmt=args.format, n_examples=args.n, seed=args.seed
            )
        )

    if args.source in ("scb", "both"):
        s_client = SCBClient()
        sel = json.loads(args.scb_select)
        records.extend(
            generate_scb_examples(
                s_client,
                table_id=args.scb_table,
                selection=sel,
                entity_dim=args.scb_entity_dim,
                time_dim=args.scb_time_dim,
                fmt=args.format,
                n_examples=args.n,
                seed=args.seed,
            )
        )

    with out_path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    qc = run_qc(records, args.format)
    qc_path = out_path.with_suffix(".qc.json")
    qc_path.write_text(json.dumps(qc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(qc, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
