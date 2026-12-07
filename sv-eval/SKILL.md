---
name: sv-eval
description: "One Swedish LLM evaluation suite to rule them all: catalogs 15 Swedish benchmarks across 10 capability pillars, includes a native zero-dependency 30-probe Quick Mode (<60s) for instant sanity checks on any OpenAI-compatible endpoint, and orchestrates native full or quick runs of EuroEval, AstridEval, SV-bench-v2, SuperLim 2.0, SMLB, TT-Text-Judge, and sv-open-data."
---

# `sv-eval` — Unified Swedish LLM Evaluation Suite

One entry point for evaluating language models in Swedish across **10 capability pillars** and **15 benchmarks**, with a built-in **native Quick Mode** (30 deterministic probes, 3 per pillar) for fast sanity checks plus a native orchestrator for full upstream benchmark harnesses. Zero external dependencies (Python 3.9+ stdlib only).

## 10 Capability Pillars & 15 Included Benchmarks

| Pillar | Native Benchmarks in Catalog | Quick-Mode Probes |
| :--- | :--- | :--- |
| **1. Swedish Grammar & Acceptability** | COMPLIN / Swe-BLiMP, EuroEval (`scala-sv`) | BIFF rule, `de`/`dem`, V2 word order |
| **2. Swedish Knowledge & Culture** | Swedish Facts (`liu-nlp/swedish-facts-v1`), AstridEval | Closed-book Swedish literature, parliament, geography |
| **3. Scholastic & Quantitative Reasoning** | Högskoleprovet / SweSAT, EuroEval (`skolprov`), SV-bench-v2 | HP-ORD, formal syllogism, quantitative speed |
| **4. Reading Comprehension & NLI** | SuperLim 2.0, EuroEval (`swerec`, `multi-wiki-qa-sv`), Global-MMLU-sv, Belebele-sv | Swedish entailment, sentiment, grounded extraction |
| **5. Swedish Clinical & Medical** | Swedish Medical Benchmark (SMLB), EuroMedEval (SV) | Acute MI triage, hs-cTn biomarker, Swedish clinical terms |
| **6. Public Sector, Law & Decisions** | SwedishDecisionBench / Myndighetsagenter, `naiss-se/svenska-rl` | 44 § FL appeal deadline, TF offentlighetsprincipen, 12 § FL dröjsmålstalan |
| **7. Grounded Table-RAG & Official Stats** | `sv-open-data` (Kolada API v3 + SCB PxWebAPI 2.0), EuroEval (`ragtruth-sv`) | Real Kolada/SCB ranking, delta arithmetic, missing-row abstention |
| **8. Instruction Following & Klarspråk** | EuroEval (`multi-ifeval-sv`), Svea-Eval | Strict JSON keys, exact bullet count, word-budget constraint |
| **9. Editorial Quality & Anti-Slop** | TT-Text-Judge, Språklint, Svenska Slopdetektor | Compound words (`särskrivning`), anti-translationese, TT capitalization |
| **10. Swedish Safety & Calibration** | Europa-Alignment (SV), Europa-Eval / Reasoning | Harmful refusal + benign medical/legal non-over-refusal |

## Workflow

### 1. Browse the Full Swedish Benchmark Catalog
```bash
python3 scripts/sv_eval.py list
python3 scripts/sv_eval.py list --pillar medical_smlb
```

### 2. Run Native Quick Mode (<60s Sanity Check Across All 10 Pillars)
Works directly against any OpenAI-compatible endpoint (`vLLM`, `Ollama`, `LM Studio`, `OpenAI`, `OpenRouter`, etc.) and automatically strips `<think>...</think>` blocks before grading:

```bash
# Local vLLM or Ollama server
python3 scripts/sv_eval.py quick \
  --base-url http://127.0.0.1:8000/v1 \
  --model naiss-se/hemma-gemma-4-12b-v0.5 \
  --out reports/hemma_gemma4_quick.json

# Ultra-quick 10-probe check (1 probe per pillar) with thinking enabled
python3 scripts/sv_eval.py quick \
  --base-url http://127.0.0.1:8000/v1 \
  --model Qwen/Qwen4-35B-A3B \
  --limit-per-pillar 1 \
  --extra-body '{"chat_template_kwargs":{"enable_thinking":true}}' \
  --out reports/qwen4_ultraquick.json

# Offline self-test of all 30 deterministic graders
python3 scripts/sv_eval.py quick --mock-oracle
```

### 3. Orchestrate Native Upstream Harnesses (`quick` or `full` Mode)
Dispatches directly to installed upstream harnesses (`euroeval`, `astrideval`, `lm_eval`, `smlb`, `tt-text-judge`, `sv-open-data`) without re-implementing their scoring logic:

```bash
# Preview the zero-overlap Flagship suite (6 orthogonal benchmarks covering all 10 pillars, ~2.8-4.5 GPU-h on 1x H200)
python3 scripts/sv_eval.py run --model naiss-se/hemma-gemma-4-12b-v0.5 --preset flagship --mode full

# Preview all 15 benchmarks in quick mode (dry-run default)
python3 scripts/sv_eval.py run --model naiss-se/hemma-gemma-4-12b-v0.5 --mode quick --all

# Execute the Flagship preset natively for all installed harnesses
python3 scripts/sv_eval.py run \
  --model naiss-se/hemma-gemma-4-12b-v0.5 \
  --preset flagship \
  --mode full \
  --execute
```

### 4. Compare Models Side-by-Side
```bash
python3 scripts/sv_eval.py compare reports/base_quick.json reports/hemma_quick.json
```
