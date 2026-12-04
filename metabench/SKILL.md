---
name: metabench
description: Deterministic, YAML-driven CLI evaluation runner (`metabench <artifact> <suite.yaml>`) that executes reproducible multi-benchmark suites across lm-eval, Inspect, EuroEval, SVEA-Eval, or custom shell commands, emitting SHA-256 fingerprinted JSON receipts, threshold gates, and before/after diffs.
---

# metabench

`scripts/metabench.py` is a lightweight, deterministic evaluation runner driven by plain YAML suite files. Instead of reinventing individual harnesses, it orchestrates existing CLI runners (`lm_eval`, `inspect`, `euroeval`, `svea-eval`, or any Python/shell command) with a pinned seed, extracts scalar metrics deterministically, checks pass thresholds, and writes a reproducible JSON receipt fingerprinted with the suite's SHA-256 hash.

Standard library only (Python 3.9+, zero required dependencies — uses `PyYAML` if present, otherwise its built-in YAML parser).

## Quick start

```bash
# Direct shorthand: metabench <artifact> <suite.yaml>
python3 scripts/metabench.py mlx-community/Qwen2.5-7B-Instruct suites/swedish-and-math-and-code.yaml --dry-run

# Execute a suite and write a reproducible JSON receipt
python3 scripts/metabench.py run openai/gpt-4o-mini suites/swedish-and-math-and-code.yaml --out runs/candidate.json

# Run only a subset of capabilities or benchmark IDs
python3 scripts/metabench.py run ./checkpoints/my-model suites/swedish-and-math-and-code.yaml --only swedish,code --limit 100

# Validate a YAML suite & check which runner binaries are installed
python3 scripts/metabench.py validate suites/swedish-and-math-and-code.yaml

# Compare two model runs (per-benchmark Δ and weighted aggregate Δ)
python3 scripts/metabench.py compare runs/baseline.json runs/candidate.json

# List bundled suites
python3 scripts/metabench.py list-suites
```

## YAML suite format

A suite file declares global determinism defaults (`seed`, `temperature: 0`, `limit`) and a list of benchmarks:

```yaml
name: Swedish, Math & Code Deterministic Suite
version: 1.0
seed: 42

defaults:
  temperature: 0
  limit: 200
  timeout_s: 1800

benchmarks:
  - id: svea-eval
    capability: swedish
    weight: 1.5
    runner: svea
    metric: overall_score
    command: svea-eval --model {artifact} --seed {seed} --limit {limit} --out {out_dir}/results.json
    metric_json_file: results.json
    metric_json_path: overall_score
    pass_threshold: 0.65
```

### Template placeholders

Every `command` supports deterministic substitution for `{artifact}`, `{seed}`, `{limit}`, `{temperature}`, and `{out_dir}`. `METABENCH_SEED`, `PYTHONHASHSEED`, and `METABENCH_ARTIFACT` are also injected into every subprocess environment.

### Deterministic metric extraction

Each benchmark extracts its scalar score via:
1. **`metric_json_file` + `metric_json_path`** (dot-path into a JSON output file in `{out_dir}`),
2. **`metric_json_path`** on JSON printed to stdout, or
3. **`metric_regex`** (first capture group parsed as float from stdout/stderr).

## Bundled suites

- `suites/swedish-and-math-and-code.yaml` — `svea-eval`, `euroeval-sv`, `swedish-medical-benchmark`, `gsm8k-math`, `humaneval-code`.
- `suites/european-sovereign.yaml` — `global-mmlu-eu`, `ifeval-instruction`, `simpleqa-factuality`.

Pair with **[Open Evals Atlas](https://evals.renaissancelabs.eu/)** and the [`benchmark-search`](https://skills.renaissancelabs.eu/skill/benchmark-search/) skill to discover benchmarks and assemble custom YAML suites.
