# Full and domain-specific evaluations

Choose full evaluation explicitly. Start with the quick baseline for ordinary checkpoint checks; expand for comprehensive comparisons and release qualification. Keep its result separate from the full evaluation.

## Full EuroEval Swedish

Pin the installed harness/data and inspect its native plan/help:

```bash
euroeval --help
euroeval --model MODEL_ID --language sv --evaluate-test-split
```

The catalog's full command selects the full Swedish suite supported by that pinned release. Verify the actual task list and official repeat/scoring defaults; the number of tasks can differ by release. Configure supported API/serving options if using an existing endpoint. Preserve native output files and per-task metrics. Do not silently carry the quick subset's one-iteration setting into a claimed standard full run.

## Full AstridEval

Follow the `astrideval` skill in this repository (`../astrideval/SKILL.md` relative to the sv-eval folder) and its `references/runbook.md`. Pin the source/dataset release and configure the exact endpoint, candidate and both judge routes first. From the prepared AstridEval checkout:

```bash
uv run astrid-campaign plan --config /path/to/full-config.json --out /path/to/full-campaign
uv run astrid-campaign run --campaign /path/to/full-campaign --smoke-only
uv run astrid-campaign run --campaign /path/to/full-campaign
uv run astrid-campaign status --campaign /path/to/full-campaign
```

The full `astrid-v1.1` protocol documented by that skill is 1,330 tasks, 602 families and three repeats (3,990 candidate responses per model). Verify these against the chosen release. Both candidate collection and native judging/export must finish; a live server, captured answers alone or an HTML report is not complete evaluation. Reuse the same frozen campaign for resumption and keep missing/unknown grades and native bounds visible.

After preparing the campaign, the full command-file entry can invoke it:

```json
{
  "astrideval": ["uv", "run", "--directory", "/path/to/AstridEval", "astrid-campaign", "run", "--campaign", "/path/to/full-campaign"]
}
```

## Orchestrator selections

```bash
# Preview full core suite (EuroEval, AstridEval, open-data).
python3 scripts/sv_eval.py run --model MODEL_ID --mode full --preset core \
  --commands /path/to/full-commands.json --out reports/full-plan.json

# Preview a wider catalog selection (add --execute only to a fully configured plan).
python3 scripts/sv_eval.py run --model MODEL_ID --mode full --preset flagship \
  --commands /path/to/full-commands.json
python3 scripts/sv_eval.py run --model MODEL_ID --mode full --preset medical_public \
  --commands /path/to/full-commands.json

# Restrict explicitly to full EuroEval and AstridEval.
python3 scripts/sv_eval.py run --model MODEL_ID --mode full \
  --benchmarks euroeval-sv,astrideval --commands /path/to/full-commands.json
```

Domain presets include SMLB, SwedishDecisionBench, open-data and editorial evaluations. Treat their catalog commands as integration starting points: resolve the correct checkout, dependencies, datasets and native result paths. The open-data catalog command builds a dataset; it does not by itself generate model answers or score them. Override it with the verified complete evaluation command before claiming coverage. Likewise, TT-Text-Judge needs actual candidate outputs. An executable found in PATH is not proof of correct data, full coverage or comparable scoring.

Historical GPU-hour estimates in catalog labels depend on model, hardware, context, repeats, judges and parallelism. Estimate resources for the actual campaign; do not automatically start the larger suites after a baseline passes.
