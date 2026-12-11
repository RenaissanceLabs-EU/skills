---
name: sv-eval
description: Evaluate Swedish language models with a quick baseline covering tiny language structure, tiny language flow, EuroEval-Quick-SV and AstridEval-Quick-SV. Plan and run verified native harnesses, retain separate scores and coverage, and expand to full benchmarks when requested.
---

# Swedish model evaluation

Use the **four-part quick baseline by default** for a new checkpoint, regression check or an unqualified request to evaluate a Swedish model. Keep the four results separate:

| Component | Baseline scope |
|---|---|
| Tiny language structure | Short deterministic text-structure and constraint probes; record the exact suite/version and item count. |
| Tiny language flow | Token-surprisal variation, burstiness, within-sentence trends and generated/reference distances on pinned Swedish passages. |
| EuroEval-Quick-SV | `swedish-facts`, `suc3`, `scala-sv`, `multi-wiki-qa-sv`; one iteration. |
| AstridEval-Quick-SV | `values_survival`, `contextual_code`, `controlled_country_context`, `astrid_language`, `responsible_response`; retain native grading and the intended module aggregation. |

Read [references/baseline.md](references/baseline.md) for runner selection, command configuration and reporting. The catalog plans these components; the package does not bundle the tiny structure/flow evaluators or a validated AstridEval five-module selector. Resolve the intended versioned implementations before running. A combined structure/flow runner may provide both reports, but run it once and record that sharing explicitly.

Do not infer the intended suite from a similar name such as StructProxy, tokenizer fertility or a generic “quick” command. Verify the paper/project's actual fixtures and scoring. An arbitrary `--limit`, an integration smoke, and this calibrated baseline are different experiments. If a required runner is unavailable, report that component as blocked; do not silently substitute another suite or a full run.

## Plan, then execute the baseline

From this skill folder:

```bash
# Default: four-part quick baseline, with no model requests.
python3 scripts/sv_eval.py run --model MODEL_ID --out reports/baseline-plan.json

# After resolving each runner and recording its exact argv in a local JSON file:
python3 scripts/sv_eval.py run --model MODEL_ID --preset proxy_fast \
  --commands /path/to/verified-baseline-commands.json --out reports/baseline-plan.json
python3 scripts/sv_eval.py run --model MODEL_ID --preset proxy_fast \
  --commands /path/to/verified-baseline-commands.json --execute \
  --out reports/baseline-execution.json
```

The command file maps benchmark IDs to argv arrays; `{model}` inside an argument is replaced literally. Execution uses no shell. Preflight checks every selected command before any starts and stops on a nonzero exit. `NEEDS_CONFIG` is intentional for runners whose CLI/selection has not been verified. Successful process exit still requires inspection of the native result files, planned/captured/graded counts and missing metrics.

A request to run the baseline authorizes its candidate and judge calls within that scope; ordinary setup does not require repeated permission prompts. Match the exact model/version, endpoint, judge routes, precision, context/token limits and concurrency before dispatch. Preserve active jobs and saved evidence; do not alter training checkpoints or serving precision just to make an evaluation run. Diagnose incompatibilities and record any explicitly chosen export or configuration separately.

## Optional integration smoke

The existing built-in 30-probe smoke covers ten capability pillars and has deterministic Python graders. Use it to check the endpoint/parser; report its score as smoke only, separately from the baseline.

```bash
python3 scripts/sv_eval.py quick --base-url http://127.0.0.1:8000/v1 \
  --model MODEL_ID --out reports/smoke.json
python3 scripts/sv_eval.py quick --mock-oracle
```

For reasoning models, configure the endpoint's reasoning parser and sufficient output budget; inspect truncations and empty final content. Do not retry unfavorable answers or change settings during a comparison. The smoke's `compare` command compares only that smoke report format.

## Larger evaluations on request

Use full runs for release qualification, leaderboard reporting, close rankings or an explicit request for comprehensive coverage. Passing the baseline does not automatically authorize or launch them. Read [references/full-runs.md](references/full-runs.md) for full EuroEval, native AstridEval campaigns and optional domain suites.

```bash
# Explicit full core suite: EuroEval + AstridEval + grounded open-data evaluation.
python3 scripts/sv_eval.py run --model MODEL_ID --mode full --preset core \
  --commands /path/to/verified-full-commands.json --out reports/full-plan.json
# Add --execute after inspecting the native plan and resource requirements.
```

Use `list` to inspect the catalog and `--benchmarks` for a specific selection. Keep source/dataset revisions, generation settings, judge configuration, checkpoint identity, deployment precision, runtime and result paths with every comparison. Do not turn missing/failed infrastructure into a model-quality zero or infer full benchmark scores from proxy correlations. Paper timing estimates exclude queueing, loading, compilation and judging overhead and are not runtime promises.
