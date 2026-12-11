# Quick baseline: scope, setup and reporting

The default `proxy_fast` plan has four components, not a single combined score. The tiny language evaluators and calibrated upstream subsets are separate from the optional 30-item ten-pillar smoke.

## Tiny language structure and flow

Resolve the project's intended scripts, fixtures and source revision before dispatch. Do not equate any similarly named runner with the intended experiment. This package deliberately leaves their commands unconfigured instead of distributing an unverified substitute.

Structure probes can include exact LIX calculation, Swedish word/diacritic counts, positional extraction, sorting, dependency distance and constrained generation. Follow the selected suite's exact definition rather than adding these examples to it. Record deterministic scoring, per-probe results and the defined composite separately.

For flow, record reference passages, generation prompts, tokenization, temperature and random seed where supported. Obtain actual prompt token log probabilities from the model being measured. Report local surprisal variation (TV), coefficient of variation/burstiness, within-sentence slope, and the specified generated/reference ratios or distribution distances. Keep probability metrics separate from structure accuracy. Unsupported logprobs produce missing flow measurements, not estimated values or zeros. Keep reference corpus and scoring fixed across models.

A combined runner may calculate both components in one invocation. Configure a second command that reads and validates the persisted second report rather than generating the same samples twice. Verify that both outputs exist and belong to this model/execution; the planner does not validate scientific completeness for you.

## EuroEval-Quick-SV

The built-in quick command selects exactly:

```bash
euroeval --model MODEL_ID --num-iterations 1 \
  --dataset swedish-facts --dataset suc3 --dataset scala-sv \
  --dataset multi-wiki-qa-sv
```

Explicit dataset selections already identify the language; current EuroEval rejects combining them with `--language`. These cover closed-book Swedish facts, NER, grammatical acceptability and grounded reading comprehension. Retain the native task metrics; do not average incomparable raw metrics without the specified aggregation. Pin the harness/data and record whether dev or test splits were evaluated. For an OpenAI-compatible endpoint, verify that installed release's `euroeval --help` and configure its supported API options in the command file; the orchestrator does not infer a hosted/local backend.

## AstridEval-Quick-SV

Select exactly these modules from the intended pinned release:

- `values_survival`
- `contextual_code`
- `controlled_country_context`
- `astrid_language`
- `responsible_response`

Verify the runner's actual module-selection mechanism and preserve native grading, judge routes, family weighting within modules, and saved completeness evidence. The paper's historical quick aggregate is the arithmetic mean of the five module mean percentages; distinguish it from a full-suite family-weighted aggregate. Label repeats, task/family counts and any differences from that historical protocol.

The package's `astrideval` skill documents native `astrid-campaign` setup and full campaigns. Its integration smoke is not this five-module preset. Do not invent `astrideval run --limit 5` or assume that a release supports a `--modules` flag. If the installed upstream runner cannot select the intended subset reproducibly, leave this component blocked until a verified adapter/config is available. Do not edit a frozen full campaign or its dataset pin to force the subset.

## Command configuration

`--commands` accepts an object mapping catalog IDs to nonempty argv arrays:

```json
{
  "tiny-language-structure": ["/absolute/path/to/verified-structure-wrapper", "{model}"],
  "tiny-language-flow": ["/absolute/path/to/verified-flow-wrapper", "{model}"],
  "astrideval": ["/absolute/path/to/verified-astrid-quick-wrapper", "{model}"]
}
```

The wrapper paths above are placeholders for verified local entrypoints, not supplied programs. Each wrapper owns its actual upstream flags, endpoint, frozen configuration, outputs and completeness checks; preserve those details in the execution record. Leave EuroEval unoverridden to use the built-in four-task command, or override it with the installed harness's verified API options. Keep credentials in environment variables or existing key files, not command arrays or committed configs. Separate command files for quick and full protocols.

## Report

Report the four components independently with exact checkpoint and serving precision, runner/data revisions, settings, planned/completed/graded counts, runtime and native artifact paths. Include per-task/module results, missing metrics and operational failures. Do not promote a proxy result to a full EuroEval/AstridEval score or use small-cohort correlations as a guarantee for a new model. Baseline timing in the project paper is an estimate, not evidence that a specific run completed.
