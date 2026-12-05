# Native campaign runbook

Commands target `astrid-campaign-v3` in AstridEval 0.3.0. Check the chosen
checkout's `--help`, `docs/campaign-runner.md` and `docs/standardized-workflow.md`
when using another release. Choose a stable absolute checkout path before
planning; do not pull, edit the runner or move the campaign while it is active.

## Set up the source and pinned data

```bash
git clone https://github.com/RenaissanceLabs-EU/AstridEval.git /path/to/AstridEval
cd /path/to/AstridEval
# Select the intended source revision before installing or planning.
git rev-parse HEAD
uv sync --locked --extra inspect
uv run astrid-campaign --help
uv run hf auth login  # if the pinned dataset requires access
uv run astrid-benchmark download
HF_HUB_OFFLINE=1 uv run astrid-benchmark validate
HF_HUB_OFFLINE=1 uv run astrid-benchmark replay
```

The dataset pin is in `benchmarks/dataset-release.json`; use the checkout's
download/validation commands rather than rebuilding questions or copying a
historical bank. Replay checks saved historical evidence, not live model quality.

Use a stable HF cache shared by the runner and native Gym interpreter. If a Gym
import selects a different cache, explicitly set **both** `HF_HOME` and
`HF_HUB_CACHE` to the intended existing cache and its `hub/` subdirectory. Set
`HF_HUB_OFFLINE=1` only after verifying that the pinned revision is cached.

## Prepare the runtime and credentials

The bootstrap requires an explicit source URL for NeMo Gym. Use the URL approved
for this environment, or verify a dedicated existing runtime rather than
reinstalling one used by another live job:

```bash
export ASTRID_GYM_REPOSITORY='https://example.invalid/approved/Gym.git'
export ASTRID_GYM_RUNTIME='/path/to/dedicated-gym'
# Replace the placeholder repository URL before invoking the bootstrap.
./scripts/bootstrap-gym.sh
uv run astrid doctor
export ASTRID_KEY_FILE='/absolute/path/to/existing-single-line-key-file'
```

The recorded Gym pin is v0.7.0 at
`1f8afc71d45fac14872d86fe300374afa2001e7a`, with a separate Python environment.
The bootstrap verifies that pin. The source checkout pins Python 3.13.14.
No local candidate-model GPU weights are needed for hosted inference.

The key file should have mode 600. A `KEY=value` file, multi-key document or
dotenv file is not a native single-line key file. Do not print the credential.
If normalizing an unambiguous supplied key, create an owned mode-600 temporary
file and remove that copy after workers exit; preserve the user's original.
Check whether `ASTRID_API_KEY` is already set because it takes precedence.

Use the **user's actual service** and exact catalog routes. The public NVIDIA
API Catalog and a separately configured Inference Hub need not have identical
IDs, context limits, model artifacts or precision. Do not send the key to a
different host to work around availability or discover alternate credentials.

## Freeze and run

Copy `assets/campaign.example.json` from this skill to a local working config.
Replace its `.invalid` endpoint and candidate placeholder, then set the exact
candidate and supported judge routes from this endpoint's catalog. The current
primary is Qwen 3.8 27B and secondary is Qwen 3.5 397B A17B. The native runner
validates the release's judge contracts and supported route aliases.

The example explicitly uses 16,384 output tokens for candidates and judges.
Upstream's candidate default is 32,768. Select a cap that fits each candidate's
context window with its prompt; record any deliberate differences across models.
The three example acceptance fractions (5% unknown, 10% terminal judge error,
5% candidate error) are operational thresholds to choose before dispatch.
Do not treat them as model-quality claims or widen them after a failure.

Run the plan → smoke → full commands in `SKILL.md`. The full command continues
eligible models only after their complete smoke gates pass.

`plan` writes a frozen campaign; it does not dispatch model requests. `run` sends
candidate and judge requests. The runner owns one campaign lock and isolates
model-local failures. Its exit code is 2 for work needing attention. Inspect
`gates/smoke/` and `gates/full/` instead of equating exit zero or an HTML file with
complete grading. The status command is available once execution creates
`status.json`.

For long jobs, use the environment's durable job mechanism and retain its PID/job
ID, log path and restart command. On macOS, attach `caffeinate` to the benchmark
process if sleep would interrupt it. Do not promise background monitoring from a
terminal command whose execution tool will terminate it at a short timeout.

## Inspect progress and restart

- `status.json`: per-model mode/stage, heartbeat/progress timestamps and counts.
- `logs/{smoke,full}/MODEL/`: stage stdout/stderr; inspect targeted tails.
- `checkpoints/` and `gates/`: stage attempts and evidence-gate decisions.
- `runs/MODE/MODEL/candidates/`: frozen plan, Inspect logs and candidate ledger.
- `runs/MODE/MODEL/judging/`: execution manifest, native ledger, final observations,
  native summary, report and interchange exports.

Compare captured answers, judge calls and saved decisions over time. Local audit
and export work can consume CPU without new API calls. Distinguish that from a
worker with no persisted progress beyond its frozen stall deadline. Status does
not establish exact live request concurrency by itself.

Resume with the same `astrid-campaign run --campaign ...` command after resolving
the underlying condition. A lost response with an uncertain reservation is held;
the standard retry policy does not automatically resubmit it. A durable capture
is reused. Inspect raw requests before resolving an apparent model-name alias;
do not rewrite original response IDs or metadata. Preserve failed attempts.

Audit saved evidence using the original acceptance policy:

```bash
uv run astrid-campaign audit \
  --candidates /path/to/campaign/runs/full/MODEL/candidates \
  --judging /path/to/campaign/runs/full/MODEL/judging \
  --policy /path/to/frozen-acceptance-policy.json \
  --out /path/to/read-only-audit.json
```

The policy file contains just the three fractions from
`campaign.json` → `config.policy`. Write any audit/derived output outside frozen
evidence directories. Treat missing wire captures, conflicting source/identity,
uncertain reservations and exhausted service retries as distinct causes; none
authorizes repeatedly regenerating answers until a favorable score appears.

## Compare and present

Run `scripts/results.py` as shown in `SKILL.md`, once exports are stable and
native audits have been reviewed. It accepts completed saved observation grids
including unknown grades; it rejects missing slots, incompatible datasets or
judge contracts, changed aggregate source and stale native summaries. It writes
`comparison.md` and `comparison.json` to a separate directory and makes no calls.
Use `--score-policy lower` only when that presentation is requested. Its partial
unknown-component handling is exactly the native lower bound.

The comparison helper validates derived score consistency, not every request or
ledger entry. A native audit failure still blocks a publication, even if a score
can be computed. If a model has no completed full export, report its blocked
stage and captured/planned counts separately; do not include a smoke substitute.

Parameter counts and architecture come from the exact published model version.
Endpoint quantization requires deployment metadata for the actual evaluated
route. If that was not recorded, distinguish published BF16/FP8/FP4 variants from
unverified endpoint precision. Do not infer the deployed quantization from a
model name, default config, public NIM card or a quantized file that happens to
exist.

To validate changes to this skill without paid inference, run its unit suite:

```bash
python3 -m unittest discover -s /path/to/astrideval/tests -v
ASTRID_TEST_CHECKOUT=/path/to/AstridEval \
  python3 -m unittest discover -s /path/to/astrideval/tests -v
```

The second command also exercises the real upstream aggregate function with
synthetic runs. Separately run the skill validator from your authoring tools.
