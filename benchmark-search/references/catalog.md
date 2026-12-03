# Catalog schema, coverage and extension

## Sources

| Source ID | Primary registry | What is indexed | Metadata license |
|---|---|---|---|
| lm-eval | https://github.com/EleutherAI/lm-evaluation-harness | Named YAML tasks and groups, including inherited local config fields | MIT |
| inspect | https://github.com/UKGovernmentBEIS/inspect_evals | Tasks in eval.yaml, descriptions, sample counts, baseline metric labels, published README command examples | MIT |
| lmms-eval | https://github.com/EvolvingLMMs-Lab/lmms-eval | Named multimodal YAML tasks and groups | Apache-2.0 for task code |
| mteb | https://github.com/embeddings-benchmark/mteb | Literal TaskMetadata declarations, including language, modality, dataset revision, license and primary metric | Apache-2.0 |
| helm | https://github.com/stanford-crfm/helm | Scenario classes with literal names, descriptions and tags | Apache-2.0 |
| opencompass | https://github.com/open-compass/opencompass | Static dataset configurations; each config remains a distinct implementation | Apache-2.0 |
| papers-with-code | https://huggingface.co/datasets/pwc-archive/evaluation-tables | Unique task/dataset leaderboard entries, enriched from the archived dataset metadata | CC-BY-SA-4.0 |
| renaissance-curated | Primary references inside each record | Authored descriptions of FACTS Grounding, FActScore, FaithBench, RAGTruth and HaluEval | MIT metadata; dataset rights remain separate |
| benchmarks-ml | https://benchmarks.ml/benchmarks.json and https://evals.ml/evals.json | Union of the general ML index and its AI-safety subset, preserving types and memberships | Not specified by inspected sources |

The archive's provenance and license are documented at
https://github.com/paperswithcode/paperswithcode-data. It contributes broad historical
coverage beyond language models, not current leaderboard scores. We intentionally
exclude model result rows: a score without a comparable protocol would be misleading.

This catalog has no fixed worldwide denominator. Proprietary evaluations, recent
papers not in a registry, obscure regional benchmarks, private holdouts and dynamic
registrations may be missing. Do not equate record count with unique benchmark count.
When a search misses, try related terms and missing-metadata fallbacks, then inspect
current primary papers/repositories and import verified records.

### Extraction limits

YAML parsing is a deliberately bounded metadata reader, not a full YAML evaluator.
It reads root scalar/list/block fields and metric names, resolves local includes
inside the source root, and preserves include warnings. Jinja-generated task names,
custom functions and dynamic tags are not executed. Parent scalar fields are
overridden by child fields. A full merged protocol hash is retained separately from
the direct config content hash. A task's metrics are the declared metric list, not
proof that the scorer is correct.

MTEB fields derived through helper calls or variables may be absent. HELM scenarios
are not runnable evaluation protocols until paired with run specifications.
OpenCompass uses executable Python configuration, so literal extraction leaves
computed settings unresolved. Inspect metric labels may describe human-baseline
metadata rather than the implementation scorer. Sample counts belong to the named
task declaration and can change with runtime options.

Neither a framework's license nor this metadata's license determines permission to
download or run a benchmark dataset. `dataset_license: null` means unknown. Preserve
upstream attribution and check the dataset's own primary terms when needed.

## Record schema (version 1)

- `id`: stable source-qualified key; implementation IDs normally retain the source path.
- `source`, `source_url`, `source_path`, `source_revision`: provenance. Active GitHub
  links pin the revision used to build the snapshot.
- `name`, optional `task_name`, `family_hint`, `aliases`: discovery labels. A family
  hint is a diversity heuristic, never verified entity identity.
- `kind`: benchmark, implementation, suite, scenario, candidate, dataset, leaderboard,
  environment or arena. The paired catalogs' original type is also in `catalog_type`.
- `description`, `tasks`, `metrics`, `metrics_basis`: source-declared discovery fields.
- `languages`, `modalities`: explicit source metadata. Language codes are normalized;
  undeclared languages remain absent. Codes not in the built-in alias map are retained.
- `domains`, `inferred_languages`, `inferred_modalities`: derived heuristics, visibly
  separate from explicit metadata. Domain filtering always uses heuristic tags.
- `dataset_ids`, `dataset_license`, `splits`, optional `num_samples`: declared fields,
  with no silent guessing of missing values.
- `protocol`: extracted version/output/few-shot/revision information and unresolved items.
- `commands`: objects with template, status and evidence URL; never auto-executed.
- `paper_urls`, `links`: primary references where available; archived links may be dead.
- `metadata_license`: license of the source metadata, distinct from dataset license.
- `evaluation`: optional purpose profile with capabilities, generator/detector target,
  use cases, family grouping, caveats, verification date, evidence URLs and metadata
  basis. Editorial profiles are separate from upstream declarations. Generic fallback
  purpose inference is explicitly labeled heuristic.
- `recommended_metrics`: editorial reporting suggestions, distinct from the source's
  declared `metrics`. Empty declared metrics remain unknown.
- `content_sha256`, optional `protocol_sha256`: extracted source content checksums.
- `retrieved_at`, `source_snapshot_sha256`, `source_is_archive`: added when indexing.

Each source has a compressed JSONL snapshot and JSON manifest. Manifests carry record
counts, retrieval time, source revision where applicable, archive/input hashes,
coverage limits and metadata license. Snapshot checksums and row counts are verified
before rebuilding. Source-scoped IDs prevent silently merging unrelated protocols.

The SQLite database has `benchmarks` (record JSON plus indexed core columns), `facets`
(rid, field, value), `sources` (source manifest JSON), `meta`, and an FTS5 `search` table.
`rid` is local to a build; use `id` in saved plans. The CLI's SQL interface denies
writes, attachment, extension loading and pragmas; it limits output to 1000 rows and
execution to approximately ten seconds.
Database schema version 3 includes evaluation-capability, target and catalog-membership
facets and a purpose-profile digest. Old databases are rebuilt from their original source directories automatically;
missing original directories produce an actionable error rather than dropping custom data.

The paired web catalogs are secondary discovery sources, not verified implementations.
All 394 evals.ml rows were exact copies of benchmarks.ml rows at retrieval. The importer
unions exact JSON records once and records both `catalog_memberships`; conflicting rows
stay distinct. Catalog IDs include a row-content hash so metadata revisions are explicit.
The input JSON hashes and row counts are in the source manifest. Original types, metric
labels, declared modality strings and year are retained. A generic multimodal label
does not imply a particular image/audio/video combination, and no language is assumed.
Primary links are in `links`; entries without one remain visibly incomplete. The
catalog pages/JSON did not declare a metadata license, so these rows are labeled
`not-specified` rather than MIT. `refresh --source benchmarks-ml` refreshes both sites.

## Add a missing benchmark

Supply one JSON object per line. A new source name keeps provenance independent:

```json
{"key":"example-v1","name":"Example benchmark v1","description":"Description of the capability actually tested.","source_url":"https://example.org/benchmark","kind":"benchmark","tasks":["reasoning"],"languages":["sv"],"modalities":["text"],"metrics":["accuracy"],"splits":["test"],"dataset_license":null,"metadata_license":"unknown","protocol":{"version":"1"},"commands":[]}
```

```bash
python3 scripts/benchmarks.py import /path/verified-benchmarks.jsonl --source local-lab
```

Only import sourced metadata; use `kind: candidate` for an unverified lead, then
filter it explicitly. New records do not become verified because they were imported.
Duplicate IDs or malformed fields fail the import. For a permanent built-in source,
add an adapter in `scripts/registry_sources.py`, a source spec, and parser fixtures.
Do not replace an active snapshot with an empty parse.

## MCP configuration

Example for an MCP client that accepts a `mcpServers` configuration:

```json
{
  "mcpServers": {
    "renaissance-benchmarks": {
      "command": "python3",
      "args": ["/ABSOLUTE/PATH/benchmark-search/scripts/benchmarks.py", "--db", "/ABSOLUTE/PATH/benchmarks.db", "mcp"]
    }
  }
}
```

Tools: `search_benchmarks`, `get_benchmark`, `benchmark_stats`, `plan_evaluation`,
`route_benchmarks`. The stdio server speaks newline-delimited JSON-RPC, advertises MCP
protocol 2024-11-05, and writes only protocol messages to stdout. Tools are read-only;
first startup may build the local metadata index. To use optional dense retrieval
through MCP, run the server with a Python environment containing numpy and model2vec
and build the matching vector index first. This example does not alter any client
configuration automatically.
Restart a running MCP server after replacing its database with a refreshed build.

## Routing design and validation

The typed envelope, hierarchical domain branches and multi-branch retrieval are
adapted conceptually from Birger Moëll's
[One Model to Rule Them All](https://renaissancelabs-eu.github.io/one-model-to-rule-them-all/).
The linked implementation's classifiers and model-routing calibration are not reused:
model selection and benchmark selection have different labels and error costs.

Known model-interface incompatibilities are handled before domain branching. The
branch selector uses query domain cues and reciprocal-rank votes over candidates,
keeps several plausible branches, and diversifies results by upstream family hint.
Unknown compatibility is explicit and can be excluded with strict types. This is
an explainable retrieval heuristic, not a trained or calibrated suitability model.

Optional hybrid ranking uses local model2vec embeddings and BM25 reciprocal-rank
fusion (k=60). The default multilingual encoder is
https://huggingface.co/minishlab/potion-multilingual-128M. Vector snapshots contain
the source-manifest fingerprint, model name and dimensions and load without pickle.
Refreshing the catalog invalidates old vectors. Dense similarity thresholds are
user-adjustable, uncalibrated cutoffs. The implementation reports candidate windows
and does not claim logarithmic full-catalog dense search.

Run `python3 -m unittest discover -s tests -v` for parser, retrieval, filtering,
failure-preservation, read-only SQL and MCP protocol checks. These establish software
behavior, not calibrated benchmark suitability or comprehensive catalog recall.
