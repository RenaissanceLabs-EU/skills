# Benchmark metadata attribution

The skill's original Python code and instructions are MIT licensed under the repository
LICENSE. Source-derived metadata in `sources/` retains the upstream licenses below;
it is not relicensed as MIT. Corresponding license texts are in `references/licenses/`.
Each record and source manifest records its metadata license and provenance.

The `renaissance-curated` supplement and `curated-evaluations.json` are original
Renaissance Labs metadata under MIT, referencing primary publications and repositories.
Their descriptions, purpose profiles and metric recommendations do not redistribute
benchmark datasets or grant rights to the underlying data. These profiles distinguish
generator evaluation from detector/judge evaluation; recommendations are editorial.

The paired https://benchmarks.ml/ and https://evals.ml/ JSON catalogs are secondary
discovery sources. No metadata license was declared in the inspected pages/JSON;
their records are labeled `not-specified`, not relicensed as MIT. Exact duplicate
rows are unioned, types and source memberships are retained, and primary links are
preserved where supplied. Dataset licenses remain unknown unless separately verified.

- **EleutherAI LM Evaluation Harness** — Copyright (c) 2020 EleutherAI. MIT.
  https://github.com/EleutherAI/lm-evaluation-harness
- **Inspect Evals** — Copyright (c) 2024 UK AI Security Institute. MIT.
  https://github.com/UKGovernmentBEIS/inspect_evals
- **LMMS-Eval** — Copyright (c) 2025 LMMs-Lab. Task code and metadata are covered
  by Apache-2.0; the upstream pipeline also includes MIT-licensed code.
  https://github.com/EvolvingLMMs-Lab/lmms-eval
- **MTEB** — Apache-2.0. https://github.com/embeddings-benchmark/mteb
- **HELM** — Apache-2.0. https://github.com/stanford-crfm/helm
- **OpenCompass** — Apache-2.0. https://github.com/open-compass/opencompass
- **Papers with Code archived data** — CC-BY-SA-4.0.
  https://github.com/paperswithcode/paperswithcode-data
  https://huggingface.co/datasets/pwc-archive/evaluation-tables
  https://huggingface.co/datasets/pwc-archive/datasets
  License: https://creativecommons.org/licenses/by-sa/4.0/

Changes made to source metadata: static field extraction, source-scoped identifiers,
text normalization and truncation, language-code normalization, heuristic capability
tags, selective dataset-description enrichment, task/dataset deduplication in the
archive, and omission of leaderboard model-result rows. The adapted Papers with Code
snapshot is distributed under CC-BY-SA-4.0. Retain attribution and share-alike terms
when redistributing adaptations of that snapshot. Dataset contents are not bundled;
their licenses and access terms are separate from metadata licenses.

Routing architecture inspiration: Birger Moëll, *One Model to Rule Them All*,
Renaissance Labs, November 2026.
https://renaissancelabs-eu.github.io/one-model-to-rule-them-all/
