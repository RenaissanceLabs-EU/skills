# skills

Agent skills from Renaissance Labs. Each folder is one self-contained skill: a `SKILL.md`
with instructions for the agent, plus any scripts it needs.

| Skill | What it does |
|---|---|
| [training-strategy](training-strategy/) | Select a baseline and algorithm from the task, labels, reward evidence and GPU budget. |
| [synthetic-training-data](synthetic-training-data/) | Generate grouped extraction, arithmetic, contrastive and preference fixtures offline. |
| [astrideval](astrideval/) | Run and safely resume AstridEval smoke/full campaigns through the native runner; audit saved evidence and export every category with source-checked family weighting, coverage and optional lower-bound scores. |
| [benchmark-search](benchmark-search/) | Search 35,352 records across evaluation registries, benchmarks.ml/evals.ml and a primary-source supplement, with offline SQLite/BM25, multilingual vectors, evaluation-purpose ranking, generator/detector distinctions, typed routing, suite planning and a read-only MCP server. Preserves configurations, suites and catalog entry types; source metadata retains upstream terms. |
| [metabench](metabench/) | Lean runner and native result-file reader for `lm-eval` (general) and `EuroEval` (Swedish/European): takes one Hugging Face model ID and a plain JSON benchmark list, runs both harnesses, and builds one table directly from their own result files with harness versions beside it. |
| [hf-dataset-search](hf-dataset-search/) | Search metadata for every public dataset on the Hugging Face Hub from a local index: by meaning, by keyword and by structured filters, without downloading any dataset. The index is published as [RenaissanceLabsEU/hf-metadataset](https://huggingface.co/datasets/RenaissanceLabsEU/hf-metadataset); `hfmeta.py pull` fetches it. |
| [dataset-quality](dataset-quality/) | Evaluate LLM pre-training and post-training datasets (raw text, SFT/chat/CoT, preference/DPO, and RL tasks) across schema, exact & MinHash LSH dedup, Gopher/FineWeb heuristics, zlib density, diversity, PII/secrets, and train/eval contamination, emitting a 0–100 score and JSON receipt. |
| [multilingual-dataset-quality](multilingual-dataset-quality/) | Score local or Hugging Face datasets (0–100 + A–F grade + written reason) by combining `dataset-quality`, COMPLIN-inspired per-language orthographic/grammatical rubrics across 27 languages, and OpenEuroLLM `propella-annotations` dimensions. Powers [Open Data Atlas](https://data.renaissancelabs.eu/quality/). |
| [lora-subspace](lora-subspace/) | Analyze weight-delta (LoRA) subspace convergence and layer localization across independent adapters of a base model using exact low-rank SVD, Grassmann principal angles, and random-baseline enrichment (no PyTorch or GPU needed). |
| [language-probe](language-probe/) | Zero-GPU language-readiness probe for Hugging Face base models: tokenizer fertility, parity vs. English, sub-character fragmentation, and HTTP range-fetched input-embedding norm/isotropy diagnostics, plus Spearman correlation against benchmark scores. |
| [grader-audit](grader-audit/) | Audit RL environments (Harbor or Lean) for split leaks, oracle pass rates, grader crashes on malformed inputs, trivial-reply reward floors, and Lean vacuity/cheat resistance, emitting a JSON Grader Integrity Receipt. |
| [hf-model-search](hf-model-search/) | The same for every public model: filter by task, language, size, license and lineage (fine-tunes, quantizations, adapters of a base model). Published as [RenaissanceLabsEU/hf-models-metadataset](https://huggingface.co/datasets/RenaissanceLabsEU/hf-models-metadataset). |
| [hf-people-search](hf-people-search/) | Organisations and contributors on the Hub: who publishes what, how much, under which licenses, and public organisation memberships. Individuals appear as handles and counters only. The data is kept in a private dataset (`RenaissanceLabsEU/hf-people-metadataset`), so the script builds it locally from the public models and datasets indexes. |
| [train-at-home](train-at-home/) | Fine-tune open-weight LLMs (1B–32B) locally on Apple Silicon Macs (16–128 GB unified memory) using 4-bit MLX QLoRA, assistant-only loss masking, fast before/after micro-evals, `caffeinate`-protected overnight runs, and clean LoRA + fused weight export to Hugging Face. |
| [nemotron-personas-builder](nemotron-personas-builder/) | Reproducible workflow and zero-dependency CLI (`scripts/personas_cli.py`) for building demographically grounded NeMo Data Designer persona datasets (with Swedish SCB and Norwegian SSB presets), auditing statistical coherence and name realism, generating blind native-speaker model vibe-check packs, and exporting RL rollout user-simulator seeds. |
| [tt-text-judge](tt-text-judge/) | Traceable LLM-as-judge evaluator for Swedish text quality against the 30 editorial writing rules of [TT-språket](https://tt-spraket.tt.se/category/skrivregler/): deterministic 0–100 score across six weighted dimensions, regex preflight hints, verbatim evidence verification, 2–5 run ensembles, and human calibration (MAE, RMSE, bias, Pearson *r*). |
| [sv-open-data](sv-open-data/) | Zero-dependency clients for Kolada API v3 (290 Swedish municipalities, 21 regions, ~6,000 KPIs) and SCB PxWebAPI 2.0 (CC0) plus a dataset builder that generates 100% Python-verified Swedish SFT, GRPO/RLVR, and grounded table-RAG datasets with provenance and QC reports. |
| [sv-eval](sv-eval/) | Quick baseline for Swedish models: tiny language structure and flow, four-task EuroEval-Quick-SV and five-module AstridEval-Quick-SV; verified native command planning, optional endpoint smoke and explicit full-suite instructions. |
| [explainer-video](explainer-video/) | Narrated explainer videos made entirely in code, in English or Swedish: `script.json` holds the narration, a voice (local Kokoro or Supertonic, macOS `say`, or ElevenLabs) reads it and writes the start and end of every sentence, and React/SVG scenes in Remotion are cued from those timings. Ships a tested starter project, review stills, a speech-recognition check of the voice, a memory-guarded render, `.srt` captions and chapters. |
| [volunteer-gpu](volunteer-gpu/) | Donate idle GPU compute (Docker workstations or rootless Apptainer + SLURM HPC clusters) to open AI evaluation, featuring a complete active path for [Dan Saattrup Smart](https://labs.renaissancelabs.eu/people/dan-saattrup-smart/)'s [EuroEval](https://euroeval.com/) Volunteer Worker (hard GPU-hour budget caps, strict container isolation, WAF-safe broker setup) and a zero-dependency helper CLI for humans and agents. |
| [open-data](open-data/) | Multilingual zero-dependency open government statistics CLI launching with Sweden (Kolada API v3 + SCB PxWebAPI 2.0, CC0), Denmark (Danmarks Statistik StatBank API v1), and Norway (SSB PxWebAPI 2.0, NLOD/CC-BY 4.0) — extensible to all countries — generating 100% Python-verified RLVR and grounded Table-RAG datasets with provenance and QC receipts. |
| [renaissance-skill-finder](renaissance-skill-finder/) | Meta-skill and live catalog router for [skills.renaissancelabs.eu](https://skills.renaissancelabs.eu/): queries the live `skills.json` directory with a zero-dependency Python CLI, ranks matching skills across all lanes, and recommends install commands only after explicit user approval. |

Site: https://skills.renaissancelabs.eu (built into `docs/` with `python3 tools/build.py`).

## Install

For Claude Code, link or copy a skill folder into `~/.claude/skills/`:

```bash
git clone https://github.com/RenaissanceLabs-EU/skills.git
for s in astrideval hf-dataset-search hf-model-search hf-people-search grader-audit dataset-quality multilingual-dataset-quality lora-subspace benchmark-search language-probe train-at-home nemotron-personas-builder tt-text-judge sv-open-data sv-eval metabench explainer-video volunteer-gpu open-data renaissance-skill-finder; do
  ln -s "$PWD/skills/$s" ~/.claude/skills/$s
done
```

Other agents can use a skill by reading its `SKILL.md`.

## License

Code is MIT. See [LICENSE](LICENSE). Bundled benchmark metadata retains upstream
licenses, including CC-BY-SA-4.0 for the Papers with Code archive; see
[benchmark-search/assets/NOTICE.md](benchmark-search/assets/NOTICE.md).
