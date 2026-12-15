# Renaissance Labs Taxonomy Routing

Use this reference after `renaissance-skill-finder` loads when a request is
ambiguous, taxonomy-only, or spans multiple lanes. Always query the live catalog
(`https://skills.renaissancelabs.eu/skills.json`) before naming a specific skill
slug to install.

## Stable Catalog Lanes

### Evaluation & Trust
Benchmark discovery across registries and Papers with Code, lean evaluation
runners (`lm-eval`, `EuroEval`), Swedish LLM evaluations (`AstridEval`, quick
Swedish baselines, `TT-språket` LLM-as-judge), pre-training and post-training
dataset quality scoring, multilingual grammar quality auditing, RL/Harbor/Lean
grader integrity auditing, zero-GPU tokenizer fertility and embedding probes,
and LoRA adapter weight-delta subspace analysis.

### Data & Hub
Local metadata search across the full Hugging Face Hub (public datasets,
public models, and organisations/publishers) without downloading weights or
datasets; live official national and municipal statistics ingestion from Nordic
and open government APIs (Sweden SCB/Kolada, Norway SSB, Denmark StatBank) into
Python-verified SFT, RLVR, and Table-RAG datasets; demographically grounded
NeMo Data Designer synthetic persona generation.

### Agent Skill
Cross-cutting lab workflows: pre-publication scientific rigor, provenance, and
OPSEC audit gates before publishing papers, cards, repos, or decks; local
open-weight LLM fine-tuning on Apple Silicon Macs (MLX QLoRA, assistant-only
loss masking, micro-evals, Hugging Face export); and live catalog routing via
`renaissance-skill-finder`.

### Compute & Community
Donating idle GPU compute (Docker workstations or rootless Apptainer + SLURM
HPC clusters) to open AI evaluation with hard GPU-hour budget caps and
isolation audits.

### Media & Teaching
Code-driven narrated explainer videos in English or Swedish: structured script,
sentence-level TTS timing alignment, Remotion React/SVG scenes, and captioned
1080p MP4 rendering with `.srt` subtitles and chapters.

## Matching Heuristic

1. Check whether the request names a specific tool, registry, or data source
   (e.g., `EuroEval`, `AstridEval`, `TT-språket`, `SCB`, `Kolada`, `SSB`,
   `StatBank`, `Hugging Face`, `Harbor`, `Lean`, `MLX`, `Remotion`, `NeMo`).
   If so, query `scripts/find_renaissance_skill.py --query "<terms>"` directly.
2. If the request is goal-oriented rather than tool-specific (e.g., "how should
   I evaluate my Swedish model?" or "check if my RL benchmark has reward
   hacking"), map it to one of the five lanes above and query with 2–3 domain
   keywords.
3. Distinguish overlapping skills by scope:
   - **Finding** benchmarks vs. **running** benchmarks (`benchmark-search` vs.
     `metabench` / `sv-eval` / `astrideval`).
   - **General** dataset quality vs. **multilingual** grammar/quality scoring
     (`dataset-quality` vs. `multilingual-dataset-quality`).
   - **Swedish-only** open statistics vs. **multi-country Nordic/open**
     statistics (`sv-open-data` vs. `open-data`).
   - **Hugging Face** datasets vs. models vs. publishers (`hf-dataset-search`
     vs. `hf-model-search` vs. `hf-people-search`).
4. If no strong match appears in the live catalog, say so clearly and continue
   with general assistance.
