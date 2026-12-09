---
name: public-release-check
description: "Pre-publication scientific rigor, provenance, and OPSEC audit gate. Always trigger before publishing externally — papers, Hugging Face model/dataset cards, slide decks, websites, blog posts, or releases — to ensure every claim about models, checkpoints, benchmarks, compute, and training data is verified, accurately scoped, openly licensed, and free of unverified claims or internal leaks."
---

# `public-release-check` — Pre-Publication Scientific & Release Audit Gate

A mandatory pre-publication gate for open-science AI releases (Hugging Face model and dataset cards, technical reports, slide decks, websites, GitHub/GitLab releases, and public posts). Do not publish until all `FAIL` items are resolved and every quantitative claim traces back to a verified artifact from the exact released checkpoint.

## Quick Automated Pre-Scan

Run the bundled zero-dependency Python linter on any file or directory before publishing:

```bash
python3 scripts/audit_release.py <path-or-dir>
```

The linter catches mechanical blockers (HPC/OPSEC leaks, license mismatches, unqualified superlatives, missing provenance/acknowledgments). Then complete the **8-Gate Scientific Audit** below — automation alone cannot verify whether a number matches the uploaded checkpoint.

---

## The 8-Gate Scientific & Release Audit

### Gate 1 — Verified & Accurately Scoped Claims
- [ ] Every benchmark score, delta, win rate, or throughput (`tok/s`, speedup) traces directly to a saved evaluation log or artifact from the **exact checkpoint** being released.
- [ ] Every comparative claim ("#1", "highest", "SOTA", "outperforms") states the **exact scope**: benchmark & version, subset/language, shot setting (`0-shot` vs `few-shot`), parameter class, and comparison set.
- [ ] Never extrapolate a small pilot (e.g. 8 prompts) into a general superiority claim; never publish unmeasured kernel or serving speedups.

### Gate 2 — Internal vs. External Evaluation Transparency
- [ ] When evaluations were run internally (not yet merged on an upstream leaderboard or tested in blind external/production use), include a clear, visible disclosure (e.g. *"Evaluated internally; not yet independently verified"*).
- [ ] Report **both gains and regressions** honestly; never omit tasks where a post-trained checkpoint dropped relative to its base.

### Gate 3 — Checkpoint & Serving Parity
- [ ] The weights uploaded to Hugging Face are the **exact** checkpoint evaluated (same revision/merge).
- [ ] Required runtime files exist in the repo (`config.json`, `generation_config.json` with verified `eos_token_id`, tokenizer/processor configs, and optional drafter weights such as `mtp.safetensors`).
- [ ] Every documented serving command (`vllm serve ...`, `--reasoning-parser`, `--tool-call-parser`, `--speculative-config`) was live-tested on the published repo with non-empty, loop-free output.

### Gate 4 — Ground-Truth Compute & GPU-Hour Accounting
- [ ] Every GPU-hour claim matches ground-truth scheduler records (`sacct`: `Elapsed × allocated GPUs`).
- [ ] Clearly distinguish **post-training** from pretraining from scratch.
- [ ] Specify whether a figure covers a **single training run** or **cumulative** compute across versions and exploratory experiments.

### Gate 5 — Training Data Provenance, Licenses & Exclusions
- [ ] Include a **Training Data & Licenses** table on every model and dataset card listing the base model + every training dataset, stage, and exact license (`apache-2.0`, `mit`, `cc0-1.0`, `cc-by-4.0`, `gemma`, etc.).
- [ ] Verify the model card YAML `license:` matches the most restrictive upstream license (e.g. `gemma` for Gemma-derived weights, never `apache-2.0`).
- [ ] Verify **no proprietary-API Terms of Service violations** (do not train open-weight releases on outputs from proprietary APIs whose terms prohibit model training).
- [ ] Document explicit exclusions: no copyrighted books, no restricted legal/PII records, and zero evaluation benchmark contamination.

### Gate 6 — Statistical Rigor for Judge & Preference Evaluations
- [ ] Pairwise LLM-as-a-judge or human evaluations must report: sample size `n`, judge model(s) (prefer cross-family judges), position-swap consistency, 95% confidence interval or significance test (`p`-value), and length control (`avg_words`).
- [ ] Do not present non-significant differences (`p >= 0.05` or 95% CI crossing `50%`) as decisive wins.

### Gate 7 — Public Security & OPSEC Hygiene
- [ ] Zero internal HPC usernames, allocation/project IDs, cluster filesystem paths (`/proj/...`, `/scratch/...`), compute node hostnames, or internal scheduler job IDs in public papers, cards, slides, or repos.

### Gate 8 — Funding, Attribution & Editorial Standards
- [ ] Include required compute & funding acknowledgments (e.g. national supercomputing infrastructure and funding foundations).
- [ ] Verify author names, affiliations, and titles.
- [ ] Remove internal review/venue jargon (*"NeurIPS-style"*, speculative submission timelines) from public documentation.

---

## Verdict Format

Always output a structured verdict before publishing:

1. **Verdict:** `PASS` | `PASS WITH NOTES` | `BLOCKED`
2. **Automated Linter Findings:** exact `file:line` hits (or `0 issues`)
3. **Manual Gate Verification:** brief check of claims, checkpoints, licenses, and serving commands
4. **Required Fixes (if `BLOCKED`):** exact edits required before publishing
