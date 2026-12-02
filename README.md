# skills

Agent skills from Renaissance Labs. Each folder is one self-contained skill: a `SKILL.md`
with instructions for the agent, plus any scripts it needs.

| Skill | What it does |
|---|---|
| [hf-dataset-search](hf-dataset-search/) | Search metadata for every public dataset on the Hugging Face Hub from a local index: by meaning, by keyword and by structured filters, without downloading any dataset. The index is published as [RenaissanceLabsEU/hf-metadataset](https://huggingface.co/datasets/RenaissanceLabsEU/hf-metadataset); `hfmeta.py pull` fetches it. |
| [dataset-quality](dataset-quality/) | Evaluate LLM pre-training and post-training datasets (raw text, SFT/chat/CoT, preference/DPO, and RL tasks) across schema, exact & MinHash LSH dedup, Gopher/FineWeb heuristics, zlib density, diversity, PII/secrets, and train/eval contamination, emitting a 0–100 score and JSON receipt. |
| [lora-subspace](lora-subspace/) | Analyze weight-delta (LoRA) subspace convergence and layer localization across independent adapters of a base model using exact low-rank SVD, Grassmann principal angles, and random-baseline enrichment (no PyTorch or GPU needed). |
| [grader-audit](grader-audit/) | Audit RL environments (Harbor or Lean) for split leaks, oracle pass rates, grader crashes on malformed inputs, trivial-reply reward floors, and Lean vacuity/cheat resistance, emitting a JSON Grader Integrity Receipt. |
| [hf-model-search](hf-model-search/) | The same for every public model: filter by task, language, size, license and lineage (fine-tunes, quantizations, adapters of a base model). Published as [RenaissanceLabsEU/hf-models-metadataset](https://huggingface.co/datasets/RenaissanceLabsEU/hf-models-metadataset). |
| [hf-people-search](hf-people-search/) | Organisations and contributors on the Hub: who publishes what, how much, under which licenses, and public organisation memberships. Individuals appear as handles and counters only. The data is kept in a private dataset (`RenaissanceLabsEU/hf-people-metadataset`), so the script builds it locally from the public models and datasets indexes. |
| [train-at-home](train-at-home/) | Fine-tune open-weight LLMs (1B–32B) locally on Apple Silicon Macs (16–128 GB unified memory) using 4-bit MLX QLoRA, assistant-only loss masking, fast before/after micro-evals, `caffeinate`-protected overnight runs, and clean LoRA + fused weight export to Hugging Face. |

Site: https://skills.renaissancelabs.eu (built into `docs/` with `python3 tools/build.py`).

## Install

For Claude Code, link or copy a skill folder into `~/.claude/skills/`:

```bash
git clone https://github.com/RenaissanceLabs-EU/skills.git
for s in hf-dataset-search hf-model-search hf-people-search grader-audit dataset-quality lora-subspace; do
  ln -s "$PWD/skills/$s" ~/.claude/skills/$s
done
```

Other agents can use a skill by reading its `SKILL.md`.

## License

MIT. See [LICENSE](LICENSE).
