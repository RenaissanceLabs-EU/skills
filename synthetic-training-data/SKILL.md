---
name: synthetic-training-data
description: Build and verify synthetic training data for structured extraction, contrastive routing pairs, preference pairs and arithmetic rewards. Use seeded fixtures to test schemas, then design task-specific data with independent validation and provenance.
---

# Synthetic training data

Use the offline generator to exercise a pipeline with invented orders. It writes JSONL to stdout.

```bash
python3 scripts/synthetic_training_data.py contrast --count 10 --seed 42 > contrast.jsonl
python3 scripts/synthetic_training_data.py preference --count 20 > pairs.jsonl
```

- Use extraction for literal fields, arithmetic for exact answers, contrast for paired intent changes and preference for a correct and an off-by-one answer. Contrast emits two rows per group.
- For a new domain, first define the output contract and failure modes. Sample source scenarios, derive gold answers independently, and vary wording and distractors. Keep all variants of a source in one split using meta.group.
- Use Renaissance Train design for a public task-specific draft, open-data for grounded tables and nemotron-personas-builder for simulated users. Record source, license, prompt version, generator, seed and reviewer for each batch.
- Check every deterministic answer against its source. Verify rejected answers really fail. Audit label balance, duplicates, privacy signals, template shortcuts and overlap with real evaluation examples using dataset-quality. Review ambiguous cases manually.
- Do not use these repetitive fixtures as evidence of generalization. Preference rows need a preference trainer. Training on synthetic records requires independent real-world tests.
