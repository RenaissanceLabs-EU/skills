# `nemotron-personas-builder`

An open-standard AI agent skill (`SKILL.md`) + zero-dependency Python CLI (`scripts/personas_cli.py`) for building statistically grounded, **NeMo Data Designer**-compatible synthetic persona datasets (e.g., Swedish SCB or Norwegian SSB Nemotron-Personas).

Ready to drop into `~/.agents/skills/`, publish to [skills.renaissancelabs.eu](https://skills.renaissancelabs.eu/) or [skills.sh](https://www.skills.sh/), or use directly from the terminal.

## What's Inside

```text
nemotron-personas-builder/
├── SKILL.md                               # Agent instructions + 7 core lessons learned
├── scripts/
│   └── personas_cli.py                    # Zero-dependency Python 3.9+ CLI (--json supported)
└── references/
    ├── data-designer-pipeline.md          # 4-stage NeMo Data Designer architecture & review rubric
    ├── sdg-pgms.md                        # NVIDIA-NeMo/SDG-PGMs cascaded Bayesian networks & plugin guide
    ├── locale-data-sources.md             # Official SCB (Sweden), SSB (Norway) & custom country recipes
    └── rl-rollouts.md                     # Structuring personas + OCEAN traits for RL rollouts
```

## Quick Examples

### 1. Generate 1,000 realistic citizens in Västerås (`sv-SE`)
```bash
python3 scripts/personas_cli.py sample \
  --locale sv-SE \
  --municipality Västerås \
  --count 1000 \
  --seed 42 \
  --out vasteras_1000.jsonl

python3 scripts/personas_cli.py audit vasteras_1000.jsonl --locale sv-SE
```

### 2. Bootstrap Norwegian Nemotron-Personas (`nb-NO`)
```bash
python3 scripts/personas_cli.py init ./no-personas --locale nb-NO
python3 scripts/personas_cli.py sample --config ./no-personas/configs/locale.json --count 1000 --out ./no-personas/data/seeds.jsonl
python3 scripts/personas_cli.py audit ./no-personas/data/seeds.jsonl --config ./no-personas/configs/locale.json
```

### 3. Emit a NeMo Data Designer Pipeline (Official Core vs. Experimental Extensions)
```bash
# Lean official Nemotron-Personas core
python3 scripts/personas_cli.py emit-pipeline --locale sv-SE --seeds vasteras_1000.jsonl --out pipeline.py

# With optional experimental dimensions kept cleanly separate
python3 scripts/personas_cli.py emit-pipeline --locale sv-SE --seeds vasteras_1000.jsonl --extensions civic_life,media_habits --out pipeline_ext.py
```

### 4. Run a Blind Native-Speaker Model Vibe-Check
```bash
python3 scripts/personas_cli.py vibe-pack \
  --models gemma4=out_gemma4.jsonl nemotron=out_nemotron.jsonl \
  --sample 30 \
  --out-dir ./vibe_eval
# Open ./vibe_eval/vibe_review.html in any browser!
```

### 5. Export Personas as RL Rollout User-Simulator Seeds
```bash
python3 scripts/personas_cli.py rl-export personas.jsonl \
  --locale sv-SE \
  --domain everyday_civic \
  --count 500 \
  --out rl_seeds.jsonl
```

## Install Into Your Coding Agent

```bash
mkdir -p ~/.agents/skills
cp -r nemotron-personas-builder ~/.agents/skills/
```
