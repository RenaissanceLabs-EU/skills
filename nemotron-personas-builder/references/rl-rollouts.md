# Structuring Personas for RL Rollouts

The Nemotron team uses synthetic personas extensively to power **RL rollouts** (multi-turn tool-use, everyday assistance, safety/refusal, and long-context grounding). Personas prevent the simulated user from collapsing into a single generic "polite AI tester" voice.

## 1. Anatomy of an RL Rollout Seed

An RL rollout environment needs three cleanly separated parts:

1. **Simulated User System Prompt (Persona + OCEAN Behavior):**
   - **Who they are:** Grounded demographic + narrative persona (age, occupation, municipality, life context).
   - **How they communicate (OCEAN-driven):**
     - Low `agreeableness` + low `conscientiousness` -> impatient, terse, pushes back on vague answers, omits details until asked.
     - High `openness` + high `extraversion` -> asks exploratory follow-ups, shares extra context.
     - High `neuroticism` -> worried about deadlines/consequences, asks for reassurance and exact steps.
   - **Knowledge boundary:** What the simulated user knows vs. what they need the assistant (the policy model being trained) to look up or solve.
2. **Task / Scenario Goal (Locale-Grounded):**
   - Concrete, realistic goal rooted in the persona's municipality, job, or household (e.g., applying for *bostadsbidrag*, drafting a BRF board email in Västerås, comparing train/commute options, troubleshooting a shift schedule, checking municipal permits).
3. **Verifiable Reward / Rubric Hooks:**
   - **Format / Tool-call validity:** Did the policy model emit valid JSON / call the right tool with the right locale parameters?
   - **Information gathering:** Did the assistant ask the right clarifying question when the persona omitted a required fact?
   - **Locale & factual accuracy:** Correct Swedish/Norwegian terminology, currency, units, and realistic constraints.
   - **Tone & naturalness:** Matches the user's register without stiff translationese.

## 2. Exporting Seeds with `personas_cli.py`

Use the built-in exporter to turn any personas JSONL into ready-to-use RL rollout seeds:

```bash
python3 scripts/personas_cli.py rl-export personas.jsonl \
  --locale sv-SE \
  --domain everyday_civic \
  --count 1000 \
  --out rl_rollout_seeds.jsonl
```

Supported `--domain` templates:
- `everyday_civic`: Municipal services, housing/BRF, healthcare/agency navigation, everyday admin.
- `workplace_tools`: Scheduling, email/message drafting, structured JSON extraction, task planning.
- `consumer_planning`: Travel, budgeting, local purchases, family logistics.

Each output JSONL row contains:
- `rollout_id`, `persona_uuid`, `locale`, `domain`
- `user_simulator_prompt`: Ready-to-use system prompt for the user-simulator LLM
- `initial_user_context`: Structured facts the user simulator holds privately
- `ocean_style_directives`: Explicit behavioral instructions derived from OCEAN traits
- `rubric_checks`: Suggested programmatic + LLM-judge reward criteria
