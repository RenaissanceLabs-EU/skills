# NeMo Data Designer 4-Stage Pipeline & Personas Review Rubric

This reference summarizes NVIDIA's **Nemotron-Personas** methodology (`docs.nvidia.com/nemo/datadesigner/dev-notes/designing-nemotron-personas`) combined with practical lessons from building Swedish Personas (`sv-SE`).

## 1. The 4-Stage Compound-AI Architecture

| Stage | Mechanism | What It Produces | Key Rule |
|---|---|---|---|
| **1. Behavioral Anchor** | `SamplerColumnConfig` (categorical/uniform) | Big-Five OCEAN traits (`openness`, `conscientiousness`, `extraversion`, `agreeableness`, `neuroticism`) | Sample independently from demographics so personality diversity is not stereotyping occupation or age. |
| **2. Demographic Grounding** | Official census/stats tables via [**NVIDIA-NeMo/SDG-PGMs**](https://github.com/NVIDIA-NeMo/SDG-PGMs) (`PGMGeneratorPluginConfig`) or conditional seed sampling | `uuid`, `sex`, `age`, `name`, `municipality`, `region`, `education_level`, `employment_status`, `occupation`, `marital_status` | Never ask an LLM to pick demographics or names free-form; LLMs collapse to a handful of stereotypical names and cities. |
| **3. Structured Attributes** | `LLMStructuredColumnConfig` + Pydantic `BaseModel` | `skills_and_expertise_list`, `hobbies_and_interests_list`, `cultural_background`, `career_goals_and_ambitions` | Strictly schema-validated; conditioned via Jinja2 (`{{ age }}`, `{{ occupation }}`, `{{ municipality }}`, OCEAN traits). |
| **4. Narrative Synthesis** | `LLMTextColumnConfig` | `persona`, `professional_persona`, `sports_persona`, `arts_persona`, `travel_persona`, `culinary_persona` | Written natively in the target language — never translated from English. |

## 2. Core Schema vs. Experimental Extensions

A common trap when iterating on personas is adding too many custom dimensions to the main dataset. Keep a strict boundary:

- **Official Core Track (Nemotron-Personas compatible):**
  - Demographic seed columns (age, sex, geography, education, occupation, marital/household status)
  - OCEAN Big-Five traits
  - Structured lists (`skills_and_expertise_list`, `hobbies_and_interests_list`)
  - Core narrative columns (`persona`, `professional_persona`, and standard lifestyle personas)
- **Experimental / Custom Extension Track (`--extensions`):**
  - Domain-specific or "vibed" recipes (e.g., civic engagement, housing/BRF life, media habits, digital literacy, healthcare navigation)
  - Stored as separate downstream columns or sidecar tables joined by `uuid`, so the core dataset stays clean for formal review and cross-locale parity.

## 3. Model Selection: Native-Speaker Vibes Over Benchmarks

Automated benchmarks (MMLU, EuroEval, etc.) do **not** reliably predict which LLM writes natural, culturally grounded personas. Common failure modes that only native speakers immediately spot:
- **Translationese / Anglicisms:** Literally translated English idioms or Americanized workplace titles.
- **Stiff / encyclopedic tone:** Phrases like *"har en bekväm boendestatus"* instead of natural everyday phrasing.
- **Name–age–region dissonance:** Giving a 74-year-old a trendy 2010s first name, or mismatching regional dialects/hobbies (e.g., surfing in Kiruna in January).
- **Over-optimistic uniformity:** Every persona being an enthusiastic, thriving, hyper-articulate achiever.

**Recommended selection workflow:**
1. Sample 30–50 stratified seeds (covering young/old, urban/rural, blue-collar/white-collar/retired/student).
2. Run 2–4 candidate models on the exact same seeds.
3. Generate a blind review pack (`personas_cli.py vibe-pack`).
4. Have 2–3 native speakers score **Naturalness**, **Cultural/Regional Realism**, and **Behavioral Distinctiveness** (1–5) + pick an overall winner.

## 4. Personas Team Pre-Release Review Checklist

Before submitting a dataset for external or legal review:
- [ ] **Statistical coherence:** Age × education × occupation × employment status has zero impossible rows (`audit` passes with 0 errors).
- [ ] **Name realism:** First names conditioned on sex and birth cohort; surnames drawn from real frequency distributions without PII collisions.
- [ ] **Zero PII:** No real individuals, no valid national ID formats (e.g. Swedish *personnummer*), no real emails/phone numbers.
- [ ] **Geographic fidelity:** Municipality-to-county/region mapping is 100% exact; population weights match official statistics (unless intentionally sliced for a targeted run like `--municipality Västerås`).
- [ ] **Provenance & Licensing:** Raw statistical sources documented with version/year and open license (SCB CC0, SSB NLOD).
- [ ] **Legal lead time:** Factor in 4–8 weeks for institutional/partner legal review before public launch events.
