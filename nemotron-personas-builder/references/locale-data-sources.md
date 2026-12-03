# Official Locale Data Sources (SCB, SSB & New Countries)

To keep synthetic personas reproducible and avoid "vibe-coded" demographics, always ground Stage 2 sampling in official national statistics tables stored as explicit JSON/CSV artifacts in `data/tables/`.

## Sweden (`sv-SE`) — Statistics Sweden (SCB)

SCB exposes open data (CC0) via the **PxWeb API** (`https://api.scb.se/OV0104/v1/doris/sv/ssd/`).

| Dimension | Recommended SCB Table / Classification | Notes |
|---|---|---|
| **Population by municipality, age, sex** | `BE/BE0101/BE0101A/BefolkningNy` | Exact 290 *kommuner* mapped to 21 *län*. |
| **Education level (SUN 2020)** | `UF/UF0506/UF0506B/Utbildning` | Conditioned on age band and sex. |
| **Occupations (SSYK 2012)** | `AM/AM0208/AM0208E/YREG51` | 4-digit SSYK codes with age & sex breakdowns. |
| **Employment / Labor force** | `AM/AM0401` (AKU) | Separates employed, student, unemployed, retired (`not_in_workforce`). |
| **First & last names** | SCB *Namnstatistik* (top names by decade/cohort & surname frequencies) | Crucial: condition first names on birth decade (`1940s`–`2000s`) so ages match realistic Swedish names. |
| **Household / Marital status** | `BE/BE0101/BE0101A/BefolkningNy` (civilstånd) | Conditioned on age band. |

## Norway (`nb-NO` / `nn-NO`) — Statistics Norway (SSB)

SSB uses the same **PxWeb API** architecture (`https://data.ssb.no/api/v0/no/table/`), licensed under **NLOD** (Norwegian Licence for Open Government Data).

| Dimension | Recommended SSB Table / Classification | Notes |
|---|---|---|
| **Population by municipality, age, sex** | Table `07459` | All Norwegian *kommuner* mapped to *fylker*. |
| **Education level (NUS 2000)** | Table `09429` | Highest completed education by age, sex, municipality. |
| **Occupations (STYRK-08)** | Table `12542` / `11418` | Occupation groups by sex and age. |
| **Labor force status** | Table `05111` (AKU) | Employed, student, retired, outside workforce. |
| **First & last names** | SSB *Navnestatistikk* (historical top names by decade + surname counts) | Separate Bokmål/Nynorsk regional preferences if generating `nn-NO`. |

## Adding a New Locale (`custom`)

When bootstrapping any new country (e.g., `da-DK` via Danmarks Statistik, `fi-FI` via Tilastokeskus):

1. Run `python3 scripts/personas_cli.py init ./<locale>-personas --locale custom`.
2. Populate `configs/locale.json` with:
   - `municipalities`: list of `{name, region, weight, urban_tier}`
   - `age_bands`: list of `{min, max, weight, label}`
   - `sex_weights`: `{female, male}`
   - `names`: cohort-keyed first names (`pre_1960`, `1960_1989`, `1990_plus`) per sex + weighted surnames
   - `education_by_age_band`: conditional weights for education levels
   - `occupations`: list of `{title, code, weight, min_age, max_age, min_education_rank, sector}`
   - `constraints`: minimum working age, typical retirement age, language code, and translationese/PII guard patterns
3. Run `sample` + `audit` to verify zero impossible combinations and low Total Variation Distance (TVD < 0.05) before spending GPU/API tokens on Stage 3 & 4 LLM generation.
