# Probabilistic Graphical Models with NVIDIA NeMo `SDG-PGMs`

For full-scale or official **Nemotron-Personas** parity, NVIDIA uses [**NVIDIA-NeMo/SDG-PGMs**](https://github.com/NVIDIA-NeMo/SDG-PGMs) (Apache 2.0) — a Python framework extending `pgmpy` with **cascaded Bayesian networks**, PyTorch GPU sampling, evidence-based rejection sampling, and a native **NeMo Data Designer** plugin.

## When to Use `SDG-PGMs` vs. `personas_cli.py sample`

- Use `personas_cli.py sample` for **zero-dependency local prototyping**, quick slices (e.g. 1,000 citizens in Västerås), and auditing starter tables.
- Use **`NVIDIA-NeMo/SDG-PGMs`** when building **production multi-million-row persona datasets** with full joint/conditional census tables (e.g., 290 Swedish municipalities × age × sex × education × SSYK occupations) and official NeMo Data Designer plugin integration.

## Installation

```bash
git clone https://github.com/NVIDIA-NeMo/SDG-PGMs.git
cd SDG-PGMs
uv sync
```

See `examples/us_person/` in the repository for a full worked country recipe (including adapting the pattern to new countries from public-domain aggregate statistics).

## Core Architecture

1. **`PGMGenerator` (`pgms.generators.base.pgm_generator`):** Abstract base class handling cascaded Bayesian network construction, sampling, post-processing, and adaptive rejection sampling for complex constraints.
2. **`TarFileMixin` (`pgms.data_ingest.data_banks`):** Mixin for Pydantic data models backed by a `.tar` archive of Parquet count tables (supports local paths, S3, GCS, HTTP via `smart-open`).
3. **Cascaded Stages:** Chain multiple Bayesian networks (`get_edges()` and `get_cpds()` return lists of stages) so Stage 2 can condition on Stage 1 outputs and deterministic post-processing steps.

### Minimal `PGMGenerator` Pattern

```python
from pgmpy import config
from pgmpy.factors.discrete import TabularCPD
from pgms.generators.base.pgm_generator import Edge, PGMGenerator
from pgms.generators.base.utils import tensor_normalize


class SwedishPersonGenerator(PGMGenerator):
    def get_edges(self):
        return [
            # Stage 1: Core demographics
            [
                Edge(start="age_group", end="sex"),
                Edge(start="age_group", end="education"),
                Edge(start="education", end="occupation"),
            ],
            # Stage 2: Downstream attributes conditioned on Stage 1
            [
                Edge(start="age_group", end="marital_status"),
            ],
        ]

    def get_cpds(self, data):
        cpd_age = TabularCPD(
            variable="age_group",
            variable_card=len(self.variables["age_group"]),
            values=tensor_normalize(
                data.age_sex_dist.groupby("age_group")["count"].sum().values[:, None],
                config.get_dtype(),
                config.get_device(),
            ),
            state_names={"age_group": self.variables["age_group"]},
        )
        cpd_occ = self.fill_na_and_gen_cpd(
            counts=data.occupation_dist,
            variable_name="occupation",
            evidence=["education"],
        )
        return [{"age_group": cpd_age, "occupation": cpd_occ}]

    def get_latents(self) -> list[str]:
        return ["age_group"]  # Internal latent collapsed into exact integer age

    def get_postprocessing_steps(self):
        return [[self.add_full_name]]
```

### Evidence-Based & Rejection Sampling

```python
generator = SwedishPersonGenerator()
samples = generator.generate_samples(1000, evidence={"municipality": "Västerås"})
```

## Plugging Into NeMo Data Designer

`SDG-PGMs` ships with `PGMGeneratorPluginConfig` so any `PGMGenerator` subclass plugs directly into `DataDesignerConfigBuilder` as a structured column generator:

```python
import data_designer.config as dd
from data_designer.interface import DataDesigner
from data_designer_plugins.pgm_generator_plugin import PGMGeneratorPluginConfig

config_builder = dd.DataDesignerConfigBuilder()
config_builder.add_column(
    PGMGeneratorPluginConfig(
        name="person",
        generator_class="my_generators.SwedishPersonGenerator",
        evidence={"municipality": "Västerås"},
    )
)

results = DataDesigner().preview(config_builder)
```

You can generate a complete 4-stage pipeline wired to `PGMGeneratorPluginConfig` using this skill's CLI:

```bash
python3 scripts/personas_cli.py emit-pipeline \
  --locale sv-SE \
  --pgm-class my_generators.SwedishPersonGenerator \
  --evidence '{"municipality": "Västerås"}' \
  --out pipeline_pgm.py
```

## Best Practices & Troubleshooting

- **Shared categorical dtypes:** Use consistent categorical dtypes across DataFrames for shared variables.
- **Avoid zero-probability errors:** Use small pseudocounts (e.g. `1e-10`) via `fill_na_and_gen_cpd()`.
- **Use latent variables (`get_latents()`):** Keep coarse conditioning bins (like `age_group`) hidden from final output after post-processing into exact values.
- **Rejection sampling timeouts:** If `evidence={...}` times out, verify that the evidence value exists in the count tables or relax overly narrow constraints.
- **Privacy note:** Building PGMs from aggregate statistical distributions (SCB/SSB crosstabs) avoids copying individual records, though formal differential privacy requires additional measures (see NVIDIA's Safe Synthesizer).
