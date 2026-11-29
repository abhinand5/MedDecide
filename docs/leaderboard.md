# MedDecide-Bench Leaderboard

Unified 12-model × 9-frozen-set evaluation (35,769 items) recomputed from per-item probability files with 2,000-resample paired bootstrap 95% CIs, multi-class Brier, 15-bin ECE, and readout-health checks. Missing cells are never imputed.

- **Interactive Leaderboard & Analytics:** [abhinand/MedDecide-Leaderboard](https://huggingface.co/spaces/abhinand/MedDecide-Leaderboard) · [abhinand5.github.io/MedDecide](https://abhinand5.github.io/MedDecide)
- **Public Tier Dataset (`confirm_general`, 5,988 fresh items):** [abhinand/MedDecide-Bench](https://huggingface.co/datasets/abhinand/MedDecide-Bench)
- **Clinical Vignette Examples:** [docs/examples.md](examples.md)
- **Machine-Readable Aggregate Data:** [site/data/leaderboard.json](../site/data/leaderboard.json)

---

## Headline Accuracy (5 Headline Sets, 33,153 Items)

| Model | Params | External Panel (`panel`) | Medical Exams (`knowledge`) | Fresh Tier-2 (`confirm_general`) | Clinical Docs (`mr_verdict`) | MIMIC EHR (`mimic_suite`) | General Medical Avg | EHR & Docs Avg | 5-Set Macro |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Osler-9B** | 8.39B | 0.5927 | 0.7322 | **0.9008** | **0.9016** | **0.7733** | 0.7419 | **0.8375** | **0.7801** |
| `pplx-27B` *(27B ceiling)* | 26.09B | **0.6510** | **0.7823** | 0.8843 | 0.8093 | 0.6729 | **0.7725** | 0.7411 | 0.7600 |
| **Osler-4B** | 4.55B | 0.5502 | 0.6728 | 0.8883 | 0.8941 | 0.7597 | 0.7038 | 0.8269 | 0.7530 |
| `d3-flash` *(9B base)* | 8.39B | 0.5899 | 0.7335 | 0.8774 | 0.7351 | 0.6301 | 0.7336 | 0.6826 | 0.7132 |
| `pplx-flash` *(4B base)* | 4.54B | 0.5615 | 0.6835 | 0.8889 | 0.7466 | 0.6240 | 0.7113 | 0.6853 | 0.7009 |
| `Clef-Flash` | 9.00B | 0.5711 | 0.6864 | 0.8933 | 0.6831 | 0.6306 | 0.7169 | 0.6568 | 0.6929 |
| `MedDecider-9B` | 9.00B | 0.5603* | 0.6997* | 0.8825* | 0.6653* | 0.6189 | 0.7142 | 0.6421 | 0.6853 |
| `MedDecider-4B` | 4.00B | 0.5436* | 0.6703* | 0.8820* | 0.6681* | 0.6019 | 0.6986 | 0.6350 | 0.6732 |
| `Qwen3.5-9B` | 9.00B | 0.5419 | 0.6774 | NOT MEASURED | 0.6315 | 0.6029 | 0.6097† | 0.6172 | — |
| `JEV-9B` | 9.00B | 0.5127* | 0.6448 | NOT MEASURED | 0.6303 | 0.5885 | 0.5787† | 0.6094 | — |
| `Qwen3.5-4B` | 4.00B | 0.4831 | 0.6162 | NOT MEASURED | 0.6176 | 0.5603 | 0.5497† | 0.5889 | — |
| `d1-2B` | 2.00B | 0.4259 | 0.4555 | NOT MEASURED | 0.7069 | 0.5587 | 0.4407† | 0.6328 | — |

*\*Partial coverage due to 10-option (`MedDecider`) or 16-option (`JEV`) prompt limits. †Two-set average (`panel`, `knowledge`); `confirm_general` is not measured.*

## Key Capabilities & Frontier Summary

> **Efficiency–Accuracy Pareto Frontier (Both 4B & 9B):** On `Params / Latency / VRAM vs. 5-Set Macro`, **Osler-4B** (`4.55B`, `26.5 ms`, `9.6 GB`, `0.7530`) and **Osler-9B** (`8.39B`, `33.7 ms`, `17.3 GB`, `0.7801`) define the frontier — **Osler-9B** strictly outperforms `pplx-27B` (`26.1B`, `91.0 ms`, `52.9 GB`, `0.7600`) on 5-set macro at 3.1× less VRAM.
>
> **General Medical & Independent External Proof:** With **zero EHR tasks**, **Osler-9B** remains on the `Size vs. General Medical QA` Pareto frontier (`0.7419`, best ≤10B), ranks **#1 on Fresh Tier-2** (`0.9008`), **#1 of 11 on External Panel calibration** (`ECE 0.0229`), and **#1 / #2 on independent MedNLI** (`0.8917` 9B / `0.8910` 4B vs. `pplx-27B` `0.8748`).
>
> **EHR, Cardinality (2–255 Options) & Selective Abstention:** Both models beat `pplx-27B` on EHR & Clinical Docs (`+9.6 pts` 9B, `+8.6 pts` 4B), natively score up to 255 options without a 10-option verbalizer cap, and reach **98.22% accuracy at 80% coverage (99.77% at 50%)** on Clinical Docs (`mr_verdict`).

- **Global 2-axis capability front** (General Medical Avg vs. EHR & Docs Avg): **Osler-9B** `(0.7419, 0.8375)` and `pplx-27B` `(0.7725, 0.7411)`.
- **≤10B strict 5-set dominance:** **Osler-9B** dominates `Osler-4B`, `pplx-flash`, `MedDecider-9B/4B`, and `Clef-Flash` on all five headline sets (statistical tie on `knowledge` with its own `d3-flash` base).
- **≤4B strict 5-set dominance:** **Osler-4B** dominates `MedDecider-4B` on all five headline sets and ranks **#3 overall** on 5-set macro (`0.7530`).
