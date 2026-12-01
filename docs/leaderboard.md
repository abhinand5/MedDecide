# MedDecide-Bench Leaderboard

Unified **14-model × 9-frozen-set evaluation** (35,769 items; all 14 models with full 5-headline-set coverage) recomputed from per-item probability files with 2,000-resample paired bootstrap 95% CIs, multi-class Brier, 15-bin ECE, and readout-health checks. Missing cells are never imputed.

- **Paper (arXiv):** [arXiv:2611.39842](https://arxiv.org/abs/2611.39842)
- **Interactive Leaderboard & Analytics:** [abhinand/MedDecide-Leaderboard](https://huggingface.co/spaces/abhinand/MedDecide-Leaderboard) · [abhinand5.github.io/MedDecide](https://abhinand5.github.io/MedDecide)
- **Public Tier Dataset (`confirm_general`, 5,988 fresh items):** [abhinand/MedDecide-Bench](https://huggingface.co/datasets/abhinand/MedDecide-Bench)
- **Clinical Vignette Examples:** [docs/examples.md](examples.md)
- **Machine-Readable Aggregate Data:** [site/data/leaderboard.json](../site/data/leaderboard.json)

---

## Headline Accuracy (5 Headline Sets, 33,153 Items — 14/14 Full Coverage)

| # | Model | Params | External Panel (`panel`) | Medical Exams (`knowledge`) | Fresh Tier-2 (`confirm_general`) | Clinical Docs (`mr_verdict`) | MIMIC EHR (`mimic_suite`) | General Medical Avg | EHR & Docs Avg | 5-Set Macro | Batch-1 p50 | Peak VRAM |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **1** | **Osler-9B** | 8.39B | 0.5927 | 0.7322 | **0.9008** | **0.9016** | **0.7733** | 0.7419 | **0.8375** | **0.7801** | 33.7 ms | 17.3 GB |
| 2 | `pplx-27B` *(27B ceiling)* | 26.09B | **0.6510** | **0.7823** | 0.8843 | 0.8093 | 0.6729 | **0.7725** | 0.7411 | 0.7600 | 91.0 ms | 52.9 GB |
| **3** | **Osler-4B** | 4.55B | 0.5502 | 0.6728 | 0.8883 | 0.8941 | 0.7597 | 0.7038 | 0.8269 | 0.7530 | 26.5 ms | 9.6 GB |
| 4 | `elephant-1` | 8.95B | 0.6423 | 0.7345 | 0.8968 | 0.7012 | 0.6558 | 0.7579 | 0.6785 | 0.7261 | 75.4 ms | 19.5 GB |
| 5 | `d3-flash` *(9B base)* | 8.39B | 0.5899 | 0.7335 | 0.8774 | 0.7351 | 0.6301 | 0.7336 | 0.6826 | 0.7132 | 33.8 ms | 17.3 GB |
| 6 | `pplx-flash-v1.3` | 4.54B | 0.5594 | 0.6874 | 0.8963 | 0.7610 | 0.6257 | 0.7143 | 0.6933 | 0.7059 | 37.3 ms | 16.2 GB |
| 7 | `pplx-flash` *(4B base)* | 4.54B | 0.5615 | 0.6835 | 0.8889 | 0.7466 | 0.6240 | 0.7113 | 0.6853 | 0.7009 | 25.5 ms | 9.6 GB |
| 8 | `Clef-Flash` | 9.00B | 0.5711 | 0.6864 | 0.8933 | 0.6831 | 0.6306 | 0.7169 | 0.6569 | 0.6929 | — | — |
| 9 | `MedDecider-9B` | 9.00B | 0.5603* | 0.6997* | 0.8825* | 0.6653* | 0.6189 | 0.7142 | 0.6421 | 0.6853 | — | — |
| 10 | `MedDecider-4B` | 4.00B | 0.5436* | 0.6703* | 0.8820* | 0.6681* | 0.6019 | 0.6986 | 0.6350 | 0.6732 | — | — |
| 11 | `Qwen3.5-9B` | 9.00B | 0.5419 | 0.6774 | 0.8894 | 0.6315 | 0.6029 | 0.7029 | 0.6172 | 0.6686 | — | — |
| 12 | `JEV-9B` | 9.00B | 0.5127* | 0.6448 | 0.8943* | 0.6303 | 0.5885 | 0.6839 | 0.6094 | 0.6541 | — | — |
| 13 | `Qwen3.5-4B` | 4.00B | 0.4831 | 0.6162 | 0.8789 | 0.6176 | 0.5603 | 0.6594 | 0.5889 | 0.6312 | — | — |
| 14 | `d1-2B` | 1.92B | 0.4259 | 0.4555 | 0.8644 | 0.7069 | 0.5587 | 0.5819 | 0.6328 | 0.6023 | **11.6 ms** | **3.8 GB** |

*\*Partial coverage due to 10-option (`MedDecider`) or 16-option (`JEV-9B`) prompt limits. Latency & peak VRAM are measured on the same 500-item stratified sample on 1× RTX PRO 6000 Blackwell (bf16, batch-1).*

## Key Capabilities & Frontier Summary

> **Efficiency–Accuracy Pareto Frontier (Both 4B & 9B):** On `Params / Latency / VRAM vs. 5-Set Macro`, **Osler-4B** (`4.55B`, `26.5 ms`, `9.6 GB`, `0.7530`) and **Osler-9B** (`8.39B`, `33.7 ms`, `17.3 GB`, `0.7801`) define the frontier — **Osler-9B** strictly outperforms both `elephant-1` (`8.95B`, `75.4 ms`, `0.7261`, `+5.4 pts`) and `pplx-27B` (`26.1B`, `91.0 ms`, `52.9 GB`, `0.7600`, `+2.0 pts`), while **Osler-4B** also outperforms `elephant-1` (`+2.7 pts`) at half the VRAM and `2.8×` lower latency.
>
> **General Medical & Independent External Proof:** With **zero EHR tasks**, **Osler-9B** remains on the `Size vs. General Medical QA` Pareto frontier (`0.7419` at `8.39B` / `33.7 ms`, alongside `8.95B` `elephant-1` `0.7579` and `26.1B` `pplx-27B` `0.7725`), ranks **#1 on Fresh Tier-2** (`0.9008`), **#1 / #2 of all 14 models on External Panel calibration** (`ECE 0.0229` 9B / `0.0374` 4B vs. `0.0873` `elephant-1` and `0.1131` `pplx-27B`), and **#1 / #2 on independent MedNLI** (`0.8917` 9B / `0.8910` 4B vs. `pplx-27B` `0.8748` and `elephant-1` `0.8713`).
>
> **EHR, Cardinality (2–255 Options) & Selective Abstention:** Both models beat `pplx-27B` on EHR & Clinical Docs (`+9.6 pts` 9B, `+8.6 pts` 4B) and beat `elephant-1` by `+15.9` / `+14.8 pts`, natively score up to 255 options without a 10-option verbalizer cap, and reach **98.22% accuracy at 80% coverage (99.77% at 50%)** on Clinical Docs (`mr_verdict`).

- **Global 2-axis capability front** (General Medical Avg vs. EHR & Docs Avg): **Osler-9B** `(0.7419, 0.8375)` and `pplx-27B` `(0.7725, 0.7411)` (`elephant-1` is dominated by `pplx-27B` on both axes).
- **≤10B strict 5-set dominance:** **Osler-9B** strictly dominates 10 of 12 other ≤10B models (`Osler-4B`, `pplx-flash`, `pplx-flash-v1.3`, `MedDecider-9B/4B`, `Clef-Flash`, `JEV-9B`, `Qwen3.5-9B/4B`, `d1-2B`) on all five headline sets (statistical tie on `knowledge` with its own `d3-flash` base; `elephant-1` leads on `panel` and edges `knowledge` while trailing by `-15.9 pts` on EHR & Docs).
- **≤4B strict 5-set dominance:** **Osler-4B** strictly dominates `MedDecider-4B`, `Qwen3.5-4B`, and `d1-2B` on all five headline sets and ranks **#3 overall of 14 models** on 5-set macro (`0.7530`).
