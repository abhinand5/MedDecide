# MedDecide & Osler

[![arXiv](https://img.shields.io/badge/arXiv-2611.39842-b31b1b.svg)](https://arxiv.org/abs/2611.39842)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](https://www.apache.org/licenses/LICENSE-2.0)

**Osler-9B** and **Osler-4B** are open, Apache-2.0 **general medical & clinical decision models** that return calibrated probability distributions over 2–255 typed options (`noul` yes/no, `choice`, `score`) in a **single prefill pass** — no text generation.

Across a unified **14-model, 9-frozen-set (35,769-item) benchmark** (all 14 models with full 5-headline-set coverage), **Osler-9B** ranks **#1 overall** on 5-set macro (`0.7801`), **#1** on fresh post-cutoff decisions (`0.9008`), **#1 best calibrated of all 14 models** on the 7-dataset External Panel (`ECE 0.0229`, 4× better than `elephant-1`), and **top-3 overall** on Medical Exams & External Panel (2.2× faster than `elephant-1`) — while both **Osler-9B** (`+9.6 pts`) and **Osler-4B** (`+8.6 pts` in `9.6 GB` VRAM) outperform a 27B decider on EHR notes and clinical documentation, reaching **98.2% accuracy at 80% coverage** (`99.8%` at 50%) via confidence-thresholded abstention.

- **Paper (arXiv):** [Osler: Open Medical Decision Models and MedDecide-Bench (arXiv:2611.39842)](https://arxiv.org/abs/2611.39842)
- **Project Page & Interactive Explorer:** [abhinand5.github.io/MedDecide](https://abhinand5.github.io/MedDecide)
- **Live Leaderboard Space:** [abhinand/MedDecide-Leaderboard](https://huggingface.co/spaces/abhinand/MedDecide-Leaderboard)
- **Public Benchmark (`confirm_general`, 5,988 fresh items):** [abhinand/MedDecide-Bench](https://huggingface.co/datasets/abhinand/MedDecide-Bench)
- **Hugging Face Collection:** [Osler — Calibrated Medical Decision Models](https://huggingface.co/collections/abhinand/osler-calibrated-medical-decision-models-6b0af4d7e2e7a5eed75e3619)
- **Real-World Clinical Decision Examples:** [docs/examples.md](docs/examples.md)

---

## Released Models (Apache-2.0 — Standalone Merged Weights)

| Model | Hugging Face | Params | 5-Set Macro | Fresh Tier-2 | Medical Exams | External Panel | EHR & Docs | Batch-1 p50 | Peak VRAM |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Osler-9B** *(flagship, non-generative)* | [`abhinand/Osler-9B`](https://huggingface.co/abhinand/Osler-9B) | 8.39B | **0.7801** | **0.9008** | 0.7322 | 0.5927 | **0.8375** | 33.71 ms | 17.32 GB |
| **Osler-4B** *(compact, 9.6 GB)* | [`abhinand/Osler-4B`](https://huggingface.co/abhinand/Osler-4B) | 4.55B | 0.7530 | 0.8883 | 0.6728 | 0.5502 | 0.8269 | **26.54 ms** | **9.60 GB** |
| *`pplx-27B` (27B ceiling)* | `perplexity-ai/pplx-decider-v1.2-27b` | 26.09B | 0.7600 | 0.8843 | **0.7823** | **0.6510** | 0.7411 | 90.96 ms | 52.92 GB |

- **Osler-9B** (`vllm-sr/d3-flash` base): Flagship general medical & clinical decision model. Runs **2.7× faster** in **3.1× less VRAM** than `pplx-27B` (and **2.2× faster** than `elephant-1`, beating it by `+5.4 pts` on 5-set macro and `+15.9 pts` on EHR & Docs), strictly dominates 10 of 12 other ≤10B models across all five headline sets, and carries **no `lm_head`** (architecturally non-generative).
- **Osler-4B** (`perplexity-ai/pplx-decider-flash-v1.2` base): **#3 overall of 14 models** on 5-set macro (`0.7530`, beating 8.95B `elephant-1` by `+2.7 pts` at half the VRAM & 2.8× faster, and within `0.7 pts` of `pplx-27B` at **5.5× less VRAM** and **3.4× lower latency**), fits on a single 12–16 GB GPU, beats `pplx-27B` on Fresh Tier-2 and EHR & Docs, and strictly dominates `MedDecider-4B`, `Qwen3.5-4B`, and `d1-2B` across all five headline sets.
- **Full 14-model × 9-set table:** [docs/leaderboard.md](docs/leaderboard.md) and the [live interactive leaderboard](https://huggingface.co/spaces/abhinand/MedDecide-Leaderboard).

### Why Osler — Key Capabilities

> **1. Both sizes on the Efficiency–Accuracy Pareto frontier**
> On `Size / Latency / VRAM vs. 5-Set Macro` across MedDecide-Bench (all 14 full-suite models), **both Osler-4B** (`4.55B`, `26.5 ms`, `9.6 GB`, `0.7530`) and **Osler-9B** (`8.39B`, `33.7 ms`, `17.3 GB`, `0.7801`) define the frontier — with **Osler-9B strictly outperforming both `elephant-1`** (`8.95B`, `75.4 ms`, `0.7261`) and **`pplx-27B`** (`26.09B`, `91.0 ms`, `52.9 GB`, `0.7600`).
>
> **2. Proven on independent & general medical benchmarks (not just EHR)**
> Even with **zero EHR sets**, **Osler-9B** sits on the `Size vs. General Medical QA` Pareto frontier (`0.7419` at `8.39B` / `33.7 ms`, alongside `8.95B` `elephant-1` and `26.1B` `pplx-27B`), ranks **#1 on Fresh Post-Cutoff Tier-2** (`0.9008`), **#1 / #2 of all 14 models on External Panel calibration** (`ECE 0.0229` 9B / `0.0374` 4B vs. `0.0873` `elephant-1` and `0.1131` `pplx-27B`), and **#1 / #2 on independent MedNLI** (`0.8917` 9B / `0.8910` 4B — both beating `pplx-27B` `0.8748` and `elephant-1` `0.8713`).
>
> **3. Messy EHR mastery, 2–255 options & calibrated abstention**
> Both sizes beat `pplx-27B` on EHR & Clinical Docs (**`+9.6 pts`** 9B, **`+8.6 pts`** 4B) and beat `elephant-1` by **`+15.9` / `+14.8 pts`**, score **2–255 options natively** (no 10-option verbalizer cap), and reach **98.2% accuracy at 80% coverage (99.8% at 50%)** on Clinical Docs via a single confidence threshold.

---

## Quickstart (Standalone `transformers` — Zero Extra Libraries)

Both checkpoints ship as complete merged safetensors with bundled runtimes and dev-fitted per-type temperature calibration:

```python
from transformers import AutoModel

model = AutoModel.from_pretrained("abhinand/Osler-9B", trust_remote_code=True)  # or "abhinand/Osler-4B"

result = model.system_one(
    state=(
        "68yo M with fever 38.9C, BP 84/52, lactate 4.2 mmol/L, "
        "on norepinephrine for E. coli bacteremia."
    ),
    questions={
        "septic_shock": {
            "type": "noul",
            "instructions": "Does the note support septic shock?",
        },
        "acuity": {
            "type": "choice",
            "instructions": "Select the highest-acuity clinical syndrome documented.",
            "criteria": {
                "septic_shock": "Sepsis with vasopressor-dependent hypotension and hyperlactatemia",
                "uncomplicated_uti": "Lower urinary tract infection without systemic involvement",
                "stable_angina": "Exertional chest pain relieved by rest",
            },
        },
    },
)
print(result["answers"])
```

For production HTTP serving of **Osler-9B**, use **vLLM Semantic Router** (`vllm-sr serve -e abhinand/Osler-9B`) or the bundled `d3_server.py`.

---

## Safety, Privacy & Limitations

- **MIMIC PHI / memorisation audit:** Both models cleared a local MIMIC-IV membership-inference audit (`ΔAUC +0.0468` 9B / `+0.0248` 4B vs. zero-shot base controls, threshold `≤ 0.05`; `loops/osler_rc0/AUDIT.md`). **Osler-9B** has no `lm_head` (cannot generate free text); **Osler-4B** yielded `0/300` verbatim matches and `20/20` token-identical base generation with its adapter disabled.
- **Honest limitations:**
  - `Osler-9B` ties (does not beat) its `d3-flash` base on Medical Exams (`0.7322` vs. `0.7335`) and External Panel (`0.5927` vs. `0.5899`), and trails `pplx-27B` on hard multi-step QA (`MedXpertQA`, `MMLU-Pro Health`).
  - `Osler-4B` trades ~1 pt vs. its `pplx-flash` base on External Panel (`0.5502` vs. `0.5615`) and Medical Exams (`0.6728` vs. `0.6835`) for large EHR/docs gains and improved Brier on 4 of 5 headline sets.
  - Dev-fitted temperatures leave both models under-confident on fresh `confirm_general` (recalibrate on a small target dev split under strong distribution shift).
  - Both models fail a held-out synthetic indicator template (`synthea_indicator_evidence_v1`, `READOUT_FAIL`).
  - Research models only — not a medical device and not for unsupervised clinical use.

---

## Key Documentation & Artifacts

- **Real-World Clinical Decision Examples:** [docs/examples.md](docs/examples.md)
- **Unified 14-Model Leaderboard:** [docs/leaderboard.md](docs/leaderboard.md) and [loops/osler_rc0/LEADERBOARD.md](loops/osler_rc0/LEADERBOARD.md)
- **Paper Drafting Guide (self-contained):** [docs/paper/PAPER_GUIDE.md](docs/paper/PAPER_GUIDE.md)
- **Reporting Database (DuckDB, 21 aggregate tables):** [docs/paper/osler_rc0_reporting.duckdb](docs/paper/osler_rc0_reporting.duckdb)
- **Pareto Frontier & Paired Comparisons:** [loops/osler_rc0/PARETO.md](loops/osler_rc0/PARETO.md)
- **MIMIC PHI / Memorisation Audit:** [loops/osler_rc0/AUDIT.md](loops/osler_rc0/AUDIT.md)
- **Synthesis & Model Cards:** [loops/osler_rc0/FINDINGS.md](loops/osler_rc0/FINDINGS.md), [MODEL_CARD_9B.md](loops/osler_rc0/MODEL_CARD_9B.md), [MODEL_CARD_4B.md](loops/osler_rc0/MODEL_CARD_4B.md)
- **Benchmark Schema & Program Plan:** [docs/benchmark/schema.md](docs/benchmark/schema.md), [docs/plans/PROGRAM.md](docs/plans/PROGRAM.md)
- **Operating Guide:** [AGENTS.md](AGENTS.md)

---

## Citation

```bibtex
@misc{balachandran2026osler,
  title         = {Osler: Open Medical Decision Models and MedDecide-Bench},
  author        = {Abhinand Balachandran},
  year          = {2026},
  eprint        = {2611.39842},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  url           = {https://arxiv.org/abs/2611.39842}
}
```
