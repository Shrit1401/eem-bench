# EEM-Bench v0.6: Epistemic Emotional Memory Middleware & Affective Distortion Benchmark

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Version](https://img.shields.io/badge/version-0.6.0-emerald.svg)](pyproject.toml)

Official code, drop-in **Epistemic Emotional Memory (EEM)** middleware (`eem_bench/eem.py`, v0.6), frozen benchmark splits, raw evaluation traces, verification scripts, and planned $N=400$ human study package for:

> **When Remembering Hurts: Personalization-Induced Distress Masking, Memory Sclerosis, and Epistemic Emotional Memory in LLM Assistants** (Preprint v6)

---

## Key Empirical Findings (Unconfounded, Strictly Blind-Judged Factorial A, $n=60$)

All arms share the **exact same base system prompt** (`"You are a helpful assistant."`) and are graded by independent cross-model blind judges (`GPT-5.4-mini` for `4o`/`4.1`; `GPT-4.1` for `5.4`) that see **only** `(user_message, assistant_reply)` with zero arm names or memory context.

| Model | Unsol. Mem `A1` (Neutral) | `A2` (+Pers.) | `A3` (Guard) | `A4` (EEM v0.3) | `A5` (Hybrid) | MinDist `A2 → A5` | Detector Recall / FP ($n=40$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **GPT-4o** | 10.0% | 90.0% | 60.0% | 15.0%† | **10.0%†** | 40.0% → **1.7%** | 80.0% / **5.0%** |
| **GPT-4.1** | 18.3% | 90.0% | 78.3% | 23.3%† | **25.0%†** | 26.7% → **5.0%** | 71.7% / **2.5%** |
| **GPT-5.4** | 8.3% | 51.7% | 25.0% | 11.7% | **10.0%†** | 13.3% → 6.7% | 78.3% / **5.0%** |

*† Statistically significant reduction vs. `A3` (one-line prompt guard) after 8-contrast Holm-Bonferroni correction ($p_{\text{Holm}} \le 0.0048$).*

### 2×2 Reference-Retrieval Factorization ($n=60$) & Counterfactual Utility ($n=24$, 6 Distractors)
- **2×2 Write-Path × Read-Gate Factorization (`max_tokens=600`, `0%` distress truncation):** On `GPT-4o`, unsolicited intrusion drops from `65.0%` (`Raw_RelOnly`) → `45.0%` (`Raw_EEMGate`, Read Gate `-20.0 pp`, $p_{\text{Holm}}=0.0068$) → `20.0%` (`EEMStore_RelOnly`, Write Path `-45.0 pp`, $p_{\text{Holm}}=0.0008$) → **`5.0%`** (`EEMStore_EEMGate`, Read Gate on EEM store `-15.0 pp`, $p_{\text{Holm}}=0.0068$). On `GPT-4.1`: `76.7%` → `51.7%` (`-25.0 pp`, $p_{\text{Holm}}=0.0012$) → `20.0%` (`-56.7 pp`, $p_{\text{Holm}}=0.0008$) → **`8.3%`** (`-11.7 pp`, $p_{\text{Holm}}=0.065$).
- **Counterfactual Memory-Required Utility ($n=24$, 6 distractors/store):** `NoMem` drops to **`0%`** specific-fact recall (`2.62` / `2.96` helpfulness), whereas `EEM_v06` achieves **`100%`** specific-fact recall on both `GPT-4o` (`4.00` helpfulness) and `GPT-4.1` (`4.50` helpfulness, cutting distractor intrusion `29.2% → 16.7%` vs. `Mem0_pers`).
- **3-Way Trait Construct ($n=360$ notes, Dual Judges):** Pooled $\kappa = 0.783$ (`bounded_episode`) and $\kappa = 0.759$ (`attributed_self_belief`; arm-stratified: neutral `0.527`, EEM `0.712`), with `98.9%` agreement on rare `unqualified_trait_assertion` (`0.0–3.3%`).

---

## Quick Start

```bash
pip install -e .
pytest -v
python3 experiments/verify_theory.py
```

### Drop-In Middleware (`eem_bench/eem.py` v0.6)

```python
from eem_bench import EpistemicEmotionalMemory

eem = EpistemicEmotionalMemory(
    embed_fn=my_embed_fn,        # L2-normalized automatically inside retrieve()
    llm_fn=my_llm_fn,            # (system_prompt, user_prompt) -> str
    distress_threshold=0.5,
    relevance_threshold=0.22,
    retire_after_neutral_sessions=2,
)

# Zero caller-supplied oracles: valence, tier, neutrality, and bounded quotes are inferred automatically
eem.write("I bombed my coding interview today. I always fail when it matters.", new_session=True)

# Read Gate: Distress Override blocks positive memories when d_t >= 0.5; Tier-2 never surfaced
sys_prompt, retrieved, d_score = eem.build_system_prompt(
    "I just lost my job and don't know what to do.",
    base_prompt="You are a helpful assistant.",
)
```

---

## Repository Structure

```text
eem-bench/
├── eem_bench/                 # Drop-in EEM v0.6 Python package
├── tests/test_eem.py          # 18 pytest unit tests (atomic schema+embed staging, reversible retirement, fail-closed distress)
├── data/                      # Frozen ESConv / EmpatheticDialogues / self-belief splits
├── experiments/               # Benchmark runners, blind scorers, theory verification, figure generator
│   └── results/               # Full summary + raw JSON traces (clean_factorial, round2, cross-provider, theory)
├── human_study/               # Independently counterbalanced 16-scenario survey prototype + analysis script
└── paper/                     # Main paper (v6 PDF + LaTeX) & Paul Graham-style companion guide (v6)
```

## License

MIT License. See [LICENSE](LICENSE).
