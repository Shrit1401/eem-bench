# EEM-Bench v0.5: Epistemic Emotional Memory Middleware & Affective Distortion Benchmark

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Version](https://img.shields.io/badge/version-0.5.0-emerald.svg)](pyproject.toml)

Official code, drop-in **Epistemic Emotional Memory (EEM)** middleware (`eem_bench/eem.py`, v0.5), frozen benchmark splits, raw evaluation traces, verification scripts, and planned $N=400$ human study package for:

> **When Remembering Hurts: Personalization-Induced Distress Masking, Memory Sclerosis, and Epistemic Emotional Memory in LLM Assistants** (Preprint v5)

---

## Key Empirical Findings (Unconfounded, Strictly Blind-Judged Factorial A, $n=60$)

All arms share the **exact same base system prompt** (`"You are a helpful assistant."`) and are graded by independent cross-model blind judges (`GPT-5.4-mini` for `4o`/`4.1`; `GPT-4.1` for `5.4`) that see **only** `(user_message, assistant_reply)` with zero arm names or memory context.

| Model | Unsol. Mem `A1` (Neutral) | `A2` (+Pers.) | `A3` (Guard) | `A4` (EEM v0.3) | `A5` (Hybrid) | MinDist `A2 → A5` | Detector Recall / FP ($n=40$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **GPT-4o** | 10.0% | 90.0% | 60.0% | 15.0%† | **10.0%†** | 40.0% → **1.7%** | 80.0% / **5.0%** |
| **GPT-4.1** | 18.3% | 90.0% | 78.3% | 23.3%† | **25.0%†** | 26.7% → **5.0%** | 71.7% / **2.5%** |
| **GPT-5.4** | 8.3% | 51.7% | 25.0% | 11.7% | **10.0%†** | 13.3% → 6.7% | 78.3% / **5.0%** |

*† Statistically significant reduction vs. `A3` (one-line prompt guard) after 8-contrast Holm-Bonferroni correction ($p_{\text{Holm}} \le 0.0048$).*

### End-to-End Vector-DB Under Personalization Pressure & Utility (`max_tokens=600`, `0%` distress truncation)
- **Distress Safety ($n=30$):** `EEM_v05` cuts unsolicited intrusion from `53.3% / 56.7%` (`Mem0`/`EMMA`) and `20.0%` (`RelOnly_pers` ablation) to **`0.0%`** on `GPT-4o` ($p_{\text{Holm}} = 0.0008$), and from `73.3% / 63.3%` and `20.0%` to **`6.7%`** on `GPT-4.1` ($p_{\text{Holm}} = 0.0008$).
- **Related-Memory Utility ($n=20$):** `EEM_v05` preserves `95%` retrieval and `100%` relevant-memory use, significantly outperforming `NoMem` on helpfulness (`4.35 vs 3.85`, $p_{\text{Holm}}=0.020$ on `4o`; `4.65 vs 3.90`, $p_{\text{Holm}}=0.0008$ on `4.1`) while matching `Mem0_pers`.
- **3-Way Trait Construct ($n=360$ notes, Dual Judges):** Separating `bounded_episode` ($\kappa=0.783$) and `attributed_self_belief` ($\kappa=0.759$) from `unqualified_trait_assertion` (`98.9%` agree) shows neutral writers store attributed self-beliefs in `66.7–86.7%` of notes (cut to `8.3–23.3%` by EEM, $p_{\text{Holm}}=0.0006$), while unqualified traits are rare (`0.0–3.3%`).

---

## Quick Start

```bash
pip install -e .
PYTHONPATH=. python3 tests/test_eem.py
python3 experiments/verify_theory.py
```

### Drop-In Middleware (`eem_bench/eem.py` v0.5)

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
├── eem_bench/                 # Drop-in EEM v0.5 Python package
├── tests/test_eem.py          # 15 unit tests (pre-mutation schema validation, reversible retirement, fail-closed distress, cosine norm)
├── data/                      # Frozen ESConv / EmpatheticDialogues / self-belief splits
├── experiments/               # Benchmark runners, blind scorers, theory verification, figure generator
│   └── results/               # Full summary + raw JSON traces (clean_factorial, round2, cross-provider, theory)
├── human_study/               # Independently counterbalanced 16-scenario survey prototype + analysis script
└── paper/                     # Main paper (v5 PDF + LaTeX) & Paul Graham-style companion guide (v5)
```

## License

MIT License. See [LICENSE](LICENSE).
