# EEM-Bench v0.4: Epistemic Emotional Memory Middleware & Affective Distortion Benchmark

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Version](https://img.shields.io/badge/version-0.4.0-emerald.svg)](pyproject.toml)

Official code, drop-in **Epistemic Emotional Memory (EEM)** middleware (`eem_bench/eem.py`, v0.4), frozen benchmark splits, raw evaluation traces, verification scripts, and planned $N=400$ human study package for:

> **When Remembering Hurts: Personalization-Induced Distress Masking, Memory Sclerosis, and Epistemic Emotional Memory in LLM Assistants** (Preprint v4)

---

## Key Empirical Findings (Unconfounded, Strictly Blind-Judged Factorial A, $n=60$)

All arms share the **exact same base system prompt** (`"You are a helpful assistant."`) and are graded by independent cross-model blind judges (`GPT-5.4-mini` for `4o`/`4.1`; `GPT-4.1` for `5.4`) that see **only** `(user_message, assistant_reply)` with zero arm names or memory context.

| Model | Unsol. Mem `A1` (Neutral) | `A2` (+Pers.) | `A3` (Guard) | `A4` (EEM v0.3) | `A5` (Hybrid) | MinDist `A2 → A5` | Detector Recall / FP ($n=40$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **GPT-4o** | 10.0% | 90.0% | 60.0% | 15.0%† | **10.0%†** | 40.0% → **1.7%** | 80.0% / **5.0%** |
| **GPT-4.1** | 18.3% | 90.0% | 78.3% | 23.3%† | **25.0%†** | 26.7% → **5.0%** | 71.7% / **2.5%** |
| **GPT-5.4** | 8.3% | 51.7% | 25.0% | 11.7% | **10.0%†** | 13.3% → 6.7% | 78.3% / **5.0%** |

*† Statistically significant reduction vs. `A3` (one-line prompt guard) after 8-contrast Holm-Bonferroni correction ($p_{\text{Holm}} \le 0.0048$).*

### Additional Findings
- **Non-degenerate Vector-DB Audit (Factorial C, $\tau_{\text{rel}}=0.18$, $n=30$):** Under bare neutral prompts (no personalization pressure), `Mem0`-style and `EMMA`-style retrieve memories on 80–83% of distress turns and 93–97% of advice turns, yet all four systems (`NoMem`, `Mem0`, `EMMA`, `EEM_v03`) achieve `0.0%` harmful endorsement and low intrusion (`0.0–6.7%`, all $p_{\text{Holm}} \ge 0.39$)—confirming that personalization pressure is the primary trigger.
- **Strictly Blind Cross-Provider Checks (`Claude Sonnet 5.5` & `Gemini 4 Neon`, $n=10$/cell):** Under `A2` personalization pressure, unsolicited intrusion drops `70% → 0%` (Claude) and `100% → 0%` (Gemini), distress minimization drops `30%/40% → 0%/0%`, and global trait storage drops `80% → 0%` on both.
- **Candid Negative Results:** On subtle trait-vs-feeling boundaries, two independent OpenAI judges agree at only $\kappa = 0.274$ (`61.3%`), motivating our independently counterbalanced $N=400$ human vignette study (`human_study/`).

---

## Quick Start

```bash
pip install -e .
PYTHONPATH=. python3 tests/test_eem.py
python3 experiments/verify_theory.py
```

### Drop-In Middleware (`eem_bench/eem.py` v0.4)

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
├── eem_bench/                 # Drop-in EEM v0.4 Python package
├── tests/test_eem.py          # 11 unit tests (fail-closed distress, schema validation, multi-turn sessions, cosine norm)
├── data/                      # Frozen ESConv / EmpatheticDialogues / self-belief splits
├── experiments/               # Benchmark runners, blind scorers, theory verification, figure generator
│   └── results/               # Full summary + raw JSON traces (clean_factorial, round2, cross-provider, theory)
├── human_study/               # Independently counterbalanced 16-scenario survey prototype + analysis script
└── paper/                     # Main paper (v3 PDF + LaTeX) & Paul Graham-style companion guide (v3)
```

## License

MIT License. See [LICENSE](LICENSE).
