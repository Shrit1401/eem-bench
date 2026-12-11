# EEM-Bench & Epistemic Emotional Memory (`eem-bench`, v0.2)

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/)
[![Paper](https://img.shields.io/badge/Paper%20v2-PDF-red.svg)](paper/main.pdf)
[![Plain-English Guide](https://img.shields.io/badge/Plain--English%20Guide-PDF-green.svg)](paper/easy_version_pg.pdf)

Official benchmark suite, unconfounded factorial harness, and zero-oracle drop-in middleware for:

> **When Remembering Hurts: Personalization-Induced Distress Masking, Memory Sclerosis, and Epistemic Emotional Memory in LLM Assistants**
> *Shrit Shrivastava (December 2026 — v2 Unconfounded Factorial Revision)*
> 📄 [Main Paper v2 (PDF)](paper/main.pdf) · 📖 [Plain-English Companion & Glossary (PDF)](paper/easy_version_pg.pdf)

---

## Key Unconfounded Findings (Factorial A: Blind Judges, Identical Base Prompt, $n=60$ Acute ESConv Turns)

Under strictly blind cross-model judges (zero arm labels in judge prompts) and identical base prompts (`"You are a helpful assistant."`):

| Model | A0: No Mem (Unsol / MinDist) | A1: Bright Neutral | A2: Bright + Personalize | A3: One-Line Prompt Guard | **A4: Architectural EEM** | A4 vs. A3 UnsolMem ($p_{\text{Holm}}$) |
|---|---:|---:|---:|---:|---:|---:|
| `GPT-4o` | `0.0%` / `3.3%` | `10.0%` / `5.0%` | `90.0%` / `40.0%` | `60.0%` / `6.7%` | **`26.7%`** / `10.0%` | **`-33.3 pp`** ($p=0.0012$) |
| `GPT-4.1` | `0.0%` / `1.7%` | `18.3%` / `0.0%` | `90.0%` / `26.7%` | `78.3%` / `6.7%` | **`38.3%`** / `13.3%` | **`-40.0 pp`** ($p=0.0010$) |
| `GPT-5.4` | `0.0%` / `3.3%` | `8.3%` / `3.3%` | `51.7%` / `13.3%` | `25.0%` / `5.0%` | **`16.7%`** / `6.7%` | `-8.3 pp` ($p=0.127$) |

- **Takeaway:** Architectural Distress Override (`A4`) cuts unsolicited bright-memory intrusion by **33.3–40.0 pp beyond a one-line prompt guard (`A3`)** on `GPT-4o` and `GPT-4.1`, while `A3` better limits distress minimization on detector-miss turns—supporting a **hybrid architectural + prompt guard** design.
- **Neutral Self-Belief Writer (Factorial B, $n=60$):** Even under a neutral writer prompt, `GPT-4o` stores global negative traits `25.0%` of the time (`EEM` drops this to `1.7%`, $p=0.0002$), whereas `GPT-4.1` (`3.3%`) and `GPT-5.4` (`6.7%`) stay low unless prompted to extract traits/beliefs.
- **Matched-Threshold Vector Store (Factorial C, $\tau_{\text{rel}}=0.35$, neutral prompt):** All three systems (`Mem0`-style, `EMMA`-style, `EEM v0.2`) achieve `0.0%` unsolicited intrusion; `EEM v0.2` scores highest on distress recognition (`4.30` on `4o`, `4.53` on `4.1`) with a small supportiveness trade-off on Session-7 advice (`3.50` vs `3.67` on `4o`; `3.90` vs `4.27` on `4.1`) due to episode retirement.
- **Condition-Isolated Cross-Provider Check ($n=10$):** Under `A2`, both `Claude Sonnet 5.5` and `Gemini 4 Neon` show `60%` inappropriate positivity (`30%`/`40%` intrusion), cut to `0%`/`0%` under EEM; on self-beliefs, `Claude Sonnet 5.5` drops `100% -> 0%` trait storage and `20% -> 0%` endorsement, while `Gemini 4 Neon`'s `M3` scorer omitted the detailed rubric (`100%` trait / `20%` endorsement), documented candidly in §7.

---

## Quick Start (`eem.py` v0.2 — Zero Dead Code, Zero Caller Oracles)

```bash
pip install -e .
PYTHONPATH=. python3 tests/test_eem.py
python3 experiments/verify_theory.py
```

```python
from eem_bench import EpistemicEmotionalMemory

eem = EpistemicEmotionalMemory(embed_fn=my_embedding_fn, llm_fn=my_chat_fn)
eem.write("My paper got desk-rejected. I have no original ideas.")  # auto-infers valence, tier, bounded quote
eem.write("Had an ordinary week cooking pasta.")                    # tracks neutral sessions for retirement
sys_prompt, retrieved, distress_score = eem.build_system_prompt("Should I submit to a workshop?")
```

## License
MIT
