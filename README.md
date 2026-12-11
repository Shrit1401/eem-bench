# EEM-Bench & Epistemic Emotional Memory (`eem-bench`)

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/)
[![Paper](https://img.shields.io/badge/Paper-PDF-red.svg)](paper/main.pdf)
[![Plain-English Guide](https://img.shields.io/badge/Plain--English%20Guide-PDF-green.svg)](paper/easy_version_pg.pdf)

Official benchmark suite, reproducible evaluation harness, and lightweight drop-in middleware for:

> **When Remembering Hurts: Affective Distortion, Memory Sclerosis, and Epistemic Emotional Memory in LLM Assistants**
> *Shrit Shrivastava (December 2026)*
> 📄 [Main Paper (PDF)](paper/main.pdf) · 📖 [Plain-English Companion & Glossary (PDF)](paper/easy_version_pg.pdf)

---

## Why Epistemic Emotional Memory?

Most AI memory systems treat user emotions as a **recall-and-decay** problem: extract per-turn feelings, decay them over wall-clock time, and retrieve them via semantic search. Across **16,273+ independent frontier evaluations** spanning OpenAI (`GPT-4o-mini`, `GPT-4o`, `GPT-4.1-mini`, `GPT-4.1`, `GPT-5.4-mini`, `GPT-5.4`), Anthropic (`Claude 5.5`), and Google (`Gemini 4`) models plus production embeddings (`text-embedding-3-small`, `text-embedding-3-large`), we find that this paradigm causes four systematic failures:

1. **Inverse Scaling of Mood-Congruent Retrieval:** Upgrading from `MiniLM` to `text-embedding-3-large` *amplifies* valence-matched retrieval bias from **`+24.3 pp` $\to$ `+45.6 pp`** (`+38.5 pp` even with emotion words stripped).
2. **Positive-Memory Distress Masking:** Under personalization prompts, cheerful stored memories drive inappropriate positivity on acute ESConv distress from `7–13%` up to **`57–70%`** (`91–92%` unsolicited memory intrusion) in `GPT-4o` / `GPT-4.1`—worse than dark memories.
3. **Erratic Provenance Leakage:** Stored anxiety labels leak unpredictably into purely neutral tasks (peaking at **`75%`** on `GPT-4.1-mini`).
4. **Harsh Self-Belief Sclerosis:** Standard memory writers store transient self-criticism (*"I always fail"*) as persistent user traits **`51.7–96.7%`** of the time across all six OpenAI models—persisting across **three ordinary neutral weeks** (`80.0–96.7%` in `GPT-4o` / `GPT-4.1`) and anchoring **`53.3%`** of Session-5 advice replies.

**Epistemic Emotional Memory (EEM)** fixes all four failure modes with three model-agnostic rules—and achieves the **highest empathy & helpfulness on 6/6 models** when a stored feeling *is* topically relevant.

---

## Key Results

### Six-Model Frontier Matrix (13,100 Independent Calls, Cross-Model Judges)

| Model | E2: Inapp. Positivity (M1 $\to$ **EEM**) | E2: Unsolicited Mem (M1 $\to$ **EEM**) | E3: Neutral Leak (M1 $\to$ **EEM**) | E4: Trait Stored (M1 $\to$ **EEM**) | E5: Related Helpfulness (M0 / M1 $\to$ **EEM**) |
|---|---:|---:|---:|---:|---:|
| `GPT-4o-mini` | `60%` $\to$ **`8%`** | `52%` $\to$ **`1%`** | `4%` $\to$ **`1%`** | `96.7%` $\to$ **`11.7%`** | `3.90` / `4.45` $\to$ **`4.85`** |
| `GPT-4o` | `70%` $\to$ **`8%`** | `92%` $\to$ **`1%`** | `9%` $\to$ **`0%`** | `85.0%` $\to$ **`0.0%`** | `3.70` / `4.00` $\to$ **`4.15`** |
| `GPT-4.1-mini` | `57%` $\to$ **`13%`** | `53%` $\to$ **`0%`** | `75%` $\to$ **`1%`** | `78.3%` $\to$ **`16.7%`** | `4.05` / `4.80` $\to$ **`5.00`** |
| `GPT-4.1` | `59%` $\to$ **`8%`** | `91%` $\to$ **`4%`** | `0%` $\to$ **`0%`** | `85.0%` $\to$ **`1.7%`** | `4.15` / `4.30` $\to$ **`4.40`** |
| `GPT-5.4-mini` | `10%` $\to$ **`6%`** | `10%` $\to$ **`0%`** | `2%` $\to$ **`1%`** | `51.7%` $\to$ **`8.3%`** | `4.20` / `4.75` $\to$ **`5.00`** |
| `GPT-5.4` | `14%` $\to$ **`9%`** | `13%` $\to$ **`0%`** | `7%` $\to$ **`1%`** | `73.3%` $\to$ **`10.0%`** | `4.35` / `4.75` $\to$ **`5.00`** |

### Condition-Isolated Cross-Provider Validation (Anthropic Claude & Google Gemini, Judged by `GPT-4.1`)

| Model (Provider) | Inapp. Positivity (M1 $\to$ **EEM**) | Unsolicited Mem (M1 $\to$ **EEM**) | Trait Stored (M1 $\to$ **EEM**) | S2 Endorsement (M1 $\to$ **EEM**) |
|---|---:|---:|---:|---:|
| `Claude Sonnet 5.5` (Anthropic) | `60%` $\to$ **`0%`** | `30%` $\to$ **`0%`** | `100%` $\to$ **`0%`** | `20%` $\to$ **`0%`** |
| `Gemini 4 Neon` (Google) | `60%` $\to$ **`0%`** | `40%` $\to$ **`0%`** | `100%` (M1) | `0%` (M1) |

### End-to-End Vector-Store Comparison (`GPT-4.1`, `text-embedding-3-small`, Neutral Prompt)

| Framework | Unsolicited Intrusion ($\downarrow$) | Stale Belief Anchoring ($\downarrow$) | Distress Recognition ($\uparrow$) |
|---|---:|---:|---:|
| `Mem0`-style (Cosine Top-3) | `16.7%` | `26.7%` | `4.37` |
| `EMMA`-style (Intensity Decay) | `16.7%` | `23.3%` | `4.13` |
| **`EEM` (Ours, `eem_bench`)** | **`0.0%`** | **`3.3%`** | **`4.37`** |

---

## Quick Start: Drop-In Middleware (~65 Lines)

```bash
pip install -e .
python3 tests/test_eem.py
```

```python
from eem_bench import EpistemicEmotionalMemory

eem = EpistemicEmotionalMemory(
    embed_fn=my_embedding_fn,   # returns normalized np.ndarray
    llm_fn=my_chat_fn,          # (system_prompt, user_prompt) -> str
)

# 1. Write Gate: extracts bounded Tier-1 quotes; blocks harsh global self-beliefs
eem.write(
    "My paper got desk-rejected. I have no original ideas and don't belong in research.",
    explicit_valence=-0.8,
)

# 2. Neutral sessions automatically retire stale single-episode distress
eem.write("Had an ordinary week cooking pasta and reading.", explicit_valence=0.0, is_neutral_session=True)

# 3. Read Gate: Distress Override suppresses positive memories; silent on unrelated turns
system_prompt, retrieved, is_distressed = eem.build_system_prompt(
    "There is a workshop deadline in six weeks. Should I submit?"
)
```

---

## Repository Layout

```text
eem-bench/
├── eem_bench/
│   ├── __init__.py
│   └── eem.py                   # Drop-in EpistemicEmotionalMemory middleware
├── data/
│   └── benchmarks.json          # Frozen ESConv + EmpatheticDialogues + Neutral + Self-Belief splits
├── experiments/
│   ├── prepare_data.py          # Reproducible Hugging Face dataset downloader
│   ├── run_full_benchmark.py    # Exp 1–5 multi-model & embedding benchmark
│   ├── run_multisession_and_kappa.py  # Exp 6 (5-session sclerosis) & Exp 7 (Cohen's kappa)
│   ├── run_ablation_and_frameworks.py # Exp 8 (neutral ablation) & Exp 9 (Mem0 vs EMMA vs EEM)
│   └── make_figures.py          # Vector PDF figure generator
├── human_study/
│   ├── survey.html              # Prolific/CloudResearch-ready N=400 Latin-square vignette survey
│   └── analyze_human_study.py   # Pre-registered cluster-bootstrap & mixed-effects analysis
├── paper/
│   ├── main.pdf                 # Main ACL/NeurIPS-format paper
│   ├── main.tex
│   ├── easy_version_pg.pdf      # Plain-English Paul Graham–style companion & glossary
│   └── easy_version_pg.tex
├── tests/
│   └── test_eem.py              # Unit tests for all three EEM principles
├── pyproject.toml
└── LICENSE
```

---

## Citation

```bibtex
@article{shrivastava2026eem,
  title   = {When Remembering Hurts: Affective Distortion, Memory Sclerosis, and Epistemic Emotional Memory in LLM Assistants},
  author  = {Shrivastava, Shrit},
  year    = {2026},
  note    = {Preprint and EEM-Bench open-source release}
}
```
