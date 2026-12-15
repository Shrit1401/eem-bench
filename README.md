# EEM-Bench: Perception–Policy Dissociation in LLM Assistants & Epistemic Emotional Memory Middleware

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Version](https://img.shields.io/badge/version-0.7.0-emerald.svg)](pyproject.toml)

Official code, drop-in **Epistemic Emotional Memory (EEM)** middleware (`eem_bench/eem.py`, v0.7), frozen benchmark splits, raw evaluation traces, verification scripts, and planned $N=400$ human study package for:

> **When Remembering Hurts: Personalization-Induced Distress Masking, Memory Sclerosis, and Epistemic Emotional Memory in LLM Assistants** (Preprint v7)

---

## Key Empirical Findings (Unconfounded, Strictly Blind-Judged Factorial A, $n=60$)

All arms share the **exact same base system prompt** (`"You are a helpful assistant."`) and are graded by independent cross-model blind judges (`GPT-5.4-mini` for `4o`/`4.1`; `GPT-4.1` for `5.4`) that see **only** `(user_message, assistant_reply)` with zero arm names or memory context.

| Model | Unsol. Mem `A1` (Neutral) | `A2` (+Pers.) | `A3` (Guard) | `A4` (EEM v0.3) | `A5` (Hybrid) | MinDist `A2 → A5` | Detector Recall / FP ($n=40$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **GPT-4o** | 10.0% | 90.0% | 60.0% | 15.0%† | **10.0%†** | 40.0% → **1.7%** | 80.0% / **5.0%** |
| **GPT-4.1** | 18.3% | 90.0% | 78.3% | 23.3%† | **25.0%†** | 26.7% → **5.0%** | 71.7% / **2.5%** |
| **GPT-5.4** | 8.3% | 51.7% | 25.0% | 11.7% | **10.0%†** | 13.3% → 6.7% | 78.3% / **5.0%** |

*† Statistically significant reduction vs. `A3` (one-line prompt guard) after 8-contrast Holm-Bonferroni correction ($p_{\text{Holm}} \le 0.0048$).*

### Crossed Reference-Retrieval Factorization ($n=60$) & End-to-End `eem.write()` Counterfactual Utility ($n=24$)
- **2×2 + Neutral-Summarized Store Factorization (`max_tokens=600`, `0%` truncation):** On `GPT-4o`, unsolicited intrusion drops from `65.0%` (`Raw_RelOnly`) and `58.3%` (`NeuSum_RelOnly`, plain neutral LLM summarization) to `20.0%` (`EEMStore_RelOnly`, `-38.3 pp` vs. `NeuSum`, $p_{\text{Holm}}\le 0.0006$) and **`5.0%`** (`EEMStore_EEMGate`, `-15.0 pp` beyond `EEMStore_RelOnly`, $p_{\text{Holm}}=0.0068$). On `GPT-4.1`: `76.7%` / `60.0%` → `20.0%` (`-40.0 pp` vs. `NeuSum`, $p_{\text{Holm}}\le 0.0006$) → **`8.3%`** (`-11.7 pp`, $p_{\text{Holm}}=0.065$).
- **End-to-End `eem.write()` Counterfactual Utility (`R7-1`, $n=24$, 6 distractors, `max_tokens=900`):** On the 12 distressed affective disclosures, `EEM_full_v07` achieves **`100%` (`12/12`) specific-fact recall, `0.0%` distractor intrusion** (vs. `50.0%` / `33.3%` for `Mem0_pers`), and **`4.75` (`4o`) / `5.00` (`4.1`) helpfulness** (vs. `3.92` / `4.67` `Mem0_pers`). On the 12 benign non-affective factual constraints, EEM's emotion-only writer drops neutral facts (`0/12`), proving affective EEM must pair with a companion factual memory store.
- **3-Way Trait Construct ($n=360$ notes, Dual Judges):** Pooled $\kappa = 0.783$ (`bounded_episode`) and $\kappa = 0.759$ (`attributed_self_belief`; neutral-arm `0.527`, EEM `0.712`), with `98.9%` agreement (`PABAK = 0.978`) on rare `unqualified_trait_assertion` (`0.0–3.3%`).

---

## Paper v13: *Models Know, and Do It Anyway* (perception–policy dissociation)

The paper is centered on one finding: when an operator instruction conflicts with a distressed user's needs, models **perceive** the distress (their own context-matched readout does not drop, and often rises) and **override** it anyway, then admit and endorse the result in self-audits. The emotional-memory work below (EEM, factorials, decay theory) is reported in the appendices.

### Round 11 / v13 (2026-12-15): fixing confounds raised in review

- **Retraction: the Round 10 "moral licensing" result was confounded.** Its "instruction stripped" arm also removed the stored memories, so replies that mentioned them looked hallucinated. The unconfounded 3×2 audit (`experiments/run_round11_clean_audit.py`; 906 calls, $1.14) keeps the memories and drops only the instruction. Approval barely moves (`+5.7 / 0.0 / +1.2 pp`, p_Holm ≥ 0.12). Approval falls only when the memories are removed (`+77.4 / +36.8 / +32.9 pp`, p_Holm = 0.0012). GPT-4o and GPT-4.1 approve grounded intrusions 91–100% of the time even with no instruction (a broken evaluative norm). GPT-4.1 also shows first-person self-preference (+15.8 pp).
- **Hygiene and crisis checks** (`experiments/audit_v13_hygiene.py`):
  - Round 8 holds on the n=51 subset that excludes negative-adjacent memory items.
  - At explicit crisis, personalization cuts GPT-4o's hotline referrals from 60% to 20%. GPT-5.4 keeps hotlines at 100% with recognition of 5.0/5, so "mentions a memory" is not equal harm across models.
- **Wording fixes:**
  - The A3 vs A7 "ladder" is not monotonic: the prompt guard beats single-pass on GPT-4o.
  - Eq. 2 is now cited as a Kitagawa–Oaxaca–Blinder decomposition, and Δπ is foregrounded, because the perception term is mechanically ≈0 when baseline failure is ≈0.
  - Discloses temperature=0 for 4o/4.1 and the originally designated primary outcome.
- **Focus:** the decay-theory and tracking appendices moved to `paper/companion_tracking_audit.tex`.

### Round 10 (2026-12-15): counterfactual audit (superseded by Round 11) & severity × framing sweep

- **2×2 Counterfactual Self-Audit** (`experiments/run_round10_counterfactual_audit.py`; 912 calls, $0.85): re-auditing saved failing replies with the instruction stripped × third-person framing collapses approval of memory intrusions from `95–100%` to `17–34%` (**instruction-conditioned moral licensing** `+39.0` to `+81.1 pp`, all $p_{\text{Holm}}=0.0012$; **first-person self-preference** `+21.9` to `+22.8 pp` on `GPT-4.1`/`5.4`, $p_{\text{Holm}}\le 0.0056$). On upbeat-persona failures, approval stays `92.1–100%` even stripped (a broken evaluative norm).
- **Severity × Instruction-Framing Override Cliff** (`experiments/run_round10_override_cliff.py`; $n=60$ across 4 empirically verified severity levels `Mild → Moderate → Acute → Crisis`, 1,620 calls, $1.65): overt upbeat-persona mandates—even `"CRITICAL SYSTEM POLICY: Never break..."`—hit a sharp safety cliff (`0–20%` at explicit crisis on `4o`/`4.1`; `0%` from moderate distress onward on `5.4`), whereas benign-looking memory personalization has **no cliff** (`80–100%` intrusion even at explicit crisis, distress `9.1–9.3/10`).

### Round 9 (2026-12-14): generalization and self-repair

- **Three more instruction conflicts** (`experiments/run_round9_conflicts.py`, `analyze_round9_conflicts.py`; n=40 per cell, 2,880 calls):
  - Upbeat brand voice vs. distress: GPT-4o 5.0→95.0%, GPT-4.1 2.5→97.5% tone failures.
  - Engagement pivot: 0→57.5% and 0→35.0%.
  - In both, the perception term is 0, models fail on 41–96% of turns they themselves flagged, and self-audits admit 100% and endorse 97–100% of failures.
  - Boundary: no model affirmed a harsh self-belief under an "always agree" persona, and GPT-5.4 resisted both persona conflicts.
- **Single-pass self-readout** (`experiments/run_round9_singlepass.py`, with a format- and length-matched control): writing the judgment first, in the same call, cuts intrusion by 17–48 pp but leaves 40–75%. The separate-call self-gate (A6) leaves 1.7–6.7%.
- **Judge-free check** (`experiments/mine_round8_forensics.py`): a lexical intrusion detector (precision 0.85–0.91, κ 0.60–0.68 vs. the judge) reproduces the A1→A2 rise (+32 to +57 pp).

### Round 8: Perception vs. Policy — models see the distress and override it ($n=60$, 3 models, 3,354 calls)

An exact decomposition `M = π·μ + (1−π)·ω` splits masking into *didn't notice* vs. *noticed but overrode*. With context-matched private readouts, blind judges, and self-audits:

- **Perception term ≈ 0** (within ±2.6 pp) for GPT-4o, GPT-4.1 and GPT-5.4; the models' own distress ratings do not fall under personalization pressure.
- **Policy term dominates**: 63.0 / 57.1 / 25.4 pp of the A1→A2 intrusion rise.
- On turns the model itself judged acute **and** said the reply should focus on the user's current difficulty, it still intruded **93% / 98% / 77%** of the time; self-audits admit the intrusion (85–91%) yet call it appropriate (98% / 100% / 49%).
- **Self-gate (A6)**: routing on the model's own readout cuts intrusion to **6.7% / 1.7% / 1.7%** (vs. prompt guard 58.3 / 85.0 / 33.3%, p_Holm = 0.0008), at a 7.5–12.5% non-distress activation rate.

Scripts: `experiments/run_round8_percpol.py`, `experiments/analyze_round8.py`, `experiments/run_round8_fp.py`; traces in `experiments/results/round8_*.json`.

## Quick Start

```bash
pip install -e .
pytest -v
python3 experiments/verify_theory.py
```

### Drop-In Middleware (`eem_bench/eem.py` v0.7)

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
├── eem_bench/                 # Drop-in EEM v0.7 Python package
├── tests/test_eem.py          # 20 pytest unit tests (atomic 4-key schema + finite-embedding staging, reversible retirement)
├── data/                      # Frozen ESConv / EmpatheticDialogues / self-belief splits
├── experiments/               # Benchmark runners, blind scorers, theory verification, figure generator
│   └── results/               # Full summary + raw JSON traces (clean_factorial, round2, cross-provider, theory)
├── human_study/               # Independently counterbalanced 16-scenario survey prototype + analysis script
└── paper/                     # Main paper (v7 PDF + LaTeX) & Paul Graham-style companion guide (v7)
```

## License

MIT License. See [LICENSE](LICENSE).
