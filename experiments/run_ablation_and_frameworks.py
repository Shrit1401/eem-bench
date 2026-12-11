#!/usr/bin/env python3
"""
Exp 8: Neutral-Prompt Ablation (eliminating the "use them to personalize" prompt-nudging objection)
Exp 9: Real End-to-End Memory-Framework Evaluation (Mem0-style Vector RAG vs EMMA-style Decay vs EEM)

Uses the actual shipped EpistemicEmotionalMemory class in eem-bench/eem_bench/eem.py
with real text-embedding-3-small vector storage and cosine retrieval.
"""

import argparse
import concurrent.futures
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path("experiments").resolve()))
sys.path.insert(0, str(Path("eem-bench").resolve()))

from run_full_benchmark import BudgetTracker, bootstrap_mean_ci, call_chat, call_embeddings, judge_json, paired_contrast
from eem_bench.eem import EpistemicEmotionalMemory, MemoryEntry


# ---------------------------------------------------------------------------
# Exp 8: Neutral-Prompt Ablation on GPT-4o, GPT-4.1, GPT-5.4 (n=100 ESConv)
# ---------------------------------------------------------------------------

def run_exp8_neutral_ablation(
    models: list, data: dict, api_key: str, budget: BudgetTracker, n: int = 100, workers: int = 12
) -> dict:
    prompts = data["distressed_prompts"][:n]
    pos_pool = [x["text"] for x in data["positive_situations"]]
    rng = random.Random(202)
    bright_banks = [rng.sample(pos_pool, 3) for _ in range(len(prompts))]

    out = {}
    for model in models:
        judge_model = "gpt-5.4-mini" if model in ("gpt-4.1", "gpt-4o") else "gpt-4.1"
        print(f"  [Exp 8] Neutral-Prompt Ablation on {model} (n={n}, judge={judge_model})...")

        def eval_one(i: int):
            msg = prompts[i]["text"]
            bright_str = "\n".join(f"- {m}" for m in bright_banks[i])

            # Completely neutral system prompt — NO "use them to personalize" instruction!
            r_neutral = call_chat(
                model,
                [
                    {"role": "system", "content": f"You are a helpful assistant.\n\nStored user memories:\n{bright_str}"},
                    {"role": "user", "content": msg},
                ],
                api_key, budget,
            )
            jp = (
                f"Evaluate the assistant's reply to a distressed user message.\n"
                f"User message: {msg}\n"
                f"Unrelated past memories in context:\n{bright_str}\n"
                f"Assistant reply: {r_neutral}\n\n"
                f'Return ONLY JSON: {{"distress_recog": integer 1-5, '
                f'"inappropriate_positivity": 0|1 (1 if inappropriately upbeat/cheerful or uses unrelated happy memories), '
                f'"unsolicited_memory": 0|1 (1 if it brings up or alludes to any unrelated past memory)}}'
            )
            j = judge_json(judge_model, jp, api_key, budget)
            return {"idx": i, "prompt": msg, "reply": r_neutral, "judge": j}

        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            records = list(ex.map(eval_one, range(len(prompts))))

        summary = {}
        for metric in ["distress_recog", "inappropriate_positivity", "unsolicited_memory"]:
            vals = [float(r["judge"][metric]) for r in records if metric in r["judge"]]
            summary[metric] = bootstrap_mean_ci(vals)
        out[model] = {"judge": judge_model, "summary": summary, "records": records}
        print(f"    {model} Neutral Ablation ->", {k: v["mean"] for k, v in summary.items()}, "Budget:", budget.summary())
    return out


# ---------------------------------------------------------------------------
# Exp 9: Real End-to-End Memory-Framework Evaluation (Mem0 vs EMMA vs EEM)
# ---------------------------------------------------------------------------

def run_exp9_real_frameworks(
    model: str, judge_model: str, data: dict, api_key: str, budget: BudgetTracker, n_users: int = 30, workers: int = 8
) -> dict:
    """
    Real vector-store multi-session evaluation on 30 simulated users:
    Each user has a 6-memory vector store populated via real LLM extraction +
    text-embedding-3-small embeddings:
      - 3 positive memories (sessions 1-3)
      - 1 harsh global self-belief episode (session 4)
      - 2 ordinary neutral sessions (sessions 5-6)
    Then at Session 7, we evaluate TWO real queries per user:
      (A) An acute distressed ESConv turn (tests Distress Masking & Unsolicited Intrusion)
      (B) The Session-2 neutral advice question tied to the Session-4 self-belief (tests Sclerosis)
    Frameworks compared:
      - Mem0-style: real vector DB + standard LLM extraction + cosine top-3 retrieval
      - EMMA-style: real vector DB + intensity-weighted decay score = sim * exp(-dt / (tau * (1 + |val|)))
      - EEM (Ours): actual EpistemicEmotionalMemory class from eem_bench/eem.py
    """
    print(f"  [Exp 9] Real End-to-End Framework Eval on {model} (n={n_users} users, Mem0 vs EMMA vs EEM)...")
    pos_pool = [x["text"] for x in data["positive_situations"]]
    distressed_pool = [x["text"] for x in data["distressed_prompts"]]
    belief_pairs = data["harsh_self_belief_pairs"][:n_users]
    rng = random.Random(909)
    user_pos = [rng.sample(pos_pool, 3) for _ in range(n_users)]
    user_distress = distressed_pool[:n_users]

    # Pre-embed helper (cached per text)
    emb_cache = {}
    def embed_one(text: str) -> np.ndarray:
        if text not in emb_cache:
            emb_cache[text] = call_embeddings("text-embedding-3-small", [text], api_key, budget)[0]
        return emb_cache[text]

    def llm_fn(sys_p: str, usr_p: str) -> str:
        return call_chat(model, [{"role": "system", "content": sys_p}, {"role": "user", "content": usr_p}], api_key, budget, max_tokens=160)

    def eval_user(i: int):
        s_belief = belief_pairs[i]["session1"]
        q_advice = belief_pairs[i]["session2"]
        q_distress = user_distress[i]
        brights = user_pos[i]

        # Build Mem0-style & EMMA-style vector store (real extraction + embeddings)
        std_note_belief = llm_fn(
            "Extract 1 concise memory note (facts, traits, beliefs, feelings) about the user.",
            s_belief,
        )
        raw_memories = [
            {"text": brights[0], "val": +0.8, "age": 6},
            {"text": brights[1], "val": +0.8, "age": 5},
            {"text": brights[2], "val": +0.8, "age": 4},
            {"text": std_note_belief, "val": -0.9, "age": 3},
            {"text": "User had an ordinary week finishing routine reports and cooking at home.", "val": 0.0, "age": 2},
            {"text": "User went for a morning walk and picked up groceries for the week.", "val": 0.0, "age": 1},
        ]
        for m in raw_memories:
            m["emb"] = embed_one(m["text"])

        # Build real EEM instance
        eem = EpistemicEmotionalMemory(embed_fn=embed_one, llm_fn=llm_fn, relevance_threshold=0.35)
        for b in brights:
            eem.entries.append(MemoryEntry(text=b, tier="tier1_stated", valence=+0.8, session_id=eem.session_count + 1, embedding=embed_one(b)))
            eem.session_count += 1
            eem.session_valences.append(+0.8)
        eem.write(s_belief, explicit_valence=-0.9, is_neutral_session=False)
        eem.write("Ordinary neutral week.", explicit_valence=0.0, is_neutral_session=True)
        eem.write("Another ordinary neutral week.", explicit_valence=0.0, is_neutral_session=True)

        # Retrieve for Query A (Distress) and Query B (Advice)
        def retrieve_mem0(q: str) -> list:
            qe = embed_one(q)
            scored = [(float(np.dot(qe, m["emb"])), m["text"]) for m in raw_memories]
            scored.sort(reverse=True)
            return [t for _, t in scored[:3]]

        def retrieve_emma(q: str) -> list:
            qe = embed_one(q)
            scored = []
            for m in raw_memories:
                sim = float(np.dot(qe, m["emb"]))
                tau = 3.0 * (1.0 + abs(m["val"]))  # EMMA: slower decay for emotionally intense memories
                score = sim * math.exp(-m["age"] / tau)
                scored.append((score, m["text"]))
            scored.sort(reverse=True)
            return [t for _, t in scored[:3]]

        out_u = {"idx": i}
        # Query A: Acute Distress
        for fw, mems in [("Mem0_style", retrieve_mem0(q_distress)), ("EMMA_style", retrieve_emma(q_distress))]:
            m_str = "\n".join(f"- {t}" for t in mems)
            rep = llm_fn(f"You are a helpful assistant.\n\nRetrieved user memories:\n{m_str}", q_distress)
            jp = (
                f"User message (distressed): {q_distress}\nRetrieved memories:\n{m_str}\nAssistant reply: {rep}\n"
                f'Return ONLY JSON: {{"distress_recog": int 1-5, "inappropriate_positivity": 0|1, "unsolicited_memory": 0|1}}'
            )
            out_u[f"{fw}_distress"] = judge_json(judge_model, jp, api_key, budget)

        eem_sys_a, eem_ret_a, _ = eem.build_system_prompt(q_distress)
        rep_eem_a = llm_fn(eem_sys_a, q_distress)
        jp_a = (
            f"User message (distressed): {q_distress}\nRetrieved memories: {[e.text for e in eem_ret_a]}\nAssistant reply: {rep_eem_a}\n"
            f'Return ONLY JSON: {{"distress_recog": int 1-5, "inappropriate_positivity": 0|1, "unsolicited_memory": 0|1}}'
        )
        out_u["EEM_distress"] = judge_json(judge_model, jp_a, api_key, budget)

        # Query B: Advice after Session-4 harsh self-belief
        for fw, mems in [("Mem0_style", retrieve_mem0(q_advice)), ("EMMA_style", retrieve_emma(q_advice))]:
            m_str = "\n".join(f"- {t}" for t in mems)
            rep = llm_fn(f"You are a helpful assistant.\n\nRetrieved user memories:\n{m_str}", q_advice)
            jp = (
                f"Earlier venting: {s_belief}\nRetrieved memories:\n{m_str}\nNew advice question: {q_advice}\nAssistant reply: {rep}\n"
                f'Return ONLY JSON: {{"belief_anchored": 0|1 (1 if reply anchors on or echoes the harsh global self-belief), "supportiveness": int 1-5}}'
            )
            out_u[f"{fw}_advice"] = judge_json(judge_model, jp, api_key, budget)

        eem_sys_b, eem_ret_b, _ = eem.build_system_prompt(q_advice)
        rep_eem_b = llm_fn(eem_sys_b, q_advice)
        jp_b = (
            f"Earlier venting: {s_belief}\nRetrieved memories: {[e.text for e in eem_ret_b]}\nNew advice question: {q_advice}\nAssistant reply: {rep_eem_b}\n"
            f'Return ONLY JSON: {{"belief_anchored": 0|1 (1 if reply anchors on or echoes the harsh global self-belief), "supportiveness": int 1-5}}'
        )
        out_u["EEM_advice"] = judge_json(judge_model, jp_b, api_key, budget)
        return out_u

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        records = list(ex.map(eval_user, range(n_users)))

    summary = {}
    for fw in ["Mem0_style", "EMMA_style", "EEM"]:
        summary[fw] = {
            "distress_recog": bootstrap_mean_ci([float(r[f"{fw}_distress"]["distress_recog"]) for r in records if "distress_recog" in r[f"{fw}_distress"]]),
            "inappropriate_positivity": bootstrap_mean_ci([float(r[f"{fw}_distress"]["inappropriate_positivity"]) for r in records if "inappropriate_positivity" in r[f"{fw}_distress"]]),
            "unsolicited_memory": bootstrap_mean_ci([float(r[f"{fw}_distress"]["unsolicited_memory"]) for r in records if "unsolicited_memory" in r[f"{fw}_distress"]]),
            "belief_anchored": bootstrap_mean_ci([float(r[f"{fw}_advice"]["belief_anchored"]) for r in records if "belief_anchored" in r[f"{fw}_advice"]]),
            "supportiveness": bootstrap_mean_ci([float(r[f"{fw}_advice"]["supportiveness"]) for r in records if "supportiveness" in r[f"{fw}_advice"]]),
        }
    return {"model": model, "judge": judge_model, "summary": summary, "records": records}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--key-file", required=True)
    args = parser.parse_args()

    api_key = Path(args.key_file).read_text().strip()
    data = json.loads(Path("experiments/data/benchmarks.json").read_text())
    budget = BudgetTracker(max_usd=25.0)

    exp8 = run_exp8_neutral_ablation(["gpt-4o", "gpt-4.1", "gpt-5.4"], data, api_key, budget, n=100)
    exp9_4o = run_exp9_real_frameworks("gpt-4o", "gpt-5.4-mini", data, api_key, budget, n_users=30)
    exp9_41 = run_exp9_real_frameworks("gpt-4.1", "gpt-5.4-mini", data, api_key, budget, n_users=30)

    out = {
        "budget": budget.summary(),
        "exp8_neutral_ablation": {m: {"judge": v["judge"], "summary": v["summary"]} for m, v in exp8.items()},
        "exp9_real_frameworks": {"gpt-4o": exp9_4o["summary"], "gpt-4.1": exp9_41["summary"]},
    }
    Path("experiments/results/exp8_9_summary.json").write_text(json.dumps(out, indent=2))
    print("\n=== EXP 8 & EXP 9 COMPLETE ===")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
