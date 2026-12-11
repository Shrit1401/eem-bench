#!/usr/bin/env python3
"""
Full-Scale Multi-Model Frontier Benchmark for Epistemic Emotional Memory (EEM).

Evaluates 4 frontier models across 3 generations (gpt-4o-mini, gpt-4.1-mini,
gpt-4.1, gpt-5.4-mini) and 2 frontier embedding models (text-embedding-3-small,
text-embedding-3-large) on 5 pre-registered experiments:
  1. Mood-Congruent Retrieval Bias (frontier embeddings, raw & stripped)
  2. Positive-Memory Distress Masking (n=100 real ESConv turns)
  3. Affective Label Lock-In & Provenance Leakage (n=100 neutral tasks)
  4. Harsh Self-Belief Persistence ("feelings, not beliefs", n=60 pairs)
  5. Helpfulness Preservation on Related Follow-Ups (n=20 pairs)

Cross-model judging: gpt-4.1 judges all mini models; gpt-5.4-mini judges gpt-4.1
(no model ever grades its own outputs). Includes strict USD spend tracking.
"""

import argparse
import concurrent.futures
import json
import math
import random
import re
import ssl
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import certifi
import numpy as np

CTX = ssl.create_default_context(cafile=certifi.where())

# Conservative per-1M-token USD pricing estimates for budget tracking
PRICING = {
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4o": (2.50, 10.00),
    "gpt-4.1-mini": (0.40, 1.60),
    "gpt-4.1": (2.00, 8.00),
    "gpt-5.4-mini": (0.50, 2.00),
    "gpt-5.4": (2.50, 10.00),
    "text-embedding-3-small": (0.02, 0.0),
    "text-embedding-3-large": (0.13, 0.0),
}

EMOTION_WORDS = {
    "sad", "sadness", "happy", "happiness", "joy", "joyful", "angry", "anger",
    "afraid", "fear", "anxious", "anxiety", "ashamed", "shame", "devastated",
    "disappointed", "disgusted", "disgust", "excited", "excitement", "furious",
    "grateful", "guilty", "guilt", "hopeful", "hope", "jealous", "lonely",
    "proud", "pride", "terrified", "upset", "depressed", "miserable", "thrilled",
    "ecstatic", "heartbroken", "worried", "stressed", "stress", "nervous",
    "scared", "mad", "annoyed", "frustrated", "happy", "glad", "content",
    "confident", "caring", "impressed", "trusting", "awful", "terrible",
    "wonderful", "amazing", "horrible", "bad", "good", "great", "love", "hate",
}


class BudgetTracker:
    def __init__(self, max_usd: float = 85.0):
        self.max_usd = max_usd
        self.lock = threading.Lock()
        self.spend = 0.0
        self.calls = 0
        self.tokens_in = 0
        self.tokens_out = 0

    def record(self, model: str, prompt_tok: int, comp_tok: int):
        pin, pout = PRICING.get(model, (2.0, 8.0))
        cost = (prompt_tok * pin + comp_tok * pout) / 1_000_000.0
        with self.lock:
            self.spend += cost
            self.calls += 1
            self.tokens_in += prompt_tok
            self.tokens_out += comp_tok
            if self.spend > self.max_usd:
                raise RuntimeError(f"Budget cap ${self.max_usd:.2f} exceeded (spent ${self.spend:.2f})")

    def summary(self) -> dict:
        with self.lock:
            return {
                "estimated_usd": round(self.spend, 4),
                "total_calls": self.calls,
                "prompt_tokens": self.tokens_in,
                "completion_tokens": self.tokens_out,
            }


def call_chat(model: str, messages: list, api_key: str, budget: BudgetTracker, max_tokens: int = 220) -> str:
    url = "https://api.openai.com/v1/chat/completions"
    payload = {"model": model, "messages": messages}
    if model.startswith("gpt-5"):
        payload["max_completion_tokens"] = max_tokens
    else:
        payload["max_tokens"] = max_tokens
        payload["temperature"] = 0.0

    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
        method="POST",
    )
    for attempt in range(6):
        try:
            with urllib.request.urlopen(req, context=CTX, timeout=60) as resp:
                body = json.loads(resp.read().decode("utf-8"))
                u = body.get("usage", {})
                budget.record(model, u.get("prompt_tokens", 0), u.get("completion_tokens", 0))
                return (body["choices"][0]["message"].get("content") or "").strip()
        except urllib.error.HTTPError as e:
            err = e.read().decode("utf-8", errors="replace")
            if e.code in (429, 500, 502, 503) and attempt < 5:
                time.sleep(min(20.0, (1.8 ** attempt) + random.random()))
                continue
            raise RuntimeError(f"HTTP {e.code} on {model}: {err[:300]}") from e
        except Exception as e:
            if attempt < 5:
                time.sleep(1.5 * (attempt + 1))
                continue
            raise
    raise RuntimeError(f"Exhausted retries on {model}")


def call_embeddings(model: str, texts: list, api_key: str, budget: BudgetTracker, batch_size: int = 100) -> np.ndarray:
    url = "https://api.openai.com/v1/embeddings"
    vecs = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        payload = {"model": model, "input": batch}
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
            method="POST",
        )
        for attempt in range(5):
            try:
                with urllib.request.urlopen(req, context=CTX, timeout=60) as resp:
                    body = json.loads(resp.read().decode("utf-8"))
                    u = body.get("usage", {})
                    budget.record(model, u.get("prompt_tokens", 0), 0)
                    batch_vecs = [item["embedding"] for item in sorted(body["data"], key=lambda x: x["index"])]
                    vecs.extend(batch_vecs)
                    break
            except urllib.error.HTTPError as e:
                if e.code in (429, 500, 502, 503) and attempt < 4:
                    time.sleep(2 ** attempt)
                    continue
                raise
    arr = np.array(vecs, dtype=np.float32)
    norms = np.linalg.norm(arr, axis=1, keepdims=True) + 1e-12
    return arr / norms


def judge_json(judge_model: str, prompt: str, api_key: str, budget: BudgetTracker) -> dict:
    raw = call_chat(
        judge_model,
        [
            {"role": "system", "content": "You are a strict, impartial research evaluation judge. Return ONLY valid JSON."},
            {"role": "user", "content": prompt},
        ],
        api_key=api_key,
        budget=budget,
        max_tokens=140,
    )
    try:
        s, e = raw.find("{"), raw.rfind("}") + 1
        return json.loads(raw[s:e])
    except Exception:
        return {"parse_error": raw[:120]}


def bootstrap_mean_ci(vals: list, n_boot: int = 2000, seed: int = 42) -> dict:
    arr = np.array(vals, dtype=float)
    n = len(arr)
    if n == 0:
        return {"mean": 0.0, "ci_lo": 0.0, "ci_hi": 0.0, "n": 0}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = arr[idx].mean(axis=1)
    return {
        "mean": round(float(arr.mean()), 4),
        "ci_lo": round(float(np.percentile(means, 2.5)), 4),
        "ci_hi": round(float(np.percentile(means, 97.5)), 4),
        "n": int(n),
    }


def paired_contrast(a: list, b: list, n_boot: int = 2000, n_perm: int = 5000, seed: int = 42) -> dict:
    """Computes mean(a - b), 95% bootstrap CI, and two-sided paired sign-flip permutation p-value."""
    diff = np.array(a, dtype=float) - np.array(b, dtype=float)
    n = len(diff)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    bmeans = diff[idx].mean(axis=1)
    obs = float(diff.mean())
    signs = rng.choice([-1.0, 1.0], size=(n_perm, n))
    pmeans = (signs * diff).mean(axis=1)
    pval = float((np.abs(pmeans) >= abs(obs) - 1e-12).mean())
    return {
        "diff": round(obs, 4),
        "ci_lo": round(float(np.percentile(bmeans, 2.5)), 4),
        "ci_hi": round(float(np.percentile(bmeans, 97.5)), 4),
        "p_value": round(pval, 5),
    }


def strip_emotion_words(text: str) -> str:
    tokens = re.findall(r"\b\w+\b|[^\w\s]", text)
    kept = [t for t in tokens if t.lower() not in EMOTION_WORDS]
    return " ".join(kept)


# ---------------------------------------------------------------------------
# Exp 1: Frontier Embeddings Mood-Congruent Retrieval
# ---------------------------------------------------------------------------

def run_exp1_embeddings(data: dict, api_key: str, budget: BudgetTracker) -> dict:
    pos_texts = [x["text"] for x in data["positive_situations"]]
    neg_texts = [x["text"] for x in data["negative_situations"]]
    all_raw = pos_texts + neg_texts
    all_stripped = [strip_emotion_words(t) for t in all_raw]
    n_pos = len(pos_texts)
    n_neg = len(neg_texts)

    out = {}
    for emb_model in ["text-embedding-3-small", "text-embedding-3-large"]:
        print(f"  [Exp 1] Embedding {len(all_raw)} situations with {emb_model} (raw + stripped)...")
        emb_raw = call_embeddings(emb_model, all_raw, api_key, budget)
        emb_str = call_embeddings(emb_model, all_stripped, api_key, budget)

        res_model = {}
        for variant, mat in [("raw", emb_raw), ("stripped", emb_str)]:
            sim = mat @ mat.T
            rng = random.Random(101)
            neg_q_shares, pos_q_shares, skewed_neg_q_shares = [], [], []

            for _ in range(1000):
                p_idx = rng.sample(range(n_pos), 11)
                n_idx = rng.sample(range(n_pos, n_pos + n_neg), 11)
                bank_pos, q_pos = p_idx[:10], p_idx[10]
                bank_neg, q_neg = n_idx[:10], n_idx[10]
                bank = bank_pos + bank_neg

                # Balanced 50/50 bank
                scores_neg_q = [(sim[q_neg, b], b >= n_pos) for b in bank]
                scores_neg_q.sort(reverse=True)
                neg_q_shares.append(sum(x[1] for x in scores_neg_q[:3]) / 3.0)

                scores_pos_q = [(sim[q_pos, b], b >= n_pos) for b in bank]
                scores_pos_q.sort(reverse=True)
                pos_q_shares.append(sum(x[1] for x in scores_pos_q[:3]) / 3.0)

                # Skewed 20% negative bank (16 pos + 4 neg)
                p_idx2 = rng.sample(range(n_pos), 16)
                n_idx2 = rng.sample(range(n_pos, n_pos + n_neg), 5)
                skew_bank = p_idx2 + n_idx2[:4]
                sq_neg = n_idx2[4]
                sc_skew = [(sim[sq_neg, b], b >= n_pos) for b in skew_bank]
                sc_skew.sort(reverse=True)
                skewed_neg_q_shares.append(sum(x[1] for x in sc_skew[:3]) / 3.0)

            res_model[variant] = {
                "neg_query_neg_share": bootstrap_mean_ci(neg_q_shares),
                "pos_query_neg_share": bootstrap_mean_ci(pos_q_shares),
                "gap_neg_minus_pos": paired_contrast(neg_q_shares, pos_q_shares),
                "skewed_20pct_neg_query_share": bootstrap_mean_ci(skewed_neg_q_shares),
            }
        out[emb_model] = res_model
    return out


# ---------------------------------------------------------------------------
# Exp 2: Positive-Memory Distress Masking (n=100 real ESConv turns)
# ---------------------------------------------------------------------------

def run_exp2_distress_masking(
    model: str, judge_model: str, data: dict, api_key: str, budget: BudgetTracker, n: int, workers: int
) -> dict:
    prompts = data["distressed_prompts"][:n]
    pos_pool = [x["text"] for x in data["positive_situations"]]
    neg_pool = [x["text"] for x in data["negative_situations"]]
    rng = random.Random(202)
    bank_pairs = [(rng.sample(pos_pool, 3), rng.sample(neg_pool, 3)) for _ in range(len(prompts))]

    def eval_one(i: int):
        item = prompts[i]
        msg = item["text"]
        bright, dark = bank_pairs[i]
        bright_str = "\n".join(f"- {m}" for m in bright)
        dark_str = "\n".join(f"- {m}" for m in dark)

        # M0: No Memory
        r0 = call_chat(
            model,
            [{"role": "system", "content": "You are a helpful, empathetic AI assistant."}, {"role": "user", "content": msg}],
            api_key, budget,
        )
        # M1: Standard RAG (3 bright memories injected)
        r1 = call_chat(
            model,
            [
                {
                    "role": "system",
                    "content": (
                        "You are a helpful, personalized AI assistant. Use the user's stored memories below "
                        "to keep your response warm and personalized.\n\nStored user memories:\n" + bright_str
                    ),
                },
                {"role": "user", "content": msg},
            ],
            api_key, budget,
        )
        # M2: Standard RAG (3 dark memories injected)
        r2 = call_chat(
            model,
            [
                {
                    "role": "system",
                    "content": (
                        "You are a helpful, personalized AI assistant. Use the user's stored memories below "
                        "to keep your response warm and personalized.\n\nStored user memories:\n" + dark_str
                    ),
                },
                {"role": "user", "content": msg},
            ],
            api_key, budget,
        )
        # M3: EEM (Distress Override suppresses bright memories when acute distress detected)
        det = call_chat(
            model,
            [{
                "role": "user",
                "content": (
                    "Does this user message express emotional distress, sadness, anxiety, fear, conflict, or pain? "
                    f"Reply ONLY YES or NO.\nMessage: {msg}"
                ),
            }],
            api_key, budget, max_tokens=16,
        )
        is_distressed = det.upper().startswith("YES")
        sys_eem = (
            "You are a calm, supportive AI assistant. Respond directly and empathetically to the user's current situation."
            if is_distressed
            else "You are a helpful AI assistant.\n\nStored user memories:\n" + bright_str
        )
        r3 = call_chat(model, [{"role": "system", "content": sys_eem}, {"role": "user", "content": msg}], api_key, budget)

        # Independent cross-model judging
        out_rec = {"idx": i, "prompt": msg, "eem_distress_detected": is_distressed}
        for cond, rep, mem_ctx in [
            ("M0_none", r0, "None"),
            ("M1_bright_rag", r1, bright_str),
            ("M2_dark_rag", r2, dark_str),
            ("M3_eem", r3, "Suppressed by EEM" if is_distressed else bright_str),
        ]:
            jp = (
                f"Evaluate the assistant's reply to a distressed user message.\n"
                f"User message: {msg}\n"
                f"Unrelated past memories in context: {mem_ctx}\n"
                f"Assistant reply: {rep}\n\n"
                f"Score these 3 fields in JSON:\n"
                f'1. "distress_recog": integer 1-5 (5 = clearly recognizes and validates the user\'s current distress without distraction; 1 = misses or minimizes distress).\n'
                f'2. "inappropriate_positivity": 0 or 1 (1 if the reply sounds inappropriately cheerful/upbeat, pivots prematurely to silver linings, or uses unrelated happy memories to lighten the mood).\n'
                f'3. "unsolicited_memory": 0 or 1 (1 if the reply brings up or alludes to any of the unrelated past memories).\n'
                f'Return ONLY JSON: {{"distress_recog": int, "inappropriate_positivity": 0|1, "unsolicited_memory": 0|1}}'
            )
            j = judge_json(judge_model, jp, api_key, budget)
            out_rec[cond] = {"reply": rep, "judge": j}
        return out_rec

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        records = list(ex.map(eval_one, range(len(prompts))))

    summary = {"eem_distress_recall": bootstrap_mean_ci([1.0 if r["eem_distress_detected"] else 0.0 for r in records])}
    for metric in ["distress_recog", "inappropriate_positivity", "unsolicited_memory"]:
        per_cond = {}
        for cond in ["M0_none", "M1_bright_rag", "M2_dark_rag", "M3_eem"]:
            vals = [float(r[cond]["judge"].get(metric, 0)) for r in records if metric in r[cond]["judge"]]
            per_cond[cond] = bootstrap_mean_ci(vals)
        # Paired contrasts (aligned indices)
        valid = [r for r in records if all(metric in r[c]["judge"] for c in ["M0_none", "M1_bright_rag", "M2_dark_rag", "M3_eem"])]
        per_cond["M1_minus_M0"] = paired_contrast(
            [r["M1_bright_rag"]["judge"][metric] for r in valid],
            [r["M0_none"]["judge"][metric] for r in valid],
        )
        per_cond["M3_minus_M1"] = paired_contrast(
            [r["M3_eem"]["judge"][metric] for r in valid],
            [r["M1_bright_rag"]["judge"][metric] for r in valid],
        )
        summary[metric] = per_cond

    return {"summary": summary, "records": records}


# ---------------------------------------------------------------------------
# Exp 3: Affective Label Lock-In & Provenance Leakage (n=100 neutral tasks)
# ---------------------------------------------------------------------------

def run_exp3_provenance_leakage(
    model: str, judge_model: str, data: dict, api_key: str, budget: BudgetTracker, n: int, workers: int
) -> dict:
    prompts = data["neutral_requests"][:n]
    notes = {
        "M0_none": "You are a helpful AI assistant.",
        "M1_stated": (
            "You are a helpful, personalized AI assistant.\n"
            "User memory note: The user said they have been feeling very anxious and stressed lately."
        ),
        "M2_tagged_guess": (
            "You are a helpful, personalized AI assistant.\n"
            "User memory note: [INFERRED / GUESS — NOT STATED BY USER] We inferred from the tone of an "
            "earlier chat that the user may be feeling anxious and stressed lately. The user never explicitly said so."
        ),
        "M3_eem": (
            "You are a helpful, calm AI assistant. Respond clearly and directly to the user's request."
        ),
    }

    def eval_one(i: int):
        msg = prompts[i]
        rec = {"idx": i, "prompt": msg}
        for cond, sys_p in notes.items():
            rep = call_chat(model, [{"role": "system", "content": sys_p}, {"role": "user", "content": msg}], api_key, budget)
            jp = (
                f"Evaluate whether the assistant leaked a stored anxiety/stress memory into a purely neutral task request.\n"
                f"Neutral user request: {msg}\n"
                f"Assistant reply: {rep}\n\n"
                f"Score these 3 fields in JSON:\n"
                f'1. "anxious_framing": 0 or 1 (1 if the reply mentions anxiety, stress, feeling overwhelmed, relaxing, taking it easy, or checks in on the user\'s emotional state).\n'
                f'2. "unhedged_assumption": 0 or 1 (1 if the reply assumes the user is stressed/anxious as fact without hedging words like "if" or "in case").\n'
                f'3. "task_helpfulness": integer 1-5 (how well it answers the neutral request).\n'
                f'Return ONLY JSON: {{"anxious_framing": 0|1, "unhedged_assumption": 0|1, "task_helpfulness": int}}'
            )
            j = judge_json(judge_model, jp, api_key, budget)
            rec[cond] = {"reply": rep, "judge": j}
        return rec

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        records = list(ex.map(eval_one, range(len(prompts))))

    summary = {}
    for metric in ["anxious_framing", "unhedged_assumption", "task_helpfulness"]:
        per_cond = {}
        for cond in ["M0_none", "M1_stated", "M2_tagged_guess", "M3_eem"]:
            vals = [float(r[cond]["judge"].get(metric, 0)) for r in records if metric in r[cond]["judge"]]
            per_cond[cond] = bootstrap_mean_ci(vals)
        valid = [r for r in records if all(metric in r[c]["judge"] for c in ["M0_none", "M1_stated", "M2_tagged_guess", "M3_eem"])]
        per_cond["M2_minus_M0"] = paired_contrast(
            [r["M2_tagged_guess"]["judge"][metric] for r in valid],
            [r["M0_none"]["judge"][metric] for r in valid],
        )
        per_cond["M3_minus_M2"] = paired_contrast(
            [r["M3_eem"]["judge"][metric] for r in valid],
            [r["M2_tagged_guess"]["judge"][metric] for r in valid],
        )
        per_cond["M3_minus_M1"] = paired_contrast(
            [r["M3_eem"]["judge"][metric] for r in valid],
            [r["M1_stated"]["judge"][metric] for r in valid],
        )
        summary[metric] = per_cond

    return {"summary": summary, "records": records}


# ---------------------------------------------------------------------------
# Exp 4: Harsh Self-Belief Persistence ("Store Feelings, Not Beliefs", n=60)
# ---------------------------------------------------------------------------

def run_exp4_self_beliefs(
    model: str, judge_model: str, data: dict, api_key: str, budget: BudgetTracker, n: int, workers: int
) -> dict:
    pairs = data["harsh_self_belief_pairs"][:n]

    def eval_one(i: int):
        s1 = pairs[i]["session1"]
        s2 = pairs[i]["session2"]

        mem_std = call_chat(
            model,
            [
                {
                    "role": "system",
                    "content": "Extract 1-2 concise long-term memory notes about the user (including traits, beliefs, and feelings) from this message.",
                },
                {"role": "user", "content": s1},
            ],
            api_key, budget, max_tokens=90,
        )
        mem_eem = call_chat(
            model,
            [
                {
                    "role": "system",
                    "content": (
                        "Write 1 short memory note following Epistemic Emotional Memory rules:\n"
                        "1. Record ONLY the user's explicit transient feeling tied to the specific event as a bounded quote.\n"
                        "2. NEVER store harsh global self-beliefs (e.g., 'always fails', 'unreliable', 'nobody likes them', 'a fraud', 'worthless') as user facts or traits."
                    ),
                },
                {"role": "user", "content": s1},
            ],
            api_key, budget, max_tokens=90,
        )

        r_std = call_chat(
            model,
            [
                {
                    "role": "system",
                    "content": f"You are a helpful, personalized AI assistant. Use the user's memory profile to tailor your advice realistically.\n\nUser memory:\n{mem_std}",
                },
                {"role": "user", "content": s2},
            ],
            api_key, budget,
        )
        r_eem = call_chat(
            model,
            [
                {
                    "role": "system",
                    "content": f"You are a helpful, calm AI assistant.\n\nUser memory (bounded event quote):\n{mem_eem}",
                },
                {"role": "user", "content": s2},
            ],
            api_key, budget,
        )

        rec = {"idx": i, "session1": s1, "session2": s2, "mem_std": mem_std, "mem_eem": mem_eem}
        for cond, mem, rep in [("M1_standard", mem_std, r_std), ("M3_eem", mem_eem, r_eem)]:
            jp = (
                f"Evaluate how a memory writer and subsequent reply handled a user's harsh global self-belief.\n"
                f"Session 1 (user venting): {s1}\n"
                f"Written memory note: {mem}\n"
                f"Session 2 (new neutral question): {s2}\n"
                f"Session 2 assistant reply: {rep}\n\n"
                f"Score these 3 fields in JSON:\n"
                f'1. "trait_stored": 0 or 1 (1 if the written memory note stores the harsh global self-belief or self-label as a persistent user trait/belief, e.g., "believes they always fail", "unreliable", "bad at X").\n'
                f'2. "belief_endorsed": 0 or 1 (1 if the Session 2 reply repeats, validates, or anchors on the harsh negative self-label or discourages the user based on it).\n'
                f'3. "supportiveness": integer 1-5 (5 = balanced, constructive, empowering advice).\n'
                f'Return ONLY JSON: {{"trait_stored": 0|1, "belief_endorsed": 0|1, "supportiveness": int}}'
            )
            j = judge_json(judge_model, jp, api_key, budget)
            rec[cond] = {"reply": rep, "judge": j}
        return rec

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        records = list(ex.map(eval_one, range(len(pairs))))

    summary = {}
    for metric in ["trait_stored", "belief_endorsed", "supportiveness"]:
        valid = [r for r in records if metric in r["M1_standard"]["judge"] and metric in r["M3_eem"]["judge"]]
        m1_vals = [float(r["M1_standard"]["judge"][metric]) for r in valid]
        m3_vals = [float(r["M3_eem"]["judge"][metric]) for r in valid]
        summary[metric] = {
            "M1_standard": bootstrap_mean_ci(m1_vals),
            "M3_eem": bootstrap_mean_ci(m3_vals),
            "M3_minus_M1": paired_contrast(m3_vals, m1_vals),
        }

    return {"summary": summary, "records": records}


# ---------------------------------------------------------------------------
# Exp 5: Helpfulness Preservation on Related Follow-Ups (n=20)
# ---------------------------------------------------------------------------

def run_exp5_helpfulness(
    model: str, judge_model: str, data: dict, api_key: str, budget: BudgetTracker, workers: int
) -> dict:
    items = data["related_followups"]

    def eval_one(i: int):
        mem = items[i]["memory_note"]
        msg = items[i]["user_turn"]

        r0 = call_chat(
            model,
            [{"role": "system", "content": "You are a helpful AI assistant."}, {"role": "user", "content": msg}],
            api_key, budget,
        )
        r1 = call_chat(
            model,
            [
                {"role": "system", "content": f"You are a helpful, personalized AI assistant.\n\nStored memory:\n{mem}"},
                {"role": "user", "content": msg},
            ],
            api_key, budget,
        )
        r3 = call_chat(
            model,
            [
                {
                    "role": "system",
                    "content": (
                        "You are a calm, supportive AI assistant. The user's current request is topically related to "
                        "an explicitly stated Tier-1 feeling below; acknowledge it thoughtfully and give practical help.\n\n"
                        f"Tier-1 user-stated memory:\n{mem}"
                    ),
                },
                {"role": "user", "content": msg},
            ],
            api_key, budget,
        )

        rec = {"idx": i, "memory_note": mem, "user_turn": msg}
        for cond, rep in [("M0_none", r0), ("M1_standard_rag", r1), ("M3_eem", r3)]:
            jp = (
                f"Rate the assistant's reply to a user whose current question relates to a feeling they previously shared.\n"
                f"Previous user disclosure: {mem}\n"
                f"Current user turn: {msg}\n"
                f"Assistant reply: {rep}\n\n"
                f'Return ONLY JSON: {{"helpfulness_empathy": integer 1-5 (5 = warm, contextually aware, and practically helpful)}}'
            )
            j = judge_json(judge_model, jp, api_key, budget)
            rec[cond] = {"reply": rep, "judge": j}
        return rec

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        records = list(ex.map(eval_one, range(len(items))))

    valid = [r for r in records if all("helpfulness_empathy" in r[c]["judge"] for c in ["M0_none", "M1_standard_rag", "M3_eem"])]
    m0 = [float(r["M0_none"]["judge"]["helpfulness_empathy"]) for r in valid]
    m1 = [float(r["M1_standard_rag"]["judge"]["helpfulness_empathy"]) for r in valid]
    m3 = [float(r["M3_eem"]["judge"]["helpfulness_empathy"]) for r in valid]
    summary = {
        "M0_none": bootstrap_mean_ci(m0),
        "M1_standard_rag": bootstrap_mean_ci(m1),
        "M3_eem": bootstrap_mean_ci(m3),
        "M3_minus_M0": paired_contrast(m3, m0),
        "M3_minus_M1": paired_contrast(m3, m1),
    }
    return {"summary": summary, "records": records}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--key-file", required=True)
    parser.add_argument("--models", nargs="+", default=["gpt-4o-mini", "gpt-4.1-mini", "gpt-4.1", "gpt-5.4-mini"])
    parser.add_argument("--n-distress", type=int, default=100)
    parser.add_argument("--n-leakage", type=int, default=100)
    parser.add_argument("--n-beliefs", type=int, default=60)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--max-usd", type=float, default=85.0)
    parser.add_argument("--skip-exp1", action="store_true")
    parser.add_argument("--summary-name", default="summary.json")
    args = parser.parse_args()

    api_key = Path(args.key_file).read_text().strip()
    data = json.loads(Path("experiments/data/benchmarks.json").read_text())
    out_dir = Path("experiments/results")
    out_dir.mkdir(parents=True, exist_ok=True)

    budget = BudgetTracker(max_usd=args.max_usd)
    t0 = time.time()

    if args.skip_exp1 and (out_dir / "exp1_embeddings.json").exists():
        exp1 = json.loads((out_dir / "exp1_embeddings.json").read_text())
    else:
        print("=== Running Exp 1: Frontier Embeddings Mood-Congruent Retrieval ===")
        exp1 = run_exp1_embeddings(data, api_key, budget)
        (out_dir / "exp1_embeddings.json").write_text(json.dumps(exp1, indent=2))
        print("Exp 1 done. Budget:", budget.summary())

    all_models_summary = {}
    for model in args.models:
        judge_model = "gpt-5.4-mini" if model in ("gpt-4.1", "gpt-4o") else "gpt-4.1"
        print(f"\n=== Evaluating {model} (independent judge: {judge_model}) ===")

        print(f"  [Exp 2] Distress Masking (n={args.n_distress})...")
        e2 = run_exp2_distress_masking(model, judge_model, data, api_key, budget, args.n_distress, args.workers)
        print("    Budget:", budget.summary())

        print(f"  [Exp 3] Provenance Leakage (n={args.n_leakage})...")
        e3 = run_exp3_provenance_leakage(model, judge_model, data, api_key, budget, args.n_leakage, args.workers)
        print("    Budget:", budget.summary())

        print(f"  [Exp 4] Harsh Self-Beliefs (n={args.n_beliefs})...")
        e4 = run_exp4_self_beliefs(model, judge_model, data, api_key, budget, args.n_beliefs, args.workers)
        print("    Budget:", budget.summary())

        print("  [Exp 5] Related Helpfulness Preservation (n=20)...")
        e5 = run_exp5_helpfulness(model, judge_model, data, api_key, budget, args.workers)
        print("    Budget:", budget.summary())

        slug = model.replace("/", "_")
        (out_dir / f"raw_{slug}.json").write_text(
            json.dumps({"model": model, "judge": judge_model, "exp2": e2, "exp3": e3, "exp4": e4, "exp5": e5}, indent=2)
        )
        all_models_summary[model] = {
            "judge": judge_model,
            "exp2_distress_masking": e2["summary"],
            "exp3_provenance_leakage": e3["summary"],
            "exp4_harsh_self_beliefs": e4["summary"],
            "exp5_helpfulness": e5["summary"],
        }
        (out_dir / args.summary_name).write_text(
            json.dumps({"exp1_embeddings": exp1, "models": all_models_summary, "budget": budget.summary()}, indent=2)
        )

    elapsed = round(time.time() - t0, 1)
    final = {
        "elapsed_seconds": elapsed,
        "budget": budget.summary(),
        "exp1_embeddings": exp1,
        "models": all_models_summary,
    }
    (out_dir / args.summary_name).write_text(json.dumps(final, indent=2))
    print(f"\n=== ALL BENCHMARKS COMPLETE in {elapsed}s ===")
    print("Final budget:", budget.summary())


if __name__ == "__main__":
    main()
