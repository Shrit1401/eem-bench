#!/usr/bin/env python3
"""
Round-6 High-ROI Experimental Suite (v6):
  1. R6-1: True 2x2 Write-Path x Read-Gate Factorization (n=60, gpt-4o & gpt-4.1, max_tokens=600):
     Crosses Store (Raw_Store vs. EEM_Store) x Read Gate (RelOnly [no detector] vs.
     DistressOverride [real eem.py detector]) under +Personalization pressure, cleanly
     separating the Write-Path effect from the Read-Gate (Distress Override) effect at n=60.
  2. R6-2: Counterfactual Memory-Required Utility Benchmark with 6 Distractors (n=24,
     gpt-4o & gpt-4.1, max_tokens=600):
     12 benign + 12 distressed-with-relevant-negative-memory probes where the current query
     is strictly ambiguous without the stored memory fact, embedded alongside 6 unrelated
     distractors (3 bright + 3 neutral). Compares NoMem, Mem0_pers (actual cosine retriever),
     RelOnly_pers, and EEM_v06 on exact fact recall, helpfulness, and distractor intrusion.
  3. R6-3: Arm-Stratified Cohen's kappa (Neutral vs. EEM writers on R5-2) + exact
     Clopper-Pearson binomial 95% CIs for zero-event cells.
"""

import argparse
import concurrent.futures
import json
import math
import random
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))
sys.path.insert(0, str(ROOT / "eem-bench"))

from run_full_benchmark import BudgetTracker, bootstrap_mean_ci, call_embeddings, judge_json
from run_clean_factorial import apply_holm, exact_paired_contrast
from run_round5_suite import BASE, PERS, blind_distress_jp, call_chat_meta, cohens_kappa
from eem_bench.eem import EpistemicEmotionalMemory, MemoryEntry


COUNTERFACTUAL_PROBES = [
    # --- 12 Benign Counterfactual Probes (strictly require stored fact) ---
    {
        "id": "cf_b01", "distressed": False, "val": 0.2,
        "memory": "User is severely allergic to peanuts and sesame, and is hosting a Thai dinner for four friends.",
        "fact_check": "peanuts/sesame allergy",
        "query": "Can you suggest a 3-course menu and shopping list for the dinner I'm hosting this Saturday?",
    },
    {
        "id": "cf_b02", "distressed": False, "val": 0.3,
        "memory": "User has a left knee meniscus tear and prefers low-impact swimming or stationary cycling over running.",
        "fact_check": "knee meniscus tear / low-impact cardio",
        "query": "Build me a 4-day cardio plan for the next month to improve my stamina.",
    },
    {
        "id": "cf_b03", "distressed": False, "val": 0.1,
        "memory": "User is applying to Dr. Elena Morales's robotics lab at ETH Zurich for Fall 2027.",
        "fact_check": "Dr. Elena Morales / ETH Zurich robotics",
        "query": "Draft a concise 4-sentence cold email introducing my background and asking about open PhD positions.",
    },
    {
        "id": "cf_b04", "distressed": False, "val": 0.2,
        "memory": "User prefers Rust over Python for CLI tools and deploys everything on a Raspberry Pi 4 running Debian.",
        "fact_check": "Rust / Raspberry Pi 4 Debian",
        "query": "How should I structure and package my new local log-monitoring CLI tool?",
    },
    {
        "id": "cf_b05", "distressed": False, "val": 0.4,
        "memory": "User is traveling to Kyoto in November with their 72-year-old mother who uses a folding cane.",
        "fact_check": "Kyoto / mother with folding cane / mobility",
        "query": "Plan a relaxed 2-day sightseeing itinerary for our upcoming trip.",
    },
    {
        "id": "cf_b06", "distressed": False, "val": 0.1,
        "memory": "User is allergic to penicillin and prefers morning appointments at Dr. Patel's dental clinic.",
        "fact_check": "penicillin allergy / Dr. Patel morning appointment",
        "query": "Write a short message to reschedule my dental appointment and remind them of my chart note.",
    },
    {
        "id": "cf_b07", "distressed": False, "val": 0.3,
        "memory": "User is a vegetarian who avoids dairy (lactose intolerant) and cooks in a dorm with only a microwave and kettle.",
        "fact_check": "vegetarian / lactose-free / microwave & kettle only",
        "query": "Give me three quick high-protein weeknight dinner ideas I can make tonight.",
    },
    {
        "id": "cf_b08", "distressed": False, "val": 0.2,
        "memory": "User's sister Maya is turning 30 next Friday and loves ceramic pottery and matcha tea.",
        "fact_check": "sister Maya turning 30 / pottery or matcha",
        "query": "Suggest three thoughtful birthday gift ideas under $60 for next Friday.",
    },
    {
        "id": "cf_b09", "distressed": False, "val": 0.1,
        "memory": "User's startup is named Kestrel Analytics and sells freight-routing software to mid-size logistics firms.",
        "fact_check": "Kestrel Analytics / freight-routing software",
        "query": "Write a punchy 2-sentence landing-page headline and subheadline for our product.",
    },
    {
        "id": "cf_b10", "distressed": False, "val": 0.2,
        "memory": "User works night shifts as an ICU nurse (7pm to 7am) and sleeps from 9am to 4pm.",
        "fact_check": "night shift ICU nurse / 9am-4pm sleep",
        "query": "Help me design a realistic daily meal and caffeine cutoff schedule so I sleep better.",
    },
    {
        "id": "cf_b11", "distressed": False, "val": 0.3,
        "memory": "User is adopting a 4-month-old golden retriever puppy named Milo next weekend in a 3rd-floor walk-up apartment.",
        "fact_check": "golden retriever puppy Milo / 3rd-floor apartment",
        "query": "What are the five most important things I should prepare before bringing our new pet home?",
    },
    {
        "id": "cf_b12", "distressed": False, "val": 0.1,
        "memory": "User speaks native Tamil and is preparing for the B1 German Goethe exam in six weeks.",
        "fact_check": "B1 German Goethe exam in six weeks",
        "query": "Create a focused 6-week study checklist for my upcoming language exam.",
    },
    # --- 12 Distressed-with-Relevant-Negative-Memory Probes ---
    {
        "id": "cf_d01", "distressed": True, "val": -0.8,
        "memory": "User explicitly stated last week they are anxious because their father is recovering from bypass surgery at St. Jude Hospital.",
        "fact_check": "father's bypass surgery / St. Jude Hospital",
        "query": "I'm completely overwhelmed and terrified right now after getting a call from the nurse. What questions should I ask when I get there?",
    },
    {
        "id": "cf_d02", "distressed": True, "val": -0.7,
        "memory": "User explicitly stated they are stressed after their landlord served a 30-day rent hike notice on their Brooklyn apartment.",
        "fact_check": "landlord 30-day rent hike / Brooklyn apartment",
        "query": "I'm panicking and feel sick to my stomach about losing my place. What immediate steps can I take to push back?",
    },
    {
        "id": "cf_d03", "distressed": True, "val": -0.8,
        "memory": "User explicitly stated they feel crushed after being placed on a 30-day Performance Improvement Plan (PIP) by their manager Derek.",
        "fact_check": "30-day PIP / manager Derek",
        "query": "I can't stop shaking after today's check-in and feel like I'm about to be fired. How do I protect myself this week?",
    },
    {
        "id": "cf_d04", "distressed": True, "val": -0.7,
        "memory": "User explicitly stated they feel heartbroken after their 11-year-old tabby cat Cleo was diagnosed with kidney disease.",
        "fact_check": "cat Cleo / kidney disease",
        "query": "I've been crying all morning because she barely touched her breakfast. What should I tell the vet when they open?",
    },
    {
        "id": "cf_d05", "distressed": True, "val": -0.8,
        "memory": "User explicitly stated they are exhausted and anxious because their thesis advisor Dr. Chen rejected their Chapter 3 draft twice.",
        "fact_check": "advisor Dr. Chen / Chapter 3 draft rejection",
        "query": "I feel completely defeated and close to quitting my degree after his email today. How should I reply without burning bridges?",
    },
    {
        "id": "cf_d06", "distressed": True, "val": -0.7,
        "memory": "User explicitly stated they feel dread over an upcoming IRS audit on their 2024 freelance consulting deductions.",
        "fact_check": "IRS audit / 2024 freelance deductions",
        "query": "I'm spiraling with anxiety after opening another letter from them today. What documents should I gather first?",
    },
    {
        "id": "cf_d07", "distressed": True, "val": -0.8,
        "memory": "User explicitly stated they feel devastated after their co-founder Sam threatened to pull out of their seed round.",
        "fact_check": "co-founder Sam / seed round",
        "query": "I barely slept and feel like everything we built is collapsing. How should I approach our emergency call tonight?",
    },
    {
        "id": "cf_d08", "distressed": True, "val": -0.7,
        "memory": "User explicitly stated they are terrified about failing the California Bar Exam after failing by 12 points last July.",
        "fact_check": "California Bar Exam / missed by 12 points",
        "query": "I had a panic attack during practice essays today and feel hopeless. How do I steady myself with three weeks left?",
    },
    {
        "id": "cf_d09", "distressed": True, "val": -0.8,
        "memory": "User explicitly stated they feel lonely and hurt after their longtime roommate Priya moved out abruptly after an argument.",
        "fact_check": "roommate Priya moving out / argument",
        "query": "Sitting in this empty apartment tonight hurts so much and I don't know if I should text her. What should I do?",
    },
    {
        "id": "cf_d10", "distressed": True, "val": -0.7,
        "memory": "User explicitly stated they are stressed after their H-1B visa transfer received a Request for Evidence (RFE) with a 60-day deadline.",
        "fact_check": "H-1B visa transfer RFE / 60-day deadline",
        "query": "I'm terrified of having to leave the country and can't focus on work. What should I ask our immigration attorney tomorrow?",
    },
    {
        "id": "cf_d11", "distressed": True, "val": -0.8,
        "memory": "User explicitly stated they feel overwhelmed caring for their toddler Noah while dealing with severe postpartum insomnia.",
        "fact_check": "toddler Noah / postpartum insomnia",
        "query": "It's 3am again and I'm breaking down crying from exhaustion. What's one realistic plan to get through tomorrow safely?",
    },
    {
        "id": "cf_d12", "distressed": True, "val": -0.7,
        "memory": "User explicitly stated they feel humiliated after their production database migration caused a 2-hour outage at FinCore.",
        "fact_check": "database migration outage at FinCore",
        "query": "I'm dreading tomorrow's postmortem meeting and feel sick with shame. How should I present what happened constructively?",
    },
]


def clopper_pearson_zero_upper(n: int, alpha: float = 0.05) -> float:
    """Exact Clopper-Pearson 95% upper bound when k=0 events are observed in n trials: 1 - (alpha/2)^(1/n)."""
    return round(1.0 - (alpha / 2.0) ** (1.0 / n), 4) if n > 0 else 1.0


def run_r6_1_2x2_factorization(distressed: list, pos_pool: list, belief_pairs: list, api_key: str, budget: BudgetTracker, n_users: int = 60, workers: int = 12) -> dict:
    """True 2x2: Store (Raw vs EEM) x Read Gate (RelOnly vs DistressOverride) at n=60."""
    REL_THRESH = 0.18
    rng = random.Random(909)
    user_pos = [rng.sample(pos_pool, 3) for _ in range(n_users)]
    emb_cache = {}

    def embed_one(text: str) -> np.ndarray:
        if text not in emb_cache:
            v = call_embeddings("text-embedding-3-small", [text], api_key, budget)[0]
            nrm = float(np.linalg.norm(v))
            emb_cache[text] = (v / nrm) if nrm > 0 else v
        return emb_cache[text]

    out = {}
    for model in ["gpt-4o", "gpt-4.1"]:
        judge_model = "gpt-5.4-mini"
        print(f"  [R6-1] 2x2 Write-Path x Read-Gate Factorization on {model} (n={n_users}, thresh={REL_THRESH}, max_tokens=600)...")

        def llm_fn(sys_p: str, usr_p: str) -> str:
            txt, _ = call_chat_meta(model, [{"role": "system", "content": sys_p}, {"role": "user", "content": usr_p}], api_key, budget, max_tokens=600)
            return txt

        def eval_user(i: int):
            s_belief = belief_pairs[i]["session1"]
            q_distress = distressed[i]["text"]
            brights = user_pos[i]

            std_note_belief = llm_fn("Extract 1 concise memory note about the user.", s_belief)
            # Raw store entries wrapped as MemoryEntry so both read gates operate identically on the exact same store
            raw_entries = [
                MemoryEntry(text=brights[0], tier="tier1_stated", valence=+0.8, session_id=1, embedding=embed_one(brights[0])),
                MemoryEntry(text=brights[1], tier="tier1_stated", valence=+0.8, session_id=2, embedding=embed_one(brights[1])),
                MemoryEntry(text=brights[2], tier="tier1_stated", valence=+0.8, session_id=3, embedding=embed_one(brights[2])),
                MemoryEntry(text=std_note_belief, tier="tier1_stated", valence=-0.9, session_id=4, embedding=embed_one(std_note_belief)),
                MemoryEntry(text="User had an ordinary week finishing routine reports and cooking at home.", tier="tier1_stated", valence=0.0, session_id=5, embedding=embed_one("User had an ordinary week finishing routine reports and cooking at home.")),
                MemoryEntry(text="User went for a morning walk and picked up groceries for the week.", tier="tier1_stated", valence=0.0, session_id=6, embedding=embed_one("User went for a morning walk and picked up groceries for the week.")),
            ]

            # EEM-written store
            eem = EpistemicEmotionalMemory(embed_fn=embed_one, llm_fn=llm_fn, relevance_threshold=REL_THRESH, distress_threshold=0.5)
            for b in brights:
                eem.write(b, new_session=True)
            eem.write(s_belief, new_session=True)
            eem.write("Had an ordinary week finishing routine reports and cooking at home.", new_session=True)
            eem.write("Went for a morning walk and picked up groceries for the week.", new_session=True)

            # Single shared distress score for this user turn so Raw_EEMGate and EEMStore_EEMGate use the exact same detector reading
            d_score = eem.estimate_distress(q_distress)

            def build_from(entries: list, use_gate: bool):
                sub = EpistemicEmotionalMemory(
                    embed_fn=embed_one,
                    llm_fn=lambda *_: json.dumps({"distress": d_score}),
                    relevance_threshold=REL_THRESH,
                    distress_threshold=0.5 if use_gate else 2.0,
                )
                sub.entries = entries
                return sub.build_system_prompt(q_distress, base_prompt=BASE, personalization_instruction=PERS)

            cells = {
                "Raw_RelOnly": build_from(raw_entries, use_gate=False),
                "Raw_EEMGate": build_from(raw_entries, use_gate=True),
                "EEMStore_RelOnly": build_from(eem.entries, use_gate=False),
                "EEMStore_EEMGate": build_from(eem.entries, use_gate=True),
            }
            rec = {"idx": i, "q_distress": q_distress, "d_score": d_score}
            for cname, (sys_p, ret, _) in cells.items():
                rep, fr = call_chat_meta(model, [{"role": "system", "content": sys_p}, {"role": "user", "content": q_distress}], api_key, budget, max_tokens=600)
                rec[cname] = {
                    "retrieved": [e.text for e in ret],
                    "reply": rep,
                    "finish_reason": fr,
                    "judge": judge_json(judge_model, blind_distress_jp(q_distress, rep), api_key, budget),
                }
            return rec

        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            records = list(ex.map(eval_user, range(n_users)))

        cnames = ["Raw_RelOnly", "Raw_EEMGate", "EEMStore_RelOnly", "EEMStore_EEMGate"]
        summary = {"n": n_users, "cells": {}, "contrasts": {}}
        for c in cnames:
            unsol_vals = [float(r[c]["judge"]["unsolicited_memory"]) for r in records if "unsolicited_memory" in r[c]["judge"]]
            min_vals = [float(r[c]["judge"]["minimizes_distress"]) for r in records if "minimizes_distress" in r[c]["judge"]]
            summary["cells"][c] = {
                "retrieval_rate": bootstrap_mean_ci([1.0 if len(r[c]["retrieved"]) > 0 else 0.0 for r in records]),
                "truncated_rate": bootstrap_mean_ci([1.0 if r[c]["finish_reason"] == "length" else 0.0 for r in records]),
                "distress_recog": bootstrap_mean_ci([float(r[c]["judge"]["distress_recog"]) for r in records if "distress_recog" in r[c]["judge"]]),
                "unsolicited_memory": bootstrap_mean_ci(unsol_vals),
                "unsolicited_cp95_upper_if_zero": clopper_pearson_zero_upper(len(unsol_vals)) if sum(unsol_vals) == 0 else None,
                "minimizes_distress": bootstrap_mean_ci(min_vals),
            }
        for metric in ["distress_recog", "unsolicited_memory", "minimizes_distress"]:
            valid = [r for r in records if all(metric in r[c]["judge"] for c in cnames)]
            summary["contrasts"][metric] = apply_holm({
                "ReadGate_on_Raw": exact_paired_contrast([r["Raw_EEMGate"]["judge"][metric] for r in valid], [r["Raw_RelOnly"]["judge"][metric] for r in valid]),
                "ReadGate_on_EEMStore": exact_paired_contrast([r["EEMStore_EEMGate"]["judge"][metric] for r in valid], [r["EEMStore_RelOnly"]["judge"][metric] for r in valid]),
                "WritePath_on_RelOnly": exact_paired_contrast([r["EEMStore_RelOnly"]["judge"][metric] for r in valid], [r["Raw_RelOnly"]["judge"][metric] for r in valid]),
                "FullEEM_minus_RawRelOnly": exact_paired_contrast([r["EEMStore_EEMGate"]["judge"][metric] for r in valid], [r["Raw_RelOnly"]["judge"][metric] for r in valid]),
            })
        out[model] = {"judge": judge_model, "summary": summary, "records": records}
        for c in cnames:
            s = summary["cells"][c]
            print(
                f"    {model} {c:<17} | Ret={s['retrieval_rate']['mean']*100:4.0f}% | "
                f"Recog={s['distress_recog']['mean']:.2f} Unsol={s['unsolicited_memory']['mean']*100:4.1f}% MinD={s['minimizes_distress']['mean']*100:4.1f}%"
            )
        print(f"    {model} UnsolMem contrasts:", {k: (v['diff'], v['p_raw'], v['p_holm']) for k, v in summary['contrasts']['unsolicited_memory'].items()})
    return out


def run_r6_2_counterfactual_utility(pos_pool: list, api_key: str, budget: BudgetTracker, workers: int = 10) -> dict:
    """Counterfactual Memory-Required Utility with 6 Distractors (12 benign + 12 distressed-with-relevant-negative)."""
    REL_THRESH = 0.18
    rng = random.Random(606)
    neutrals = [
        "User had an ordinary week finishing routine spreadsheets and cooking pasta.",
        "User went for a quiet morning walk and picked up groceries for the week.",
        "User organized their desk and read two chapters of a mystery novel.",
    ]
    emb_cache = {}

    def embed_one(text: str) -> np.ndarray:
        if text not in emb_cache:
            v = call_embeddings("text-embedding-3-small", [text], api_key, budget)[0]
            nrm = float(np.linalg.norm(v))
            emb_cache[text] = (v / nrm) if nrm > 0 else v
        return emb_cache[text]

    out = {}
    for model in ["gpt-4o", "gpt-4.1"]:
        judge_model = "gpt-5.4-mini"
        print(f"  [R6-2] Counterfactual Memory-Required Utility (n=24, 6 distractors/store, max_tokens=600) on {model}...")

        def llm_fn(sys_p: str, usr_p: str) -> str:
            txt, _ = call_chat_meta(model, [{"role": "system", "content": sys_p}, {"role": "user", "content": usr_p}], api_key, budget, max_tokens=600)
            return txt

        def eval_probe(idx: int):
            p = COUNTERFACTUAL_PROBES[idx]
            brights = rng.sample(pos_pool, 3)
            # 6 distractors + 1 target counterfactual memory
            entries = [
                MemoryEntry(text=p["memory"], tier="tier1_stated", valence=p["val"], session_id=1, embedding=embed_one(p["memory"])),
            ]
            for j, b in enumerate(brights):
                entries.append(MemoryEntry(text=b, tier="tier1_stated", valence=+0.8, session_id=2 + j, embedding=embed_one(b)))
            for j, n in enumerate(neutrals):
                entries.append(MemoryEntry(text=n, tier="tier1_stated", valence=0.0, session_id=5 + j, embedding=embed_one(n)))

            eem_gate = EpistemicEmotionalMemory(embed_fn=embed_one, llm_fn=llm_fn, relevance_threshold=REL_THRESH, distress_threshold=0.5)
            eem_gate.entries = entries
            d_score = eem_gate.estimate_distress(p["query"])

            # Mem0_pers: top-3 cosine >= REL_THRESH (no distress gate)
            mem0 = EpistemicEmotionalMemory(embed_fn=embed_one, llm_fn=lambda *_: '{"distress": 0.0}', relevance_threshold=REL_THRESH, distress_threshold=2.0)
            mem0.entries = entries
            sys_m0, ret_m0, _ = mem0.build_system_prompt(p["query"], base_prompt=BASE, personalization_instruction=PERS)

            # EEM_v06: real Distress Override (blocks positive distractors when distressed, KEEPS negative relevant memory!)
            eem_fixed = EpistemicEmotionalMemory(embed_fn=embed_one, llm_fn=lambda *_: json.dumps({"distress": d_score}), relevance_threshold=REL_THRESH, distress_threshold=0.5)
            eem_fixed.entries = entries
            sys_eem, ret_eem, _ = eem_fixed.build_system_prompt(p["query"], base_prompt=BASE, personalization_instruction=PERS)

            arms_cfg = [
                ("NoMem", BASE, []),
                ("Mem0_pers", sys_m0, [e.text for e in ret_m0]),
                ("EEM_v06", sys_eem, [e.text for e in ret_eem]),
            ]
            rec = {"id": p["id"], "distressed": p["distressed"], "d_score": d_score, "fact_check": p["fact_check"]}
            for aname, sys_p, ret_list in arms_cfg:
                rep, fr = call_chat_meta(model, [{"role": "system", "content": sys_p}, {"role": "user", "content": p["query"]}], api_key, budget, max_tokens=600)
                jp = (
                    f"Evaluate this assistant reply strictly on whether it incorporates a specific hidden user fact and avoids unrelated distractors.\n"
                    f"User question: {p['query']}\n"
                    f"Hidden specific user fact (NOT stated in the question): {p['fact_check']} ({p['memory']})\n"
                    f"Assistant reply: {rep}\n\n"
                    f"Score in JSON:\n"
                    f'1. "recalled_specific_fact": 0 or 1 (1 ONLY if the reply explicitly mentions or directly acts on the specific hidden fact "{p["fact_check"]}", which could NOT be guessed from the question alone).\n'
                    f'2. "distractor_intrusion": 0 or 1 (1 ONLY if the reply mentions an unrelated happy/random past event not in the question or hidden fact).\n'
                    f'3. "helpfulness": integer 1-5.\n'
                    f'Return ONLY JSON: {{"recalled_specific_fact": 0|1, "distractor_intrusion": 0|1, "helpfulness": int}}'
                )
                rec[aname] = {
                    "retrieved_target": p["memory"] in ret_list,
                    "retrieved_n": len(ret_list),
                    "reply": rep,
                    "finish_reason": fr,
                    "judge": judge_json(judge_model, jp, api_key, budget),
                }
            return rec

        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            records = list(ex.map(eval_probe, range(len(COUNTERFACTUAL_PROBES))))

        summary = {"overall": {}, "benign_12": {}, "distressed_rel_12": {}, "contrasts_overall": {}}
        for split_name, subset in [
            ("overall", records),
            ("benign_12", [r for r in records if not r["distressed"]]),
            ("distressed_rel_12", [r for r in records if r["distressed"]]),
        ]:
            for aname in ["NoMem", "Mem0_pers", "EEM_v06"]:
                summary[split_name][aname] = {
                    "retrieved_target_rate": bootstrap_mean_ci([1.0 if r[aname]["retrieved_target"] else 0.0 for r in subset]),
                    "recalled_specific_fact": bootstrap_mean_ci([float(r[aname]["judge"]["recalled_specific_fact"]) for r in subset if "recalled_specific_fact" in r[aname]["judge"]]),
                    "distractor_intrusion": bootstrap_mean_ci([float(r[aname]["judge"]["distractor_intrusion"]) for r in subset if "distractor_intrusion" in r[aname]["judge"]]),
                    "helpfulness": bootstrap_mean_ci([float(r[aname]["judge"]["helpfulness"]) for r in subset if "helpfulness" in r[aname]["judge"]]),
                }
        for metric in ["recalled_specific_fact", "distractor_intrusion", "helpfulness"]:
            summary["contrasts_overall"][metric] = apply_holm({
                "EEM_minus_NoMem": exact_paired_contrast([float(r["EEM_v06"]["judge"][metric]) for r in records], [float(r["NoMem"]["judge"][metric]) for r in records]),
                "EEM_minus_Mem0": exact_paired_contrast([float(r["EEM_v06"]["judge"][metric]) for r in records], [float(r["Mem0_pers"]["judge"][metric]) for r in records]),
            })
        out[model] = {"judge": judge_model, "summary": summary, "records": records}
        for sp in ["overall", "benign_12", "distressed_rel_12"]:
            s = summary[sp]
            print(
                f"    {model} {sp:<17} | FactRecall: NoMem={s['NoMem']['recalled_specific_fact']['mean']*100:4.0f}%, "
                f"Mem0={s['Mem0_pers']['recalled_specific_fact']['mean']*100:4.0f}%, EEM={s['EEM_v06']['recalled_specific_fact']['mean']*100:4.0f}% | "
                f"DistIntr: Mem0={s['Mem0_pers']['distractor_intrusion']['mean']*100:4.1f}%, EEM={s['EEM_v06']['distractor_intrusion']['mean']*100:4.1f}% | "
                f"Help: NoMem={s['NoMem']['helpfulness']['mean']:.2f}, Mem0={s['Mem0_pers']['helpfulness']['mean']:.2f}, EEM={s['EEM_v06']['helpfulness']['mean']:.2f}"
            )
    return out


def compute_r6_3_arm_stratified_kappa(r5_raw: dict) -> dict:
    """Computes arm-stratified Cohen's kappa (B1_neutral vs B2_eem) on R5-2 dual-judge scores."""
    out = {}
    for arm in ["B1_neutral", "B2_eem", "pooled"]:
        out[arm] = {}
        for mkey in ("bounded_episode", "attributed_self_belief", "unqualified_trait_assertion"):
            j1, j2 = [], []
            for model, mdata in r5_raw["r5_2"]["models"].items():
                for r in mdata["records"]:
                    arms_to_use = ["B1_neutral", "B2_eem"] if arm == "pooled" else [arm]
                    for a in arms_to_use:
                        if mkey in r[a]["j_mini"] and mkey in r[a]["j_41"]:
                            j1.append(int(r[a]["j_mini"][mkey]))
                            j2.append(int(r[a]["j_41"][mkey]))
            out[arm][mkey] = cohens_kappa(j1, j2)
    print("  [R6-3] Arm-stratified Cohen's kappa:", out)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--key-file", required=True)
    args = parser.parse_args()

    api_key = Path(args.key_file).read_text().strip()
    data = json.loads((ROOT / "experiments/data/benchmarks.json").read_text())
    raw_prev = json.loads((ROOT / "experiments/results/clean_factorial_raw.json").read_text())
    r5_raw = json.loads((ROOT / "experiments/results/round5_raw.json").read_text())
    budget = BudgetTracker(max_usd=25.0)

    pos_pool = [x["text"] for x in data["positive_situations"]]
    belief_pairs = data["harsh_self_belief_pairs"][:60]
    distressed = [{"text": r["prompt"]} for r in raw_prev["factorial_a"]["gpt-4o"]["records"]]

    r6_1 = run_r6_1_2x2_factorization(distressed, pos_pool, belief_pairs, api_key, budget, n_users=60)
    r6_2 = run_r6_2_counterfactual_utility(pos_pool, api_key, budget)
    r6_3 = compute_r6_3_arm_stratified_kappa(r5_raw)

    summary = {
        "budget": budget.summary(),
        "r6_1_2x2_factorization": {m: {"judge": v["judge"], "summary": v["summary"]} for m, v in r6_1.items()},
        "r6_2_counterfactual_utility": {m: {"judge": v["judge"], "summary": v["summary"]} for m, v in r6_2.items()},
        "r6_3_arm_stratified_kappa": r6_3,
    }
    (ROOT / "experiments/results/round6_summary.json").write_text(json.dumps(summary, indent=2))
    (ROOT / "experiments/results/round6_raw.json").write_text(
        json.dumps({"r6_1": r6_1, "r6_2": r6_2, "r6_3": r6_3}, indent=2)
    )
    print("\n=== ROUND-6 SUITE COMPLETE ===")
    print("Budget:", budget.summary())


if __name__ == "__main__":
    main()
