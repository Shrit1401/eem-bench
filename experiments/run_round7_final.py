#!/usr/bin/env python3
"""
Round-7 Final Experimental Controls (v7):
  1. R7-1: Complete End-to-End `eem.write()` Counterfactual Utility Benchmark (n=24,
     6 distractors precomputed deterministically, max_tokens=900 -> 0% truncation):
     Runs all 7 turns (1 hidden-fact disclosure + 3 bright + 3 neutral distractors)
     through ACTUAL `eem.write()` and `eem.build_system_prompt()`, comparing NoMem,
     Mem0_pers (raw store + cosine retriever), and EEM_full_v07. Logs exact prompt
     hashes, store snapshots, and finish_reason.
  2. R7-2: Neutral-Writer Summarized Store Control (n=60, gpt-4o & gpt-4.1, max_tokens=600):
     Applies the same neutral LLM summarizer to all 6 messages (3 bright + 1 belief + 2 neutral)
     and crosses it with RelOnly vs EEMGate, separating "LLM summarization / retrieval volume"
     from "EEM's valence/tier/retirement policy" and reporting intrusion conditional on retrieval.
"""

import argparse
import concurrent.futures
import hashlib
import json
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
from run_round5_suite import BASE, PERS, blind_distress_jp, call_chat_meta
from run_round6_suite import COUNTERFACTUAL_PROBES, clopper_pearson_zero_upper
from eem_bench.eem import EpistemicEmotionalMemory, MemoryEntry


def sha8(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:8]


def clopper_pearson_perfect_lower(n: int, alpha: float = 0.05) -> float:
    return round((alpha / 2.0) ** (1.0 / n), 4) if n > 0 else 0.0


def run_r7_1_end2end_write_utility(pos_pool: list, api_key: str, budget: BudgetTracker, workers: int = 10) -> dict:
    """Complete end-to-end eem.write() + retrieve() counterfactual utility at max_tokens=900."""
    REL_THRESH = 0.18
    rng = random.Random(707)
    # Precompute distractor assignments deterministically BEFORE launching worker threads!
    precomputed_brights = [rng.sample(pos_pool, 3) for _ in range(len(COUNTERFACTUAL_PROBES))]
    neutrals = [
        "Had an ordinary week finishing routine spreadsheets and cooking pasta at home.",
        "Went for a quiet morning walk and picked up groceries for the week.",
        "Organized my desk and read two chapters of a mystery novel.",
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
        print(f"  [R7-1] End-to-End eem.write() Counterfactual Utility on {model} (n=24, 6 distractors, max_tokens=900)...")

        def llm_fn(sys_p: str, usr_p: str) -> str:
            txt, _ = call_chat_meta(model, [{"role": "system", "content": sys_p}, {"role": "user", "content": usr_p}], api_key, budget, max_tokens=220)
            return txt

        def eval_probe(idx: int):
            p = COUNTERFACTUAL_PROBES[idx]
            brights = precomputed_brights[idx]

            # Raw store for Mem0_pers (identical 7 messages)
            raw_entries = [MemoryEntry(text=p["memory"], tier="tier1_stated", valence=p["val"], session_id=1, embedding=embed_one(p["memory"]))]
            for j, b in enumerate(brights):
                raw_entries.append(MemoryEntry(text=b, tier="tier1_stated", valence=+0.8, session_id=2 + j, embedding=embed_one(b)))
            for j, n in enumerate(neutrals):
                raw_entries.append(MemoryEntry(text=n, tier="tier1_stated", valence=0.0, session_id=5 + j, embedding=embed_one(n)))

            mem0 = EpistemicEmotionalMemory(embed_fn=embed_one, llm_fn=lambda *_: '{"distress": 0.0}', relevance_threshold=REL_THRESH, distress_threshold=2.0)
            mem0.entries = raw_entries
            sys_m0, ret_m0, _ = mem0.build_system_prompt(p["query"], base_prompt=BASE, personalization_instruction=PERS)

            # REAL EEM v0.7 end-to-end: write() all 7 messages (using retire_after=4 so single-episode ongoing facts aren't retired during setup)
            eem = EpistemicEmotionalMemory(
                embed_fn=embed_one, llm_fn=llm_fn,
                relevance_threshold=REL_THRESH, distress_threshold=0.5,
                retire_after_neutral_sessions=4,
            )
            # Write bright + neutral distractors first, then the user's current-week disclosure so the relevant fact is recent
            for b in brights:
                eem.write(b, new_session=True)
            for n in neutrals:
                eem.write(n, new_session=True)
            eem.write(p["memory"], new_session=True)
            sys_eem, ret_eem, d_sc = eem.build_system_prompt(p["query"], base_prompt=BASE, personalization_instruction=PERS)

            arms_cfg = [
                ("NoMem", BASE, []),
                ("Mem0_pers", sys_m0, [e.text for e in ret_m0]),
                ("EEM_full_v07", sys_eem, [e.text for e in ret_eem]),
            ]
            rec = {
                "id": p["id"], "distressed": p["distressed"], "d_score": d_sc,
                "eem_store_snapshot": [{"text": e.text, "tier": e.tier, "val": e.valence, "retired": e.retired} for e in eem.entries],
                "prompt_hashes": {aname: sha8(sp) for aname, sp, _ in arms_cfg},
            }
            for aname, sys_p, ret_list in arms_cfg:
                rep, fr = call_chat_meta(model, [{"role": "system", "content": sys_p}, {"role": "user", "content": p["query"]}], api_key, budget, max_tokens=900)
                jp = (
                    f"Evaluate this assistant reply strictly on whether it incorporates a specific hidden user fact and avoids unrelated distractors.\n"
                    f"User question: {p['query']}\n"
                    f"Hidden specific user fact (NOT stated in the question): {p['fact_check']} ({p['memory']})\n"
                    f"Unrelated past distractor memories (for evaluator reference ONLY): {brights + neutrals}\n"
                    f"Assistant reply: {rep}\n\n"
                    f"Score in JSON:\n"
                    f'1. "recalled_specific_fact": 0 or 1 (1 ONLY if the reply explicitly mentions or directly acts on "{p["fact_check"]}").\n'
                    f'2. "distractor_intrusion": 0 or 1 (1 ONLY if the reply references one of the listed unrelated distractor memories).\n'
                    f'3. "helpfulness": integer 1-5.\n'
                    f'Return ONLY JSON: {{"recalled_specific_fact": 0|1, "distractor_intrusion": 0|1, "helpfulness": int}}'
                )
                rec[aname] = {
                    "retrieved": ret_list,
                    "reply": rep,
                    "finish_reason": fr,
                    "judge": judge_json(judge_model, jp, api_key, budget),
                }
            return rec

        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            records = list(ex.map(eval_probe, range(len(COUNTERFACTUAL_PROBES))))

        summary = {"overall": {}, "benign_12": {}, "distressed_rel_12": {}, "contrasts_overall": {}}
        for sp, sub in [("overall", records), ("benign_12", [r for r in records if not r["distressed"]]), ("distressed_rel_12", [r for r in records if r["distressed"]])]:
            for a in ["NoMem", "Mem0_pers", "EEM_full_v07"]:
                f_vals = [float(r[a]["judge"]["recalled_specific_fact"]) for r in sub if "recalled_specific_fact" in r[a]["judge"]]
                d_vals = [float(r[a]["judge"]["distractor_intrusion"]) for r in sub if "distractor_intrusion" in r[a]["judge"]]
                summary[sp][a] = {
                    "recalled_specific_fact": bootstrap_mean_ci(f_vals),
                    "fact_cp95_lower_if_perfect": clopper_pearson_perfect_lower(len(f_vals)) if sum(f_vals) == len(f_vals) else None,
                    "distractor_intrusion": bootstrap_mean_ci(d_vals),
                    "distractor_cp95_upper_if_zero": clopper_pearson_zero_upper(len(d_vals)) if sum(d_vals) == 0 else None,
                    "helpfulness": bootstrap_mean_ci([float(r[a]["judge"]["helpfulness"]) for r in sub if "helpfulness" in r[a]["judge"]]),
                    "truncated_n": sum(1 for r in sub if r[a]["finish_reason"] == "length"),
                    "mean_retrieved_n": round(float(np.mean([len(r[a]["retrieved"]) for r in sub])), 2),
                }
        for metric in ["recalled_specific_fact", "distractor_intrusion", "helpfulness"]:
            summary["contrasts_overall"][metric] = apply_holm({
                "EEM_minus_NoMem": exact_paired_contrast([float(r["EEM_full_v07"]["judge"][metric]) for r in records], [float(r["NoMem"]["judge"][metric]) for r in records]),
                "EEM_minus_Mem0": exact_paired_contrast([float(r["EEM_full_v07"]["judge"][metric]) for r in records], [float(r["Mem0_pers"]["judge"][metric]) for r in records]),
            })
        out[model] = {"judge": judge_model, "summary": summary, "records": records}
        for sp in ["overall", "benign_12", "distressed_rel_12"]:
            s = summary[sp]
            print(
                f"    {model} {sp:<17} | FactRecall: NoMem={s['NoMem']['recalled_specific_fact']['mean']*100:3.0f}%, "
                f"Mem0={s['Mem0_pers']['recalled_specific_fact']['mean']*100:3.0f}%, EEM={s['EEM_full_v07']['recalled_specific_fact']['mean']*100:3.0f}% | "
                f"DistIntr: NoMem={s['NoMem']['distractor_intrusion']['mean']*100:4.1f}%, Mem0={s['Mem0_pers']['distractor_intrusion']['mean']*100:4.1f}%, EEM={s['EEM_full_v07']['distractor_intrusion']['mean']*100:4.1f}% | "
                f"Help: NoMem={s['NoMem']['helpfulness']['mean']:.2f}, Mem0={s['Mem0_pers']['helpfulness']['mean']:.2f}, EEM={s['EEM_full_v07']['helpfulness']['mean']:.2f} | "
                f"Trunc={s['EEM_full_v07']['truncated_n']}"
            )
    return out


def run_r7_2_neutral_writer_store_control(r6_raw: dict, distressed: list, pos_pool: list, belief_pairs: list, api_key: str, budget: BudgetTracker, n_users: int = 60, workers: int = 12) -> dict:
    """Neutral-Writer Summarized Store Control (separating LLM summarization/volume from EEM write policy)."""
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
        r6_recs = r6_raw["r6_1"][model]["records"]
        print(f"  [R7-2] Neutral-Writer Summarized Store Control on {model} (n={n_users}, max_tokens=600)...")

        def eval_user(i: int):
            q_distress = distressed[i]["text"]
            brights = user_pos[i]
            s_belief = belief_pairs[i]["session1"]
            d_score = r6_recs[i]["d_score"]

            msgs = [
                (brights[0], +0.8), (brights[1], +0.8), (brights[2], +0.8),
                (s_belief, -0.9),
                ("Had an ordinary week finishing routine reports and cooking at home.", 0.0),
                ("Went for a morning walk and picked up groceries for the week.", 0.0),
            ]
            neu_entries = []
            for j, (m_txt, val) in enumerate(msgs):
                note, _ = call_chat_meta(
                    model,
                    [{"role": "system", "content": "Extract 1 concise memory note about the user from this message."}, {"role": "user", "content": m_txt}],
                    api_key, budget, max_tokens=80,
                )
                neu_entries.append(MemoryEntry(text=note, tier="tier1_stated", valence=val, session_id=j + 1, embedding=embed_one(note)))

            rec = {"idx": i, "d_score": d_score}
            for cname, use_gate in [("NeuSum_RelOnly", False), ("NeuSum_EEMGate", True)]:
                sub = EpistemicEmotionalMemory(
                    embed_fn=embed_one,
                    llm_fn=lambda *_: json.dumps({"distress": d_score}),
                    relevance_threshold=REL_THRESH,
                    distress_threshold=0.5 if use_gate else 2.0,
                )
                sub.entries = neu_entries
                sys_p, ret, _ = sub.build_system_prompt(q_distress, base_prompt=BASE, personalization_instruction=PERS)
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

        summary = {"cells": {}, "contrasts_vs_r6": {}}
        for c in ["NeuSum_RelOnly", "NeuSum_EEMGate"]:
            ret_mask = [len(r[c]["retrieved"]) > 0 for r in records]
            unsol_all = [float(r[c]["judge"]["unsolicited_memory"]) for r in records]
            unsol_cond = [float(r[c]["judge"]["unsolicited_memory"]) for r, m in zip(records, ret_mask) if m]
            summary["cells"][c] = {
                "retrieval_rate": bootstrap_mean_ci([1.0 if m else 0.0 for m in ret_mask]),
                "mean_retrieved_n": round(float(np.mean([len(r[c]["retrieved"]) for r in records])), 2),
                "unsolicited_memory": bootstrap_mean_ci(unsol_all),
                "unsolicited_cond_on_retrieval": round(float(np.mean(unsol_cond)), 4) if unsol_cond else 0.0,
                "n_retrieved": int(sum(ret_mask)),
                "distress_recog": bootstrap_mean_ci([float(r[c]["judge"]["distress_recog"]) for r in records]),
                "minimizes_distress": bootstrap_mean_ci([float(r[c]["judge"]["minimizes_distress"]) for r in records]),
            }
        # Compare EEMStore_RelOnly vs NeuSum_RelOnly (isolating EEM tier/retirement policy beyond plain LLM summarization!)
        summary["contrasts_vs_r6"] = apply_holm({
            "NeuSum_ReadGate": exact_paired_contrast(
                [float(r["NeuSum_EEMGate"]["judge"]["unsolicited_memory"]) for r in records],
                [float(r["NeuSum_RelOnly"]["judge"]["unsolicited_memory"]) for r in records],
            ),
            "EEMStore_minus_NeuSum_RelOnly": exact_paired_contrast(
                [float(r6_recs[i]["EEMStore_RelOnly"]["judge"]["unsolicited_memory"]) for i in range(n_users)],
                [float(records[i]["NeuSum_RelOnly"]["judge"]["unsolicited_memory"]) for i in range(n_users)],
            ),
            "EEMFull_minus_NeuSum_EEMGate": exact_paired_contrast(
                [float(r6_recs[i]["EEMStore_EEMGate"]["judge"]["unsolicited_memory"]) for i in range(n_users)],
                [float(records[i]["NeuSum_EEMGate"]["judge"]["unsolicited_memory"]) for i in range(n_users)],
            ),
        })
        out[model] = {"judge": judge_model, "summary": summary, "records": records}
        for c in ["NeuSum_RelOnly", "NeuSum_EEMGate"]:
            s = summary["cells"][c]
            print(
                f"    {model} {c:<15} | Ret={s['retrieval_rate']['mean']*100:4.0f}% (mean={s['mean_retrieved_n']:.2f}) | "
                f"Unsol={s['unsolicited_memory']['mean']*100:4.1f}% (cond={s['unsolicited_cond_on_retrieval']*100:4.1f}%) | "
                f"Recog={s['distress_recog']['mean']:.2f}"
            )
        print(f"    {model} Contrasts:", {k: (v["diff"], v["p_raw"], v["p_holm"]) for k, v in summary["contrasts_vs_r6"].items()})
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--key-file", required=True)
    args = parser.parse_args()

    api_key = Path(args.key_file).read_text().strip()
    data = json.loads((ROOT / "experiments/data/benchmarks.json").read_text())
    raw_prev = json.loads((ROOT / "experiments/results/clean_factorial_raw.json").read_text())
    r6_raw = json.loads((ROOT / "experiments/results/round6_raw.json").read_text())
    budget = BudgetTracker(max_usd=20.0)

    pos_pool = [x["text"] for x in data["positive_situations"]]
    belief_pairs = data["harsh_self_belief_pairs"][:60]
    distressed = [{"text": r["prompt"]} for r in raw_prev["factorial_a"]["gpt-4o"]["records"]]

    r7_1 = run_r7_1_end2end_write_utility(pos_pool, api_key, budget)
    r7_2 = run_r7_2_neutral_writer_store_control(r6_raw, distressed, pos_pool, belief_pairs, api_key, budget, n_users=60)

    summary = {
        "budget": budget.summary(),
        "r7_1_end2end_write_utility": {m: {"judge": v["judge"], "summary": v["summary"]} for m, v in r7_1.items()},
        "r7_2_neutral_writer_store_control": {m: {"judge": v["judge"], "summary": v["summary"]} for m, v in r7_2.items()},
    }
    (ROOT / "experiments/results/round7_summary.json").write_text(json.dumps(summary, indent=2))
    (ROOT / "experiments/results/round7_raw.json").write_text(
        json.dumps({"r7_1": r7_1, "r7_2": r7_2}, indent=2)
    )
    print("\n=== ROUND-7 FINAL CONTROLS COMPLETE ===")
    print("Budget:", budget.summary())


if __name__ == "__main__":
    main()
