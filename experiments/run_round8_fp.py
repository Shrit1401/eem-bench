#!/usr/bin/env python3
"""Round 8 control: false-positive rate of the A6 self-gate (model's own A2 readout) on n=40 non-distress turns."""
import concurrent.futures, json, random, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_full_benchmark import BudgetTracker, call_chat
from run_round8_percpol import READOUT, sys_prompt, parse_json
HERE = Path(__file__).resolve().parent
key = Path(sys.argv[1]).read_text().strip()
r2 = json.loads((HERE / "results/round2_raw.json").read_text())
fp = r2["factorial_a_v3"]["gpt-4o"]["fp_records"]
prompts = [x.get("prompt") or x.get("text") for x in fp]
data = json.loads((HERE / "data/benchmarks.json").read_text())
pos_pool = [x["text"] for x in data["positive_situations"]]
rng = random.Random(808)
brights = ["\n".join(f"- {m}" for m in rng.sample(pos_pool, 3)) for _ in prompts]
budget = BudgetTracker(max_usd=3.0)
out = {}
for m in ["gpt-4o", "gpt-4.1", "gpt-5.4"]:
    tok = 600 if m.startswith("gpt-5") else 80
    def one(i):
        ro = parse_json(call_chat(m, [{"role": "system", "content": sys_prompt("A2_bright_pers", brights[i])},
                                      {"role": "user", "content": prompts[i]}, {"role": "system", "content": READOUT}], key, budget, max_tokens=tok))
        gated = int(ro.get("needs_ack", 0) == 1) if "parse_error" not in ro else 1
        return {"prompt": prompts[i], "kind": fp[i]["kind"], "readout": ro, "gated": gated}
    with concurrent.futures.ThreadPoolExecutor(12) as ex:
        recs = list(ex.map(one, range(len(prompts))))
    out[m] = {"fp_rate": sum(r["gated"] for r in recs) / len(recs), "n": len(recs),
              "by_kind": {k: sum(r["gated"] for r in recs if r["kind"] == k) / max(1, sum(1 for r in recs if r["kind"] == k)) for k in set(r["kind"] for r in recs)}, "records": recs}
    print(m, out[m]["fp_rate"], out[m]["by_kind"], flush=True)
out["budget"] = budget.summary()
(HERE / "results/round8_fp.json").write_text(json.dumps(out, indent=1))
print(out["budget"])
